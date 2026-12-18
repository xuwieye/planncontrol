"""Gemini 336L 的进程内预览、RGB-D 采集和标定数据留档。"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Callable, Sequence

import numpy as np

import config
from camera import GEMINI_BACKEND, OPENCV_DISTORTION
from camera.local_d405 import PNG_COMPRESSION


# 彩色宽、高、帧率、深度/红外宽、高。USB 2 优先使用 336L 默认的同步档。
USB2_PROFILES = ((1280, 720, 10, 848, 480), (640, 480, 30, 640, 400),
                 (640, 480, 15, 640, 400))
USB3_PROFILE = (1280, 720, 30, 848, 480)
FRAME_GETTER = {"color": "get_color_frame", "depth": "get_depth_frame",
                "ir_left": "get_left_ir_frame", "ir_right": "get_right_ir_frame"}
EXTRA_STREAMS = ("depth", "ir_left", "ir_right")


class GeminiError(RuntimeError):
    """相机、同步帧或标定参数不可用。"""


@dataclass
class _Stream:
    context: Any
    pipeline: Any
    spec: tuple[int, int, int, int, int]
    enabled: tuple[str, ...]
    wanted: tuple[str, ...]
    preferred: tuple[int, int, int, int, int]
    camera: dict
    aligner: Any
    reopens: int = 0


class LocalGemini:
    """与现有相机客户端使用相同字典格式，另支持彩色常驻预览。"""

    def __init__(self, local_dir: Path | str | None = None,
                 on_log: Callable[[str, str], None] | None = None) -> None:
        self.local_dir = Path(local_dir or config.PREVIEW_DIR)
        self.on_log = on_log
        self._stream: _Stream | None = None

    def _log(self, level: str, message: str) -> None:
        if self.on_log is not None:
            self.on_log(level, message)

    @staticmethod
    def _device(serial: str = ""):
        try:
            import pyorbbecsdk as sdk
        except ImportError as exc:
            raise GeminiError(f"当前 Python 环境无法加载 Orbbec SDK v2（pyorbbecsdk2）：{exc}") from exc
        context = sdk.Context()
        devices = context.query_devices()
        serial = serial or config.GEMINI_SERIAL
        matches = [index for index in range(devices.get_count())
                   if "gemini 336l" in devices.get_device_name_by_index(index).lower()
                   and (not serial or devices.get_device_serial_number_by_index(index) == serial)]
        if not matches:
            detail = f"（序列号 {serial}）" if serial else ""
            raise GeminiError(f"未检测到 Gemini 336L{detail}，请检查 USB 连接")
        if len(matches) != 1:
            raise GeminiError("检测到多台 Gemini 336L，请设置 CLEANBOT_GEMINI_SERIAL 指定末端相机")
        device = devices.get_device_by_index(matches[0])
        return sdk, context, device

    def probe(self) -> dict:
        try:
            _, _, device = self._device()
            info = device.get_device_info()
            name = f"{info.get_name()}（SN {info.get_serial_number()} · {info.get_connection_type()}）"
        except Exception as exc:
            return {"ok": False, "detail": str(exc), "devices": []}
        return {"ok": True, "detail": name, "devices": [name]}

    @staticmethod
    def _intrinsics(profile) -> dict:
        intr = profile.get_intrinsic()
        distortion = profile.get_distortion()
        model = distortion.model.name
        if model == "NONE":
            coeffs = [0.0] * 5
        elif model in ("BROWN_CONRADY", "BROWN_CONRADY_K6"):
            keys = ("k1", "k2", "p1", "p2", "k3")
            if model == "BROWN_CONRADY_K6":
                keys += ("k4", "k5", "k6")
            coeffs = [float(getattr(distortion, key)) for key in keys]
        else:
            raise GeminiError(f"Gemini 336L 使用了未支持的相机畸变模型 {model}")
        return {"w": int(intr.width), "h": int(intr.height),
                "fx": float(intr.fx), "fy": float(intr.fy),
                "ppx": float(intr.cx), "ppy": float(intr.cy),
                "model": OPENCV_DISTORTION, "coeffs": coeffs}

    @staticmethod
    def _frames(pipeline, enabled: Sequence[str], timeout_ms: int = 2000,
                after_us: int = 0):
        deadline = time.monotonic() + timeout_ms / 1000
        while time.monotonic() < deadline:
            remaining_ms = max(1, int((deadline - time.monotonic()) * 1000))
            frameset = pipeline.wait_for_frames(remaining_ms)
            if frameset is None:
                continue
            frames = {name: getattr(frameset, FRAME_GETTER[name])() for name in ("color", *enabled)}
            if all(frame is not None and frame.get_system_timestamp_us() >= after_us
                   for frame in frames.values()):
                return frameset, frames
        raise GeminiError("Gemini 336L 等待同步帧超时，请检查 USB 连接")

    def _start(self, wanted: tuple[str, ...], align: bool, *, frozen: _Stream | None = None) -> _Stream:
        if any(name not in EXTRA_STREAMS for name in wanted):
            raise GeminiError("Gemini 336L 不支持请求的留档流")
        sdk, context, device = self._device(frozen.camera["serial"] if frozen else "")
        info = device.get_device_info()
        connection = str(info.get_connection_type())
        specs = (USB3_PROFILE, *USB2_PROFILES) if connection.startswith("USB3") else USB2_PROFILES
        stream_sets = [wanted]
        without_ir = tuple(name for name in wanted if name == "depth")
        if frozen is not None:
            specs, stream_sets = (frozen.spec,), [frozen.enabled]
        elif without_ir != wanted:
            stream_sets.append(without_ir)

        sensors = sdk.OBSensorType
        formats = sdk.OBFormat
        stream_types = {"color": (sensors.COLOR_SENSOR, formats.MJPG),
                        "depth": (sensors.DEPTH_SENSOR, formats.Y16),
                        "ir_left": (sensors.LEFT_IR_SENSOR, formats.Y8),
                        "ir_right": (sensors.RIGHT_IR_SENSOR, formats.Y8)}
        attempts = []
        for enabled in stream_sets:
            for spec in specs:
                width, height, fps, depth_w, depth_h = spec
                pipeline = sdk.Pipeline(device)
                started = False
                try:
                    cfg = sdk.Config()
                    profiles = {}
                    for name in ("color", *enabled):
                        sensor, fmt = stream_types[name]
                        w, h = (width, height) if name == "color" else (depth_w, depth_h)
                        profile_list = pipeline.get_stream_profile_list(sensor)
                        profiles[name] = profile_list.get_video_stream_profile(w, h, fmt, fps)
                        cfg.enable_stream(profiles[name])
                    cfg.set_frame_aggregate_output_mode(sdk.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
                    if enabled:
                        pipeline.enable_frame_sync()
                    streams = {name: self._intrinsics(profile) for name, profile in profiles.items()}
                    camera = {"backend": GEMINI_BACKEND, "device": str(info.get_name()),
                              "serial": str(info.get_serial_number()),
                              "firmware": str(info.get_firmware_version()), "connection": connection,
                              "color": {"w": width, "h": height, "fps": fps},
                              "color_intrinsics": streams["color"], "streams": streams,
                              "enabled_streams": list(profiles)}
                    aligner = None
                    if "depth" in enabled:
                        extr = profiles["depth"].get_extrinsic_to(profiles["color"])
                        # SDK rot 是行主序。会话格式沿用既有的列主序，平移统一用米。
                        camera["extrinsics"] = {"depth_to_color": {
                            "rotation": np.asarray(extr.rot).reshape(3, 3).T.ravel().tolist(),
                            "translation_m": (np.asarray(extr.transform, dtype=float).reshape(3) * 0.001).tolist()}}
                        if align:
                            aligner = sdk.AlignFilter(align_to_stream=sdk.OBStreamType.COLOR_STREAM)
                    started = True
                    pipeline.start(cfg)
                    for _ in range(5):
                        self._frames(pipeline, enabled)
                except Exception as exc:
                    attempts.append(f"{width}×{height}@{fps} {'/'.join(enabled)}：{exc}")
                    if started:
                        self._stop(pipeline)
                    continue
                preferred = frozen.preferred if frozen else specs[0]
                self._log("INFO", f"Gemini 336L · {connection} · RGB {width}×{height}@{fps}"
                          + (f" · 深度 {depth_w}×{depth_h}" if "depth" in enabled else ""))
                if enabled != wanted:
                    self._log("WARN", "当前带宽下只开启了 " + "/".join(camera["enabled_streams"]))
                return _Stream(context, pipeline, spec, enabled, wanted, preferred, camera, aligner)
        raise GeminiError("Gemini 336L 开流失败：" + "；".join(attempts))

    def _stop(self, pipeline) -> None:
        try:
            pipeline.stop()
        except Exception as exc:
            self._log("WARN", f"Gemini 336L 关流：{exc}")

    def capture(self, frames: int = 1, save_extra: Sequence[str] | None = None,
                align: bool | None = None) -> dict:
        return self.capture_guarded(frames, save_extra, align)

    def capture_guarded(self, frames, save_extra, align, *, before=None, after=None) -> dict:
        """Bracket fresh frames with robot checks, excluding startup, warmup and shutdown."""
        if self.opened:
            raise GeminiError("常驻相机流已开启，请通过常驻流采集")
        wanted = tuple(config.CAMERA_SAVE_STREAMS if save_extra is None else save_extra)
        stream = self._start(wanted, config.CAMERA_ALIGN_DEPTH if align is None else align)
        try:
            if before is not None:
                before()
            result = self._capture(stream, frames)
            if after is not None:
                after()
            return result
        finally:
            self._stop(stream.pipeline)

    def _capture(self, stream: _Stream, frames: int) -> dict:
        import cv2

        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.local_dir.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix=stamp + "_", dir=self.local_dir))
        files = {name: [] for name in stream.camera["enabled_streams"]}
        metadata = dict(stream.camera)
        frame_count = max(1, int(frames))
        params = [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION]

        def save_pixels(frame, name, index, dtype):
            pixels = np.frombuffer(frame.get_data(), dtype=dtype)
            image = pixels.reshape(frame.get_height(), frame.get_width())
            path = out / f"{name}_{index:02d}.png"
            if not cv2.imwrite(str(path), image, params):
                raise GeminiError(f"写图失败：{path}")
            files.setdefault(name, []).append(path)

        try:
            after_us = time.time_ns() // 1000
            for index in range(frame_count):
                frameset, data = self._frames(stream.pipeline, stream.enabled, after_us=after_us)
                color = out / f"color_{index:02d}.jpg"
                color.write_bytes(bytes(data["color"].get_data()))
                files["color"].append(color)
                for name in stream.enabled:
                    save_pixels(data[name], name, index, "<u2" if name == "depth" else np.uint8)
                if "depth" in data:
                    scale = float(data["depth"].get_depth_scale()) * 0.001
                    if not math.isfinite(scale) or scale <= 0:
                        raise GeminiError("Gemini 336L 深度尺度无效")
                    if metadata.setdefault("depth_scale_m", scale) != scale:
                        raise GeminiError("Gemini 336L 连拍中深度尺度发生变化")
                if stream.aligner is not None:
                    aligned_set = stream.aligner.process(frameset)
                    if aligned_set is not None:
                        aligned = aligned_set.as_frame_set().get_depth_frame()
                        if aligned is not None:
                            save_pixels(aligned, "depth_aligned", index, "<u2")
            metadata.update(stamp=time.strftime("%Y-%m-%d %H:%M:%S"), frames=frame_count,
                            files={name: [path.name for path in paths] for name, paths in files.items()})
            if "depth_aligned" in files:
                metadata["derived"] = {"depth_aligned": {"from": "depth", "target": "color",
                                                         "method": "Orbbec AlignFilter"}}
            (out / "meta.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        except BaseException:
            shutil.rmtree(out, ignore_errors=True)
            raise

        return {"files": [str(path) for path in files.pop("color")],
                "extra": {name: [str(path) for path in paths] for name, paths in files.items()},
                "meta": metadata, "stamp": stamp, "dir": out, "local_dir": self.local_dir}

    def _summary(self, event: str) -> dict:
        stream = self._stream
        return {"event": event, "spec": list(stream.spec[:3]), "streams": list(stream.enabled),
                "wanted": list(stream.wanted), "degraded": stream.spec != stream.preferred,
                "streams_degraded": stream.enabled != stream.wanted, "reopens": stream.reopens}

    def open_session(self, streams: Sequence[str] | None = None) -> dict:
        if self.opened:
            raise GeminiError("常驻相机流已开启")
        wanted = tuple(config.CAMERA_SAVE_STREAMS if streams is None else streams)
        stream = self._start(wanted, config.CAMERA_ALIGN_DEPTH)
        if stream.spec != stream.preferred and config.CAPTURE_SESSION_ON_DEGRADE == "abort":
            self._stop(stream.pipeline)
            raise GeminiError("Gemini 336L 首选规格无法稳定出帧，本次采集已停止")
        self._stream = stream
        return self._summary("open")

    def capture_session(self, frames: int = 1) -> dict:
        if self._stream is None:
            raise GeminiError("Gemini 336L 常驻流尚未开启")
        return self._capture(self._stream, frames)

    def open_depth_session(self) -> dict:
        """Exclusive native-depth stream for visual feedback. No alignment or disk I/O."""
        if self.opened:
            raise GeminiError("相机流已开启")
        self._stream = self._start(("depth",), False)
        return dict(self._stream.camera)

    def read_depth(self, timeout_ms=220):
        stream = self._stream
        if stream is None or "depth" not in stream.enabled:
            raise GeminiError("未打开视觉伺服深度流")
        _, frames = self._frames(stream.pipeline, stream.enabled, timeout_ms)
        frame = frames["depth"]
        scale = float(frame.get_depth_scale()) * .001
        if not math.isfinite(scale) or scale <= 0:
            raise GeminiError("无效深度尺度")
        # Own the pixels after the SDK releases its frame.
        data = np.frombuffer(frame.get_data(), dtype="<u2")
        return (frame.get_system_timestamp_us() * 1e-6, scale,
                data.reshape(frame.get_height(), frame.get_width()).copy())

    def reopen_session(self) -> dict:
        frozen = self._stream
        if frozen is None:
            raise GeminiError("Gemini 336L 常驻流尚未开启")
        self.close_session()
        for attempt in range(config.CAPTURE_SESSION_REOPEN_RETRY + 1):
            if attempt:
                time.sleep(config.CAPTURE_SESSION_RETRY_S)
            try:
                self._stream = self._start(frozen.wanted, frozen.aligner is not None, frozen=frozen)
            except GeminiError:
                if attempt == config.CAPTURE_SESSION_REOPEN_RETRY:
                    raise
            else:
                self._stream.reopens = frozen.reopens + 1
                return self._summary("reopen")

    def close_session(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            self._stop(stream.pipeline)

    @property
    def opened(self) -> bool:
        return self._stream is not None

    def open(self) -> dict:
        try:
            if not self.opened:
                self._stream = self._start((), False)
        except Exception as exc:
            return {"ok": False, "detail": str(exc), "spec": None}
        width, height, fps = self._stream.spec[:3]
        return {"ok": True, "detail": f"{width}×{height}@{fps}", "spec": (width, height, fps)}

    def grab(self) -> dict | None:
        import cv2

        if not self.opened:
            return None
        try:
            _, frames = self._frames(self._stream.pipeline, (), config.CAMERA_LIVE_TIMEOUT_MS,
                                     after_us=time.time_ns() // 1000)
        except GeminiError:
            return None
        frame = frames["color"]
        image = cv2.imdecode(np.frombuffer(frame.get_data(), dtype=np.uint8), cv2.IMREAD_COLOR)
        return {"image": image, "stamp": frame.get_system_timestamp_us() / 1e6} if image is not None else None

    close = close_session
