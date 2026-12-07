# -*- coding: utf-8 -*-
"""D405 抓图客户端 —— **进程内直接操控 pyrealsense2**（GUI 与相机同机同进程）。

链路（2026-09-21 起）：相机直插本机 USB，GUI 直接 ``import pyrealsense2`` 开流抓图
—— 不起子进程、不走 ssh/scp。每次抓图：

1. 开流（首选 1280×720，出不了帧按 ``config.CAMERA_FALLBACK_SPECS`` 依次回退）；
   采集样本时还会一并开**深度 + 左/右红外**（``config.CAMERA_SAVE_STREAMS``），
   开不出来就逐级降级（去红外 → 去深度 → 只要彩色），**彩色永远优先**；
2. 预热丢几帧（等自动曝光稳定）后连拍 N 帧，同一个 frameset 里取各流，
   落盘 ``preview/<时间戳>/``：``color_XX.jpg`` + ``depth_XX.png`` +
   ``ir_left_XX.png`` / ``ir_right_XX.png`` + ``meta.json``
   （各流内参、深度尺度、depth→color 外参）；``config.CAMERA_ALIGN_DEPTH``
   打开时再多存一份 ``depth_aligned_XX.png``（对齐到彩色像素网格，逐像素对应）；
3. ``finally`` 关流 —— 设备平时不被占用，其它 D405 工具随时能用。

②页连拍走"**会话级常驻流**"（2026-09-29 起）：:meth:`LocalD405.open_session`
开场开一次 → :meth:`LocalD405.capture_session` 整场复用同一条管线 → 结束/中止
:meth:`LocalD405.close_session`；中途掉线按"原规格重开"
（:meth:`LocalD405.reopen_session`），**一场内绝不换规格**。一次性抓图
（①页抓一帧 / ④页采图 / ②页手动单点）仍走上面的"开→抓→关"。

.. note::
   深度/红外是**留档**：用于事后排查（板在深度里能不能看出来、红外里图案对不对），
   不参与 ChArUco 检出与手眼解算。自动预览/「抓一帧」默认只存彩色
   （每 1.5 秒一张，不值得每张写 4 个文件）。

前置条件：本环境装了 pyrealsense2（``pip install pyrealsense2``，见 requirements.txt）；
没装时给可读中文报错，不影响界面其它功能。

本模块 Qt-free，可以脱离界面在脚本里单跑::

    cam = LocalD405()
    print(cam.probe())
    result = cam.capture(frames=3)
    print(result["files"], (result["meta"] or {}).get("color_intrinsics"))
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

import config

#: 开流后先丢掉几帧，等自动曝光稳定
WARMUP_FRAMES = 10

#: 单帧等待超时（毫秒）—— 超时即认为这档规格出不了帧
FRAME_TIMEOUT_MS = 5000

#: 连拍时单帧的重试次数（偶发 "Frame didn't arrive" 时内部重试）
FRAME_RETRY = 30

#: 连拍间隔（秒）
CAPTURE_GAP_S = 0.05

#: JPEG 保存质量
JPEG_QUALITY = 92

#: PNG 压缩级别（深度是 16bit 原始值，只能用 PNG —— JPEG 会把深度值毁掉）
PNG_COMPRESSION = 3

#: 除彩色外可留档的流（与 ``config.CAMERA_SAVE_STREAMS`` 的名字一一对应）
EXTRA_STREAMS = ("depth", "ir_left", "ir_right")

#: 查不到设备能力时的兜底：深度/红外按彩色尺寸开。
#: **别再硬编码规格表** —— 实测 D405 的彩色/深度/红外共用同一套尺寸帧率
#: （1280×720@30 三路都有，根本没有 1280×800），而 D435 那类机型的红外又确实
#: 是 1280×800：规格一律以设备自报为准，见 :meth:`LocalD405._pick_profile`。

#: 红外流编号（librealsense 约定：1 = 左目，2 = 右目）
IR_INDEX = {"ir_left": 1, "ir_right": 2}


class LocalD405Error(RuntimeError):
    """抓图失败（没装 pyrealsense2、相机被占用、USB 异常…）。"""


class LiveStream:
    """常驻开流的**实时预览**（不写盘，只返回最新一帧）。

    为什么要跟 :meth:`LocalD405.capture` 分家：capture 每张都要「开流 → 预热 → 抓 → 关流」
    （约 1 秒，适合一次性留档）；而实时预览想要一秒好几张，只能**常驻开流**、隔一会儿取最新帧
    —— 实测本机 D405 彩色 1280×720@30 给帧 **33ms/帧**（上限 30fps），间隔 300ms 轻松跟得上。

    代价是**占用相机**：开着的时候 ②页采集 / ④页采集 / ①页抓一帧都要先 :meth:`close`
    （主窗口的 ``_pause_previews`` / ``_resume_previews`` 负责「采之前关、采完再开」）。

    本类 Qt-free；:meth:`grab` 返回的是 **BGR uint8 数组的拷贝** —— 设备缓冲会被下一帧覆盖，
    不拷贝就会拿到花屏/旧数据；界面层自己转 QImage。
    """

    def __init__(self, *, on_log: Optional[Callable[[str, str], None]] = None,
                 specs: Optional[Sequence[tuple[int, int, int]]] = None) -> None:
        self.on_log = on_log
        self.specs: tuple[tuple[int, int, int], ...] = tuple(
            specs or ((config.CAMERA_COLOR_W, config.CAMERA_COLOR_H, config.CAMERA_FPS),
                      *config.CAMERA_FALLBACK_SPECS))
        self._pipe = None
        self._actual: Optional[tuple[int, int, int]] = None

    # ---------------------------------------------------------------- 日志
    def _log(self, level: str, message: str) -> None:
        if self.on_log is not None:
            try:
                self.on_log(level, message)
                return
            except Exception:  # noqa: BLE001 - 日志通道坏了不能影响取帧
                pass
        import sys

        print(f"[{level}] {message}", file=sys.stderr, flush=True)

    # ---------------------------------------------------------------- 接口
    @property
    def opened(self) -> bool:
        """流是否开着（开着就代表相机被占着）。"""
        return self._pipe is not None

    @property
    def spec(self) -> Optional[tuple[int, int, int]]:
        return self._actual

    def open(self) -> dict:
        """开流 + 预热（幂等：已经开着就直接返回）。

        :returns: ``{ok, detail, spec}``；开不了会把原因写在 ``detail`` 里（不抛异常，
            预览开不了不应该把界面带崩）
        """
        if self._pipe is not None:
            return {"ok": True, "detail": "已经开着", "spec": self._actual}
        try:
            rs = LocalD405._import_rs()
        except Exception as exc:  # noqa: BLE001 - 没装 pyrealsense2 等
            return {"ok": False, "detail": str(exc), "spec": None}

        last_error: Optional[Exception] = None
        for (width, height, fps) in self.specs:
            pipe = rs.pipeline()
            cfg = rs.config()
            try:
                cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
                pipe.start(cfg)
                for _ in range(WARMUP_FRAMES):
                    frames = pipe.wait_for_frames(FRAME_TIMEOUT_MS)
                    if not frames.get_color_frame():
                        raise RuntimeError("帧不完整（没等到彩色帧）")
            except Exception as exc:  # noqa: BLE001 - 这一档不行就换下一档
                last_error = exc
                try:
                    pipe.stop()
                except Exception:  # noqa: BLE001
                    pass
                continue
            self._pipe = pipe
            self._actual = (int(width), int(height), int(fps))
            self._log("INFO", f"实时预览已开流：{width}×{height}@{fps}"
                              "（常驻占用相机，不写盘）")
            return {"ok": True, "detail": f"{width}×{height}@{fps}",
                    "spec": self._actual}
        return {"ok": False, "detail": f"所有规格都开不了：{last_error}", "spec": None}

    def grab(self) -> Optional[dict]:
        """取**最新**一帧（BGR uint8 拷贝）；拿不到返回 ``None``。"""
        import numpy as np

        pipe = self._pipe
        if pipe is None:
            return None
        try:
            frames = pipe.wait_for_frames(int(config.CAMERA_LIVE_TIMEOUT_MS))
        except Exception:  # noqa: BLE001 - 超时/抖一下：这一拍就算了
            return None
        while True:  # 丢掉积压的旧帧，只留最新的一帧（预览要"实时"，不要追旧账）
            try:
                newer = pipe.poll_for_frames()
            except Exception:  # noqa: BLE001
                newer = None
            if not newer:
                break
            frames = newer
        color = frames.get_color_frame()
        if color is None:
            return None
        image = np.asanyarray(color.get_data())
        return {"image": image.copy(), "stamp": time.time()}

    def close(self) -> None:
        """关流并把相机交还（幂等）。"""
        pipe, self._pipe, self._actual = self._pipe, None, None
        if pipe is None:
            return
        try:
            pipe.stop()
        except Exception as exc:  # noqa: BLE001 - 关流失败也要把状态清干净
            self._log("WARN", f"实时预览关流失败（状态已重置）：{exc}")
        else:
            self._log("INFO", "实时预览已关流（相机交还，②页采集/①页抓图可用）")


class LocalD405:
    """D405 直插本机时的抓图客户端（进程内直接操控 pyrealsense2）。

    :param on_log: ``(level, message)`` 日志出口；不接则打到 stderr
    :param local_dir: 抓图落盘根目录（默认 ``config.PREVIEW_DIR``，每次建时间戳子目录）
    :param specs: 流规格候选 ``[(w, h, fps), …]``，按序回退；
        默认 = config 的首选规格 + ``CAMERA_FALLBACK_SPECS``
    :param rs: 注入的 pyrealsense2 模块（自检传假件；``None`` = 真机延迟 import）
    """

    def __init__(
        self,
        *,
        on_log: Optional[Callable[[str, str], None]] = None,
        local_dir=config.PREVIEW_DIR,
        specs: Optional[Sequence[tuple[int, int, int]]] = None,
        rs=None,
    ) -> None:
        self.on_log = on_log
        self.local_dir = Path(local_dir)
        #: 注入的 pyrealsense2（自检用；None = 真机时再延迟 import）
        self._injected_rs = rs
        self.specs: tuple[tuple[int, int, int], ...] = tuple(
            specs or (
                (config.CAMERA_COLOR_W, config.CAMERA_COLOR_H, config.CAMERA_FPS),
                *config.CAMERA_FALLBACK_SPECS,
            )
        )
        #: 上次成功开出来的组合，**按本次请求的额外流分开记**：
        #: ``{请求的流组合: ((w,h,fps), 实际开出的流组合)}``。
        #:
        #: 为什么必须按请求分开（2026-09-22 踩坑，2026-09-23 修复）：①页预览
        #: （``save_extra=()``，只存彩色）和②页采集（``config.CAMERA_SAVE_STREAMS``，
        #: 要深度+红外）共用同一个 ``LocalD405`` 实例。旧实现只有一个缓存槽：预览
        #: 成功后记下 ``((1280,720,30), ())``，而采集的候选列表里**也有**「彩色-only
        #: @1280×720」这个降级档 —— 缓存把它提到最前并必然成功，深度/红外就再也
        #: 轮不到，整个会话静默只剩 color+overlay（20 个点位全部中招）。
        #:
        #: 复用规则：只有「上次把请求的流开全了」才把缓存提到候选列表最前（省下
        #: 反复试打不开的组合的时间）；**降级过的缓存不插队** —— 下个点位仍按标准
        #: 顺序先试开全，免得一次偶发 "Frame didn't arrive" 把整个会话永久锁在
        #: 降级状态。
        self._last_ok: dict = {}
        #: ②页采集的**会话级常驻流**（2026-09-29 起）：``open_session()`` 成功后
        #: 放 ``{pipe, profile, spec, enabled, wanted, want_align, opened, reopens, rs}``，
        #: 整场复用、不再每拍开关；``close_session()`` 清空。规格一经冻结不再改变
        #: （``reopen_session`` 也只回同一档）—— 从根上避免"一场里混分辨率"。
        self._held: Optional[dict] = None

    # ================================================================ 小工具
    def _log(self, level: str, message: str) -> None:
        if self.on_log is not None:
            try:
                self.on_log(level, message)
                return
            except Exception:  # noqa: BLE001 - 日志通道坏了不能影响抓图
                pass
        import sys

        print(f"[{level}] {message}", file=sys.stderr, flush=True)

    @staticmethod
    def _import_rs():
        """延迟 import pyrealsense2：没装时给能照着装的中文报错。"""
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise LocalD405Error(
                "没装 pyrealsense2 —— 在 GUI 所用环境里执行：\n"
                "    pip install pyrealsense2\n"
                "（Linux aarch64 有官方 wheel；装完无需改配置）"
            ) from exc
        return rs

    def _rs(self):
        """取 pyrealsense2 模块：构造时注入的假件优先（自检用），否则延迟 import。"""
        if self._injected_rs is not None:
            return self._injected_rs
        return self._import_rs()

    # ================================================================ 探活
    def probe(self) -> dict:
        """探活：pyrealsense2 能否 import + 枚举到几台相机。

        :returns: ``{ok, devices, detail}``
        """
        rs = self._rs()
        try:
            devices = list(rs.context().query_devices())
        except Exception as exc:  # noqa: BLE001 - USB/驱动层异常
            raise LocalD405Error(f"枚举相机失败：{exc}") from exc

        names = []
        for device in devices:
            try:
                name = device.get_info(rs.camera_info.name)
            except Exception:  # noqa: BLE001 - 个别设备拿不到名字
                name = "未知设备"
            try:
                serial = device.get_info(rs.camera_info.serial_number)
                names.append(f"{name}（SN {serial}）")
            except Exception:  # noqa: BLE001
                names.append(name)

        count = len(devices)
        if count:
            detail = f"D405 {count} 台：" + "、".join(names)
        else:
            detail = "没检测到相机（USB 插好？被别的程序占用？）"
        return {"ok": count > 0, "devices": count, "detail": detail}

    # ================================================================ 抓图
    def capture(self, frames: int = 1,
                save_extra: Optional[Sequence[str]] = None,
                align: Optional[bool] = None) -> dict:
        """抓一组图（落盘到 ``local_dir/<时间戳>/``；独立一次"开→抓→关"）。

        :param frames: 连拍几张（默认 1）
        :param save_extra: 除彩色外还要留档的流，取自 :data:`EXTRA_STREAMS`；
            传 ``None`` 用 ``config.CAMERA_SAVE_STREAMS``（采集样本走这条）；
            传 ``()`` 只存彩色（①页「抓一帧」/自动预览走这条 —— 每 1.5 秒一张，
            不值得每张写 4 个文件）
        :param align: 是否另存一份对齐到彩色的深度（``depth_aligned_XX.png``）；
            ``None`` = 用 ``config.CAMERA_ALIGN_DEPTH``。④拼接采图传 ``False``：
            它要的是**原始**深度 + 外参，对齐版（重采样）用不上，省 1.4MB/帧
        :returns: ``{files: [彩色图路径…], extra: {流名: [路径…]}, meta, stamp,
            dir, local_dir}``；``files`` 仍是彩色（检出/求解只认它）
        :raises LocalD405Error: 没装 pyrealsense2 / 一档规格都出不了帧 / 一张没抓到

        .. note::
           ②页连拍**不用**本方法逐拍调用（每拍开流会招惹"偶发失败 → 中途降级"），
           而是 :meth:`open_session` + :meth:`capture_session` 整场复用一条管线。
        """
        rs = self._rs()
        frames_n = max(1, int(frames))
        wanted = tuple(EXTRA_STREAMS if save_extra is None else save_extra)
        wanted = tuple(name for name in wanted if name in EXTRA_STREAMS)

        pipe, profile, spec, enabled = self._open(rs, wanted)
        want_align = (getattr(config, "CAMERA_ALIGN_DEPTH", False)
                      if align is None else bool(align))
        try:
            return self._capture_into(rs, pipe, profile, spec, enabled,
                                      frames_n, want_align)
        finally:
            try:
                pipe.stop()
            except Exception:  # noqa: BLE001 - 关流失败不掩盖主错误
                pass

    def _capture_into(self, rs, pipe, profile, spec, enabled, frames_n: int,
                      want_align: bool, grab: Optional[Callable] = None) -> dict:
        """在一条**已开好**的管线上连抓 ``frames_n`` 帧并落盘。

        :meth:`capture`（每拍开→抓→关）与 :meth:`capture_session`（常驻流）
        共用本方法；``grab`` 指定取帧函数（常驻流传 :meth:`_grab_latest`，排空
        积压只留最新帧；不传用 :meth:`_grab_frames`）。
        """
        import cv2
        import numpy as np

        grab = grab or self._grab_frames
        width, height, fps = spec
        stamp = time.strftime("%Y%m%d_%H%M%S")
        out_dir = self.local_dir / stamp
        out_dir.mkdir(parents=True, exist_ok=True)

        saved_files: dict = {"color": []}
        for name in enabled:
            saved_files[name] = []

        # 对齐到彩色的深度（派生品，不是设备流）：与原始深度**两份都存**
        align_filter = None
        if "depth" in enabled and want_align:
            try:
                align_filter = rs.align(rs.stream.color)
            except Exception as exc:  # noqa: BLE001 - 建不了就只存原始深度
                self._log("WARN", f"创建对齐滤波器失败（只存原始深度）：{exc}")
            else:
                saved_files["depth_aligned"] = []

        saved = 0
        for index in range(frames_n):
            frameset = grab(pipe)
            if frameset is None:
                self._log("WARN", f"第 {index} 帧等待超时，跳过")
                continue
            color_frame = frameset.get_color_frame()
            if color_frame is None:
                self._log("WARN", f"第 {index} 帧没有彩色帧，跳过")
                continue

            color_path = out_dir / f"color_{index:02d}.jpg"
            self._write(color_path, np.asanyarray(color_frame.get_data()),
                        [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
            saved_files["color"].append(color_path)

            for name in ("depth", "ir_left", "ir_right"):
                if name in enabled:
                    self._save_extra_stream(frameset, name, out_dir, index,
                                            saved_files)
            if align_filter is not None:
                self._save_aligned_depth(align_filter, frameset, out_dir, index,
                                         saved_files)
            saved += 1
            if index + 1 < frames_n and CAPTURE_GAP_S > 0:
                time.sleep(CAPTURE_GAP_S)

        if saved == 0:
            raise LocalD405Error("一帧都没抓到（相机被占用或 USB 异常？）")

        meta = self._build_meta(rs, profile, (width, height), fps, saved,
                                enabled, saved_files)
        (out_dir / "meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        fx = float((meta.get("color_intrinsics") or {}).get("fx", 0.0))
        archive = {name: paths for name, paths in saved_files.items()
                   if name not in ("color", "depth_aligned")}
        aligned = saved_files.get("depth_aligned") or []
        bits = []
        if archive:
            bits.append(f"留档流 {sum(len(p) for p in archive.values())} 张"
                        f"（{'/'.join(archive)}）")
        if aligned:
            bits.append(f"对齐深度 {len(aligned)} 张")
        tail = " · " + " · ".join(bits) if bits else "（只有彩色）"
        self._log("INFO", f"抓图完成：{out_dir.name} frames={saved} "
                          f"size={width}×{height} fx={fx:.1f}{tail}")
        return {
            "files": [str(item) for item in sorted(saved_files["color"])],
            "extra": {name: [str(item) for item in sorted(paths)]
                      for name, paths in saved_files.items()
                      if name != "color" and paths},
            "meta": meta,
            "stamp": stamp,
            "dir": out_dir,
            "local_dir": self.local_dir,
        }

    # ================================================================ 会话级常驻流
    def open_session(self, streams: Optional[Sequence[str]] = None, *,
                     retry: Optional[int] = None,
                     retry_interval_s: Optional[float] = None) -> dict:
        """开一条**整场常驻**的采集流（②页连拍用：开一次、整场复用）。

        与 :meth:`capture` 的区别：不抓图、不关流；规格与流组合在此刻**冻结**，
        之后 :meth:`capture_session` 一直用它（掉线重开也只回同一档规格，绝不
        混规格 —— 2026-09-29 的教训：一场里混了 848×480/1280×720 两种分辨率，
        后面样本的 PnP 全用了错内参，解算直接崩掉）。

        :param streams: 要留档的额外流（默认 ``config.CAMERA_SAVE_STREAMS``）
        :param retry: 开流失败重试次数（默认 ``config.CAPTURE_SESSION_OPEN_RETRY``）
        :returns: 规格摘要（``spec/streams/wanted/degraded/streams_degraded/…``），
            采集端把它写进会话 meta
        :raises LocalD405Error: 已有会话流未关；重试后仍开不出来；或按
            ``config.CAPTURE_SESSION_ON_DEGRADE="abort"`` 放弃降级运行
        """
        if self._held is not None:
            raise LocalD405Error("已有会话流未关闭 —— 先 close_session() 再开新的")
        rs = self._rs()
        wanted = tuple(EXTRA_STREAMS if streams is None else streams)
        wanted = tuple(name for name in wanted if name in EXTRA_STREAMS)
        retry = int(getattr(config, "CAPTURE_SESSION_OPEN_RETRY", 3)
                    if retry is None else retry)
        interval = float(getattr(config, "CAPTURE_SESSION_RETRY_S", 0.5)
                         if retry_interval_s is None else retry_interval_s)

        last_error: Optional[Exception] = None
        for attempt in range(max(1, retry + 1)):
            if attempt:
                self._log("WARN", f"会话流开流失败（{last_error}），{interval:g}s 后重试"
                                  f"（第 {attempt + 1}/{retry + 1} 次）")
                if interval > 0:
                    time.sleep(interval)
            try:
                pipe, profile, spec, enabled = self._open(rs, wanted)
            except LocalD405Error as exc:
                last_error = exc
                continue
            self._held = {
                "pipe": pipe, "profile": profile, "spec": tuple(spec),
                "enabled": tuple(enabled), "wanted": wanted,
                "want_align": bool(getattr(config, "CAMERA_ALIGN_DEPTH", False)),
                "opened": time.strftime("%Y-%m-%d %H:%M:%S"),
                "reopens": 0, "rs": rs,
            }
            summary = self._session_summary("open")
            if summary["degraded"]:
                message = ("首选出不了帧：整场将以 "
                           f"{summary['spec'][0]}×{summary['spec'][1]}@{summary['spec'][2]} "
                           "运行（本场所有样本规格一致，仍可标定，但精度会略降）")
                if str(getattr(config, "CAPTURE_SESSION_ON_DEGRADE",
                               "warn")).lower() == "abort":
                    self.close_session()
                    raise LocalD405Error(
                        message + " —— 按 CAPTURE_SESSION_ON_DEGRADE=abort 放弃本次采集")
                self._log("WARN", message)
            if summary["streams_degraded"]:
                self._log("WARN", "留档流没能全开（只影响留档，不影响检出与解算）："
                                  + ("、".join(summary["streams"]) or "仅彩色"))
            self._log("INFO", f"会话常驻流已开：{summary['spec'][0]}×{summary['spec'][1]}"
                              f"@{summary['spec'][2]} + "
                              f"{'/'.join(summary['streams']) or '仅彩色'}"
                              "（整场复用，不再每拍开关）")
            return summary
        raise LocalD405Error(f"会话流重试 {retry + 1} 次仍开不出来：{last_error}")

    def capture_session(self, frames: int = 1) -> dict:
        """在**常驻流**上连抓 ``frames`` 帧并落盘（返回结构与 :meth:`capture` 相同）。

        抓帧前会先排空积压、只留最新帧（常驻流一直在出帧，队列里可能积着机械臂
        还没停稳时拍的画面）。

        :raises LocalD405Error: 没有常驻流（先 :meth:`open_session`）
        """
        held = self._held
        if held is None:
            raise LocalD405Error("没有常驻会话流（先 open_session()）")
        return self._capture_into(held["rs"], held["pipe"], held["profile"],
                                  held["spec"], held["enabled"],
                                  max(1, int(frames)), held["want_align"],
                                  grab=self._grab_latest)

    def close_session(self) -> None:
        """关掉常驻流（幂等；异常安全）。没开过／已关就直接返回。"""
        held, self._held = self._held, None
        if held is None:
            return
        try:
            held["pipe"].stop()
        except Exception as exc:  # noqa: BLE001 - 关流失败也要把状态清干净
            self._log("WARN", f"会话流关流失败（状态已重置）：{exc}")
        else:
            self._log("INFO", "会话常驻流已关（相机交还）")

    def reopen_session(self, *, retry: Optional[int] = None,
                       retry_interval_s: Optional[float] = None) -> dict:
        """常驻流掉线后**按冻结规格**重开（一场内不混规格的硬约束）。

        只尝试冻结时的那一档规格；重试仍开不出来 → 抛 :class:`LocalD405Error`
        （采集端按致命错误中止本场 —— 宁可不出数据，不要出混规格的坏数据）。
        """
        held = self._held
        if held is None:
            raise LocalD405Error("没有常驻会话流（先 open_session()）")
        frozen = tuple(held["spec"])
        wanted = tuple(held["wanted"])
        retry = int(getattr(config, "CAPTURE_SESSION_REOPEN_RETRY", 1)
                    if retry is None else retry)
        interval = float(getattr(config, "CAPTURE_SESSION_RETRY_S", 0.5)
                         if retry_interval_s is None else retry_interval_s)

        # 先停掉坏掉的旧管线（失败也无所谓，重开会替换它）
        try:
            held["pipe"].stop()
        except Exception:  # noqa: BLE001
            pass

        last_error: Optional[Exception] = None
        for attempt in range(max(1, retry + 1)):
            if attempt:
                self._log("WARN", f"会话流重开失败（{last_error}），{interval:g}s 后重试"
                                  f"（第 {attempt + 1}/{retry + 1} 次）")
                if interval > 0:
                    time.sleep(interval)
            try:
                pipe, profile, spec, enabled = self._open(held["rs"], wanted,
                                                          spec_order=(frozen,))
            except LocalD405Error as exc:
                last_error = exc
                continue
            held.update({"pipe": pipe, "profile": profile, "spec": tuple(spec),
                         "enabled": tuple(enabled),
                         "reopens": int(held.get("reopens") or 0) + 1})
            if tuple(enabled) != wanted:
                self._log("WARN", "会话流重开后留档流少了（只影响留档）："
                                  + ("、".join(enabled) or "仅彩色"))
            self._log("INFO", f"会话常驻流已按原规格重开：{spec[0]}×{spec[1]}@{spec[2]}"
                              f"（第 {held['reopens']} 次重开）")
            return self._session_summary("reopen")
        raise LocalD405Error(f"会话流按原规格（{frozen[0]}×{frozen[1]}@{frozen[2]}）"
                             f"重开 {retry + 1} 次仍失败：{last_error}")

    def _session_summary(self, event: str) -> dict:
        """会话流的对外摘要（写进会话 meta；键名稳定，别随意改）。"""
        held = self._held or {}
        spec = tuple(held.get("spec") or ())
        enabled = tuple(held.get("enabled") or ())
        wanted = tuple(held.get("wanted") or ())
        preferred = tuple(self.specs[0]) if self.specs else ()
        return {
            "event": str(event),
            "spec": list(spec),
            "streams": list(enabled),
            "wanted": list(wanted),
            "degraded": bool(spec) and spec != preferred,
            "streams_degraded": bool(wanted) and set(enabled) != set(wanted),
            "opened": held.get("opened"),
            "reopens": int(held.get("reopens") or 0),
        }


    # ================================================================ 内部
    @staticmethod
    def _candidate_stream_sets(extra: Sequence[str]) -> list:
        """按优先级给出「额外流组合」：要的都在 → 去掉红外 → 去掉深度 → 空。

        为什么这样降级：彩色+深度+双红外同时开，在 USB 带宽/固件上不是必然成功；
        开不出来就少存一点，但**彩色必须保住**（检出与求解只认它）。
        """
        extra = tuple(dict.fromkeys(extra))
        sets = []
        if extra:
            sets.append(extra)
            if any(name.startswith("ir_") for name in extra):
                sets.append(tuple(name for name in extra
                                  if not name.startswith("ir_")))
        sets.append(())
        return sets

    @staticmethod
    def _pick_profile(device, stream, index: int, format_name: str,
                      want_size, want_fps):
        """从**设备自报**的 profile 里挑最接近 ``want_size/want_fps`` 的一档。

        :returns: ``(w, h, fps)``；这台设备没有这个流/格式时返回 ``None``
        """
        candidates = []
        for sensor in device.sensors:
            try:
                profiles = sensor.get_stream_profiles()
            except Exception:  # noqa: BLE001
                continue
            for profile in profiles:
                try:
                    if profile.stream_type() != stream:
                        continue
                    if int(profile.stream_index()) != int(index):
                        continue
                    if format_name and str(profile.format()) != format_name:
                        continue
                    video = profile.as_video_stream_profile()
                except Exception:  # noqa: BLE001 - 非视频 profile 跳过
                    continue
                candidates.append((int(video.width()), int(video.height()),
                                   int(profile.fps())))
        if not candidates:
            return None

        want_w, want_h = int(want_size[0]), int(want_size[1])
        want_fps = int(want_fps)

        def score(item):
            width, height, rate = item
            return (abs(width - want_w) + abs(height - want_h),   # 尺寸最接近
                    0 if rate == want_fps else (1 if rate > want_fps else 2),
                    abs(rate - want_fps))                         # 帧率：不低于优先

        return min(candidates, key=score)

    def _plan_streams(self, device, rs, streams, color_spec):
        """给一组额外流配好 ``(尺寸, 帧率)``（能问设备就问，问不到按彩色尺寸）。"""
        width, height, fps = color_spec
        plan = {}
        if "depth" in streams or any(n.startswith("ir_") for n in streams):
            picked = (self._pick_profile(device, rs.stream.depth, 0, "format.z16",
                                         (width, height), fps)
                      if device is not None else None)
            plan["depth"] = picked or (width, height, fps)
        for name in ("ir_left", "ir_right"):
            if name not in streams:
                continue
            picked = (self._pick_profile(device, rs.stream.infrared, IR_INDEX[name],
                                         "format.y8", (width, height), fps)
                      if device is not None else None)
            plan[name] = picked or (width, height, fps)
        return plan

    def _open(self, rs, extra: Sequence[str],
              spec_order: Optional[Sequence[tuple[int, int, int]]] = None):
        """开流 + 预热，返回 ``(pipe, profile, (w, h, fps), 实际开的额外流)``。

        :param spec_order: 本次允许尝试的规格顺序（默认 ``self.specs``）。会话流
            重开用它把候选**限制在冻结规格那一档**（一场内不混规格的硬约束）。

        规格**先问设备**（:meth:`_pick_profile` 从设备自报的 profile 里挑最接近
        彩色的尺寸/帧率），问不到再按彩色尺寸试；按候选档位依次尝试，每档里再按
        :meth:`_candidate_stream_sets` 降级。预热期间会验证**每个开的流都真的
        出帧**（开得起来但不出帧的组合同样算失败 —— 否则会静默存一堆空文件）。

        缓存的取用规则（为什么这样定，见 :attr:`_last_ok` 的注释）：按本次请求
        的流组合取；**只有上次开全了才提前**，降级过的缓存不插队。
        """
        wanted = tuple(dict.fromkeys(extra))
        order = tuple(spec_order or self.specs)
        attempts = []
        for (width, height, fps) in order:
            for streams in self._candidate_stream_sets(wanted):
                attempts.append(((width, height, fps), streams))
        cached = self._last_ok.get(wanted)
        if cached is not None and cached in attempts and cached[1] == wanted:
            attempts.remove(cached)  # 上次开全过：优先再试它（省时间）
            attempts.insert(0, cached)

        try:
            device = rs.context().query_devices()[0]
        except Exception:  # noqa: BLE001 - 问不到能力就走兜底
            device = None

        last_error: Optional[Exception] = None
        for color_spec, streams in attempts:
            width, height, fps = color_spec
            plan = self._plan_streams(device, rs, streams, color_spec)

            pipe = rs.pipeline()
            cfg = rs.config()
            try:
                cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
                for name, (sw, sh, sfps) in plan.items():
                    if name == "depth":
                        cfg.enable_stream(rs.stream.depth, sw, sh, rs.format.z16, sfps)
                    else:
                        cfg.enable_stream(rs.stream.infrared, IR_INDEX[name],
                                          sw, sh, rs.format.y8, sfps)
                profile = pipe.start(cfg)
                for _ in range(WARMUP_FRAMES):
                    frames = pipe.wait_for_frames(FRAME_TIMEOUT_MS)
                    if not frames.get_color_frame():
                        raise RuntimeError("帧不完整（没等到彩色帧）")
                    if "depth" in plan and not frames.get_depth_frame():
                        raise RuntimeError("帧不完整（没等到深度帧）")
                    for name in ("ir_left", "ir_right"):
                        if name in plan and not frames.get_infrared_frame(IR_INDEX[name]):
                            raise RuntimeError(f"帧不完整（没等到 {name}）")
            except Exception as exc:  # noqa: BLE001 - 这组不行就换下一组
                last_error = exc
                try:
                    pipe.stop()
                except Exception:  # noqa: BLE001
                    pass
                continue

            self._last_ok[wanted] = (color_spec, tuple(streams))
            if color_spec != order[0]:
                first = order[0]
                self._log("WARN", f"首选 {first[0]}×{first[1]}@{first[2]} 出不了帧，"
                                  f"已回退到 {width}×{height}@{fps}")
            for name, (sw, sh, sfps) in plan.items():
                if (sw, sh, sfps) != (width, height, fps):
                    self._log("INFO", f"{name} 用设备支持的 {sw}×{sh}@{sfps}"
                                      f"（彩色是 {width}×{height}@{fps}）")
            if tuple(streams) != wanted:
                self._log("WARN", "额外流没能全开："
                                  + (f"只开到 {'/'.join(streams)}" if streams
                                     else "只开了彩色")
                                  + "（深度/红外留档会缺，彩色不受影响）")
            return pipe, profile, (width, height, fps), tuple(streams)

        raise LocalD405Error(
            f"所有候选规格都出不了帧（试过 {list(self.specs)}）：{last_error}"
            "（USB 建议直连 3.0 口）"
        )

    def _grab_frames(self, pipe):
        """等一帧完整帧集（内部重试；始终拿不到返回 ``None``）。

        返回整个 frameset 而不是单张彩色 —— **同一个 frameset 里的深度/红外与彩色
        是同一时刻的**；分几次去等会拿到不同步的帧。
        """
        for _ in range(FRAME_RETRY):
            try:
                frames = pipe.wait_for_frames(FRAME_TIMEOUT_MS)
            except RuntimeError:
                continue
            if frames.get_color_frame():
                return frames
        return None

    def _grab_latest(self, pipe):
        """取一帧**最新**的完整帧集：先确保拿到有彩色的帧，再把积压的旧帧排空。

        常驻流一直在出帧，队列里可能积着好几帧（包括机械臂还没停稳时拍的）；
        直接 ``wait_for_frames`` 拿到的是**最旧**的那一帧。逻辑与
        :meth:`LiveStream.grab` 同款（常驻流专用）。
        """
        frames = self._grab_frames(pipe)
        if frames is None:
            return None
        for _ in range(FRAME_RETRY):
            try:
                newer = pipe.poll_for_frames()
            except Exception:  # noqa: BLE001 - 抖一下：当作没有更新的了
                newer = None
            if not newer:
                break
            if newer.get_color_frame():
                frames = newer
        return frames

    def _save_extra_stream(self, frameset, name: str, out_dir: Path, index: int,
                           store: dict) -> None:
        """存一帧额外流：深度 Z16（PNG 原值）/ 红外 Y8（PNG）。缺帧只 WARN。"""
        import cv2
        import numpy as np

        if name == "depth":
            frame = frameset.get_depth_frame()
        else:
            frame = frameset.get_infrared_frame(IR_INDEX.get(name, 0))
        if frame is None:
            self._log("WARN", f"第 {index} 帧没有 {name} 帧（流开着但这一帧没出）")
            return

        path = out_dir / f"{name}_{index:02d}.png"
        self._write(path, np.asanyarray(frame.get_data()),
                    [int(cv2.IMWRITE_PNG_COMPRESSION), PNG_COMPRESSION])
        store[name].append(path)

    def _save_aligned_depth(self, align, frameset, out_dir: Path, index: int,
                            store: dict) -> None:
        """再存一份**对齐到彩色**的深度（``depth_aligned_XX.png``）。

        对齐 = 把深度重投影到彩色像素网格：之后 ``d[y, x]`` 就是彩色像素 (x, y)
        的深度，不用再算外参。代价：值是重采样来的、边缘前景膨胀、空洞变多、
        视场被裁成彩色的 —— 所以**原始 ``depth_XX.png`` 一定同时保留**
        （要计量/反算 3D 点用原始 + 内参 + 外参；只是看图/粗查用对齐版）。
        """
        import cv2
        import numpy as np

        try:
            aligned = align.process(frameset)
            frame = aligned.get_depth_frame()
        except Exception as exc:  # noqa: BLE001 - 对齐失败不能影响原始数据
            self._log("WARN", f"第 {index} 帧对齐失败（只存原始深度）：{exc}")
            return
        if frame is None:
            self._log("WARN", f"第 {index} 帧没有对齐后的深度帧")
            return

        path = out_dir / f"depth_aligned_{index:02d}.png"
        self._write(path, np.asanyarray(frame.get_data()),
                    [int(cv2.IMWRITE_PNG_COMPRESSION), PNG_COMPRESSION])
        store["depth_aligned"].append(path)

    @staticmethod
    def _write(path: Path, image, params=None) -> None:
        """写图（失败直接抛 —— 半截文件比没有文件更坑）。"""
        import cv2

        ok = (cv2.imwrite(str(path), image, params) if params is not None
              else cv2.imwrite(str(path), image))
        if not ok:
            raise LocalD405Error(f"写图失败：{path}")

    @staticmethod
    def _intrinsics_dict(intrinsics) -> dict:
        """内参统一格式（彩色沿用的键名在 :meth:`_build_meta` 里再挑一次）。"""
        return {
            "fx": float(intrinsics.fx), "fy": float(intrinsics.fy),
            "ppx": float(intrinsics.ppx), "ppy": float(intrinsics.ppy),
            "model": str(intrinsics.model),
            "coeffs": [float(value) for value in intrinsics.coeffs],
            "w": int(intrinsics.width), "h": int(intrinsics.height),
        }

    def _build_meta(self, rs, profile, spec, fps: int, saved: int,
                    enabled: Sequence[str], files: dict) -> dict:
        """拼 meta.json。

        彩色沿用旧键名 ``color_intrinsics``（预览/采集的检出路径读它），
        另加 ``streams``（各流内参）、``depth_scale_m``、``extrinsics``
        （depth→color，米）与 ``files``（本目录里到底存了哪些图）。
        """
        width, height = spec
        device = profile.get_device()

        def info(key, fallback: str = "—") -> str:
            try:
                return str(device.get_info(key))
            except Exception:  # noqa: BLE001 - 个别固件不提供某些字段
                return fallback

        def stream_intrinsics(stream, index: int = 0):
            try:
                video = profile.get_stream(stream, index).as_video_stream_profile()
                return self._intrinsics_dict(video.get_intrinsics())
            except Exception:  # noqa: BLE001 - 没开的流取不到
                return None

        color = stream_intrinsics(rs.stream.color) or {}
        streams_meta = {"color": color}
        for name in enabled:
            if name == "depth":
                streams_meta["depth"] = stream_intrinsics(rs.stream.depth)
            else:
                streams_meta[name] = stream_intrinsics(rs.stream.infrared,
                                                       IR_INDEX.get(name, 0))

        meta = {
            "device": info(rs.camera_info.name),
            "serial": info(rs.camera_info.serial_number),
            "firmware": info(rs.camera_info.firmware_version),
            "stamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "color": {"w": int(width), "h": int(height), "fps": int(fps)},
            "frames": int(saved),
            "color_intrinsics": {key: color.get(key) for key in
                                 ("fx", "fy", "ppx", "ppy", "model", "coeffs")},
            "streams": streams_meta,
            "enabled_streams": ["color", *enabled],
            "files": {name: [Path(item).name for item in paths]
                      for name, paths in files.items()},
            "note": "手眼标定抓图（进程内直接 pyrealsense2）；彩色内参与本次分辨率"
                    "一一对应，勿与其它分辨率混用；深度是 16bit 原值 PNG（单位见 "
                    "depth_scale_m）；深度/红外只留档，不参与检出与解算",
        }
        if "depth" in enabled:
            try:
                meta["depth_scale_m"] = float(
                    device.first_depth_sensor().get_depth_scale())
            except Exception:  # noqa: BLE001
                meta["depth_scale_m"] = None
            try:  # depth→color 外参（要做对齐/投影时必须用它，单位米）
                depth_profile = profile.get_stream(rs.stream.depth) \
                    .as_video_stream_profile()
                color_profile = profile.get_stream(rs.stream.color) \
                    .as_video_stream_profile()
                extrinsics = depth_profile.get_extrinsics_to(color_profile)
                meta["extrinsics"] = {"depth_to_color": {
                    "rotation": [float(v) for v in extrinsics.rotation],
                    "translation_m": [float(v) for v in extrinsics.translation]}}
            except Exception:  # noqa: BLE001 - 外参取不到不影响存图
                pass
        if files.get("depth_aligned"):
            meta["derived"] = {"depth_aligned": {
                "from": "depth", "target": "color", "method": "rs.align",
                "note": "重投影到彩色视角的深度（逐像素与彩色对应）；值是重采样来的，"
                        "边缘会前景膨胀、空洞也更多 —— 计量请用原始 depth_*.png "
                        "配 streams.depth 内参与 extrinsics.depth_to_color"}}
        return meta
