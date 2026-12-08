# -*- coding: utf-8 -*-
"""深度/红外画质对比：逐档 ``Visual Preset`` 拍同一场景，出并排图 + 统计。

**背景**（2026-09-21）：用户问「Orbbec 有投影仪模式，RealSense 有没有」——
实测本机 D405 **不提供投影开关**：``emitter_enabled`` / ``emitter_on_off`` /
``laser_power`` 一个都不支持（见 ``python tools/probe_links.py --options``），
这台没有可开的点阵投影仪。能影响「深度好不好看」的现成旋钮是
**Visual Preset**（D400 的深度预设：高精度 / 高密度 / 中等密度 …）与曝光/增益，
本工具把各档的差别拍出来、算出来，供选型与事后复现。

跑法（在 d405_handeye 目录，用 work 环境）::

    python tools/depth_quality.py                # 逐档 preset（0..设备支持的最大档）
    python tools/depth_quality.py --preset 1 4   # 只比这几档
    python tools/depth_quality.py --selftest     # 不碰相机：自检统计与拼图逻辑

产物（``preview/depth_quality_<时间戳>/``）::

    preset_<n>/color_00.jpg      参考图（当时看的什么场景）
    preset_<n>/ir_left_00.png    左红外 Y8
    preset_<n>/depth_00.png      原始深度 Z16（测量口径，尺度见 summary.json）
    preset_<n>/depth_vis_00.png  深度上色图（**判断「好不好看」看这张**）
    compare.png                  各档并排 + 数字（ASCII 标注，避免中文字体问题）
    summary.json                 每档指标 + 本次用的深度尺度/上色区间

指标口径（同场景相互比较，不需要地面真值）::

    有效%    深度非零像素占比（越多越「满」）
    中位mm   有效深度中位数（确认拍的是同一场景）
    时域mm   多帧之间同位置深度的中位差（越小越稳，反映噪声）
    纹理能量 左红外拉普拉斯方差（越大 = 纹理/光斑越锐；无投影时可当环境纹理强度）

注意：**本工具只用于「看」与选型**。手眼标定解算只用彩色图，深度不参与；
就算某档深度更好看，也不要据此改标定流程。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402

#: 每档抓几帧（多帧才有时域噪声指标）
DEFAULT_FRAMES = 3
#: 切预设后先丢几帧：预设会重建深度管线，且 IR 自动曝光要重新收敛
SETTLE_FRAMES = 15
#: 拼图里每格缩略图宽度（像素）；太大会存出巨图
TILE_W = 460
#: 等待一帧的超时（毫秒）
FRAME_TIMEOUT_MS = 5000
#: 切档后的等帧超时/重试次数：这里只想快失败（这档不行就跳过），不跟它磨
SETTLE_TIMEOUT_MS = 2000
SETTLE_TRIES = 2


# ====================================================================== 指标
def depth_to_vis(depth, scale_m: float, lo_m: float, hi_m: float):
    """把 Z16 原值深度画成 BGR 假彩色图（纯函数，好干跑）。

    ``lo_m/hi_m`` 是**所有档共用**的显示区间（米）—— 必须共用，
    否则各档各归一化，拼在一起没法比较。0 值（没测到）画成纯黑。
    """
    import cv2
    import numpy as np

    valid = depth > 0
    if not np.any(valid):
        return np.zeros((*depth.shape, 3), dtype="uint8")
    meters = depth.astype("float32") * float(scale_m)
    span = max(1e-6, float(hi_m) - float(lo_m))
    norm = np.clip((meters - float(lo_m)) / span, 0.0, 1.0)
    gray = (norm * 255.0).astype("uint8")
    vis = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    vis[~valid] = 0
    return vis


def frame_metrics(ir_frames, depth_frames, scale_m: float) -> dict:
    """一组同场景帧 → 指标（纯函数，不 import pyrealsense2，便于 --selftest）。"""
    import cv2
    import numpy as np

    ir_frames = [np.asarray(item) for item in ir_frames if item is not None]
    depth_frames = [np.asarray(item) for item in depth_frames if item is not None]
    out: dict = {"frames": len(depth_frames)}

    if depth_frames:
        first = depth_frames[0]
        out["valid_ratio"] = float(np.count_nonzero(first) / max(1, first.size))
        good = first[first > 0]
        out["median_m"] = float(np.median(good) * scale_m) if good.size else 0.0
        spread = []
        for other in depth_frames[1:]:
            both = (first > 0) & (other > 0)
            if np.any(both):
                diff = np.abs(other[both].astype("int32") - first[both].astype("int32"))
                spread.append(float(np.median(diff)) * scale_m * 1000.0)
        out["temporal_mm"] = float(np.mean(spread)) if spread else 0.0

    if ir_frames:
        out["ir_mean"] = float(np.mean([float(np.mean(f)) for f in ir_frames]))
        energies = [float(cv2.Laplacian(f, cv2.CV_64F).var()) for f in ir_frames]
        out["texture"] = float(np.mean(energies))
    return out


def shared_depth_range(depth_frames, scale_m: float, clip=(2.0, 98.0)) -> tuple:
    """所有档的有效深度取分位数 → 共用的上色区间（**米**），避免被个别野点拉爆。

    注意入参是 Z16 原值（原始单位），返回的是米 —— 这里必须乘 ``scale_m``。
    """
    import numpy as np

    merged = [f[f > 0] for f in depth_frames if f is not None and np.any(f > 0)]
    if not merged:
        return (0.10, 1.00)
    all_values = np.concatenate(merged).astype("float64")
    lo, hi = np.percentile(all_values, clip[0]), np.percentile(all_values, clip[1])
    if hi <= lo:
        hi = lo + 1.0 / max(scale_m, 1e-9)      # 深度完全均匀时给一个单位宽度
    return (float(lo) * scale_m, float(hi) * scale_m)


def compose_montage(rows, title: str) -> "object":
    """各档并排成一张图（纯函数）。

    :param rows: ``[{"label": str, "color": BGR|None, "ir": Y8|None,
        "depth_vis": BGR|None, "note": str}]``
    :returns: BGR 大图；标注一律 ASCII（cv2.putText 不支持中文，写汉字会变问号）
    """
    import cv2
    import numpy as np

    titles = ("color", "ir_left", "depth")
    header, footer = 34, 10
    tile_h = max(1, int(TILE_W * 9 / 16))
    row_h = tile_h + header
    width = TILE_W * len(titles)
    canvas = np.zeros((footer + 30 + row_h * len(rows), width, 3), dtype="uint8")
    cv2.putText(canvas, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)

    for index, row in enumerate(rows):
        top = footer + 30 + index * row_h
        cv2.putText(canvas, row.get("label", ""), (10, top + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        note = row.get("note", "")
        if note:
            cv2.putText(canvas, note, (max(10, int(width * 0.32)), top + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 220, 255), 1, cv2.LINE_AA)
        for column, key in enumerate(("color", "ir", "depth_vis")):
            tile = row.get(key)
            left = column * TILE_W
            if tile is None:
                continue
            if tile.ndim == 2:                       # Y8 红外 → 转 BGR 好拼
                tile = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
            canvas[top + header: top + header + tile_h,
                   left: left + TILE_W] = cv2.resize(tile, (TILE_W, tile_h),
                                                     interpolation=cv2.INTER_AREA)
    return canvas


# ====================================================================== 相机
def _open_pipeline(rs):
    """按采集同款组合开流（彩色 + 深度 + 左右红外），返回 (pipe, profile)。"""
    pipe = rs.pipeline()
    cfg = rs.config()
    width, height, fps = config.CAMERA_COLOR_W, config.CAMERA_COLOR_H, config.CAMERA_FPS
    cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    cfg.enable_stream(rs.stream.infrared, 1, width, height, rs.format.y8, fps)
    cfg.enable_stream(rs.stream.infrared, 2, width, height, rs.format.y8, fps)
    return pipe, pipe.start(cfg)


def _wait_frames(pipe, timeout_ms: int = FRAME_TIMEOUT_MS, tries: int = 3):
    """等一帧，超时重试；实在等不到返回 None。

    D405 偶发 "Frame didn't arrive"（config.py 里也记着这件事），
    切预设时更容易出现 —— 这里吃掉它，让工具能跳过这一档继续跑。
    """
    for attempt in range(max(1, tries)):
        try:
            return pipe.wait_for_frames(timeout_ms)
        except Exception as exc:  # noqa: BLE001 - 超时不当致命错误
            print(f"      ⚠ 等帧超时（第 {attempt + 1}/{tries} 次）：{exc}", flush=True)
    return None


def _grab(pipe, frames: int) -> dict:
    """连抓 frames 帧，返回 ``{"color": [...], "ir": [...], "depth": [...]}``（数组）。"""
    import numpy as np

    out: dict = {"color": [], "ir": [], "depth": []}
    for index in range(frames):
        frameset = _wait_frames(pipe)
        if frameset is None:
            print(f"      ⚠ 第 {index} 帧等不到，跳过", flush=True)
            continue
        color = frameset.get_color_frame()
        depth = frameset.get_depth_frame()
        ir = frameset.get_infrared_frame(1)
        if color and depth and ir:
            out["color"].append(np.asanyarray(color.get_data()))
            out["depth"].append(np.asanyarray(depth.get_data()))
            out["ir"].append(np.asanyarray(ir.get_data()))
        else:
            print(f"      ⚠ 第 {index} 帧不完整，跳过", flush=True)
    return out


def run_camera(args) -> int:
    import cv2
    import pyrealsense2 as rs

    out_root = Path(args.out) if args.out else (
        config.PREVIEW_DIR / f"depth_quality_{time.strftime('%Y%m%d_%H%M%S')}")
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"开流（{config.CAMERA_COLOR_W}×{config.CAMERA_COLOR_H}@"
          f"{config.CAMERA_FPS}：彩色 + 深度 + 左右红外）…", flush=True)
    pipe, profile = _open_pipeline(rs)
    try:
        warmed = 0
        for _ in range(SETTLE_FRAMES):          # 预热：等自动曝光稳定
            if _wait_frames(pipe, SETTLE_TIMEOUT_MS, SETTLE_TRIES) is None:
                break
            warmed += 1
        if warmed == 0:
            raise SystemExit("✖ 开流后一帧都等不到（相机被占用？USB 掉线？）")

        sensor = profile.get_device().first_depth_sensor()
        try:
            depth_scale = float(sensor.get_depth_scale())
        except Exception:  # noqa: BLE001
            depth_scale = 1e-4
        preset_option = getattr(rs.option, "visual_preset", None)
        if preset_option is None or not sensor.supports(preset_option):
            raise SystemExit("✖ 本机型不支持 visual_preset，无法做预设对比"
                             "（用 tools/probe_links.py --options 看它到底支持什么）")
        option_range = sensor.get_option_range(preset_option)
        lo, hi = int(round(option_range.min)), int(round(option_range.max))
        presets = args.preset or list(range(lo, hi + 1))
        clamped = [min(max(int(p), lo), hi) for p in presets]
        for given, fitted in zip(presets, clamped):
            if given != fitted:
                print(f"    ⚠ 预设 {given} 超出设备范围 {lo}..{hi}，按 {fitted} 算")
        presets = clamped
        print(f"深度尺度 {depth_scale:g} m/单位 · 预设共试 {presets}"
              f"（设备范围 {lo}..{hi}，当前 {int(sensor.get_option(preset_option))}）",
              flush=True)

        rows, collected, failed = [], {}, []
        last_good = None
        for preset in presets:
            try:
                sensor.set_option(preset_option, float(preset))
            except Exception as exc:  # noqa: BLE001 - 个别档可能设不进去
                print(f"  preset {preset}：设不进去（{exc}），跳过", flush=True)
                failed.append(preset)
                continue
            settled = 0
            for _ in range(SETTLE_FRAMES):      # 切档后等深度管线与曝光重新稳定
                if _wait_frames(pipe, SETTLE_TIMEOUT_MS, SETTLE_TRIES) is None:
                    break
                settled += 1
            if settled < SETTLE_FRAMES:
                print(f"  preset {preset}：切换后收不到帧（这档在当前分辨率/帧率下"
                      f"可能不可用），跳过", flush=True)
                failed.append(preset)
                if last_good is not None:       # 把流拉回上一档，别让后面跟着超时
                    try:
                        sensor.set_option(preset_option, float(last_good))
                        _wait_frames(pipe, SETTLE_TIMEOUT_MS, SETTLE_TRIES)
                    except Exception:  # noqa: BLE001
                        pass
                continue
            banks = _grab(pipe, args.frames)
            if not banks["depth"]:
                print(f"  preset {preset}：一帧都没抓到，跳过", flush=True)
                failed.append(preset)
                continue
            last_good = preset
            stats = frame_metrics(banks["ir"], banks["depth"], depth_scale)
            collected[preset] = (banks, stats)
            folder = out_root / f"preset_{preset}"
            folder.mkdir(parents=True, exist_ok=True)
            color_0 = (banks["color"] or [None])[0]
            ir_0 = (banks["ir"] or [None])[0]
            if color_0 is not None:
                cv2.imwrite(str(folder / "color_00.jpg"), color_0,
                            [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if ir_0 is not None:
                cv2.imwrite(str(folder / "ir_left_00.png"), ir_0,
                            [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
            cv2.imwrite(str(folder / "depth_00.png"), banks["depth"][0],
                        [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
            print(f"  preset {preset}：有效 {stats['valid_ratio']:.1%} · "
                  f"中位 {stats['median_m'] * 1000:.0f}mm · "
                  f"时域 {stats.get('temporal_mm', 0.0):.2f}mm · "
                  f"纹理 {stats.get('texture', float('nan')):.1f}", flush=True)

        if not collected:
            raise SystemExit("✖ 一档都没抓成，检查相机是否被占用")

        lo_m, hi_m = shared_depth_range([banks["depth"][0]
                                         for banks, _ in collected.values()],
                                        depth_scale)
        for preset, (banks, stats) in collected.items():
            vis = depth_to_vis(banks["depth"][0], depth_scale, lo_m, hi_m)
            cv2.imwrite(str(out_root / f"preset_{preset}" / "depth_vis_00.png"),
                        vis, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
            stats["preset"] = preset
            rows.append({
                "label": f"preset {preset}",
                "note": (f"valid {stats['valid_ratio']:.1%}   median "
                         f"{stats['median_m'] * 1000:.0f}mm   noise "
                         f"{stats.get('temporal_mm', 0.0):.2f}mm   "
                         f"texture {stats.get('texture', float('nan')):.1f}"),
                "color": (banks["color"] or [None])[0],
                "ir": (banks["ir"] or [None])[0],
                "depth_vis": vis})

        title = (f"D405 depth quality / preset compare   "
                 f"depth range {lo_m:.2f}-{hi_m:.2f} m (shared)   "
                 f"frames={args.frames}")
        cv2.imwrite(str(out_root / "compare.png"), compose_montage(rows, title),
                    [int(cv2.IMWRITE_PNG_COMPRESSION), 3])

        summary = {
            "stamp": out_root.name,
            "device": str(profile.get_device().get_info(rs.camera_info.name)),
            "serial": str(profile.get_device().get_info(rs.camera_info.serial_number)),
            "streams": f"{config.CAMERA_COLOR_W}x{config.CAMERA_COLOR_H}"
                       f"@{config.CAMERA_FPS}",
            "depth_scale_m": depth_scale,
            "vis_range_m": [lo_m, hi_m],
            "frames_per_preset": args.frames,
            "failed_presets": failed,
            "results": {str(preset): stats for preset, (_, stats) in collected.items()},
            "note": "只用于比较画质/选预设；标定解算只用彩色图，深度不参与。",
        }
        tmp = out_root / "summary.json.tmp"
        tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, out_root / "summary.json")

        best_valid = max(collected, key=lambda p: collected[p][1]["valid_ratio"])
        with_noise = [p for p in collected if collected[p][1].get("temporal_mm")]
        best_stable = min(with_noise, key=lambda p: collected[p][1]["temporal_mm"]) \
            if with_noise else None
        print(f"\n产物目录：{out_root}")
        print(f"并排图  ：{out_root / 'compare.png'}")
        if failed:
            print(f"注意：preset {failed} 没跑成（切档后收不到帧，见上面日志），"
                  f"没进对比图")
        print(f"本场景结论：有效像素最高 preset {best_valid}"
              f"（{collected[best_valid][1]['valid_ratio']:.1%}）"
              + (f" · 时域最稳 preset {best_stable}"
                 f"（{collected[best_stable][1]['temporal_mm']:.2f}mm）"
                 if best_stable is not None else ""))
    finally:
        try:
            pipe.stop()
        except Exception:  # noqa: BLE001
            pass
    return 0


# ==================================================================== 干跑自检
def run_selftest() -> int:
    """不碰相机：用合成数据验证统计口径与拼图逻辑。"""
    import numpy as np

    total = failures = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal total, failures
        total += 1
        failures += 0 if ok else 1
        print(f"  [{'OK  ' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))

    flat = np.full((240, 320), 100, "uint8")
    pattern = flat.copy()
    pattern[::8, ::8] = 220                     # 假装有投影点阵
    depth_a = np.full((240, 320), 5000, "uint16")
    depth_a[:, :80] = 0                         # 左边 1/4 是空洞
    depth_b = depth_a.copy()
    depth_b[depth_b > 0] += 20                  # 20 单位 = 2mm 抖动

    stats = frame_metrics([flat], [depth_a], 1e-4)
    check("有效像素比：左边 1/4 空洞 → 75%", abs(stats["valid_ratio"] - 0.75) < 1e-6,
          f"{stats['valid_ratio']:.3f}")
    check("中位深度：5000 单位 × 1e-4 = 0.5m", abs(stats["median_m"] - 0.5) < 1e-6,
          f"{stats['median_m']:.4f}")
    check("单帧时域噪声为 0", stats["temporal_mm"] == 0.0, str(stats["temporal_mm"]))

    stats2 = frame_metrics([flat, flat], [depth_a, depth_b], 1e-4)
    check("两帧差 20 单位 → 时域 2.00mm", abs(stats2["temporal_mm"] - 2.0) < 1e-6,
          f"{stats2['temporal_mm']:.3f}")
    check("点阵红外纹理能量 > 平场",
          frame_metrics([pattern], [depth_a], 1e-4)["texture"]
          > frame_metrics([flat], [depth_a], 1e-4)["texture"])

    lo, hi = shared_depth_range([depth_a, depth_b], 1e-4)
    check("共用上色区间换成米（不换单位的话图会全黑）",
          abs(lo - 0.5) < 1e-6 and 0.5 <= hi <= 0.51, f"[{lo:.4f}, {hi:.4f}] m")

    vis = depth_to_vis(depth_a, 1e-4, lo, hi)
    check("上色图：形状与描边", vis.shape == (240, 320, 3) and vis.dtype == np.uint8,
          str(vis.shape))
    check("上色图：空洞处画成纯黑", int(vis[:, :80].sum()) == 0)

    montage = compose_montage([
        {"label": "preset 0", "note": "valid 75%", "color": vis, "ir": pattern,
         "depth_vis": vis},
        {"label": "preset 1", "note": "valid 80%", "color": vis, "ir": flat,
         "depth_vis": None},
    ], "selftest title")
    check("拼图：两行三列拼得出来", montage.ndim == 3 and montage.shape[2] == 3
          and montage.shape[1] == TILE_W * 3, str(montage.shape))
    check("拼图：空白格（缺图）不会崩", int(montage[:, TILE_W * 2:].sum()) >= 0)

    print(f"\n{'PASS' if not failures else 'FAIL'}：{total} 项" +
          ("" if not failures else f"，{failures} 项不合格"))
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="深度/红外画质对比（逐档 Visual Preset；不动作业数据）")
    parser.add_argument("--preset", type=int, nargs="+", default=None,
                        help="只比这几档（默认：设备支持的全部档）")
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES,
                        help=f"每档抓几帧（默认 {DEFAULT_FRAMES}，多帧才有时域噪声）")
    parser.add_argument("--out", metavar="DIR", default=None,
                        help="产物目录（默认 preview/depth_quality_<时间戳>/）")
    parser.add_argument("--selftest", action="store_true",
                        help="不碰相机：用合成数据自检统计与拼图逻辑")
    args = parser.parse_args()
    if args.selftest:
        return run_selftest()
    if args.frames < 1:
        parser.error("--frames 至少 1")
    return run_camera(args)


if __name__ == "__main__":
    raise SystemExit(main())
