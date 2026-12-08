# -*- coding: utf-8 -*-
"""真机对账：``depth→color`` 外参该按**行主序**还是**列主序**读？（读盘上的样本，不需要相机）

背景（2026-09-23 真机发现）：④页采完点位会在 ``scan.json`` 里记一条 ``sdk_check_mm``
—— 拿 SDK 的 ``rs2_deproject_pixel_to_point`` + ``rs2_transform_point_to_point``
与 ``calib/cloud.py`` 自己的 numpy 链抽查对比。实测那次是 **中位 20.4mm / 最大 72.3mm**
（阈值 0.5mm）：说明两边对外参那 9 个数的理解不一致。

两种读法只差一个转置，但 0.36° 的外参在 1.4m 处就是 ~18mm：

* **行主序**：``R = rotation.reshape(3, 3)``（``calib/cloud.py`` 现在这么读）
* **列主序**：``R = rotation.reshape(3, 3).T``（librealsense ``rs2_extrinsics`` 文档写的是
  column-major，而 pyrealsense2 把原始 9 个数直接暴露出来）

本工具用 **SDK 自己**当仲裁：把样本 meta 里的 9 个数**按原样**塞进 ``rs.extrinsics``，
用 SDK 单点函数算一遍，再看两种读法哪个对得上。附带打印「深度主轴射线落在彩色图的位移」，
可与 2026-09-23 实测的「raw↔aligned 整体平移 5~6px」对表。

用法::

    python tools/check_color_chain.py                  # 用 stitch_data 里最新的样本对账
    python tools/check_color_chain.py --sample <目录>  # 指定 samples/scan_XXX 或整个会话目录
    python tools/check_color_chain.py --rebuild        # 按**当前代码**重算已采样本的点云（改完读法
                                                      # 就不用重采了：原始深度/彩色都在样本目录里）
    python tools/check_color_chain.py --rebuild --dry-run   # 只看会改成什么样，不写盘
    python tools/check_color_chain.py --selftest       # 干跑：验证仲裁逻辑能区分两种读法
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from calib import cloud  # noqa: E402
from calib.dataset import atomic_write_json  # noqa: E402
from utils import transforms  # noqa: E402


def _load_sample(sample_dir: Path) -> dict:
    """从样本目录读深度图 + ``scan.json`` 里的相机几何。"""
    sample_dir = Path(sample_dir)
    if not sample_dir.is_dir():
        raise SystemExit(f"不是目录：{sample_dir}")
    if not (sample_dir / "scan.json").exists():  # 允许直接给会话目录
        candidates = sorted((sample_dir / "samples").glob("scan_*/scan.json"))
        if not candidates:
            raise SystemExit(f"{sample_dir} 下没有样本（scan_*/scan.json）")
        sample_dir = candidates[0].parent
    payload = json.loads((sample_dir / "scan.json").read_text(encoding="utf-8"))
    camera = payload.get("camera") or {}
    streams = camera.get("streams") or {}
    depth_files = sorted(sample_dir.glob("depth_*.png"))
    if not depth_files:
        raise SystemExit(f"{sample_dir} 下没有 depth_*.png")
    return {"dir": sample_dir, "payload": payload, "camera": camera,
            "depth_intrinsics": streams.get("depth") or {},
            "color_intrinsics": streams.get("color") or {},
            "extrinsics": camera.get("extrinsics"),
            "depth_png": depth_files[0]}


def verdict(sample: dict, *, spot: int = 60, seed: int = 0) -> dict:
    """用 SDK 当仲裁，比较行主序 / 列主序两种读法。"""
    import pyrealsense2 as rs

    depth_intrinsics = sample["depth_intrinsics"]
    depth_rs = cloud.rs_intrinsics(depth_intrinsics)
    if depth_rs is None:
        raise SystemExit("深度内参不全，构造不出 SDK 内参对象（meta 里缺 streams.depth？）")
    payload = (sample["extrinsics"] or {}).get("depth_to_color") or {}
    numbers = payload.get("rotation")
    if not numbers or len(numbers) != 9:
        raise SystemExit("meta 里没有 depth_to_color.rotation（采集时外参就缺了）")
    translation = np.asarray(payload.get("translation_m") or [0.0, 0.0, 0.0], dtype=np.float64)

    # SDK 侧：**按原样**（不转置、不换序）塞进 rs.extrinsics —— 这就是设备约定
    extrinsic = rs.extrinsics()
    extrinsic.rotation = [float(value) for value in numbers]
    extrinsic.translation = [float(value) for value in translation]

    rotation_row = np.asarray(numbers, dtype=np.float64).reshape(3, 3)
    rotation_col = rotation_row.T

    depth = cloud.read_depth(sample["depth_png"])
    scale = float(sample["camera"].get("depth_scale_m") or cloud.DEFAULT_DEPTH_SCALE_M)
    rows, columns = np.nonzero(depth > 0)
    if rows.size == 0:
        raise SystemExit("深度图里没有有效像素")
    depths = depth[rows, columns].astype(np.float64) * scale
    rng = np.random.default_rng(seed)
    picks = rng.choice(rows.size, size=min(int(spot), rows.size), replace=False)

    distances, errors_row, errors_col = [], [], []
    for pick in picks:
        u, v, z = float(columns[pick]), float(rows[pick]), float(depths[pick])
        from_depth = np.asarray(rs.rs2_deproject_pixel_to_point(depth_rs, [u, v], z),
                                dtype=np.float64)
        sdk_color = np.asarray(rs.rs2_transform_point_to_point(extrinsic, from_depth),
                               dtype=np.float64)
        errors_row.append(float(np.linalg.norm(rotation_row @ from_depth + translation - sdk_color)))
        errors_col.append(float(np.linalg.norm(rotation_col @ from_depth + translation - sdk_color)))
        distances.append(float(np.linalg.norm(from_depth)))

    errors_row = np.asarray(errors_row) * 1000.0  # mm
    errors_col = np.asarray(errors_col) * 1000.0

    # 深度主轴射线（归一化坐标 (0,0,1)）落在彩色图的哪个像素：与实测 5~6px 对表
    predicted = {}
    for label, rotation in (("row", rotation_row), ("col", rotation_col)):
        point = rotation @ np.array([0.0, 0.0, 1.0]) + translation
        u = float(sample["color_intrinsics"].get("ppx", 0.0)) \
            + float(sample["color_intrinsics"].get("fx", 1.0)) * point[0] / point[2]
        v = float(sample["color_intrinsics"].get("ppy", 0.0)) \
            + float(sample["color_intrinsics"].get("fy", 1.0)) * point[1] / point[2]
        shift = (u - float(depth_intrinsics["ppx"]), v - float(depth_intrinsics["ppy"]))
        predicted[label] = {"u": round(u, 2), "v": round(v, 2),
                            "shift_px": (round(shift[0], 2), round(shift[1], 2)),
                            "shift_norm_px": round(float(np.hypot(*shift)), 2)}
    naive = (float(sample["color_intrinsics"].get("ppx", 0.0)) - float(depth_intrinsics["ppx"]),
             float(sample["color_intrinsics"].get("ppy", 0.0)) - float(depth_intrinsics["ppy"]))
    return {"count": int(errors_row.size),
            "median_distance_m": float(np.median(distances)),
            "row": {"median_mm": round(float(np.median(errors_row)), 4),
                    "max_mm": round(float(errors_row.max()), 4)},
            "col": {"median_mm": round(float(np.median(errors_col)), 4),
                    "max_mm": round(float(errors_col.max()), 4)},
            "predicted_shift_px": predicted,
            "naive_pp_difference_px": (round(naive[0], 2), round(naive[1], 2))}


def winner(result: dict) -> str:
    """哪个读法与 SDK 一致（误差小到浮点噪声量级）。"""
    return "col" if result["col"]["median_mm"] <= result["row"]["median_mm"] else "row"


def report(result: dict, sample_dir: Path) -> str:
    good = winner(result)
    name = {"col": "列主序（.reshape(3,3).T）", "row": "行主序（现状）"}[good]
    lines = [f"样本：{sample_dir}",
             f"抽查 {result['count']} 个有效像素 · 点到相机距离中位 {result['median_distance_m']:.2f} m",
             "",
             f"  行主序读法（calib/cloud.py 现状）：误差中位 {result['row']['median_mm']:.4f} mm"
             f" · 最大 {result['row']['max_mm']:.4f} mm",
             f"  列主序读法（reshape 后转置）  ：误差中位 {result['col']['median_mm']:.4f} mm"
             f" · 最大 {result['col']['max_mm']:.4f} mm",
             "",
             f"⇒ 与 SDK 一致的是 **{name}**（另一种读法误差中位 "
             f"{result['row' if good == 'col' else 'col']['median_mm']:.2f} mm）",
             "",
             "参考对表：深度主点射线在两种读法下落在彩色图的位置",
             f"  只算主点差（不含外参旋转）：Δ = {result['naive_pp_difference_px']} px",
             f"  行主序：Δ = {result['predicted_shift_px']['row']['shift_px']} px"
             f"（模长 {result['predicted_shift_px']['row']['shift_norm_px']}）",
             f"  列主序：Δ = {result['predicted_shift_px']['col']['shift_px']} px"
             f"（模长 {result['predicted_shift_px']['col']['shift_norm_px']}）",
             "  （2026-09-23 实测 raw↔aligned 整体平移约 5~6px）"]
    return "\n".join(lines)


def _median_depth(paths) -> np.ndarray:
    """多帧深度取中位（与 ``StitchRunner._median_depth`` 同一算法）。"""
    import cv2

    stack = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is not None and image.ndim == 2:
            stack.append(image)
    if not stack:
        raise SystemExit("深度帧一张都读不出来")
    if len(stack) == 1 or len({item.shape for item in stack}) > 1:
        return stack[0]
    return np.median(np.stack(stack).astype(np.float32), axis=0).astype(np.uint16)


def rebuild(session_dir: Path, *, dry_run: bool = False) -> list:
    """用样本里存的原始深度/彩色 + ``scan.json`` 里的几何，按**当前代码**重算点云。

    ``cloud_00.npz`` 先写、``scan.json`` 后写（沿用「json 是有效标志」的约定）。
    """
    session_dir = Path(session_dir)
    if not (session_dir / "samples").exists():
        session_dir = session_dir.parent.parent
    rows = []
    for folder in sorted((session_dir / "samples").glob("scan_*")):
        payload_path = folder / "scan.json"
        if not payload_path.exists():
            continue
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        camera = payload.get("camera") or {}
        streams = camera.get("streams") or {}
        color_files = sorted(folder.glob("color_*.jpg"))
        depth_files = sorted(folder.glob("depth_*.png"))
        if not color_files or not depth_files:
            rows.append((folder.name, None, None, "缺图，跳过"))
            continue
        size = camera.get("color") or {}
        median = _median_depth(depth_files)
        before = (payload.get("sdk_check_mm") or {}).get("median_mm")
        info = cloud.build_cloud(
            median, color_files[0],
            depth_intrinsics=streams.get("depth") or {},
            color_intrinsics=streams.get("color") or camera.get("color_intrinsics") or {},
            depth_scale_m=camera.get("depth_scale_m"), extrinsics=camera.get("extrinsics"),
            color_size=(int(size.get("w") or 0), int(size.get("h") or 0)),
            stride=int((payload.get("cloud") or {}).get("pixel_stride")
                       or config.STITCH_PIXEL_STRIDE),
            depth_range_m=(payload.get("cloud") or {}).get("depth_range_m")
            or config.STITCH_DEPTH_RANGE_M,
            on_log=lambda level, message: print(f"    [{level}] {message}"))
        check = cloud.spot_check_sdk(median, streams.get("depth") or {},
                                     camera.get("depth_scale_m"), camera.get("extrinsics"))
        after = None if check is None else check["median_mm"]
        if not dry_run:
            cloud.save_npz(folder / str((payload.get("cloud") or {}).get("file")
                                        or "cloud_00.npz"), info["xyz"], info["rgb"])
            payload["cloud"].update({
                "points": int(info["points"]), "frame": info["frame"],
                "extrinsics_source": info["extrinsics_source"],
                "color_lookup": info["color_lookup"],
                "depth_stats": info["depth_stats"],
            })
            payload["sdk_check_mm"] = check
            payload["rebuilt"] = (f"{time.strftime('%Y-%m-%d %H:%M:%S')} "
                                  "按当前 depth→color 约定重算（tools/check_color_chain.py）")
            atomic_write_json(payload_path, payload)  # json 最后写
        rows.append((folder.name, before, after, f"{info['points']:,} 点"))
    return rows


def build_selftest_sample(root: Path) -> dict:
    """造一个「外参按设备约定（列主序）存储」的合成样本，用来验证仲裁逻辑。"""
    import cv2

    rotation = transforms.rotation_matrix(0.0, np.radians(0.9), 0.0)  # 故意大一点更好分
    translation = np.array([0.02, -0.01, 0.005])
    intrinsics = {"fx": 400.0, "fy": 400.0, "ppx": 320.0, "ppy": 180.0,
                  "model": "distortion.brown_conrady", "coeffs": [0.0] * 5,
                  "w": 640, "h": 360}
    sample_dir = Path(root) / "samples" / "scan_001"
    sample_dir.mkdir(parents=True)
    depth = np.zeros((360, 640), dtype=np.uint16)
    depth[100:200, 200:400] = int(0.6 / cloud.DEFAULT_DEPTH_SCALE_M)  # 一块 0.6m 的平面
    cv2.imwrite(str(sample_dir / "depth_00.png"), depth)
    payload = {"camera": {
        "depth_scale_m": cloud.DEFAULT_DEPTH_SCALE_M,
        "streams": {"depth": intrinsics, "color": dict(intrinsics)},
        "extrinsics": {"depth_to_color": {
            # 设备约定 = 列主序：把真值 R 转置后拍平
            "rotation": rotation.T.reshape(-1).tolist(),
            "translation_m": translation.tolist()}}}}
    (sample_dir / "scan.json").write_text(json.dumps(payload), encoding="utf-8")
    return _load_sample(sample_dir)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="depth→color 外参 行/列主序 对账 + 重算已采点云（不需要相机）")
    parser.add_argument("--sample", default=None,
                        help="样本目录（samples/scan_XXX 或整个会话）；默认取 stitch_data 里最新的")
    parser.add_argument("--rebuild", action="store_true",
                        help="按当前代码重算会话里所有样本的点云并刷新 scan.json")
    parser.add_argument("--dry-run", action="store_true", help="配合 --rebuild：只看结果不写盘")
    parser.add_argument("--selftest", action="store_true",
                        help="干跑：验证仲裁逻辑能区分两种读法")
    args = parser.parse_args(argv)

    if args.selftest:
        with tempfile.TemporaryDirectory() as temporary:
            sample = build_selftest_sample(Path(temporary))
            result = verdict(sample)
            print(report(result, sample["dir"]))
            ok = winner(result) == "col" and result["row"]["median_mm"] > 5.0
            print(f"\n[{'OK  ' if ok else 'FAIL'}] 仲裁逻辑能区分列主序（真值）与行主序（差一个转置）")
            return 0 if ok else 1

    target = Path(args.sample) if args.sample else None
    if target is None:
        sessions = sorted(Path(config.STITCH_ROOT).glob("scan_*"))
        if not sessions:
            raise SystemExit(f"{config.STITCH_ROOT} 下还没有拼接会话")
        target = sessions[-1]
    sample = _load_sample(target)
    result = verdict(sample)
    print(report(result, sample["dir"]))

    if args.rebuild:
        print(f"\n按当前代码重算点云{'（预览，不写盘）' if args.dry_run else ''}：")
        rows = rebuild(sample["dir"], dry_run=bool(args.dry_run))
        for name, before, after, detail in rows:
            before_text = "—" if before is None else f"{before:.4f}mm"
            after_text = "—" if after is None else f"{after:.4f}mm"
            print(f"  {name}: SDK 对账 {before_text} → {after_text} · {detail}"
                  + ("（dry-run，没写盘）" if args.dry_run else ""))
        if rows and not args.dry_run:
            print("  已重写 cloud_00.npz + scan.json —— 回④页点「拼接」即为修正后的点云")
    return 0


if __name__ == "__main__":
    sys.exit(main())
