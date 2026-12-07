#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""配准变体 A/B 干跑：现状 / ColorICP / 受限（先验）ICP / 特征加权 ICP。

**默认只读**（不写文件、不改现有流程）；加 ``--export`` 可把结果落成
PLY/预览图/README（同 ``edge_002-003`` 风格）：对每条边用四种方法各自精修 T_i→j，
再把同一套指标摆在一起，回答"换/加算法能不能改善切向滑动"。

* 现状     —— ``calib.register.register_pair``（20/8/3mm 多尺度 point-to-plane ICP）
* ColorICP —— Open3D ``registration_colored_icp``（颜色梯度进代价；需要点云带 rgb）
* 受限     —— 全档 ICP，但每档结束后把"相对初值的修正"投影回预算内
  （默认 5mm / 1°；用 axis-angle×α + t×α 的近似 SE(3) 缩放）
* 特征     —— 按局部曲率取前 ``--feature-top`` 比例的点做 source（平坦区不进代价）

指标（每边、每变体）：修正量、fit@8mm（``evaluate_registration``）、贴合度
（plane 中位/P90、<1/<2mm 占比、NN P90），以及现有闸（15mm/2°）的判定。

用法::

    python tools/compare_icp_variants.py                        # 最新会话、前 5 个样本、raw+lingbot
    python tools/compare_icp_variants.py --edge 2 3             # 只看一条边（样本序号）
    python tools/compare_icp_variants.py scan_xxx --indices 1 2 3 4
    python tools/compare_icp_variants.py --source lingbot --feature-top 0.3
    python tools/compare_icp_variants.py --edge 2 3 --export     # 还写出 PLY/预览图/README
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from calib import cloud, register, stitch  # noqa: E402
from utils import cloud_render  # noqa: E402

VARIANTS = ("现状", "ColorICP", "受限", "特征")

#: 变体 → 导出文件名（ASCII；arm = 机械臂初值参考）
FILE_OF = {"现状": "baseline", "ColorICP": "coloricp", "受限": "limited", "特征": "feature"}
HEAT_STOPS = np.array([0.0, 1.0, 2.0, 5.0, 10.0])
HEAT_PALETTE = np.array([[40, 80, 255], [0, 200, 220], [70, 215, 90],
                         [255, 215, 0], [255, 45, 45]], dtype=np.float64)


def heat_colors(dist_mm):
    """按「到目标的最近邻距离」上色（蓝 = 近 → 红 = 远，量程 0~10mm）。"""
    values = np.clip(np.asarray(dist_mm, dtype=np.float64), 0.0, 10.0)
    colors = np.empty((values.size, 3), dtype=np.float64)
    for channel in range(3):
        colors[:, channel] = np.interp(values, HEAT_STOPS, HEAT_PALETTE[:, channel])
    return colors.round().astype(np.uint8)


def export_edge(out_dir: Path, prefix: str, target_pts, source_pts, records,
                view_normal) -> list:
    """把一条边各方法的结果写成 PLY + 预览图 + README（同 edge_002-003 风格）。

    灰色 = 目标样本（原样不动），橙色 = 源样本（按各方法的位姿摆放）。
    ``records`` = ``[{"file","label","matrix","fix_mm","fix_deg","stats","before",
    "gate","note","name_i","name_j"}]``。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    target = np.asarray(target_pts, dtype=np.float64).reshape(-1, 3)
    source = np.asarray(source_pts, dtype=np.float64).reshape(-1, 3)
    gray = np.array([185, 185, 185], dtype=np.uint8)
    orange = np.array([255, 120, 30], dtype=np.uint8)
    written = []
    for record in records:
        moved = cloud.transform(source, record["matrix"])
        xyz = np.vstack([target, moved])
        rgb = np.vstack([np.tile(gray, (len(target), 1)),
                         np.tile(orange, (len(source), 1))])
        path = cloud.save_ply(out_dir / f"{prefix}{record['file']}.ply", xyz, rgb)
        written.append(path.name)
    # 预览图：同一相机、同一色标尺（跨方法可直接对比）
    camera = cloud_render.fit_camera(
        np.vstack([target] + [cloud.transform(source, record["matrix"])
                              for record in records]), fov_deg=45.0, margin=1.08)
    normal = np.asarray(view_normal, dtype=np.float64)
    yaw = math.degrees(math.atan2(normal[1], normal[0]))
    pitch = math.degrees(math.asin(float(np.clip(normal[2], -1.0, 1.0))))
    target_colors = np.tile(np.array([150, 150, 150], dtype=np.uint8), (len(target), 1))
    for record in records:
        moved = cloud.transform(source, record["matrix"])
        heat = heat_colors(cKDTree(target).query(moved, k=1, workers=-1)[0] * 1000.0)
        for view_index, (dyaw, dpitch) in enumerate(((0.0, 0.0), (90.0, -25.0)), start=1):
            camera.yaw_deg = yaw + dyaw
            camera.pitch_deg = float(np.clip(pitch + dpitch, -85.0, 85.0))
            a_img = cloud_render.render_points(target, target_colors, camera, (960, 720),
                                               point_size=2, background=(28, 30, 34))
            b_img = cloud_render.render_points(moved, heat, camera, (960, 720),
                                               point_size=2, background=(0, 0, 0))
            image = np.where(b_img.any(axis=2, keepdims=True), b_img, a_img)
            name = f"{prefix}preview_view{view_index}_{record['file']}.png"
            cv2.imwrite(str(out_dir / name), image[:, :, ::-1])
    lines = [
        f"edge {records[0]['name_i']} -> {records[0]['name_j']}",
        "gray = target (own frame, unmoved) · orange = source moved by each method",
        "PLY frame: target color-optical frame, meters",
        "files: arm=机械臂+手眼初值 | baseline=现状 | coloricp | limited=受限 | feature=特征",
        "preview: orange colored by NN distance to gray (blue<1mm -> red>=10mm), "
        "same camera & scale for all methods",
        "",
        "method      fix(mm/deg)       fit8(before->after)    "
        "plane(before->after)mm    P90(before->after)mm    "
        "<2mm(before->after)%    NN-P90(before->after)mm   闸",
    ]
    for record in records:
        before, stats = record["before"], record["stats"]
        gate = "超闸" if record["gate"] else "可采纳"
        note = f"   [{record['note']}]" if record.get("note") else ""
        lines.append(
            f"{record['label']:<11} {record['fix_mm']:7.2f}/{record['fix_deg']:6.3f}   "
            f"{before['fit']:.3f}->{stats['fit']:.3f}          "
            f"{before['plane_med']:6.2f}->{stats['plane_med']:6.2f}            "
            f"{before['plane_p90']:6.2f}->{stats['plane_p90']:6.2f}            "
            f"{before['plane_2']:5.1f}->{stats['plane_2']:5.1f}              "
            f"{before['nn_p90']:7.2f}->{stats['nn_p90']:7.2f}      {gate}{note}")
    text = "\n".join(lines) + "\n"
    (out_dir / f"{prefix}README.txt").write_text(text, encoding="utf-8")
    return written


# ====================================================================== 数据
def load_samples(session: Path, indices, source: str):
    """读样本（xyz + rgb + 法兰位姿）；坏样本跳过。"""
    samples = []
    for folder in sorted((session / "samples").glob("scan_*")):
        suffix = folder.name.split("_")[-1]
        idx = int(suffix) if suffix.isdigit() else 0
        if indices and idx not in indices:
            continue
        try:
            scan = json.loads((folder / "scan.json").read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not scan.get("flange_matrix"):
            continue
        name = (stitch.lingbot.LINGBOT_CLOUD_FILE if str(source).lower() == "lingbot"
                else (scan.get("cloud") or {}).get("file") or "cloud_00.npz")
        try:
            data = cloud.load_npz(folder / name)
        except Exception:  # noqa: BLE001
            continue
        samples.append({
            "name": folder.name, "index": idx,
            "xyz": np.asarray(data["xyz"], dtype=np.float64).reshape(-1, 3),
            "rgb": (None if "rgb" not in data
                    else np.asarray(data["rgb"], dtype=np.uint8).reshape(-1, 3)),
            "flange_matrix": scan["flange_matrix"],
        })
    return sorted(samples, key=lambda item: int(item["index"]))


def crop(sample, X, low, high):
    """按裁剪盒取点（与④页同一口径）；rgb 跟着掩码走。"""
    pose = np.asarray(sample["flange_matrix"], dtype=np.float64).reshape(4, 4)
    xyz = sample["xyz"]
    inside = cloud.box_mask(cloud.transform(xyz, pose @ X), low, high)
    rgb = None if sample["rgb"] is None else sample["rgb"][inside]
    return xyz[inside], rgb


def prepare_colored(points, rgb, settings, o3d):
    """体素 + 法线 + 颜色（colored ICP 用）。"""
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(points)))
    pcd.colors = o3d.utility.Vector3dVector(np.asarray(rgb, dtype=np.float64) / 255.0)
    if settings.voxel_m > 0:
        pcd = pcd.voxel_down_sample(float(settings.voxel_m))
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
        radius=float(settings.normal_radius_m), max_nn=int(settings.normal_max_nn)))
    return pcd


# ====================================================================== 变体
def run_baseline(src, tgt, init, settings, reg):
    matrix, _, _ = register.register_pair(src, tgt, init, settings, reg)
    return matrix


def run_colored(src, tgt, init, settings, reg):
    """逐档容错：某一档没有对应点就停在上一档的结果（并报告）。"""
    matrix = np.asarray(init, dtype=np.float64).copy()
    notes = []
    for distance in settings.scales_m:
        try:
            result = reg.registration_colored_icp(
                src, tgt, float(distance), matrix,
                reg.TransformationEstimationForColoredICP(),
                reg.ICPConvergenceCriteria(max_iteration=int(settings.max_iter)))
            matrix = np.asarray(result.transformation, dtype=np.float64)
        except Exception as exc:  # noqa: BLE001 - 干跑：某一档失败就停在这
            text = re.sub(r"\x1b\[[0-9;]*m", "", str(exc))  # 去 Open3D 的 ANSI 转义
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            detail = (lines[-1] if lines else "未知错误")[-64:]
            notes.append(f"{distance * 1000:g}mm 档失败（{detail}）")
            break
    return matrix, notes


def _se3_scale(matrix, init, alpha):
    """把"相对 init 的修正"按比例缩到 alpha（近似：轴角×α + 平移×α）。"""
    matrix = np.asarray(matrix, dtype=np.float64)
    if alpha >= 1.0:
        return matrix
    delta = matrix @ np.linalg.inv(np.asarray(init, dtype=np.float64))
    rotation, translation = delta[:3, :3], delta[:3, 3]
    rot = Rotation.from_matrix(rotation)
    rotvec = rot.as_rotvec()
    angle = float(np.linalg.norm(rotvec))
    if angle > 1e-12:
        scaled = Rotation.from_rotvec(rotvec / angle * angle * alpha).as_matrix()
    else:
        scaled = rotation
    out = np.eye(4)
    out[:3, :3] = scaled
    out[:3, 3] = translation * alpha
    return out @ np.asarray(init, dtype=np.float64)


def run_limited(src, tgt, init, settings, reg, budget_mm, budget_deg):
    """全档 point-to-plane ICP，但每档结束后把修正投影回预算内。"""
    matrix = np.asarray(init, dtype=np.float64).copy()
    for distance in settings.scales_m:
        result = reg.registration_icp(
            src, tgt, float(distance), matrix,
            reg.TransformationEstimationPointToPlane(),
            reg.ICPConvergenceCriteria(max_iteration=int(settings.max_iter)))
        candidate = np.asarray(result.transformation, dtype=np.float64)
        moved, turned = register.pose_delta(init, candidate)
        alpha = 1.0
        if moved > budget_mm:
            alpha = min(alpha, budget_mm / moved)
        if turned > budget_deg:
            alpha = min(alpha, budget_deg / turned)
        matrix = _se3_scale(candidate, init, float(max(0.0, min(1.0, alpha))))
    return matrix


def curvature_proxy(pcd, k: int = 13):
    """局部曲率代理：邻域点沿本点法向的偏移绝对均值（越大越"有棱角"）。"""
    points = np.asarray(pcd.points, dtype=np.float64)
    normals = np.asarray(pcd.normals, dtype=np.float64)
    k = int(min(k, len(points)))
    _, index = cKDTree(points).query(points, k=k, workers=-1)
    offsets = points[index] - points[:, None, :]
    return np.mean(np.abs(np.einsum("nkj,nj->nk", offsets, normals)), axis=1)


def run_feature(src, tgt, init, settings, reg, o3d, top_frac):
    """只用曲率最高的前 top_frac 点做 source 的 ICP（特征加权）。"""
    proxy = curvature_proxy(src)
    threshold = float(np.quantile(proxy, 1.0 - float(top_frac)))
    keep = np.where(proxy >= threshold)[0]
    if len(keep) < 300:
        keep = np.argsort(proxy)[-300:]
    feature = o3d.geometry.PointCloud()
    feature.points = o3d.utility.Vector3dVector(np.asarray(src.points)[keep])
    feature.normals = o3d.utility.Vector3dVector(np.asarray(src.normals)[keep])
    matrix, _, _ = register.register_pair(feature, tgt, init, settings, reg)
    return matrix, len(keep)


# ====================================================================== 指标
def measure(src, tgt, matrix, reg, fit_distance=0.008):
    """同一套指标：fit@8mm + 贴合度（B→A）。"""
    a, an = register.pcd_arrays(tgt)
    b, _ = register.pcd_arrays(src)
    if len(b) > 30000:
        b = b[np.random.default_rng(0).choice(len(b), 30000, replace=False)]
    moved = cloud.transform(b, matrix)
    distance, index = cKDTree(a).query(moved, k=1, workers=-1)
    plane = np.abs(np.einsum("ij,ij->i", an[index], moved - a[index]))
    fit = reg.evaluate_registration(src, tgt, float(fit_distance), np.asarray(matrix))
    return {
        "fit": float(fit.fitness),
        "plane_med": float(np.median(plane) * 1000.0),
        "plane_p90": float(np.percentile(plane, 90) * 1000.0),
        "plane_1": float(100 * np.mean(plane < 0.001)),
        "plane_2": float(100 * np.mean(plane < 0.002)),
        "nn_med": float(np.median(distance) * 1000.0),
        "nn_p90": float(np.percentile(distance, 90) * 1000.0),
    }


def resolve_session(arg):
    root = Path(config.STITCH_ROOT)
    sessions = sorted(item for item in root.glob("scan_*") if item.is_dir())
    if not sessions:
        return None
    if arg:
        wanted = str(arg)
        return next((item for item in sessions
                     if item.name == wanted or str(item) == wanted), None)
    return sessions[-1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="配准变体 A/B 干跑（只读）")
    parser.add_argument("session", nargs="?", help="会话目录或名字（默认最新）")
    parser.add_argument("--source", choices=("raw", "lingbot", "both"), default="both",
                        help="点云来源（默认两份都跑）")
    parser.add_argument("--indices", type=int, nargs="+", help="样本序号子集（默认前 5 个）")
    parser.add_argument("--edge", type=int, nargs=2, metavar=("I", "J"),
                        help="只看这一条边（样本序号；顺序即方向，"
                             "如 --edge 15 1 = scan_015 搬到 scan_001 系）")
    parser.add_argument("--budget-mm", type=float, default=5.0,
                        help="受限变体的平移预算（毫米）")
    parser.add_argument("--budget-deg", type=float, default=1.0,
                        help="受限变体的旋转预算（度）")
    parser.add_argument("--feature-top", type=float, default=0.30,
                        help="特征变体保留的曲率最高的点比例")
    parser.add_argument("--export", nargs="?", const="", metavar="DIR",
                        help="把每条边的各方法写成 PLY+预览图+README 到 DIR"
                             "（--export 不带 DIR = 自动写到会话目录 edge_<i>-<j>_variants/）")
    args = parser.parse_args(argv)

    session = resolve_session(args.session)
    if session is None:
        print(f"没有找到会话（{config.STITCH_ROOT}）")
        return 1
    meta = json.loads((session / "meta.json").read_text(encoding="utf-8"))
    handeye = meta.get("handeye") or {}
    if not handeye.get("X"):
        print(f"{session.name} 缺 handeye.X —— 先在③页求解并存盘")
        return 1
    X = np.asarray(handeye["X"], dtype=np.float64).reshape(4, 4)
    archive = stitch.load_roi(session)
    if archive is None:
        print(f"{session.name} 缺 roi.json —— 先在④页保存裁剪盒")
        return 1
    low, high = np.asarray(archive["low"]), np.asarray(archive["high"])
    o3d, reg = register.require_open3d()
    settings = register.RegisterSettings()

    if args.edge:
        indices = sorted({int(args.edge[0]), int(args.edge[1])})
    elif args.indices:
        indices = sorted({int(value) for value in args.indices})
    else:
        available = sorted(int(folder.name.split("_")[-1])
                           for folder in (session / "samples").glob("scan_*")
                           if folder.name.split("_")[-1].isdigit())
        indices = available[:5]

    print(f"会话：{session.name} · 样本：{indices} · 来源：{args.source}")
    print(f"参数：{settings.describe()}")
    print(f"变体预算：受限 {args.budget_mm:g}mm/{args.budget_deg:g}° · "
          f"特征 top {args.feature_top:.0%} · 闸 {settings.max_fix_mm:g}mm/"
          f"{settings.max_fix_deg:g}°\n")

    sources = ("raw", "lingbot") if args.source == "both" else (args.source,)
    for source in sources:
        samples = load_samples(session, set(indices), source)
        if len(samples) < 2:
            print(f"[{source}] 样本不足（{len(samples)} 个），跳过\n")
            continue
        if args.edge:
            # --edge I J：按给定顺序摆放（方向 = I→J；回环边 015→001 的方向有意义）
            pair = [int(args.edge[0]), int(args.edge[1])]
            samples.sort(key=lambda item: pair.index(int(item["index"]))
                         if int(item["index"]) in pair else len(pair))
        poses = [np.asarray(item["flange_matrix"], dtype=np.float64) @ X
                 for item in samples]
        has_rgb = all(item["rgb"] is not None for item in samples)

        usable, pcds, color_pcds, dense = [], {}, {}, {}
        for slot, item in enumerate(samples):
            points, rgb = crop(item, X, low, high)
            if len(points) < settings.min_points:
                continue
            usable.append(slot)
            dense[slot] = points
            pcds[slot] = register.prepare_pcd(points, settings, o3d)
            if has_rgb:
                color_pcds[slot] = prepare_colored(points, rgb, settings, o3d)
        if len(usable) < 2:
            print(f"[{source}] 盒内点数够的样本不足，跳过\n")
            continue

        edge_list = register.build_edges(len(usable), skip=settings.skip, loop=settings.loop)
        if args.edge:
            edge_list = [edge for edge in edge_list
                         if {samples[usable[edge[0]]]["index"],
                             samples[usable[edge[1]]]["index"]} == set(indices)]
        print(f"===== [{source}] {len(edge_list)} 条边"
              + ("" if has_rgb else "（无 rgb：ColorICP 跳过）") + " =====", flush=True)

        rows = {name: [] for name in VARIANTS}
        for first, second, kind, _uncertain in edge_list:
            i, j = usable[first], usable[second]
            init = register.relative_pose(poses, i, j)
            src, tgt = pcds[i], pcds[j]
            print(f"--- {samples[i]['name']}→{samples[j]['name']}（{kind}） ---")
            before = measure(src, tgt, np.asarray(init), reg)
            edge_records: list = []
            for name in VARIANTS:
                if name == "ColorICP" and not has_rgb:
                    print("  ColorICP  跳过（点云无 rgb）")
                    continue
                started = time.perf_counter()
                note = ""
                try:
                    if name == "现状":
                        matrix = run_baseline(src, tgt, init, settings, reg)
                    elif name == "ColorICP":
                        matrix, color_notes = run_colored(color_pcds[i], color_pcds[j],
                                                          init, settings, reg)
                        note = ("  " + "；".join(color_notes)) if color_notes else ""
                    elif name == "受限":
                        matrix = run_limited(src, tgt, init, settings, reg,
                                             args.budget_mm, args.budget_deg)
                    else:
                        matrix, kept = run_feature(src, tgt, init, settings, reg,
                                                   o3d, args.feature_top)
                        note = f" 特征点 {kept:,}"
                except Exception as exc:  # noqa: BLE001 - 干跑，失败只展示
                    print(f"  {name:<9} 运行失败：{exc}")
                    continue
                elapsed = time.perf_counter() - started
                moved, turned = register.pose_delta(init, matrix)
                stats = measure(src, tgt, matrix, reg)
                gate = moved > settings.max_fix_mm or turned > settings.max_fix_deg
                row = {
                    "fix_mm": float(moved), "fix_deg": float(turned), **stats,
                    "gate": bool(gate), "seconds": float(elapsed),
                    "d_plane": float(stats["plane_med"] - before["plane_med"]),
                    "d_p90": float(stats["plane_p90"] - before["plane_p90"]),
                    "d_fit": float(stats["fit"] - before["fit"]),
                }
                rows[name].append(row)
                edge_records.append({
                    "file": FILE_OF[name], "label": name, "matrix": np.asarray(matrix),
                    "fix_mm": float(moved), "fix_deg": float(turned), "stats": stats,
                    "before": before, "gate": bool(gate), "note": note.strip(),
                    "name_i": samples[i]["name"], "name_j": samples[j]["name"],
                })
                print(f"  {name:<9} 修正 {moved:7.2f}mm/{turned:6.3f}°  "
                      f"fit8 {before['fit']:.3f}→{stats['fit']:.3f}  "
                      f"plane {before['plane_med']:6.2f}→{stats['plane_med']:6.2f}  "
                      f"<2mm {before['plane_2']:4.1f}%→{stats['plane_2']:4.1f}%  "
                      f"P90 {before['plane_p90']:6.2f}→{stats['plane_p90']:6.2f}  "
                      f"NN-P90 {before['nn_p90']:6.2f}→{stats['nn_p90']:6.2f}  "
                      f"{'超闸' if gate else '可采纳'}{note}  ({elapsed:.1f}s)")
            if args.export is not None:
                view_normal = np.asarray(tgt.normals).mean(axis=0)
                if float(np.linalg.norm(view_normal)) < 1e-6:
                    view_normal = np.array([0.0, 0.0, 1.0])
                view_normal = view_normal / np.linalg.norm(view_normal)
                arm_record = {
                    "file": "arm", "label": "arm", "matrix": np.asarray(init),
                    "fix_mm": 0.0, "fix_deg": 0.0, "stats": before, "before": before,
                    "gate": False, "note": "机械臂+手眼初值",
                    "name_i": samples[i]["name"], "name_j": samples[j]["name"],
                }
                if args.export:
                    edge_dir = Path(args.export) / source
                else:
                    edge_dir = (session / f"edge_{samples[i]['index']:03d}-"
                                f"{samples[j]['index']:03d}_variants" / source)
                prefix = ("" if len(edge_list) == 1 else
                          f"{int(samples[i]['index']):03d}-{int(samples[j]['index']):03d}_")
                written = export_edge(edge_dir, prefix, dense[j], dense[i],
                                      [arm_record] + edge_records, view_normal)
                print(f"  已写入 {len(written)} 个 PLY + 预览图 + README → {edge_dir}")
            print(flush=True)

        print(f"===== 汇总 [{source}]：{len(edge_list)} 条边 =====")
        print(f"  {'变体':<9}{'中位修正mm':>10}{'超闸数':>7}{'fit8Δ中位':>11}"
              f"{'planeΔ中位mm':>13}{'P90Δ中位mm':>12}{'变好/变差边数':>15}{'用时s':>8}")
        for name in VARIANTS:
            items = rows[name]
            if not items:
                continue
            fix = float(np.median([item["fix_mm"] for item in items]))
            over = sum(1 for item in items if item["gate"])
            d_fit = float(np.median([item["d_fit"] for item in items]))
            d_plane = float(np.median([item["d_plane"] for item in items]))
            d_p90 = float(np.median([item["d_p90"] for item in items]))
            improved = sum(1 for item in items if item["d_plane"] <= -0.5)
            worsened = sum(1 for item in items if item["d_plane"] >= 0.5)
            seconds = float(np.sum([item["seconds"] for item in items]))
            print(f"  {name:<9}{fix:>10.2f}{over:>7}{d_fit:>+11.3f}{d_plane:>13.2f}"
                  f"{d_p90:>12.2f}{f'{improved}/{worsened}':>15}{seconds:>8.1f}")
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
