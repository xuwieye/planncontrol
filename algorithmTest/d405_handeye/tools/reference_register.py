# -*- coding: utf-8 -*-
"""命令行执行⑤页同一套基准云配准、法兰轨迹生成与导出。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from calib import reference_registration as rr  # noqa: E402


def parser() -> argparse.ArgumentParser:
    latest = rr.discover_latest_merged()
    cli = argparse.ArgumentParser(
        description="D405/base 拼接云 ↔ 数采基准云配准，并生成法兰几何轨迹")
    cli.add_argument("--source", default=str(latest or ""), help="Base 点云或④单帧 scan.json")
    cli.add_argument("--handeye", help="未绑定手眼的④单帧所用 result.json")
    cli.add_argument("--reference", default=str(config.REFERENCE_CLOUD), help="数采基准点云")
    cli.add_argument("--trajectory", default=str(config.REFERENCE_TRAJECTORY), help="基准系 .poly")
    cli.add_argument("--output", default=str(config.REFERENCE_OUTPUT_ROOT), help="输出目录")
    cli.add_argument("--source-unit", choices=("auto", "m", "mm"), default="auto")
    cli.add_argument("--reference-unit", choices=("auto", "m", "mm"), default="auto")
    cli.add_argument("--voxel-mm", type=float, default=config.REFERENCE_REG_VOXEL_M * 1000.0)
    cli.add_argument("--normal-radius-mm", type=float)
    cli.add_argument("--feature-radius-mm", type=float)
    cli.add_argument("--icp-voxels-mm", type=float, nargs='+')
    cli.add_argument("--icp-normal-radii-mm", type=float, nargs='+')
    cli.add_argument("--icp-scales-mm", type=float, nargs='+')
    cli.add_argument("--icp-iterations", type=int, nargs='+')
    cli.add_argument("--global-distance-mm", type=float,
                     default=config.REFERENCE_REG_GLOBAL_DISTANCE_M * 1000.0)
    cli.add_argument("--ransac-iter", type=int, default=config.REFERENCE_REG_RANSAC_ITER)
    cli.add_argument("--roi", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
                     help="D405/base 源云裁剪盒，单位米")
    cli.add_argument("--initial-json", help="已有 registration.json，作为粗配准候选初值")
    cli.add_argument("--manual-config", default=str(config.REFERENCE_MANUAL_ALIGNMENT),
                     help="T_reference_from_base 手动粗对齐 JSON")
    cli.add_argument("--manual-pose", type=float, nargs=6,
                     metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
                     help="覆盖 JSON 的 base→reference 初值：XYZ(mm)+RXYZ(deg)")
    cli.add_argument("--no-manual", action="store_true",
                     help="忽略手动初值，改走 FPFH 自动全局配准")
    cli.add_argument("--resample-mm", type=float, default=0.0)
    cli.add_argument("--standoff-mm", type=float, default=0.0)
    cli.add_argument("--normal-k", type=int, default=config.REFERENCE_TRAJECTORY_NORMAL_K)
    cli.add_argument("--orientation-mode",
                     choices=("base_negative_z", "surface_normal"),
                     default=config.REFERENCE_TRAJECTORY_ORIENTATION_MODE,
                     help="法兰姿态：默认固定 Base -Z；或沿点云表面法向")
    cli.add_argument("--reverse-normal", action="store_true")
    cli.add_argument("--tcp", type=float, nargs=6, default=(0, 0, 0, 0, 0, 0),
                     metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
                     help="T_flange<-tool，前三项 mm、后三项 deg")
    cli.add_argument("--matrix-only", action="store_true", help="不生成法兰轨迹")
    return cli


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    if not args.source:
        raise SystemExit("没有找到 D405 merged.npz，请用 --source 指定")
    trajectory_path = None if args.matrix_only else args.trajectory
    data = rr.load_inputs(args.source, args.reference, trajectory_path,
                          source_unit=args.source_unit,
                          reference_unit=args.reference_unit, handeye_path=args.handeye)
    settings = rr.RegistrationSettings.from_params({
        "voxel_mm": args.voxel_mm,
        "normal_radius_mm": args.normal_radius_mm,
        "feature_radius_mm": args.feature_radius_mm,
        "icp_voxels_mm": args.icp_voxels_mm,
        "icp_normal_radii_mm": args.icp_normal_radii_mm,
        "icp_scales_mm": args.icp_scales_mm,
        "icp_iterations": args.icp_iterations,
        "global_distance_mm": args.global_distance_mm,
        "ransac_iter": args.ransac_iter,
    })
    roi = [args.roi[:3], args.roi[3:]] if args.roi else None
    initial = None
    if args.initial_json:
        initial = json.loads(Path(args.initial_json).read_text(encoding="utf-8"))[
            "T_base_from_reference"]
    manual = None
    if not args.no_manual:
        if args.manual_pose is not None:
            manual = rr.pose_mm_deg_to_matrix(args.manual_pose)
        elif args.manual_config and Path(args.manual_config).is_file():
            manual_data = rr.load_manual_alignment(args.manual_config)
            if manual_data["configured"]:
                manual = manual_data["matrix"]
            else:
                print(f"[WARN] 手动配置还是 configured=false 模板，改走自动全局配准："
                      f"{args.manual_config}", flush=True)
    result = rr.register_clouds(
        data["source"], data["reference"], settings=settings, source_roi=roi,
        initial_transform=initial,
        manual_transform_reference_from_base=manual,
        on_progress=lambda percent, text: print(f"[{percent:3d}%] {text}", flush=True),
        on_log=lambda level, text: print(f"[{level}] {text}", flush=True))
    trajectory = None
    segments = data["trajectory"]["segments"] if data.get("trajectory") else None
    if segments:
        trajectory = rr.build_flange_trajectory(
            segments, data["reference"]["xyz"], result["T_base_from_reference"],
            settings=rr.TrajectorySettings.from_params({
                "resample_mm": args.resample_mm,
                "standoff_mm": args.standoff_mm,
                "normal_k": args.normal_k,
                "orientation_mode": args.orientation_mode,
                "reverse_normal": args.reverse_normal,
                "tcp_pose": args.tcp,
            }))
    exported = rr.export_results(
        args.output, source=data["source"], reference=data["reference"],
        registration=result, trajectory=trajectory, reference_segments=segments)
    print("\nT_reference_from_base =")
    for row in result["T_reference_from_base"]:
        print("  " + " ".join(f"{value:+.9f}" for value in row))
    print("\nT_base_from_reference =")
    for row in result["T_base_from_reference"]:
        print("  " + " ".join(f"{value:+.9f}" for value in row))
    print("metrics =", result["metrics"])
    print("trajectory poses =", 0 if trajectory is None else trajectory["count"])
    print("output =", exported["directory"])
    print("finished =", time.strftime("%Y-%m-%d %H:%M:%S"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
