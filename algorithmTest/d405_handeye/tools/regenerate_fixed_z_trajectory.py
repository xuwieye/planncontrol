# -*- coding: utf-8 -*-
"""复用已有 registration.json，把原始 .poly 重新生成 Base -Z 法兰轨迹。

不重跑点云配准。覆盖前自动把旧 JSON/CSV 复制到输出目录的 backups 子目录。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from calib import realman_program as rp  # noqa: E402
from calib import reference_registration as rr  # noqa: E402


def parser() -> argparse.ArgumentParser:
    output = Path(config.REFERENCE_OUTPUT_ROOT)
    cli = argparse.ArgumentParser(
        description="复用已有配准矩阵，重新生成法兰 Z=Base -Z 的轨迹")
    cli.add_argument("--registration", default=str(output / "registration.json"))
    cli.add_argument("--trajectory", default=str(config.REFERENCE_TRAJECTORY))
    cli.add_argument("--settings-from", default=str(output / "flange_trajectory.json"),
                     help="保留旧轨迹的重采样/退让/TCP 参数")
    cli.add_argument("--output", default=str(output), help="输出目录")
    cli.add_argument("--trajectory-unit", choices=("auto", "m", "mm"), default="auto")
    cli.add_argument("--z-tolerance-deg", type=float, default=1e-6)
    return cli


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    registration_path = Path(args.registration).expanduser().resolve()
    settings_path = Path(args.settings_from).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if not registration_path.is_file():
        raise SystemExit(f"配准结果不存在：{registration_path}")
    registration = json.loads(registration_path.read_text(encoding="utf-8-sig"))
    matrix = rr.validate_rigid_matrix(
        registration.get("T_base_from_reference"), "T_base_from_reference")
    poly = rr.load_poly(args.trajectory, unit=args.trajectory_unit)

    old_settings = {}
    if settings_path.is_file():
        old_payload = json.loads(settings_path.read_text(encoding="utf-8-sig"))
        old_settings = dict(old_payload.get("settings") or {})
    tcp = old_settings.get("tcp_pose", config.REFERENCE_TRAJECTORY_TCP_POSE)
    if not isinstance(tcp, (list, tuple)) or len(tcp) < 6:
        raise SystemExit("旧轨迹 settings.tcp_pose 不是 6 个数")
    settings = rr.TrajectorySettings(
        resample_m=max(0.0, float(old_settings.get(
            "resample_m", config.REFERENCE_TRAJECTORY_RESAMPLE_M))),
        normal_k=max(6, int(old_settings.get(
            "normal_k", config.REFERENCE_TRAJECTORY_NORMAL_K))),
        standoff_m=float(old_settings.get(
            "standoff_m", config.REFERENCE_TRAJECTORY_STANDOFF_M)),
        orientation_mode="base_negative_z",
        reverse_normal=False,
        tcp_pose=tuple(float(value) for value in tcp[:6]),
    )

    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup = output / "backups" / f"before_fixed_z_regenerate_{stamp}"
    backed_up = []
    for name in ("flange_trajectory.json", "flange_trajectory.csv"):
        current = output / name
        if current.is_file():
            backup.mkdir(parents=True, exist_ok=True)
            shutil.copy2(current, backup / name)
            backed_up.append(str(backup / name))
    if backed_up:
        print(f"[BACKUP] {backup}")

    trajectory = rr.build_flange_trajectory(
        poly["segments"], np.empty((0, 3), dtype=np.float64), matrix,
        settings=settings)
    files = rr.export_flange_trajectory(output, trajectory, matrix)
    records, _info = rp.load_flange_trajectory(files["flange_json"])
    deviation = rp.validate_base_negative_z(records, args.z_tolerance_deg)
    print(f"[OK] 已生成 {len(records)} 点 / {len(poly['segments'])} 段")
    print(f"[OK] 法兰 Z 朝 Base -Z，最大偏差 {deviation:.9f}°")
    print(f"[OK] JSON: {files['flange_json']}")
    print(f"[OK] CSV : {files['flange_csv']}")
    print("[INFO] 保留参数："
          f"resample={settings.resample_m * 1000:.3f}mm · "
          f"standoff={settings.standoff_m * 1000:.3f}mm · "
          f"TCP={list(settings.tcp_pose)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
