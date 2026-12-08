# -*- coding: utf-8 -*-
"""⑤ 基准配准与法兰轨迹的无硬件回归测试。"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calib import reference_registration as rr  # noqa: E402
from utils import transforms  # noqa: E402


def rotation_error_deg(actual: np.ndarray, expected: np.ndarray) -> float:
    delta = actual[:3, :3] @ expected[:3, :3].T
    cosine = np.clip((np.trace(delta) - 1.0) / 2.0, -1.0, 1.0)
    return math.degrees(math.acos(float(cosine)))


def main() -> int:
    rng = np.random.default_rng(20261014)
    x = rng.uniform(-0.22, 0.31, 4500)
    y = rng.uniform(-0.18, 0.24, 4500)
    z = 0.10 + 0.13 * x * x + 0.08 * y + 0.035 * np.sin(13.0 * x) * np.cos(9.0 * y)
    reference = np.column_stack([x, y, z])
    true_matrix = transforms.pose_to_matrix([0.42, -0.33, 0.21,
                                              math.radians(8.0),
                                              math.radians(-13.0),
                                              math.radians(29.0)])
    source = rr.transform_points(reference, true_matrix)
    source += rng.normal(0.0, 0.00025, source.shape)
    initial = transforms.pose_to_matrix([0.424, -0.336, 0.214,
                                         math.radians(8.8),
                                         math.radians(-12.0),
                                         math.radians(28.0)])

    trajectory = [reference[np.argsort(reference[:, 0])][600:1150:50],
                  reference[np.argsort(reference[:, 1])][2600:3150:50]]

    with tempfile.TemporaryDirectory(prefix="reference_reg_") as temporary:
        root = Path(temporary)
        np.savez_compressed(root / "source.npz", xyz=source.astype(np.float32))
        np.savetxt(root / "reference.xyz", reference, fmt="%.9f")
        rr.save_poly(root / "trajectory.poly", trajectory)
        loaded = rr.load_inputs(root / "source.npz", root / "reference.xyz",
                                root / "trajectory.poly")
        assert len(loaded["trajectory"]["segments"]) == 2
        assert loaded["trajectory"]["points"] == sum(len(item) for item in trajectory)

        settings = rr.RegistrationSettings(
            voxel_m=0.008, normal_radius_m=0.025, feature_radius_m=0.045,
            global_distance_m=0.025, icp_scales_m=(0.025, 0.012, 0.005),
            max_iter=80, min_points=100, use_global=False)
        # 旧路径仍要能用：初值方向是 reference→base。
        registration = rr.register_clouds(
            loaded["source"], loaded["reference"], settings=settings,
            initial_transform=initial)
        translation_mm = float(np.linalg.norm(
            registration["T_base_from_reference"][:3, 3] - true_matrix[:3, 3]) * 1000.0)
        rotation_deg = rotation_error_deg(registration["T_base_from_reference"], true_matrix)
        assert translation_mm < 2.0, translation_mm
        assert rotation_deg < 0.5, rotation_deg
        assert registration["metrics"]["median_mm"] < 1.0

        # 新路径：持久化的手动初值方向相反，是 D405/base→reference；
        # 内核必须先搬 D405，再在 reference 系 ICP，最后同时返回双向矩阵。
        manual_path = root / "manual_alignment.json"
        rr.save_manual_alignment(
            manual_path, transforms.invert(initial),
            source_path=str(root / "source.npz"),
            reference_path=str(root / "reference.xyz"),
            source_roi_base_m=[source.min(axis=0), source.max(axis=0)],
            note="synthetic")
        manual_data = rr.load_manual_alignment(manual_path)
        assert manual_data["configured"] is True
        assert np.allclose(manual_data["source_roi_base_m"],
                           [source.min(axis=0), source.max(axis=0)])
        assert np.allclose(rr.pose_mm_deg_to_matrix(manual_data["pose_mm_deg"]),
                           manual_data["matrix"], atol=1e-9)
        registration = rr.register_clouds(
            loaded["source"], loaded["reference"], settings=settings,
            manual_transform_reference_from_base=manual_data["matrix"])
        assert registration["mode"] == "manual_initial_icp"
        translation_mm = float(np.linalg.norm(
            registration["T_base_from_reference"][:3, 3] - true_matrix[:3, 3]) * 1000.0)
        rotation_deg = rotation_error_deg(registration["T_base_from_reference"], true_matrix)
        assert translation_mm < 2.0, translation_mm
        assert rotation_deg < 0.5, rotation_deg
        assert np.allclose(registration["T_reference_from_base"]
                           @ registration["T_base_from_reference"], np.eye(4), atol=1e-8)

        trajectory_result = rr.build_flange_trajectory(
            loaded["trajectory"]["segments"], loaded["reference"]["xyz"],
            registration["T_base_from_reference"],
            settings=rr.TrajectorySettings(normal_k=24, standoff_m=0.004,
                                             tcp_pose=(0.0, 0.0, 0.035, 0.0, 0.0, 0.0)))
        assert trajectory_result["count"] == sum(len(item) for item in trajectory)
        assert all(transforms.is_rotation(matrix)
                   for matrix in trajectory_result["flange_matrices"])
        flange_z = trajectory_result["flange_matrices"][:, :3, 2]
        np.testing.assert_allclose(
            flange_z, np.repeat([[0.0, 0.0, -1.0]], len(flange_z), axis=0), atol=1e-10)
        assert trajectory_result["orientation_mode"] == "base_negative_z"

        # 非零 TCP（含旋转）也不能破坏“最终法兰 Z 朝 Base -Z”的约束；同时工具/法兰
        # 必须仍严格满足 T_base<-tool = T_base<-flange · T_flange<-tool。
        rotated_tcp = (0.012, -0.008, 0.035, 0.2, -0.1, 0.3)
        fixed_with_tcp = rr.build_flange_trajectory(
            loaded["trajectory"]["segments"], loaded["reference"]["xyz"],
            registration["T_base_from_reference"],
            settings=rr.TrajectorySettings(
                normal_k=24, standoff_m=0.004,
                orientation_mode="base_negative_z", tcp_pose=rotated_tcp))
        tcp_matrix = transforms.pose_to_matrix(rotated_tcp)
        np.testing.assert_allclose(
            fixed_with_tcp["flange_matrices"][:, :3, 2],
            np.repeat([[0.0, 0.0, -1.0]], fixed_with_tcp["count"], axis=0),
            atol=1e-10)
        np.testing.assert_allclose(
            fixed_with_tcp["tool_matrices"],
            fixed_with_tcp["flange_matrices"] @ tcp_matrix, atol=1e-10)

        surface_mode = rr.build_flange_trajectory(
            loaded["trajectory"]["segments"], loaded["reference"]["xyz"],
            registration["T_base_from_reference"],
            settings=rr.TrajectorySettings(
                normal_k=24, orientation_mode="surface_normal"))
        assert surface_mode["orientation_mode"] == "surface_normal"
        assert all(transforms.is_rotation(matrix)
                   for matrix in surface_mode["flange_matrices"])

        exported = rr.export_results(
            root / "output", source=loaded["source"], reference=loaded["reference"],
            registration=registration, trajectory=trajectory_result,
            reference_segments=loaded["trajectory"]["segments"])
        expected = {"registration", "aligned_reference", "trajectory_base_poly",
                    "flange_json", "flange_csv"}
        assert expected == set(exported["files"])
        assert all(Path(path).is_file() for path in exported["files"].values())

    print(f"PASS ⑤ synthetic registration: translation={translation_mm:.3f}mm "
          f"rotation={rotation_deg:.4f}deg median={registration['metrics']['median_mm']:.3f}mm")
    print("PASS manual base->reference config/load/refine/inverse convention")
    print("PASS poly load/save, Base -Z flange constraint, TCP chain, surface-normal fallback")
    print("PASS trajectory frames and five exported files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
