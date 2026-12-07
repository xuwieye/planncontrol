# -*- coding: utf-8 -*-
"""⑤页最终法兰轨迹三维显示回归（无硬件，支持 offscreen）。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication  # noqa: E402

from ui.panels.reference_panel import ReferencePanel  # noqa: E402
from utils import transforms  # noqa: E402


def _matrices(points: np.ndarray) -> np.ndarray:
    result = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], len(points), axis=0)
    result[:, :3, 3] = points
    for index in range(len(result)):
        angle = np.deg2rad(index * 8.0)
        result[index, :3, :3] = np.array([
            [np.cos(angle), np.sin(angle), 0.0],
            [np.sin(angle), -np.cos(angle), 0.0],
            [0.0, 0.0, -1.0],
        ])
    return result


def main() -> int:
    app = QApplication.instance() or QApplication([])
    panel = ReferencePanel()
    panel.resize(1280, 820)
    assert panel.combo_orientation.currentData() == "base_negative_z"
    assert not panel.chk_reverse_normal.isEnabled()
    panel.combo_orientation.setCurrentIndex(
        panel.combo_orientation.findData("surface_normal"))
    assert panel.chk_reverse_normal.isEnabled()
    panel.combo_orientation.setCurrentIndex(
        panel.combo_orientation.findData("base_negative_z"))
    assert panel.params()["orientation_mode"] == "base_negative_z"

    axis = np.linspace(-0.15, 0.15, 12)
    gx, gy = np.meshgrid(axis, axis)
    source = np.column_stack([gx.ravel(), gy.ravel(),
                              0.02 * np.sin(gx.ravel() * 15.0)])
    reference_cloud = source + np.array([0.0, 0.0, 0.002])
    input_paths = [
        np.array([[-0.10, -0.04, 0.02], [0.0, -0.04, 0.03], [0.10, -0.04, 0.02]]),
        np.array([[-0.08, 0.05, 0.02], [0.08, 0.05, 0.02]]),
    ]
    panel.set_loaded({
        "source": {"xyz": source, "rgb": None, "unit": "m"},
        "reference": {"xyz": reference_cloud, "rgb": None, "unit": "m"},
        "trajectory": {"segments": input_paths},
    })
    panel.set_registration({
        "T_reference_from_base": np.eye(4),
        "T_base_from_reference": np.eye(4),
        "reference_aligned": reference_cloud,
        "source_points_used": source,
        "metrics": {"median_mm": 1.0, "p90_mm": 2.0, "within_10mm": 1.0},
    })
    assert panel.combo_view.currentData() == "overlay"

    flange_segments = [_matrices(path + np.array([0.0, 0.0, 0.04]))
                       for path in input_paths]
    all_matrices = np.concatenate(flange_segments, axis=0)
    trajectory = {
        "segments": [
            {
                "segment": index,
                "flange_matrices_base": matrices,
                "flange_poses": np.asarray([
                    transforms.matrix_to_pose(matrix) for matrix in matrices
                ]),
            }
            for index, matrices in enumerate(flange_segments)
        ],
        "flange_matrices": all_matrices,
    }
    panel.set_trajectory(trajectory)
    app.processEvents()

    assert panel.combo_view.currentData() == "flange"
    assert len(panel.cloud._paths) == len(flange_segments)
    assert panel.cloud._path_show_endpoints is True
    assert panel.cloud._path_colors == [(255, 214, 70)] * len(flange_segments)
    assert len(panel.cloud._frames) == len(all_matrices)
    assert panel.trajectory_table.table.rowCount() == len(all_matrices)
    for displayed, matrices in zip(panel.cloud._paths, flange_segments):
        np.testing.assert_allclose(displayed, matrices[:, :3, 3])

    panel.show()
    app.processEvents()
    screenshot = Path("/tmp/selftest_reference_panel.png")
    assert panel.grab().save(str(screenshot))
    print(f"PASS: final flange trajectory view ({len(all_matrices)} poses / "
          f"{len(flange_segments)} segments); screenshot={screenshot}")
    panel.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
