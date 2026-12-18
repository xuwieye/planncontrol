"""Regression checks for the Gemini optical model and camera-bound results."""

import tempfile
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "config.py").is_file():
    sys.path.insert(0, str(ROOT))

import config
from calib import cloud, handeye_validation, lingbot
from calib.dataset import SessionWriter
from calib.solver import SolveResult, save_result
from calib.stitch import ScanWriter, StitchError, StitchRunner, StitchSettings
from camera import OPENCV_DISTORTION, same_wrist_camera


class GeminiGeometry(unittest.TestCase):
    def setUp(self):
        self.camera = {"backend": config.GEMINI_BACKEND, "serial": "gemini-fixture"}
        self.intr = {"fx": 250., "fy": 240., "ppx": 160., "ppy": 120., "w": 320, "h": 240,
                     "model": OPENCV_DISTORTION,
                     "coeffs": [0.1, 0.02, 0.003, -0.001, 0.01, 0.05, 0.01, 0.002]}

    def test_rational_distortion_roundtrip(self):
        uv = np.array([[20., 30.], [300., 220.], [160., 120.]])
        depths = np.array([0.33, 0.7, 1.2])
        points = cloud.deproject_opencv(uv, depths, self.intr)
        pixels, valid, method = cloud.project_to_color(points, self.intr)
        self.assertEqual(method, "opencv")
        self.assertTrue(valid.all())
        np.testing.assert_allclose(pixels, uv, atol=2e-5)
        self.assertIsNone(cloud.rs_intrinsics(self.intr))

    def test_rgb_grid_uses_baseline_and_nearest_z(self):
        intr = dict(self.intr, coeffs=[0.] * 8)
        camera = {**self.camera, "streams": {"depth": intr}, "depth_scale_m": .001,
                  "extrinsics": {"depth_to_color": {
                      "rotation": cloud.rotation_to_device(np.eye(3)),
                      "translation_m": [-.024, 0., 0.]}}}
        raw = np.zeros((240, 320), dtype=np.uint16)
        raw[120, 160] = 500
        raw[120, 156] = 750
        grid = lingbot._gemini_color_depth(raw, camera, intr, 320, 240)
        self.assertEqual(np.count_nonzero(grid), 1)
        self.assertAlmostEqual(grid[120, 148], .5)
        with self.assertRaisesRegex(cloud.CloudError, "深度尺度"):
            cloud.depth_points(raw, intr, 0)

    def test_camera_identity_is_persisted_and_enforced(self):
        self.assertTrue(same_wrist_camera({}, {}))
        self.assertFalse(same_wrist_camera(self.camera, {"serial": self.camera["serial"]}))
        wrong = dict(self.camera, serial="different")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calib_writer = SessionWriter(root=root / "cal")
            calib_writer.set_camera({**self.camera, "color_intrinsics": self.intr})
            self.assertEqual(calib_writer.meta["camera"]["backend"], config.GEMINI_BACKEND)
            with self.assertRaisesRegex(ValueError, "相机与本标定会话"):
                calib_writer.set_camera(wrong)
            with self.assertRaisesRegex(ValueError, "内参"):
                calib_writer.set_camera({**self.camera, "color_intrinsics": dict(self.intr, w=640)})

            solved = SolveResult(session="gemini", session_dir=calib_writer.directory,
                                 X=np.eye(4), Y=np.eye(4), main_method="fixture", main_label="test",
                                 camera=self.camera)
            saved = cloud.load_handeye(save_result(solved))
            self.assertEqual(saved.camera, self.camera)
            stitch_writer = ScanWriter(root=root / "scan")
            stitch_writer.set_camera(self.camera)
            with self.assertRaisesRegex(StitchError, "相机与本拼接会话"):
                stitch_writer.set_camera({"serial": "old-realsense"})
            runner = StitchRunner(settings=StitchSettings(), camera=None, writer=stitch_writer)
            with self.assertRaisesRegex(StitchError, "所选手眼结果"):
                runner.stitch_all(cloud.Handeye(X=np.eye(4)), source="lingbot")
            with self.assertRaisesRegex(StitchError, "没有可用的点云样本"):
                runner.merge(saved)
            with self.assertRaisesRegex(handeye_validation.ValidationError, "相机不一致"):
                handeye_validation.evaluate(solved.to_dict(), {"meta": {"camera": wrong}})


if __name__ == "__main__":
    unittest.main()
