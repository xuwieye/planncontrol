"""Synthetic observation tests, no camera or arm."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'd405_handeye'))
from cleanbot_hardware.visual_surface import VisualSurface


def surface(kind='bowl', step=.002):
    t = np.arange(-.115, .115, step)
    x, y = np.meshgrid(t, t)
    z = {'bowl': 3.2*x*x + 2.5*y*y, 'plane': .27*x + .1*y, 'cylinder': 3.2*x*x}[kind]
    return np.column_stack((x.ravel(), y.ravel(), z.ravel()))


def base(points, pose):
    return points @ pose[:3, :3].T + pose[:3, 3]


class VisualSurfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pose = np.eye(4)
        cls.pose[:3, :3] = Rotation.from_euler('xyz', [1.9, -.7, 2.1]).as_matrix()
        cls.pose[:3, 3] = [.3, -.5, .2]
        cls.mesh = VisualSurface(base(surface(), cls.pose))

    def reject(self, result):
        json.dumps(result, allow_nan=False)
        self.assertFalse(result['valid'], result)
        self.assertTrue(result['reason'])
        self.assertEqual(result['offset_base_m'], [0., 0., 0.])

    def test_shift_sign_noise_brush_background_and_missing_sector(self):
        rng = np.random.default_rng(101)
        live = surface(step=.0023)
        live = live[live[:, 0] < .052] + [.0018, -.0012, -.0014]
        live += rng.normal(0., .00045, live.shape)
        brush = rng.uniform([-.018, -.018, -.05], [.018, .018, .05], (4000, 3))
        background = rng.uniform([-.1, -.1, .1], [.1, .1, .12], (4000, 3))
        result = self.mesh.estimate(base(np.vstack([live, brush, background]), self.pose), self.pose)
        json.dumps(result, allow_nan=False)
        self.assertTrue(result['valid'], result)
        offset = self.pose[:3, :3].T @ result['offset_base_m']
        np.testing.assert_allclose(offset, [.0018, -.0012, 0.], atol=.00020)
        self.assertLess(abs(offset[2]), 1e-12)
        self.assertAlmostEqual(result['normal_offset_mm'], -1.4, delta=.2)
        self.assertGreater(result['inliers'], 100)
        self.reject(self.mesh.estimate(base(brush, self.pose), self.pose))

    def test_normal_motion_never_becomes_xy(self):
        live = base(surface() + [0., 0., .003], self.pose)
        result = self.mesh.estimate(live, self.pose)
        self.assertTrue(result['valid'], result)
        np.testing.assert_allclose(result['offset_base_m'], [0., 0., 0.], atol=.00003)

    def test_degenerate_even_when_match_is_exact(self):
        for kind in ('plane', 'cylinder'):
            with self.subTest(kind=kind):
                cloud = base(surface(kind), self.pose)
                self.reject(VisualSurface(cloud).estimate(cloud, self.pose))

    def test_excess_motion_no_overlap_or_high_residual(self):
        rng = np.random.default_rng(889)
        for shift in ([.0048, 0., 0.], [.0028, .0028, -.002], [0., 0., -.05],
                      rng.normal(0., .003, surface().shape)):
            self.reject(self.mesh.estimate(base(surface() + shift, self.pose), self.pose))

    def test_invalid_evidence(self):
        for points in (None, [], [[0., 0., 0.]] * 500, [[np.nan, 1., 1.]] * 500):
            self.reject(self.mesh.estimate(points, self.pose))
            with self.assertRaises(ValueError):
                VisualSurface(points)
        for pose in (np.eye(4), np.diag([-1., 1., 1., 1.]), np.zeros((4, 4)), None):
            self.reject(self.mesh.estimate(base(surface(), self.pose), pose))


if __name__ == '__main__':
    unittest.main()
