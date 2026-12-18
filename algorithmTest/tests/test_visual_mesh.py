"""Post-run visual comparison fixtures. No camera, robot, or files required."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'd405_handeye'))
from camera import OPENCV_DISTORTION
from calib.reference_observations import DepthView
from cleanbot_hardware import visual_mesh as vm


def scene(offset=.002):
    # Two identical rectangles. The farther one is fully occluded.
    face = np.array([[-.18, -.13, 0.], [.18, -.13, 0.], [.18, .13, 0.], [-.18, .13, 0.]])
    mesh = dict(xyz=np.vstack((face, face + [0, 0, .10])),
                triangles=np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]]))
    intr = dict(fx=135., fy=135., ppx=60., ppy=45., w=120, h=90,
                model=OPENCV_DISTORTION, coeffs=[0.] * 5)
    depth = np.full((90, 120), .5 + offset, dtype=np.float32)
    view = DepthView('test', np.eye(4), intr, depth, (.15, 1.5))
    initial = np.eye(4)
    initial[2, 3] = .5
    path = np.array([[x, 0., .5] for x in np.linspace(-.04, .04, 30)])
    return mesh, initial, [view], path


class PlaneMatcher(vm._ReviewMatcher):
    """Analytic front rectangle substitutes only for the Open3D geometry calls."""
    def _scene(self, triangles):
        return None

    def _cast(self, origins, directions):
        d = -origins[2] / directions[:, 2]
        hit = origins + d[:, None] * directions
        d[np.any(np.abs(hit[:, :2]) > [.18, .13], axis=1)] = np.inf
        return d, np.zeros(len(d), dtype=int)

    def _closest(self, scene, points):
        surface = np.clip(points, [-.18, -.13, 0.], [.18, .13, 0.])
        return surface, np.tile([0., 0., 1.], (len(points), 1)), np.zeros(len(points), dtype=int)

    def _downsample(self, points, voxel, normal_radius):
        return points.copy(), np.tile([0., 0., 1.], (len(points), 1))


class LightweightTests(unittest.TestCase):
    def setUp(self):
        for guard in (patch.object(vm.rr, 'require_open3d', return_value=(None, None)),
                      patch.object(vm, '_ReviewMatcher', PlaneMatcher)):
            guard.start()
            self.addCleanup(guard.stop)

    def test_fixed_pose_not_replaced_by_fitted_residual(self):
        data = scene()
        prior = data[1].copy()
        result = vm.evaluate_mesh(*data)
        json.dumps(result, allow_nan=False)
        np.testing.assert_array_equal(prior, data[1])
        self.assertFalse(result['applied_to_motion'])
        self.assertAlmostEqual(result['metrics']['median_mm'], 2., places=3)
        self.assertAlmostEqual(result['roi_metrics']['median_mm'], 2., places=3)
        self.assertLess(result['refined_metrics']['median_mm'], .1)
        self.assertEqual(result['roi_radius_mm'], 35.)
        self.assertEqual(len(result['icp']), 3)
        self.assertTrue(result['refined_metrics']['rank_evaluated'])
        self.assertFalse(result['metrics']['rank_evaluated'])

    def test_unknown_brush_region_separated_from_hidden_surface(self):
        data = scene()
        data[2][0].depth_m[30:61, 34:87] = 0.
        result = vm.evaluate_mesh(*data)
        reverse = result['metrics']['reverse_coverage']
        self.assertAlmostEqual(reverse['theoretical_visible_area_fraction'], .5, delta=.01)
        self.assertGreater(reverse['visible_missing_depth_area_fraction'], .01)
        self.assertGreater(reverse['outside_view_or_self_occluded_area_fraction'], .45)
        local = result['roi_metrics']
        self.assertEqual(local['count'], 0)
        self.assertIsNone(local['median_mm'])
        self.assertAlmostEqual(local['reverse_coverage']['unknown_area_fraction'], 1.)

    def test_keep_empty_observation_unknown_and_reject_excessive_refinement(self):
        data = scene(.012)
        result = vm.evaluate_mesh(*data)
        self.assertGreater(result['rejected_steps'], 0)
        self.assertLessEqual(result['max_trajectory_shift_mm'], result['max_shift_mm'])
        data[2][0].depth_m.fill(0.)
        result = vm.evaluate_mesh(*data)
        self.assertIsNone(result['refined_metrics'])
        self.assertIsNone(result['metrics']['p95_mm'])
        self.assertEqual(result['metrics']['reverse_coverage']['unknown_area_fraction'], 1.)
        json.dumps(result, allow_nan=False)

    def test_reject_no_views_or_no_triangles(self):
        mesh, initial, views, path = scene()
        with self.assertRaises(ValueError):
            vm.evaluate_mesh(mesh, initial, [], path)
        with self.assertRaises(ValueError):
            vm.evaluate_mesh(dict(xyz=mesh['xyz']), initial, views, path)


class Open3DTests(unittest.TestCase):
    def test_registration_export_to_live_report_without_writing_back(self):
        import tempfile
        from hashlib import sha256
        from cleanbot_hardware.visual_inspection import Inspection
        mesh, initial, views, path = scene(.002)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            obj = root/'surface.obj'
            obj.write_text(''.join('v %f %f %f\n' % tuple(p) for p in mesh['xyz']*1000.)
                           + ''.join('f %d %d %d\n' % tuple(t+1) for t in mesh['triangles']),encoding='ascii')
            ref = vm.rr.load_cloud(obj,unit='mm',load_mesh=True)
            ref.update(sha256=sha256(obj.read_bytes()).hexdigest())
            vm.rr.export_results(root,source={},reference=ref,registration={
                'T_base_from_reference':initial,
                'reference_aligned':vm.rr.transform_points(ref['xyz'],initial)})
            registration = root/'registration.json'
            before = registration.read_bytes()
            self.assertEqual(json.loads(before)['reference_scale'],.001)
            opts = dict(registration_path=str(registration),registration_sha256=sha256(before).hexdigest())
            recorder = Inspection({},root/'joint_program.json',opts,np.eye(4))
            recorder.intrinsics = views[0].intrinsics
            recorder.start(path,0)
            row = dict(stamp_s=1.,valid=False,paired=True,active=True,depth_only=True,sample_index=5)
            recorder.capture(row,np.full((90,120),502,dtype=np.uint16),.001,np.eye(4),np.eye(4))
            report = dict(mode='observe',submitted=0)
            recorder.finish(root,dict(completed=True,sent_samples=len(path)),report,None)
            data = json.loads((root/'visual_report.json').read_text(encoding='utf8'))
            self.assertEqual(data['status'],'ready',data['text'])
            self.assertIn('Point-to-Mesh',data['text'])
            self.assertAlmostEqual(data['comparison']['metrics']['p95_mm'],2.,delta=.05)
            self.assertEqual(data['reference']['sha256'],ref['sha256'])
            self.assertEqual(data['reference']['source'],'registration')
            self.assertEqual(registration.read_bytes(),before)

    def test_continuous_triangles_visibility_and_bounded_refine(self):
        result = vm.evaluate_mesh(*scene(.002))
        json.dumps(result, allow_nan=False)
        self.assertAlmostEqual(result['metrics']['median_mm'], 2., delta=.05)
        self.assertAlmostEqual(result['roi_metrics']['p95_mm'], 2., delta=.1)
        self.assertAlmostEqual(result['metrics']['reverse_coverage']['observed_area_fraction'],
                               .5, delta=.02)
        self.assertLess(result['refined_metrics']['median_mm'], .25)
        self.assertLessEqual(result['max_trajectory_shift_mm'], result['max_shift_mm'])
        self.assertEqual(result['T_base_from_reference'][2][3], .5)
        self.assertTrue(all(row['method'] == 'point_to_mesh' for row in result['icp']))


if __name__ == '__main__':
    unittest.main(verbosity=2)
