"""Exercise continuous mesh fitness, self-occlusion and single-view loading."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

APP = Path(__file__).resolve().parents[1] / 'd405_handeye'
if APP.is_dir():
    sys.path.insert(0, str(APP))

import config
from camera import OPENCV_DISTORTION
from calib import reference_registration as rr
from calib.reference_mesh import MeshMatcher
from calib.reference_observations import DepthView
from calib.registration_document import load_registration, save_registration


class VisibleMeshTests(unittest.TestCase):
    def setUp(self):
        self.o3d, _ = rr.require_open3d()
        self.intr = {'fx': 82., 'fy': 82., 'ppx': 48., 'ppy': 32., 'w': 96, 'h': 64,
                     'model': OPENCV_DISTORTION, 'coeffs': [0.] * 5}

    def test_continuous_triangles_move_pose_and_keep_both_transform_directions(self):
        mesh = self.o3d.geometry.TriangleMesh.create_box(.21, .14, .083)
        reference = dict(xyz=np.asarray(mesh.vertices), triangles=np.asarray(mesh.triangles))
        points, _ = rr._sample_mesh_surface(reference, .009)
        points = points[::13]
        true_pose = rr.pose_mm_deg_to_matrix([172, -125, 335, 9, -4, 26])
        initial = rr.pose_mm_deg_to_matrix([179, -129, 339, 12, -6, 22])
        source = {'xyz': rr.transform_points(points, true_pose)}
        with patch.object(rr, '_multiscale_icp', side_effect=AssertionError('sampled ICP used for Mesh')):
            result = rr.register_clouds(source, reference, settings=rr.RegistrationSettings(min_points=70),
                                        manual_transform_reference_from_base=np.linalg.inv(initial))
        matrix = result['T_base_from_reference']
        np.testing.assert_allclose(matrix, true_pose, atol=.002)
        np.testing.assert_allclose(result['T_reference_from_base'] @ matrix, np.eye(4), atol=1e-8)
        self.assertGreater(np.linalg.norm(matrix[:3, 3] - initial[:3, 3]), .005)
        self.assertLess(result['metrics']['p95_mm'], .3)
        self.assertTrue(all(stage['method'] == 'point_to_mesh' for stage in result['icp']))
        self.assertIsNone(result['metrics']['reverse_coverage']['theoretical_visible_area_fraction'])

    def test_real_rays_exclude_hidden_faces_and_distinguish_missing_depth(self):
        front = np.array([[-.21, -.18, .5], [.21, -.18, .5], [.21, .18, .5], [-.21, .18, .5]])
        vertices = np.vstack((front, front + [0, 0, .15]))
        faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
        depth = np.full((64, 96), .5, dtype=np.float32)
        depth[:, 43:52] = 0.
        depth[32, 73] = .41
        view = DepthView('single', np.eye(4), self.intr, depth, (.15, 1.5))
        matcher = MeshMatcher(self.o3d, {'xyz': vertices, 'triangles': faces}, view.measured(), (view,), None,
                              expected_views=1)
        samples = np.array([[-.12, 0, .5], [0, 0, .5], [.15244, 0, .5], [-.12, 0, .65]])
        visible, observed, present = matcher._visibility(np.eye(4), samples)
        np.testing.assert_array_equal(visible, [True, True, True, False])
        np.testing.assert_array_equal(observed, [True, False, False, False])
        np.testing.assert_array_equal(present, [True, False, True, False])
        anchors = matcher.patch(np.eye(4), .025).anchors
        np.testing.assert_allclose(anchors[:, 2], .5, atol=1e-6)

    def test_fine_parameters_are_independent(self):
        settings = rr.RegistrationSettings.from_params({'voxel_mm': 45, 'normal_radius_mm': 80,
                    'icp_scales_mm': [12, 6, 3], 'icp_voxels_mm': [3, 2, 1.2],
                    'icp_normal_radii_mm': [10, 7, 4], 'icp_iterations': [51, 52, 53]})
        last = settings.fine_stages()[-1]
        self.assertAlmostEqual(last.voxel_m, .0012)
        self.assertAlmostEqual(last.normal_radius_m, .004)
        self.assertAlmostEqual(last.distance_m, .003)
        self.assertEqual(last.max_iter, 53)

    def test_reference_panel_reports_unknown_and_draws_only_the_observed_overlay(self):
        from PyQt5.QtWidgets import QApplication
        from ui.panels.reference_panel import ReferencePanel

        app = QApplication.instance() or QApplication([])
        points = np.array([[.01, 0, 0], [0, .01, 0], [0, 0, .01]])
        panel = ReferencePanel()
        panel.set_loaded({'source': {'xyz': points, 'unit': 'm', 'expected_views': 1},
                          'reference': {'xyz': points, 'unit': 'm', 'triangles': np.array([[0, 1, 2]])}})
        panel.set_registration({'T_base_from_reference': np.eye(4), 'T_reference_from_base': np.eye(4),
            'reference_aligned': points, 'reference_visible_aligned': points[:1], 'source_points_used': points,
            'metrics': {'kind': 'visible_point_to_mesh', 'count': 1, 'median_mm': 2., 'p90_mm': 3.,
                        'p95_mm': 4., 'within_10mm': 1., 'geometry_rank': 6, 'reverse_coverage': {
                            'count': 1, 'observed_area_fraction': .25, 'unknown_area_fraction': .75,
                            'visible_within_10mm': .82, 'theoretical_visible_area_fraction': .31}}})
        self.assertEqual(panel.params()['icp_voxels_mm'], [4., 2., 1.5])
        self.assertIn('未知 75.0%', panel.lbl_reference_sampling.text())
        self.assertEqual(len(panel.cloud._points), 4)
        panel.close()
        app.processEvents()

    def test_load_single_frame_applies_f_x_and_binds_saved_result_to_depth(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sample = root / 'scan_session' / 'samples' / 'scan_001'
            sample.mkdir(parents=True)
            ref = root / 'reference.xyz'
            points = np.array([[.03, .01, .5], [.01, .02, .5], [.02, -.01, .43]])
            np.savetxt(ref, points)
            np.savez(sample / 'cloud_00.npz', xyz=points)
            depth = sample / 'depth_00.png'
            self.assertTrue(cv2.imwrite(str(depth), np.full((64, 96), 500, dtype=np.uint16)))
            camera = {'backend': config.GEMINI_BACKEND, 'serial': 'fixture'}
            X = rr.pose_mm_deg_to_matrix([51, 9, 45, 12, 2, 30])
            F = rr.pose_mm_deg_to_matrix([170, 20, 91, 3, -3, 16])
            eye = root / 'result.json'
            eye.write_text(json.dumps({'X': X.tolist(), 'camera': camera}))
            scan_path = sample / 'scan.json'
            scan_path.write_text(json.dumps({'flange_matrix': F.tolist(), 'frame': 'rgb_optical',
              'cloud': {'file': 'cloud_00.npz', 'frame': 'rgb_optical', 'depth_range_m': [.15, 1.5]},
              'camera': {**camera, 'streams': {'depth': self.intr}, 'depth_scale_m': .001,
                         'extrinsics': {'depth_to_color': {'rotation': list(np.eye(3).ravel()),
                                                          'translation_m': [.024, 0., 0.]}}}}))
            with self.assertRaisesRegex(rr.ReferenceRegistrationError, '手眼'):
                rr.load_inputs(scan_path, ref)
            data = rr.load_inputs(scan_path, ref, handeye_path=eye)
            np.testing.assert_allclose(data['source']['xyz'], rr.transform_points(points, F @ X))
            self.assertEqual(len(data['source']['views']), 1)
            np.testing.assert_allclose(data['source']['views'][0].base_from_depth[:3, 3],
                                       rr.transform_points([[.024, 0., 0.]], F @ X)[0])
            path = root / 'registration.json'
            save_registration(path, data, {'T_base_from_reference': np.eye(4)})
            load_registration(path, data, require_input_binding=True)
            self.assertTrue(cv2.imwrite(str(depth), np.full((64, 96), 505, dtype=np.uint16)))
            with self.assertRaisesRegex((rr.ReferenceRegistrationError, ValueError), '深度'):
                load_registration(path, rr.load_inputs(scan_path, ref, handeye_path=eye), require_input_binding=True)


if __name__ == '__main__':
    unittest.main()
