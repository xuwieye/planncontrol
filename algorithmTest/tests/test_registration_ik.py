"""Offline regression for remapping an audited IK result after registration."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'd405_handeye'))
MODELS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/'models'/'rm75'

from calib.geometry_ik_audit import OfficialBackend, audit_geometry
from calib.reference_registration import pose_mm_deg_to_matrix
from calib.trajectory_document import from_flange_payload, save_geometry
from cleanbot_hardware import board_settings, editor_program
from cleanbot_hardware.offline_kinematics import Arm
from cleanbot_hardware.point_cloud_collision import file_sha256
from utils.transforms import pose_to_matrix


class RegistrationIKTests(unittest.TestCase):
    start = np.array([-12.814, 1.974, -5.475, -25.969, 5.767, -1.753, 89.380])
    original_tcp = [0., 0., .373, 0., 0., 0.]
    changed_tcp = [.006, -.004, .380, .015, -.010, .025]
    options = dict(solve_mode=editor_program.CONTINUOUS_IK_MODE, point_only=True,
                   budget=2, multiple_seeds=False, check_ground=True, point_cloud_mode='automatic')

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for label in ('first', 'second', 'path'):
            (self.root / label).mkdir()
        for name in ('socket.create_connection', 'socket.socket.connect'):
            guard = patch(name, side_effect=AssertionError('Offline IK attempted a controller connection'))
            guard.start()
            self.addCleanup(guard.stop)
        self.settings = copy.deepcopy(board_settings.DEFAULTS)
        self.reference = self.root / 'reference.xyz'
        np.savetxt(self.reference, [[2000., 2000., 2000.], [2010., 2005., 1990.], [2020., 1995., 2010.]])
        self.arm = Arm(MODELS / 'physical_model.urdf')
        self.old_from_reference = pose_mm_deg_to_matrix([100., -200., 150., 0., 0., 4.])
        self.change = pose_mm_deg_to_matrix([13., -7., 3., 0., 0., 1.1])
        self.new_from_reference = self.change @ self.old_from_reference
        increments = np.array([1., .1, -.2, -.1, .15, 0., .2])
        self.first_poses = [self.arm.fk(np.deg2rad(self.start + increments * index / 4.)) for index in range(6)]
        self.second_poses = [self.change @ pose for pose in self.first_poses]
        self.first_geometry = self.geometry('first', self.first_poses, self.old_from_reference)
        self.first_path = self.root / 'first' / 'ik_report.json'
        self.first_report = audit_geometry(self.first_geometry, MODELS, self.settings, self.start,
                                          self.first_path, options=self.options)
        self.assertEqual(self.first_report['failures'], [])

    def geometry(self, label, poses, combined, *, reference_scale=.001, tcp_pose=None, orientation_mode=None):
        displacement = pose_mm_deg_to_matrix([35., -11., 0., 0., 0., -2.])
        capture_from_reference = displacement @ combined
        segments = [dict(segment=0, name='wipe A', poses=[
            dict(T_base_from_flange=pose.tolist()) for pose in poses[:3]]),
            dict(segment=1, name='wipe B', poses=[
                dict(T_base_from_flange=pose.tolist()) for pose in poses[3:]])]
        settings = {'tcp_pose': self.original_tcp if tcp_pose is None else tcp_pose}
        if orientation_mode is not None:
            settings['orientation_mode'] = orientation_mode
        document = from_flange_payload(dict(
            target_frame='zero_tool_flange', base_frame='current_robot_base', tcp_compensation_applied=True,
            settings=settings,
            reference_cloud=str(self.reference), T_base_from_reference=combined.tolist(),
            T_capture_base_from_reference=capture_from_reference.tolist(),
            input_unit_normalization={'original_loaded_files': {'reference': {
                'path': str(self.reference), 'scale': reference_scale, 'sha256': file_sha256(self.reference)}}},
            base_position_compensation={'T_capture_base_from_current_base': displacement.tolist(),
                'T_current_base_from_capture_base': np.linalg.inv(displacement).tolist(),
                'T_capture_base_from_reference': capture_from_reference.tolist(),
                'T_current_base_from_reference': combined.tolist()},
            segments=segments))
        return save_geometry(document, self.root / label / 'nominal_geometry.json')

    def remap(self, current, *, source_report=None, settings=None):
        return audit_geometry(current, MODELS, self.settings if settings is None else settings, self.start,
                              self.root / 'second' / 'ik_report.json',
                              options=self.options, registration_seed_report=source_report or self.first_path)

    def _changed_tcp_settings(self):
        tcp = self.changed_tcp
        return dict(self.settings, tool_tcp_mm_deg=[*(np.asarray(tcp[:3]) * 1000),
                                                    *np.rad2deg(tcp[3:])])

    def _assert_current_tcp_solution(self, result, current_flange_poses):
        self.assertEqual(result['failures'], [])
        self.assertGreater(result['registration_warm_start']['mapped_points'], 0)
        self.assertEqual(result['point_checked_points'], len(current_flange_poses))
        self.assertTrue(result['check_scope']['point_cloud_collision_checked'])
        self.assertFalse(result['geometric_checks_passed'])
        tool = pose_to_matrix(self.changed_tcp)
        verifier = OfficialBackend(MODELS, self._changed_tcp_settings(), check_ground=False)
        for row, expected_flange in zip(result['rows'], current_flange_poses):
            self.assertEqual(row['offset_xyz_mm_rpy_deg'], [0.] * 6)
            actual = verifier.fk(np.asarray(row['joint_deg'])) @ tool
            expected = expected_flange @ tool
            np.testing.assert_allclose(actual[:3, 3], expected[:3, 3], rtol=0., atol=2e-5)
            np.testing.assert_allclose(actual[:3, :3], expected[:3, :3], rtol=0., atol=np.deg2rad(.02))

    def test_changed_tcp_preserves_tcp_trajectory_after_new_registration(self):
        new_from_old_tool = pose_to_matrix(self.original_tcp) @ np.linalg.inv(pose_to_matrix(self.changed_tcp))
        poses = [flange @ new_from_old_tool for flange in self.second_poses]
        current = self.geometry('second', poses, self.new_from_reference, tcp_pose=self.changed_tcp)
        result = self.remap(current, settings=self._changed_tcp_settings())
        self.assertEqual(result['registration_warm_start']['geometry_match'], 'preserve_tcp_pose')
        self._assert_current_tcp_solution(result, poses)
        self.assertGreater(np.max(np.abs(np.asarray(result['rows'][0]['joint_deg'])
                                        - self.first_report['rows'][0]['joint_deg'])), .1)

    def test_changed_tcp_preserves_current_flange_trajectory(self):
        current = self.geometry('second', self.second_poses, self.new_from_reference, tcp_pose=self.changed_tcp)
        result = self.remap(current, settings=self._changed_tcp_settings())
        self.assertEqual(result['registration_warm_start']['geometry_match'], 'preserve_flange_pose')
        self._assert_current_tcp_solution(result, self.second_poses)

    def test_changed_tcp_fixed_base_z_preserves_contact_and_flange_rotation(self):
        first = self.geometry('first', self.first_poses, self.old_from_reference,
                              orientation_mode='base_negative_z')
        old = audit_geometry(first, MODELS, self.settings, self.start, self.first_path, options=self.options)
        self.assertEqual(old['failures'], [])
        translation_change = np.asarray(self.original_tcp[:3]) - self.changed_tcp[:3]
        poses = [flange.copy() for flange in self.second_poses]
        for flange in poses:
            flange[:3, 3] += flange[:3, :3] @ translation_change
        current = self.geometry('second', poses, self.new_from_reference, tcp_pose=self.changed_tcp,
                                orientation_mode='base_negative_z')
        result = self.remap(current, settings=self._changed_tcp_settings())
        self.assertEqual(result['registration_warm_start']['geometry_match'],
                         'preserve_contact_and_flange_rotation')
        self._assert_current_tcp_solution(result, poses)

    def test_changed_tcp_still_rejects_unrelated_point_edit(self):
        poses = [pose.copy() for pose in self.second_poses]
        poses[2][0, 3] += .005
        current = self.geometry('second', poses, self.new_from_reference, tcp_pose=self.changed_tcp)
        with self.assertRaisesRegex(ValueError, '不符合配准和TCP变换'):
            self.remap(current, settings=self._changed_tcp_settings())

    def test_current_targets_pass_fresh_fk_and_endpoints_then_reuse_goals_in_path_test(self):
        current = self.geometry('second', self.second_poses, self.new_from_reference)
        with patch.object(OfficialBackend, 'check_edge', side_effect=AssertionError('Point IK checked an edge')):
            result = self.remap(current)
        warm = result['registration_warm_start']
        self.assertGreater(warm['mapped_points'], 0)
        self.assertGreaterEqual(warm['worker_count'], 1)
        self.assertEqual(warm['mapped_points'] + warm['fallback_points'], result['points'])
        np.testing.assert_allclose(warm['T_newBase_from_oldBase'], self.change, rtol=0., atol=1e-9)
        self.assertEqual(result['failures'], [])
        self.assertEqual(result['point_checked_points'], len(self.second_poses))
        self.assertTrue(result['check_scope']['point_cloud_collision_checked'])
        self.assertGreaterEqual(result['point_cloud_check']['checked_states'], len(self.second_poses))
        self.assertFalse(result['check_scope']['adjacent_joint_segments_checked'])
        self.assertFalse(result['geometric_checks_passed'])
        tcp = pose_to_matrix([0., 0., .373, 0., 0., 0.])
        verifier = OfficialBackend(MODELS, self.settings, check_ground=False)
        for old, row, goal in zip(self.first_report['rows'], result['rows'], self.second_poses):
            self.assertTrue(row['point_checked'])
            self.assertFalse(row['edge_checked'])
            self.assertGreater(np.linalg.norm(np.asarray(row['joint_deg']) - old['joint_deg']), .01)
            actual = verifier.fk(np.asarray(row['joint_deg'])) @ tcp
            np.testing.assert_allclose(actual[:3, 3], (goal @ tcp)[:3, 3], rtol=0., atol=2e-5)
        with self.assertRaisesRegex(ValueError, '路径测试'):
            editor_program.export(self.root / 'second' / 'ik_report.json', MODELS)
        path_options = {key: value for key, value in self.options.items() if key != 'point_only'}
        with patch('calib.continuous_ik._continue_point', side_effect=AssertionError('Path test reran IK')), \
             patch.object(OfficialBackend, 'solve', side_effect=AssertionError('Path test ran official IK')):
            tested = audit_geometry(current, MODELS, self.settings, self.start,
                                    self.root / 'path' / 'ik_report.json', options=path_options,
                                    verify_rows=result['rows'])
        self.assertTrue(tested['geometric_checks_passed'], tested['failures'])
        self.assertEqual([row['joint_deg'] for row in tested['rows']], [row['joint_deg'] for row in result['rows']])
        self.assertGreater(tested['timing']['phase_seconds']['edge_checks'], 0.)
        self.assertGreater(tested['timing']['phase_seconds']['reference_curve_checks'], 0.)

    def test_rejects_reordered_points_with_same_segment_lengths(self):
        reordered = list(self.second_poses)
        reordered[0], reordered[1] = reordered[1], reordered[0]
        current = self.geometry('second', reordered, self.new_from_reference)
        with self.assertRaises(ValueError):
            self.remap(current)

    def test_rejects_reference_scale_change(self):
        current = self.geometry('second', self.second_poses, self.new_from_reference, reference_scale=1.)
        with self.assertRaises(ValueError):
            self.remap(current)

    def test_rejects_report_with_forged_source_digest(self):
        current = self.geometry('second', self.second_poses, self.new_from_reference)
        tampered = copy.deepcopy(self.first_report)
        tampered['source_sha256'] = '0' * 64
        report_path = self.root / 'first' / 'wrong-source.json'
        report_path.write_text(json.dumps(tampered), encoding='utf-8')
        with self.assertRaises(ValueError):
            self.remap(current, source_report=report_path)


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0]], verbosity=2)
