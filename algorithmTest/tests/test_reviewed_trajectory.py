"""Offline exact-match reuse of already checked trajectories."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'd405_handeye'))
MODELS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/'models'/'rm75'

from calib.geometry_ik_audit import audit_geometry
from calib.reviewed_trajectory import find_reviewed_program
from calib.trajectory_document import from_flange_payload, save_geometry
from cleanbot_hardware import board_settings, editor_program
from cleanbot_hardware.offline_kinematics import Arm


class ReuseTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        network = patch('socket.create_connection', side_effect=AssertionError('Offline candidate connected'))
        network.start()
        self.addCleanup(network.stop)
        q = np.array([-12.814, 1.974, -5.475, -25.969, 5.767, -1.753, 89.380])
        arm = Arm(MODELS / 'physical_model.urdf')
        poses = [arm.fk(np.deg2rad(q + delta)) for delta in (0., .1, .2)]
        self.raw_cloud = self.root / 'reference.xyz'
        np.savetxt(self.raw_cloud, [[6., 6., 6.], [7., 7., 7.], [8., 8., 8.]])
        doc = from_flange_payload(dict(
            target_frame='zero_tool_flange', base_frame='current_robot_base',
            tcp_compensation_applied=True, settings={'tcp_pose': [0, 0, .373, 0, 0, 0]},
            segments=[{'segment': 0, 'poses': [{'T_base_from_flange': pose.tolist()} for pose in poses]}],
            reference_cloud=str(self.raw_cloud), T_base_from_reference=np.eye(4).tolist(),
            base_position_compensation={'T_capture_base_from_current_base': np.eye(4).tolist()}))
        self.point_dir = self.root / 'ik_runs' / 'point'
        check_dir = self.root / 'ik_runs' / 'checked'
        self.point_dir.mkdir(parents=True)
        check_dir.mkdir()
        self.geometry = save_geometry(doc, self.point_dir / 'nominal_geometry.json')
        self.point_path = self.point_dir / 'ik_report.json'
        check_geometry = check_dir / self.geometry.name
        shutil.copy2(self.geometry, check_geometry)
        opts = dict(solve_mode=editor_program.CONTINUOUS_IK_MODE, budget=2, multiple_seeds=False,
                    check_ground=True, point_cloud_mode='automatic')
        self.point = audit_geometry(self.geometry, MODELS, board_settings.DEFAULTS, q, self.point_path,
                                    options=dict(opts, point_only=True))
        check_path = check_dir / 'ik_report.json'
        report = audit_geometry(check_geometry, MODELS, board_settings.DEFAULTS, q, check_path,
                                options=opts, verify_rows=self.point['rows'])
        self.assertTrue(report['geometric_checks_passed'], report['failures'])
        self.checked = editor_program.export(check_path, MODELS)

    def test_reuses_exact_independently_verified_evidence(self):
        self.assertEqual(find_reviewed_program(self.point_path, MODELS), self.checked)

    def test_angle_change_misses_even_with_same_nominal_geometry(self):
        self.point['rows'][1]['joint_deg'][1] += .001
        self.point_path.write_text(json.dumps(self.point), encoding='utf-8')
        self.assertIsNone(find_reviewed_program(self.point_path, MODELS))

    def test_original_cloud_change_requires_fresh_path_review(self):
        with self.raw_cloud.open('a', encoding='ascii') as sink:
            sink.write('9 9 9\n')
        self.assertIsNone(find_reviewed_program(self.point_path, MODELS))

    def test_corrupted_historical_model_is_not_reused(self):
        model = self.checked.parent / 'models' / 'model_bounds.json'
        model.write_bytes(model.read_bytes() + b'\n')
        self.assertIsNone(find_reviewed_program(self.point_path, MODELS))


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0]], verbosity=2)
