"""Offline export and validation of an explicitly skipped sampled-path audit."""
import copy
import json
import unittest
from unittest.mock import patch

import test_registration_ik as registration
from calib.geometry_ik_audit import OfficialBackend
from cleanbot_hardware import editor_program, rxr75_singularity as singular
from cleanbot_hardware.client import RobotError, load_program
from cleanbot_hardware.program_snapshot import ValidatedEditorBundle


class OptionalPathScanTests(unittest.TestCase):
    def setUp(self):
        fixture = self.fixture = registration.RegistrationIKTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()

    def test_skip_binds_unchanged_point_report_without_sampling(self):
        first = self.fixture.first_path
        original = first.read_bytes()
        with self.assertRaisesRegex(ValueError, '路径测试'):
            editor_program.export(first, registration.MODELS)
        with patch.object(OfficialBackend, 'check_edge', side_effect=AssertionError('sampled path')):
            with patch.object(singular, 'check_edge', wraps=singular.check_edge) as check_analytic:
                path = editor_program.export(first, registration.MODELS, skip_sampled_path=True)
                bundle = ValidatedEditorBundle.load(path)
        self.assertEqual(bundle.program['sampled_path_policy'], editor_program.SAMPLED_PATH_SKIPPED)
        self.assertEqual(bundle.program['kinematic_validation'], singular.POLICY)
        self.assertFalse(bundle.program['hardware_authorized'])
        self.assertFalse(bundle.report['geometric_checks_passed'])
        self.assertFalse(bundle.report['check_scope']['adjacent_joint_segments_checked'])
        self.assertIn('point_cloud', bundle.program['evidence'])
        self.assertEqual(check_analytic.call_count, bundle.report['points'] * 2)
        self.assertEqual((path.parent / 'ik_report.json').read_bytes(), original)
        self.assertEqual(first.read_bytes(), original)
        self.assertEqual(bundle.program['phases'], editor_program._phases(bundle.report['rows']))

    def test_marker_is_required_and_has_one_explicit_value(self):
        path = editor_program.export(self.fixture.first_path, registration.MODELS, skip_sampled_path=True)
        program, _ = load_program(path)
        for marker in (None, False, 'unknown'):
            with self.subTest(marker=marker):
                changed = dict(program, sampled_path_policy=marker)
                path.write_text(json.dumps(changed), encoding='utf-8')
                with self.assertRaisesRegex(RobotError, '路径采样设置无效'):
                    load_program(path)
        del program['sampled_path_policy']
        path.write_text(json.dumps(program), encoding='utf-8')
        with self.assertRaisesRegex(RobotError, '路径测试'):
            load_program(path)

    def test_failed_points_and_missing_ground_evidence_are_refused(self):
        path = self.fixture.first_path
        original = self.fixture.first_report
        for issue in ('point_checked', 'ground_checked'):
            with self.subTest(issue=issue):
                altered = copy.deepcopy(original)
                if issue == 'point_checked':
                    altered['rows'][0][issue] = False
                else:
                    altered['check_scope'][issue] = False
                path.write_text(json.dumps(altered), encoding='utf-8')
                with self.assertRaises(ValueError):
                    editor_program.export(path, registration.MODELS, skip_sampled_path=True)


if __name__ == '__main__':
    import sys
    unittest.main(argv=[sys.argv[0]], verbosity=2)
