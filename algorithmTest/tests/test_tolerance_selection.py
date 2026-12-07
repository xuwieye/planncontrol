"""Offline regressions for preserving valid IK when widening tilt tolerance."""
import sys
import unittest
from unittest.mock import patch

import numpy as np

import test_continuous_ik as fixtures
from calib.geometry_ik_audit import OfficialBackend, audit_geometry
from cleanbot_hardware import editor_program


class ToleranceSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.ContinuousTests.setUpClass()

    def setUp(self):
        self.fixture = fixtures.ContinuousTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.phases = [[self.fixture.pose(self.fixture.start + change) for change in (0., .1, .25)]]
        self.old = self.audit(30.)
        self.assertFalse(self.old['failures'])

    def audit(self, width, *, optimize_path=False, candidate_rows=None):
        tolerance = dict(xyz_min_mm=[0.] * 3, xyz_max_mm=[0.] * 3,
                         rpy_min_deg=[-width, -width, -180.], rpy_max_deg=[width, width, 180.])
        geometry = self.fixture.geometry(self.phases, tcp_tolerance=tolerance)
        options = dict(solve_mode=editor_program.CONTINUOUS_IK_MODE, point_only=not optimize_path,
                       optimize_path=optimize_path, budget=None, multiple_seeds=False,
                       check_ground=True, point_cloud_mode='disabled')
        return audit_geometry(geometry, fixtures.MODELS, self.fixture.settings, self.fixture.start,
                              self.fixture.report, options=options, candidate_rows=candidate_rows)

    def test_widening_keeps_exact_passing_joints_and_checks_every_endpoint(self):
        old_goals = [row['joint_deg'] for row in self.old['rows']]
        original_check = OfficialBackend.check_state
        checked = []

        def record_check(backend, q):
            checked.append(q.tolist())
            return original_check(backend, q)

        with patch.object(OfficialBackend, 'check_state', new=record_check), \
             patch.object(OfficialBackend, 'check_edge', side_effect=AssertionError('Point mode checked an edge')):
            wide = self.audit(50., candidate_rows=self.old['rows'])
        self.assertFalse(wide['failures'])
        self.assertEqual([row['joint_deg'] for row in wide['rows']], old_goals)
        self.assertEqual(checked, old_goals)
        self.assertTrue(all(row['point_checked'] and not row['edge_checked'] for row in wide['rows']))
        self.assertTrue(all(row['tolerance']['rpy_max_deg'] == [50., 50., 180.] for row in wide['rows']))

    def test_previous_candidate_cannot_skip_current_collision_check(self):
        blocked = np.asarray(self.old['rows'][1]['joint_deg'])
        original_check = OfficialBackend.check_state
        attempted = []

        def reject_prior(backend, q):
            if np.allclose(q, blocked, rtol=0, atol=1e-7):
                attempted.append(q.tolist())
                raise ValueError('测试障碍挡住刚才的关节解')
            return original_check(backend, q)

        with patch.object(OfficialBackend, 'check_state', new=reject_prior):
            wide = self.audit(50., candidate_rows=self.old['rows'])
        row = wide['rows'][1]
        self.assertTrue(attempted)
        self.assertGreater(row['rejection_counts']['测试障碍挡住刚才的关节解'], 0)
        self.assertTrue(row['point_checked'], wide['failures'])
        self.assertFalse(np.allclose(row['joint_deg'], blocked, rtol=0., atol=1e-7))

    def test_path_optimization_replaces_an_existing_endpoint_when_the_edge_hits(self):
        blocked = np.asarray(self.old['rows'][1]['joint_deg'])
        original_check = OfficialBackend.check_edge
        attempted = []

        def reject_incoming(backend, a, b, **options):
            if np.allclose(b, blocked, rtol=0, atol=1e-7):
                attempted.append((a.tolist(), b.tolist()))
                raise ValueError('测试障碍挡住原关节连线')
            return original_check(backend, a, b, **options)

        with patch.object(OfficialBackend, 'check_edge', new=reject_incoming):
            solved = self.audit(50., optimize_path=True, candidate_rows=self.old['rows'])
        row = solved['rows'][1]
        self.assertTrue(attempted)
        self.assertTrue(solved['geometric_checks_passed'], solved['failures'])
        self.assertGreater(row['rejection_counts']['测试障碍挡住原关节连线'], 0)
        self.assertFalse(np.allclose(row['joint_deg'], blocked, rtol=0., atol=1e-7))
        self.assertTrue(solved['continuous_validation']['interpolation']['passed'])


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0]], verbosity=2)
