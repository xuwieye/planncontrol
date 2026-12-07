"""Ground-independent diagnostics must not bypass limits/self collision or handoff checks."""
from pathlib import Path
import sys
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'d405_handeye'))
from calib.geometry_ik_audit import OfficialBackend,audit_scope
from cleanbot_hardware.editor_program import require_handoff_scope


class Tests(unittest.TestCase):
    def backend(self):
        b=OfficialBackend.__new__(OfficialBackend)
        b.low=np.full(7,-180.);b.high=np.full(7,180.);b.checked=0;b.ground=None
        class Algo:
            def rm_algo_safety_robot_self_collision_detection(self,q):return 0
        class Restrictions:
            def check_state(self,q):return {'checked':False}
        b.algo=Algo();b.restrictions=Restrictions();return b
    def test_default_full_scope_and_explicit_diagnostic(self):
        self.assertTrue(audit_scope({})['ground_checked'])
        value=audit_scope({'check_ground':False})
        self.assertTrue(value['kinematics_only']);self.assertFalse(value['ground_checked'])
        self.assertTrue(value['joint_limits_checked'] and value['self_tool_collision_checked'])
        for v in (0,1,None,'false'):
            with self.assertRaises(ValueError):audit_scope({'check_ground':v})
    def test_diagnostic_does_not_call_ground(self):
        b=self.backend();b.check_state(np.zeros(7))
        class Ground:
            def check(self,q):raise ValueError('Ground clearance below50mm')
        b.ground=Ground()
        with self.assertRaisesRegex(ValueError,'Ground clearance'):b.check_state(np.zeros(7))
        b.ground=None;b.check_state(np.zeros(7))
    def test_limits_and_self_collision_still_checked(self):
        b=self.backend()
        with self.assertRaisesRegex(ValueError,'限位'):b.check_state(np.full(7,179.))
        b.algo.rm_algo_safety_robot_self_collision_detection=lambda q:1
        with self.assertRaisesRegex(ValueError,'自碰撞'):b.check_state(np.zeros(7))
    def test_missing_or_analysis_scope_never_authorizes_handoff(self):
        for report in ({},{'check_scope':audit_scope({'check_ground':False})}):
            with self.assertRaisesRegex(ValueError,'真机交接'):require_handoff_scope(report)
        require_handoff_scope({'check_scope':audit_scope({'check_ground':True})})

if __name__=='__main__':unittest.main(verbosity=2)
