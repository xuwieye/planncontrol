"""Redundancy ranking and real limit diagnostics, without controller access."""
import copy
from pathlib import Path
import sys
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from calib import joint_preference as j
from calib import ik_constraints as b
from test_ik_constraints import Backend,fixture
from calib.geometry_ik_audit import OfficialBackend


class Tests(unittest.TestCase):
    def test_weighting_prefers_wrist_and_discourages_j1_drift(self):
        policy=j.validate();previous=np.zeros(7);initial=np.zeros(7)
        near_base=np.array([1,0,0,0,0,0,0.]);near_tip=np.array([0,0,0,0,0,0,10.])
        self.assertLess(j.cost(near_tip,previous,initial,policy),j.cost(near_base,previous,initial,policy))
        with self.assertRaises(ValueError):j.validate({**policy,'weights':[1]*6})
        with self.assertRaises(ValueError):j.validate({**policy,'j1_max_deviation_deg':True})

    def test_optional_j1_band_rejects_instead_of_silently_unlocking(self):
        _,p,s=fixture();policy=j.validate();policy['j1_max_deviation_deg']=0
        r=b.solve_points(p,[0]*7,Backend(),s,budget=None,multiple_seeds=False,joint_preference=policy)
        self.assertFalse(r['geometric_checks_passed'])
        self.assertTrue(all('J1偏移' in row['reason'] for row in r['rows']))

    def test_refined_candidate_is_officially_resolved_and_rechecked(self):
        class WristBackend(Backend):
            def solve(self,seed,target):
                self.calls.append((seed.copy(),target.copy()))
                q=seed.copy() if seed[6] else np.array([4.,0,0,0,0,0,0])
                self.targets[tuple(q)]=target.copy();return 0,q
            def fk(self,q):return self.targets[tuple(q)]
            def check_state(self,q):pass
            def check_edge(self,a,z):self.edges.append((a,z))
            def preferred_seed(self,q,target,previous,initial,policy,stop):return np.array([0,0,0,0,0,0,10.])
        _,p,s=fixture();p['segments'][0]['poses']=p['segments'][0]['poses'][:1];s['point_counts']=[1]
        backend=WristBackend();r=b.solve_points(p,[0]*7,backend,s,multiple_seeds=False,joint_preference=j.validate())
        self.assertEqual(len(backend.calls),4)
        self.assertEqual(r['rows'][0]['reference_kind'],'weighted_redundancy_refinement')
        self.assertEqual(r['rows'][0]['joint_deg'],[0,0,0,0,0,0,10.])
        self.assertEqual(r['joint_motion_statistics']['total_travel_deg'],[0,0,0,0,0,0,10.])
        self.assertFalse(r['physical_motion_sent'])

    def test_bad_endpoint_not_reused_as_seed_but_actual_incoming_edge_is_kept(self):
        _,p,s=fixture();backend=Backend();backend.point=lambda target:len(backend.calls)!=1
        r=b.solve_points(p,[0]*7,backend,s,multiple_seeds=False)
        self.assertFalse(r['rows'][0]['point_checked'])
        self.assertEqual(r['rows'][1]['primary_seed_joint_deg'],[0]*7)
        np.testing.assert_array_equal(backend.edges[0][0],r['rows'][0]['joint_deg'])

    def test_missing_endpoint_is_not_bridged_and_mislabeled_as_passed(self):
        _,p,s=fixture();backend=Backend(accept=lambda t:len(backend.calls)!=2)
        r=b.solve_points(p,[0]*7,backend,s,multiple_seeds=False)
        self.assertFalse(r['rows'][1]['ik_ok']);self.assertTrue(r['rows'][2]['point_checked'])
        self.assertFalse(r['rows'][2]['edge_checked']);self.assertIn('不跨过',r['rows'][2]['reason'])

    def test_joint_limit_diagnostic_identifies_j7_and_edge_start(self):
        backend=OfficialBackend.__new__(OfficialBackend);backend.checked=0;backend.cancel=None
        backend.low=np.full(7,-170.);backend.high=np.full(7,170.);backend.high[6]=108.99949094568781
        q=np.zeros(7);q[6]=105.94755554199219
        with self.assertRaisesRegex(ValueError,'J7=105.948') as captured:backend.check_state(q)
        self.assertAlmostEqual(captured.exception.check_detail['margin_deg'],3.0519354,places=5)
        with self.assertRaisesRegex(ValueError,'连线起点') as captured:backend.check_edge(q,np.zeros(7))
        self.assertEqual(captured.exception.check_detail['edge_sample'],0)

    def test_budget_still_caps_official_calls_with_refinement(self):
        _,p,s=fixture();backend=Backend();backend.preferred_seed=lambda *a:np.array([0,0,0,0,0,0,10.])
        r=b.solve_points(p,[0]*7,backend,s,budget=1,multiple_seeds=False,joint_preference=j.validate())
        self.assertEqual([row['ik_calls'] for row in r['rows']],[1,1,1])


if __name__=='__main__':unittest.main(verbosity=2)
