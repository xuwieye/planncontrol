"""Analytic constraints, knot continuity and immutable source, no devices."""
import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'d405_handeye'))
from cleanbot_hardware import continuous_joint_plan as c
from cleanbot_hardware.continuous_curve_audit import audit


def source(rows):return {'phases':[{'name':'test','waypoints_deg':rows}]}


class Tests(unittest.TestCase):
    def test_exact_original_knots_and_c2_shared_nonzero_velocities(self):
        rows=[[x,2*x,0,0,0,0,0] for x in (0,1,3,4,3,2)]
        original=source(rows);before=copy.deepcopy(original)
        p=c.build(original,[100]*7,[200]*7)
        self.assertEqual(original,before)
        self.assertGreater(p['summary']['interior_nonstationary_knots'],0)
        self.assertEqual(p['knots'][3]['velocity_deg_s'],[0]*7)
        for i,k in enumerate(p['knots']):
            np.testing.assert_allclose(c.evaluate(p,k['time_s'])['joint_deg'],rows[i],atol=1e-12)
            if 0<i<len(rows)-1:
                first,last=p['edges'][i-1:i+1]
                P=np.asarray(first['control_deg']);Q=np.asarray(last['control_deg'])
                np.testing.assert_allclose(5*(P[-1]-P[-2])/first['duration_s'],5*(Q[1]-Q[0])/last['duration_s'],atol=1e-11)
                np.testing.assert_allclose(20*(P[-1]-2*P[-2]+P[-3])/first['duration_s']**2,
                    20*(Q[2]-2*Q[1]+Q[0])/last['duration_s']**2,atol=1e-9)

    def test_dense_derivatives_bounded_and_no_axis_overshoot_random_reversals(self):
        rng=np.random.default_rng(23);rows=rng.uniform(-80,80,(40,7)).tolist()
        p=c.build(source(rows),[90]*7,[120]*7,jerk_deg_s3=300,speed_percent=45)
        for key,b in p['peak_derivative_bounds'].items():
            self.assertTrue(np.all(np.array(b)<=np.array(p['derivative_limits'][key])*(1+1e-9)))
        for i,edge in enumerate(p['edges']):
            P=np.array(edge['control_deg']);T=edge['duration_s'];u=np.linspace(0,1,501)[:,None,None]
            q=c.bezier(np.broadcast_to(P,(len(u),6,7)),u)
            self.assertTrue(np.all(q>=np.minimum(rows[i],rows[i+1])-1e-10))
            self.assertTrue(np.all(q<=np.maximum(rows[i],rows[i+1])+1e-10))
            for order,key in enumerate(('velocity_deg_s','acceleration_deg_s2','jerk_deg_s3'),1):
                P=(6-order)*np.diff(P,axis=0)/T
                values=c.bezier(np.broadcast_to(P,(len(u),len(P),7)),u)
                self.assertTrue(np.all(np.abs(values)<=np.array(p['peak_derivative_bounds'][key])+1e-8))

    def test_serialized_ticks_preserve_all_original_targets_and_only_approach_stops(self):
        p=c.build(source([[x]*7 for x in (.1,.2,.3)]),[50]*7,[100]*7,entry_joint_deg=[0]*7)
        data,stats=c.payload(p);rows=[json.loads(s)['point'] for s in data.splitlines()]
        self.assertEqual(len(rows),p['sample_count'])
        for k in p['knots']:self.assertEqual(rows[k['tick']],[round(v*1000) for v in k['joint_deg']])
        self.assertEqual(p['knots'][1]['velocity_deg_s'],[0]*7)
        self.assertGreater(max(p['knots'][2]['velocity_deg_s']),0)
        self.assertLessEqual(stats['maximum_serialization_error_deg'],.00050000001)

    def test_cancel_invalid_and_new_curve_fails_are_not_old_linear_audit(self):
        with self.assertRaisesRegex(ValueError,'取消'):c.build(source([[0]*7,[1]*7]),[10]*7,[20]*7,cancel=lambda:True)
        for invalid in (True,0,float('nan')):
            with self.assertRaises(ValueError):c.build(source([[0]*7,[1]*7]),[10]*7,[20]*7,jerk_deg_s3=invalid)
        p=c.build(source([[0]*7,[1]*7,[2]*7]),[50]*7,[100]*7)
        class Reject:
            def check_state(self,q):
                if .3<q[0]<.8:raise ValueError('restricted curve')
        r=audit(p,Reject());self.assertFalse(r['passed']);self.assertIn('restricted curve',r['reason'])

    def test_actual_1361_angles_and_170_degree_branch_retained(self):
        file=ROOT.parents[1]/'outputs/continuous_motion_20261104/original_bundle/joint_program.json'
        if not file.exists():self.skipTest('Local immutable full fixture absent on isolated host')
        program=json.loads(file.read_text(encoding='utf-8'));raw=file.read_bytes()
        p=c.build(program,[180,180,225,225,225,225,225],[600]*7,speed_percent=30)
        self.assertEqual(p['phases'],program['phases'])
        self.assertEqual(len(p['knots']),1361)
        self.assertGreater(p['summary']['maximum_original_joint_step_deg'],170)
        self.assertEqual(p['summary']['edges_over_45_deg'],42)
        self.assertGreater(p['summary']['interior_nonstationary_knots'],1000)
        self.assertEqual(raw,file.read_bytes())

    def test_cache_only_reuses_identical_curve_and_bound_context_in_same_process(self):
        class Count:
            count=0
            def check_state(self,q):self.count+=1
        backend=Count();p=c.build(source([[0]*7,[1]*7,[2]*7]),[50]*7,[100]*7)
        first=audit(p,backend,cache_context=b'unit-test-fresh-models-settings-1');n=backend.count
        again=audit(p,backend,cache_context=b'unit-test-fresh-models-settings-1')
        self.assertTrue(first['passed'] and again['passed'])
        self.assertEqual(backend.count,n);self.assertEqual(again['process_local_cached_edges'],2)
        audit(p,backend,cache_context=b'unit-test-changed-models-settings-2')
        self.assertGreater(backend.count,n)
        p['edges'][0]['control_deg'][2][0]+=.001;n=backend.count
        third=audit(p,backend,cache_context=b'unit-test-fresh-models-settings-1')
        self.assertEqual(third['process_local_cached_edges'],1);self.assertGreater(backend.count,n)


if __name__=='__main__':
    sys.argv=sys.argv[:1];unittest.main(verbosity=2)
