"""Analytic time planning, synthetic targets only; no robot/SDK connection."""
import copy
import math
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'d405_handeye'))
from cleanbot_hardware.timed_joint_plan import build,evaluate,V_PEAK,A_PEAK,J_PEAK


def program():
    return {'phases':[{'name':'a','waypoints_deg':[[0.]*7,[10.,-30.,0,0,0,0,0],
        [10.,-30.,0,0,0,0,0],[-160.,40.,1,2,3,4,5]]},
        {'name':'b','waypoints_deg':[[0,1,2,3,4,5,6]]}]}


class Tests(unittest.TestCase):
    def plan(self,**kwargs):return build(program(),[100.]*7,[200.]*7,jerk_deg_s3=1000.,**kwargs)

    def test_original_angles_order_duplicates_no_shortest_wrap(self):
        p=program();before=copy.deepcopy(p);plan=build(p,[100]*7,[200]*7,jerk_deg_s3=1000)
        self.assertEqual(p,before);self.assertEqual(plan['phases'],p['phases'])
        targets=[q for phase in p['phases'] for q in phase['waypoints_deg']]
        self.assertEqual([k['joint_deg'] for k in plan['knots']],targets)
        self.assertEqual(plan['edges'][2]['maximum_joint_delta_deg'],170.)
        p['phases'][0]['waypoints_deg'][0][0]=20
        self.assertEqual(plan['knots'][0]['joint_deg'][0],0)
        self.assertFalse(plan['hardware_executable'] or plan['physical_motion_sent'])

    def test_analytic_derivative_bounds_and_grid_at_every_knot(self):
        plan=self.plan(speed_percent=30);limits=plan['derivative_limits']
        for key,values in plan['peak_derivatives'].items():
            self.assertTrue(all(x<=y*(1+1e-12) for x,y in zip(values,limits[key])))
        for k in plan['knots']:
            self.assertAlmostEqual(k['time_s'],k['tick']*.005)
            state=evaluate(plan,k['time_s'])
            self.assertEqual(state['joint_deg'],k['joint_deg'])
            self.assertEqual(state['velocity_deg_s'],[0]*7)
            self.assertEqual(state['acceleration_deg_s2'],[0]*7)
        self.assertEqual(plan['sample_count'],plan['knots'][-1]['tick']+1)

    def test_curve_remains_on_bound_joint_linear_edge_no_overshoot(self):
        plan=self.plan()
        for i,e in enumerate(plan['edges']):
            first,last=plan['knots'][i:i+2]
            for fraction in (.01,.2113248654,.5,.7886751346,.99):
                state=evaluate(plan,first['time_s']+fraction*e['duration_s'])
                for a,b,x in zip(first['joint_deg'],last['joint_deg'],state['joint_deg']):
                    self.assertTrue(min(a,b)-1e-10<=x<=max(a,b)+1e-10)
                for key in ('velocity_deg_s','acceleration_deg_s2','jerk_deg_s3'):
                    self.assertTrue(all(abs(x)<=y*(1+1e-10) for x,y in zip(state[key],plan['derivative_limits'][key])))

    def test_lower_speed_never_shortens_plan_and_cancellation(self):
        self.assertGreaterEqual(self.plan(speed_percent=20)['duration_s'],self.plan(speed_percent=60)['duration_s'])
        with self.assertRaisesRegex(ValueError,'取消'):self.plan(cancel=lambda:True)

    def test_invalid_inputs_and_single_target(self):
        for field in ([0]*7,[1]*6,[float('inf')]*7,[True]*7):
            with self.assertRaises(ValueError):build(program(),field,[1]*7)
        for period in (.001,.02,True,float('nan')):
            with self.assertRaises(ValueError):build(program(),[1]*7,[1]*7,period_s=period)
        for speed in (0,101,30.5,True):
            with self.assertRaises(ValueError):self.plan(speed_percent=speed)
        for p in ({'phases':[]},{'phases':[{'name':'empty','waypoints_deg':[]}]}):
            with self.assertRaises(ValueError):build(p,[1]*7,[1]*7)
        plan=build({'phases':[{'name':'single','waypoints_deg':[[0]*7]}]},[1]*7,[1]*7)
        self.assertEqual(evaluate(plan,0)['joint_deg'],[0]*7)
        self.assertEqual(plan['duration_s'],0)


if __name__=='__main__':unittest.main(verbosity=2)
