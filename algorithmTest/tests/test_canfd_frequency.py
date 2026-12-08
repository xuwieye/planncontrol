"""Frequency plans and settings: original targets retained, no robot access."""
import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'d405_handeye'))
from cleanbot_hardware.canfd_profile import profile
from cleanbot_hardware.client import HardwareConfig,RobotError
from cleanbot_hardware.continuous_joint_plan import build,bezier
from cleanbot_hardware.canfd_stream import samples_for
from cleanbot_hardware.gui_service import GuiService

class Tests(unittest.TestCase):
    def test_only_supported_frequencies_and_vendor_follow_modes(self):
        for bad in (0,20,100,500,True,50.,'50'):
            with self.assertRaises(ValueError):profile(bad)
        self.assertEqual(profile(50)['period_ns'],20_000_000)
        self.assertFalse(profile(50)['follow']);self.assertTrue(profile(200)['follow'])

    def test_service_setting_clears_approval_and_cannot_change_while_busy(self):
        s=GuiService(HardwareConfig());s.prechecked=True
        s.set_canfd_frequency(50)
        self.assertFalse(s.prechecked or s.config.allow_motion)
        self.assertEqual(s.config.canfd_frequency_hz,50)
        s.busy=True
        with self.assertRaises(RobotError):s.set_canfd_frequency(200)
        self.assertEqual(s.config.canfd_frequency_hz,50)

    def test_both_plans_retain_every_target_bound_derivatives_and_C2(self):
        q=[[float(x),x*.2,0,0,0,0,0] for x in (0,1.01,2.34,4.98,4.1)]
        p={'phases':[{'name':'p','waypoints_deg':q}]}
        for period in (.005,.02):
            plan=build(p,[30]*7,[100]*7,speed_percent=30,sample_period_s=period)
            samples=samples_for(plan,None)
            for knot in plan['knots']:
                np.testing.assert_allclose(samples[knot['tick']],knot['joint_deg'],atol=2e-5,rtol=0)
                self.assertAlmostEqual(knot['time_s'],knot['tick']*period)
            for name,limit in plan['derivative_limits'].items():
                self.assertTrue(np.all(np.array(plan['peak_derivative_bounds'][name])<=np.array(limit)*(1+1e-9)))
            for left,right in zip(plan['edges'][:-1],plan['edges'][1:]):
                a=np.asarray(left['control_deg']);b=np.asarray(right['control_deg'])
                for order in (1,2):
                    a=(6-order)*np.diff(a,axis=0)/left['duration_s']
                    b=(6-order)*np.diff(b,axis=0)/right['duration_s']
                    np.testing.assert_allclose(a[-1],b[0],atol=1e-8,rtol=0)
            self.assertEqual(plan['phases'],p['phases'])

if __name__=='__main__':sys.argv=sys.argv[:1];unittest.main(verbosity=2)
