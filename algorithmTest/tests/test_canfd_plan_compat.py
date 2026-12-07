"""Frequency reuse and fault diagnostics. No SDK transport or robot calls."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
import test_canfd_stream as transport
from cleanbot_hardware.client import RobotError
from cleanbot_hardware.continuous_joint_plan import build,evaluate
from cleanbot_hardware.canfd_plan_compat import prepare_for_frequency,resample_checked_50hz
from cleanbot_hardware.canfd_stream import samples_for,tracking_observation,tracking_failure_text


class Tests(unittest.TestCase):
    def plan(self):
        program={'phases':[{'name':'a','waypoints_deg':[
            [x,x*.2,0,0,0,0,0] for x in (1.,2.34,4.98,175.48,170.)]},
            {'name':'b','waypoints_deg':[[169.,4.,1.,0,0,0,0],[168.,5.,2.,0,0,0,0]]}]}
        p=build(program,[100]*7,[100]*7,speed_percent=20,sample_period_s=.02,
            entry_joint_deg=[0.]*7)
        p.update(curve_geometry_checked=True,curve_audit=dict(passed=True,
            model_sha256={'robot':'current'},internal_checks='verified_cache_only'),
            source_program_sha256='current-source')
        return p

    def test_same_curve_time_targets_and_derivatives_at_4x_samples(self):
        p=self.plan();before=copy.deepcopy(p);fine=resample_checked_50hz(p)
        self.assertEqual(p,before)
        for key in ('phases','source_program_sha256','original_target_sha256','duration_s',
            'speed_percent','derivative_limits','peak_derivative_bounds','tangent_scale'):
            self.assertEqual(fine[key],p[key])
        self.assertEqual(fine['sample_count'],4*(p['sample_count']-1)+1)
        self.assertEqual(fine['summary']['sample_count'],fine['sample_count'])
        np.testing.assert_array_equal(samples_for(fine,None)[::4],samples_for(p,None))
        for t in np.linspace(0,p['duration_s'],143):
            self.assertEqual(evaluate(p,float(t)),evaluate(fine,float(t)))
        for a,b in zip(p['edges'],fine['edges']):
            self.assertEqual(a['control_deg'],b['control_deg'])
            self.assertEqual(a['duration_s'],b['duration_s'])
            self.assertEqual(a['ticks']*4,b['ticks'])
        for a,b in zip(p['knots'],fine['knots']):
            self.assertEqual(a['joint_deg'],b['joint_deg'])
            self.assertEqual(a['time_s'],b['time_s'])
            self.assertEqual(a['tick']*4,b['tick'])
        self.assertGreater(fine['summary']['maximum_original_joint_step_deg'],170.)
        self.assertFalse(fine['sampling_reuse']['physical_tracking_validated'])

    def test_unchecked_curve_or_changed_time_grid_is_rejected(self):
        for edit in (lambda p:p.update(curve_geometry_checked=False),
            lambda p:p['curve_audit'].update(passed=False),
            lambda p:p.update(period_s=.005),
            lambda p:p['edges'][0].update(ticks=2),
            lambda p:p['knots'][1].update(time_s=999),
            lambda p:p.update(sample_count=2),
            lambda p:p.update(duration_s=float('nan'))):
            with self.subTest(edit=edit):
                p=self.plan();edit(p)
                with self.assertRaises(RobotError):resample_checked_50hz(p)

    def test_existing_200hz_result_remains_preferred(self):
        sentinel=object();prepare=Mock(return_value=sentinel)
        self.assertIs(prepare_for_frequency(prepare,'program','path',sample_period_s=.005,
            cached_internal_only=True),sentinel)
        self.assertEqual(prepare.call_count,1)

    def test_only_cache_miss_retries_identical_bindings_at_20ms(self):
        checked=self.plan();prepare=Mock(side_effect=[RobotError(
            '连续曲线尚未预计算或参数已变化：100段未命中'),checked])
        args=('program','path',[100]*7,[100]*7)
        opts=dict(speed_percent=20,entry_joint_deg=[0.]*7,cached_internal_only=True,
            jerk_deg_s3=6000,cancel=None)
        fine=prepare_for_frequency(prepare,*args,sample_period_s=.005,**opts)
        self.assertEqual(fine['period_s'],.005)
        self.assertEqual(prepare.call_count,2)
        for call,period in zip(prepare.call_args_list,(.005,.02)):
            self.assertEqual(call.args,args)
            self.assertEqual(call.kwargs,dict(opts,sample_period_s=period))
        self.assertEqual(fine['curve_audit']['model_sha256'],checked['curve_audit']['model_sha256'])

    def test_no_retry_on_other_failures_or_50hz_or_precompute(self):
        for message,period,cached in (
            ('actual entry collision',.005,True),('source changed',.005,True),
            ('连续曲线尚未预计算或参数已变化：missing',.02,True),
            ('连续曲线尚未预计算或参数已变化：missing',.005,False)):
            prepare=Mock(side_effect=RobotError(message))
            with self.assertRaisesRegex(RobotError,message):
                prepare_for_frequency(prepare,'p',sample_period_s=period,cached_internal_only=cached)
            self.assertEqual(prepare.call_count,1)

    def test_second_missing_or_entry_failure_is_not_authorization(self):
        prepare=Mock(side_effect=[RobotError('连续曲线尚未预计算或参数已变化：missing'),
            RobotError('实际姿态→首点进场曲线检查失败')])
        with self.assertRaisesRegex(RobotError,'进场曲线检查失败'):
            prepare_for_frequency(prepare,'p',sample_period_s=.005,cached_internal_only=True)

    def test_tracking_diagnostic_labels_last_observation_without_relaxing_guard(self):
        samples=np.asarray([[1,96.38,3,4,5,6,7]],np.float32)
        state=dict(joint=[1,103.82,3,4,5,6,7],_feedback_monotonic=1.)
        row=tracking_observation(samples,1,state,.02,1.002)
        self.assertEqual(row['worst_joint'],2)
        self.assertAlmostEqual(row['maximum_error_deg'],7.44,places=4)
        self.assertAlmostEqual(row['feedback_age_ms'],2.)
        self.assertFalse(row['exact_native_fault_packet'])
        text=tracking_failure_text('持续关节跟踪偏差超过5°/250ms',
            dict(frequency_hz=50,last_tracking_observation=row))
        for word in ('J2','96.380','103.820','7.440','50Hz低跟随','200Hz高跟随','非原生触发瞬间'):
            self.assertIn(word,text)
        self.assertEqual(tracking_failure_text('SDK failure',dict(frequency_hz=50)),'SDK failure')


class StreamReuseTests(unittest.TestCase):
    def test_canfd_no_longer_requires_checked_profile_fallback(self):
        from cleanbot_hardware import continuous_curve_audit as audit
        from unittest.mock import patch
        import json
        fixture=transport.Tests('test_selected_50hz_reaches_planner_runner_and_summary')
        fixture.setUp()
        try:
            with patch.object(audit,'prepare',side_effect=AssertionError('CANFD must not prepare full geometry')):
                fixture.execute()
            summary=fixture.client.last_connected_summary
            self.assertTrue(summary['completed'])
            self.assertEqual(transport.Runner.last.frequency_hz,200)
            self.assertEqual(summary['frequency_hz'],200)
            self.assertTrue(summary['follow'])
            self.assertFalse(summary['curve_geometry_checked'])
            self.assertTrue(summary['entry_curve_audit']['passed'])
            self.assertEqual(summary['computation_policy']['mode'],'recompute_every_request')
            plan=json.loads(Path(summary['plan_path']).read_text())
            self.assertEqual(plan['period_s'],.005)
            self.assertEqual(plan['phases'],fixture.program['phases'])
            self.assertFalse(fixture.sdk.moves or fixture.sdk.uploads or fixture.sdk.starts)
        finally:
            fixture.tearDown()


if __name__=='__main__':sys.argv=sys.argv[:1];unittest.main(verbosity=2)
