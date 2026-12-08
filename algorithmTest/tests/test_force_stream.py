"""Synthetic force stream lifecycle and wire-unit contracts, no devices."""
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from cleanbot_hardware import force_stream as f
from cleanbot_hardware.force_wiping import WipingSettings
from cleanbot_hardware.force_udp import decode
from cleanbot_hardware.client import RobotError


class Client:
    def __init__(self):
        self.lock=threading.RLock();self.cancelled=threading.Event();self.calls=[];self.q=[0.]*7;self.start_code=0
        self._feedback_restriction_model=None;self._canfd_native=None;self.active=False
        self.config=SimpleNamespace(speed_percent=30,plan_jerk_deg_s3=6000.,target_tolerance_deg=.05,point_timeout_s=2.)
    def require(self):return self
    def verified_feedback(self):
        if self.active:raise AssertionError('no getters during stream')
        return {'state':{'joint':self.q.copy(),'pose':[0.]*6}}
    def keypoint_dynamics(self):return ([60.]*7,[100.]*7)
    def rm_start_force_position_move(self):self.calls.append('start');return self.start_code
    def rm_force_position_move(self,*a):raise AssertionError('must use native sender, not Python perframe')
    def rm_stop_force_position_move(self):self.calls.append('force_off');return 0
    def rm_set_arm_stop(self):self.calls.append('stop');return 0


class Runner:
    def __init__(self,client):
        self.client=client;self.sent=0;self.released=False;self.settled=False;self.cancelled=False;self.run_called=False
        self.latency_held=False;self.latency_setup_count=0;self.latency_activation_calls=0
    def configure_frequency(self,hz):self.hz=hz
    def enable_monitor_watchdog(self,seconds):self.monitor_watchdog_s=seconds
    def bind_sdk(self,arm):pass
    def configure_force(self,settings,limits,poses):self.poses=poses;self.command_parameters=settings.sdk_parameters()
    def prepare_realtime(self):return {'synthetic':True}
    def activate_timing(self):
        self.latency_activation_calls+=1
        if not self.latency_held:self.latency_setup_count+=1;self.latency_held=True
    def attach_feedback(self,feedback,samples,tolerance):self.samples=samples
    def read_feedback(self):
        time.sleep(.002);k=min(max(0,self.sent-1),len(self.samples)-1)
        return dict(joint=self.samples[k].tolist(),pose=self.poses[k].tolist(),joint_speed_deg_s=[0.]*7,
            force={'tool_zero_force_data':[0.,0.,5.,0.,0.,0.]},arm_current_status='move_through_force_pose' if self.client.active else 'idle',
            _feedback_monotonic=time.monotonic(),feedback_source='synthetic_udp')
    def stats(self):return {'sent_samples':self.sent,'native_endpoint_verified':self.settled}
    def feedback(self,receipt_ns,settled=False):self.settled=settled
    def release_contact(self):self.released=True
    def cancel(self):self.cancelled=True
    def stop_feedback(self):pass
    def close(self):self.client.active=False;self.latency_held=False
    def run(self,samples,timeout):
        self.activate_timing()
        self.client.calls.append('stream');self.run_called=True;self.client.active=True;self.sent=1;deadline=time.monotonic()+2
        while not self.released and not self.cancelled and time.monotonic()<deadline:time.sleep(.002)
        if not self.released:return 1
        self.client.calls.append('contact_released')
        for i in range(2,len(samples)+1):
            if self.cancelled:return 1
            self.sent=i;time.sleep(.003)
        while not self.settled and not self.cancelled and time.monotonic()<deadline:time.sleep(.002)
        return 0 if self.settled else 1 if self.cancelled else 6


class Feedback:
    def __init__(self,client):self.client=client
    def open(self):pass
    def close(self):pass


class Model:
    def __init__(self,path):pass
    def fk(self,q):return np.eye(4)


class Tests(unittest.TestCase):
    def run_case(self,modify=None,confirmed=True,on_sample=None,sha_func=None,limits=None,
                 settings=None,profile_settings=None,verify_endpoint_position=True,**options):
        with tempfile.TemporaryDirectory() as temp:
            client=Client();runner=Runner(client)
            if modify:modify(client,runner)
            program={'phases':[{'name':'contact','waypoints_deg':[[0.]*7,[.001]*7]}]}
            draft={'tool_tcp_mm_deg':[0.]*6,'model_sha256':{'physical_model.urdf':'digest'},
                'phases':[{'name':'contact','points':[{'brush_pose_m_rad':[0.]*6}]*2}]}
            profile={'tool':{'pose':[0.]*6},'force_settings_defaults':profile_settings or {'tool_z_sign':1}}
            with patch.object(f,'validate_profile',return_value=profile),patch.object(f,'idle'),\
                patch.object(f,'load_program',return_value=(program,'digest')),patch.object(f,'make_draft',return_value=draft),\
                patch.object(f,'sha',side_effect=sha_func or (lambda path:'digest')),patch('cleanbot_hardware.offline_kinematics.Arm',Model):
                try:
                    result=f.execute(client,temp,Path(temp)/'joint.json','profile',settings or WipingSettings(axis_profile='z_force_other_spring'),0,
                        {'contact_settle_s':.01,'contact_timeout_s':.3,**(limits or {})},cancel=lambda:False,confirmed=confirmed,
                        frequency_hz=50,runner_factory=lambda:runner,feedback_factory=Feedback,on_sample=on_sample,
                        verify_endpoint_position=verify_endpoint_position,**options)
                    return result,client,runner
                except Exception as error:
                    reports=list(Path(temp).glob('force_stream_runs/*/result.json'))
                    error.synthetic_report=json.loads(reports[-1].read_text()) if reports else getattr(client,'last_force_summary',None)
                    events=list(Path(temp).glob('force_stream_runs/*/stop_event.json'))
                    error.synthetic_stop_event=json.loads(events[-1].read_text()) if events else None
                    error.synthetic_client=client;error.synthetic_runner=runner;raise

    def test_wiping_speed_changes_trajectory_timing_without_changing_send_frequency(self):
        slow,client,runner=self.run_case(speed_percent=5)
        faster,_,_=self.run_case(speed_percent=70)
        self.assertEqual(client.config.speed_percent,30)
        self.assertEqual(runner.hz,50)
        self.assertEqual(slow['speed_percent'],5)
        self.assertEqual(faster['speed_percent'],70)
        self.assertEqual(slow['speed_application'],'joint_time_plan')
        self.assertEqual(slow['period_s'],faster['period_s'])
        self.assertGreater(slow['internal_plan_summary']['duration_s'],faster['internal_plan_summary']['duration_s'])
        self.assertEqual(slow['effective_sdk_parameters'],faster['effective_sdk_parameters'])
        np.testing.assert_allclose(runner.samples[-1],[.001]*7,atol=1e-8)

    def test_invalid_speed_never_enables_force_or_starts_scheduler(self):
        with self.assertRaisesRegex(RobotError,'擦拭执行速度') as caught:
            self.run_case(speed_percent=101)
        self.assertEqual(caught.exception.synthetic_client.calls,[])
        self.assertFalse(caught.exception.synthetic_runner.run_called)

    def test_independent_negative_reaction_does_not_reverse_positive_sdk_command(self):
        settings=WipingSettings(axis_profile='z_force_other_spring',tool_z_sign=1,measured_force_z_sign=-1)
        def modify(c,r):
            original=r.read_feedback
            def read():
                row=original();row['force']['tool_zero_force_data'][2]=-5.;return row
            r.read_feedback=read
        result,client,runner=self.run_case(modify,settings=settings,
            profile_settings={'tool_z_sign':1,'measured_force_z_sign':-1})
        self.assertTrue(result['completed']);self.assertTrue(result['contact_verified'])
        self.assertEqual(runner.command_parameters['desired_force'][2],5.)
        self.assertEqual(runner.command_parameters['mode'],1)
        self.assertEqual(result['sdk_command_force_z_n'],5.)
        self.assertEqual(result['expected_measured_force_z_n'],-5.)
        self.assertEqual(result['debug']['target_force_z'],-5.)
        self.assertEqual(result['debug']['measured_force_z'],-5.)
        self.assertEqual(result['debug']['force_error_z'],0.)
        self.assertEqual(result['last_feedback']['tool_z_force_n'],5.)

    def test_pose_frame_is_validated_even_with_wide_path_limits(self):
        raw_offset=.216
        correction=np.eye(4);correction[0,3]=-raw_offset
        def modify(client,runner):
            original=client.verified_feedback
            def read():
                feedback=original()
                feedback['state']['pose'][0]=raw_offset
                return feedback
            client.verified_feedback=read
            runner.configure_pose_feedback=lambda value:setattr(runner,'correction',value)
        with patch.object(f,'verify_readback_transform',return_value=(correction,{'verified':True})) as verify:
            result,_,runner=self.run_case(modify,limits={'max_offset_mm':10000.,'max_tilt_deg':1800.})
        verify.assert_called_once()
        self.assertTrue(result['completed'])
        self.assertTrue(result['controller_pose_correction']['verified'])
        self.assertAlmostEqual(result['initial_raw_tcp_vs_encoder_fk_mm'],216.)
        np.testing.assert_array_equal(runner.correction,correction)

    def test_independent_reaction_cannot_inherit_old_same_sign_profile_silently(self):
        settings=WipingSettings(tool_z_sign=1,measured_force_z_sign=-1)
        with self.assertRaisesRegex(RobotError,'实测接触反力方向') as caught:self.run_case(settings=settings)
        self.assertEqual(caught.exception.synthetic_client.calls,[])
        self.assertFalse(caught.exception.synthetic_runner.run_called)

    def test_range_contact_acceptance_streams_at_2n_without_claiming_5n_stability(self):
        def modify(c,r):
            original=r.read_feedback
            def read():
                row=original();row['force']['tool_zero_force_data'][2]=2.;return row
            r.read_feedback=read
        settings=WipingSettings(axis_profile='z_force_other_motion')
        result,client,runner=self.run_case(modify,settings=settings,limits={
            'contact_min_force_n':1.,'contact_max_force_n':10.,'force_error_timeout_s':.01})
        self.assertTrue(result['completed']);self.assertTrue(result['contact_verified'])
        self.assertFalse(result['target_force_verified']);self.assertTrue(runner.released)
        self.assertEqual(result['contact_acceptance_policy'],'contact_force_range')
        self.assertTrue(result['last_feedback']['contact_force_in_range'])
        self.assertEqual(result['effective_sdk_parameters']['control_mode'],[3,3,4,3,3,3])
        self.assertEqual(result['last_feedback']['effective_sdk_parameters'],result['effective_sdk_parameters'])
        self.assertEqual(client.calls[-2:],['force_off','stop'])

    def test_range_high_prestart_force_blocks_force_on_and_sender(self):
        def modify(c,r):
            original=r.read_feedback
            def read():
                row=original();row['force']['tool_zero_force_data'][2]=10.1;return row
            r.read_feedback=read
        with self.assertRaisesRegex(RobotError,'接触力超过允许上限') as caught:
            self.run_case(modify,limits={'contact_min_force_n':1.,'contact_max_force_n':10.})
        error=caught.exception
        self.assertEqual(error.synthetic_client.calls,[]);self.assertFalse(error.synthetic_runner.run_called)
        self.assertEqual(error.synthetic_report['failure_code'],'contact_force_high')
        self.assertEqual(error.synthetic_report['trigger_feedback']['execution']['stage'],'prestart')

    def test_range_negative_raw_reaction_uses_explicit_measurement_sign(self):
        def modify(c,r):
            original=r.read_feedback
            def read():
                row=original();row['force']['tool_zero_force_data'][2]=-2.;return row
            r.read_feedback=read
        result,_,runner=self.run_case(modify,settings=WipingSettings(axis_profile='z_force_other_motion',
            tool_z_sign=1,measured_force_z_sign=-1),profile_settings={'tool_z_sign':1,'measured_force_z_sign':-1},
            limits={'contact_min_force_n':1.,'contact_max_force_n':10.})
        self.assertTrue(result['completed']);self.assertEqual(result['last_feedback']['tool_z_force_n'],2.)
        self.assertEqual(runner.command_parameters['desired_force'][2],5.)

    def test_range_active_upper_limit_stops_immediately_after_contact(self):
        def modify(c,r):
            original=r.read_feedback
            def read():
                row=original();row['force']['tool_zero_force_data'][2]=10.1 if r.released else 2.;return row
            r.read_feedback=read
        with self.assertRaisesRegex(RobotError,'接触力超过允许上限') as caught:
            self.run_case(modify,limits={'contact_min_force_n':1.,'contact_max_force_n':10.})
        report=caught.exception.synthetic_report
        self.assertTrue(report['contact_verified']);self.assertFalse(report['completed'])
        self.assertEqual(report['failure_code'],'contact_force_high')
        self.assertEqual(report['trigger_feedback']['execution']['measured_signed_tool_z_force_n'],10.1)
        self.assertEqual(caught.exception.synthetic_client.calls[-2:],['force_off','stop'])

    def test_range_small_target_does_not_apply_disabled_legacy_threshold(self):
        def modify(c,r):
            original=r.read_feedback
            def read():
                row=original();row['force']['tool_zero_force_data'][2]=.2;return row
            r.read_feedback=read
        result,_,_=self.run_case(modify,settings=WipingSettings(target_force_n=.5,axis_profile='z_force_other_motion'),
            limits={'contact_min_force_n':.1,'contact_max_force_n':1.})
        self.assertTrue(result['completed']);self.assertEqual(result['limits']['contact_threshold_n'],1.)

    def test_range_low_initial_force_times_out_without_releasing_contact(self):
        def modify(c,r):
            original=r.read_feedback
            def read():
                row=original();row['force']['tool_zero_force_data'][2]=.5;return row
            r.read_feedback=read
        with self.assertRaisesRegex(RobotError,'区间接触未在时限内建立') as caught:
            self.run_case(modify,limits={'contact_min_force_n':1.,'contact_max_force_n':10.,'lost_contact_s':.01})
        self.assertEqual(caught.exception.synthetic_report['failure_code'],'contact_not_established')
        self.assertFalse(caught.exception.synthetic_runner.released)

    def test_range_endpoint_low_force_cannot_complete_during_loss_grace(self):
        def modify(c,r):
            original=r.read_feedback
            def read():
                row=original();row['force']['tool_zero_force_data'][2]=.5 if r.released else 2.;return row
            r.read_feedback=read
        with self.assertRaisesRegex(RobotError,'末点力/位姿确认超时') as caught:
            self.run_case(modify,limits={'contact_min_force_n':1.,'contact_max_force_n':10.,'lost_contact_s':3.})
        self.assertTrue(caught.exception.synthetic_report['contact_verified'])
        self.assertFalse(caught.exception.synthetic_runner.settled)
        self.assertFalse(caught.exception.synthetic_report['last_feedback']['contact_force_in_range'])

    def test_invalid_range_does_not_start_force(self):
        for pair in ((1,None),(None,10),(True,10),(1,float('nan')),(6,10),(1,16)):
            with self.subTest(pair=pair),self.assertRaises(ValueError) as caught:
                self.run_case(limits=dict(zip(('contact_min_force_n','contact_max_force_n'),pair)))
            self.assertEqual(caught.exception.synthetic_client.calls,[])
            self.assertFalse(caught.exception.synthetic_runner.run_called)

    def test_native_feedback_11_is_upper_z_force_and_not_runner_contact_timeout(self):
        limits={**f.DEFAULT_LIMITS,'contact_min_force_n':1.,'contact_max_force_n':10.}
        detail=f.native_stop_detail(11,limits,None)
        self.assertEqual(detail['reason_code'],'tool_z_force_limit')
        self.assertEqual(detail['thresholds'],{'contact_min_force_n':1.,'contact_max_force_n':10.})
        self.assertFalse(detail['trigger_feedback_available'])

    def test_full_start_contact_stream_stop_sequence(self):
        result,client,runner=self.run_case()
        self.assertTrue(result['completed']);self.assertTrue(result['contact_verified'])
        self.assertEqual(client.calls,['start','stream','contact_released','force_off','stop'])
        self.assertEqual(runner.hz,50);self.assertIsNone(client._canfd_native)
        self.assertEqual(runner.monitor_watchdog_s,.1)
        self.assertFalse(result['per_sample_collision_scan'] or result['persistent_cache_used'])
        for key in ('timestamp','execution_phase','trajectory_index','force_control_enabled','target_force_z',
                'measured_force_z','force_error_z','contact_detected','contact_lost_duration_ms',
                'tcp_position_error_mm','tcp_orientation_error_deg','force_feedback_age_ms',
                'joint_reference','joint_feedback','force_control_stop_reason'):
            self.assertIn(key,result['debug'])
        self.assertEqual(result['debug']['execution_phase'],'stopped')
        self.assertFalse(result['debug']['force_control_enabled'])
        self.assertEqual(result['debug']['force_control_stop_reason'],'completed')

    def test_prestart_stationary_stop_is_accepted_without_changing_runtime_state(self):
        def modify(c,r):
            original=r.read_feedback
            def read():
                row=original()
                if not c.active:row['arm_current_status']='stop'
                return row
            r.read_feedback=read
        result,client,runner=self.run_case(modify)
        self.assertTrue(result['completed']);self.assertTrue(runner.run_called)
        self.assertEqual(client.calls,['start','stream','contact_released','force_off','stop'])
        check=result['prestart_state_check']
        self.assertEqual(check['raw_status'],'stop');self.assertEqual(check['joint_speed_deg_s'],[0.]*7)
        self.assertEqual(check['maximum_joint_speed_deg_s'],0.)
        self.assertEqual(check['maximum_allowed_joint_speed_deg_s'],.5)
        self.assertEqual(check['accepted_statuses'],['idle','stop'])
        self.assertTrue(check['joint_comparison_passed']);self.assertTrue(check['passed'])
        self.assertEqual(result['last_valid_feedback']['state']['arm_current_status'],'move_through_force_pose')

    def test_slow_cpu_latency_setup_finishes_once_before_force_start_and_feedback_attachment(self):
        def modify(c,r):
            original_activate=r.activate_timing;original_attach=r.attach_feedback
            original_start=c.rm_start_force_position_move;original_read=r.read_feedback
            r.expensive_setup_count=0;r.latency_held_at_start=False;r.latency_held_at_attach=False
            def activate():
                if not r.latency_held:
                    self.assertEqual(c.calls,[]);self.assertFalse(r.run_called)
                    r.expensive_setup_count+=1;time.sleep(.12)
                original_activate()
            def attach(*args):
                r.latency_held_at_attach=r.latency_held;return original_attach(*args)
            def start():
                r.latency_held_at_start=r.latency_held;return original_start()
            def read():
                row=original_read()
                if not c.active:row['arm_current_status']='stop'
                return row
            r.activate_timing=activate;r.attach_feedback=attach;c.rm_start_force_position_move=start;r.read_feedback=read
        result,client,runner=self.run_case(modify)
        self.assertTrue(result['completed']);self.assertEqual(runner.expensive_setup_count,1)
        self.assertTrue(runner.latency_held_at_start);self.assertTrue(runner.latency_held_at_attach)
        self.assertEqual(runner.latency_activation_calls,2);self.assertEqual(runner.latency_setup_count,1)
        self.assertFalse(runner.latency_held)
        self.assertGreaterEqual(result['stage_timings_s']['activate_temporary_cpu_latency_request'],.1)
        self.assertEqual(result['temporary_cpu_idle_latency_us'],0)
        self.assertEqual(client.calls,['start','stream','contact_released','force_off','stop'])

    def test_cpu_latency_setup_failure_never_starts_force_or_runs_sender(self):
        def modify(c,r):
            def activate():raise RobotError('synthetic CPU latency request failure')
            r.activate_timing=activate
        with self.assertRaisesRegex(RobotError,'synthetic CPU latency request failure') as caught:self.run_case(modify)
        error=caught.exception
        self.assertFalse(error.synthetic_client.calls);self.assertFalse(error.synthetic_runner.run_called)
        self.assertFalse(error.synthetic_report['start_acknowledged'])
        self.assertIn('activate_temporary_cpu_latency_request',error.synthetic_report['stage_timings_s'])
        self.assertNotIn('configure_udp_feedback',error.synthetic_report['stage_timings_s'])

    def test_prestart_moving_stop_is_rejected_before_start_with_exact_speed_diagnostic(self):
        def modify(c,r):
            original=r.read_feedback
            def read():
                row=original();row['arm_current_status']='stop';row['joint_speed_deg_s'][6]=-.51
                return row
            r.read_feedback=read
        with self.assertRaisesRegex(RobotError,"实际状态='stop'.*0.510000.*0.500000") as caught:
            self.run_case(modify)
        error=caught.exception;check=error.synthetic_report['prestart_state_check']
        self.assertFalse(error.synthetic_client.calls);self.assertFalse(error.synthetic_runner.run_called)
        self.assertEqual(check['joint_speed_deg_s'],[0.,0.,0.,0.,0.,0.,-.51])
        self.assertEqual(check['maximum_joint_speed_deg_s'],.51)
        self.assertFalse(check['passed']);self.assertTrue(check['joint_comparison_passed'])
        self.assertIn('关节速度超过停稳阈值',check['reason'])

    def test_prestart_slow_stop_and_other_statuses_are_rejected_before_start(self):
        for status in ('slow_stop','move_through_force_pose','unknown'):
            with self.subTest(status=status):
                def modify(c,r):
                    original=r.read_feedback
                    def read():
                        row=original();row['arm_current_status']=status;return row
                    r.read_feedback=read
                with self.assertRaisesRegex(RobotError,'未开启力位透传') as caught:self.run_case(modify)
                error=caught.exception;check=error.synthetic_report['prestart_state_check']
                self.assertFalse(error.synthetic_client.calls);self.assertFalse(error.synthetic_runner.run_called)
                self.assertEqual(check['raw_status'],status);self.assertFalse(check['passed'])
                self.assertEqual(check['maximum_joint_speed_deg_s'],0.)
                self.assertIn('启动前状态仅允许idle或stop',check['reason'])

    def test_prestart_stationary_stop_still_requires_matching_first_joint_reference(self):
        def modify(c,r):
            original=r.read_feedback
            def read():
                row=original();row['arm_current_status']='stop';row['joint'][6]=.02;return row
            r.read_feedback=read
        with self.assertRaisesRegex(RobotError,'新鲜UDP实际关节反馈不一致') as caught:self.run_case(modify)
        error=caught.exception;check=error.synthetic_report['prestart_state_check']
        self.assertEqual(check['raw_status'],'stop');self.assertFalse(check['joint_comparison_passed'])
        self.assertFalse(check['passed']);self.assertIn('关节首帧比较未通过',check['reason'])
        self.assertFalse(error.synthetic_client.calls);self.assertFalse(error.synthetic_runner.run_called)

    def test_stop_and_slow_stop_during_running_force_stream_still_stop(self):
        for status in ('stop','slow_stop'):
            with self.subTest(status=status):
                def modify(c,r):
                    original=r.read_feedback
                    def read():
                        row=original()
                        if c.active:row['arm_current_status']=status
                        return row
                    def run(samples,timeout):
                        c.calls.append('stream');r.run_called=True;c.active=True;r.sent=1
                        deadline=time.monotonic()+1.
                        while not r.cancelled and time.monotonic()<deadline:time.sleep(.002)
                        if not r.cancelled:raise AssertionError('running stop status must cancel')
                        return 1
                    r.read_feedback=read;r.run=run
                with self.assertRaisesRegex(RobotError,'力位透传收到控制器停止状态') as caught:self.run_case(modify)
                error=caught.exception;report=error.synthetic_report
                self.assertFalse(report['completed']);self.assertTrue(error.synthetic_runner.cancelled)
                self.assertEqual(error.synthetic_client.calls[-2:],['force_off','stop'])
                self.assertEqual(report['trigger_feedback']['state']['arm_current_status'],status)
                self.assertTrue(report['prestart_state_check']['passed'])

    def test_late_entry_refreshes_drift_while_preserving_original_body_targets(self):
        def modify(c,r):
            original=c.keypoint_dynamics
            def dynamics():
                # A change after initial pose capture, before the slow body prep.
                c.q[5]=.014
                return original()
            c.keypoint_dynamics=dynamics
        result,client,runner=self.run_case(modify)
        self.assertTrue(result['completed']);self.assertAlmostEqual(runner.samples[0,5],.014,places=6)
        self.assertAlmostEqual(runner.samples[-1,5],.001,places=6)
        self.assertAlmostEqual(result['initial_joint_deg'][5],0.)
        self.assertAlmostEqual(result['preparation_joint_drift_deg'],.014)
        self.assertTrue(all(row['passed'] for row in result['start_comparisons']))
        self.assertIn('fresh_actual_entry_prefix',result['stage_timings_s'])
        self.assertIn('internal_tcp_reference_fk',result['stage_timings_s'])
        self.assertEqual(result['first_sample_source'],'fresh_actual_feedback_after_all_heavy_preparation')
        self.assertAlmostEqual(result['fresh_entry_maximum_joint_difference_deg'],.014)
        self.assertEqual(result['fresh_entry_maximum_joint_difference_axis'],6)
        self.assertEqual(result['fresh_entry_joint_delta_deg'],[0.,0.,0.,0.,0.,.014,0.])
        self.assertGreater(result['fresh_entry_duration_s'],0.)
        self.assertEqual(result['fresh_entry_sample_count'],round(result['fresh_entry_duration_s']/.02))

    def test_terminal_failure_force_joints_reference_and_contact_use_the_same_trigger_frame(self):
        def modify(c,r):
            original=r.read_feedback;r.failure_frames=0
            def read():
                row=original()
                if r.released:
                    r.failure_frames+=1
                    row['force']['tool_zero_force_data'][2]=-.1*r.failure_frames
                    row['joint'][6]=70.+r.failure_frames
                    row['pose'][0]=r.failure_frames*.00001
                return row
            r.read_feedback=read
        with self.assertRaisesRegex(RobotError,'稳定接触后持续失去接触') as caught:
            self.run_case(modify,limits={'lost_contact_s':.01})
        report=caught.exception.synthetic_report;trigger=report['trigger_feedback'];terminal=report['debug']
        self.assertEqual(report['terminal_feedback_source'],'trigger_feedback')
        self.assertEqual(terminal['measured_force_z'],trigger['force']['tool_zero_force_data'][2])
        self.assertEqual(terminal['joint_feedback'],trigger['state']['joint'])
        self.assertEqual(terminal['joint_reference'],trigger['joint_reference'])
        self.assertEqual(terminal['trajectory_index'],trigger['execution']['reference_sample_index'])
        self.assertAlmostEqual(terminal['tcp_position_error_mm'],trigger['tcp_position_error_mm'])
        self.assertAlmostEqual(terminal['contact_lost_duration_ms'],trigger['execution']['lost_for_s']*1000.)
        event=caught.exception.synthetic_stop_event
        for key in ('measured_force_z','joint_feedback','joint_reference','trajectory_index','contact_lost_duration_ms'):
            self.assertEqual(event[key],terminal[key])

    def native_failure(self,code,limits=None,read_error=False):
        def modify(c,r):
            original_read=r.read_feedback;original_stats=r.stats
            active_read=threading.Event();reject=threading.Event();r.native_error=0
            def read():
                if reject.is_set():raise RobotError('synthetic rejected native feedback')
                row=original_read();row['pose'][0]=.004
                if c.active:active_read.set()
                return row
            def run(samples,timeout):
                c.calls.append('stream');r.run_called=True;c.active=True;r.sent=1
                if not active_read.wait(1.):raise AssertionError('missing synthetic active feedback')
                time.sleep(.01);r.native_error=code
                if read_error:
                    reject.set();deadline=time.monotonic()+1.
                    while not r.cancelled and time.monotonic()<deadline:time.sleep(.002)
                    if not r.cancelled:raise AssertionError('native read failure not observed')
                return 10
            def stats():return dict(original_stats(),native_feedback_error=r.native_error)
            r.read_feedback=read;r.run=run;r.stats=stats
        with self.assertRaises(RobotError) as caught:self.run_case(modify,limits=limits)
        error=caught.exception
        self.assertEqual(error.synthetic_client.calls[-2:],['force_off','stop'])
        self.assertEqual(error.synthetic_report['native_return_code'],10)
        self.assertNotIn('trigger_feedback',error.synthetic_report)
        self.assertEqual(error.synthetic_report['terminal_feedback_source'],'last_valid_feedback_before_native_stop')
        self.assertFalse(error.synthetic_report['debug']['feedback_is_trigger_frame'])
        self.assertIn('并非触发异常/越界帧',str(error))
        return error

    def test_native_offset_stop_reports_configured_limit_and_last_valid_context(self):
        error=self.native_failure(9,{'max_offset_mm':12.})
        detail=error.synthetic_report['native_stop_detail']
        self.assertEqual(detail['reason_code'],'tcp_position_limit')
        self.assertEqual(detail['thresholds'],{'max_offset_mm':12.})
        self.assertIn('位置差超过配置上限12 mm',str(error))
        self.assertIn('触发帧未导出，其实际数值未知',str(error))
        self.assertAlmostEqual(detail['last_valid_feedback_context']['tcp_position_error_mm'],4.)
        self.assertAlmostEqual(error.synthetic_report['last_valid_feedback']['tcp_position_error_mm'],4.)
        self.assertFalse(detail['trigger_feedback_available'])

    def test_captured_native_trip_reports_z_and_xy_against_its_reference(self):
        def modify(client,runner):
            stats=runner.stats
            runner.tripped=False
            runner.stats=lambda:dict(stats(),native_feedback_error=9 if runner.tripped else 0)
            def run(samples,_timeout):
                client.active=True;runner.tripped=True
                index=min(2,len(samples)-1)
                original=runner.poses[index].copy()
                runner.poses[index,0]=original[0]+.005
                pose=runner.poses[index].astype(float);pose[:3]+=[.02,0.,-.061]
                state=dict(joint=[1.]*7,pose=pose.tolist(),joint_speed_deg_s=[0.]*7,
                    force={'tool_zero_force_data':[0.,0.,5.,0.,0.,0.]},arm_current_status='move_through_force_pose',
                    _feedback_monotonic=time.monotonic())
                runner.read_rejected_feedback=lambda:dict(error=9,state=state,sent_samples=index+1,contact_released=True)
                return 10
            runner.run=run
        settings=WipingSettings(axis_profile='z_force_other_motion')
        with self.assertRaisesRegex(RobotError,'工具Z偏移超过配置上限60 mm') as caught:
            self.run_case(modify,settings=settings,limits={'max_offset_mm':60.})
        error=caught.exception;report=error.synthetic_report
        self.assertEqual(report['runtime_offset_metric'],'current_reference_tool_z')
        self.assertTrue(report['native_stop_detail']['trigger_feedback_available'])
        self.assertEqual(report['terminal_feedback_source'],'trigger_feedback')
        self.assertTrue(error.synthetic_stop_event['feedback_is_trigger_frame'])
        self.assertEqual(report['trigger_feedback']['joint_feedback'],[1.]*7)
        self.assertAlmostEqual(error.synthetic_stop_event['tool_xy_offset_mm'],20.)
        self.assertAlmostEqual(error.synthetic_stop_event['tool_z_offset_mm'],-61.)
        self.assertEqual(error.synthetic_client.calls[-2:],['force_off','stop'])

    def test_native_force_torque_stop_reports_both_limits_without_guessing_axis(self):
        error=self.native_failure(8,{'max_force_n':17.,'max_torque_nm':2.5})
        detail=error.synthetic_report['native_stop_detail']
        self.assertEqual(detail['reason_code'],'force_or_torque_limit')
        self.assertEqual(detail['thresholds'],{'max_force_n':17.,'max_torque_nm':2.5})
        self.assertIn('合力超过17 N，或合力矩超过2.5 N·m',str(error))
        self.assertAlmostEqual(detail['last_valid_feedback_context']['force_norm_n'],5.)
        self.assertAlmostEqual(detail['last_valid_feedback_context']['torque_norm_nm'],0.)

    def test_native_axis_stop_uses_signed_trigger_feedback_and_reports_all_exceeded_channels(self):
        limits={**f.DEFAULT_LIMITS,'max_force_y_n':8.,'max_force_z_n':11.}
        wrench=[1.,-8.25,5.,1.5,-1.5,0.]
        row=dict(state=dict(force=dict(tool_zero_force_data=wrench)),execution=dict(reference_sample_index=54))
        detail=f.native_stop_detail(8,limits,None,trigger=row)
        self.assertEqual(detail['thresholds'],{'max_force_x_n':15.,'max_force_y_n':8.,
                                               'max_force_z_n':11.,'max_torque_nm':2.})
        self.assertEqual(detail['trigger_feedback_context']['tool_wrench_n_nm'],wrench)
        self.assertEqual([item['channel'] for item in detail['trigger_wrench_violations']],['Fy','torque_norm'])
        self.assertIn('工具 Fy -8.250 N',detail['message'])
        self.assertIn('合力矩 +2.121 N·m',detail['message'])
        unknown=f.native_stop_detail(8,limits,row)
        self.assertIsNone(unknown['trigger_wrench_violations'])
        self.assertIn('触发帧未导出',unknown['message'])

    def test_native_tilt_stop_reports_configured_limit(self):
        error=self.native_failure(10,{'max_tilt_deg':21.})
        detail=error.synthetic_report['native_stop_detail']
        self.assertEqual(detail['reason_code'],'tcp_orientation_limit')
        self.assertEqual(detail['thresholds'],{'max_tilt_deg':21.})
        self.assertIn('姿态差超过配置上限21°',str(error))
        self.assertAlmostEqual(detail['last_valid_feedback_context']['tcp_orientation_error_deg'],0.)

    def test_native_unknown_stop_echoes_feedback_code_including_missing_reason(self):
        for code in (37,0):
            with self.subTest(code=code):
                error=self.native_failure(code)
                self.assertEqual(error.synthetic_report['native_stop_detail']['reason_code'],'unknown_native_feedback_error')
                self.assertEqual(error.synthetic_report['native_stop_detail']['native_feedback_error'],code)
                self.assertIn(f'未知原生反馈错误（code={code}）',str(error))

    def test_native_alarm_enable_status_and_parse_reasons_are_distinct(self):
        for code,reason in ((1,'控制器系统报警'),(2,'关节报警'),(3,'关节未使能'),
                (4,'控制器运行状态不兼容'),(5,'运行中收到停止/暂停状态'),
                (6,'持续关节跟踪偏差超过5°/250ms'),(7,'原生UDP解析异常')):
            with self.subTest(code=code):
                error=self.native_failure(code)
                self.assertIn(reason,str(error))
                self.assertEqual(error.synthetic_report['native_stop_detail']['native_feedback_error'],code)

    def test_native_read_exception_does_not_label_previous_cached_row_as_trigger(self):
        error=self.native_failure(9,read_error=True)
        self.assertIn('监视线程：synthetic rejected native feedback',str(error))
        self.assertEqual(error.synthetic_report['native_stop_detail']['native_feedback_error'],9)
        self.assertEqual(error.synthetic_stop_event['feedback_is_trigger_frame'],False)
        self.assertAlmostEqual(error.synthetic_stop_event['tcp_position_error_mm'],4.)

    def test_final_log_write_failure_preserves_primary_error_and_still_writes_report(self):
        write=Path.write_text
        def fail_plan(path,*args,**kwargs):
            if path.name=='continuous_joint_plan.json':raise OSError('synthetic terminal plan log failure')
            return write(path,*args,**kwargs)
        with patch.object(Path,'write_text',new=fail_plan),self.assertRaisesRegex(RobotError,'Start_Force') as caught:
            self.run_case(lambda c,r:setattr(c,'start_code',1))
        self.assertIn('synthetic terminal plan log failure',str(caught.exception))
        self.assertIsNotNone(caught.exception.__cause__)
        self.assertEqual(caught.exception.synthetic_client.calls,['start','force_off','stop'])
        report=caught.exception.synthetic_report
        self.assertIn('Start_Force',report['error']);self.assertEqual(len(report['log_errors']),1)
        self.assertIn('continuous_joint_plan.json',report['log_errors'][0])
        self.assertIsNotNone(caught.exception.synthetic_stop_event)

    def test_failed_result_write_keeps_original_error_and_in_memory_diagnostics(self):
        write=Path.write_text
        def fail_result(path,*args,**kwargs):
            if path.name=='result.json':raise OSError('synthetic result log failure')
            return write(path,*args,**kwargs)
        with patch.object(Path,'write_text',new=fail_result),self.assertRaisesRegex(RobotError,'Start_Force') as caught:
            self.run_case(lambda c,r:setattr(c,'start_code',1))
        self.assertIn('synthetic result log failure',str(caught.exception))
        self.assertIn('Start_Force',caught.exception.synthetic_report['error'])
        self.assertIn('result.json',caught.exception.synthetic_report['log_errors'][0])
        self.assertEqual(caught.exception.synthetic_client.calls,['start','force_off','stop'])

    def test_successful_motion_with_failed_terminal_log_is_reported_after_force_is_off(self):
        write=Path.write_text
        def fail_event(path,*args,**kwargs):
            if path.name=='stop_event.json':raise OSError('synthetic stop event log failure')
            return write(path,*args,**kwargs)
        with patch.object(Path,'write_text',new=fail_event),self.assertRaisesRegex(RobotError,'日志写入失败') as caught:
            self.run_case()
        self.assertTrue(caught.exception.synthetic_report['completed'])
        self.assertIn('stop_event.json',caught.exception.synthetic_report['log_errors'][0])
        self.assertEqual(caught.exception.synthetic_client.calls[-2:],['force_off','stop'])

    def test_final_sdk_mismatch_is_still_blocked_with_axis_and_delta_report(self):
        def modify(c,r):
            original=c.verified_feedback;c.reads=0
            def read():
                c.reads+=1
                if c.reads==3:c.q[5]=.014
                return original()
            c.verified_feedback=read
        with self.assertRaisesRegex(RobotError,'J6差0.014000') as caught:self.run_case(modify)
        error=caught.exception;self.assertNotIn('start',error.synthetic_client.calls)
        comparison=error.synthetic_report['start_comparisons'][-1]
        self.assertFalse(comparison['passed']);self.assertEqual(comparison['maximum_error_joint'],6)
        self.assertEqual(comparison['tolerance_deg'],.010001)
        self.assertAlmostEqual(comparison['delta_deg'][5],.014)

    def test_large_joint_change_during_preparation_does_not_refresh_across_space(self):
        def modify(c,r):
            original=c.keypoint_dynamics
            def dynamics():c.q[5]=.2;return original()
            c.keypoint_dynamics=dynamics
        with self.assertRaisesRegex(RobotError,'准备期间实际关节变化') as caught:self.run_case(modify)
        self.assertNotIn('start',caught.exception.synthetic_client.calls)

    def test_start_rejection_never_streams_and_uses_correct_stop_pair(self):
        with self.assertRaisesRegex(RobotError,'Start_Force') as caught:
            self.run_case(lambda c,r:setattr(c,'start_code',1))
        self.assertEqual(caught.exception.synthetic_client.calls,['start','force_off','stop'])
        self.assertFalse(caught.exception.synthetic_runner.run_called)

    def test_start_timeout_unknown_outcome_still_exits_force_mode(self):
        def modify(c,r):
            def start():c.calls.append('start');raise TimeoutError('start timeout')
            c.rm_start_force_position_move=start
        with self.assertRaisesRegex(RobotError,'start timeout') as caught:self.run_case(modify)
        self.assertEqual(caught.exception.synthetic_client.calls,['start','force_off','stop'])

    def test_no_confirmation_no_device_call(self):
        with self.assertRaisesRegex(RobotError,'运动授权') as caught:self.run_case(confirmed=False)
        self.assertFalse(caught.exception.synthetic_client.calls)

    def test_overforce_before_start_is_not_sent(self):
        def modify(c,r):
            original=r.read_feedback
            def read():
                row=original();row['force']['tool_zero_force_data'][2]=20;return row
            r.read_feedback=read
        with self.assertRaisesRegex(RobotError,'实测力') as caught:self.run_case(modify)
        self.assertFalse(caught.exception.synthetic_client.calls)

    def test_missing_contact_never_releases_tangential_reference(self):
        def modify(c,r):
            original=r.read_feedback
            def read():
                row=original();row['force']['tool_zero_force_data'][2]=0;return row
            r.read_feedback=read
        with self.assertRaisesRegex(RobotError,'单点恒力') as caught:self.run_case(modify)
        self.assertNotIn('contact_released',caught.exception.synthetic_client.calls)
        self.assertIn('force_off',caught.exception.synthetic_client.calls)

    def test_prestart_threshold_crossing_then_air_never_becomes_contact_lost(self):
        def modify(c,r):
            original=r.read_feedback
            def read():
                row=original();row['force']['tool_zero_force_data'][2]=1.2 if not c.active else -.9
                return row
            r.read_feedback=read
        with self.assertRaisesRegex(RobotError,'单点恒力未在时限内稳定') as caught:
            self.run_case(modify,limits={'lost_contact_s':.01})
        error=caught.exception;report=error.synthetic_report
        self.assertNotIn('contact_released',error.synthetic_client.calls)
        self.assertFalse(report['contact_verified'] or report['contact_ever_detected'])
        trigger=report['trigger_feedback']['execution']
        self.assertEqual(trigger['failure_code'],'contact_not_established')
        self.assertFalse(trigger['contact_detected'] or trigger['contact_gate_released'])
        self.assertEqual(trigger['measured_signed_tool_z_force_n'],-.9)
        self.assertGreater(trigger['activation_elapsed_s'],.3)
        self.assertIn('力位透传报告',str(error))

    def test_active_single_spike_does_not_arm_loss_timer_before_stable_contact(self):
        def modify(c,r):
            original=r.read_feedback;r.active_reads=0
            def read():
                row=original()
                if c.active:r.active_reads+=1
                row['force']['tool_zero_force_data'][2]=1.2 if r.active_reads==1 else -.9
                return row
            r.read_feedback=read
        with self.assertRaisesRegex(RobotError,'单点恒力未在时限内稳定') as caught:
            self.run_case(modify,limits={'lost_contact_s':.01})
        report=caught.exception.synthetic_report
        self.assertTrue(report['contact_ever_detected']);self.assertFalse(report['contact_verified'])
        self.assertEqual(report['trigger_feedback']['execution']['lost_for_s'],0.)
        self.assertEqual(caught.exception.synthetic_runner.sent,1)

    def test_buffered_pre_activation_feedback_cannot_establish_contact(self):
        def modify(c,r):
            original=r.read_feedback;r.active_reads=0
            def read():
                row=original()
                if c.active:
                    r.active_reads+=1
                    if r.active_reads<=15:
                        row['_feedback_monotonic']-=.07
                        row['force']['tool_zero_force_data'][2]=5.
                    else:row['force']['tool_zero_force_data'][2]=0.
                return row
            r.read_feedback=read
        with self.assertRaisesRegex(RobotError,'单点恒力未在时限内稳定') as caught:self.run_case(modify)
        report=caught.exception.synthetic_report
        self.assertFalse(report['contact_verified'] or report['contact_ever_detected'])
        self.assertNotIn('contact_released',caught.exception.synthetic_client.calls)

    def test_verified_contact_lost_logs_current_frame_before_stopping(self):
        def modify(c,r):
            original=r.read_feedback
            def read():
                row=original();row['force']['tool_zero_force_data'][2]=0. if r.released else 5.
                return row
            r.read_feedback=read
        with self.assertRaisesRegex(RobotError,'稳定接触后持续失去接触') as caught:
            self.run_case(modify,limits={'lost_contact_s':.01})
        report=caught.exception.synthetic_report
        self.assertTrue(report['contact_verified']);self.assertIn('contact_released',caught.exception.synthetic_client.calls)
        row=report['trigger_feedback'];self.assertEqual(row['force']['tool_zero_force_data'][2],0.)
        self.assertEqual(row['execution']['failure_code'],'contact_lost')
        self.assertFalse(row['execution']['contact_detected']);self.assertTrue(row['execution']['contact_gate_released'])
        self.assertGreater(row['execution']['lost_for_s'],.01)
        self.assertEqual(caught.exception.synthetic_client.calls[-2:],['force_off','stop'])

    def test_final_tangential_miss_is_not_completed_as_force_settled(self):
        def modify(c,r):
            original=r.read_feedback
            def read():
                row=original();row['pose'][0]=.005;return row
            r.read_feedback=read
        with self.assertRaisesRegex(RobotError,'末点力/位姿确认超时') as caught:self.run_case(modify)
        self.assertFalse(caught.exception.synthetic_runner.settled)
        self.assertIn('force_off',caught.exception.synthetic_client.calls)

    def test_optional_endpoint_check_records_unverified_position_and_stops(self):
        def modify(c,r):
            original=r.read_feedback
            def read():
                row=original()
                if r.sent>=len(r.samples):row['pose'][0]=.005
                return row
            r.read_feedback=read
        report,client,runner=self.run_case(modify,verify_endpoint_position=False)
        self.assertTrue(report['completed'] and runner.settled)
        self.assertFalse(report['endpoint_position_check_enabled'])
        self.assertIsNone(report['endpoint_position_verified'])
        self.assertEqual(report['last_feedback']['endpoint_tangential_error_mm'],5.)
        self.assertEqual(client.calls[-2:],['force_off','stop'])

    def test_optional_endpoint_check_preserves_trajectory_and_settling_guards(self):
        for offset_mm, speed_deg_s, reason in (
                (20.,0.,'力位补偿超出TCP位移配置边界'),
                (5.,.6,'末点力/停稳确认超时')):
            def modify(c,r):
                original=r.read_feedback
                def read():
                    row=original()
                    if r.sent>=len(r.samples):
                        row['pose'][0]=offset_mm/1000.
                        row['joint_speed_deg_s'][0]=speed_deg_s
                    return row
                r.read_feedback=read
            with self.subTest(offset_mm=offset_mm,speed_deg_s=speed_deg_s):
                with self.assertRaisesRegex(RobotError,reason) as caught:
                    self.run_case(modify,verify_endpoint_position=False)
                self.assertFalse(caught.exception.synthetic_report['completed'])
                self.assertEqual(caught.exception.synthetic_runner.monitor_watchdog_s,.1)
                self.assertEqual(caught.exception.synthetic_client.calls[-2:],['force_off','stop'])

    def test_tool_normal_compliance_is_allowed_at_endpoint(self):
        def modify(c,r):
            original=r.read_feedback
            def read():
                row=original();row['pose'][2]=.005;return row
            r.read_feedback=read
        result,_,_=self.run_case(modify)
        self.assertTrue(result['completed'])
        self.assertTrue(result['endpoint_position_verified'])
        self.assertAlmostEqual(result['last_feedback']['endpoint_tangential_error_mm'],0.)

    def test_endpoint_projection_uses_tool_frame_instead_of_base_xy(self):
        reference=[0.,0.,0.,0.,np.pi/2,0.]
        self.assertAlmostEqual(f.endpoint_tangential_error_mm(reference,[.005,0.,0.,0.,0.,0.]),0.)
        self.assertAlmostEqual(f.endpoint_tangential_error_mm(reference,[0.,0.,.005,0.,0.,0.]),5.)

    def test_profile_changed_during_validation_never_starts(self):
        hashes=iter(['original','changed'])
        with self.assertRaisesRegex(RobotError,'验证期间力传感器配置变化') as caught:
            self.run_case(sha_func=lambda path:next(hashes))
        self.assertFalse(caught.exception.synthetic_client.calls)

    def test_model_changed_while_generating_reference_never_starts(self):
        model_reads=[]
        def digest(path):
            if str(path).endswith('physical_model.urdf'):
                model_reads.append(path)
                return 'digest' if len(model_reads)==1 else 'changed'
            return 'digest'
        with self.assertRaisesRegex(RobotError,'TCP参考生成期间URDF变化') as caught:
            self.run_case(sha_func=digest)
        self.assertFalse(caught.exception.synthetic_client.calls)

    def test_force_off_precedes_waiting_for_blocked_visual_publisher(self):
        stopped=threading.Event();callback_entered=threading.Event();premature=[]
        def modify(c,r):
            original=c.rm_stop_force_position_move
            def stop():
                stopped.set();return original()
            c.rm_stop_force_position_move=stop
        def callback(row):
            callback_entered.set()
            if not stopped.wait(1.):premature.append('publisher waited before force off')
        result,_,_=self.run_case(modify,on_sample=callback)
        self.assertTrue(callback_entered.is_set());self.assertTrue(result['completed'])
        self.assertEqual(premature,[])

    def test_force_off_rejection_still_attempts_arm_stop(self):
        def modify(c,r):
            def stop():c.calls.append('force_off');return 1
            c.rm_stop_force_position_move=stop
        with self.assertRaisesRegex(RobotError,'力控退出失败') as caught:self.run_case(modify)
        self.assertEqual(caught.exception.synthetic_client.calls[-2:],['force_off','stop'])

    def test_axis_modes_and_sdk_units(self):
        p=WipingSettings(axis_profile='z_force_other_spring').sdk_parameters()
        self.assertEqual(p['control_mode'],[2,2,4,2,2,2]);self.assertEqual(p['desired_force'][2],5.)
        self.assertEqual(p['limit_vel'][2],.005)
        self.assertEqual(WipingSettings(axis_profile='xy_motion_z_force_rotation_spring').sdk_parameters()['control_mode'],[3,3,4,2,2,2])

    def test_force_stream_binds_camera_only_to_current_program_not_cached_client(self):
        from cleanbot_hardware.restriction_points import empty_config,camera_template
        config=empty_config();config['camera']=camera_template();config['camera']['enabled']=True
        program=dict(restriction_config=config,tool_geometry_mm={'shaft_diameter':20.,'head_diameter':50.,'total_length':373.})
        with patch('cleanbot_hardware.restriction_points.RestrictionModel') as model:
            checker=f.bound_restriction_model(program,Path('fixture')/'joint_program.json')
            self.assertIs(checker,model.return_value)
            self.assertEqual(model.call_args.args[0],(Path('fixture')/'models').resolve())
            self.assertEqual(model.call_args.args[1],config)
        self.assertIsNone(f.bound_restriction_model({},Path('fixture')/'joint_program.json'))

    def test_udp_tool_frame_force_units_status_and_missing_fields(self):
        packet={'state':'realtime_arm_joint_state','joint_status':dict(joint_position=[1000]*7,joint_speed=[0]*7,joint_err_code=[0]*7,joint_en_flag=[1]*7),
            'err':[0],'arm_current_status':'move_through_force_pose','waypoint':dict(position=[100000]*3,euler=[0]*3),
            'six_force_sensor':dict(coordinate=2,zero_force=[0,0,5000,0,0,0],force=[0]*6)}
        result=decode(json.dumps(packet),1.)
        self.assertEqual(result['force']['tool_zero_force_data'][2],5.)
        self.assertEqual(result['joint'],[1.]*7);self.assertEqual(result['pose'][:3],[.1]*3)
        packet['six_force_sensor']['coordinate']=1
        with self.assertRaises(ValueError):decode(json.dumps(packet))
        packet['six_force_sensor']['coordinate']=2;packet['arm_current_status']='move_through_joint'
        with self.assertRaises(RobotError):decode(json.dumps(packet))


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
