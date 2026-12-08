"""Planned-force contact lifecycle with a synthetic clock and SDK; no sockets."""
import json,sys,tempfile,threading,unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from cleanbot_hardware import force_execution as execution
from cleanbot_hardware.client import RobotError
from cleanbot_hardware.force_wiping import WipingSettings


class Clock:
    def __init__(self):self.now=0.
    def monotonic(self):return self.now
    def sleep(self,duration):self.now+=duration


class Client:
    def __init__(self,clock):
        self.clock=clock;self.lock=threading.RLock();self.calls=[]
        self.config=SimpleNamespace(speed_percent=10)
        self.pose=[0.]*6;self.q=[0.]*7;self.active=False;self.target=None
        self.start_error=None;self.start_code=0;self.ack_delay_s=0.
    def require(self):return self
    def state(self):return dict(joint=self.q.copy(),pose=self.pose.copy())
    def verified_feedback(self):return dict(state=self.state())
    def healthy_powered(self):return self.state()
    def rm_set_force_position_new(self,param):
        self.calls.append(('force_on',));self.clock.now+=self.ack_delay_s
        if self.start_error:raise self.start_error
        self.active=self.start_code==0
        return self.start_code
    def rm_movel(self,pose,*args):
        self.calls.append(('movel',list(pose),args));self.target=list(pose);self.pose=list(pose)
        return 0
    def rm_get_arm_current_trajectory(self):return dict(return_code=0,trajectory_type=0)
    def rm_stop_force_position(self):self.calls.append(('force_off',));self.active=False;return 0
    def rm_set_arm_stop(self):self.calls.append(('stop',));return 0


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.clock=Clock();self.client=Client(self.clock);self.rows=[];self.post_samples=0
        self.first=[0.]*6;self.last=[.001,0.,0.,0.,0.,0.]
        self.profile=dict(tool=dict(pose=[0.]*6),force_settings_defaults={'tool_z_sign':1})
        self.program={'phases':[{'name':'contact'}]}
        self.draft=dict(tool_tcp_mm_deg=[0.]*6,phases=[dict(name='contact',points=[
            dict(brush_pose_m_rad=self.first),dict(brush_pose_m_rad=self.last)])])
        self.pre_force=1.2;self.policy=lambda client:5.
        self.limits=dict(contact_timeout_s=.65,contact_settle_s=.2,lost_contact_s=.2,
            force_error_timeout_s=.5,segment_timeout_s=5.)
        self.stack=ExitStack()
        for name,value in (('validate_profile',self.profile),('load_program',(self.program,'digest')),
                ('make_draft',self.draft),('sha','digest'),('idle',None)):
            self.stack.enter_context(patch.object(execution,name,return_value=value))
        self.stack.enter_context(patch.object(execution,'read_sample',side_effect=self.read_sample))
        self.stack.enter_context(patch.object(execution.time,'monotonic',side_effect=self.clock.monotonic))
        self.stack.enter_context(patch.object(execution.time,'sleep',side_effect=self.clock.sleep))
    def tearDown(self):self.stack.close();self.temp.cleanup()
    def read_sample(self,client):
        self.clock.now+=.1
        if client.active:self.post_samples+=1
        force=self.policy(client) if client.active else self.pre_force
        stamp=self.clock.now
        return dict(force=dict(tool_zero_force_data=[0.,0.,force,0.,0.,0.]),state=client.state(),
            response_monotonic_s=stamp,request_monotonic_s=stamp-.002,
            state_response_monotonic_s=stamp+.001,read_latency_s=.002)
    def run_execution(self,settings=None,**options):
        return execution.execute(self.client,self.root,'synthetic_program','synthetic_profile',settings or WipingSettings(),0,
            self.limits,cancel=lambda:False,on_sample=self.rows.append,param_type=lambda *args:args,
            poll_s=.01,confirmed=True,**options)
    def result(self):
        reports=list((self.root/'force_runs').glob('*/result.json'))
        self.assertEqual(len(reports),1)
        return reports[0],json.loads(reports[0].read_text(encoding='utf-8'))
    def assert_contact_failure(self,code):
        with self.assertRaises(RobotError) as caught:self.run_execution()
        path,result=self.result()
        self.assertIn(str(path),str(caught.exception));self.assertFalse(result['completed'])
        self.assertEqual(result['failure_code'],code)
        trigger=result['trigger_feedback'];self.assertEqual(trigger['execution']['failure_code'],code)
        self.assertEqual(result['last_feedback']['failure_code'],code)
        lines=(path.parent/'force_feedback.jsonl').read_text(encoding='utf-8').splitlines()
        self.assertEqual(json.loads(lines[-2]),trigger)
        terminal=json.loads(lines[-1])
        self.assertEqual(terminal['event'],'force_control_stopped')
        self.assertEqual(terminal['execution_phase'],'stopped')
        self.assertFalse(terminal['force_control_enabled'])
        self.assertIn(result['error'],terminal['force_control_stop_reason'])
        self.assertEqual(result['debug'],terminal['debug'])
        self.assertEqual(trigger['force_error_z'],5.-trigger['measured_force_z'])
        self.assertIn('timestamp',trigger)
        self.assertEqual(len(trigger['joint_feedback']),7)
        self.assertEqual(self.rows[-1],trigger)
        self.assertEqual([call[0] for call in self.client.calls][-2:],['force_off','stop'])
        return result
    def test_positive_command_negative_reaction_logs_raw_force_and_establishes_contact(self):
        self.profile['force_settings_defaults']['measured_force_z_sign']=-1
        self.policy=lambda client:-5.
        result=self.run_execution(WipingSettings(tool_z_sign=1,measured_force_z_sign=-1))
        self.assertTrue(result['completed']);self.assertTrue(result['contact_verified'])
        self.assertTrue(any(call[0]=='movel' for call in self.client.calls))
        self.assertEqual(result['sdk_command_force_z_n'],5.)
        self.assertEqual(result['expected_measured_force_z_n'],-5.)
        self.assertEqual(result['debug']['target_force_z'],-5.)
        self.assertEqual(result['debug']['measured_force_z'],-5.)
        self.assertEqual(result['debug']['force_error_z'],0.)
        self.assertEqual(result['last_feedback']['tool_z_force_n'],5.)

    def test_profile_command_and_measurement_signs_are_compared_independently(self):
        for defaults,settings in (
                ({'tool_z_sign':1},WipingSettings()),
                ({'tool_z_sign':-1},WipingSettings(tool_z_sign=-1)),
                ({'tool_z_sign':1},WipingSettings(measured_force_z_sign=1)),
                ({'tool_z_sign':1,'measured_force_z_sign':-1},WipingSettings(measured_force_z_sign=-1))):
            execution.match_force_directions({'force_settings_defaults':defaults},settings)
        for defaults in ({'tool_z_sign':1},{'tool_z_sign':-1,'measured_force_z_sign':-1},
                {'tool_z_sign':True},{'tool_z_sign':1,'measured_force_z_sign':False},
                {'tool_z_sign':1,'measured_force_z_sign':0}):
            with self.subTest(defaults=defaults),self.assertRaises(RobotError):
                execution.match_force_directions({'force_settings_defaults':defaults},WipingSettings(measured_force_z_sign=-1))

    def test_prestart_residual_then_no_stable_contact_never_moves_tangentially(self):
        self.policy=lambda client:-1.
        result=self.assert_contact_failure('contact_not_established')
        self.assertEqual([call[0] for call in self.client.calls],['force_on','force_off','stop'])
        self.assertFalse(result['contact_verified'])
        self.assertEqual(result['trigger_feedback']['execution']['stage'],'establishing_contact')
        self.assertGreaterEqual(result['last_feedback']['activation_elapsed_s'],self.limits['contact_timeout_s'])
        self.assertEqual(result['last_feedback']['lost_for_s'],0.)
    def test_establishing_threshold_spike_is_not_verified_or_contact_lost(self):
        self.policy=lambda client:1.2 if self.post_samples==1 else -.7
        result=self.assert_contact_failure('contact_not_established')
        self.assertFalse(result['contact_verified']);self.assertFalse(any(call[0]=='movel' for call in self.client.calls))
        self.assertTrue(result['contact_ever_detected'])
        self.assertFalse(result['trigger_feedback']['execution']['contact_present'])
    def test_prestart_target_force_and_slow_ack_do_not_count_as_stable_contact(self):
        self.pre_force=5.;self.client.ack_delay_s=3.;self.policy=lambda client:0.
        result=self.assert_contact_failure('contact_not_established')
        self.assertFalse(result['contact_verified']);self.assertEqual(self.rows[0]['execution']['stage'],'prestart')
        self.assertLess(result['last_feedback']['activation_elapsed_s'],1.)
        self.assertFalse(any(call[0]=='movel' for call in self.client.calls))
    def test_verified_contact_loss_stops_and_records_trigger_wrench(self):
        self.policy=lambda client:-.4 if client.target is not None else 5.
        result=self.assert_contact_failure('contact_lost')
        self.assertTrue(result['contact_verified']);self.assertEqual(sum(c[0]=='movel' for c in self.client.calls),1)
        trigger=result['trigger_feedback'];self.assertEqual(trigger['force']['tool_zero_force_data'][2],-.4)
        self.assertEqual(trigger['execution']['stage'],'streaming')
        self.assertGreaterEqual(trigger['execution']['lost_for_s'],self.limits['lost_contact_s'])
        self.assertEqual(result['last_feedback']['controller_tool_z_force_n'],-.4)
        self.assertFalse(trigger['execution']['contact_detected'])
    def test_verified_force_error_keeps_contact_but_stops_after_error_timeout(self):
        self.policy=lambda client:2. if client.target is not None else 5.
        result=self.assert_contact_failure('force_error')
        self.assertTrue(result['contact_verified']);self.assertTrue(result['trigger_feedback']['execution']['contact_present'])
        self.assertEqual(result['last_feedback']['lost_for_s'],0.)
    def test_verified_contact_allows_one_original_movel_and_normal_cleanup(self):
        result=self.run_execution()
        self.assertTrue(result['completed']);self.assertTrue(result['contact_verified'])
        self.assertNotIn('trigger_feedback',result)
        self.assertEqual([call[0] for call in self.client.calls],['force_on','movel','force_off','stop'])
        self.assertEqual(self.client.calls[1][1],self.last)
        self.assertEqual(self.client.calls[1][2][0],10)
        first_move_row=next(row for row in self.rows if row['state']['pose']==self.last)
        self.assertTrue(first_move_row['execution']['contact_verified'])
    def test_selected_wiping_speed_is_sent_as_movel_v_and_recorded(self):
        result=self.run_execution(speed_percent=27)
        self.assertEqual(self.client.calls[1],('movel',self.last,(27,0,0,0)))
        self.assertEqual(self.client.config.speed_percent,10)
        self.assertTrue(result['completed'])
        self.assertEqual(self.result()[1]['speed_percent'],27)
        self.assertEqual(result['speed_application'],'movel_api_v')
    def test_invalid_speed_is_rejected_before_profile_checked(self):
        with patch.object(execution,'validate_profile',side_effect=AssertionError('unexpected device read')):
            for speed in (0,101,True,20.5,'20'):
                with self.subTest(speed=speed),self.assertRaisesRegex(RobotError,'擦拭执行速度'):
                    self.run_execution(speed_percent=speed)
        self.assertEqual(self.client.calls,[])
    def test_start_timeout_still_exits_matching_force_mode_without_retry(self):
        self.client.start_error=TimeoutError('synthetic force start acknowledgement timeout')
        with self.assertRaisesRegex(RobotError,'synthetic force start acknowledgement timeout') as caught:
            self.run_execution()
        path,result=self.result();self.assertIn(str(path),str(caught.exception))
        self.assertEqual([call[0] for call in self.client.calls],['force_on','force_off','stop'])
        self.assertFalse(result['contact_verified']);self.assertNotIn('trigger_feedback',result)

    def enable_contact_range(self):
        self.limits.update(contact_min_force_n=1.,contact_max_force_n=10.)

    def test_explicit_none_contact_range_preserves_target_force_policy(self):
        self.limits.update(contact_min_force_n=None,contact_max_force_n=None)
        result=self.run_execution()
        self.assertTrue(result['completed'] and result['contact_verified'])
        self.assertTrue(result['target_force_verified'])
        self.assertIsNone(result['contact_min_force_n']);self.assertIsNone(result['contact_max_force_n'])
        self.assertEqual([call[0] for call in self.client.calls],['force_on','movel','force_off','stop'])

    def test_invalid_contact_ranges_never_enable_force_or_dispatch_movement(self):
        for low,high in ((None,10.),(1.,None),(True,10.),(1.,False),
                (float('nan'),10.),(1.,float('inf')),(0.,10.),(-1.,10.),
                (10.,1.),(5.,5.),(5.,10.),(1.,5.),(1.,16.)):
            self.limits.update(contact_min_force_n=low,contact_max_force_n=high)
            with self.subTest(low=low,high=high),self.assertRaises(ValueError):self.run_execution()
        self.assertFalse(self.client.calls)
        execution.validate_profile.assert_not_called()

    def test_range_contact_at_two_newtons_executes_without_claiming_target_force(self):
        self.enable_contact_range();self.policy=lambda client:2.
        result=self.run_execution()
        self.assertTrue(result['completed'] and result['contact_verified'])
        self.assertFalse(result['target_force_verified'])
        self.assertEqual(result['target_force_stable_for_s'],0.)
        self.assertTrue(result['contact_force_in_range'])
        self.assertEqual(result['effective_sdk_parameters'],WipingSettings().sdk_parameters())
        self.assertEqual(result['contact_min_force_n'],1.);self.assertEqual(result['contact_max_force_n'],10.)
        self.assertEqual(result['last_feedback']['tool_z_force_n'],2.)
        self.assertGreater(result['last_feedback']['activation_elapsed_s'],self.limits['force_error_timeout_s'])
        self.assertNotIn('failure_code',result)
        first_moved=next(row for row in self.rows if row['state']['pose']==self.last)
        self.assertTrue(first_moved['execution']['contact_verified'])
        self.assertFalse(first_moved['execution']['target_force_verified'])
        self.assertEqual(result['contact_acceptance_policy'],first_moved['execution']['contact_acceptance_policy'])
        self.assertEqual([call[0] for call in self.client.calls],['force_on','movel','force_off','stop'])

    def test_range_target_force_verification_is_reported_separately(self):
        self.enable_contact_range()
        result=self.run_execution()
        self.assertTrue(result['completed'] and result['contact_verified'] and result['target_force_verified'])
        self.assertGreaterEqual(result['target_force_stable_for_s'],self.limits['contact_settle_s'])

    def test_range_small_target_does_not_apply_disabled_legacy_threshold(self):
        self.limits.update(contact_min_force_n=.1,contact_max_force_n=1.)
        self.pre_force=.2;self.policy=lambda client:.2
        result=self.run_execution(WipingSettings(target_force_n=.5,axis_profile='z_force_other_motion'))
        self.assertTrue(result['completed']);self.assertEqual(result['limits']['contact_threshold_n'],1.)
        self.assertTrue(result['last_feedback']['contact_force_in_range'])

    def test_range_prestart_high_force_blocks_activation_and_preserves_trigger(self):
        self.enable_contact_range();self.pre_force=11.
        with self.assertRaises(RobotError):self.run_execution()
        path,result=self.result()
        self.assertFalse(result['completed'] or result['contact_verified'])
        self.assertFalse(self.client.calls)
        trigger=result['trigger_feedback']
        self.assertEqual(trigger['execution']['stage'],'prestart')
        self.assertEqual(trigger['force']['tool_zero_force_data'][2],11.)
        self.assertTrue(trigger['execution']['failure_code'])
        self.assertEqual(result['failure_code'],trigger['execution']['failure_code'])
        self.assertEqual(self.rows[-1],trigger)
        terminal=json.loads((path.parent/'force_feedback.jsonl').read_text(encoding='utf-8').splitlines()[-1])
        self.assertFalse(terminal['force_control_enabled'])

    def test_range_initial_low_force_times_out_without_contact_loss(self):
        self.enable_contact_range();self.policy=lambda client:.5
        result=self.assert_contact_failure('contact_not_established')
        self.assertFalse(result['contact_verified'])
        self.assertEqual(result['last_feedback']['lost_for_s'],0.)
        self.assertFalse(any(call[0]=='movel' for call in self.client.calls))

    def test_range_prestart_contact_and_slow_ack_do_not_release_tangential_motion(self):
        self.enable_contact_range();self.pre_force=2.;self.client.ack_delay_s=3.
        self.policy=lambda client:.5
        result=self.assert_contact_failure('contact_not_established')
        self.assertFalse(result['contact_verified'])
        self.assertEqual(self.rows[0]['execution']['stage'],'prestart')
        self.assertLess(result['last_feedback']['activation_elapsed_s'],1.)
        self.assertFalse(any(call[0]=='movel' for call in self.client.calls))

    def test_range_verified_low_force_stops_with_contact_lost(self):
        self.enable_contact_range();self.policy=lambda client:.5 if client.target is not None else 2.
        result=self.assert_contact_failure('contact_lost')
        self.assertTrue(result['contact_verified']);self.assertFalse(result['target_force_verified'])
        self.assertFalse(result['last_feedback']['contact_force_in_range'])

    def test_range_idle_endpoint_cannot_complete_while_force_is_below_range(self):
        self.enable_contact_range();self.limits.update(lost_contact_s=10.,segment_timeout_s=3.)
        self.policy=lambda client:.5 if client.target is not None else 2.
        with self.assertRaisesRegex(RobotError,'段反馈超时'):self.run_execution()
        _,result=self.result()
        self.assertFalse(result['completed']);self.assertTrue(result['contact_verified'])
        self.assertFalse(result['last_feedback']['contact_force_in_range'])
        self.assertEqual([call[0] for call in self.client.calls],['force_on','movel','force_off','stop'])

    def test_range_endpoint_restarts_two_second_settle_after_a_brief_low_force(self):
        self.enable_contact_range();self.limits['lost_contact_s']=10.
        first_move=[None]
        def policy(client):
            if client.target is None:return 2.
            if first_move[0] is None:first_move[0]=self.clock.now
            elapsed=self.clock.now-first_move[0]
            return .5 if 1.9<=elapsed<2.1 else 2.
        self.policy=policy
        result=self.run_execution()
        self.assertTrue(result['completed'])
        self.assertGreaterEqual(self.clock.now-first_move[0],4.)
        self.assertTrue(any(row['execution']['stage']=='streaming' and
            row['execution']['contact_force_in_range'] is False for row in self.rows))

    def test_range_negative_measured_reaction_uses_confirmed_normalized_pressure(self):
        self.enable_contact_range();self.profile['force_settings_defaults']['measured_force_z_sign']=-1
        self.policy=lambda client:-2.
        result=self.run_execution(WipingSettings(tool_z_sign=1,measured_force_z_sign=-1))
        self.assertTrue(result['completed'] and result['contact_verified'])
        self.assertFalse(result['target_force_verified'])
        self.assertEqual(result['last_feedback']['tool_z_force_n'],2.)
        self.assertEqual(result['last_feedback']['controller_tool_z_force_n'],-2.)
        self.assertEqual(result['debug']['target_force_z'],-5.)

    def assert_early_feedback_failure(self,reason,expected_force):
        # Existing feedback is intentionally known-contact before the next
        # frame fails; the failure must not inherit that old classification.
        verified=self.client.verified_feedback
        reads=0
        def initial_feedback():
            nonlocal reads
            reads+=1;return verified()
        self.client.verified_feedback=initial_feedback
        with self.assertRaisesRegex(RobotError,reason):self.run_execution()
        path,result=self.result();trigger=result['trigger_feedback']
        self.assertTrue(any(row['contact_detected'] is True for row in self.rows))
        self.assertTrue(result['contact_verified'])
        self.assertEqual(trigger['force']['tool_zero_force_data'][2],expected_force)
        self.assertEqual(trigger['measured_force_z'],expected_force)
        self.assertIsNone(trigger['contact_detected'])
        self.assertIsNone(trigger['contact_lost_duration_ms'])
        self.assertIsNone(trigger['execution']['contact_present'])
        self.assertIn(reason,trigger['force_control_stop_reason'])
        terminal=json.loads((path.parent/'force_feedback.jsonl').read_text(encoding='utf-8').splitlines()[-1])
        self.assertEqual(terminal['event'],'force_control_stopped')
        self.assertIsNone(terminal['contact_detected'])
        self.assertIsNone(terminal['contact_lost_duration_ms'])
        self.assertEqual(terminal['measured_force_z'],expected_force)
        self.assertEqual(terminal['joint_feedback'],trigger['joint_feedback'])
        self.assertFalse(terminal['force_control_enabled'])
        self.assertEqual(result['debug'],terminal['debug'])
        self.assertEqual(reads,1) # Only the original entry read, no debug getter.
        self.assertEqual([call[0] for call in self.client.calls],['force_on','movel','force_off','stop'])
        samples=[json.loads(line) for line in (path.parent/'force_feedback.jsonl').read_text(encoding='utf-8').splitlines()
            if json.loads(line).get('event')!='force_control_stopped']
        self.assertEqual(len(samples),execution.read_sample.call_count)
        self.assertEqual(samples[-1],trigger)

    def test_new_overforce_frame_does_not_reuse_old_contact_in_trigger_or_stop_event(self):
        self.policy=lambda client:20. if client.target is not None else 5.
        self.assert_early_feedback_failure('实测力或力矩超过配置边界',20.)

    def test_planned_force_stops_on_a_negative_tool_axis_and_preserves_trigger(self):
        self.limits.update(max_force_x_n=12.,max_force_y_n=8.,max_force_z_n=11.,max_torque_nm=2.)

        def read(client):
            row=self.read_sample(client)
            if client.active:row['force']['tool_zero_force_data'][1]=-8.1
            return row

        execution.read_sample.side_effect=read
        with self.assertRaisesRegex(RobotError,'工具 Fy -8.100 N'):
            self.run_execution()
        _,result=self.result()
        self.assertEqual(result['failure_code'],'force_or_torque_limit')
        violations=result['trigger_feedback']['wrench_limit_violations']
        self.assertEqual([(item['channel'],item['measured'],item['limit']) for item in violations],
                         [('Fy',-8.1,8.)])
        self.assertEqual([call[0] for call in self.client.calls],['force_on','force_off','stop'])

    def test_planned_force_accepts_components_inside_their_limits(self):
        def read(client):
            row=self.read_sample(client)
            row['force']['tool_zero_force_data'][:2]=[15.,-15.]
            return row

        execution.read_sample.side_effect=read
        result=self.run_execution()
        self.assertTrue(result['completed'])
        self.assertNotIn('max_force_n',result['limits'])

    def test_new_latency_failure_frame_does_not_reuse_old_contact_or_read_extra_feedback(self):
        def read(client):
            row=self.read_sample(client)
            if client.target is not None:row['read_latency_s']=.3
            return row
        execution.read_sample.side_effect=read
        self.policy=lambda client:2. if client.target is not None else 5.
        self.assert_early_feedback_failure('力/位姿反馈读取超时',2.)

    def test_new_health_failure_frame_preserves_unknown_contact_and_primary_reason(self):
        def health():
            if self.client.target is not None:raise RobotError('synthetic controller alarm')
            return self.client.state()
        self.client.healthy_powered=health
        self.policy=lambda client:-.7 if client.target is not None else 5.
        self.assert_early_feedback_failure('synthetic controller alarm',-.7)


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
