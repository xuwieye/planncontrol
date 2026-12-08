"""CANFD lifecycle/UDP tests with fake transport. Never contacts a robot."""
from pathlib import Path
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from test_connected_exact import bundle
from test_controller_program import ProgramSDK
from cleanbot_hardware.client import HardwareConfig,RealManClient,RobotError,load_program
from cleanbot_hardware import canfd_stream as cs,continuous_curve_audit as ca,continuous_execution_plan as cp
from cleanbot_hardware.canfd_feedback import decode,UDPFeedback


class Backend:
    def __init__(self,*a,**kw):pass
    def check_state(self,q):pass


class Runner:
    last=None;result=0;on_start=None
    def __init__(self):
        Runner.last=self;self.cancelled=False;self.sent=0;self.settled=False;self.closed=False
    def bind_sdk(self,arm):self.arm=arm
    def configure_frequency(self,hz):self.frequency_hz=hz
    def cancel(self):self.cancelled=True
    def close(self):self.closed=True
    def stats(self):return {'sent_samples':self.sent,'maximum_lateness_ms':.1}
    def feedback(self,receipt_ns,settled=False):self.settled=settled
    def run(self,samples,timeout_s):
        self.samples=samples
        if Runner.on_start:Runner.on_start()
        if self.cancelled:return 1
        if Runner.result:return Runner.result
        self.sent=len(samples);self.arm.q=samples[-1].astype(float).tolist()
        limit=time.monotonic()+1
        while not self.settled and not self.cancelled and time.monotonic()<limit:time.sleep(.001)
        return 1 if self.cancelled else (0 if self.settled else 6)


class Feedback:
    last=None;fail=False;drift=False;stale=False;opened=False
    def __init__(self,client):Feedback.last=self;self.client=client;self.closed=False
    def open(self):
        Feedback.opened=True
        if self.drift:self.client.arm.q[0]+=.02
    def read(self):
        time.sleep(.001)
        if self.fail:raise RobotError('UDP test alarm')
        return dict(joint=self.client.arm.q.copy(),joint_speed_deg_s=[0.]*7,
            _feedback_monotonic=time.monotonic()-(.2 if self.stale else 0),feedback_source='controller_udp')
    def close(self):self.closed=True


class SDK(ProgramSDK):
    def rm_movej_canfd(self,*a):raise AssertionError('Python must not send 200Hz commands')
    def rm_get_realtime_push(self):return 0,{}
    def rm_set_realtime_push(self,*a):return 0


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.path,self.seed=bundle(self.root);self.program,digest=load_program(self.path)
        self.sdk=SDK();self.sdk.q=self.seed.copy()
        self.client=RealManClient(HardwareConfig(execution_mode='canfd_stream',speed_percent=30,
            allow_motion=True,approved_program_sha256=digest,environment_profile='operator_verified_site'))
        self.client.arm=self.sdk
        original=cs.execute;prepare=cp.prepare
        self.patches=[patch.object(cp,'prepare',side_effect=lambda *a,**kw:prepare(*a,**kw,entry_backend_factory=Backend)),
            patch.object(cs,'execute',side_effect=lambda *a,**kw:original(*a,**kw,runner_factory=Runner,feedback_factory=Feedback))]
        for p in self.patches:p.start()
        Runner.result=0;Runner.on_start=None;Feedback.fail=False;Feedback.drift=False;Feedback.stale=False;Feedback.opened=False
    def prepare_internal(self,hz):
        cp.prepare(self.program,self.path,[100.]*7,[100.]*7,speed_percent=30,
            sample_period_s=1/hz)
    def tearDown(self):
        for p in reversed(self.patches):p.stop()
        self.tmp.cleanup()
    def execute(self,**kw):self.client.execute_program(self.path,confirm_hardware=True,**kw)
    def test_one_native_stream_all_targets_once_scale_no_movej_upload_or_extra_connection(self):
        raw=self.path.read_bytes();callbacks=[]
        self.execute(on_point=lambda p,i,s:callbacks.append((p,i)))
        summary=self.client.last_connected_summary
        self.assertTrue(summary['completed'] and summary['all_original_targets_sent'])
        self.assertFalse(self.sdk.moves or self.sdk.uploads or self.sdk.starts)
        plan=json.loads(Path(summary['plan_path']).read_text(encoding='utf-8'))
        self.assertEqual(plan['phases'],self.program['phases']);self.assertEqual(plan['speed_percent'],30)
        for knot in plan['knots']:
            np.testing.assert_allclose(Runner.last.samples[knot['tick']],knot['joint_deg'],atol=2e-5,rtol=0)
        self.assertEqual(callbacks,[('segment_2',2)])
        self.assertTrue(Runner.last.closed and Feedback.last.closed)
        self.assertIsNone(self.client._canfd_native);self.assertEqual(raw,self.path.read_bytes())
    def test_selected_phase_stream_uses_actual_entry_and_finishes_at_selected_end(self):
        reached=[];self.execute(phase_index=1,on_point=lambda p,i,_:reached.append((p,i)))
        summary=self.client.last_connected_summary
        plan=json.loads(Path(summary['plan_path']).read_text(encoding='utf-8'))
        phase=self.program['phases'][1];targets=phase['waypoints_deg']
        self.assertEqual(plan['phases'],[phase])
        self.assertTrue(plan['entry_curve_audit']['passed'])
        np.testing.assert_allclose(Runner.last.samples[0],self.seed,atol=2e-5,rtol=0)
        np.testing.assert_allclose(Runner.last.samples[-1],targets[-1],atol=2e-5,rtol=0)
        self.assertEqual(reached,[(phase['name'],len(targets)-1)])
    def test_late_native_failure_stops_no_fallback(self):
        Runner.result=2
        with self.assertRaisesRegex(RobotError,'绝对时限'):self.execute()
        self.assertIn(('stop',),self.sdk.calls);self.assertFalse(self.sdk.moves or self.sdk.uploads)
        self.assertFalse(self.client.last_connected_summary['completed'])
    def test_sdk_send_failure_reports_and_stops(self):
        Runner.result=4
        with self.assertRaisesRegex(RobotError,'SDK发送失败'):self.execute()
        self.assertIn(('stop',),self.sdk.calls)

    def test_selected_50hz_reaches_planner_runner_and_summary(self):
        self.client.config.canfd_frequency_hz=50
        self.execute();summary=self.client.last_connected_summary
        self.assertEqual(summary['frequency_hz'],50);self.assertEqual(summary['sample_period_s'],.02)
        self.assertFalse(summary['follow']);self.assertEqual(Runner.last.frequency_hz,50)
        plan=json.loads(Path(summary['plan_path']).read_text(encoding='utf-8'))
        self.assertEqual(plan['period_s'],.02);self.assertTrue(summary['completed'])
        self.assertEqual(plan['phases'],self.program['phases'])

    def test_direct_stream_sends_only_original_targets_after_approach(self):
        root=self.root/'dense';root.mkdir()
        self.path,self.seed=bundle(root,joint_step_deg=.0001)
        self.program,self.client.config.approved_program_sha256=load_program(self.path)
        self.client.config.canfd_interpolate_points=False
        self.sdk.q=self.seed.copy()
        self.execute();summary=self.client.last_connected_summary
        self.assertTrue(summary['completed'] and summary['direct_path_audit']['passed'])
        self.assertTrue(summary['direct_dynamics']['passed'])
        self.assertFalse(summary['interpolate_points'])
        plan=json.loads(Path(summary['plan_path']).read_text(encoding='utf-8'))
        first=plan['knots'][1]['tick']
        targets=np.asarray([q for phase in self.program['phases'] for q in phase['waypoints_deg']],dtype=np.float32)
        np.testing.assert_array_equal(Runner.last.samples[first:],targets)
        self.assertEqual([k['tick'] for k in plan['knots'][1:]],list(range(first,first+len(targets))))

    def test_sparse_direct_request_fails_before_feedback_or_dispatch(self):
        self.client.config.canfd_interpolate_points=False
        with self.assertRaisesRegex(RobotError,'不满足 200 Hz 直发条件.*第 2 点.*J1'):
            self.execute()
        self.assertFalse(Feedback.opened or self.sdk.moves or hasattr(Runner.last,'samples'))
        self.assertFalse(self.client.last_connected_summary['completed'])

    def test_direct_path_collision_never_dispatches(self):
        root=self.root/'dense';root.mkdir()
        self.path,self.seed=bundle(root,joint_step_deg=.0001)
        self.program,self.client.config.approved_program_sha256=load_program(self.path)
        self.client.config.canfd_interpolate_points=False
        self.sdk.q=self.seed.copy()

        def reject_second_point(backend, q):
            if q[0] > self.seed[0]+.00005:
                raise ValueError('test direct collision')

        with patch.object(Backend,'check_state',reject_second_point), \
             self.assertRaisesRegex(RobotError,'原始点直发路径检查失败.*test direct collision'):
            self.execute()
        self.assertFalse(Feedback.opened or hasattr(Runner.last,'samples'))
    def test_udp_alarm_never_dispatches(self):
        Feedback.fail=True
        with self.assertRaisesRegex(RobotError,'UDP test alarm'):self.execute()
        self.assertFalse(hasattr(Runner.last,'samples'));self.assertTrue(Feedback.last.closed)
    def test_start_drift_never_dispatches(self):
        Feedback.drift=True
        with self.assertRaisesRegex(RobotError,'首样本'):self.execute()
        self.assertFalse(hasattr(Runner.last,'samples'))
    def test_stop_racing_with_registration_is_latched(self):
        Runner.on_start=self.client.cancelled.set
        with self.assertRaisesRegex(RobotError,'取消|停止'):self.execute()
        self.assertFalse(self.client.last_connected_summary['completed'])
        self.assertTrue(Runner.last.closed)
    def test_failed_curve_never_configures_feedback(self):
        with patch.object(cp,'prepare',side_effect=RobotError('curve rejected')):
            with self.assertRaisesRegex(RobotError,'curve rejected'):self.execute()
        self.assertTrue(Feedback.last.closed);self.assertFalse(self.sdk.moves)
    def test_missing_internal_geometry_cache_is_not_an_execution_gate(self):
        ca._PASSED_EDGES.clear()
        self.execute()
        summary=self.client.last_connected_summary
        self.assertTrue(summary['completed'])
        self.assertFalse(summary['curve_geometry_checked'])
        self.assertFalse(summary['curve_audit']['passed'])
        self.assertEqual(summary['curve_audit']['checked_curve_samples'],0)
        self.assertTrue(summary['entry_curve_audit']['passed'])
    def test_changed_actual_entry_uses_curve_check_without_duplicate_linear_entry(self):
        self.sdk.q[0]+=2.
        with patch('cleanbot_hardware.runtime_entry.audit_entry',side_effect=AssertionError('Duplicate old linear entry')):
            self.execute()
        audit=self.client.last_connected_summary['entry_curve_audit']
        self.assertEqual(audit['scope'],'actual_to_first_only')
        self.assertEqual(audit['newly_checked_curve_edges'],1)
    def test_pending_restriction_check_does_not_authorize_unbound_curve(self):
        restrictions={'schema':'cleanbot.restriction_points.v1','frame':'current_robot_base',
            'units':'mm','enabled':True,'clearance_mm':2.,'points':[{
                'id':'r1','label':'r1','center_mm':[10000,0,0],'radius_mm':10.,'enabled':True}]}
        class Model:
            def check_state(self,q):return {'checked':True,'enabled_point_count':1}
        with patch('cleanbot_hardware.client._active_restriction_config',return_value=restrictions),\
             patch('cleanbot_hardware.restriction_points.RestrictionModel',return_value=Model()),\
             patch('cleanbot_hardware.restriction_runtime.audit_restrictions',side_effect=AssertionError('Old polyline scan')):
            with self.assertRaisesRegex(RobotError,'未绑定已启用限制点'):self.execute()
        self.assertFalse(self.client.last_restriction_audit['passed'])
        self.assertFalse(Feedback.opened or self.sdk.moves or hasattr(Runner.last,'samples'))

    def test_bound_restrictions_monitor_remains_live_without_internal_curve_scan(self):
        from test_restriction_handoff import Tests as RestrictionFixture
        fixture=RestrictionFixture('test_new_active_config_summary_hash_and_portable_bundle_bound')
        fixture.setUp()
        try:
            fixture.add_restrictions();path,_=fixture.bundle()
            program,digest=load_program(path)
            self.client.config.approved_program_sha256=digest
            self.sdk.q=program['expected_start_joint_deg'].copy()
            seen=[]
            from cleanbot_hardware.restriction_points import RestrictionModel
            class Monitor(RestrictionModel):
                def check_state(self,q):seen.append(q);return {'checked':True,'enabled_point_count':1}
            original=Runner.run
            def with_live_interval(runner,samples,timeout_s):
                runner.sent=1;time.sleep(.08)
                return original(runner,samples,timeout_s)
            with patch('cleanbot_hardware.restriction_points.RestrictionModel',Monitor),\
                patch.object(Runner,'run',with_live_interval):
                self.client.execute_program(path,confirm_hardware=True)
            summary=self.client.last_connected_summary
            self.assertTrue(summary['completed'])
            self.assertFalse(summary['curve_audit']['passed'])
            self.assertTrue(summary['entry_curve_audit']['passed'])
            self.assertFalse(self.client.last_restriction_audit['passed'])
            self.assertFalse(self.client.last_restriction_audit['internal_curve_checked'])
            self.assertTrue(self.client.last_restriction_audit['runtime_feedback_monitor_enabled'])
            self.assertTrue(seen)
        finally:fixture.tearDown()

    def test_live_restriction_violation_still_stops_canfd(self):
        from test_restriction_handoff import Tests as RestrictionFixture
        fixture=RestrictionFixture('test_new_active_config_summary_hash_and_portable_bundle_bound')
        fixture.setUp()
        try:
            fixture.add_restrictions();path,_=fixture.bundle()
            program,digest=load_program(path)
            self.client.config.approved_program_sha256=digest
            self.sdk.q=program['expected_start_joint_deg'].copy()
            running=[False]
            from cleanbot_hardware.restriction_points import RestrictionModel
            class Monitor(RestrictionModel):
                def check_state(self,q):
                    if running[0]:raise RobotError('test live restriction stop')
                    return {'checked':True,'enabled_point_count':1}
            original=Runner.run
            def with_live_interval(runner,samples,timeout_s):
                running[0]=True;runner.sent=1;time.sleep(.08)
                return original(runner,samples,timeout_s)
            with patch('cleanbot_hardware.restriction_points.RestrictionModel',Monitor),\
                patch.object(Runner,'run',with_live_interval),\
                self.assertRaisesRegex(RobotError,'test live restriction stop'):
                self.client.execute_program(path,confirm_hardware=True)
            self.assertIn(('stop',),self.sdk.calls)
            self.assertFalse(self.client.last_connected_summary['completed'])
        finally:fixture.tearDown()
    def test_expensive_file_validation_finishes_before_udp_is_enabled(self):
        from cleanbot_hardware import program_snapshot
        original=program_snapshot.load_program
        def slow_validation(path):
            self.assertFalse(Feedback.opened,'Full validator must not run inside active UDP startup')
            time.sleep(.15)
            return original(path)
        with patch.object(program_snapshot,'load_program',side_effect=slow_validation) as validation:self.execute()
        self.assertTrue(self.client.last_connected_summary['completed'])
        self.assertEqual(validation.call_count,1)
    def test_stale_once_ready_feedback_never_dispatches(self):
        Feedback.stale=True
        with self.assertRaisesRegex(RobotError,'新鲜UDP反馈'):self.execute()
        self.assertFalse(hasattr(Runner.last,'samples'))
    def test_delayed_final_getter_waits_for_new_packet_after_it_returns(self):
        original=self.sdk.rm_get_arm_current_trajectory;calls=0
        def delayed():
            nonlocal calls
            calls+=1
            if calls==2:time.sleep(.18)
            return original()
        self.sdk.rm_get_arm_current_trajectory=delayed
        self.execute();summary=self.client.last_connected_summary
        self.assertTrue(summary['completed'])
        self.assertLess(summary['startup_feedback_age_ms'],20)
        self.assertGreater(summary['stage_timings_s']['final_trajectory_status'],.18)
    def test_slow_visualization_callback_does_not_hold_feedback_watchdog(self):
        original=Runner.run
        def real_time_run(runner,samples,timeout_s):
            received=[0];old_feedback=runner.feedback
            def heartbeat(receipt_ns,settled=False):received[0]+=1;old_feedback(receipt_ns,settled)
            runner.feedback=heartbeat;time.sleep(.14)
            self.assertGreater(received[0],20,'UDP loop must continue while logging is blocked')
            return original(runner,samples,timeout_s)
        def slow_log(state):
            if state['motion_progress']['stage']=='streaming':time.sleep(.08)
        self.client.motion_feedback=slow_log
        with patch.object(Runner,'run',real_time_run):self.execute()
        self.assertTrue(self.client.last_connected_summary['completed'])
    def test_same_native_target_order_for_full_1361_file(self):
        fixture=ROOT.parents[1]/'outputs/continuous_motion_20261104/original_bundle/joint_program.json'
        if not fixture.is_file():self.skipTest('full local fixture unavailable')
        from cleanbot_hardware.continuous_joint_plan import build
        p=json.loads(fixture.read_text(encoding='utf-8'))
        plan=build(p,[100]*7,[100]*7,speed_percent=30)
        samples=cs.samples_for(plan,None)
        self.assertEqual(sum(len(x['waypoints_deg']) for x in plan['phases']),1361)
        self.assertGreater(plan['summary']['maximum_original_joint_step_deg'],170)
        for knot in plan['knots']:
            np.testing.assert_allclose(samples[knot['tick']],knot['joint_deg'],atol=2e-5,rtol=0)


class PacketTests(unittest.TestCase):
    def row(self):return dict(state='realtime_arm_joint_state',err=[0],arm_current_status='idle',
        joint_status=dict(joint_position=[13434]*7,joint_err_code=[0]*7,joint_en_flag=[1]*7,joint_speed=[123]*7))
    def test_millidegrees_and_velocity_units(self):
        d=decode(json.dumps(self.row()),1.)
        self.assertEqual(d['joint'],[13.434]*7);self.assertEqual(d['joint_speed_deg_s'],[1.23]*7)
        self.assertEqual(d['_feedback_monotonic'],1.)
    def test_alarm_disabled_and_malformed_are_rejected(self):
        for key,values in [('joint_en_flag',[0]*7),('joint_err_code',[1]*7),('joint_position',[1.2]*7)]:
            row=self.row();row['joint_status'][key]=values
            with self.assertRaises((RobotError,ValueError)):decode(json.dumps(row))
        row=self.row();row['err']=[123]
        with self.assertRaises(RobotError):decode(json.dumps(row))
    def test_missing_speed_not_a_stopped_endpoint(self):
        row=self.row();del row['joint_status']['joint_speed']
        with self.assertRaises(ValueError):decode(json.dumps(row))


if __name__=='__main__':sys.argv=sys.argv[:1];unittest.main(verbosity=2)
