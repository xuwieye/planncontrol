"""Frozen synthetic bundles and mock queue only. NEVER connects to a robot."""
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys,tempfile,threading,unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from test_editor_handoff import fixture
from test_api_speed_and_trace import SDK
from cleanbot_hardware.client import HardwareConfig,RealManClient,RobotError,load_program
from cleanbot_hardware.editor_program import export,digest
from cleanbot_hardware.offline_kinematics import Arm
from calib import trajectory_document as td,ik_constraints as bounds


def bundle(root,counts=(6,3),loop_last=False,*,joint_step_deg=.1):
    data,report_path,report=fixture(root);seed=report['seed_joint_deg'];arm=Arm(data/'physical_model.urdf')
    segments=[];rows=[];cursor=0
    for sid,count in enumerate(counts):
        poses=[]
        for i in range(count):
            q=(seed.copy() if loop_last and sid==0 and i==count-1 else [seed[0]+joint_step_deg*cursor,*seed[1:]])
            cursor+=1;m=arm.fk(np.deg2rad(q))
            poses.append({'T_base_from_flange':m.tolist()})
            rows.append(dict(segment=sid,index=i,ik_ok=True,point_checked=True,edge_checked=True,joint_deg=q,
                nominal_T_base_from_flange=m.tolist(),selected_T_base_from_flange=m.tolist(),offset_xyz_mm_rpy_deg=[0]*6))
        segments.append({'segment':sid,'poses':poses})
    source=td.save_geometry(td.from_flange_payload({'target_frame':'zero_tool_flange','base_frame':'current_robot_base',
        'tcp_compensation_applied':True,'settings':{'tcp_pose':[0,0,.373,0,0,0]},
        'base_position_compensation':{'T_capture_base_from_current_base':np.eye(4).tolist()},'segments':segments}),
        root/'synthetic_geometry.json')
    doc=td.load_geometry_document(source);spec,_=bounds.spec_for(doc)
    report.update(source=str(source),source_sha256=digest(source),constraints=spec,rows=rows,points=len(rows),ik_points=len(rows))
    report_path.write_text(json.dumps(report),encoding='utf-8')
    return export(report_path,data),seed


class QueueSDK(SDK):
    def __init__(self):super().__init__();self.queue=[];self.active_reads=0;self.moves=[];self.fail_at=None;self.cancel_after=None
    def rm_get_joint_degree(self):return 0,self.q.copy()
    def rm_get_joint_max_speed(self):return 0,[100.]*7
    def rm_get_joint_max_acc(self):return 0,[100.]*7
    def rm_set_arm_delete_trajectory(self):self.calls.append(('clear',));self.queue=[];self.active_reads=0;return 0
    def rm_get_arm_current_trajectory(self):
        value=1 if self.active_reads>0 else 0
        if self.active_reads>0:self.active_reads-=1
        return {'return_code':0,'trajectory_type':value,'data':self.q.copy()}
    def rm_movej(self,q,v,r,connect,block):
        self.moves.append((q.copy(),v,r,connect,block));self.calls.append(('move',connect))
        if self.fail_at==len(self.moves):return 1
        if connect:self.queue.append(q.copy())
        else:self.q=q.copy();self.queue=[];self.active_reads=2
        if self.cancel_after:self.cancel_after(len(self.moves))
        return 0
    def rm_set_arm_stop(self):self.calls.append(('stop',));self.active_reads=0;return 0


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.path,self.seed=bundle(self.root);self.program,self.digest=load_program(self.path)
        self.sdk=QueueSDK();self.sdk.q=self.seed.copy()
        cfg=HardwareConfig(execution_mode='connected_exact',speed_percent=60,poll_s=.001,allow_motion=True,
            approved_program_sha256=self.digest,environment_profile='operator_verified_site')
        self.client=RealManClient(cfg);self.client.arm=self.sdk
    def tearDown(self):self.temp.cleanup()
    def execute(self):return self.client.execute_program(self.path,confirm_hardware=True)

    def test_selected_first_phase_does_not_queue_following_phase(self):
        from test_runtime_entry import EntryBackend
        reached=[]
        with patch('calib.geometry_ik_audit.OfficialBackend',return_value=EntryBackend()):
            self.client.execute_program(self.path,confirm_hardware=True,phase_index=0,
                on_point=lambda phase,index,_:reached.append((phase,index)))
        targets=self.program['phases'][0]['waypoints_deg']
        self.assertEqual([move[0] for move in self.sdk.moves],targets)
        self.assertEqual(self.sdk.moves[-1][3],0)
        self.assertEqual(reached[-1],('segment_1',len(targets)-1))
    def test_original_targets_speed_zero_blend_connections_and_only_verified_endpoints(self):
        callbacks=[];raw=self.path.read_bytes();progress=[];self.client.motion_feedback=progress.append
        self.client.execute_program(self.path,confirm_hardware=True,on_point=lambda p,i,s:callbacks.append((p,i)))
        targets=[q for phase in self.program['phases'] for q in phase['waypoints_deg']]
        self.assertEqual([c[0] for c in self.sdk.moves],targets)
        self.assertEqual([c[3] for c in self.sdk.moves],[0,1,1,1,1,0,0,1,0])
        self.assertTrue(all(c[1]==60 and c[2]==0 and c[4]==0 for c in self.sdk.moves))
        self.assertEqual(callbacks,[('segment_1',0),('segment_1',5),('segment_2',0),('segment_2',2)])
        self.assertTrue(progress and all(s['_feedback_monotonic'] for s in progress))
        self.assertTrue(all(s['motion_progress']['command_acceptance_is_not_arrival'] for s in progress))
        self.assertTrue(self.client.last_connected_summary['all_original_targets_sent'])
        self.assertFalse(self.client.last_connected_summary['all_intermediate_arrivals_individually_verified'])
        self.assertFalse(self.client._connection_queue_pending or self.sdk.queue)
        self.assertEqual(raw,self.path.read_bytes())

    def test_1361_targets_with_mock_bounded_queue_all_preserved(self):
        from cleanbot_hardware.connected_exact import BATCH_TARGETS
        root=self.root/'large';root.mkdir();path,_=bundle(root,(841,520))
        program,digest=load_program(path);self.client.config=replace(self.client.config,approved_program_sha256=digest)
        original=self.sdk.rm_movej;pending=[0];largest=[0];verified=[];previous_release=[None]
        def finite_queue(q,v,r,connect,block):
            if pending[0]==0 and previous_release[0] is not None:
                # No following batch/phase can start just because the previous
                # release was ACKed; the arrival callback must have happened.
                self.assertEqual(verified[-1],previous_release[0])
            pending[0]+=1;largest[0]=max(largest[0],pending[0])
            if pending[0]>BATCH_TARGETS:raise AssertionError('unbounded enqueue')
            result=original(q,v,r,connect,block)
            if connect==0:
                pending[0]=0
                flat_index=len(self.sdk.moves)-1
                previous_release[0]=('segment_1',flat_index) if flat_index<841 else ('segment_2',flat_index-841)
            return result
        self.sdk.rm_movej=finite_queue
        self.client.execute_program(path,confirm_hardware=True,on_point=lambda p,i,s:verified.append((p,i)))
        targets=[q for phase in program['phases'] for q in phase['waypoints_deg']]
        self.assertEqual([m[0] for m in self.sdk.moves],targets)
        self.assertEqual(len(self.sdk.moves),1361);self.assertLessEqual(largest[0],BATCH_TARGETS)
        self.assertTrue(all(m[2]==0 for m in self.sdk.moves))
        self.assertIn(('segment_1',840),verified);self.assertIn(('segment_2',519),verified)
        self.assertGreater(self.client.last_connected_summary['batches_completed'],2)

    def test_stalled_accepted_batch_reports_actual_nearest_and_sends_no_next_batch(self):
        from cleanbot_hardware.connected_exact import BATCH_TARGETS
        root=self.root/'stall';root.mkdir();path,_=bundle(root,(150,))
        program,digest=load_program(path);self.client.config=replace(self.client.config,approved_program_sha256=digest)
        original=self.sdk.rm_movej;progress=[];self.client.motion_feedback=progress.append
        def accepted_without_finishing(q,v,r,connect,block):
            result=original(q,v,r,connect,block)
            if len(self.sdk.moves)>1:
                self.sdk.q=program['phases'][0]['waypoints_deg'][20].copy()
                self.sdk.active_reads=0
            return result
        self.sdk.rm_movej=accepted_without_finishing
        clock_value=[0.]
        def advance():clock_value[0]+=.05;return clock_value[0]
        with patch('cleanbot_hardware.connected_exact.time.monotonic',side_effect=advance),\
                patch('cleanbot_hardware.connected_exact.time.sleep'):
            with self.assertRaisesRegex(RobotError,'最近原目标≈第21点') as caught:
                self.client.execute_program(path,confirm_hardware=True)
        self.assertIn('本批=2～65',str(caught.exception))
        self.assertEqual(len(self.sdk.moves),1+BATCH_TARGETS)
        self.assertEqual(self.sdk.calls[-2:],[('stop',),('clear',)])
        self.assertFalse(self.client.last_connected_summary['all_original_targets_sent'])
        self.assertEqual(progress[-1]['motion_progress']['nearest_original_point_one_based'],21)

    def test_failure_in_later_batch_never_replays_or_sends_following_batch(self):
        root=self.root/'later';root.mkdir();path,_=bundle(root,(150,))
        program,digest=load_program(path);self.client.config=replace(self.client.config,approved_program_sha256=digest)
        self.sdk.fail_at=70
        with self.assertRaisesRegex(RobotError,'SDK error'):
            self.client.execute_program(path,confirm_hardware=True)
        self.assertEqual(len(self.sdk.moves),70)
        self.assertEqual(self.sdk.calls[-2:],[('stop',),('clear',)])
        self.assertEqual([m[0] for m in self.sdk.moves],program['phases'][0]['waypoints_deg'][:70])

    def test_configured_blend_only_interior_original_targets_with_bounded_batches(self):
        root=self.root/'blend';root.mkdir();path,_=bundle(root,(70,3))
        program,digest=load_program(path);raw=path.read_bytes();progress=[]
        self.client.config=replace(self.client.config,approved_program_sha256=digest,blend_percent=37)
        self.client.motion_feedback=progress.append
        self.client.execute_program(path,confirm_hardware=True)
        self.assertEqual([m[0] for m in self.sdk.moves],
            [q for phase in program['phases'] for q in phase['waypoints_deg']])
        self.assertEqual([m[2] for m in self.sdk.moves],
            [0]+[37]*63+[0]+[37]*4+[0]+[0,37,0])
        self.assertTrue(all(m[2]==(37 if m[3] else 0) for m in self.sdk.moves))
        self.assertTrue(all(s['motion_progress']['blend_r']==37 for s in progress))
        self.assertTrue(self.client.last_connected_summary['intermediate_corner_cutting_requested'])
        self.assertFalse(self.client.last_connected_summary['blended_path_geometry_verified'])
        self.assertEqual(self.client.last_connected_summary['last_command_blend_r'],0)
        self.assertEqual(self.client.last_connected_summary['blend_commands_accepted_by_r_percent'],{'0':5,'37':68})
        self.assertEqual(raw,path.read_bytes())

    def test_lookahead_batches_follow_estimated_time_without_target_loss_or_wait_injection(self):
        from cleanbot_hardware.connected_exact import plan_batches
        self.client._keypoint_dynamics=([100.]*7,[100.]*7)
        targets=[[i*.1]*7 for i in range(151)]
        self.client.config=replace(self.client.config,lookahead_s=.5)
        plans=plan_batches(self.client,targets)
        self.assertTrue(all(2<=p['end_index_exclusive']-p['first_index']<=64 for p in plans[:-1]))
        self.assertTrue(all(p['estimated_motion_s']>=.5 for p in plans[:-1]))
        self.assertEqual([i for p in plans for i in range(p['first_index'],p['end_index_exclusive'])],list(range(1,151)))
        self.client.config=replace(self.client.config,lookahead_s=0)
        self.assertEqual([(p['first_index'],p['end_index_exclusive']) for p in plan_batches(self.client,targets)],
            [(1,65),(65,129),(129,151)])
        self.client.config=replace(self.client.config,lookahead_s=600)
        self.assertEqual(plan_batches(self.client,targets)[0]['boundary_reason'],'target_limit_64')
        self.assertEqual(plan_batches(self.client,[targets[0]]),[])
        self.assertEqual(plan_batches(self.client,targets[:2])[0]['boundary_reason'],'phase_end')

    def test_positive_window_uses_ahead_commands_configured_blend_and_verified_batch_ends(self):
        self.client.config=replace(self.client.config,lookahead_s=.01,blend_percent=35)
        progress=[];reached=[];self.client.motion_feedback=progress.append
        self.client.execute_program(self.path,confirm_hardware=True,on_point=lambda p,i,s:reached.append((p,i)))
        self.assertEqual([m[0] for m in self.sdk.moves],
            [q for p in self.program['phases'] for q in p['waypoints_deg']])
        self.assertEqual([m[3] for m in self.sdk.moves],[0,1,0,1,0,0,0,1,0])
        self.assertEqual([m[2] for m in self.sdk.moves],[0,35,0,35,0,0,0,35,0])
        self.assertEqual(reached,[('segment_1',0),('segment_1',2),('segment_1',4),('segment_1',5),
            ('segment_2',0),('segment_2',2)])
        self.assertTrue(all(p['motion_progress']['lookahead_requested_s']==.01 for p in progress))
        self.assertTrue(all(p['motion_progress']['batch_estimated_motion_s']>=0 for p in progress))
        self.assertEqual(self.client.last_connected_summary['blend_commands_accepted_by_r_percent'],{'0':6,'35':3})
        self.assertFalse(self.client.last_connected_summary['rolling_queue_refill'])

    def test_lookahead_service_rejects_invalid_and_busy_changes_without_sdk_calls(self):
        from cleanbot_hardware.gui_service import GuiService
        service=GuiService(self.client.config);service.client=self.client;service.prechecked=True
        for invalid in (-1,600.1,True,None,'2',float('nan'),float('inf')):
            with self.assertRaises(RobotError):service.set_lookahead_s(invalid)
        service.set_lookahead_s(5.5);self.assertFalse(service.prechecked)
        self.assertEqual(self.client.config.lookahead_s,5.5)
        service.busy=True
        with self.assertRaises(RobotError):service.set_lookahead_s(10)
        self.assertFalse(self.sdk.calls)

    def test_blend_validation_service_busy_guard_and_stop_mode_uses_zero(self):
        from cleanbot_hardware.gui_service import GuiService
        service=GuiService(self.client.config);service.client=self.client;service.prechecked=True
        for invalid in (-1,101,1.5,True,'20',None,float('nan')):
            with self.assertRaises(RobotError):service.set_blend_percent(invalid)
        self.assertFalse(self.sdk.calls)
        service.set_blend_percent(100)
        self.assertEqual(self.client.config.blend_percent,100);self.assertFalse(service.prechecked)
        service.busy=True
        with self.assertRaises(RobotError):service.set_blend_percent(0)
        self.assertEqual(service.config.blend_percent,100);self.assertFalse(self.sdk.calls)
        self.client.config=replace(self.client.config,execution_mode='stop_at_points',allow_motion=True)
        self.execute();self.assertTrue(all(c[2]==0 and c[3]==0 for c in self.sdk.moves))

    def test_send_failure_stops_clears_queue_no_terminal_flush_no_retry(self):
        self.sdk.fail_at=4
        with self.assertRaisesRegex(RobotError,'SDK error'):self.execute()
        self.assertEqual(len(self.sdk.moves),4);self.assertEqual(self.sdk.calls[-2:],[('stop',),('clear',)])
        self.assertFalse(self.sdk.queue or self.client._connection_queue_pending)

    def test_cancel_during_enqueue_stops_and_never_releases_chain(self):
        event=threading.Event();self.sdk.cancel_after=lambda n:event.set() if n==3 else None
        with self.assertRaisesRegex(RobotError,'停止'):
            self.client.execute_program(self.path,confirm_hardware=True,cancel_event=event)
        self.assertEqual([c[3] for c in self.sdk.moves],[0,1,1])
        self.assertEqual(self.sdk.calls[-2:],[('stop',),('clear',)]);self.assertFalse(self.sdk.queue)

    def test_stop_attempts_clear_even_when_stop_rpc_fails(self):
        self.client._connection_queue_pending=True;self.sdk.queue=[self.seed]
        self.sdk.rm_set_arm_stop=lambda:1
        with self.assertRaisesRegex(RobotError,'controlled stop'):self.client.stop()
        self.assertFalse(self.sdk.queue or self.client._connection_queue_pending)

    def test_clear_failure_blocks_retry_and_is_not_silently_ignored(self):
        self.client._connection_queue_pending=True;self.sdk.rm_set_arm_delete_trajectory=lambda:1
        with self.assertRaisesRegex(RobotError,'清除失败'):self.client.stop()
        self.assertTrue(self.client._connection_queue_pending)
        with self.assertRaisesRegex(RobotError,'上次连续队列'):self.client.preflight(self.program,self.digest,program_path=self.path)
        self.assertFalse(self.sdk.moves)

    def test_initial_clear_failure_never_sends_motion(self):
        self.sdk.rm_set_arm_delete_trajectory=lambda:1
        with self.assertRaisesRegex(RobotError,'clear previous'):self.execute()
        self.assertFalse(self.sdk.moves)

    def test_missing_sdk_queue_cleanup_or_legacy_file_refused_before_motion(self):
        self.sdk.rm_set_arm_delete_trajectory=None
        with self.assertRaisesRegex(RobotError,'SDK接口'):self.execute()
        self.assertFalse(self.sdk.moves)
        self.sdk.rm_set_arm_delete_trajectory=lambda:0
        bad=copy.deepcopy(self.program);bad['schema']='cleanbot.hardware_air_run.v1'
        with self.assertRaisesRegex(RobotError,'只接受'):
            self.client.preflight(bad,self.digest,program_path=self.path)

    def test_no_confirmation_and_preflight_failure_send_nothing(self):
        with self.assertRaisesRegex(RobotError,'disabled'):self.client.execute_program(self.path)
        with patch.object(self.client,'preflight',side_effect=RobotError('synthetic restriction collision')):
            with self.assertRaisesRegex(RobotError,'restriction'):self.execute()
        self.assertFalse(self.sdk.calls)

    def test_stop_mode_is_unchanged_and_new_mode_is_validated(self):
        self.client.config=replace(self.client.config,execution_mode='stop_at_points')
        self.execute();self.assertTrue(all(c[3]==0 and c[2]==0 for c in self.sdk.moves))
        for mode in ('spline','blend',None,True):
            with self.assertRaises(RobotError):replace(self.client.config,execution_mode=mode).validate()

    def test_loop_endpoint_equal_start_is_not_false_completion_without_observed_activity(self):
        root=self.root/'loop';root.mkdir();path,_=bundle(root,(4,),loop_last=True)
        program,digest=load_program(path);self.client.config=replace(self.client.config,approved_program_sha256=digest)
        self.sdk.rm_get_arm_current_trajectory=lambda:{'return_code':0,'trajectory_type':0}
        with patch('cleanbot_hardware.connected_exact.phase_timeout',return_value=.005):
            with self.assertRaisesRegex(RobotError,'观测活动=False'):
                self.client.execute_program(path,confirm_hardware=True)
        self.assertEqual(self.sdk.calls[-2:],[('stop',),('clear',)])

    def test_feedback_alarm_during_chain_stops_before_following_phase(self):
        original=self.sdk.rm_get_current_arm_state
        self.sdk.rm_get_current_arm_state=lambda:((0,{'joint':self.sdk.q.copy(),'err':{'err':['20488']}})
            if len(self.sdk.moves)>=3 else original())
        with self.assertRaisesRegex(RobotError,'Controller alarm'):self.execute()
        self.assertLessEqual(len(self.sdk.moves),6)
        self.assertEqual(self.sdk.calls[-2:],[('stop',),('clear',)])


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
