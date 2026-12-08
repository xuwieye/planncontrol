"""Contact-start positioning lifecycle with fake feedback only; no robot sockets."""
import copy,hashlib,json,sys,tempfile,threading,unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from cleanbot_hardware import force_entry as entry
from cleanbot_hardware.client import HardwareConfig,RobotError


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Client:
    def __init__(self,initial,target_pose):
        self.lock=threading.RLock();self.motion_lock=threading.Lock();self.cancelled=threading.Event()
        self.config=HardwareConfig(allow_motion=True,speed_percent=30,poll_s=.001,
            point_timeout_s=.05,start_tolerance_deg=.15,target_tolerance_deg=.05)
        self.q=initial.copy();self.pose=[.5,.1,.2,0.,0.,0.];self.target_pose=target_pose.copy()
        self.target=None;self.calls=[];self.write_code=0;self.move_error=None;self.health_error=None
        self.feedback_after_move=None;self.on_move=None;self.on_health=None
        self.arrive=True;self.bad_tcp=False;self.trajectory_active=False
        self.last_entry_audit=None;self.last_restriction_feedback=None
        self._feedback_restriction_model=None;self._keypoint_dynamics=([60.]*7,[100.]*7)
    def require(self):return self
    def snapshot_state(self):
        return dict(joint=self.q.copy(),pose=self.pose.copy(),err={'err_len':0,'err':[]})
    def healthy_powered(self):
        if self.target is not None:
            if self.health_error:raise self.health_error
            if self.arrive:
                self.q=self.target.copy();self.pose=self.target_pose.copy()
                if self.bad_tcp:self.pose[0]+=.02
            if self.feedback_after_move:self.q,self.pose=self.feedback_after_move()
        if self.on_health:self.on_health()
        return self.snapshot_state()
    def verified_feedback(self):return {'state':self.healthy_powered()}
    def planning_state(self,program,sha):return self.healthy_powered()
    def limits(self):return ([-180.]*7,[180.]*7)
    def validate_joints(self,q,limits=None):
        if any(not -180.<=value<=180. for value in q):raise RobotError('fake joint limit')
        return list(q)
    def keypoint_dynamics(self):return self._keypoint_dynamics
    def keypoint_timeout(self,first,last):return .05
    def rm_get_arm_current_trajectory(self):
        return dict(return_code=0,trajectory_type=1 if self.trajectory_active else 0)
    def rm_get_arm_run_mode(self):return 0,1
    def rm_movej(self,q,speed,r,connect,block):
        self.calls.append(('movej',list(q),speed,r,connect,block));self.target=list(q)
        if self.on_move:self.on_move()
        if self.move_error:raise self.move_error
        return self.write_code
    def stop(self):self.calls.append(('stop',));self.cancelled.set()
    def __getattr__(self,name):
        if 'force_position' in name or 'force_data' in name or name.startswith('rm_move'):
            raise AssertionError('Positioning must never enable force or use another movement API: '+name)
        raise AttributeError(name)


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.path=self.root/'joint_program.json';self.profile_path=self.root/'profile.json'
        self.first=[1.,2.,3.,4.,5.,6.,7.];self.selected=[12.,-4.,5.,-10.,8.,2.,15.]
        self.first_pose=[.1,.2,.3,0.,0.,0.];self.selected_pose=[.31,-.22,.44,.1,.2,.3]
        self.program=dict(schema='cleanbot.editor_joint_program.v1',model='RXR75II',
            tool_tcp_mm_deg=[0.,0.,176.46,0.,0.,0.],tool_geometry_mm={},
            expected_start_joint_deg=[0.]*7,phases=[
                dict(name='earlier_contact',waypoints_deg=[self.first,[v+.1 for v in self.first]]),
                dict(name='selected_contact',waypoints_deg=[self.selected,[v+.1 for v in self.selected]])])
        self.path.write_text(json.dumps(self.program),encoding='utf-8')
        self.profile=dict(tool=dict(name='brush',pose=[0.,0.,.17646,0.,0.,0.]))
        self.profile_path.write_text(json.dumps(self.profile),encoding='utf-8')
        self.draft=dict(tool_tcp_mm_deg=self.program['tool_tcp_mm_deg'],
            phases=[dict(name='earlier_contact',points=[dict(brush_pose_m_rad=self.first_pose)]*2),
                dict(name='selected_contact',points=[dict(brush_pose_m_rad=self.selected_pose)]*2)])
        self.client=Client([0.]*7,self.selected_pose);self.stop_event=threading.Event()
        self.entry_calls=[];self.audit_error=None;self.audit_effect=None;self.profile_error=None;self.split_middle=None
        self.profile_calls=0;self.feedback=[];self.stack=ExitStack()
        self.stack.enter_context(patch.object(entry.ValidatedEditorBundle,'load',side_effect=self.snapshot))
        self.stack.enter_context(patch.object(entry,'sha',side_effect=digest))
        self.stack.enter_context(patch.object(entry,'validate_profile',side_effect=self.validate_profile))
        self.stack.enter_context(patch.object(entry,'selected_start_pose',side_effect=self.first_pose_for))
        self.stack.enter_context(patch('cleanbot_hardware.runtime_entry.audit_validated_entry',side_effect=self.audit))
    def tearDown(self):self.stack.close();self.temp.cleanup()
    def load(self,path):
        return json.loads(Path(path).read_text(encoding='utf-8')),digest(path)
    def validate_profile(self,client,path):
        self.profile_calls+=1
        if self.profile_error:raise self.profile_error
        return copy.deepcopy(self.profile)
    def snapshot(self,path,*,cancel=None):
        program,sha=self.load(path)
        def verify(**kwargs):
            if self.load(path)!=(program,sha):raise RobotError('定位程序已变化')
        return SimpleNamespace(program=program,digest=sha,path=Path(path),verify=verify)
    def first_pose_for(self,bundle,index):
        values=self.draft['tool_tcp_mm_deg']
        from math import radians
        return ([*(v/1000 for v in values[:3]),*(radians(v) for v in values[3:])],
            copy.deepcopy(self.draft['phases'][index]['points'][0]['brush_pose_m_rad']))
    def audit(self,*args,**kwargs):
        self.entry_calls.append((args,kwargs))
        if self.audit_effect:self.audit_effect()
        if self.audit_error:raise self.audit_error
        index=kwargs.get('phase_index',0)
        goal=self.program['phases'][index]['waypoints_deg'][0]
        return dict(passed=True,checked_states=3,phase_index=index,first_target_joint_deg=goal,
            entry_strategy='split_movej' if self.split_middle else 'direct_movej',
            entry_waypoints_joint_deg=[self.split_middle,goal] if self.split_middle else [goal])
    def position(self,**kwargs):
        options=dict(speed_percent=7,cancel=self.stop_event.is_set,on_feedback=self.feedback.append,
            confirmed=True,poll_s=.001)
        options.update(kwargs)
        phase=options.pop('phase_index',1)
        return entry.position(self.client,self.root,self.path,self.profile_path,phase,**options)
    def moves(self):return [c for c in self.client.calls if c[0]=='movej']
    def test_selected_phase_second_first_joint_only_original_file_unchanged(self):
        before=self.path.read_bytes();result=self.position()
        self.assertEqual(self.moves(),[('movej',self.selected,7,0,0,0)])
        self.assertTrue(result['completed'])
        self.assertEqual(result['phase_index'],1);self.assertEqual(result['target_joint_deg'],self.selected)
        self.assertEqual(self.entry_calls[0][1]['phase_index'],1)
        self.assertTrue(Path(result['report_path']).is_file());self.assertEqual(self.path.read_bytes(),before)
        self.assertTrue(self.feedback);self.assertFalse(any(c[0]=='stop' for c in self.client.calls))
        self.assertEqual(result['full_program_validation_count'],1)
        self.assertEqual(result['selected_start_fk_count'],1)
        self.assertFalse(result['full_trajectory_draft_generated'] or result['persistent_cache_used'])
        self.assertGreaterEqual(result['preparation_before_move_s'],0.)
        self.assertIn('actual_to_first_edge_audit',result['stage_timings_s'])
        self.assertIn('final_source_hash_check',result['stage_timings_s'])
    def setup_split(self):
        self.client.q=[-5.,137.,-91.,-115.,97.,-8.,96.]
        self.selected[:]=[-34.,-16.,1.,-28.,-3.,-18.,79.]
        self.path.write_text(json.dumps(self.program),encoding='utf-8')
        self.split_middle=[(a+b)/2 for a,b in zip(self.client.q,self.selected)]
    def test_split_moves_through_stopped_middle_then_original_first_target(self):
        self.setup_split()
        idle_polls=[];two_moves_ready=[]
        def status():
            if len(self.moves())==1:
                idle_polls.append(True)
                return dict(return_code=0,trajectory_type=1 if len(idle_polls)<=2 else 0)
            return dict(return_code=0,trajectory_type=0)
        self.client.rm_get_arm_current_trajectory=status
        self.client.on_move=lambda: two_moves_ready.append(len(idle_polls)) if len(self.moves())==2 else None
        result=self.position(allow_split_entry=True)
        self.assertEqual(self.moves(),[('movej',self.split_middle,7,0,0,0),('movej',self.selected,7,0,0,0)])
        self.assertGreaterEqual(two_moves_ready[0],6)
        self.assertEqual((result['entry_strategy'],result['entry_legs_completed']),('split_movej',2))
        self.assertEqual(self.profile_calls,3)
        self.assertTrue(result['completed']);self.assertFalse(result['force_control_started'])
    def test_split_needs_explicit_opt_in(self):
        self.setup_split()
        with self.assertRaisesRegex(RobotError,'本次授权'):self.position()
        self.assertFalse(self.moves())
    def test_split_stops_without_sending_first_point_if_cancelled_midway(self):
        self.setup_split();self.client.on_move=self.stop_event.set
        with self.assertRaisesRegex(RobotError,'已取消'):self.position(allow_split_entry=True)
        self.assertEqual(self.moves(),[('movej',self.split_middle,7,0,0,0)])
        self.assertIn(('stop',),self.client.calls)
    def test_split_revalidates_snapshot_before_dispatching_second_leg(self):
        self.setup_split()
        def drift():
            self.path.write_bytes(self.path.read_bytes()+b' ')
        self.client.on_move=drift
        with self.assertRaisesRegex(RobotError,'程序已变化'):self.position(allow_split_entry=True)
        self.assertEqual(self.moves(),[('movej',self.split_middle,7,0,0,0)])
        self.assertEqual(self.client.last_force_entry_summary['entry_legs_completed'],1)
        self.assertIn(('stop',),self.client.calls)
    def test_already_at_selected_start_checks_tcp_without_move(self):
        self.client.q=self.selected.copy();self.client.pose=self.selected_pose.copy()
        result=self.position()
        self.assertTrue(result['completed'] and result['already_at_start'])
        self.assertFalse(self.client.calls)
    def test_confirmation_and_disabled_motion_refuse_without_move(self):
        with self.assertRaises((ValueError,RobotError)):self.position(confirmed=False)
        self.assertFalse(self.moves())
        self.client.config.allow_motion=False
        with self.assertRaises((ValueError,RobotError)):self.position()
        self.assertFalse(self.moves())
    def test_invalid_speed_and_phase_refuse_without_move(self):
        for speed in (0,101,-1,True,2.5):
            with self.subTest(speed=speed),self.assertRaises((ValueError,RobotError)):
                self.position(speed_percent=speed)
        for phase in (-1,2,True,'1'):
            with self.subTest(phase=phase),self.assertRaises((ValueError,RobotError,TypeError)):
                self.position(phase_index=phase)
        self.assertFalse(self.client.calls)
    def test_profile_mismatch_or_entry_rejection_never_moves(self):
        self.profile_error=RobotError('fake activity/TCP mismatch')
        with self.assertRaisesRegex(RobotError,'mismatch'):self.position()
        self.profile_error=None;self.audit_error=RobotError('fake camera entry collision')
        with self.assertRaisesRegex(RobotError,'camera entry collision'):self.position()
        self.assertFalse(self.moves())
    def test_cancel_before_checks_and_during_audit_never_moves(self):
        self.stop_event.set()
        with self.assertRaises((ValueError,RobotError)):self.position()
        self.stop_event.clear();self.audit_effect=self.stop_event.set
        with self.assertRaises((ValueError,RobotError)):self.position()
        self.assertFalse(self.moves())
    def test_actual_pose_drift_during_entry_audit_refuses_move(self):
        self.audit_effect=lambda:self.client.q.__setitem__(0,5.)
        with self.assertRaises((ValueError,RobotError)):self.position()
        self.assertFalse(self.moves())
    def test_source_change_during_audit_refuses_move(self):
        def mutate():
            changed=copy.deepcopy(self.program);changed['phases'][1]['waypoints_deg'][0][0]+=1
            self.path.write_text(json.dumps(changed),encoding='utf-8')
        self.audit_effect=mutate
        with self.assertRaises((ValueError,RobotError)):self.position()
        self.assertFalse(self.moves())
    def test_profile_file_change_during_audit_refuses_move(self):
        self.audit_effect=lambda:self.profile_path.write_text('changed',encoding='utf-8')
        with self.assertRaises((ValueError,RobotError)):self.position()
        self.assertFalse(self.moves())
    def test_late_source_change_in_dynamics_refuses_move(self):
        def dynamics():
            self.path.write_bytes(self.path.read_bytes()+b' ')
            return self.client._keypoint_dynamics
        self.client.keypoint_dynamics=dynamics
        with self.assertRaisesRegex(RobotError,'程序已变化'):self.position()
        self.assertFalse(self.moves())
    def test_latest_feedback_is_after_controller_dynamics_and_still_rejects_drift(self):
        def dynamics():
            self.client.q[0]+=1.
            return self.client._keypoint_dynamics
        self.client.keypoint_dynamics=dynamics
        with self.assertRaisesRegex(RobotError,'实际关节发生变化'):self.position()
        self.assertFalse(self.moves())
    def test_rejected_move_stops_without_retry(self):
        self.client.write_code=1
        with self.assertRaises(RobotError):self.position()
        self.assertEqual(len(self.moves()),1);self.assertIn(('stop',),self.client.calls)
    def test_move_ack_timeout_stops_without_retry(self):
        self.client.move_error=TimeoutError('synthetic move ack timeout')
        with self.assertRaises((RobotError,TimeoutError)):self.position()
        self.assertEqual(len(self.moves()),1);self.assertIn(('stop',),self.client.calls)
    def test_cancel_after_dispatch_stops(self):
        self.client.on_move=self.stop_event.set
        with self.assertRaises(RobotError):self.position()
        self.assertEqual(len(self.moves()),1);self.assertIn(('stop',),self.client.calls)
    def test_feedback_error_after_dispatch_stops(self):
        self.client.health_error=RobotError('synthetic controller feedback alarm')
        with self.assertRaisesRegex(RobotError,'feedback alarm'):self.position()
        self.assertIn(('stop',),self.client.calls)
    def test_no_motion_progress_times_out_and_stops(self):
        self.client.arrive=False
        ticks=[0.]
        def clock():ticks[0]+=2.;return ticks[0]
        with patch.object(entry.time,'monotonic',side_effect=clock),patch.object(entry.time,'sleep'),self.assertRaises(RobotError):
            self.position()
        self.assertEqual(len(self.moves()),1);self.assertIn(('stop',),self.client.calls)
    def test_joint_arrival_with_tcp_position_error_completes_movej(self):
        self.client.bad_tcp=True
        result=self.position()
        self.assertTrue(result['completed'])
        self.assertFalse(result['at_contact_start'])
        self.assertAlmostEqual(result['last_feedback']['tcp_position_error_mm'],20.)
        self.assertEqual(self.client.q,self.selected)
        self.assertNotIn(('stop',),self.client.calls)
    def test_joint_arrival_with_tcp_orientation_error_completes_movej(self):
        def feedback():
            pose=self.selected_pose.copy();pose[3]+=.2
            return self.selected.copy(),pose
        self.client.feedback_after_move=feedback
        result=self.position()
        self.assertTrue(result['completed'])
        self.assertFalse(result['at_contact_start'])
        self.assertGreater(result['last_feedback']['tcp_angle_error_deg'],3.)
        self.assertNotIn(('stop',),self.client.calls)
    def test_existing_controller_motion_blocks_before_move(self):
        self.client.trajectory_active=True
        with self.assertRaises(RobotError):self.position()
        self.assertFalse(self.moves())
    def test_joint_arrival_while_controller_active_does_not_complete(self):
        self.client.on_move=lambda:setattr(self.client,'trajectory_active',True)
        ticks=[0.]
        def clock():ticks[0]+=2.;return ticks[0]
        with patch.object(entry.time,'monotonic',side_effect=clock),patch.object(entry.time,'sleep'),self.assertRaises(RobotError):
            self.position()
        self.assertEqual(len(self.moves()),1);self.assertIn(('stop',),self.client.calls)


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
