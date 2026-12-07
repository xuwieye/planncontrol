"""All tests use an in-memory SDK. No network or real robot is used."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
from cleanbot_hardware.client import HardwareConfig,RealManClient,RobotError,load_program
from cleanbot_hardware.cli import main

class FakeSDK:
    def __init__(self):
        self.q=[0.]*7;self.calls=[];self.power=1;self.errors=['0'];self.move_error=0;self.frozen=False
        self.tool=[0.]*6;self.model='RXR75II';self.planning=0
    def rm_set_timeout(self,_):pass
    def rm_create_robot_arm(self,*a):self.calls.append('connect');return types.SimpleNamespace(id=1)
    def rm_delete_robot_arm(self):self.calls.append('disconnect');return 0
    def rm_get_robot_info(self):return 0,{'arm_dof':7,'arm_model':self.model,'force_type':'6FB'}
    def rm_get_current_arm_state(self):return 0,{'joint':self.q.copy(),'pose':[0.]*6,'err':{'err':self.errors}}
    def rm_get_joint_degree(self):return 0,self.q.copy()
    def rm_get_arm_power_state(self):return 0,self.power
    def rm_get_arm_run_mode(self):return 0,getattr(self,'mode',1)
    def rm_get_current_tool_frame(self):return 0,{'name':'flange0','pose':self.tool.copy()}
    def rm_get_current_work_frame(self):return 0,{'name':'Base','pose':[0.]*6}
    def rm_get_joint_min_pos(self):return 0,[-100.]*7
    def rm_get_joint_max_pos(self):return 0,[100.]*7
    def rm_get_arm_current_trajectory(self):return {'return_code':0,'trajectory_type':self.planning}
    def rm_algo_inverse_kinematics(self,params):self.calls.append('ik');return 0,[1.]*7
    def rm_movej(self,q,*flags):
        self.calls.append(('movej',q.copy(),flags))
        if not self.frozen:self.q=q.copy()
        return self.move_error
    def rm_set_arm_stop(self):self.calls.append('stop');return 0

def good_program():
    return {'schema':'cleanbot.hardware_joint_program.v1','purpose':'hardware_motion','simulation_only':False,'environment_collision_free':True,'model':'RXR75II',
        'review':{'reviewed_by':'TEST_FIXTURE_ONLY','reviewed_at':'2026-10-19',
            'collision_checked':True,'tool_geometry_verified':True,'frames_and_station_verified':True,'complete_approach_transitions_retreat_checked':True},
        'tool_tcp_mm_deg':[0,0,373,0,0,0],'base_xyyaw_mm_deg':[0,0,0],
        'tool_geometry_mm':{'shaft_diameter':20.,'head_diameter':50.,'total_length':373.},
        'expected_start_joint_deg':[0.]*7,'phases':[{'name':'test','waypoints_deg':[[1.]*7,[2.]*7]}]}

class ClientTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.path=Path(self.tmp.name)/'reviewed.json'
        self.sdk=FakeSDK();self.probes=[]
        self.cfg=HardwareConfig(poll_s=.001,point_timeout_s=.01,measured_base_xyyaw_mm_deg=[0,0,0])
    def tearDown(self):self.tmp.cleanup()
    def write(self,data=None):
        self.path.write_text(json.dumps(data or good_program()),encoding='utf-8')
        self.cfg.approved_program_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest()
    def client(self):
        return RealManClient(self.cfg,factory=lambda:(self.sdk,lambda **kw:kw),probe=lambda:self.probes.append('probe'))
    def test_state_is_read_only(self):
        with self.client() as c:self.assertEqual(c.snapshot()['power'],1)
        self.assertEqual(self.sdk.calls,['connect','disconnect'])
    def test_ik_is_read_only(self):
        with self.client() as c:self.assertEqual(c.inverse_kinematics([0.]*6),[1.]*7)
        self.assertNotIn('stop',self.sdk.calls)
        self.assertFalse(any(isinstance(v,tuple) for v in self.sdk.calls))
    def test_disabled_motion(self):
        self.write()
        with self.client() as c:
            with self.assertRaises(RobotError):c.execute_program(self.path,confirm_hardware=True)
        self.assertFalse(any(isinstance(v,tuple) for v in self.sdk.calls))
    def test_success_explicit_only(self):
        self.write();self.cfg.allow_motion=True
        with self.client() as c:c.execute_program(self.path,confirm_hardware=True)
        moves=[v for v in self.sdk.calls if isinstance(v,tuple)]
        self.assertEqual(len(moves),2);self.assertEqual(moves[0][2],(5,0,0,0))
    def test_requires_call_confirmation(self):
        self.write();self.cfg.allow_motion=True
        with self.client() as c:
            with self.assertRaises(RobotError):c.execute_program(self.path)
    def test_preview_rejected_offline(self):
        self.path.write_text(json.dumps({'simulation_only':True,'segments':[]}),encoding='utf-8')
        with self.assertRaises(RobotError):load_program(self.path)
        with patch('cleanbot_hardware.cli.RealManClient') as client:
            self.assertEqual(main(['precheck',str(self.path)]),2);client.assert_not_called()
    def test_missing_review(self):
        p=good_program();p['review']['collision_checked']=False;self.write(p)
        with self.assertRaises(RobotError):load_program(self.path)
    def test_raw_simulation_file_refused(self):
        self.write({'segments':[]})
        with self.assertRaises(RobotError):load_program(self.path)
    def test_model_mismatch_disconnects(self):
        self.sdk.model='RM65'
        with self.assertRaises(RobotError):self.client().connect()
        self.assertIn('disconnect',self.sdk.calls)
    def test_tcp_probe_fails_before_sdk(self):
        factory=lambda:self.fail('SDK must not be called')
        def fail_probe():raise OSError('no route')
        with self.assertRaises(OSError):RealManClient(self.cfg,factory=factory,probe=fail_probe).connect()
    def test_nonzero_frame_refused(self):
        self.sdk.tool[2]=.373
        with self.client() as c:
            with self.assertRaises(RobotError):c.inverse_kinematics([0.]*6)
    def test_digest_mismatch(self):
        self.write();self.cfg.approved_program_sha256='0'*64
        with self.client() as c:
            with self.assertRaises(RobotError):c.preflight(*load_program(self.path))
    def test_bad_start(self):
        self.write();self.sdk.q=[10.]*7
        with self.client() as c:
            with self.assertRaises(RobotError):c.preflight(*load_program(self.path))
    def test_other_trajectory_active(self):
        self.write();self.sdk.planning=1
        with self.client() as c:
            with self.assertRaises(RobotError):c.preflight(*load_program(self.path))
    def test_no_auto_power(self):
        self.write();self.sdk.power=0
        with self.client() as c:
            with self.assertRaises(RobotError):c.preflight(*load_program(self.path))
        self.assertFalse(any(isinstance(v,tuple) for v in self.sdk.calls))
    def test_alarm_blocks_motion(self):
        self.write();self.sdk.errors=['17']
        with self.client() as c:
            with self.assertRaises(RobotError):c.preflight(*load_program(self.path))
    def test_limits_and_joint_jump(self):
        with self.client() as c:
            with self.assertRaises(RobotError):c.validate_joints([99.]*7)
        p=good_program();p['phases'][0]['waypoints_deg']=[[4.]*7];self.write(p)
        with self.client() as c:
            with self.assertRaises(RobotError):c.preflight(*load_program(self.path))
    def test_timeout_stops_without_power_off(self):
        self.write();self.cfg.allow_motion=True;self.sdk.frozen=True
        with self.client() as c:
            with self.assertRaises(RobotError):c.execute_program(self.path,confirm_hardware=True)
        self.assertIn('stop',self.sdk.calls)
    def test_sdk_error_stops(self):
        self.write();self.cfg.allow_motion=True;self.sdk.move_error=1
        with self.client() as c:
            with self.assertRaises(RobotError):c.execute_program(self.path,confirm_hardware=True)
        self.assertIn('stop',self.sdk.calls)
    def test_nan_and_boolean_rejected(self):
        with self.client() as c:
            for v in [float('nan'),True]:
                with self.assertRaises(RobotError):c.validate_joints([v]*7)
    def test_measured_station_required(self):
        self.write();self.cfg.measured_base_xyyaw_mm_deg=None
        with self.client() as c:
            with self.assertRaises(RobotError):c.preflight(*load_program(self.path))
    def test_real_mode_required(self):
        self.write();self.sdk.mode=0
        with self.client() as c:
            with self.assertRaises(RobotError):c.preflight(*load_program(self.path))
    def test_measured_geometry_required(self):
        p=good_program();p['tool_geometry_mm']['shaft_diameter']=24.;self.write(p)
        with self.client() as c:
            with self.assertRaises(RobotError):c.preflight(*load_program(self.path))
    def test_missing_collision_result_is_not_pass(self):
        p=good_program();del p['environment_collision_free'];self.write(p)
        with self.assertRaises(RobotError):load_program(self.path)
    def test_preexisting_external_stop_never_moves(self):
        import threading
        self.write();self.cfg.allow_motion=True;cancel=threading.Event();cancel.set()
        with self.client() as c:
            with self.assertRaises(RobotError):c.execute_program(self.path,confirm_hardware=True,cancel_event=cancel)
        self.assertFalse(any(isinstance(v,tuple) for v in self.sdk.calls))
    def test_program_speed_cap_enforced(self):
        p=good_program();p['max_speed_percent']=1;self.write(p)
        with self.client() as c:
            with self.assertRaises(RobotError):c.preflight(*load_program(self.path))
            self.cfg.speed_percent=1;c.preflight(*load_program(self.path))
    def test_program_speed_cap_boolean_refused(self):
        p=good_program();p['max_speed_percent']=True;self.write(p)
        with self.assertRaises(RobotError):load_program(self.path)
    def test_air_run_requires_separate_profile_and_confirmation(self):
        p=good_program();p['schema']='cleanbot.hardware_air_run.v1'
        p['environment_profile']='empty_floor_air_run';p['not_for_contact_cleaning']=True;self.write(p)
        with self.client() as c:
            with self.assertRaises(RobotError):c.preflight(*load_program(self.path))
            self.cfg.environment_profile='empty_floor_air_run'
            with self.assertRaises(RobotError):c.preflight(*load_program(self.path))
            self.cfg.air_run_confirmed=True;c.preflight(*load_program(self.path))
    def test_air_file_missing_no_contact_declaration_refused(self):
        p=good_program();p['schema']='cleanbot.hardware_air_run.v1';self.write(p)
        with self.assertRaises(RobotError):load_program(self.path)
    def test_air_config_cannot_approve_toilet_program(self):
        self.write();self.cfg.environment_profile='empty_floor_air_run';self.cfg.air_run_confirmed=True
        with self.client() as c:
            with self.assertRaises(RobotError):c.preflight(*load_program(self.path))

if __name__=='__main__':unittest.main()
