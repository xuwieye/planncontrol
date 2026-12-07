"""Mock-SDK coverage of restriction preflight and feedback-sampled software stop."""
import copy
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from cleanbot_hardware.client import RealManClient,HardwareConfig,RobotError
from cleanbot_hardware.runtime_entry import audit_entry
from cleanbot_hardware.restriction_points import RestrictionCollisionError
from test_api_speed_and_trace import SDK


class Model:
    def __init__(self,*args):
        self.inputs=args;self.samples=[];self.reject=None;self.on_sample=None
    def check_state(self,q):
        q=np.asarray(q,float).tolist();self.samples.append(q)
        if self.on_sample:self.on_sample(q)
        if self.reject and self.reject(q):
            raise RestrictionCollisionError({'point_id':'blocked-1','label':'禁止区域',
                'link':'Link4','distance_mm':0.,'radius_mm':10.,'clearance_mm':2.,'gap_mm':-12.})
        return {'checked':True,'enabled_point_count':1,'minimum_clearance_mm':123.}


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.path=self.root/'joint_program.json';(self.root/'models').mkdir()
        self.restrictions={'schema':'cleanbot.restriction_points.v1','frame':'current_robot_base',
            'units':'mm','enabled':True,'clearance_mm':2.,'points':[{
                'id':'blocked-1','label':'禁止区域','center_mm':[500,0,0],'radius_mm':10.,'enabled':True}]}
        self.program={'schema':'cleanbot.editor_joint_program.v1','purpose':'hardware_motion',
            'execution_profile':'editor_checked_movej_stop.v1','model':'RXR75II',
            'environment_profile':'operator_verified_site','restriction_config':self.restrictions,
            'expected_start_joint_deg':[0.]*7,'tool_tcp_mm_deg':[0,0,373,0,0,0],
            'tool_geometry_mm':{'shaft_diameter':20.,'head_diameter':50.,'total_length':373.},
            'base_xyyaw_mm_deg':[0,0,0],'base_installation_pose_mm_deg':[0,0,900,0,0,0],
            'phases':[{'name':'segment_1','waypoints_deg':[[0.]*7,[.6]+[0.]*6]},
                      {'name':'segment_2','waypoints_deg':[[1.2]+[0.]*6]}]}
        self.path.write_text(json.dumps(self.program),encoding='utf-8')
        self.sha=hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.sdk=SDK();self.sdk.rm_get_joint_degree=lambda:(0,self.sdk.q.copy())
        self.sdk.rm_get_joint_max_speed=lambda:(0,[100.]*7)
        self.sdk.rm_get_joint_max_acc=lambda:(0,[100.]*7)
        self.client=RealManClient(HardwareConfig(allow_motion=True,approved_program_sha256=self.sha,
            environment_profile='operator_verified_site',speed_percent=30,poll_s=.001))
        self.client.arm=self.sdk
        self.audit_model=Model();self.monitor=Model()
        self.settings={'tool_geometry_mm':self.program['tool_geometry_mm'],
            'tool_tcp_mm_deg':self.program['tool_tcp_mm_deg']}

    def tearDown(self):self.temp.cleanup()

    def loader(self,path):
        raw=Path(path).read_bytes();return json.loads(raw),hashlib.sha256(raw).hexdigest()

    def patches(self):
        stack=ExitStack()
        stack.enter_context(patch('cleanbot_hardware.client.load_program',side_effect=self.loader))
        stack.enter_context(patch('cleanbot_hardware.restriction_runtime.load_program',side_effect=self.loader))
        stack.enter_context(patch('cleanbot_hardware.restriction_runtime.validate',return_value={
            'model_sha256':{},'settings':self.settings}))
        stack.enter_context(patch('cleanbot_hardware.restriction_runtime.RestrictionModel',return_value=self.audit_model))
        stack.enter_context(patch('cleanbot_hardware.restriction_points.RestrictionModel',return_value=self.monitor))
        return stack

    def test_current_near_seed_collision_rejected_with_zero_movej(self):
        self.sdk.q=[.1]+[0.]*6
        self.audit_model.reject=lambda q:abs(q[0]-.1)<1e-9
        with self.patches(),self.assertRaisesRegex(RobotError,'actual_current.*blocked-1'):
            self.client.execute_program(self.path,confirm_hardware=True)
        self.assertFalse(self.sdk.calls)
        self.assertFalse(self.client.last_restriction_audit['passed'])
        self.assertIsNone(self.client._feedback_restriction_model)
        self.assertFalse(self.monitor.samples)

    def test_later_segment_collision_fails_before_any_movej(self):
        self.audit_model.reject=lambda q:.8<q[0]<1.
        with self.patches(),self.assertRaisesRegex(RobotError,'segment_2.*blocked-1'):
            self.client.execute_program(self.path,confirm_hardware=True)
        self.assertFalse(self.sdk.calls)
        self.assertIsNone(self.client._feedback_restriction_model)

    def test_preflight_returns_complete_audit_even_exact_seed(self):
        with self.patches():
            result=self.client.preflight(self.program,self.sha,program_path=self.path)
        self.assertTrue(result['restriction_audit']['passed'])
        self.assertEqual(result['restriction_audit']['checked_edges'],3)
        self.assertEqual(self.client.last_restriction_audit,result['restriction_audit'])
        self.assertFalse(self.sdk.calls)
        self.assertTrue(any(q[0]>.8 for q in self.audit_model.samples))

    def test_feedback_collision_stops_and_does_not_continue_then_clears_checker(self):
        original=self.sdk.rm_movej
        def diverged_feedback(q,v,*args):
            result=original(q,v,*args);self.sdk.q=[10.]+[0.]*6;return result
        self.sdk.rm_movej=diverged_feedback
        self.monitor.reject=lambda q:q[0]==10.
        with self.patches(),self.assertRaisesRegex(RobotError,'实际反馈.*反馈采样软停止'):
            self.client.execute_program(self.path,confirm_hardware=True)
        moves=[call for call in self.sdk.calls if call[0]!='stop']
        self.assertEqual(len(moves),1)
        self.assertEqual(moves[0][0],self.program['phases'][0]['waypoints_deg'][0])
        self.assertEqual(moves[0][1],30)
        self.assertEqual(self.sdk.calls[-1],('stop',))
        self.assertIsNone(self.client._feedback_restriction_model)
        self.assertFalse(self.client.last_restriction_feedback['passed'])
        self.assertEqual(self.client.last_restriction_feedback['detail']['point_id'],'blocked-1')
        # The discarded task checker must not contaminate read-only queries.
        count=len(self.monitor.samples)
        self.client.healthy_powered()
        self.assertEqual(len(self.monitor.samples),count)
        self.assertFalse(self.client.motion_lock.locked())

    def test_success_sends_original_targets_and_unchanged_selected_speed(self):
        before=copy.deepcopy(self.program)
        with self.patches():self.client.execute_program(self.path,confirm_hardware=True)
        self.assertEqual([c[0] for c in self.sdk.calls],
            [q for p in self.program['phases'] for q in p['waypoints_deg']])
        self.assertTrue(all(c[1]==30 for c in self.sdk.calls))
        self.assertEqual(self.program,before)
        self.assertIsNone(self.client._feedback_restriction_model)
        self.assertTrue(self.client.last_restriction_feedback['passed'])

    def test_cancel_during_full_audit_sends_no_movej(self):
        event=threading.Event();self.audit_model.on_sample=lambda q:event.set()
        with self.patches(),self.assertRaisesRegex(RobotError,'停止'):
            self.client.execute_program(self.path,confirm_hardware=True,cancel_event=event)
        self.assertFalse(self.sdk.calls)
        self.assertFalse(self.client.motion_lock.locked())
        self.assertIsNone(self.client._feedback_restriction_model)

    def test_actual_joints_drift_during_full_audit_invalidates_result(self):
        self.audit_model.on_sample=lambda q:self.sdk.q.__setitem__(0,2.)
        with self.patches(),self.assertRaisesRegex(RobotError,'实际关节发生变化'):
            self.client.execute_program(self.path,confirm_hardware=True)
        self.assertFalse(self.sdk.calls)

    def test_stop_during_execution_preflight_cancels_without_sdk_movement(self):
        # A software stop request is observed even when no external Event exists.
        self.audit_model.on_sample=lambda q:self.client.cancelled.set()
        with self.patches(),self.assertRaisesRegex(RobotError,'停止'):
            self.client.execute_program(self.path,confirm_hardware=True)
        self.assertFalse(self.sdk.calls)

    def test_active_restrictions_require_program_file(self):
        with self.assertRaisesRegex(RobotError,'完整绑定'):
            self.client.preflight(self.program,self.sha)
        self.assertFalse(self.sdk.calls)

    def test_feedback_checker_unchecked_result_triggers_stop(self):
        calls=[0]
        def check(q):
            calls[0]+=1
            return {'checked':calls[0]==1,'enabled_point_count':1}
        self.monitor.check_state=check
        with self.patches(),self.assertRaisesRegex(RobotError,'未确认已检查'):
            self.client.execute_program(self.path,confirm_hardware=True)
        self.assertEqual(self.sdk.calls[-1],('stop',))
        self.assertEqual(len(self.sdk.calls),2)

    def test_runtime_entry_active_only_passes_new_backend_keyword(self):
        from cleanbot_hardware.program_snapshot import ValidatedEditorBundle,_json_digest
        report={'settings':self.settings,'limitations':[]};options=[]
        class Backend:
            checked=1
            def check_edge(self,a,b):pass
        def factory(root,settings,cancel,**kwargs):options.append(kwargs);return Backend()
        def snapshot(*args,**kwargs):
            # This test isolates backend keyword forwarding, not bundle loading.
            # Real evidence/dependency mutation coverage is in snapshot integration.
            return ValidatedEditorBundle(copy.deepcopy(self.program),self.sha,copy.deepcopy(report),
                self.path.resolve(),(),_json_digest(self.program,None),_json_digest(report,None))
        with patch.object(ValidatedEditorBundle,'load',side_effect=snapshot):
            result=audit_entry(self.program,self.path,self.sha,[.3]+[0.]*6,backend_factory=factory)
        self.assertEqual(options[0]['restriction_config'],self.restrictions)
        self.assertTrue(options[0]['check_ground'])
        self.assertIn('bound_restriction_spheres',result['checks'])
        self.program['restriction_config']['enabled']=False
        self.path.write_text(json.dumps(self.program),encoding='utf-8')
        self.sha=hashlib.sha256(self.path.read_bytes()).hexdigest()
        with patch.object(ValidatedEditorBundle,'load',side_effect=snapshot):
            result=audit_entry(self.program,self.path,self.sha,[.3]+[0.]*6,backend_factory=factory)
        self.assertNotIn('restriction_config',options[-1])
        self.assertNotIn('bound_restriction_spheres',result['checks'])


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
