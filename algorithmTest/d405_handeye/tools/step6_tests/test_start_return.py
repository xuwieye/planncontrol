"""Fake SDK only: recovery planning is not an implicit hardware motion bypass."""
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from cleanbot_hardware.client import HardwareConfig,RealManClient,RobotError,load_program
from cleanbot_hardware.gui_service import GuiService
from cleanbot_hardware.start_return import validate_return
from test_client import FakeSDK,good_program


class StartReturnTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.path=self.root/'air_run_45.json';self.return_path=self.root/'return_to_start.json'
        source=good_program();source.update(schema='cleanbot.hardware_air_run.v1',
            environment_profile='empty_floor_air_run',not_for_contact_cleaning=True,max_speed_percent=5)
        self.path.write_text(json.dumps(source),encoding='utf-8')
        self.sdk=FakeSDK();self.sdk.q=[1.]*7
        cfg=HardwareConfig(environment_profile='empty_floor_air_run',air_run_confirmed=True,
            measured_base_xyyaw_mm_deg=[0,0,0],poll_s=.0001,point_timeout_s=.02,
            start_tolerance_deg=.15,target_tolerance_deg=.05)
        factory=lambda c:RealManClient(c,factory=lambda:(self.sdk,None),probe=lambda:None)
        self.service=GuiService(cfg,client_factory=factory,start_planner=self.planner)
        self.service.import_program(self.path)
        self.service.configure(ip=cfg.ip,port=cfg.port,speed_percent=5,base_xyyaw_mm_deg=[0,0,0],air_run_confirmed=True)
        self.service.connect();self.mutate=lambda p:None;self.on_plan=lambda:None

    def tearDown(self):self.temp.cleanup()

    def planner(self,path,captured,cancel):
        source,digest=load_program(path);program=copy.deepcopy(source)
        program.update(movement_kind='move_to_reviewed_start',source_program_sha256=digest,
            expected_start_joint_deg=captured,max_speed_percent=1,
            phases=[{'name':'return','waypoints_deg':[captured,[.5]*7,[0.]*7]}],
            start_return_audit={'passed':True,'physical_motion_sent':False,'self_collision_checks':True,
                'floor_checks':True,'source_program_sha256':digest,'audit_step_deg':.15,
                'minimum_joint_margin_deg':20.,'minimum_tool_ground_clearance_mm':200.})
        self.mutate(program);self.return_path.write_text(json.dumps(program),encoding='utf-8')
        self.on_plan();return self.return_path

    def moves(self):return [v for v in self.sdk.calls if isinstance(v,tuple)]

    def run_return(self,**kwargs):
        return self.service.execute_start_return(operator_confirmed=True,controller_identity_confirmed=True,**kwargs)

    def test_planning_never_moves_or_approves_full_program(self):
        result=self.service.plan_start_return()
        self.assertFalse(result['moved']);self.assertEqual(self.moves(),[])
        self.assertIsNotNone(self.service.start_return);self.assertFalse(self.service.prechecked)
        self.assertFalse(self.service.client.config.allow_motion)

    def test_no_plan_no_motion(self):
        with self.assertRaises(RobotError):self.run_return()
        self.assertEqual(self.moves(),[])

    def test_operator_and_physical_identity_confirmations_required(self):
        self.service.plan_start_return()
        for kwargs in [{},{'operator_confirmed':True},{'controller_identity_confirmed':True}]:
            with self.assertRaises(RobotError):self.service.execute_start_return(**kwargs)
        self.assertEqual(self.moves(),[])

    def test_return_is_one_percent_then_stops_not_45(self):
        self.service.plan_start_return();result=self.run_return()
        self.assertTrue(result['at_reviewed_start']);self.assertFalse(result['full_trajectory_started'])
        self.assertEqual(len(self.moves()),3)
        self.assertTrue(all(call[2]==(1,0,0,0) for call in self.moves()))
        self.assertEqual(self.sdk.q,[0.]*7);self.assertFalse(self.service.prechecked)
        self.assertIsNone(self.service.start_return);self.assertFalse(self.service.client.config.allow_motion)
        self.assertEqual(self.service.client.config.speed_percent,5)
        self.service.precheck();self.assertTrue(self.service.prechecked)

    def test_stale_robot_pose_blocks(self):
        self.service.plan_start_return();self.sdk.q=[1.3]*7
        with self.assertRaises(RobotError):self.run_return()
        self.assertEqual(self.moves(),[]);self.assertFalse(self.service.client.config.allow_motion)

    def test_pose_change_during_planning_rejected(self):
        self.on_plan=lambda:setattr(self.sdk,'q',[2.]*7)
        with self.assertRaises(RobotError):self.service.plan_start_return()
        self.assertIsNone(self.service.start_return);self.assertFalse(self.service.busy)

    def test_wrong_feedback_blocks_before_planning(self):
        self.sdk.rm_get_joint_degree=lambda:(0,[20.]*7)
        with self.assertRaises(RobotError):self.service.plan_start_return()
        self.assertFalse(self.return_path.exists());self.assertEqual(self.moves(),[])

    def test_wrong_feedback_blocks_execution(self):
        self.service.plan_start_return();self.sdk.rm_get_joint_degree=lambda:(0,[20.]*7)
        with self.assertRaises(RobotError):self.run_return()
        self.assertEqual(self.moves(),[])

    def test_cancel_during_planning_cannot_reapprove(self):
        self.on_plan=self.service.stop
        with self.assertRaises(RobotError):self.service.plan_start_return()
        self.assertIsNone(self.service.start_return);self.assertEqual(self.moves(),[])

    def test_stop_invalidates_plan(self):
        self.service.plan_start_return();self.service.stop()
        with self.assertRaises(RobotError):self.run_return()
        self.assertEqual(self.moves(),[])

    def test_stop_race_before_first_move(self):
        self.service.plan_start_return();original=self.service.client.execute_program
        def raced(*args,**kwargs):self.service.stop();return original(*args,**kwargs)
        self.service.client.execute_program=raced
        with self.assertRaises(RobotError):self.run_return()
        self.assertEqual(self.moves(),[])

    def test_stop_during_initial_read_cannot_be_cleared_by_planning(self):
        original=self.service.client.verified_feedback
        def raced():
            result=original();self.service.stop();return result
        self.service.client.verified_feedback=raced
        with self.assertRaises(RobotError):self.service.plan_start_return()
        self.assertEqual(self.moves(),[]);self.assertFalse(self.return_path.exists())
        self.assertFalse(self.service.busy)

    def test_stop_during_execution_acceptance_is_not_lost(self):
        self.service.plan_start_return();original=self.service.client.verified_feedback
        def raced():
            result=original();self.service.stop();return result
        self.service.client.verified_feedback=raced
        with self.assertRaises(RobotError):self.run_return()
        self.assertEqual(self.moves(),[]);self.assertFalse(self.service.busy)

    def test_modified_source_blocks(self):
        self.service.plan_start_return();self.path.write_text(self.path.read_text()+' ')
        with self.assertRaises(RobotError):self.run_return()
        self.assertEqual(self.moves(),[])

    def test_modified_return_blocks(self):
        self.service.plan_start_return();self.return_path.write_text(self.return_path.read_text()+' ')
        with self.assertRaises(RobotError):self.run_return()
        self.assertEqual(self.moves(),[])

    def test_missing_collision_audit_blocks(self):
        self.mutate=lambda p:p.pop('start_return_audit')
        with self.assertRaises(RobotError):self.service.plan_start_return()
        self.assertEqual(self.moves(),[])

    def test_invalid_planner_outputs_refused(self):
        for change in [lambda p:p.update(max_speed_percent=5),
                       lambda p:p.update(source_program_sha256='0'*64),
                       lambda p:p['phases'][0].update(waypoints_deg=[[0.]*7]),
                       lambda p:p['start_return_audit'].update(minimum_joint_margin_deg=0),
                       lambda p:p['start_return_audit'].update(minimum_tool_ground_clearance_mm=float('nan'))]:
            self.mutate=change
            with self.assertRaises(RobotError):self.service.plan_start_return()
            self.assertIsNone(self.service.start_return)
        self.assertEqual(self.moves(),[])

    def test_no_direct_move_fallback_if_planner_unavailable(self):
        def fail(*args):raise RuntimeError('MoveIt unavailable')
        self.service.start_planner=fail
        with self.assertRaises(RuntimeError):self.service.plan_start_return()
        self.assertFalse(self.service.busy);self.assertFalse(self.service.client.config.allow_motion)
        self.assertEqual(self.moves(),[])

    def test_timeout_stops_return_and_invalidates(self):
        self.service.plan_start_return();self.sdk.frozen=True
        with self.assertRaises(RobotError):self.run_return()
        self.assertIn('stop',self.sdk.calls);self.assertIsNone(self.service.start_return)
        self.assertFalse(self.service.client.config.allow_motion)

    def test_reconfigure_invalidates_plan(self):
        self.service.plan_start_return()
        self.service.configure(ip='192.168.200.1',port=8080,speed_percent=1,base_xyyaw_mm_deg=[0,0,0],air_run_confirmed=True)
        self.assertIsNone(self.service.start_return)

    def test_unchanged_configuration_keeps_return_plan(self):
        self.service.plan_start_return();planned=self.service.start_return
        self.service.configure(ip='192.168.200.1',port=8080,speed_percent=5,base_xyyaw_mm_deg=[0,0,0],air_run_confirmed=True)
        self.assertIs(self.service.start_return,planned)
        self.assertFalse(self.service.client.config.allow_motion);self.assertEqual(self.moves(),[])

    def test_preserved_plan_still_rechecks_actual_joints(self):
        self.service.plan_start_return()
        self.service.configure(ip='192.168.200.1',port=8080,speed_percent=5,base_xyyaw_mm_deg=[0,0,0],air_run_confirmed=True)
        self.sdk.q=[2.]*7
        with self.assertRaises(RobotError):self.run_return()
        self.assertEqual(self.moves(),[])

    def test_full_run_requires_pendant_identity_too(self):
        self.sdk.q=[0.]*7;self.service.precheck()
        with self.assertRaises(RobotError):self.service.execute(operator_confirmed=True)
        self.assertEqual(self.moves(),[])


if __name__=='__main__':unittest.main()
