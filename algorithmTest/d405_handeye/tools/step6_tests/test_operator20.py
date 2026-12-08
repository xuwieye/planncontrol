"""Operator-selected20% is real SDK-argument wiring, not claimed certification."""
from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from cleanbot_hardware.client import HardwareConfig,RealManClient,RobotError,load_program
from test_keypoints import KeypointFake,ROOT


class Operator20Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        for name in ['air_run_45_keypoints.json','air_run_45_keypoints_operator20.json']:
            shutil.copy2(ROOT/'motion_data'/name,self.root/name)
        shutil.copytree(ROOT/'motion_data/keypoint45_review',self.root/'keypoint45_review')
        self.path=self.root/'air_run_45_keypoints_operator20.json'
        self.program,self.digest=load_program(self.path)
        self.sdk=KeypointFake();self.sdk.q=self.program['expected_start_joint_deg'].copy()
        self.cfg=HardwareConfig(environment_profile='empty_floor_air_run',air_run_confirmed=True,
            speed_percent=20,allow_motion=True,approved_program_sha256=self.digest,
            measured_base_xyyaw_mm_deg=[-625,300,0],poll_s=.0001,point_timeout_s=.1)
    def tearDown(self):self.temp.cleanup()
    def client(self):return RealManClient(self.cfg,factory=lambda:(self.sdk,None),probe=lambda:None)
    def test_no_opt_in_no20_movement(self):
        with self.client() as c:
            with self.assertRaises(RobotError):c.execute_program(self.path,confirm_hardware=True)
        self.assertFalse(any(isinstance(v,tuple) for v in self.sdk.calls))
    def test_fake_sdk_receives20_for_all46_targets(self):
        self.cfg.operator_airrun_speed_enabled=True
        with self.client() as c:c.execute_program(self.path,confirm_hardware=True)
        calls=[v for v in self.sdk.calls if isinstance(v,tuple)]
        self.assertEqual(len(calls),46);self.assertTrue(all(v[2]==(20,0,0,0) for v in calls))
        self.assertFalse(self.program['operator_speed_policy']['dynamics_validated'])
        self.assertEqual(self.program['operator_speed_policy']['payload_status'],'unknown_not_assumed_zero')
    def test_no30_cap_or_payload_approval_forgery(self):
        for key,value in [('maximum_command_percent',30),('dynamics_validated',True),
                          ('payload_status','zero'),('controller_payload_write_allowed',True)]:
            original=self.path.read_text();p=json.loads(original);p['operator_speed_policy'][key]=value
            self.path.write_text(json.dumps(p))
            with self.assertRaises(RobotError):load_program(self.path)
            self.path.write_text(original)
    def test_old5_source_unchanged_required(self):
        (self.root/'air_run_45_keypoints.json').write_text('{}')
        with self.assertRaises(RobotError):load_program(self.path)
    def test_cli_config_cannot_raise_original5_profile(self):
        path=self.root/'air_run_45_keypoints.json';_,sha=load_program(path)
        self.cfg.approved_program_sha256=sha;self.cfg.operator_airrun_speed_enabled=True
        with self.client() as c:
            with self.assertRaises(RobotError):c.execute_program(path,confirm_hardware=True)
        self.assertFalse(any(isinstance(v,tuple) for v in self.sdk.calls))
    def test_opt_in_is_not_motion_or_identity_authorization(self):
        self.cfg.operator_airrun_speed_enabled=True;self.cfg.allow_motion=False
        with self.client() as c:
            with self.assertRaises(RobotError):c.execute_program(self.path,confirm_hardware=True)
        self.assertFalse(any(isinstance(v,tuple) for v in self.sdk.calls))
    def test_state_and_limits_reads_do_not_call_setters(self):
        self.cfg.operator_airrun_speed_enabled=True
        with self.client() as c:
            c.snapshot();c.preflight(self.program,self.digest)
        self.assertEqual(self.sdk.calls,['connect','disconnect'])
    def test_null_policy_does_not_skip_normal_speed_review(self):
        from test_client import good_program
        p=good_program();p.update(max_speed_percent=20,operator_speed_policy=None)
        path=self.root/'normal.json';path.write_text(json.dumps(p))
        with self.assertRaises(RobotError):load_program(path)
    def test_gui_session_mode_never_restored_from_config(self):
        from cleanbot_hardware.board_service import BoardService
        self.cfg.operator_airrun_speed_enabled=True
        service=BoardService(self.cfg,self.root,lambda:'')
        self.assertFalse(service.config.operator_airrun_speed_enabled)
        self.assertIsNone(service.client)


if __name__=='__main__':unittest.main()
