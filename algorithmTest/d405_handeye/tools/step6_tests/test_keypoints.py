"""Sparse profile and all46 SDK calls are verified with a FAKE controller."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from cleanbot_hardware.client import HardwareConfig,RealManClient,RobotError,load_program
from test_client import FakeSDK,good_program

ROOT=Path(__file__).resolve().parents[2]


class KeypointFake(FakeSDK):
    def rm_get_joint_min_pos(self):return 0,[-173,-35,-173,-130,-173,-55,-35]
    def rm_get_joint_max_pos(self):return 0,[173,178,173,15,173,55,109]
    def rm_get_joint_max_speed(self):return 0,[180,180,225,225,225,225,225]
    def rm_get_joint_max_acc(self):return 0,[600]*7


class KeypointTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        source=ROOT/'motion_data'
        self.path=self.root/'air_run_45_keypoints.json'
        shutil.copy2(source/self.path.name,self.path)
        shutil.copytree(source/'keypoint45_review',self.root/'keypoint45_review')
        self.program,self.digest=load_program(self.path)
        self.sdk=KeypointFake();self.sdk.q=self.program['expected_start_joint_deg'].copy()
        self.cfg=HardwareConfig(environment_profile='empty_floor_air_run',air_run_confirmed=True,
            measured_base_xyyaw_mm_deg=[-625,300,0],approved_program_sha256=self.digest,
            speed_percent=1,allow_motion=True,start_tolerance_deg=.15,target_tolerance_deg=.05,
            poll_s=.0001,point_timeout_s=.1)
    def tearDown(self):self.temp.cleanup()
    def client(self):return RealManClient(self.cfg,factory=lambda:(self.sdk,None),probe=lambda:None)
    def write(self):self.path.write_text(json.dumps(self.program))
    def test46_commands_keep45_mappings(self):
        rows=[q for p in self.program['phases'] for q in p['waypoints_deg']]
        self.assertEqual(len(rows),46);self.assertEqual(len(self.program['original_targets']),45)
        self.assertGreater(max(abs(a-b) for a,b in zip(rows[0],self.sdk.q)),5)
    def test_fake_full_run46_not2370(self):
        feedback=[]
        with self.client() as client:
            client.motion_feedback=feedback.append
            client.execute_program(self.path,confirm_hardware=True)
        moves=[v for v in self.sdk.calls if isinstance(v,tuple)]
        self.assertEqual(len(moves),46);self.assertTrue(all(v[2]==(1,0,0,0) for v in moves))
        self.assertEqual(self.sdk.q,self.program['expected_start_joint_deg']);self.assertTrue(feedback)
    def test_changed_endpoint_or_profile_refused(self):
        for change in [lambda p:p['phases'][0]['waypoints_deg'][0].__setitem__(0,1),
                       lambda p:p.update(execution_profile='unknown'),
                       lambda p:p.update(max_speed_percent=10)]:
            self.program,_=load_program(self.path);change(self.program);self.write()
            with self.assertRaises(RobotError):load_program(self.path)
            shutil.copy2(ROOT/'motion_data/air_run_45_keypoints.json',self.path)
    def test_missing_or_modified_proof_refused(self):
        proof=self.root/'keypoint45_review/sdk.json';proof.write_text('{}')
        with self.assertRaises(RobotError):load_program(self.path)
    def test_original_mapping_cannot_change(self):
        self.program['original_targets'][0]['command_index']=2;self.write()
        with self.assertRaises(RobotError):load_program(self.path)
    def test_start_drift_stops_before_next_command(self):
        def drift(phase,index,state):
            if index==0:self.sdk.q[0]+=.3
        with self.client() as client:
            with self.assertRaises(RobotError):client.execute_program(self.path,confirm_hardware=True,on_point=drift)
        moves=[v for v in self.sdk.calls if isinstance(v,tuple)]
        self.assertEqual(len(moves),1);self.assertIn('stop',self.sdk.calls)
    def test_missing_speed_readback_blocks_before_motion(self):
        self.sdk.rm_get_joint_max_speed=None
        with self.client() as client:
            with self.assertRaises(RobotError):client.execute_program(self.path,confirm_hardware=True)
        self.assertFalse(any(isinstance(v,tuple) for v in self.sdk.calls))
    def test_stop_at_endpoint_never_submits_later_targets(self):
        with self.client() as client:
            def stop(phase,index,state):client.stop()
            with self.assertRaises(RobotError):client.execute_program(self.path,confirm_hardware=True,on_point=stop)
        self.assertEqual(len([v for v in self.sdk.calls if isinstance(v,tuple)]),1)
    def test_thinned_or_claim_only_audit_refused(self):
        proof=self.root/'keypoint45_review/sdk.json'
        sdk=json.loads(proof.read_bytes());sdk['checked_states']=1;proof.write_text(json.dumps(sdk))
        review=self.root/'keypoint45_review/review.json';receipt=json.loads(review.read_bytes())
        receipt['sdk']['sha256']=hashlib.sha256(proof.read_bytes()).hexdigest();review.write_text(json.dumps(receipt))
        self.program['keypoint_review']['sha256']=hashlib.sha256(review.read_bytes()).hexdigest();self.write()
        with self.assertRaises(RobotError):load_program(self.path)
    def test_speed30_still_refused(self):
        self.cfg.speed_percent=30
        with self.client() as client:
            with self.assertRaises(RobotError):client.execute_program(self.path,confirm_hardware=True)
        self.assertFalse(any(isinstance(v,tuple) for v in self.sdk.calls))
    def test_no_original_guard_bypass_for_legacy_program(self):
        p=good_program();p['phases'][0]['waypoints_deg']=[[10.]*7]
        path=self.root/'legacy.json';path.write_text(json.dumps(p));_,sha=load_program(path)
        cfg=replace(self.cfg,environment_profile='scanned_environment',measured_base_xyyaw_mm_deg=[0,0,0],approved_program_sha256=sha)
        self.sdk.q=[0]*7
        # Generic FakeSDK limits, not this physical model's narrower joints.
        fake=FakeSDK();client=RealManClient(cfg,factory=lambda:(fake,None),probe=lambda:None)
        with client:
            with self.assertRaises(RobotError):client.execute_program(path,confirm_hardware=True)
        self.assertFalse(any(isinstance(v,tuple) for v in fake.calls))


if __name__=='__main__':unittest.main()
