"""Synthetic checked reports/mock SDK only. Never connects to physical equipment."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
MODELS=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'models'/'rm75'
from cleanbot_hardware.editor_program import export,validate,model_hashes,digest
from cleanbot_hardware.client import RealManClient,HardwareConfig,RobotError,load_program
from cleanbot_hardware.board_service import BoardService
from cleanbot_hardware import board_settings
from cleanbot_hardware.offline_kinematics import Arm
from calib import trajectory_document as td,ik_constraints as bounds
from test_api_speed_and_trace import SDK


def fixture(root):
    data=root/'data';data.mkdir()
    for name in ('physical_model.urdf','model_bounds.json'):shutil.copy2(MODELS/name,data/name)
    arm=Arm(data/'physical_model.urdf');seed=[14.133,86.528,-105.692,-88.331,92.416,-12.851,87.489]
    qs=[seed,[seed[0]+.1,*seed[1:]]];matrices=[arm.fk(np.deg2rad(q)) for q in qs]
    payload={'target_frame':'zero_tool_flange','base_frame':'current_robot_base','tcp_compensation_applied':True,
        'settings':{'tcp_pose':[0,0,.373,0,0,0]},'base_position_compensation':{'T_capture_base_from_current_base':np.eye(4).tolist()},
        'segments':[{'segment':0,'poses':[{'T_base_from_flange':m.tolist()} for m in matrices]}]}
    source=td.save_geometry(td.from_flange_payload(payload),root/'nominal_geometry.json')
    doc=td.load_geometry_document(source);spec,_=bounds.spec_for(doc)
    rows=[dict(segment=0,index=i,ik_ok=True,point_checked=True,edge_checked=True,joint_deg=q,
        nominal_T_base_from_flange=m.tolist(),selected_T_base_from_flange=m.tolist(),
        offset_xyz_mm_rpy_deg=[0]*6) for i,(m,q) in enumerate(zip(matrices,qs))]
    settings=copy.deepcopy(board_settings.DEFAULTS)
    report={'schema':'cleanbot.authored_geometry_ik_audit.v2','source':str(source),'source_sha256':digest(source),
        'controller_connected':False,'physical_motion_sent':False,'geometric_checks_passed':True,'hardware_authorized':False,
        'audit_step_deg':.15,'settings':settings,'model_sha256':model_hashes(data),'rows':rows,'points':2,'ik_points':2,
        'seed_joint_deg':seed,'constraints':spec,'failures':[],'limitations':['SYNTHETIC UNIT FIXTURE, NOT A REAL REVIEW']}
    from calib.geometry_ik_audit import audit_scope
    report['check_scope']=audit_scope({'check_ground':True})
    path=root/'ik_report.json';path.write_text(json.dumps(report),encoding='utf-8')
    return data,path,report


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.data,self.report_path,self.report=fixture(self.root)
    def tearDown(self):self.temp.cleanup()
    def change_report(self):self.report_path.write_text(json.dumps(self.report),encoding='utf-8')
    def bundle(self):return export(self.report_path,self.data)
    def test_portable_no_transform_no_auto_authorization(self):
        path=self.bundle();p,sha=load_program(path)
        self.assertEqual(p['phases'][0]['waypoints_deg'],[r['joint_deg'] for r in self.report['rows']])
        self.assertFalse(p['hardware_authorized']);self.assertNotIn('environment_collision_free',p)
        moved=self.root/'moved';shutil.copytree(path.parent,moved)
        other,_=load_program(moved/path.name);self.assertEqual(other,p)
    def test_reject_partial_ik_or_geometry_failure(self):
        for key in ('ik_ok','point_checked','edge_checked'):
            with self.subTest(key=key):
                self.report['rows'][0][key]=False;self.change_report()
                with self.assertRaises(ValueError):self.bundle()
                self.report['rows'][0][key]=True
        self.report.update(ik_points=1,geometric_checks_passed=False,failures=[{'reason':'failed'}]);self.change_report()
        with self.assertRaisesRegex(ValueError,'检查未通过'):self.bundle()
    def test_reject_old_unbound_report(self):
        self.report.pop('model_sha256');self.change_report()
        with self.assertRaisesRegex(ValueError,'模型'):self.bundle()
    def test_kinematics_only_cannot_grant_hardware_handoff(self):
        from calib.geometry_ik_audit import audit_scope
        self.report['check_scope']=audit_scope({'check_ground':False});self.change_report()
        with self.assertRaisesRegex(ValueError,'解空间分析'):self.bundle()
    def test_reject_evidence_model_or_source_mutation(self):
        path=self.bundle()
        for name in ('nominal_geometry.json','ik_report.json','models/physical_model.urdf','models/model_bounds.json'):
            file=path.parent/name;raw=file.read_bytes();file.write_bytes(raw+b' ')
            with self.subTest(name=name),self.assertRaises(RobotError):load_program(path)
            file.write_bytes(raw)
    def test_reject_target_start_or_geometry_mutation(self):
        path=self.bundle();original=json.loads(path.read_text(encoding='utf-8'))
        for field in ('target','start','TCP','mount'):
            p=copy.deepcopy(original)
            if field=='target':p['phases'][0]['waypoints_deg'][0][0]+=.1
            if field=='start':p['expected_start_joint_deg'][0]+=.1
            if field=='TCP':p['tool_tcp_mm_deg'][2]=400
            if field=='mount':p['base_installation_pose_mm_deg'][2]=0
            path.write_text(json.dumps(p),encoding='utf-8')
            with self.subTest(field=field),self.assertRaises(RobotError):load_program(path)
    def test_seventh_adopts_source_not_duplicate_geometry(self):
        path=self.bundle();service=BoardService(HardwareConfig(),self.data,lambda:'')
        values=copy.deepcopy(board_settings.DEFAULTS);values['base_installation_pose_mm_deg']=[0]*6;values['tool_tcp_mm_deg'][2]=400
        service.apply_settings(values);service.import_program(path);service._geometry_matches()
        self.assertEqual(service.settings['base_installation_pose_mm_deg'],self.report['settings']['base_installation_pose_mm_deg'])
        self.assertEqual(service.config.expected_tcp_mm_deg,[0,0,373,0,0,0])
        self.assertIsNone(service.client)
    def client(self,path,speed):
        p,sha=load_program(path);cfg=HardwareConfig(approved_program_sha256=sha,allow_motion=True,speed_percent=speed,poll_s=.001,
            environment_profile='operator_verified_site')
        sdk=SDK();sdk.q=p['expected_start_joint_deg'].copy()
        sdk.rm_get_joint_degree=lambda:(0,sdk.q.copy())
        sdk.rm_get_joint_max_speed=lambda:(0,[100]*7);sdk.rm_get_joint_max_acc=lambda:(0,[100]*7)
        def forbidden():raise AssertionError('Joint target execution must not require or rewrite work/TCP frames')
        sdk.rm_get_current_tool_frame=sdk.rm_get_current_work_frame=forbidden
        client=RealManClient(cfg);client.arm=sdk
        return p,sha,client,sdk
    def test_exact_joint_targets_and_speed_with_mock_sdk(self):
        path=self.bundle()
        for speed in (1,30,100):
            p,sha,client,sdk=self.client(path,speed);client.execute_program(path,confirm_hardware=True)
            self.assertEqual([x[0] for x in sdk.calls],p['phases'][0]['waypoints_deg'])
            self.assertTrue(all(x[1]==speed for x in sdk.calls))
    def test_real_start_power_alarm_limits_authorization_remain(self):
        path=self.bundle();p,sha,client,sdk=self.client(path,30)
        client.config=replace(client.config,allow_motion=False)
        with self.assertRaisesRegex(RobotError,'disabled'):client.execute_program(path,confirm_hardware=True)
        sdk.q[0]+=5
        with self.assertRaisesRegex(RobotError,'起点'):client.preflight(p,sha)
        sdk.q=p['expected_start_joint_deg'].copy();sdk.rm_get_arm_power_state=lambda:(0,0)
        with self.assertRaisesRegex(RobotError,'powered'):client.preflight(p,sha)
        sdk.rm_get_arm_power_state=lambda:(0,1);sdk.rm_get_current_arm_state=lambda:(0,{'joint':sdk.q,'err':{'err':[123]}})
        with self.assertRaisesRegex(RobotError,'alarm'):client.preflight(p,sha)
        sdk.rm_get_current_arm_state=lambda:(0,{'joint':sdk.q,'err':{'err':[]}})
        sdk.rm_get_joint_degree=lambda:(0,[q+1 for q in sdk.q])
        with self.assertRaisesRegex(RobotError,'disagrees'):client.preflight(p,sha)
        sdk.rm_get_joint_degree=lambda:(0,sdk.q.copy());sdk.rm_get_joint_min_pos=lambda:(0,[15]*7)
        with self.assertRaisesRegex(RobotError,'limit'):client.preflight(p,sha)
        self.assertFalse(sdk.calls)


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
