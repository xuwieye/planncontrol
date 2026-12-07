"""Frame math and configuration-driven authoring, all offline."""
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from cleanbot_hardware import board_settings,configured_trajectory as ct
from cleanbot_hardware.board_service import BoardService
from cleanbot_hardware.board_plan import GroundModel
from cleanbot_hardware.client import HardwareConfig,RobotError,load_program

DATA=Path(__file__).resolve().parents[2]/'motion_data'


class ConfiguredTrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.values=copy.deepcopy(board_settings.DEFAULTS)
        self.values.update(measured_base_xyyaw_mm_deg=[-625,300,-90],
            base_installation_pose_mm_deg=[0,0,900,0,0,-90])
        self.source,_=ct.source(DATA)

    def test_inverse_signed_coordinates(self):
        target=ct.compensate(self.source,self.values)['targets'][0]
        capture=np.array(self.source['targets'][0]['T_capture_base_from_tool'])
        np.testing.assert_allclose(target['tcp_base_m'],[.3-capture[1,3],.625+capture[0,3],capture[2,3]],atol=1e-12)

    def test_displacement_change_immediately_changes_poses(self):
        before=ct.compensate(self.source,self.values)
        self.values['measured_base_xyyaw_mm_deg'][0]+=10
        after=ct.compensate(self.source,self.values)
        np.testing.assert_allclose(np.array([p['tcp_base_m'] for p in after['targets']])-
            np.array([p['tcp_base_m'] for p in before['targets']]),np.tile([0,-.01,0],(45,1)),atol=1e-12)

    def test_tcp_once_and_no_accumulation(self):
        before=ct.compensate(self.source,self.values)
        self.values['tool_tcp_mm_deg'][2]=250
        result=ct.compensate(self.source,self.values)
        tcp=ct.matrix(self.values['tool_tcp_mm_deg'])
        for old,new in zip(before['targets'],result['targets']):
            np.testing.assert_allclose(new['T_base_from_tool'],old['T_base_from_tool'],atol=1e-12)
            np.testing.assert_allclose(np.array(new['T_base_from_flange'])@tcp,new['T_base_from_tool'],atol=1e-12)
        self.values['tool_tcp_mm_deg'][2]=373
        self.assertEqual(before,ct.compensate(self.source,self.values))

    def test_installation_is_not_double_applied_to_base_targets(self):
        before=ct.compensate(self.source,self.values)
        self.values['base_installation_pose_mm_deg']=[250,100,1200,0,0,-45]
        after=ct.compensate(self.source,self.values)
        self.assertEqual(before['targets'],after['targets'])
        self.assertNotEqual(before['T_world_from_base'],after['T_world_from_base'])

    def test_configuration_key_ignores_speed_but_not_geometry(self):
        old=ct.config_key(self.values)
        self.values['program_speed_percent']=20
        self.assertEqual(old,ct.config_key(self.values))
        self.values['measured_base_xyyaw_mm_deg'][2]=-89
        self.assertNotEqual(old,ct.config_key(self.values))

    def test_rigid_matrix_validation(self):
        for bad in [np.zeros((4,4)),np.full((4,4),float('nan')),np.diag([1,1,-1,1])]:
            with self.assertRaises(RobotError):ct.rigid(bad)

    def test_new_profile_matches_actual_configuration_and_contacts(self):
        for mode in [False,True]:
            path=ct.matching_program(DATA,self.values,mode)
            self.assertIsNotNone(path);program,_=load_program(path)
            self.assertEqual(program['base_xyyaw_mm_deg'],[-625,300,-90])
            self.assertEqual(program['base_installation_pose_mm_deg'],[0,0,900,0,0,-90])
            self.assertEqual(program.get('operator_speed_policy') is not None,mode)
            preview=ct.compensate(self.source,self.values)
            np.testing.assert_allclose([p['tcp_base_m'] for p in preview['targets']],
                [p['tcp_base_m'] for p in program['original_targets']],atol=1e-10)

    def test_new_configuration_does_not_reuse_old_proof(self):
        self.values['measured_base_xyyaw_mm_deg'][2]=-89
        self.assertIsNone(ct.matching_program(DATA,self.values))

    def test_export_cannot_be_imported_as_hardware(self):
        with tempfile.TemporaryDirectory() as temp:
            path=ct.export(temp,ct.compensate(self.source,self.values))
            with self.assertRaises(RobotError):load_program(path)

    def test_source_digest_tamper_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for name in ['authoring_manifest.json','capture_targets.json']:shutil.copy2(DATA/name,root/name)
            (root/'capture_targets.json').write_text('{}')
            with self.assertRaises(RobotError):ct.source(root)

    def test_mounted_model_rotates_world_fk_not_sdk_base_fk(self):
        q=[14.133,86.528,-105.692,-88.331,92.416,-12.851,87.489]
        old=GroundModel(DATA/'model_bounds.json',[0,0,900,0,0,0])
        new=GroundModel(DATA/'model_bounds.json',[0,0,900,0,0,-90])
        a=old.transforms(q)['right_tool0'];b=new.transforms(q)['right_tool0']
        np.testing.assert_allclose(np.linalg.inv(old.world_from_base)@a,np.linalg.inv(new.world_from_base)@b,atol=1e-12)
        self.assertAlmostEqual(a[2,3],b[2,3])
        self.assertFalse(np.allclose(a[:3,:3],b[:3,:3]))

    def test_regeneration_reuses_matching_ik_only_after_geometry_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for name in ['authoring_manifest.json','capture_targets.json','configured_programs.json',
                         'air_run_45_yaw_minus90.json','air_run_45_yaw_minus90_operator20.json','physical_model.urdf']:
                shutil.copy2(DATA/name,root/name)
            shutil.copytree(DATA/'yaw90_review',root/'yaw90_review')
            service=BoardService(HardwareConfig(),root,lambda:'')
            service.apply_settings(self.values)
            result=service.regenerate_configured()
            self.assertEqual(result['ik_points'],45);self.assertTrue(result['reused_matching_bound_ik_review'])
            self.assertIsNone(service.client);self.assertFalse(service.config.allow_motion)
            self.assertFalse(service.busy);self.assertFalse(result['physical_motion_sent'])
            self.assertTrue(Path(result['geometry_export']).is_file())


if __name__=='__main__':unittest.main()
