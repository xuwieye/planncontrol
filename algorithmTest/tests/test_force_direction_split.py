"""Offline command/reaction contract: explicit signs never rewrite legacy files."""
import copy,json,sys,tempfile,unittest
from dataclasses import asdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from cleanbot_hardware.client import load_program
from cleanbot_hardware.force_wiping import WipingSettings,make_draft,stream_parameter,planned_parameter
from test_connected_exact import bundle


class DirectionTests(unittest.TestCase):
    def test_legacy_missing_field_preserves_both_same_sign_behaviors(self):
        for sign in (1,-1):
            saved=dict(target_force_n=5.,adaptive_posture=True,tool_z_sign=sign,
                normal_velocity_mm_s=5.,angular_velocity_deg_s=5.,axis_profile='legacy')
            before=copy.deepcopy(saved);settings=WipingSettings(**saved)
            self.assertIsNone(settings.measured_force_z_sign)
            self.assertEqual(settings.expected_measured_force_z(),5*sign)
            self.assertEqual(settings.sdk_parameters()['desired_force'][2],5*sign)
            self.assertEqual(saved,before)

    def test_command_and_reaction_may_be_opposite_without_changing_sdk(self):
        for sign in (1,-1):
            settings=WipingSettings(tool_z_sign=sign,measured_force_z_sign=-sign)
            self.assertEqual(settings.expected_measured_force_z(),-5*sign)
            self.assertEqual(settings.sdk_parameters(),WipingSettings(tool_z_sign=sign).sdk_parameters())

    def test_reaction_sign_rejects_ambiguous_values(self):
        for value in (True,False,0,2,-2,'-1',1.,float('nan')):
            with self.subTest(value=value),self.assertRaises(ValueError):
                WipingSettings(measured_force_z_sign=value).validate()

    def test_coordinate_mode_and_positive_velocity_limits_are_independent_of_signs(self):
        for command in (1,-1):
            for reaction in (None,1,-1):
                p=WipingSettings(tool_z_sign=command,measured_force_z_sign=reaction).sdk_parameters()
                self.assertEqual(p['mode'],1)
                self.assertTrue(all(v>0 for v in p['limit_vel']))
                self.assertEqual(p['desired_force'][2],command*5.)

    def test_both_official_struct_builders_only_use_command_sign(self):
        settings=WipingSettings(tool_z_sign=1,measured_force_z_sign=-1)
        for hz in (50,200):
            p=stream_parameter(settings,[1.]*7,hz,lambda **kw:kw)
            self.assertEqual(p['desired_force'][2],5.)
            self.assertEqual(p['mode'],1);self.assertEqual(p['joint'],[1.]*7)
        p=planned_parameter(settings,lambda *args:args)
        self.assertEqual(p[3][2],5.);self.assertEqual(p[1],1)

    def test_settings_json_roundtrip_retains_independent_sign(self):
        for reaction in (None,1,-1):
            original=WipingSettings(tool_z_sign=-1,measured_force_z_sign=reaction)
            reloaded=WipingSettings(**json.loads(json.dumps(asdict(original))))
            self.assertEqual(original,reloaded)
            self.assertEqual(original.expected_measured_force_z(),reloaded.expected_measured_force_z())

    def test_draft_labels_both_vectors_and_preserves_original_joints_and_files(self):
        with tempfile.TemporaryDirectory() as folder:
            path,_=bundle(Path(folder));program,_=load_program(path)
            before={p:p.read_bytes() for p in path.parent.rglob('*') if p.is_file()}
            draft=make_draft(program,path,WipingSettings(measured_force_z_sign=-1),[1])
            contract=draft['force_control_contract']
            self.assertEqual(contract['command_tool_z_sign'],1)
            self.assertEqual(contract['effective_measured_force_z_sign'],-1)
            self.assertEqual(contract['expected_measured_force_z_n'],-5.)
            for original,phase in zip(program['phases'],draft['phases']):
                self.assertEqual(original['waypoints_deg'],[p['joint_reference_deg'] for p in phase['points']])
                for point in phase['points']:
                    np.testing.assert_allclose(point['desired_force_vector_base_n'],
                        -np.array(point['expected_measured_force_vector_base_n']))
            self.assertEqual(before,{p:p.read_bytes() for p in before})


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
