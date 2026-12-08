"""Offline force contract, source coordinates and no device side effects."""
import copy,json,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from test_connected_exact import bundle,QueueSDK
from cleanbot_hardware.client import HardwareConfig,RealManClient,RobotError,load_program
from cleanbot_hardware.gui_service import GuiService
from cleanbot_hardware.force_wiping import WipingSettings,make_draft,export_draft,stream_parameter,planned_parameter


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.path,self.seed=bundle(self.root);self.program,self.digest=load_program(self.path)
        self.before={p:p.read_bytes() for p in self.path.parent.rglob('*') if p.is_file()}
    def tearDown(self):self.temp.cleanup()

    def test_mode8_physical_units_and_mode4_motion_orientation(self):
        p=WipingSettings().sdk_parameters()
        self.assertEqual(p['control_mode'],[3,3,8,0,0,0])
        self.assertEqual(p['desired_force'],[0,0,5,0,0,0])
        self.assertEqual(p['limit_vel'],[.005,.005,.005,5,5,5])
        p=WipingSettings(adaptive_posture=False,tool_z_sign=-1).sdk_parameters()
        self.assertEqual(p['control_mode'],[3,3,4,3,3,3]);self.assertEqual(p['desired_force'][2],-5)
        for kw in ({'target_force_n':float('nan')},{'target_force_n':0},
            {'tool_z_sign':True},{'normal_velocity_mm_s':-2},{'adaptive_posture':1}):
            with self.assertRaises(ValueError):WipingSettings(**kw).validate()

    def test_struct_builders_do_not_mix_start_stop_pairs_or_scale_units(self):
        for hz,follow in ((50,False),(200,True)):
            p=stream_parameter(WipingSettings(),[1]*7,hz,lambda **kw:kw)
            self.assertEqual(p['flag'],0);self.assertEqual(p['joint'],[1]*7)
            self.assertIs(p['follow'],follow);self.assertEqual(p['desired_force'][2],5)
            self.assertEqual((p['trajectory_mode'],p['radio']),(0,0))
        p=planned_parameter(WipingSettings(),lambda *args:args)
        self.assertEqual(p[:2],(1,1));self.assertEqual(p[3][2],5)

    def test_explicit_z_force_other_motion_ignores_adaptive_posture(self):
        for adaptive in (False,True):
            p=WipingSettings(axis_profile='z_force_other_motion',adaptive_posture=adaptive).sdk_parameters()
            self.assertEqual(p['control_mode'],[3,3,4,3,3,3])
            self.assertEqual(p['desired_force'],[0,0,5,0,0,0])
        self.assertEqual(WipingSettings(axis_profile='z_force_other_spring').sdk_parameters()['control_mode'],[2,2,4,2,2,2])
        self.assertEqual(WipingSettings(axis_profile='xy_motion_z_force_rotation_spring').sdk_parameters()['control_mode'],[3,3,4,2,2,2])
        draft=make_draft(self.program,self.path,WipingSettings(axis_profile='z_force_other_motion'),[1])
        self.assertEqual(draft['force_control_contract']['spring_equilibrium_tracks_reference'],'not_applicable')
        self.assertIn('核实运动轴跟随轨迹参考',draft['required_next_steps'][3])

    def test_draft_preserves_all_joints_and_converts_tcp_once(self):
        draft=make_draft(self.program,self.path,WipingSettings(),[1])
        self.assertFalse(draft['hardware_executable'] or draft['hardware_authorized'])
        self.assertFalse(draft['extra_base_compensation_applied'])
        self.assertEqual([p['contact'] for p in draft['phases']],[False,True])
        for original,phase in zip(self.program['phases'],draft['phases']):
            self.assertEqual(original['waypoints_deg'],[p['joint_reference_deg'] for p in phase['points']])
            for p in phase['points']:
                flange=np.asarray(p['T_base_from_flange']);tcp=np.asarray(p['T_base_from_brush_tcp'])
                np.testing.assert_allclose(tcp[:3,3]-flange[:3,3],flange[:3,2]*.373,atol=1e-12)
                np.testing.assert_allclose(p['desired_force_vector_base_n'],tcp[:3,2]*5)
        self.assertTrue(all(v is False for v in draft['readiness'].values()))
        output=self.root/'draft.json';export_draft(draft,output)
        with self.assertRaisesRegex(RobotError,'擦拭准备方案'):load_program(output)
        self.assertEqual(self.before,{p:p.read_bytes() for p in self.before})

    def test_contact_phases_and_source_change_are_not_silently_accepted(self):
        for indices in ([],[False],[999],[0,0]):
            with self.assertRaises(ValueError):make_draft(self.program,self.path,WipingSettings(),indices)
        changed=copy.deepcopy(self.program);changed['phases'][0]['waypoints_deg'][0][0]+=.1
        with self.assertRaisesRegex(RobotError,'变化'):make_draft(changed,self.path,WipingSettings(),[0])

    def test_service_with_connected_fake_handle_makes_no_calls(self):
        service=GuiService(HardwareConfig());service.import_program(self.path);service.data_root=self.root/'data'
        sdk=QueueSDK();client=RealManClient(service.config);client.arm=sdk;service.client=client
        with patch.object(client,'require',side_effect=AssertionError('no SDK access')):
            result=service.prepare_force_wiping(WipingSettings(),[1])
        self.assertTrue(Path(result['path']).is_file());self.assertFalse(result['hardware_executable'])
        self.assertFalse(sdk.moves or sdk.calls or service.busy or service.config.allow_motion)

    def test_installed_sdk_structs_if_available(self):
        try:from Robotic_Arm.rm_robot_interface import rm_force_position_move_t,rm_force_position_t
        except ImportError:self.skipTest('SDK structs unavailable locally')
        p=stream_parameter(WipingSettings(),[1]*7,200,rm_force_position_move_t)
        self.assertEqual(list(p.control_mode),[3,3,8,0,0,0]);self.assertAlmostEqual(p.desired_force[2],5)
        self.assertAlmostEqual(p.limit_vel[2],.005,places=7)
        p=planned_parameter(WipingSettings(),rm_force_position_t)
        self.assertEqual(list(p.control_mode),[3,3,8,0,0,0]);self.assertAlmostEqual(p.desired_force[2],5)


if __name__=='__main__':sys.argv=sys.argv[:1];unittest.main(verbosity=2)
