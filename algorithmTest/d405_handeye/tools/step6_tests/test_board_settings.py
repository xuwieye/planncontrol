"""Editable parameter validation, invalidation, persistence. No network."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from cleanbot_hardware import board_settings
from cleanbot_hardware.board_service import BoardService
from cleanbot_hardware.client import HardwareConfig,RobotError,RealManClient,load_program,speed_review_binding
from cleanbot_hardware.start_return import validate_return
from test_client import good_program,FakeSDK


class BoardSettingsTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.service=BoardService(HardwareConfig(),self.root,lambda:'')
        self.source=good_program();self.source['max_speed_percent']=5
        path=self.root/'source.json';path.write_text(json.dumps(self.source))
        self.service.import_program(path)
    def tearDown(self):self.temp.cleanup()
    def test_defaults_are_readonly_and_one_percent(self):
        self.assertFalse(self.service.config.allow_motion);self.assertIsNone(self.service.client)
        self.assertEqual(self.service.config.speed_percent,1)
        self.assertEqual(self.service.settings['speed_limit_percent'],30)
    def test_save_and_reload(self):
        values=copy.deepcopy(self.service.settings);values['return_speed_percent']=3
        self.service.apply_settings(values,True)
        other=BoardService(HardwareConfig(),self.root,lambda:'')
        self.assertEqual(other.settings,values);self.assertFalse(other.config.allow_motion)
    def test_speed_above_file_cap_rejected(self):
        values=copy.deepcopy(self.service.settings);values['return_speed_percent']=6
        with self.assertRaises(RobotError):self.service.apply_settings(values)
    def test_speed_above_user_cap_rejected(self):
        values=copy.deepcopy(self.service.settings);values.update(speed_limit_percent=2,program_speed_percent=3)
        with self.assertRaises(RobotError):self.service.apply_settings(values)
    def test_settings_change_invalidates(self):
        self.service.prechecked=True;self.service.start_return={}
        values=copy.deepcopy(self.service.settings);values['return_speed_percent']=2
        self.service.apply_settings(values)
        self.assertFalse(self.service.prechecked);self.assertIsNone(self.service.start_return)
    def test_base_and_tool_changes_block(self):
        for key,index in [('tool_tcp_mm_deg',2),('base_installation_pose_mm_deg',2)]:
            values=copy.deepcopy(board_settings.DEFAULTS);values[key][index]+=1
            self.service.apply_settings(values)
            with self.assertRaises(RobotError):self.service._geometry_matches()
        values=copy.deepcopy(board_settings.DEFAULTS);values['tool_geometry_mm']['head_diameter']=51
        self.service.apply_settings(values)
        with self.assertRaises(RobotError):self.service._geometry_matches()

    def test_changed_station_yaw_blocks_before_controller_access(self):
        values=copy.deepcopy(self.service.settings)
        values['measured_base_xyyaw_mm_deg']=list(self.source['base_xyyaw_mm_deg'])
        self.service.apply_settings(values)
        self.service._geometry_matches()
        before=copy.deepcopy(self.service.program)
        values['measured_base_xyyaw_mm_deg'][2]=-90
        self.service.apply_settings(values,persist=True)
        for operation in [self.service._geometry_matches,self.service.precheck,self.service.plan_start_return]:
            with self.assertRaisesRegex(RobotError,'Base位移/转角'):operation()
        self.assertIsNone(self.service.client)
        self.assertFalse(self.service.config.allow_motion)
        self.assertEqual(self.service.program,before)
        self.assertEqual(board_settings.load(self.root/'operator_settings.json')['measured_base_xyyaw_mm_deg'][2],-90)
    def test_busy_blocks_settings_changes(self):
        self.service.busy=True
        with self.assertRaises(RobotError):self.service.apply_settings(self.service.settings)
    def test_bad_numeric_input(self):
        for bad in [True,0,11,1.5,float('nan')]:
            values=copy.deepcopy(board_settings.DEFAULTS);values['return_speed_percent']=bad
            with self.assertRaises(RobotError):board_settings.validate(values)
        for bad in [True,float('inf')]:
            values=copy.deepcopy(board_settings.DEFAULTS);values['tool_tcp_mm_deg'][2]=bad
            with self.assertRaises(RobotError):board_settings.validate(values)
        values=copy.deepcopy(board_settings.DEFAULTS);values['tool_geometry_mm']['head_diameter']=-1
        with self.assertRaises(RobotError):board_settings.validate(values)
    def test_return_validator_requires_selected_speed(self):
        source=self.service.program;digest=self.service.digest;captured=[.2]*7
        program=copy.deepcopy(source)
        program.update(movement_kind='move_to_reviewed_start',source_program_sha256=digest,
            expected_start_joint_deg=captured,max_speed_percent=3,
            phases=[{'name':'return','waypoints_deg':[captured,[0.]*7]}],
            start_return_audit={'passed':True,'physical_motion_sent':False,'self_collision_checks':True,
                'floor_checks':True,'source_program_sha256':digest,'audit_step_deg':.15,
                'minimum_joint_margin_deg':20,'minimum_tool_ground_clearance_mm':200})
        path=self.root/'return.json';path.write_text(json.dumps(program))
        with self.assertRaises(RobotError):validate_return(path,source,digest,captured)
        validate_return(path,source,digest,captured,expected_speed_percent=3)

    def test_30_request_saves_but_cannot_execute_old_file(self):
        values=copy.deepcopy(self.service.settings);values['program_speed_percent']=30
        self.service.apply_settings(values,True)
        self.assertEqual(self.service.config.speed_percent,5)
        self.assertEqual(board_settings.load(self.root/'operator_settings.json')['program_speed_percent'],30)
        self.service.prechecked=True
        with self.assertRaises(RobotError):self.service.precheck()
        with self.assertRaises(RobotError):self.service.execute(operator_confirmed=True,controller_identity_confirmed=True)
        self.assertFalse(self.service.config.allow_motion);self.assertIsNone(self.service.client)

    def test_reconfigure_preserves_pending_request_and_safe_return_context(self):
        self.service.configure(ip='192.168.200.1',port=8080,speed_percent=30,
            base_xyyaw_mm_deg=[-625,300,0],air_run_confirmed=True)
        self.assertEqual(self.service.settings['program_speed_percent'],30)
        self.assertEqual(self.service.config.speed_percent,5)
        self.assertEqual(self.service._return_config('0'*64).speed_percent,1)

    def speed_program(self):
        program=good_program();program['max_speed_percent']=30
        # A synthetic TEST fixture; never exported as an operator program.
        program['speed_review']={'schema':'cleanbot.hardware_speed_review.v1','passed':True,
            'maximum_speed_percent':30,'collision_results_resolved':True,
            'controller_speed_acceleration_limits_checked':True,'tool_load_and_mounting_checked':True,
            'full_program_timing_and_stop_checked':True,'reviewed_by':'TEST_FIXTURE_ONLY',
            'reviewed_at':'2026-10-20','evidence_reference':'IN_MEMORY_FAKE_SDK_ONLY',
            'motion_geometry_sha256':speed_review_binding(program)}
        return program

    def test_larger_cap_without_specific_review_refused(self):
        program=good_program();program['max_speed_percent']=30
        path=self.root/'test.json';path.write_text(json.dumps(program))
        with self.assertRaises(RobotError):load_program(path)

    def test_high_speed_review_bound_to_actual_motion(self):
        for change in [lambda p:p['phases'][0]['waypoints_deg'][0].__setitem__(0,1.1),
                       lambda p:p['speed_review'].update(collision_results_resolved=False),
                       lambda p:p['speed_review'].update(maximum_speed_percent=True),
                       lambda p:p['speed_review'].update(maximum_speed_percent=20)]:
            program=self.speed_program();change(program)
            path=self.root/'test.json';path.write_text(json.dumps(program))
            with self.assertRaises(RobotError):load_program(path)

    def test_synthetic_reviewed_30_reaches_only_fake_sdk(self):
        program=self.speed_program();path=self.root/'test.json';path.write_text(json.dumps(program))
        _,digest=load_program(path);sdk=FakeSDK()
        config=HardwareConfig(speed_percent=30,allow_motion=True,approved_program_sha256=digest,
            measured_base_xyyaw_mm_deg=[0,0,0],poll_s=.0001,point_timeout_s=.1)
        with RealManClient(config,factory=lambda:(sdk,None),probe=lambda:None) as client:
            client.execute_program(path,confirm_hardware=True)
        moves=[v for v in sdk.calls if isinstance(v,tuple)]
        self.assertEqual(len(moves),2);self.assertTrue(all(v[2]==(30,0,0,0) for v in moves))

    def test_direct_client30_still_refuses_original_cap5(self):
        path=self.root/'source.json';_,digest=load_program(path);sdk=FakeSDK()
        config=HardwareConfig(speed_percent=30,allow_motion=True,approved_program_sha256=digest,
            measured_base_xyyaw_mm_deg=[0,0,0])
        with RealManClient(config,factory=lambda:(sdk,None),probe=lambda:None) as client:
            with self.assertRaises(RobotError):client.execute_program(path,confirm_hardware=True)
        self.assertFalse(any(isinstance(v,tuple) for v in sdk.calls))

    def test30_bounds_are_strict(self):
        for bad in [31,True,30.5,float('inf')]:
            values=copy.deepcopy(board_settings.DEFAULTS);values['program_speed_percent']=bad
            with self.assertRaises(RobotError):board_settings.validate(values)
            with self.assertRaises(RobotError):HardwareConfig(speed_percent=bad).validate()


if __name__=='__main__':unittest.main()
