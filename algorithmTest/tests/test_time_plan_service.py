"""Bound source export and read-only planning; fake SDK only."""
import json
from pathlib import Path
import sys,tempfile,unittest
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from test_connected_exact import bundle,QueueSDK
from cleanbot_hardware.client import HardwareConfig,RealManClient,RobotError,load_program
from cleanbot_hardware.gui_service import GuiService


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        fixture=self.root/'fixture';fixture.mkdir();self.path,self.seed=bundle(fixture)
        self.service=GuiService(HardwareConfig(speed_percent=30));self.service.data_root=self.root/'data'
        self.service.data_root.mkdir();self.service.import_program(self.path)
        self.original=self.path.read_bytes()
    def tearDown(self):self.temp.cleanup()

    def test_live_parameter_read_no_move_and_timing_file_refused_as_program(self):
        sdk=QueueSDK();client=RealManClient(self.service.config);client.arm=sdk;self.service.client=client
        result=self.service.prepare_time_plan(jerk_deg_s3=1200)
        self.assertFalse(sdk.moves or sdk.calls)
        self.assertEqual(self.path.read_bytes(),self.original)
        self.assertFalse(self.service.busy or self.service.prechecked or self.service.config.allow_motion)
        self.assertEqual(result['dynamics_source']['kind'],'controller_read_only_getters')
        plan=json.loads(Path(result['plan_path']).read_text(encoding='utf-8'))
        self.assertEqual(plan['phases'],self.service.program['phases'])
        self.assertEqual(plan['source_program_sha256'],self.service.digest)
        self.assertEqual(plan['speed_percent'],30)
        self.assertTrue(Path(result['waypoint_times_csv']).is_file())
        with self.assertRaisesRegex(RobotError,'时间规划文件'):load_program(result['plan_path'])

    def test_selected_phase_time_export_uses_bound_source_and_does_not_move(self):
        sdk=QueueSDK();client=RealManClient(self.service.config);client.arm=sdk;self.service.client=client
        self.service.set_execution_phase(1)
        result=self.service.prepare_time_plan(expected_selection=self.service.execution_selection)
        plan=json.loads(Path(result['plan_path']).read_text(encoding='utf-8'))
        self.assertEqual(plan['source_program_sha256'],self.service.digest)
        self.assertEqual(plan['phases'],self.service.program['phases'][1:])
        self.assertEqual(result['phase_index'],1)
        self.assertFalse(sdk.moves or sdk.calls)
        self.assertEqual(self.path.read_bytes(),self.original)

    def test_historical_read_is_explicit_and_no_connection_is_created(self):
        logs=self.service.data_root/'logs';logs.mkdir()
        row={'timestamp':'HISTORICAL TEST ONLY','context':{'program_path':str(self.path.resolve()),
            'last_motion_feedback':{'motion_progress':{'controller_joint_max_speed_acc':[[100]*7,[200]*7]}}}}
        (logs/'execution_test.jsonl').write_text(json.dumps(row),encoding='utf-8')
        result=self.service.prepare_time_plan()
        self.assertIsNone(self.service.client)
        self.assertEqual(result['dynamics_source']['kind'],'historical_controller_feedback')
        self.assertFalse(result['dynamics_source']['current_controller_parameters_verified'])

    def test_missing_history_invalid_jerk_and_busy_never_allow_motion(self):
        with self.assertRaisesRegex(RobotError,'历史'):self.service.prepare_time_plan()
        self.assertFalse(self.service.busy)
        sdk=QueueSDK();client=RealManClient(self.service.config);client.arm=sdk;self.service.client=client
        with self.assertRaises(ValueError):self.service.prepare_time_plan(jerk_deg_s3=0)
        self.assertFalse(self.service.busy or sdk.calls)
        self.service.busy=True
        with self.assertRaises(RobotError):self.service.prepare_time_plan()
        self.assertFalse(sdk.calls)


if __name__=='__main__':
    sys.argv=sys.argv[:1];unittest.main(verbosity=2)
