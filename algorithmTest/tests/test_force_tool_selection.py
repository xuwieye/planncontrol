"""Existing-tool selection with synthetic shared handles, never robot I/O."""
import copy,json,socket,sys,tempfile,threading,unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from cleanbot_hardware import force_calibration as api,force_commissioning as capture
from cleanbot_hardware.client import RobotError
from cleanbot_hardware.force_wiping import WipingSettings


class Controller:
    def __init__(self):
        self.lock=threading.RLock();self.motion_lock=threading.Lock();self.calls=[]
        self.info=dict(arm_model='RXR75II',arm_dof=7,force_type='6FB')
        self.config=SimpleNamespace(ip='SYNTHETIC',port=8080)
        self.tools={'Clawcamer':dict(name='Clawcamer',pose=[0.,0.,.17646,0.,0.,0.],
            payload=.532,x=134.,y=-270.,z=106.),
            'clawcamCL':dict(name='clawcamCL',pose=[0.,0.,.373,0.,0.,0.],
            payload=1.057,x=-12.,y=-32.,z=35.)}
        self.active='Clawcamer';self.code=0;self.ignore_change=False;self.select_error=None
        self.trajectory=0;self.on_idle=None
    def require(self):return self
    def verified_feedback(self):return {'state':dict(joint=[0.]*7,pose=[0.]*6)}
    def rm_get_current_tool_frame(self):self.calls.append('get_current');return 0,copy.deepcopy(self.tools[self.active])
    def rm_get_given_tool_frame(self,name):
        self.calls.append(('get_named',name));tool=copy.deepcopy(self.tools[name])
        for key in api.TOOL_COM_FIELDS:tool[key]=round(tool[key]/1000,3)
        return 0,tool
    def rm_get_current_work_frame(self):return 0,dict(name='Base',pose=[0.]*6)
    def rm_get_current_arm_state(self):return 0,dict(joint=[0.]*7,pose=[0.]*6)
    def rm_get_force_data(self):return 0,{key:[0.]*6 for key in capture.FIELDS}
    def rm_get_arm_current_trajectory(self):
        if self.on_idle:self.on_idle()
        return dict(return_code=0,trajectory_type=self.trajectory)
    def rm_get_arm_run_mode(self):return 0,1
    def rm_change_tool_frame(self,name):
        self.calls.append(('activate',name))
        if not self.ignore_change and self.code==0:self.active=name
        if self.select_error:raise self.select_error
        return self.code
    def __getattr__(self,name):
        if name.startswith(('rm_move','rm_start','rm_set','rm_update','rm_create','rm_delete')):
            raise AssertionError('Tool selection must not invoke '+name)
        raise AttributeError(name)


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.client=Controller()
        self.network=patch.object(socket,'create_connection',side_effect=AssertionError('No controller sockets'))
        self.network.start()
        self.readback=api.read_controller_tool(self.client,self.root,name='clawcamCL')
        self.original=Path(self.readback['report_path']).read_bytes();self.client.calls.clear()
    def tearDown(self):self.network.stop();self.temp.cleanup()
    def activate(self,**kwargs):
        options=dict(expected_tcp_mm_deg=[0,0,373,0,0,0],confirmed=True);options.update(kwargs)
        return api.activate_controller_tool(self.client,self.root,self.readback['report_path'],**options)
    def selections(self):return [call for call in self.client.calls if isinstance(call,tuple) and call[0]=='activate']
    def test_selects_saved_tool_once_keeps_all_tool_parameters_and_original_report(self):
        tools=copy.deepcopy(self.client.tools);result=self.activate()
        self.assertEqual(self.selections(),[('activate','clawcamCL')]);self.assertEqual(self.client.active,'clawcamCL')
        self.assertEqual(self.client.tools,tools);self.assertTrue(result['activation_verified'])
        self.assertFalse(result['controller_tool_parameters_written']);self.assertEqual(result['motion_commands_sent'],0)
        backup=json.loads(Path(result['backup']).read_text(encoding='utf-8'))
        self.assertEqual(backup['before']['tool_frame']['name'],'Clawcamer')
        self.assertTrue(result['tool_readback']['selected_tool_is_active'])
        self.assertTrue(result['requires_new_execution_profile']);self.assertFalse(result['force_sensor_calibration_performed'])
        self.assertEqual(Path(self.readback['report_path']).read_bytes(),self.original)
        self.assertFalse(self.client.motion_lock.locked())
    def test_already_active_still_verifies_without_second_activation(self):
        self.client.active='clawcamCL';result=self.activate()
        self.assertTrue(result['already_active']);self.assertEqual(self.selections(),[])
    def test_sub_mm_current_com_is_preserved_despite_named_getter_resolution(self):
        self.client.tools['clawcamCL']['x']=-12.345
        result=self.activate();self.assertAlmostEqual(result['tool']['x'],-12.345)
        self.assertAlmostEqual(result['tool_readback']['com_mm'][0],-12.345)
    def test_wrong_trajectory_tcp_fails_before_any_controller_getter_or_activation(self):
        with self.assertRaisesRegex(RobotError,'373.*176.46|176.46.*373'):
            self.activate(expected_tcp_mm_deg=[0,0,176.46,0,0,0])
        self.assertEqual(self.client.calls,[])
    def test_no_explicit_confirmation_makes_no_controller_calls(self):
        with self.assertRaisesRegex(ValueError,'明确确认'):self.activate(confirmed=False)
        self.assertEqual(self.client.calls,[])
    def test_changed_saved_tool_is_rejected_without_activation(self):
        self.client.tools['clawcamCL']['payload']=2.
        with self.assertRaisesRegex(RobotError,'负载/重心已变化'):self.activate()
        self.assertEqual(self.selections(),[]);self.assertFalse(self.client.motion_lock.locked())
    def test_report_from_another_controller_is_rejected_without_activation(self):
        report=json.loads(self.original);report['context']['ip']='ANOTHER_CONTROLLER'
        Path(self.readback['report_path']).write_text(json.dumps(report),encoding='utf-8')
        with self.assertRaisesRegex(RobotError,'不同机械臂/连接'):self.activate()
        self.assertEqual(self.selections(),[]);self.assertEqual(self.client.active,'Clawcamer')
    def test_busy_controller_prevents_selection(self):
        self.client.trajectory=1
        with self.assertRaisesRegex(RobotError,'未结束的运动'):self.activate()
        self.assertEqual(self.selections(),[])
    def test_owned_motion_lock_remains_owned_and_no_sdk_call_occurs(self):
        self.client.motion_lock.acquire()
        try:
            with self.assertRaisesRegex(RobotError,'其他运动任务'):self.activate()
            self.assertTrue(self.client.motion_lock.locked());self.assertEqual(self.client.calls,[])
        finally:self.client.motion_lock.release()
    def test_cancellation_before_selection_sends_nothing(self):
        with self.assertRaisesRegex(RobotError,'取消'):self.activate(cancel=lambda:True)
        self.assertEqual(self.client.calls,[])
    def test_report_changed_during_preparation_is_rejected(self):
        path=Path(self.readback['report_path'])
        self.client.on_idle=lambda:path.write_bytes(self.original+b' ')
        with self.assertRaisesRegex(RobotError,'报告变化'):self.activate()
        self.assertEqual(self.selections(),[])
    def test_rejected_activation_has_backup_and_no_retry_or_rollback(self):
        self.client.code=1
        with self.assertRaises(RobotError):self.activate()
        self.assertEqual(self.selections(),[('activate','clawcamCL')]);self.assertEqual(self.client.active,'Clawcamer')
        failed=json.loads(next((self.root/'force_configuration').glob('*_tool_selection_failed.json')).read_text())
        self.assertFalse(failed['automatic_retry_or_rollback']);self.assertTrue(Path(failed['backup']).is_file())
    def test_ack_without_changed_active_tool_never_reports_verified(self):
        self.client.ignore_change=True
        with self.assertRaisesRegex(RobotError,'未回读到目标活动工具'):self.activate()
        self.assertEqual(self.selections(),[('activate','clawcamCL')])
        self.assertFalse(list((self.root/'force_configuration').glob('*_tool_selection_verified.json')))
    def test_unknown_activation_outcome_is_not_retried_or_rolled_back(self):
        self.client.select_error=TimeoutError('simulated ACK timeout')
        with self.assertRaisesRegex(RobotError,'ACK timeout'):self.activate()
        self.assertEqual(self.selections(),[('activate','clawcamCL')]);self.assertEqual(self.client.active,'clawcamCL')
        self.assertFalse(self.client.motion_lock.locked())
    def test_readiness_rejects_wrong_selected_name_before_capture_or_profile(self):
        with patch.object(capture,'capture') as sampling,self.assertRaisesRegex(RobotError,'Clawcamer.*clawcamCL'):
            api.build_controller_profile(self.client,self.root,calibration_confirmed=True,sign_confirmed=True,
                no_contact_confirmed=True,force_settings=asdict(WipingSettings()),
                expected_tool_name='clawcamCL',expected_tcp_mm_deg=[0,0,373,0,0,0])
        sampling.assert_not_called();self.assertEqual(self.selections(),[])
        self.assertFalse(list((self.root/'force_configuration').glob('*_profile.json')))
    def test_readiness_rejects_wrong_tcp_even_with_blank_name(self):
        with patch.object(capture,'capture') as sampling,self.assertRaisesRegex(RobotError,'176.46'):
            api.build_controller_profile(self.client,self.root,calibration_confirmed=True,sign_confirmed=True,
                no_contact_confirmed=True,force_settings=asdict(WipingSettings()),expected_tcp_mm_deg=[0,0,373,0,0,0])
        sampling.assert_not_called();self.assertFalse(list((self.root/'force_configuration').glob('*_profile.json')))
    def test_selected_correct_tool_passes_both_name_and_full_tcp_comparison(self):
        result=self.activate()
        comparison=api.check_tool_selection(result['tool'],expected_tool_name='clawcamCL',expected_tcp_mm_deg=[0,0,373,0,0,0])
        self.assertTrue(comparison['passed']);self.assertEqual(comparison['active_tcp_mm_deg'],[0,0,373,0,0,0])


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
