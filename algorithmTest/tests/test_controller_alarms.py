"""Controller alarm decoding must never clear/retry/power-on by itself."""
from pathlib import Path
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from test_editor_handoff import fixture
from test_api_speed_and_trace import SDK
from cleanbot_hardware.alarms import alarm_text,describe_controller_alarms
from cleanbot_hardware.editor_program import export
from cleanbot_hardware.client import HardwareConfig,RealManClient,RobotError,load_program
from cleanbot_hardware.board_service import BoardService
from cleanbot_hardware.force_calibration import idle


class Tests(unittest.TestCase):
    def test_decimal_and_hex_system_code_same_not_joint_bit_mask(self):
        for code in (20488,'20488','0x5008','0X5008'):
            with self.subTest(code=code):
                row=describe_controller_alarms([code])[0]
                self.assertEqual(row['code'],20488);self.assertEqual(row['hex'],'0x5008')
                self.assertEqual(row['name'],'控制器欠压');self.assertIn('DC-DC',row['advice'])
    def test_zero_ignored_unknown_preserved(self):
        self.assertFalse(describe_controller_alarms([0,'0',None,'']))
        self.assertIn('123456',alarm_text(['123456']));self.assertIn('unrecognized',alarm_text(['unrecognized']))
    def test_force_validation_decimal_and_hex_have_exact_official_meaning(self):
        for code in (4119,'4119','0x1017','0X1017'):
            with self.subTest(code=code):
                row=describe_controller_alarms([code])[0]
                self.assertEqual(row['raw'],code);self.assertEqual(row['code'],4119)
                self.assertEqual(row['hex'],'0x1017');self.assertEqual(row['name'],'系统外受力数据校验失败')
                self.assertEqual(row['source'],'https://develop.realman-robotics.com/robot/json/errorList/')
                for expected in ('启动力控','六维力拖动示教前','接触预载','夹持','线缆拉拽','工具重量','重心',
                        '当前实际安装工具','配置→机械臂配置→力传感器配置','六维力重心计算标定',
                        '无外部接触载荷','手动清除报警并读回确认','不自动清零、标定、清错、上电或重试运动'):
                    self.assertIn(expected,row['advice'])
                self.assertIn('系统外受力数据校验失败',alarm_text([code]))
                self.assertNotIn('欠压',alarm_text([code]))
    def test_force_alarm_blocks_health_planning_and_calibration_without_writes(self):
        with tempfile.TemporaryDirectory() as temp:
            data,report_path,report=fixture(Path(temp));path=export(report_path,data)
            program,digest=load_program(path)
            sdk=SDK();sdk.q=report['seed_joint_deg'].copy();codes=[4119];forbidden_calls=[]
            sdk.rm_get_current_arm_state=lambda:(0,{'joint':sdk.q.copy(),'err':{'err_len':len(codes),'err':codes.copy()}})
            sdk.rm_get_joint_degree=lambda:(0,sdk.q.copy())
            def forbidden(name):
                def call(*args,**kwargs):forbidden_calls.append(name);self.fail('alarm must not call '+name)
                return call
            for name in ('rm_movej','rm_movel','rm_force_position_move','rm_start_force_position_move',
                    'rm_clear_system_err','rm_set_arm_power','rm_clear_force_data','rm_auto_set_force',
                    'rm_manual_set_force','rm_set_force_sensor','rm_set_tool_envelope','rm_update_tool_frame'):
                setattr(sdk,name,forbidden(name))
            cfg=HardwareConfig(approved_program_sha256=digest,expected_tcp_mm_deg=program['tool_tcp_mm_deg'],
                expected_tool_geometry_mm=program['tool_geometry_mm'])
            client=RealManClient(cfg);client.arm=sdk
            for operation in (client.healthy_powered,client.verified_feedback,
                    lambda:client.planning_state(program,digest),lambda:idle(client)):
                with self.subTest(operation=operation),self.assertRaises(RobotError) as error:operation()
                self.assertEqual(error.exception.code,4119)
                self.assertIn('系统外受力数据校验失败',str(error.exception))
            self.assertEqual(forbidden_calls,[]);self.assertEqual(sdk.calls,[])
            # Changing external controller feedback does not initiate movement.
            codes.clear();self.assertEqual(client.healthy_powered()['err']['err'],[])
            self.assertEqual(forbidden_calls,[]);self.assertEqual(sdk.calls,[])
    def test_force_alarm_refuses_authorized_execution_and_never_retries_automatically(self):
        with tempfile.TemporaryDirectory() as temp:
            data,report_path,report=fixture(Path(temp));path=export(report_path,data)
            service=BoardService(HardwareConfig(poll_s=.001),data,lambda:'');service.import_program(path)
            service.configure(ip='192.168.200.1',port=8080,speed_percent=20,base_xyyaw_mm_deg=[0,0,0])
            sdk=SDK();sdk.q=report['seed_joint_deg'].copy();codes=[]
            sdk.rm_get_current_arm_state=lambda:(0,{'joint':sdk.q.copy(),'err':{'err_len':len(codes),'err':codes.copy()}})
            sdk.rm_get_joint_degree=lambda:(0,sdk.q.copy())
            sdk.rm_get_joint_max_speed=lambda:(0,[100]*7);sdk.rm_get_joint_max_acc=lambda:(0,[100]*7)
            def forbidden(*args):self.fail('must not clear, zero, calibrate or power-on for alarm 4119')
            sdk.rm_clear_system_err=sdk.rm_set_arm_power=sdk.rm_clear_force_data=forbidden
            sdk.rm_auto_set_force=sdk.rm_manual_set_force=forbidden
            client=RealManClient(service.config);client.arm=sdk;service.client=client
            for code in (4119,'0x1017'):
                codes[:]=[code]
                with self.subTest(code=code),self.assertRaises(RobotError) as error:
                    service.execute_checked(operator_confirmed=True,controller_identity_confirmed=True)
                self.assertEqual(error.exception.code,4119)
                self.assertIn('系统外受力数据校验失败',str(error.exception))
                self.assertFalse(sdk.calls or service.busy or service.prechecked or client.config.allow_motion)
            codes.clear();self.assertFalse(sdk.calls)
            service.execute_checked(operator_confirmed=True,controller_identity_confirmed=True)
            self.assertEqual([x[0] for x in sdk.calls],[r['joint_deg'] for r in report['rows']])
    def test_voltage_alarm_blocks_move_no_clear_power_or_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            data,report_path,report=fixture(Path(temp));path=export(report_path,data)
            service=BoardService(HardwareConfig(poll_s=.001),data,lambda:'');service.import_program(path)
            service.configure(ip='192.168.200.1',port=8080,speed_percent=20,base_xyyaw_mm_deg=[0,0,0])
            sdk=SDK();sdk.q=report['seed_joint_deg'].copy();codes=['20488']
            sdk.rm_get_current_arm_state=lambda:(0,{'joint':sdk.q.copy(),'err':{'err_len':len(codes),'err':codes.copy()}})
            sdk.rm_get_joint_degree=lambda:(0,sdk.q.copy())
            sdk.rm_get_joint_max_speed=lambda:(0,[100]*7);sdk.rm_get_joint_max_acc=lambda:(0,[100]*7)
            def forbidden(*args):self.fail('must not clear alarms or set power')
            sdk.rm_clear_system_err=sdk.rm_set_arm_power=forbidden
            client=RealManClient(service.config);client.arm=sdk;service.client=client
            with self.assertRaises(RobotError) as error:
                service.execute_checked(operator_confirmed=True,controller_identity_confirmed=True)
            self.assertEqual(error.exception.code,20488);self.assertIn('控制器欠压',str(error.exception));self.assertIn('DC-DC',str(error.exception))
            self.assertFalse(sdk.calls or service.busy or service.prechecked or client.config.allow_motion)
            # External supply/alarm recovery alone does NOT dispatch any request.
            codes.clear();self.assertFalse(sdk.calls)
            # Only a distinct operator request can now execute the unchanged file.
            service.execute_checked(operator_confirmed=True,controller_identity_confirmed=True)
            self.assertEqual([x[0] for x in sdk.calls],[r['joint_deg'] for r in report['rows']])


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
