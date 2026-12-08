"""Synthetic getters only: direct pendant reuse is distinct from full validation."""
import copy,json,os,sys,tempfile,threading,unittest,uuid
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from test_controller_calibration_readback import Controller
from cleanbot_hardware import force_calibration as api,force_commissioning as fc,force_execution as execution
from cleanbot_hardware.client import RobotError
from cleanbot_hardware.force_wiping import WipingSettings


class GetterController(Controller):
    def verified_feedback(self):return {'state':self.rm_get_current_arm_state()[1]}
    def rm_get_arm_current_trajectory(self):self.calls.append('get_trajectory');return {'return_code':0,'trajectory_type':0}
    def rm_get_arm_run_mode(self):self.calls.append('get_mode');return 0,1
    def rm_get_force_data(self):
        self.calls.append('get_force');return 0,{key:[0,0,.05,0,0,.005] for key in fc.FIELDS}


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.client=GetterController()
        self.settings=asdict(WipingSettings());self.force=.05;self.torque=.005;self.bad_quality=False;self.change_tool=False
        self.capture_patch=patch.object(fc,'capture',side_effect=self.capture);self.capture_patch.start()
    def tearDown(self):self.capture_patch.stop();self.temp.cleanup()
    def capture(self,client,root,**kw):
        self.assertEqual(kw['duration_s'],4.);self.assertEqual(kw['frequency_hz'],10)
        self.assertTrue(kw['no_contact_confirmed'])
        folder=self.root/'captures'/uuid.uuid4().hex;folder.mkdir(parents=True)
        context=fc.read_context(client);rows=[]
        for i in range(40):
            row=fc.read_sample(client);t=i*.1+1
            row.update(request_monotonic_s=t,response_monotonic_s=t+.001,read_latency_s=.001,
                state_request_monotonic_s=t+.002,state_response_monotonic_s=t+.003,force_state_skew_s=.002)
            row['force']['tool_zero_force_data']=[0,0,self.force,0,0,self.torque]
            if self.bad_quality:row['state']['joint'][0]=i
            rows.append(row)
            if kw.get('on_sample'):kw['on_sample'](row)
        capture=folder/'force_capture.jsonl';capture.write_text('\n'.join(json.dumps(dict(event='sample',**r)) for r in rows),encoding='utf-8')
        result=dict(capture_path=str(capture),report_path=str(folder/'quality_report.json'),
            header={'context':context},quality=fc.summarize(rows,kw['thresholds'],frames_unchanged=True),cancelled=False)
        api.write(result['report_path'],result)
        if self.change_tool:client.tool['payload']=.8
        return result
    def build(self,**kw):
        return api.build_controller_profile(self.client,self.root,**dict(
            calibration_confirmed=True,sign_confirmed=True,no_contact_confirmed=True,force_settings=self.settings,**kw))
    def test_controller_reuse_stores_truthful_single_pose_evidence_and_no_writes(self):
        p=self.build();self.assertFalse(p['software_residual_validation_passed']);self.assertTrue(p['single_pose_readiness_passed'])
        self.assertFalse(p['software_wrench_compensation_applied']);self.assertFalse(p['contact_motion_commissioned'])
        loaded=execution.validate_profile(self.client,p['report_path'])
        self.assertEqual(loaded['tool'],p['tool']);self.assertEqual(loaded['validation_mode'],api.CONTROLLER_PROFILE_MODE)
        ready=json.loads(Path(p['compensation_report']).read_text(encoding='utf-8'))
        self.assertFalse(ready['multi_orientation_validation_performed']);self.assertEqual(ready['sample_count'],40)
        self.assertTrue(all(isinstance(c,str) and c.startswith('get_') for c in self.client.calls))
    def test_each_operator_confirmation_is_required_before_getters(self):
        for key in ('calibration_confirmed','sign_confirmed','no_contact_confirmed'):
            args=dict(calibration_confirmed=True,sign_confirmed=True,no_contact_confirmed=True,force_settings=self.settings);args[key]=False
            with self.assertRaises(ValueError):api.build_controller_profile(self.client,self.root,**args)
            self.assertEqual(self.client.calls,[])
    def test_excess_residual_force_and_torque_are_detailed_without_a_profile(self):
        for field,value,text in (('force',2.,'剩余合力'),('torque',.2,'剩余合力矩')):
            setattr(self,field,value)
            with self.assertRaisesRegex(RobotError,text):self.build()
            self.assertFalse(list((self.root/'force_configuration').glob('*_profile.json')))
            setattr(self,field,.005)
    def test_motion_during_readonly_capture_is_rejected(self):
        self.bad_quality=True
        with self.assertRaisesRegex(RobotError,'stationary'):self.build()
    def test_active_tool_changes_during_capture_reject(self):
        self.change_tool=True
        with self.assertRaisesRegex(RobotError,'活动工具'):self.build()
    def test_cancel_before_getters_creates_no_profile(self):
        with self.assertRaisesRegex(RobotError,'取消'):self.build(cancel=lambda:True)
        self.assertEqual(self.client.calls,[])
    def test_evidence_mutation_is_detected_on_execution(self):
        p=self.build();ready=json.loads(Path(p['compensation_report']).read_text(encoding='utf-8'))
        Path(ready['capture_path']).write_text('changed',encoding='utf-8')
        with self.assertRaisesRegex(RobotError,'原始数据已变化'):execution.validate_profile(self.client,p['report_path'])
    def test_wrong_file_types_explain_their_role_without_controller_reads(self):
        for schema,text in ((api.READBACK_SCHEMA,'工具回读报告'),(api.EXTERNAL_CALIBRATION_SCHEMA,'标定声明'),
            ('cleanbot.force_compensation_validation.v1','残余验证报告')):
            path=self.root/'selected.json';api.write(path,{'schema':schema});self.client.calls.clear()
            with self.assertRaisesRegex(RobotError,text):execution.validate_profile(self.client,path)
            self.assertEqual(self.client.calls,[])
    def test_jsonl_is_identified_and_incomplete_profile_lists_all_missing_items(self):
        with self.assertRaisesRegex(RobotError,'采集记录'):execution.load_profile_file(self.root/'force_capture.jsonl')
        path=self.root/'missing.json';api.write(path,dict(schema=api.SCHEMA))
        with self.assertRaises(RobotError) as caught:execution.load_profile_file(path)
        self.assertIn('力方向确认',str(caught.exception));self.assertIn('tool_report',str(caught.exception))
    def test_single_pose_cannot_be_relabelled_as_full_validation(self):
        p=self.build();p['software_residual_validation_passed']=True;api.write(p['report_path'],p)
        with self.assertRaisesRegex(RobotError,'如实标为'):execution.validate_profile(self.client,p['report_path'])
    def test_gui_one_action_populates_execution_path_and_preserves_trajectory_tcp(self):
        # Positive workflow: the controller and trajectory must describe the same tool.
        self.client.tool.update(name='clawcamCL',pose=[0.,0.,.373,0.,0.,0.],payload=1.057,x=-12.,y=-32.,z=35.)
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PyQt5 import QtWidgets
        from ui.panels.force_calibration_panel import ForceCalibrationPanel
        application=QtWidgets.QApplication.instance() or QtWidgets.QApplication([]);errors=[]
        def submit(name,operation,callback=None,**kwargs):
            try:
                result=operation()
                if callback:callback(result)
                return result
            except Exception as error:errors.append(str(error))
        target=QtWidgets.QLineEdit();settings=dict(tool_tcp_mm_deg=[0,0,373,0,0,0])
        content=SimpleNamespace(current_settings=WipingSettings,status=QtWidgets.QLabel(),
            visual=SimpleNamespace(real_panel=SimpleNamespace(thresholds=lambda:fc.Thresholds(noise_force_n=.25))))
        service=SimpleNamespace(data_root=self.root,settings=settings,program=None,
            require=lambda:self.client,force_cancel=threading.Event())
        owner=SimpleNamespace(service=service,content=content,
            window=SimpleNamespace(submit=submit,real_force_sample=SimpleNamespace(emit=lambda row:None)),
            host=SimpleNamespace(controller_owned=False,_robot_pending=False,
                trajectory_panel=SimpleNamespace(compact=SimpleNamespace(force_profile=target))))
        panel=ForceCalibrationPanel(owner)
        panel.quick_profile.click();self.assertFalse(target.text());self.assertFalse(self.client.calls)
        panel.external_confirm.setChecked(True);panel.sign_confirmed.setChecked(True);panel.quick_no_contact.setChecked(True)
        panel.quick_profile.click();application.processEvents();self.assertEqual(errors,[])
        self.assertTrue(target.text().endswith('_profile.json'));self.assertEqual(settings['tool_tcp_mm_deg'][2],373)
        ready=json.loads(Path(json.loads(Path(target.text()).read_text(encoding='utf-8'))['compensation_report']).read_text(encoding='utf-8'))
        self.assertEqual(ready['thresholds']['noise_force_n'],.25)
        self.assertEqual(ready['thresholds_source'],'caller_diagnostic_values')
        self.assertEqual(panel.tcp_fields[2].value(),373.);self.assertEqual([f.value() for f in panel.com],[-12.,-32.,35.])
        self.assertEqual(json.loads(Path(target.text()).read_text(encoding='utf-8'))['tool']['name'],'clawcamCL')
        execution.load_profile_file(target.text())
        panel.resize(1160,780);panel.show();application.processEvents()
        panel.grab().save(str(ROOT/'force_profile_guidance.png'))
        panel.close();panel.deleteLater();application.processEvents()


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
