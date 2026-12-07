"""Only fake controller getters; pendant evidence must not fake API calibration."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'d405_handeye')]
from cleanbot_hardware import force_calibration as api
from cleanbot_hardware.client import RobotError
from cleanbot_hardware.force_commissioning import FIELDS


class Controller:
    def __init__(self):
        self.lock=threading.RLock();self.calls=[]
        self.info=dict(arm_model='RXR75II',force_type='6FB')
        self.config=SimpleNamespace(ip='SYNTHETIC',port=8080)
        self.tool=dict(name='Clawcamer',pose=[0.,0.,.17646,0.,0.,0.],payload=.532,x=134.,y=-270.,z=106.)
        self.named=dict(self.tool,name='OtherTCP',pose=[0.,0.,.200,np.pi/2,0.,0.],x=.125,y=-.270,z=.106)
    def require(self):return self
    def rm_get_current_tool_frame(self):self.calls.append('get_current_tool');return 0,copy.deepcopy(self.tool)
    def rm_get_given_tool_frame(self,name):self.calls.append(('get_given_tool',name));return 0,copy.deepcopy(self.named)
    def rm_get_current_work_frame(self):self.calls.append('get_work');return 0,dict(name='Base',pose=[0.]*6)
    def rm_get_force_data(self):self.calls.append('get_force');return 0,{key:[.1]*6 for key in FIELDS}
    def rm_get_current_arm_state(self):self.calls.append('get_state');return 0,dict(joint=[0.]*7,pose=[0.]*6)


class Tests(unittest.TestCase):
    def setUp(self):self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.client=Controller()
    def tearDown(self):self.temp.cleanup()
    def snapshot(self):return api.read_controller_tool(self.client,self.root)

    def test_active_tool_physical_units_and_all_readonly_channels_are_preserved(self):
        report=self.snapshot()
        self.assertEqual(report['tool_tcp_mm_deg'],[0.,0.,176.46,0.,0.,0.])
        self.assertEqual(report['com_mm'],[134.,-270.,106.]);self.assertEqual(report['mass_kg'],.532)
        self.assertEqual(report['sdk_field_units']['center_of_mass'],'mm')
        self.assertTrue(report['selected_tool_is_active']);self.assertTrue(report['tool_readback_verified'])
        self.assertFalse(report['tool_write_verified']);self.assertFalse(report['controller_parameters_written'])
        self.assertFalse(report['sensor_calibration']['completion_flag_readable'])
        self.assertFalse(report['sensor_calibration']['calibration_verified'])
        self.assertEqual(set(report['force_observation']['force']),set(FIELDS))
        self.assertTrue(Path(report['report_path']).is_file())
        self.assertTrue(all(isinstance(c,str) and c.startswith('get_') for c in self.client.calls))

    def test_named_tool_is_not_activated_and_angles_are_converted_to_degrees(self):
        report=api.read_controller_tool(self.client,self.root,name='OtherTCP')
        self.assertFalse(report['selected_tool_is_active']);self.assertEqual(self.client.tool['name'],'Clawcamer')
        self.assertAlmostEqual(report['tool_tcp_mm_deg'][3],90.)
        self.assertEqual(report['com_mm'],[125.,-270.,106.])
        self.assertEqual(report['raw_sdk_readback']['x'],.125)
        self.assertEqual(report['sdk_field_units']['center_of_mass'],'m')
        self.assertEqual(report['tool_unit_normalization']['com_scale_to_mm'],1000)
        self.assertIn(('get_given_tool','OtherTCP'),self.client.calls)
        with self.assertRaisesRegex(RobotError,'选中对应实物工具'):
            api.record_external_calibration(self.client,self.root,report['report_path'],confirmed=True)

    def test_named_active_tool_uses_current_getter_and_preserves_sub_mm(self):
        self.client.tool['x']=134.567
        report=api.read_controller_tool(self.client,self.root,name='Clawcamer')
        self.assertTrue(report['selected_tool_is_active']);self.assertEqual(report['com_mm'][0],134.567)
        self.assertFalse(any(isinstance(c,tuple) and c[0]=='get_given_tool' for c in self.client.calls))
        self.assertEqual(report['tool_unit_normalization']['source_method'],'rm_get_current_tool_frame')

    def test_legacy_named_report_restores_mm_but_new_report_not_scaled_twice(self):
        report=api.read_controller_tool(self.client,self.root,name='OtherTCP')
        self.assertEqual(api.tool_from_readback_report(report)['x'],125.)
        legacy=copy.deepcopy(report);legacy.pop('tool_unit_normalization')
        legacy['readback']=copy.deepcopy(self.client.named)
        legacy['sdk_field_units']['center_of_mass']='mm' # Old incorrect declaration.
        self.assertEqual(api.tool_from_readback_report(legacy)['x'],125.)
        self.assertEqual(legacy['readback']['x'],.125)
        # Small mm values from the current getter must never be rescaled by magnitude.
        self.client.tool['x']=.134
        current=self.snapshot();current.pop('tool_unit_normalization')
        self.assertEqual(api.tool_from_readback_report(current)['x'],.134)

    def test_unknown_report_unit_contract_or_endpoint_is_refused(self):
        report=self.snapshot();report['tool_unit_normalization']['contract']='unknown'
        with self.assertRaisesRegex(RobotError,'单位标记'):api.tool_from_readback_report(report)
        with self.assertRaisesRegex(RobotError,'单位来源'):api.normalize_controller_tool(self.client.tool,source='unknown')

    def test_missing_mass_or_nonfinite_tcp_does_not_produce_snapshot(self):
        for mutate in (lambda t:t.pop('payload'),lambda t:t['pose'].__setitem__(1,float('nan'))):
            original=copy.deepcopy(self.client.tool);mutate(self.client.tool)
            with self.assertRaises(RobotError):self.snapshot()
            self.client.tool=original
        self.assertFalse(list((self.root/'force_configuration').glob('*controller_tool_readback*')))

    def test_getter_error_never_records_success(self):
        self.client.rm_get_current_tool_frame=lambda:(-2,{})
        with self.assertRaises(RobotError):self.snapshot()
        self.assertFalse(list((self.root/'force_configuration').glob('*controller_tool_readback*')))

    def test_declaration_requires_explicit_confirmation_and_does_not_claim_motion(self):
        snap=self.snapshot()
        with self.assertRaisesRegex(ValueError,'示教器确认'):
            api.record_external_calibration(self.client,self.root,snap['report_path'])
        report=api.record_external_calibration(self.client,self.root,snap['report_path'],confirmed=True)
        self.assertTrue(report['operator_confirmed']);self.assertFalse(report['controller_completion_signal'])
        self.assertFalse(report['motion_observed_finished']);self.assertFalse(report['software_calibration_motion_performed'])
        self.assertEqual(report['readback_report_sha256'],api.sha(snap['report_path']))

    def test_context_changed_after_snapshot_cannot_be_declared(self):
        snap=self.snapshot();self.client.tool['payload']=.9
        with self.assertRaisesRegex(RobotError,'重新读取'):
            api.record_external_calibration(self.client,self.root,snap['report_path'],confirmed=True)

    def evidence(self):
        snap=self.snapshot();declaration=api.record_external_calibration(self.client,self.root,snap['report_path'],confirmed=True)
        context=api.read_context(self.client)
        record=self.root/'force_capture.jsonl';record.write_text(json.dumps(dict(context=context))+'\n',encoding='utf-8')
        path=self.root/'quality.json';path.write_text(json.dumps(dict(schema='cleanbot.force_compensation_validation.v1',
            observed_validation_passed=True,poses=[dict(path=str(record),sha256=api.sha(record))])),encoding='utf-8')
        now=max(Path(snap['report_path']).stat().st_mtime,Path(declaration['report_path']).stat().st_mtime)+2
        os.utime(record,(now,now));os.utime(path,(now+1,now+1))
        return snap,declaration,record,path

    def test_external_calibration_plus_new_residual_evidence_can_build_bound_profile(self):
        snap,declaration,record,path=self.evidence()
        profile=api.build_profile(self.client,self.root,snap['report_path'],declaration['report_path'],path,
            calibration_confirmed=True,sign_confirmed=True,force_settings={'tool_z_sign':1})
        self.assertEqual(profile['calibration_evidence_source'],'operator_declaration_of_pendant_calibration')
        self.assertEqual(profile['tool_evidence_source'],'controller_api2_read_only')
        self.assertFalse(profile['internal_sensor_parameters_exported'])
        self.assertTrue(profile['software_residual_validation_passed'])
        from cleanbot_hardware.force_execution import validate_profile
        self.assertEqual(validate_profile(self.client,profile['report_path'])['tool']['pose'][2],.17646)

    def test_readback_and_statement_alone_never_replace_residual_validation(self):
        snap,declaration,record,path=self.evidence()
        failed=json.loads(path.read_text());failed['observed_validation_passed']=False;path.write_text(json.dumps(failed))
        with self.assertRaisesRegex(ValueError,'报告未通过'):
            api.build_profile(self.client,self.root,snap['report_path'],declaration['report_path'],path,
                calibration_confirmed=True,sign_confirmed=True)

    def test_record_must_follow_readback_and_statement(self):
        snap,declaration,record,path=self.evidence();os.utime(record,(1,1))
        with self.assertRaisesRegex(ValueError,'早于'):
            api.build_profile(self.client,self.root,snap['report_path'],declaration['report_path'],path,
                calibration_confirmed=True,sign_confirmed=True)

    def test_statement_must_bind_same_unchanged_readback(self):
        snap,declaration,record,path=self.evidence()
        with Path(snap['report_path']).open('a',encoding='utf-8') as stream:stream.write(' ')
        with self.assertRaisesRegex(ValueError,'不一致或已变化'):
            api.build_profile(self.client,self.root,snap['report_path'],declaration['report_path'],path,
                calibration_confirmed=True,sign_confirmed=True)

    def test_gui_read_populates_only_tool_inputs_and_preserves_trajectory_tcp(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PyQt5 import QtWidgets
        from cleanbot_hardware.force_wiping import WipingSettings
        from ui.panels.force_calibration_panel import ForceCalibrationPanel
        application=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        errors=[]
        def submit(title,operation,callback=None,**kwargs):
            try:
                result=operation()
                if callback:callback(result)
                return result
            except Exception as error:errors.append(str(error))
        profile=QtWidgets.QLineEdit('previous_profile.json')
        settings=dict(tool_tcp_mm_deg=[0.,0.,373.,0.,0.,0.])
        service=SimpleNamespace(data_root=self.root,settings=settings,program=None,require=lambda:self.client)
        content=SimpleNamespace(
            axis_profile=QtWidgets.QComboBox(),sign=QtWidgets.QComboBox(),adaptive=QtWidgets.QComboBox(),
            force=QtWidgets.QDoubleSpinBox(),normal_speed=QtWidgets.QDoubleSpinBox(),angular_speed=QtWidgets.QDoubleSpinBox())
        owner=SimpleNamespace(service=service,window=SimpleNamespace(submit=submit),
            content=content,
            host=SimpleNamespace(controller_owned=False,_robot_pending=False,
                trajectory_panel=SimpleNamespace(compact=SimpleNamespace(force_profile=profile))))
        panel=ForceCalibrationPanel(owner)
        panel.read_controller_btn.click();application.processEvents()
        self.assertEqual(errors,[]);self.assertEqual(panel.name.text(),'Clawcamer')
        self.assertEqual([f.value() for f in panel.com],[134.,-270.,106.])
        self.assertEqual(panel.tcp_fields[2].value(),176.46);self.assertEqual(settings['tool_tcp_mm_deg'][2],373.)
        self.assertFalse(panel.calibration_report);self.assertFalse(profile.text())
        self.assertIn('未修改⑤⑥',panel.tcp_label.text())
        panel.external_confirm.setChecked(True);panel.external_btn.click();application.processEvents()
        self.assertEqual(errors,[]);self.assertTrue(panel.calibration_report)
        self.assertFalse(panel.calibration_confirmed.isChecked());self.assertFalse(panel.validation_report)
        # Reload a config saved before the fix. The raw report still has correct SDK values.
        path=Path(panel.tool_report)
        old_report=json.loads(path.read_text(encoding='utf-8'))
        old_report.pop('sdk_field_units')
        old_report['com_mm']=[134000.,-270000.,106000.]
        path.write_text(json.dumps(old_report),encoding='utf-8')
        original_hash=api.sha(path)
        folder=self.root/'force_configuration'/'tools';folder.mkdir()
        (folder/'Clawcamer.json').write_text(json.dumps(dict(
            schema='cleanbot.tool_commissioning_config.v1',name='Clawcamer',mass_kg=.532,
            com_mm=[3000.,-3000.,3000.],tcp_mm_deg=[0.,0.,176.46,0.,0.,0.],
            sensor_pose_mm_deg=[0.]*6,points_deg=[],force_settings=asdict(WipingSettings()),
            tool_report=str(path))),encoding='utf-8')
        panel.new_tool()
        panel.refresh_tools()
        panel.load_tool()
        self.assertEqual([field.value() for field in panel.com],[134.,-270.,106.])
        self.assertEqual(api.sha(path),original_hash)
        # An invalid readback is reported as such instead of silently saturating the fields.
        self.client.tool['x']=3001.
        panel.read_controller_btn.click()
        self.assertIn('3001.0',panel.result.toPlainText())
        self.assertEqual(panel.com[0].value(),134.)
        panel.close();panel.deleteLater();application.processEvents()


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
