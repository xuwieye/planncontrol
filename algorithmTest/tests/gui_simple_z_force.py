"""Simple Z-force UI: synthetic dispatch only; no SDK handle or device I/O."""
import copy
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace as N
import unittest
from unittest.mock import patch

os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from PyQt5 import QtCore,QtGui,QtWidgets
from cleanbot_hardware.client import HardwareConfig
from cleanbot_hardware.force_limits import DEFAULT_WRENCH_LIMITS
from cleanbot_hardware.force_wiping import WipingSettings
from ui.panels.force_execution_controls import ForceExecutionControls
from ui.widgets.wheel_guard import install_wheel_guard
from gui_force_direction_smoke import Owner

app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
install_wheel_guard()


class Harness:
    def __init__(self,root):
        self.jobs=[];self.failures=[];self.visual=[];self.feedback=[]
        self.saved=WipingSettings(target_force_n=7.,adaptive_posture=True,
            axis_profile='z_force_other_spring',tool_z_sign=1,measured_force_z_sign=-1)
        self.profile_bytes=json.dumps({'force_settings_defaults':asdict(self.saved)}).encode()
        (root/'profile.json').write_bytes(self.profile_bytes)
        self.service=N(config=HardwareConfig(canfd_frequency_hz=50),busy=False,
            path=root/'joint.json',data_root=root,digest='synthetic',settings={},
            program={'phases':[{'name':'contact','waypoints_deg':[[0.]*7,[1.]*7]}]},
            guard=threading.RLock(),stop_epoch=0,run_cancel=threading.Event())
        self.service.client=N(config=self.service.config,motion_lock=threading.Lock())
        self.service.require=lambda:self.service.client;self.service._idle=lambda:None
        self.real=N(plot=N(rows=[],update=lambda:None),latest=None,field=QtWidgets.QComboBox())
        self.real.field.addItems(['raw','sensor','work','tool'])
        self.content=N(current_settings=lambda:self.saved,visual=N(real_panel=self.real))
        self.force=N(owns_controller=False,content=self.content,window=N(real_force_sample=N(emit=lambda _:None)))
        self.window=N(service=self.service,normal_busy=False,configure=lambda:None,
            submit=self.submit,failure=lambda *args:self.failures.append(args),
            moving_feedback=N(emit=self.feedback.append))
        self.preferences=QtCore.QSettings(str(root/'preferences.ini'),QtCore.QSettings.IniFormat)
        self.compact=N(window=self.window,panel=N(host=N(force_panel=self.force)),
            confirm=QtWidgets.QCheckBox(),execution_preferences=self.preferences,
            live_view=N(begin_run=lambda:self.visual.append('begin'),end_run=self.visual.append))
        self.panel=ForceExecutionControls(self.compact)
        self.panel.sync();self.panel.profile.setText(str(root/'profile.json'))
        self.panel.phase.setCurrentIndex(0);self.panel.sync()

    def submit(self,name,operation):self.jobs.append((name,operation));return object()

    def close(self):
        self.panel.close();self.panel.deleteLater();self.real.field.deleteLater();self.compact.confirm.deleteLater()


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.network_guard=patch('socket.create_connection',side_effect=AssertionError('no device I/O'))
        self.network_guard.start()
        self.profile_guard=patch('cleanbot_hardware.force_execution.load_profile_file',return_value={'tool':{'name':'brush'}})
        self.profile_guard.start();self.h=Harness(self.root);self.p=self.h.panel

    def tearDown(self):
        self.h.close();self.profile_guard.stop();self.network_guard.stop()
        app.sendPostedEvents(None,QtCore.QEvent.DeferredDelete);app.processEvents();self.temp.cleanup()

    def test_default_simple_controls_show_actual_override_without_changing_seven(self):
        self.assertTrue(self.p.simple_z_force.isChecked())
        self.assertEqual([self.p.simple_target.value(),self.p.simple_min.value(),self.p.simple_max.value()],[5.,1.,10.])
        self.assertFalse(self.p.advanced_toggle.isChecked());self.assertTrue(self.p.advanced.isHidden())
        settings,limits=self.p.execution_parameters()
        self.assertEqual(settings.sdk_parameters()['control_mode'],[3,3,4,3,3,3])
        self.assertFalse(settings.adaptive_posture);self.assertEqual(settings.target_force_n,5.)
        self.assertEqual((settings.tool_z_sign,settings.measured_force_z_sign),(1,-1))
        self.assertEqual(limits['contact_settle_s'],.2)
        self.assertEqual((limits['contact_min_force_n'],limits['contact_max_force_n']),(1.,10.))
        self.assertEqual(self.h.saved.axis_profile,'z_force_other_spring');self.assertEqual(self.h.saved.target_force_n,7.)
        self.assertEqual((self.root/'profile.json').read_bytes(),self.h.profile_bytes)
        self.assertIn('⑧本次归一目标 5 N',self.p.parameters.text())
        self.assertIn('实测工具 Fz -5 N',self.p.parameters.text())

    def test_unchecked_uses_original_settings_and_original_narrow_band(self):
        self.p.simple_z_force.setChecked(False)
        settings,limits=self.p.execution_parameters()
        self.assertIs(settings,self.h.saved)
        self.assertNotIn('contact_min_force_n',limits);self.assertNotIn('contact_max_force_n',limits)
        self.assertEqual(limits['contact_settle_s'],1.);self.assertEqual(limits['contact_tolerance_n'],.75)
        self.assertTrue(self.p.limits['contact_tolerance_n'].isEnabled())
        self.assertFalse(self.p.simple_target.isEnabled())
        self.assertIn('沿用⑦',self.p.parameters.text())

    def test_runtime_boundaries_checked_before_submit_and_no_silent_clamping(self):
        for lower,target,upper,z_limit in ((5,5,10,15),(1,10,10,15),(11,5,10,15),(1,5,10,9)):
            with self.subTest(values=(lower,target,upper,z_limit)):
                self.p.simple_min.setValue(lower);self.p.simple_target.setValue(target)
                self.p.simple_max.setValue(upper);self.p.wrench_limits['max_force_z_n'].setValue(z_limit)
                self.h.compact.confirm.setChecked(True);self.p.run()
                self.assertFalse(self.h.jobs);self.assertFalse(self.h.visual)
                self.assertTrue(self.h.failures)
                self.assertEqual((self.p.simple_min.value(),self.p.simple_target.value(),self.p.simple_max.value()),
                    (float(lower),float(target),float(upper)))
        self.p.simple_target.setValue(25.);self.assertEqual(self.p.simple_target.value(),25.)

    def test_upper_pressure_may_equal_z_protection_independently_of_xy(self):
        from cleanbot_hardware.force_stream import validate_limits
        self.p.simple_max.setValue(12.)
        self.p.wrench_limits['max_force_z_n'].setValue(12.)
        self.p.wrench_limits['max_force_x_n'].setValue(3.)
        settings,limits=self.p.execution_parameters()
        effective=validate_limits(limits,settings)
        self.assertEqual(effective['contact_max_force_n'],effective['max_force_z_n'])
        self.assertNotIn('max_force_n',effective)

    def test_pressure_changes_persist_and_clear_authorization(self):
        self.h.compact.confirm.setChecked(True);self.p.simple_target.setValue(6.5)
        self.assertFalse(self.h.compact.confirm.isChecked())
        self.p.simple_min.setValue(2.);self.p.simple_max.setValue(11.)
        self.p.simple_z_force.setChecked(False)
        prefs=self.h.preferences
        self.assertEqual(prefs.value('execution/simple_z_force/target_force_n',type=float),6.5)
        self.assertEqual(prefs.value('execution/simple_z_force/contact_min_force_n',type=float),2.)
        self.assertEqual(prefs.value('execution/simple_z_force/contact_max_force_n',type=float),11.)
        self.assertFalse(prefs.value('execution/simple_z_force/enabled',type=bool))
        self.assertFalse(self.h.jobs)

    def test_reopen_restores_preferences_without_connecting_or_authorizing(self):
        self.p.simple_target.setValue(6.);self.p.simple_min.setValue(2.);self.p.simple_max.setValue(12.)
        self.p.simple_z_force.setChecked(False)
        panel=ForceExecutionControls(self.h.compact)
        try:
            self.assertFalse(panel.simple_z_force.isChecked())
            self.assertEqual((panel.simple_target.value(),panel.simple_min.value(),panel.simple_max.value()),(6.,2.,12.))
            self.assertFalse(self.h.compact.confirm.isChecked());self.assertFalse(self.h.jobs)
        finally:panel.close();panel.deleteLater()

    def test_simple_mode_hides_advanced_fields_using_automatic_or_inactive_values(self):
        self.p.advanced_toggle.setChecked(True);self.assertFalse(self.p.advanced.isHidden())
        for name,field in self.p.limits.items():
            active=name in ('max_offset_mm','max_tilt_deg','contact_timeout_s')
            self.assertEqual(field.isEnabled(),active,name)
            self.assertEqual(field.isHidden(),not active,name)
            self.assertEqual(self.p.limit_form.labelForField(field).isHidden(),not active,name)
        _,limits=self.p.execution_parameters()
        self.assertEqual(set(limits),{'max_offset_mm','max_tilt_deg','contact_timeout_s',
            'contact_min_force_n','contact_max_force_n','contact_settle_s', *DEFAULT_WRENCH_LIMITS})

    def test_wrench_limits_visible_in_both_modes_and_persist(self):
        fields=self.p.wrench_limits
        self.assertEqual({key:field.value() for key,field in fields.items()},DEFAULT_WRENCH_LIMITS)
        self.assertFalse(self.p.advanced_toggle.isChecked())
        for simple in (True,False):
            self.p.simple_z_force.setChecked(simple)
            self.assertTrue(all(field.isEnabled() and not field.isHidden() and not field.parent().isHidden()
                                for field in fields.values()))
        self.h.compact.confirm.setChecked(True)
        custom={'max_force_x_n':8.25,'max_force_y_n':11.5,'max_force_z_n':12.,'max_torque_nm':1.75}
        for key,value in custom.items():
            fields[key].setValue(value)
        self.assertFalse(self.h.compact.confirm.isChecked())
        panel=ForceExecutionControls(self.h.compact)
        try:
            self.assertEqual({key:field.value() for key,field in panel.wrench_limits.items()},custom)
        finally:panel.close();panel.deleteLater()
        self.assertFalse(self.h.jobs)

    def test_force_offset_label_matches_transport_and_force_modes(self):
        label=self.p.limit_form.labelForField(self.p.limits['max_offset_mm'])
        self.assertEqual(label.text(),'TCP 总位移上限')
        self.assertTrue(self.p.frequency.isHidden())
        self.p.transport.setCurrentIndex(self.p.transport.findData('force_joint_stream'))
        self.assertEqual(label.text(),'工具 Z 补偿上限')
        self.assertFalse(self.p.frequency.isHidden())
        self.p.simple_z_force.setChecked(False)
        self.assertEqual(label.text(),'TCP 总位移上限')

    def test_busy_service_and_shared_owner_disable_all_execution_parameters(self):
        for owner,attribute in ((self.h.window,'normal_busy'),(self.h.service,'busy'),(self.h.force,'owns_controller')):
            with self.subTest(owner=attribute):
                setattr(owner,attribute,True);self.p.sync()
                for field in (self.p.simple_z_force,self.p.simple_target,self.p.simple_min,self.p.simple_max,
                        self.p.execute,self.p.position_start,self.p.wiping_speed,*self.p.wrench_limits.values()):
                    self.assertFalse(field.isEnabled())
                setattr(owner,attribute,False);self.p.sync()
        self.assertTrue(self.p.simple_target.isEnabled())

    def test_wheel_guard_applies_to_all_new_numeric_controls(self):
        for field in (self.p.simple_target,self.p.simple_min,self.p.simple_max,self.p.wiping_speed,*self.p.wrench_limits.values()):
            field.setFocus();before=field.value()
            event=QtGui.QWheelEvent(QtCore.QPointF(4,4),QtCore.QPointF(4,4),QtCore.QPoint(),QtCore.QPoint(0,120),
                QtCore.Qt.NoButton,QtCore.Qt.NoModifier,QtCore.Qt.NoScrollPhase,False)
            app.sendEvent(field,event);self.assertEqual(field.value(),before)

    def test_both_transports_receive_frozen_simple_settings_and_range(self):
        original=asdict(self.h.saved)
        for transport,module in (('planned_movel','force_execution'),('force_joint_stream','force_stream')):
            with self.subTest(transport=transport):
                self.p.transport.setCurrentIndex(self.p.transport.findData(transport))
                self.p.frequency.setCurrentIndex(self.p.frequency.findData(50))
                self.p.wiping_speed.setValue(37)
                self.p.simple_target.setValue(6.)
                protection={'max_force_x_n':8.,'max_force_y_n':13.,'max_force_z_n':14.,'max_torque_nm':1.5}
                for key,value in protection.items():
                    self.p.wrench_limits[key].setValue(value)
                self.h.compact.confirm.setChecked(True)
                with patch('cleanbot_hardware.'+module+'.execute',return_value={'completed':True}) as execute:
                    self.p.run();self.assertFalse(self.h.compact.confirm.isChecked())
                    self.assertEqual(len(self.h.jobs),1)
                    name,operation=self.h.jobs.pop();self.assertEqual(name,'真实力控擦拭')
                    self.p.simple_target.setValue(7.)
                    self.p.wiping_speed.setValue(63)
                    self.p.wrench_limits['max_force_x_n'].setValue(9.)
                    self.p.wrench_limits['max_torque_nm'].setValue(2.25)
                    operation();args,kwargs=execute.call_args
                    self.assertEqual(args[4].axis_profile,'z_force_other_motion')
                    self.assertEqual(args[4].target_force_n,6.)
                    self.assertEqual((args[6]['contact_min_force_n'],args[6]['contact_max_force_n']),(1.,10.))
                    self.assertEqual(args[6]['contact_settle_s'],.2);self.assertTrue(kwargs['confirmed'])
                    self.assertEqual(kwargs['speed_percent'],37)
                    self.assertEqual({key:args[6][key] for key in protection},protection)
                    self.assertNotIn('max_force_n',args[6])
                    if transport=='force_joint_stream':
                        self.assertEqual(kwargs['frequency_hz'],50)
                        self.assertFalse(kwargs['verify_endpoint_position'])
                    else:self.assertNotIn('verify_endpoint_position',kwargs)
                self.assertFalse(self.h.service.busy or self.h.service.client.motion_lock.locked())
                self.assertEqual(self.h.service.config.speed_percent,5)
                self.assertEqual(self.h.service.client.config.speed_percent,5)
        self.assertEqual(asdict(self.h.saved),original)
        self.assertEqual((self.root/'profile.json').read_bytes(),self.h.profile_bytes)

    def test_wiping_speed_persists_separately_and_clears_confirmation(self):
        self.assertEqual(self.p.wiping_speed.value(),20)
        self.p.entry_speed.setValue(11)
        self.h.compact.confirm.setChecked(True)
        self.p.wiping_speed.setValue(33)
        self.assertFalse(self.h.compact.confirm.isChecked())
        self.assertEqual(self.p.entry_speed.value(),11)
        self.assertEqual(self.h.service.config.speed_percent,5)
        panel=ForceExecutionControls(self.h.compact)
        try:
            self.assertEqual(panel.entry_speed.value(),11)
            self.assertEqual(panel.wiping_speed.value(),33)
            self.assertFalse(self.h.jobs)
        finally:panel.deleteLater()

    def test_canfd_endpoint_position_check_is_manual_and_frozen_per_run(self):
        self.p.transport.setCurrentIndex(self.p.transport.findData('force_joint_stream'))
        check=self.p.endpoint_position_check
        self.assertTrue(check.isEnabled())
        self.assertFalse(check.isChecked())
        self.h.compact.confirm.setChecked(True)
        check.setChecked(True)
        self.assertFalse(self.h.compact.confirm.isChecked())
        self.h.compact.confirm.setChecked(True)
        with patch('cleanbot_hardware.force_stream.execute',return_value={'completed':True}) as execute:
            self.p.run()
            check.setChecked(False)
            self.h.jobs.pop()[1]()
        self.assertIs(execute.call_args.kwargs['verify_endpoint_position'],True)

    def test_advanced_dispatch_uses_guard_values_and_keeps_seven_settings(self):
        self.p.simple_z_force.setChecked(False)
        self.p.wrench_limits['max_force_y_n'].setValue(12.)
        self.h.compact.confirm.setChecked(True)
        with patch('cleanbot_hardware.force_execution.execute',return_value={'completed':True}) as execute:
            self.p.run();self.h.jobs.pop()[1]();args,_=execute.call_args
        self.assertIs(args[4],self.h.saved)
        self.assertNotIn('contact_min_force_n',args[6]);self.assertNotIn('contact_max_force_n',args[6])
        self.assertEqual(args[6]['max_force_y_n'],12.)
        self.assertNotIn('max_force_n',args[6])


class SevenSettingsTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.guard=patch('socket.create_connection',side_effect=AssertionError('no device I/O'));self.guard.start()
        self.owner=Owner(self.root);self.p=self.owner.content

    def tearDown(self):
        self.p._visual_delay.stop();self.p.visual.real_panel.age_timer.stop()
        self.owner.calibration.close();self.owner.calibration.deleteLater()
        self.owner.window.close();self.owner.window.deleteLater();self.owner.close();self.owner.deleteLater()
        app.sendPostedEvents(None,QtCore.QEvent.DeferredDelete);app.processEvents();self.guard.stop();self.temp.cleanup()

    def test_new_page_default_motion_and_legacy_mode_remains_loadable(self):
        self.assertEqual(self.p.axis_profile.currentData(),'z_force_other_motion')
        self.assertEqual(self.p.current_settings().sdk_parameters()['control_mode'],[3,3,4,3,3,3])
        self.assertFalse(self.p.adaptive.isEnabled())
        self.assertIn('不启用模式8',self.p.adaptive.toolTip())
        legacy=asdict(WipingSettings());legacy.pop('axis_profile');before=copy.deepcopy(legacy)
        self.p.apply_settings(legacy)
        self.assertEqual(self.p.axis_profile.currentData(),'legacy')
        self.assertEqual(self.p.current_settings().sdk_parameters()['control_mode'],[3,3,8,0,0,0])
        self.assertTrue(self.p.adaptive.isEnabled());self.assertEqual(legacy,before)

    def test_tool_save_reload_preserves_new_mode_and_original_file(self):
        self.owner.calibration.name.setText('brushNew');self.owner.calibration.mass.setValue(.4)
        self.owner.calibration.save_tool()
        path=self.root/'force_configuration/tools/brushNew.json';original=path.read_bytes()
        self.assertEqual(json.loads(original)['force_settings']['axis_profile'],'z_force_other_motion')
        self.p.apply_settings(asdict(WipingSettings()))
        self.owner.calibration.load_tool()
        self.assertEqual(self.p.axis_profile.currentData(),'z_force_other_motion')
        self.assertEqual(path.read_bytes(),original)


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
