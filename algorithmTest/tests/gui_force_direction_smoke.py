"""Real widgets, synthetic telemetry only; no SDK handle, sockets or motion."""
import copy,json,os,sys,tempfile,unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from PyQt5 import QtCore,QtGui,QtWidgets
from cleanbot_hardware.force_wiping import WipingSettings
from ui.panels.force_wiping_dialog import ForceWipingPanel
from ui.panels.force_calibration_panel import ForceCalibrationPanel
from ui.panels.force_control_panel import ForceControlPanel
from ui.widgets.wheel_guard import install_wheel_guard


class Window(QtWidgets.QWidget):
    real_force_sample=QtCore.pyqtSignal(object)
    def __init__(self,service):super().__init__();self.service=service;self.feedback=[]
    def accept_feedback(self,state):self.feedback.append(state)


class Owner(QtWidgets.QWidget):
    def __init__(self,root):
        super().__init__()
        self.service=SimpleNamespace(path=None,digest='unchanged',program=None,client=None,
            settings=dict(tool_tcp_mm_deg=[0.,0.,373.,0.,0.,0.],tool_geometry_mm={}),
            data_root=root,capturing_force=False)
        self.window=Window(self.service);self.panel=self
        compact=SimpleNamespace(confirm=QtWidgets.QCheckBox(),force_profile=QtWidgets.QLineEdit())
        self.host=SimpleNamespace(controller_owned=False,_robot_pending=False,
            trajectory_panel=SimpleNamespace(compact=compact,owns_controller=False))
        self.content=ForceWipingPanel(self);self.calibration=ForceCalibrationPanel(self)
        self.stop_btn=QtWidgets.QPushButton()
    @property
    def owns_controller(self):return False
    def can_acquire(self):return ''


class GuiDirectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([]);install_wheel_guard()
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.owner=Owner(Path(self.temp.name));self.panel=self.owner.content
        self.socket_guard=patch('socket.create_connection',side_effect=AssertionError('no device I/O'));self.socket_guard.start()
    def tearDown(self):
        self.socket_guard.stop()
        self.owner.content._visual_delay.stop();self.owner.content.visual.real_panel.age_timer.stop()
        self.owner.calibration.close();self.owner.calibration.deleteLater()
        self.owner.window.close();self.owner.window.deleteLater();self.owner.close();self.owner.deleteLater()
        self.app.processEvents();self.temp.cleanup()

    def test_independent_controls_display_command_and_expected_reaction(self):
        self.assertIsNone(self.panel.measured_sign.currentData())
        self.panel.measured_sign.setCurrentIndex(self.panel.measured_sign.findData(-1))
        settings=self.panel.current_settings()
        self.assertEqual(settings.sdk_parameters()['desired_force'][2],5.)
        self.assertEqual(settings.expected_measured_force_z(),-5.)
        text=self.panel.mode_details.text()
        self.assertIn('期望实测工具Fz = -5.000',text)
        self.assertIn('不改变SDK命令或控制器内部闭环符号',text)
        self.assertIn('固定板轻触验证',text)

    def test_wheel_cannot_change_reaction_sign_even_when_focused(self):
        combo=self.panel.measured_sign;combo.setCurrentIndex(combo.findData(-1));combo.setFocus()
        before=combo.currentIndex()
        event=QtGui.QWheelEvent(QtCore.QPointF(4,4),QtCore.QPointF(4,4),QtCore.QPoint(),QtCore.QPoint(0,120),
            QtCore.Qt.NoButton,QtCore.Qt.NoModifier,QtCore.Qt.NoScrollPhase,False)
        self.app.sendEvent(combo,event)
        self.assertEqual(combo.currentIndex(),before)

    def test_new_and_legacy_settings_apply_without_mutating_source(self):
        saved=asdict(WipingSettings(tool_z_sign=1,measured_force_z_sign=-1));before=copy.deepcopy(saved)
        self.panel.apply_settings(saved);self.assertEqual(self.panel.current_settings().measured_force_z_sign,-1)
        self.assertEqual(saved,before)
        legacy=asdict(WipingSettings(tool_z_sign=-1));legacy.pop('measured_force_z_sign');before=copy.deepcopy(legacy)
        self.panel.apply_settings(legacy)
        self.assertIsNone(self.panel.measured_sign.currentData())
        self.assertEqual(self.panel.current_settings().expected_measured_force_z(),-5.)
        self.assertEqual(legacy,before)

    def test_tool_save_reload_and_legacy_file_load_keep_original_bytes(self):
        c=self.owner.calibration;c.name.setText('brushA');c.mass.setValue(.4)
        self.panel.apply_settings(asdict(WipingSettings(measured_force_z_sign=-1)));c.save_tool()
        path=Path(self.temp.name)/'force_configuration/tools/brushA.json'
        self.assertEqual(json.loads(path.read_text(encoding='utf-8'))['force_settings']['measured_force_z_sign'],-1)
        self.panel.apply_settings(asdict(WipingSettings()));c.load_tool()
        self.assertEqual(self.panel.current_settings().measured_force_z_sign,-1)
        legacy=json.loads(path.read_text(encoding='utf-8'));legacy['force_settings'].pop('measured_force_z_sign')
        path.write_text(json.dumps(legacy),encoding='utf-8');original=path.read_bytes()
        c.sign_confirmed.setChecked(True);c.load_tool()
        self.assertIsNone(self.panel.current_settings().measured_force_z_sign)
        self.assertFalse(c.sign_confirmed.isChecked());self.assertEqual(path.read_bytes(),original)

    def test_profile_defaults_display_both_signs_and_legacy_remains_none(self):
        c=self.owner.calibration
        profile=dict(report_path='synthetic_profile.json',force_settings_defaults=asdict(WipingSettings(measured_force_z_sign=-1)))
        before=copy.deepcopy(profile);c.profile_saved(profile)
        self.assertEqual(self.panel.current_settings().measured_force_z_sign,-1);self.assertEqual(profile,before)
        legacy=dict(report_path='legacy_profile.json',force_settings_defaults=asdict(WipingSettings(tool_z_sign=-1)))
        legacy['force_settings_defaults'].pop('measured_force_z_sign');before=copy.deepcopy(legacy);c.profile_saved(legacy)
        self.assertIsNone(self.panel.current_settings().measured_force_z_sign)
        self.assertEqual(self.panel.current_settings().tool_z_sign,-1);self.assertEqual(legacy,before)

    def test_legacy_preview_normalizes_missing_field_without_rewriting_payload(self):
        settings=asdict(self.panel.current_settings());settings.pop('measured_force_z_sign')
        payload=dict(settings=settings,phases=[]);before=copy.deepcopy(payload)
        with patch.object(self.panel.visual,'set_reference') as accepted:
            self.panel.accept_preview(payload);accepted.assert_called_once_with(payload)
        self.assertEqual(payload,before)

    def test_shared_controller_ownership_disables_both_direction_controls(self):
        self.owner.host.controller_owned=True;ForceControlPanel.refresh(self.owner)
        self.assertFalse(self.panel.sign.isEnabled());self.assertFalse(self.panel.measured_sign.isEnabled())
        self.owner.host.controller_owned=False;ForceControlPanel.refresh(self.owner)
        self.assertTrue(self.panel.sign.isEnabled());self.assertTrue(self.panel.measured_sign.isEnabled())

    def test_telemetry_distinguishes_command_raw_fz_and_normalized_pressure(self):
        real=self.panel.visual.real_panel
        sample=dict(sequence=1,response_monotonic_s=1.,read_latency_s=.001,force_state_skew_s=.001,
            state={'joint':[0.]*7},force={'tool_zero_force_data':[0,0,-4.5,0,0,0]},
            execution=dict(phase='establishing_contact',desired_tool_z_force_n=5.,expected_measured_force_z_n=-5.,
                measured_signed_tool_z_force_n=4.5,contact_detected=True))
        real.accept_sample(sample);text=real.quality.text()
        for value in ('SDK命令力 +5.00N','期望实测Fz -5.00N','原始工具Fz -4.50N','归一接触压力 +4.50N'):
            self.assertIn(value,text)
        self.assertEqual(self.owner.window.feedback,[sample['state']])

    def test_force_plot_virtual_target_is_negative_reaction_not_positive_command(self):
        # Render the real plot as a top-level widget so a hidden parent layout
        # cannot shrink it to its empty initial geometry during grab().
        from ui.panels.real_force_panel import WrenchPlot
        plot=WrenchPlot();plot.resize(640,500);plot.field='tool_zero_force_data'
        for time in (1.,2.):
            plot.rows.append(dict(response_monotonic_s=time,force={'tool_zero_force_data':[0,0,-1.7,0,0,0]},
                execution=dict(desired_tool_z_force_n=5.,expected_measured_force_z_n=-5.)))
        image=plot.grab().toImage();self.assertEqual((image.width(),image.height()),(640,500))
        yellow_rows=[]
        for y in range(20,224):
            colors=[image.pixelColor(x,y) for x in range(60,610)]
            if sum(100<c.red()<200 and 50<c.green()<140 and c.blue()<40 for c in colors)>60:yellow_rows.append(y)
        self.assertTrue(yellow_rows,'expected signed reaction target must be drawn')
        self.assertGreater(min(yellow_rows),190,'-5N target must be below raw -1.7N, not at SDK +5N')
        plot.close();plot.deleteLater()

    def test_canvas_arrows_label_command_and_expected_reaction_separately(self):
        canvas=self.panel.visual.reference_canvas
        payload=dict(tool_tcp_mm_deg=[0,0,373,0,0,0],tool_geometry_mm={'head_diameter':50},
            settings=asdict(WipingSettings(measured_force_z_sign=-1)),
            phases=[dict(name='test',contact=True,tcp_matrices=[np.eye(4).tolist()])])
        canvas.set_reference(payload);canvas.resize(640,480)
        with patch.object(canvas,'arrow') as arrows:canvas.grab()
        calls=arrows.call_args_list
        command=next(c.args for c in calls if len(c.args)>4 and c.args[4]=='SDK +5N')
        reaction=next(c.args for c in calls if len(c.args)>4 and c.args[4]=='反力Fz -5N')
        self.assertGreater(command[2][2],0);self.assertLess(reaction[2][2],0)


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
