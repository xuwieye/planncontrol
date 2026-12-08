"""Tool-selection widgets with one synthetic shared handle; no device access."""
import copy,json,os,socket,sys,tempfile,threading,unittest
from pathlib import Path
from unittest.mock import patch

os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from PyQt5 import QtCore,QtWidgets
from gui_force_direction_smoke import Owner
from test_force_tool_selection import Controller
from cleanbot_hardware import force_calibration as api
from ui.panels.force_control_panel import ForceControlPanel

app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.owner=Owner(self.root)
        self.panel=self.owner.calibration;self.client=Controller();self.jobs=[]
        self.owner.service.force_cancel=threading.Event();self.owner.service.require=lambda:self.client
        self.owner.window.submit=self.submit
        self.network=patch.object(socket,'create_connection',side_effect=AssertionError('No controller sockets'))
        self.network.start()
        self.report=api.read_controller_tool(self.client,self.root,name='clawcamCL')
        self.panel.read_name.setText('clawcamCL');self.panel.controller_read(self.report)
        self.client.calls.clear()
    def tearDown(self):
        self.network.stop();self.owner.content._visual_delay.stop();self.owner.content.visual.real_panel.age_timer.stop()
        for widget in (self.owner.calibration,self.owner.window,self.owner):widget.close();widget.deleteLater()
        app.sendPostedEvents(None,QtCore.QEvent.DeferredDelete);app.processEvents();self.temp.cleanup()
    def submit(self,name,operation,callback=None,**kwargs):
        self.jobs.append((name,operation,callback,kwargs));return object()
    def activate(self,accepted=True):
        with patch.object(self.panel,'confirmed',return_value=accepted):self.panel.activate_controller_btn.click()
    def confirm_readiness(self):
        for field in (self.panel.external_confirm,self.panel.sign_confirmed,self.panel.quick_no_contact):field.setChecked(True)
    def test_reading_named_tool_does_not_activate_and_explains_current_selection(self):
        self.assertEqual(self.client.active,'Clawcamer');text=self.panel.validation_label.text()
        self.assertIn('非活动工具 clawcamCL',text);self.assertIn('Clawcamer',text)
        self.assertFalse(any(isinstance(call,tuple) and call[0]=='activate' for call in self.client.calls))
    def test_only_explicit_confirmed_button_submits_selection_and_clears_old_profile(self):
        field=self.owner.host.trajectory_panel.compact.force_profile;field.setText('old_profile.json')
        self.confirm_readiness();self.owner.host.trajectory_panel.compact.confirm.setChecked(True)
        self.activate();self.assertEqual(len(self.jobs),1);self.assertEqual(self.jobs[0][0],'切换已有活动工具')
        self.assertEqual(field.text(),'');self.assertEqual(self.client.active,'Clawcamer')
        result=self.jobs[0][1]();self.jobs[0][2](result)
        self.assertEqual(self.client.active,'clawcamCL');self.assertEqual(self.panel.name.text(),'clawcamCL')
        self.assertEqual(self.panel.tcp_fields[2].value(),373.)
        self.assertEqual(self.panel.mass.value(),1.057)
        self.assertFalse(self.panel.external_confirm.isChecked());self.assertFalse(self.panel.sign_confirmed.isChecked())
        self.assertFalse(self.panel.quick_no_contact.isChecked())
        self.assertFalse(self.owner.host.trajectory_panel.compact.confirm.isChecked())
        self.assertIn('活动工具已回读确认',self.panel.validation_label.text())
    def test_declining_confirmation_does_not_submit_or_clear_existing_profile(self):
        field=self.owner.host.trajectory_panel.compact.force_profile;field.setText('old_profile.json')
        self.activate(False);self.assertEqual(self.jobs,[]);self.assertEqual(field.text(),'old_profile.json')
    def test_name_edited_since_read_requires_new_read_and_submits_nothing(self):
        self.panel.read_name.setText('otherTool');self.activate()
        self.assertEqual(self.jobs,[]);self.assertIn('重新读取',self.panel.result.toPlainText())
    def test_wrong_trajectory_tcp_cannot_submit_tool_selection(self):
        self.owner.service.settings['tool_tcp_mm_deg']=[0,0,176.46,0,0,0];self.activate()
        self.assertEqual(self.jobs,[]);self.assertIn('373',self.panel.result.toPlainText())
        self.assertEqual(self.client.active,'Clawcamer')
    def test_shared_owner_disables_the_selection_button(self):
        self.owner.host.controller_owned=True;ForceControlPanel.refresh(self.owner)
        self.assertFalse(self.panel.activate_controller_btn.isEnabled())
        self.owner.host.controller_owned=False;ForceControlPanel.refresh(self.owner)
        self.assertTrue(self.panel.activate_controller_btn.isEnabled())
    def test_readiness_freezes_selected_name_and_trajectory_tcp_for_worker(self):
        self.confirm_readiness();self.panel.quick_profile.click();self.assertEqual(len(self.jobs),1)
        self.panel.read_name.setText('changed');self.owner.service.settings['tool_tcp_mm_deg'][2]=999.
        with patch.object(api,'build_controller_profile',return_value={}) as build:self.jobs[0][1]()
        self.assertEqual(build.call_args.kwargs['expected_tool_name'],'clawcamCL')
        self.assertEqual(build.call_args.kwargs['expected_tcp_mm_deg'],[0,0,373,0,0,0])
    def test_wrong_active_tool_rejected_before_capture_and_never_saved_to_eight(self):
        self.confirm_readiness();self.panel.quick_profile.click()
        with patch('cleanbot_hardware.force_commissioning.capture') as capture,self.assertRaisesRegex(Exception,'Clawcamer.*clawcamCL'):
            self.jobs[0][1]()
        capture.assert_not_called();self.assertFalse(list((self.root/'force_configuration').glob('*_profile.json')))
        self.assertEqual(self.owner.host.trajectory_panel.compact.force_profile.text(),'')


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
