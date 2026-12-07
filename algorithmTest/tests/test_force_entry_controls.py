"""Native Qt button routes one selected-phase positioning job; no devices."""
import os,sys,tempfile,threading,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'d405_handeye'))
from PyQt5 import QtCore,QtGui,QtWidgets
from cleanbot_hardware.client import HardwareConfig,RobotError
from cleanbot_hardware.force_wiping import WipingSettings
from ui.panels.force_execution_controls import ForceExecutionControls
from ui.panels.trajectory_panel import BoardWindow
from ui.widgets.wheel_guard import install_wheel_guard
app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([]);install_wheel_guard()


class Service:
    def __init__(self,root):
        self.config=HardwareConfig(allow_motion=False,speed_percent=30,canfd_frequency_hz=50)
        self.client=SimpleNamespace(config=self.config,motion_lock=threading.Lock())
        self.guard=threading.Lock();self.busy=False;self.stop_epoch=0;self.run_cancel=threading.Event()
        self.data_root=root;self.settings={'return_speed_percent':2};self.path=root/'joint.json'
        self.digest='source';self.invalidated=0
        self.program={'phases':[dict(name='segment_A',waypoints_deg=[[0]*7,[1]*7]),
            dict(name='segment_B',waypoints_deg=[[2]*7,[3]*7])]}
    def _idle(self):
        if self.busy:raise RobotError('busy')
    def require(self):return self.client
    def invalidate(self):self.invalidated+=1


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.service=Service(self.root)
        self.jobs=[];self.failures=[];self.moves=[];self.visual=[];self.feedback=[]
        self.force=SimpleNamespace(owns_controller=False,content=SimpleNamespace(current_settings=WipingSettings))
        self.window=SimpleNamespace(service=self.service,normal_busy=False,configure=lambda:None,
            submit=self.submit,failure=lambda *a:self.failures.append(a),
            moving_feedback=SimpleNamespace(emit=self.feedback.append))
        self.preferences=QtCore.QSettings(str(self.root/'preferences.ini'),QtCore.QSettings.IniFormat)
        self.compact=SimpleNamespace(window=self.window,panel=SimpleNamespace(host=SimpleNamespace(force_panel=self.force)),
            confirm=QtWidgets.QCheckBox(),execution_preferences=self.preferences,
            live_view=SimpleNamespace(begin_run=lambda:self.visual.append('begin'),end_run=self.visual.append))
        self.panel=ForceExecutionControls(self.compact);self.panel.sync()
        self.profile_patch=patch('cleanbot_hardware.force_execution.load_profile_file',return_value={'tool':{'name':'brush'}})
        self.profile_patch.start();self.panel.profile.setText(str(self.root/'profile.json'))
        self.operation_patch=patch('cleanbot_hardware.force_entry.position',side_effect=self.fake_position)
        self.operation_patch.start();self.panel.phase.setCurrentIndex(1);self.panel.sync()
    def tearDown(self):
        self.operation_patch.stop();self.profile_patch.stop();self.panel.close();self.panel.deleteLater()
        app.sendPostedEvents(None,QtCore.QEvent.DeferredDelete);app.processEvents();self.temp.cleanup()
    def submit(self,name,operation):
        self.jobs.append((name,operation));return object()
    def fake_position(self,client,root,program,profile,phase,**kwargs):
        self.assertTrue(client.config.allow_motion and self.service.busy and client.motion_lock.locked())
        self.moves.append(dict(phase=phase,**kwargs))
        if kwargs['cancel']():raise RobotError('queued positioning cancelled')
        return {'completed':True,'at_contact_start':True}
    def click(self):
        self.panel.position_start.click();app.processEvents()
    def test_only_separate_selected_phase_button_dispatches_and_consumes_confirmation(self):
        self.panel.wiping_speed.setValue(47)
        self.panel.entry_speed.setValue(8);self.compact.confirm.setChecked(True);self.click()
        self.assertFalse(self.compact.confirm.isChecked());self.assertEqual(self.jobs[0][0],'接触段首点定位')
        self.assertFalse(self.moves);self.assertEqual(len(self.jobs),1)
        result=self.jobs.pop()[1]()
        self.assertTrue(result['at_contact_start']);self.assertEqual(self.moves[0]['phase'],1)
        self.assertEqual(self.moves[0]['speed_percent'],8);self.assertTrue(self.moves[0]['confirmed'])
        self.assertFalse(self.moves[0]['allow_split_entry'])
        self.assertFalse(self.service.busy or self.service.client.motion_lock.locked() or self.service.client.config.allow_motion)
        self.assertEqual(self.service.config.speed_percent,30);self.assertEqual(self.service.invalidated,1)
        self.assertFalse(self.failures);self.assertEqual(self.visual,['begin'])
    def test_split_option_requires_new_confirmation_and_resets_with_phase(self):
        self.assertFalse(self.panel.split_entry.isChecked())
        self.compact.confirm.setChecked(True);self.panel.split_entry.setChecked(True)
        self.assertFalse(self.compact.confirm.isChecked())
        self.click();self.assertFalse(self.jobs)
        self.compact.confirm.setChecked(True);self.click();self.jobs.pop()[1]()
        self.assertTrue(self.moves[0]['allow_split_entry'])
        self.compact.confirm.setChecked(True);self.panel.phase.setCurrentIndex(0)
        self.assertFalse(self.panel.split_entry.isChecked() or self.compact.confirm.isChecked())
    def test_no_confirmation_or_profile_never_submits(self):
        self.click();self.assertFalse(self.jobs);self.assertIn('运动确认',self.panel.status.text())
        self.panel.profile.clear();self.compact.confirm.setChecked(True);self.click()
        self.assertFalse(self.jobs);self.assertIn('⑦',self.panel.status.text())
    def test_joint_arrival_with_tcp_error_shows_completion_and_review_status(self):
        self.compact.force_controls = self.panel
        window = SimpleNamespace(compact=self.compact, progress=QtWidgets.QLabel(),
                                 append=lambda message:None, _diagnostic=lambda *a,**kw:None)
        report = dict(phase_name='segment_B', at_contact_start=False,
                      last_feedback=dict(tcp_position_error_mm=216.027,tcp_angle_error_deg=26.676),
                      report_path='summary.json')
        BoardWindow.success(window,'接触段首点定位',report)
        self.assertEqual(self.visual, ['completed'])
        self.assertIn('首点关节目标',window.progress.text())
        self.assertIn('216.027 mm / 26.676°',window.progress.text())
        self.assertIn('按当前轨迹偏离设置检查',self.panel.status.text())
        self.assertIn('summary.json',self.panel.status.text())
        self.assertFalse(self.jobs)
    def test_switching_to_a_contact_phase_enables_positioning_before_motion_confirmation(self):
        self.panel.phase.setCurrentIndex(-1)
        self.assertFalse(self.panel.position_start.isEnabled() or self.panel.split_entry.isEnabled())
        self.panel.phase.setCurrentIndex(1)
        self.assertTrue(self.panel.position_start.isEnabled() and self.panel.split_entry.isEnabled())
        self.assertFalse(self.compact.confirm.isChecked())
        self.assertFalse(self.jobs)

    def test_force_sequence_dialog_keeps_user_order_roles_and_first_contact(self):
        self.service.program['phases'].append(dict(name='bridge',waypoints_deg=[[4]*7]))
        self.service.digest='three-segments';self.panel.sync()
        self.panel.phase.setCurrentIndex(0)
        self.compact.confirm.setChecked(True)
        def edit(dialog):
            for combo,role in zip(dialog.findChildren(QtWidgets.QComboBox),('contact','contact','transition')):
                combo.setCurrentIndex(combo.findData(role))
            for segment in (2,3):
                up=next(b for b in dialog.findChildren(QtWidgets.QPushButton)
                        if b.toolTip()==f'上移第 {segment} 段')
                up.click()
            dialog.findChild(QtWidgets.QDialogButtonBox).button(QtWidgets.QDialogButtonBox.Ok).click()
        with patch.object(QtWidgets.QDialog,'exec_',edit):
            self.panel.edit_sequence()
        self.assertEqual(self.panel._sequence,((1,'contact'),(2,'transition'),(0,'contact')))
        self.assertEqual(self.panel.phase.currentData(),1)
        self.assertEqual(self.panel.sequence_note.text(),'第 2 段力控 → 第 3 段衔接 → 第 1 段力控')
        self.assertFalse(self.compact.confirm.isChecked())
        self.assertFalse(self.jobs)
    def test_busy_owners_or_unselected_phase_disable_positioning(self):
        self.panel.phase.setCurrentIndex(-1);self.panel.sync();self.assertFalse(self.panel.position_start.isEnabled())
        self.panel.phase.setCurrentIndex(1);self.force.owns_controller=True;self.panel.sync()
        self.assertFalse(self.panel.position_start.isEnabled());self.force.owns_controller=False
        self.window.normal_busy=True;self.panel.sync();self.assertFalse(self.panel.position_start.isEnabled())
    def test_stop_epoch_between_click_and_worker_cancels_and_releases_ownership(self):
        self.compact.confirm.setChecked(True);self.click();self.service.stop_epoch+=1
        with self.assertRaisesRegex(RobotError,'cancelled'):self.jobs[0][1]()
        self.assertFalse(self.service.busy or self.service.client.motion_lock.locked() or self.service.client.config.allow_motion)
    def test_motion_lock_conflict_releases_service_without_positioning(self):
        self.compact.confirm.setChecked(True);self.click();self.service.client.motion_lock.acquire()
        try:
            with self.assertRaisesRegex(RuntimeError,'占用'):self.jobs[0][1]()
            self.assertFalse(self.service.busy);self.assertFalse(self.moves)
        finally:self.service.client.motion_lock.release()
    def test_rejected_submission_ends_live_view_without_motion(self):
        self.window.submit=lambda *a:None;self.compact.confirm.setChecked(True);self.click()
        self.assertEqual(self.visual,['begin','not_dispatched']);self.assertFalse(self.moves)
    def test_independent_speed_persists_clears_authorization_and_wheel_does_not_change_it(self):
        self.compact.confirm.setChecked(True);self.panel.entry_speed.setValue(17)
        self.assertFalse(self.compact.confirm.isChecked())
        self.assertEqual(self.preferences.value('execution/force_entry_speed',type=int),17)
        event=QtGui.QWheelEvent(QtCore.QPointF(4,4),QtCore.QPointF(4,4),QtCore.QPoint(),QtCore.QPoint(0,120),
            QtCore.Qt.NoButton,QtCore.Qt.NoModifier,QtCore.Qt.NoScrollPhase,False)
        app.sendEvent(self.panel.entry_speed,event);self.assertEqual(self.panel.entry_speed.value(),17)
        self.panel.resize(1200,1200);self.panel.show();app.processEvents()
        self.panel.grab().save(str(Path.cwd()/'force_entry_controls.png'))


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
