"""④ waypoint GUI, synthetic positions, no controller, camera or movement."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'd405_handeye'))
from PyQt5.QtCore import QEvent, Qt
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox
from ui.panels.stitch_panel import StitchPanel
from ui.panels.stitch_positions import SCHEMA, read_positions

app = QApplication.instance() or QApplication([])


class PositionTests(unittest.TestCase):
    def setUp(self):
        guard = patch('socket.create_connection', side_effect=AssertionError('no network'))
        guard.start()
        self.addCleanup(guard.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/'points.json'
        self.panel = StitchPanel()
        self.editor = self.panel.position_editor
        self.calls = []
        self.panel.action_requested.connect(lambda cmd, label, options: self.calls.append((cmd,options)))

    def tearDown(self):
        self.panel.deleteLater()
        app.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()

    def test_manual_capture_and_drag_teaching_are_separate_actions(self):
        p = self.panel
        p.btn_capture.click()
        p.set_dragging(True)
        p.btn_mark_position.click()
        p.add_position([0.]*7)
        self.assertEqual(self.calls,[('stitch.capture',p.settings()),('stitch.mark_position',{})])
        self.assertFalse(self.editor.confirm.isEnabled())
        p.set_dragging(False)
        self.assertFalse(self.editor.start.isEnabled())

    def test_ordered_capture_snapshots_once_including_capture_settings(self):
        p, w = self.panel, self.editor
        a, b = [0.]*7, [17.]*7
        p.add_position(a)
        p.add_position(b)
        p.btn_positions.click()
        w.confirm.click()
        self.assertTrue(w.start.isEnabled())
        w.up.click()
        self.assertFalse(w.start.isEnabled())
        w.confirm.click()
        w.speed.setValue(7)
        self.assertFalse(w.start.isEnabled())
        w.confirm.click()
        w.start.click()
        w.start.click()
        w.remove.click()
        self.assertEqual(w.rows, [a])
        self.assertEqual(self.calls,[('stitch.auto_capture',dict(
            p.settings(),positions=[b,a],speed=7,confirmed=True))])
        self.assertFalse(w.confirm.isChecked())

    def test_degree_values_roundtrip_and_invalid_files_leave_existing_rows(self):
        w = self.editor
        self.panel.add_position([1.000001,2,3,4,-5,6,7])
        with patch.object(QFileDialog,'getSaveFileName',return_value=(str(self.path),'')):
            w.save.click()
        rows = read_positions(self.path)
        self.assertEqual(rows,w.rows)
        w.remove.click()
        with patch.object(QFileDialog,'getOpenFileName',return_value=(str(self.path),'')):
            w.load.click()
            self.assertEqual(rows,w.rows)
            for invalid in ([1]*6, [True]*7, [float('nan')]*7, [400.]*7, ['1']*7):
                self.path.write_text(json.dumps(dict(schema=SCHEMA,positions_deg=[[2.]*7,invalid])))
                w.confirm.click()
                w.load.click()
                self.assertFalse(w.confirm.isChecked())
                self.assertEqual(rows,w.rows)
            self.path.write_text(json.dumps(dict(schema=SCHEMA,positions_deg=[[3.]*7])))
            with patch.object(QMessageBox,'question',return_value=QMessageBox.No):
                w.load.click()
                self.assertEqual(rows,w.rows)
        self.assertFalse(self.calls)

    def test_named_positions_keep_speed_and_order_without_motion(self):
        w = self.editor
        a, b = [0.]*7, [0.]*7
        a[4], b[4] = 158.918, .546
        self.path.write_text(json.dumps(dict(schema=SCHEMA, positions_deg=[a,b],
                                   names=['vis1-4','vis1-5'], speed_percent=5)))
        with patch.object(QFileDialog,'getOpenFileName',return_value=(str(self.path),'')):
            w.load.click()
        self.assertEqual(w.speed.value(),5)
        self.assertIn('158.372°',w.span.text())
        self.assertFalse(w.start.isEnabled())
        self.assertEqual(w.table.verticalHeaderItem(0).text(),'vis1-4')
        w.down.click()
        w.speed.setValue(6)
        with patch.object(QFileDialog,'getSaveFileName',return_value=(str(self.path),'')):
            w.save.click()
        data=json.loads(self.path.read_text(encoding='utf8'))
        self.assertEqual((data['names'],data['positions_deg'],data['speed_percent']),
                         (['vis1-5','vis1-4'],[b,a],6))
        self.assertEqual(self.calls,[])
        w.confirm.click()
        w.start.click()
        self.assertEqual(self.calls[0][1]['speed'],6)
        self.assertEqual(self.calls[0][1]['positions'],[b,a])

    def test_invalid_speed_rejected_and_old_files_reset_to_three(self):
        w = self.editor
        self.panel.add_position([1.]*7)
        w.speed.setValue(5)
        old=dict(schema=SCHEMA,positions_deg=[[2.]*7])
        with patch.object(QFileDialog,'getOpenFileName',return_value=(str(self.path),'')), \
                patch.object(QMessageBox,'question',return_value=QMessageBox.Yes):
            for value in (False,True,0,11,1.5,'10',None):
                self.path.write_text(json.dumps(dict(old,speed_percent=value)))
                w.confirm.click()
                w.load.click()
                self.assertFalse(w.confirm.isChecked())
                self.assertEqual((w.rows,w.speed.value()),([[1.]*7],5))
            self.path.write_text(json.dumps(old))
            w.load.click()
            self.assertEqual((w.rows,w.speed.value()),([[2.]*7],3))
            self.assertFalse(self.calls)

    def test_resume_is_explicit_and_passes_full_plan_once(self):
        w = self.editor
        rows = [[float(i)]*7 for i in range(6)]
        doc = dict(schema=SCHEMA, positions_deg=rows, speed_percent=5,
                   names=[f'vis1-{i+1}' for i in range(6)])
        self.path.write_text(json.dumps(doc))
        with patch.object(QFileDialog,'getOpenFileName',return_value=(str(self.path),'')):
            w.load.click()
        self.panel.btn_positions.click()
        self.assertFalse(w.resume.isEnabled())
        w.table.setCurrentCell(3,0)
        self.assertTrue(w.resume.isEnabled())
        self.assertFalse(w.resume.isChecked())
        self.assertIn('vis1-1',w.plan.text())
        w.confirm.click()
        w.resume.click()
        self.assertFalse(w.start.isEnabled())
        for detail in ('第 4 点','vis1-4','剩余 3 点','5%','原地补拍','移动'):
            self.assertIn(detail,w.plan.text())
        w.confirm.click()
        w.start.click()
        w.start.click()
        self.assertEqual(self.calls,[('stitch.auto_capture',dict(
            self.panel.settings(),positions=rows,speed=5,confirmed=True,start_index=4))])
        self.assertFalse(w.resume.isChecked())
        self.assertFalse(w.confirm.isChecked())
        self.panel.btn_positions.click()
        w.confirm.click()
        w.start.click()
        self.assertNotIn('start_index',self.calls[-1][1])

    def test_resume_revoked_on_edits_selection_and_dialog_changes(self):
        w = self.editor
        for i in range(4):
            self.panel.add_position([i]*7)
        self.panel.btn_positions.click()
        with patch.object(QFileDialog,'getOpenFileName',return_value=('', '')):
            for change in (lambda: w.table.setCurrentCell(2,0), w.table.clearSelection,
                           lambda: w.speed.setValue(6), w.up.click, w.load.click, w.hide):
                w.table.setCurrentCell(1,0)
                w.table.selectRow(1)
                w.resume.click()
                w.confirm.click()
                self.assertTrue(w.resume.isChecked())
                self.assertTrue(w.start.isEnabled())
                change()
                self.assertFalse(w.resume.isChecked())
                self.assertFalse(w.confirm.isChecked())
                self.assertFalse(w.start.isEnabled())
        self.assertFalse(self.calls)

    def test_busy_locks_editor_and_manual_capture_stop_remains_accessible(self):
        p, w = self.panel,self.editor
        p.add_position([1.]*7)
        w.confirm.click()
        p.set_auto_running(True)
        p.set_busy(False)
        for button in (p.btn_capture,p.btn_new_session,p.btn_positions,p.btn_mark_position,
                       w.mark,w.remove,w.load,w.save,w.start,w.confirm,w.speed):
            self.assertFalse(button.isEnabled())
        self.assertFalse(p.btn_auto_stop.isHidden())
        p.btn_auto_stop.click()
        self.assertEqual(self.calls,[('stitch.auto_stop',{})])
        p.set_auto_running(False)
        self.assertTrue(p.btn_auto_stop.isHidden())
        self.assertTrue(p.btn_capture.isEnabled())
        self.assertFalse(w.confirm.isChecked())

    def test_hiding_or_adding_point_revokes_confirmation(self):
        self.panel.add_position([2.]*7)
        self.panel.btn_positions.click()
        w=self.editor
        w.confirm.click()
        w.hide()
        self.assertFalse(w.confirm.isChecked())
        w.show_editor()
        w.confirm.click()
        self.panel.add_position([3.]*7)
        self.assertFalse(w.confirm.isChecked())
        self.assertEqual((w.speed.value(),w.speed.minimum(),w.speed.maximum()),(3,1,10))
        self.assertLess(w.minimumSizeHint().width(),1280)
        self.assertLess(w.minimumSizeHint().height(),700)


class WindowTests(unittest.TestCase):
    def test_record_then_capture_with_preview_queue_and_saved_rows(self):
        import time
        from threading import Event
        from unittest.mock import Mock
        import config
        import numpy as np
        from test_scan_sequence import Arm, fx
        from ui.main_window import MainWindow

        root_temp = tempfile.TemporaryDirectory()
        self.addCleanup(root_temp.cleanup)
        root = Path(root_temp.name)
        (root/'motion_data').mkdir()
        (root/'motion_data'/'config.json').write_text('{"allow_motion": false}', encoding='utf8')
        for scope in (patch('socket.create_connection', side_effect=AssertionError('no network')),
                      patch.object(config, 'ROOT_DIR', root),
                      patch.object(config, 'STITCH_ROOT', root/'scans'),
                      patch.object(config, 'DATA_ROOT', root/'data')):
            scope.start()
            self.addCleanup(scope.stop)
        arm = Arm()
        arm.address = 'test'
        arm.disconnect = lambda: None
        camera = fx.FakeCamera(fx.FakeSession(fx.FakeScene(160,120,140,140),np.eye(4),
                               [fx.camera_pose_looking_at()]),root/'tmp',frames=1)
        camera.probe = Mock(return_value={'ok': True})
        w = MainWindow()
        w.client = arm
        w._live_stream = Mock(opened=False)
        w._camera_client = lambda: camera
        w._arm_powered = True
        logs = []
        w.log = lambda level, message: logs.append(str(message))
        p = w.stitch_panel
        editor = p.position_editor
        released = Event()
        def wait_for(predicate):
            end = time.monotonic() + 12
            while time.monotonic() < end:
                app.processEvents()
                if predicate():
                    return
                time.sleep(.01)
            self.fail(str(logs[-8:]))
        try:
            w.tabs.setCurrentIndex(3)
            p.chk_auto_zero.setChecked(True)
            p.chk_lingbot.setChecked(False)
            p.spin_frames.setValue(1)
            p.spin_depth_min.setValue(.15)
            p.spin_depth_max.setValue(1.)
            for n in (1, 2):
                arm.q = [float(n)]*7
                p.btn_mark_position.click()
                wait_for(lambda: len(editor.rows)==n)
            self.assertFalse(arm.moves)
            p.btn_positions.click()
            editor.confirm.click()
            w.camera_worker.submit('scan_release', lambda: released.wait(5))
            editor.start.click()
            self.assertIsNotNone(w._scan_sequence, logs)
            self.assertFalse(arm.moves or camera.calls)
            released.set()
            wait_for(lambda: w._scan_sequence is None)
            self.assertEqual(arm.moves,[([1.]*7,3),([2.]*7,3)],logs)
            self.assertEqual(camera.calls,2,logs)
            self.assertEqual(p.checked_indices(),[1,2],logs)
            self.assertEqual(p.progress.value(),100)
            self.assertEqual(len(list(root.rglob('scan.json'))),2)
            self.assertTrue(p.btn_mark_position.isEnabled())
            self.assertFalse(editor.confirm.isChecked())
        finally:
            released.set()
            if w._scan_sequence is not None:
                w._do_stitch_auto_stop({})
                wait_for(lambda: w._scan_sequence is None)
            w.close()
            w.deleteLater()
            app.sendPostedEvents(None,QEvent.DeferredDelete)
            app.processEvents()


if __name__ == '__main__':
    unittest.main(argv=sys.argv[:1],verbosity=2)
