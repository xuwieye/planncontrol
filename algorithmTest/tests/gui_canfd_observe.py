"""Ordinary trajectory's Gemini 336L UI. The dispatched service is a mock."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'd405_handeye'))
from PyQt5 import QtCore, QtWidgets
import config
from cleanbot_hardware.editor_program import SCHEMA
from cleanbot_hardware.visual_servo import load_calibration
from ui.panels.trajectory_panel import BoardWindow
from ui.panels.canfd_observe import CanfdObserve

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class OrdinaryObserveTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        for guard in (patch('socket.create_connection', side_effect=AssertionError('no device I/O')),
                      patch.object(config, 'CAMERA_BACKEND', config.GEMINI_BACKEND),
                      patch.object(config, 'GEMINI_SERIAL', 'camera-a')):
            guard.start()
            self.addCleanup(guard.stop)
        self.path = root / 'result.json'
        self.path.write_text(json.dumps(dict(
            camera=dict(backend=config.GEMINI_BACKEND, serial='camera-a'),
            X=[[int(i == j) for j in range(4)] for i in range(4)])), encoding='utf8')
        service = self.service = NS(
            program=dict(schema=SCHEMA, evidence={'point_cloud': dict(path='cloud.npz', sha256='a'*64)}),
            config=NS(execution_mode='canfd_stream'), busy=False, path=root/'joint_program.json', digest='b'*64,
            execution_phase_index=None, execution_selection=('b'*64, None), execute_checked=Mock())
        compact = self.compact = QtWidgets.QWidget()
        compact.panel = NS(host=NS())
        self.jobs = []
        w = self.window = NS(
            normal_busy=False, service=service, compact=compact, peer_busy=lambda: False,
            confirm=QtWidgets.QCheckBox(compact), configure=Mock(), failure=Mock(), _diagnostic=Mock(),
            submit=lambda name, worker: self.jobs.append((name, worker)),
            progress=QtWidgets.QLabel(compact), show_joints=Mock())
        compact.window = w
        self.ui = compact.canfd_observe = CanfdObserve(compact)
        def invalidate():
            w.confirm.setChecked(False)
            self.ui.sync()
        w.invalidate = invalidate
        self.ui.sync()

    def tearDown(self):
        self.compact.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        app.processEvents()

    def enable(self):
        self.ui.check.setChecked(True)
        self.ui.handeye.setText(str(self.path))

    def dispatch(self):
        BoardWindow._submit_checked_execution(self.window, True, 27)

    def test_off_keeps_original_call_even_without_handeye_or_cloud(self):
        self.assertFalse(self.ui.check.isChecked())
        self.assertTrue(self.ui.handeye.isHidden())
        self.path.unlink()
        self.service.program.clear()
        self.dispatch()
        self.jobs.pop()[1]()
        self.assertNotIn('visual_servo', self.service.execute_checked.call_args.kwargs)

    def test_enable_and_file_choice_clear_confirmation_and_lock_while_busy(self):
        self.window.confirm.setChecked(True)
        self.ui.check.setChecked(True)
        self.assertFalse(self.window.confirm.isChecked())
        self.window.confirm.setChecked(True)
        with patch.object(QtWidgets.QFileDialog, 'getOpenFileName', return_value=(str(self.path), '')):
            self.ui.browse.click()
        self.assertFalse(self.window.confirm.isChecked())
        self.assertEqual(self.ui.handeye.text(), str(self.path))
        self.assertFalse(self.jobs)
        for owner, name in ((self.window, 'normal_busy'), (self.service, 'busy'), (self.window, 'peer_busy')):
            with patch.object(owner, name, (lambda: True) if name == 'peer_busy' else True):
                self.ui.sync()
                for widget in (self.ui.check, self.ui.handeye, self.ui.browse):
                    self.assertFalse(widget.isEnabled())
        self.ui.sync()
        self.assertTrue(self.ui.handeye.isEnabled())

    def test_whole_or_phase_passes_only_observe_with_frozen_calibration_and_guards(self):
        self.enable()
        for phase in (None, 1):
            self.service.execution_phase_index = phase
            self.service.execution_selection = selection = (self.service.digest, phase)
            self.ui.sync()
            self.dispatch()
            name, job = self.jobs.pop()
            self.assertEqual(name, '执行')
            job()
            kwargs = self.service.execute_checked.call_args.kwargs
            self.assertEqual(kwargs['expected_stop_epoch'], 27)
            self.assertIs(kwargs['expected_selection'], selection)
            self.assertTrue(kwargs['operator_confirmed'] and kwargs['controller_identity_confirmed'])
            self.assertEqual(kwargs['visual_servo'], dict(
                mode='observe', handeye_path=str(self.path.resolve()),
                handeye_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest()))
        self.path.write_text('{}')
        with self.assertRaisesRegex(ValueError, '变化'):
            load_calibration(kwargs['visual_servo'])

    def test_legacy_depth_only_or_explicit_cloud(self):
        self.enable()
        with patch.dict(self.service.program,evidence={}):
            self.ui.sync()
            self.assertFalse(self.ui.reference.isHidden())
            self.assertNotIn('reference_path',self.ui.options()['visual_servo'])
            self.ui.begin()
            self.ui.feedback(dict(mode='observe',valid=False,stamp_s=time.monotonic(),depth_only=True,
                                  depth_points=3200,roi_points=111,ring_median_z_mm=2.4))
            self.assertIn('3200',self.ui.readout.text())
            self.assertIn('XY 偏差未知',self.ui.readout.text())
            snapshot=self.path.with_name('point_cloud_current_base.npy')
            snapshot.write_bytes(b'test')
            self.ui.reference.setText(str(snapshot))
            self.assertEqual(self.ui.options()['visual_servo']['reference_sha256'],hashlib.sha256(b'test').hexdigest())
            self.service.digest='changed'
            self.ui.sync()
            self.assertFalse(self.ui.reference.text())

    def test_registration_is_optional_exclusive_and_frozen(self):
        self.enable()
        self.assertTrue(self.ui.registration.isHidden())
        with patch.dict(self.service.program, evidence={}):
            self.ui.sync()
            self.assertFalse(self.ui.registration.isHidden())
            self.assertNotIn('registration_path', self.ui.options()['visual_servo'])
            self.window.confirm.setChecked(True)
            path = self.path.with_name('registration.json')
            path.write_bytes(b'{}')
            with patch.object(QtWidgets.QFileDialog, 'getOpenFileName', return_value=(str(path), '')):
                self.ui.choose_registration.click()
            self.assertFalse(self.window.confirm.isChecked())
            self.assertFalse(self.ui.reference.isEnabled())
            self.dispatch()
            self.jobs.pop()[1]()
            opts = self.service.execute_checked.call_args.kwargs['visual_servo']
            self.assertEqual(opts['registration_path'], str(path.resolve()))
            self.assertEqual(opts['registration_sha256'], hashlib.sha256(b'{}').hexdigest())
            self.assertNotIn('reference_path', opts)
            self.ui.reference.setText('snapshot')
            with self.assertRaisesRegex(ValueError, '只能选择一项'):
                self.ui.options()
            self.ui.reference.clear()
            self.ui.registration.setText(str(self.path))
            with self.assertRaisesRegex(ValueError, 'registration.json'):
                self.ui.options()
            self.service.execution_phase_index = 1
            self.ui.sync()
            self.assertFalse(self.ui.registration.text())
            self.assertTrue(self.ui.reference.isEnabled())

    def test_current_report_persists_after_feedback_and_history_is_read_only(self):
        self.enable()
        report = self.ui.report
        self.ui.begin()
        self.assertFalse(report.view.isEnabled())
        item = dict(status='ready', summary='重叠区 65%', text='点到 Mesh\nP95 1.6 mm', path='本次报告')
        report.result(dict(visual_servo=dict(inspection=item)))
        self.ui.finish()
        self.ui.sync()
        self.assertIn('65%', report.summary.text())
        self.assertTrue(report.view.isEnabled())
        path = self.path.with_name('visual_report.json')
        path.write_text(json.dumps(dict(schema='cleanbot.visual_inspection.v1',
                                        summary='历史', text='历史数据 <b>原文</b>')), encoding='utf8')
        dialogs = []
        def capture(dialog):
            body = dialog.findChild(QtWidgets.QPlainTextEdit)
            dialogs.append((dialog.windowTitle(), body.isReadOnly(), body.toPlainText()))
        with patch.object(QtWidgets.QFileDialog, 'getOpenFileName', return_value=(str(path), '')), \
             patch.object(QtWidgets.QDialog, 'exec_', capture), \
             patch.object(QtWidgets.QMessageBox, 'warning') as warning:
            report.history.click()
            report.view.click()
            self.assertEqual(len(dialogs), 2)
            self.assertIn('历史', dialogs[0][0])
            self.assertIn('<b>原文</b>', dialogs[0][2])
            self.assertTrue(all(row[1] for row in dialogs))
            self.assertIn(item['text'], dialogs[1][2])
            self.assertIn('65%', report.summary.text())
            path.write_text('{"schema":"other","text":"invalid"}', encoding='utf8')
            report.history.click()
            warning.assert_called_once()
            self.assertEqual(len(dialogs), 2)
        self.assertFalse(self.jobs)
        self.service.busy = True
        self.ui.sync()
        self.assertFalse(report.view.isEnabled() or report.history.isEnabled())

    def test_preview_export_preserves_only_the_matching_unbound_choice(self):
        self.enable()
        for digest, bound, keep in [('a'*64, None, True), ('b'*64, None, False),
                                    ('a'*64, dict(path='snapshot', sha256='c'*64), False)]:
            self.compact.panel.pending_ik = dict(report_sha256='a'*64)
            self.service.program = None
            self.ui.sync()
            self.ui.registration.setText('registration.json')
            with self.ui.loading_preview('a'*64):
                self.compact.panel.pending_ik = None
                self.ui.sync()
                self.assertFalse(self.ui.registration.text())
                evidence = dict(report_sha256=digest)
                if bound:
                    evidence['point_cloud'] = bound
                self.service.program = dict(schema=SCHEMA, evidence=evidence)
                self.ui.sync()
            self.assertEqual(bool(self.ui.registration.text()), keep)
            self.assertEqual(self.ui.registration.isHidden(), bool(bound))
        self.assertFalse(self.jobs)

    def test_failed_run_does_not_reuse_previous_client_result(self):
        self.enable()
        report = self.ui.report
        old = dict(status='ready', summary='旧结果', text='旧报告')
        self.service.client = NS(last_connected_summary=dict(visual_servo=dict(inspection=old)))
        self.ui.begin()
        report.failed()
        self.assertFalse(report.view.isEnabled())
        self.assertNotIn('旧结果', report.summary.text())
        self.assertIn('未知', report.summary.text())
        self.ui.begin()
        item = dict(status='error', summary='无重叠区域', text='不可评价')
        self.service.client.last_connected_summary = dict(visual_servo=dict(inspection=item))
        report.failed()
        self.assertIn('无重叠区域', report.summary.text())
        self.assertIn('未知', report.summary.text())
        self.ui.handeye.clear()
        self.assertFalse(report.view.isEnabled())

    def test_no_silent_fallback_on_damaged_binding_preview_or_serial_mismatch(self):
        self.enable()
        with patch.dict(self.service.program, evidence={'point_cloud':{}}):
            self.dispatch()
            self.assertIn('配准云', self.window.failure.call_args.args[1])
        with patch.object(self.compact.panel.host, 'stitch_panel', NS(live_preview=lambda: True), create=True):
            self.dispatch()
            self.assertIn('预览', self.window.failure.call_args.args[1])
        with patch.object(config, 'GEMINI_SERIAL', 'another'):
            self.dispatch()
            self.assertIn('序列号', self.window.failure.call_args.args[1])
        self.path.unlink()
        self.dispatch()
        self.assertIn('result.json', self.window.failure.call_args.args[1])
        self.assertFalse(self.jobs)

    def test_other_modes_clear_observe(self):
        self.enable()
        self.service.config.execution_mode = 'teach_replay'
        self.dispatch()
        self.assertFalse(self.jobs)
        self.ui.sync()
        self.assertTrue(self.ui.isHidden())
        self.assertFalse(self.ui.check.isChecked())
        self.service.config.execution_mode = 'canfd_stream'
        self.ui.sync()
        self.assertFalse(self.ui.check.isChecked())

    def test_canfd_feedback_fresh_rejected_stale_and_end(self):
        self.enable()
        self.ui.begin()
        def emit(**updates):
            row = dict(mode='observe', valid=True, offset_tool_mm=[.31, -.44], stamp_s=time.monotonic())
            row.update(updates)
            BoardWindow._moving_feedback(self.window, dict(motion_progress=dict(
                execution_mode='canfd_stream', visual_servo=row)))
        emit()
        self.assertIn('(+0.31, -0.44)', self.ui.readout.text())
        emit(valid=False, status='遮挡')
        self.assertIn('未知', self.ui.readout.text())
        self.assertIn('遮挡', self.ui.readout.text())
        self.assertNotIn('0.31', self.ui.readout.text())
        emit(stamp_s=time.monotonic() - .4)
        self.assertIn('过期', self.ui.readout.text())
        emit(offset_tool_mm=[float('nan'), 1.])
        self.assertIn('未知', self.ui.readout.text())
        emit()
        loop = QtCore.QEventLoop()
        QtCore.QTimer.singleShot(260, loop.quit)
        loop.exec_()
        self.assertIn('过期', self.ui.readout.text())
        self.ui.finish()
        emit()
        self.assertIn('结束', self.ui.readout.text())


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0]], verbosity=2)
