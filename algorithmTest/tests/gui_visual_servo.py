"""Offline ⑧ visual-servo controls and handoff. No camera or robot access."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from gui_simple_z_force import Harness, app, QtCore, ForceExecutionControls
import config
from cleanbot_hardware.editor_program import SCHEMA


class VisualServoControlsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        for guard in (
            patch('socket.create_connection', side_effect=AssertionError('no network I/O')),
            patch('cleanbot_hardware.force_execution.load_profile_file', return_value={}),
            patch.object(config, 'CAMERA_BACKEND', config.GEMINI_BACKEND),
            patch.object(config, 'GEMINI_SERIAL', 'test-camera'),
        ):
            guard.start()
            self.addCleanup(guard.stop)
        self.h = Harness(self.root)
        self.p = self.h.panel
        self.h.service.program.update(schema=SCHEMA, evidence={
            'point_cloud': {'path': 'synthetic.npz', 'sha256': '1'*64}})
        self.result = self.root/'result.json'
        self.calibration = {'camera': {'backend': config.GEMINI_BACKEND, 'serial': 'test-camera'},
                            'X': [[int(i == j) for j in range(4)] for i in range(4)]}
        self.result.write_text(json.dumps(self.calibration), encoding='utf-8')

    def tearDown(self):
        self.h.close()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        app.processEvents()

    def enable(self, mode='correct'):
        self.p.transport.setCurrentIndex(self.p.transport.findData('force_joint_stream'))
        self.p.visual_mode.setCurrentIndex(self.p.visual_mode.findData(mode))
        self.p.visual_handeye.setText(str(self.result))

    def dispatch(self):
        self.h.compact.confirm.setChecked(True)
        self.p.run()

    def test_default_does_not_read_calibration_or_change_dispatch(self):
        self.result.unlink()
        self.assertFalse(self.p.visual_mode.isEnabled())
        for transport, module in [('planned_movel', 'force_execution'), ('force_joint_stream', 'force_stream')]:
            self.p.transport.setCurrentIndex(self.p.transport.findData(transport))
            self.assertEqual(self.p.visual_mode.currentData(), 'off')
            with patch('cleanbot_hardware.'+module+'.execute') as execute:
                self.dispatch()
                self.h.jobs.pop()[1]()
                self.assertNotIn('visual_servo', execute.call_args.kwargs)

    def test_changes_clear_confirmation_and_never_persist_or_cross_programs(self):
        self.enable('observe')
        self.h.compact.confirm.setChecked(True)
        self.p.visual_mode.setCurrentIndex(self.p.visual_mode.findData('correct'))
        self.assertFalse(self.h.compact.confirm.isChecked())
        self.h.compact.confirm.setChecked(True)
        self.p.visual_handeye.clear()
        self.assertFalse(self.h.compact.confirm.isChecked())
        other = ForceExecutionControls(self.h.compact)
        try:
            self.assertEqual(other.visual_mode.currentData(), 'off')
            self.assertFalse(other.visual_handeye.text())
        finally:
            other.deleteLater()
        self.h.service.digest = 'different'
        self.p.sync()
        self.assertEqual(self.p.visual_mode.currentData(), 'off')
        self.enable()
        self.p.transport.setCurrentIndex(self.p.transport.findData('planned_movel'))
        self.assertEqual(self.p.visual_mode.currentData(), 'off')
        self.assertTrue(self.p.visual_handeye.isHidden())

    def test_locked_while_controller_in_use(self):
        self.enable()
        for owner, field in [(self.h.window, 'normal_busy'), (self.h.service, 'busy'),
                             (self.h.force, 'owns_controller')]:
            setattr(owner, field, True)
            self.p.sync()
            for widget in (self.p.visual_mode, self.p.visual_handeye, self.p.visual_browse):
                self.assertFalse(widget.isEnabled())
            setattr(owner, field, False)
            self.p.sync()
        self.assertTrue(self.p.visual_handeye.isEnabled())

    def test_report_follows_current_force_run_and_resets_on_phase_or_mode_change(self):
        report = self.p.visual_report
        self.assertTrue(report.isHidden())
        self.enable('observe')
        self.p.sync()
        self.assertFalse(report.isHidden())
        self.dispatch()
        item = dict(status='ready', summary='有效帧 12', text='Mesh 检测')
        self.h.service.client.last_force_summary = dict(visual_servo=dict(inspection=item))
        report.result(self.h.service.client.last_force_summary)
        self.assertIn('有效帧 12', report.summary.text())
        self.assertTrue(report.view.isEnabled())
        self.dispatch()
        self.assertFalse(report.view.isEnabled())
        report.failed()
        self.assertIn('未知', report.summary.text())
        self.assertNotIn('有效帧 12', report.summary.text())
        report.result(self.h.service.client.last_force_summary)
        self.p.phase.setCurrentIndex(-1)
        self.assertFalse(report.view.isEnabled())
        self.p.visual_mode.setCurrentIndex(0)
        self.p.sync()
        self.assertTrue(report.isHidden())

    def test_reject_missing_cloud_incompatible_axes_multi_phase_or_active_preview(self):
        self.enable()
        program = self.h.service.program
        host = self.h.compact.panel.host
        with patch.dict(program, evidence={}):
            self.dispatch()
            self.assertIn('配准云', self.p.status.text())
        self.p.simple_z_force.setChecked(False)
        self.dispatch()
        self.assertIn('六轴模式', self.p.status.text())
        self.p.simple_z_force.setChecked(True)
        self.p._sequence = ((0, 'contact'),)
        self.dispatch()
        self.assertIn('单接触段', self.p.status.text())
        self.p._sequence = ()
        host.stitch_panel = SimpleNamespace(live_preview=lambda: True)
        self.dispatch()
        self.assertIn('预览', self.p.status.text())
        host.stitch_panel = None
        host.connection_panel = SimpleNamespace(chk_auto_preview=SimpleNamespace(isChecked=lambda: True))
        self.dispatch()
        self.assertIn('预览', self.p.status.text())
        self.assertFalse(self.h.jobs or self.h.visual)

    def test_reject_missing_or_wrong_handeye_before_submit(self):
        self.enable('observe')
        self.p.visual_handeye.clear()
        self.dispatch()
        self.assertIn('result.json', self.p.status.text())
        self.p.visual_handeye.setText(str(self.result))
        for overrides in ({'camera': {'backend': 'd405', 'serial': 'test-camera'}},
                          {'camera': {'backend': config.GEMINI_BACKEND, 'serial': 'other'}},
                          {'X': [[0]*4]*4}):
            self.result.write_text(json.dumps({**self.calibration, **overrides}), encoding='utf-8')
            self.dispatch()
        self.assertEqual(len(self.h.failures), 4)
        self.assertFalse(self.h.jobs or self.h.visual)

    def test_frozen_options_and_live_readout(self):
        for mode in ('observe', 'correct'):
            self.enable(mode)
            sha = hashlib.sha256(self.result.read_bytes()).hexdigest()
            self.dispatch()
            self.assertFalse(self.h.compact.confirm.isChecked())
            self.result.write_text(json.dumps(self.calibration)+' ', encoding='utf-8')
            with patch('cleanbot_hardware.force_stream.execute') as execute:
                self.h.jobs.pop()[1]()
                options = execute.call_args.kwargs
                self.assertEqual(options['visual_servo'], {
                    'mode': mode, 'handeye_path': str(self.result.resolve()), 'handeye_sha256': sha})
                callback = options['on_sample']
                callback({'state': {}})
                visual = dict(mode=mode, status='观测通过', valid=True, offset_tool_mm=[1.2, -0.4],
                              applied_tool_mm=[0.1, -0.1] if mode=='correct' else [0., 0.], age_ms=35.,
                              residual_tool_mm=[1.1,-.3],cap_mm=.505)
                callback({'state': {}, 'execution': {'visual_servo': visual}})
                text = self.p.visual_readout.text()
                self.assertIn('(+1.20, -0.40)', text)
                self.assertIn('35 ms', text)
                if mode=='correct':
                    self.assertIn('(+1.10, -0.30)', text)
                    self.assertIn('本段上限', text)
                self.assertIn('(+0.10, -0.10)' if mode=='correct' else '(+0.00, +0.00)', text)
                visual.update(status='遮挡', valid=False, age_ms=None)
                callback({'state': {}, 'execution': {'visual_servo': visual}})
                self.assertIn('遮挡', self.p.visual_readout.text())
                self.assertIn('偏差 未知', self.p.visual_readout.text())


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0]], verbosity=2)
