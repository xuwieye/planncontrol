"""Contact-segment continuation and its disconnected ⑧ import path."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'd405_handeye'))
MODELS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/'models'/'rm75'

import numpy as np
from PyQt5 import QtCore, QtWidgets

import config
from calib.geometry_ik_audit import audit_geometry, audit_scope
from calib.ik_constraints import spec_for
from calib.trajectory_document import from_flange_payload, save_geometry
from cleanbot_hardware import board_settings, editor_program
from cleanbot_hardware.client import HardwareConfig, load_program
from cleanbot_hardware.contact_ik import rebuild
from cleanbot_hardware.offline_kinematics import Arm
from robot.arm_client import ArmClient
from ui.lifecycle import dispose_closed_window
from ui.main_window import MainWindow


def make_program(root, models, *, step_limit=None, step_overrides=None):
    arm = Arm(models / 'physical_model.urdf')
    start = np.array([-12.814, 1.974, -5.475, -25.969, 5.767, -1.753, 89.380])
    phases = [np.array([start]), np.empty((0, 7)), np.array([start + .1, start + .2])]
    if step_overrides is not None:
        phases[0] = np.array([start, start + .03])
    segments, rows = [], []
    for sid, phase in enumerate(phases):
        poses = []
        for index, q in enumerate(phase):
            matrix = arm.fk(np.deg2rad(q)).tolist()
            poses.append({'T_base_from_flange': matrix})
            rows.append(dict(segment=sid, index=index, ik_ok=True, point_checked=True, edge_checked=True,
                             joint_deg=q.tolist(), nominal_T_base_from_flange=matrix,
                             selected_T_base_from_flange=matrix, offset_xyz_mm_rpy_deg=[0.] * 6))
        segments.append(dict(segment=sid, poses=poses))
    doc = from_flange_payload(dict(
        target_frame='zero_tool_flange', base_frame='current_robot_base', tcp_compensation_applied=True,
        settings={'tcp_pose': [0, 0, .373, 0, 0, 0]}, segments=segments,
        base_position_compensation={'T_capture_base_from_current_base': np.eye(4).tolist()}))
    spec, _ = spec_for(doc)
    spec['points']['2:1'] = dict(spec['default'], rpy_min_deg=[-.02] * 3, rpy_max_deg=[.02] * 3)
    if step_overrides is not None:
        spec['max_segment_step_deg_by_point'] = step_overrides
    doc.metadata['ik_constraints'] = spec
    if step_limit is not None:
        doc.metadata['ik_seed_settings'] = {'max_segment_step_deg':step_limit}
    source = save_geometry(doc, root / 'nominal_geometry.json')
    path = root / 'ik_report.json'
    if step_overrides is not None:
        audit_geometry(source, models, board_settings.DEFAULTS, start, path, options={
            'solve_mode':editor_program.CONTINUOUS_IK_MODE,'max_segment_step_deg':step_limit})
        return editor_program.export(path, models)
    report = dict(schema=editor_program.REPORT_SCHEMA, source=str(source),
                  source_sha256=editor_program.digest(source), geometric_checks_passed=True, failures=[],
                  controller_connected=False, physical_motion_sent=False, hardware_authorized=False,
                  points=len(rows), ik_points=len(rows), rows=rows, seed_joint_deg=start.tolist(),
                  audit_step_deg=.15, settings=board_settings.DEFAULTS, constraints=spec,
                  check_scope=audit_scope({}), model_sha256=editor_program.model_hashes(models))
    path.write_text(json.dumps(report), encoding='utf-8')
    return editor_program.export(path, models)


class ContactRebuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        data = self.root / 'motion_data'
        data.mkdir()
        for name in editor_program.ASSETS:
            shutil.copy2(MODELS / name, data / name)
        (data / 'config.json').write_text(json.dumps(asdict(HardwareConfig())), encoding='utf-8')
        self.path = make_program(self.root, data, step_limit=24.)
        self.program, self.digest = load_program(self.path)
        self.addCleanup(patch.stopall)
        for name in dir(config):
            value = getattr(config, name)
            if isinstance(value, Path) and value.is_relative_to(config.ROOT_DIR) and name != 'ROOT_DIR':
                patch.object(config, name, self.root / value.relative_to(config.ROOT_DIR)).start()
        patch.object(config, 'ROOT_DIR', self.root).start()
        patch.dict(os.environ, {'CLEANBOT_DIAGNOSTICS_ROOT': str(self.root / 'logs')}).start()
        for target in ('socket.create_connection', 'cleanbot_hardware.client.RealManClient.connect'):
            patch(target, side_effect=AssertionError('network used during offline rebuild')).start()
        patch.object(ArmClient, 'connect', side_effect=AssertionError('arm connected during rebuild')).start()
        QtCore.QSettings.setDefaultFormat(QtCore.QSettings.IniFormat)
        QtCore.QSettings.setPath(QtCore.QSettings.IniFormat, QtCore.QSettings.UserScope, str(self.root / 'settings'))

    def open_panel(self):
        self.main = MainWindow()
        self.addCleanup(self.close_window)
        self.window = self.main.trajectory_panel.window
        self.service = self.window.service
        self.controls = self.window.compact.force_controls
        self.window.import_path(self.path)
        self.assertFalse(self.controls.rebuild_button.isEnabled())
        self.controls.phase.setCurrentIndex(1)
        self.assertTrue(self.controls.rebuild_button.isEnabled())
        self.assertIsNone(self.service.client)

    def close_window(self):
        self.main.close()
        self.app.processEvents()
        dispose_closed_window(self.app, self.main)

    def wait_for_worker(self):
        deadline = time.monotonic() + 10
        while self.window.jobs and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.005)
        self.assertFalse(self.window.jobs, 'offline job did not finish')

    def test_selected_second_phase_loads_its_bound_geometry_while_disconnected(self):
        self.open_panel()
        self.controls.rebuild_button.click()
        self.assertTrue(self.window.normal_busy)
        self.wait_for_worker()
        self.assertIn('已加载第 2 段', self.controls.status.text())
        self.assertEqual(self.controls.phase.count(), 1)
        self.assertEqual(self.controls.phase.currentData(), 0)
        self.assertEqual(self.service.path.parent.parent.parent.name, 'force_contact_ik_runs')
        self.assertEqual(self.service.program['phases'][0]['waypoints_deg'][0],
                         self.program['phases'][1]['waypoints_deg'][0])
        self.assertEqual(editor_program.digest(self.path), self.digest)
        receipt_path = self.service.path.with_name('ik_report.json')
        report = json.loads(receipt_path.read_text(encoding='utf-8'))
        self.assertEqual(set(report['constraints']['points']), {'0:1'})
        self.assertEqual(report['continuous_validation']['max_segment_step_deg'], 24.)
        self.assertEqual(self.service.program['max_segment_step_deg'], 24.)
        self.assertFalse(report['physical_motion_sent'] or self.service.program['hardware_authorized'])
        self.assertIsNone(self.service.client)

    def test_cancel_does_not_import_result(self):
        self.open_panel()

        def waiting(*_, cancel, **__):
            until = time.monotonic() + 3
            while not cancel() and time.monotonic() < until:
                time.sleep(.005)
            if not cancel():
                raise AssertionError('offline cancel not delivered')
            raise ValueError('离线重解已取消。')

        with patch('cleanbot_hardware.contact_ik.rebuild', side_effect=waiting):
            self.controls.rebuild_button.click()
            self.assertEqual(self.controls.rebuild_button.text(), '取消重解')
            self.controls.rebuild_button.click()
            self.wait_for_worker()
        self.assertEqual(self.service.path, self.path.resolve())
        self.assertIn('重解已取消', self.controls.status.text())
        self.assertTrue(self.controls.rebuild_button.isEnabled())

    def test_contact_rebuild_keeps_only_overrides_for_its_original_segment(self):
        key = 'max_segment_step_deg_by_point'
        source = make_program(self.root/'per_edge', self.root/'motion_data', step_limit=24.,
                              step_overrides={'0:1': 4., '2:1': 7.})
        _, digest = load_program(source)
        receipt = rebuild(source, 1, self.root/'output', expected_sha256=digest)
        program, _ = load_program(receipt['program_path'])
        report = json.loads(Path(receipt['report_path']).read_text(encoding='utf-8'))
        self.assertEqual(program[key], {'0:1': 7.})
        self.assertEqual(report['constraints'][key], {'0:1': 7.})
        self.assertEqual(report['continuous_validation'][key], {'0:1': 7.})
        self.assertEqual(report['rows'][1]['max_segment_step_deg'], 7.)
        self.assertEqual(program['max_segment_step_deg'], 24.)

    def test_rejects_stale_source_identity(self):
        output = self.root / 'output'
        with self.assertRaisesRegex(ValueError, '检查包'):
            rebuild(self.path, 1, output, expected_sha256='older-source')
        self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0]], verbosity=2)
