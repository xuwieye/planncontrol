"""End-to-end offline authoring with the real RXR75II SDK and geometry."""
import copy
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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'd405_handeye'))
MODELS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/'models'/'rm75'
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from calib.continuous_ik import solve_continuous
from calib.geometry_ik_audit import OfficialBackend, audit_geometry
from calib.ik_constraints import spec_for
from calib.trajectory_document import flange_payload, from_flange_payload, load_geometry_document, save_geometry
from cleanbot_hardware import board_settings, editor_program, rxr75_singularity as singular
from cleanbot_hardware.client import HardwareConfig, RobotError, load_program
from cleanbot_hardware.continuous_joint_plan import build
from cleanbot_hardware.offline_kinematics import Arm
from cleanbot_hardware.runtime_entry import audit_entry


class ContinuousTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arm = Arm(MODELS / 'physical_model.urdf')
        cls.start = np.array([-12.814, 1.974, -5.475, -25.969, 5.767, -1.753, 89.380])
        cls.settings = copy.deepcopy(board_settings.DEFAULTS)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        guard = patch('socket.create_connection', side_effect=AssertionError('offline audit connected'))
        guard.start()
        self.addCleanup(guard.stop)

    def geometry(self, phases, *, tcp_tolerance=None, step_overrides=None):
        segments = [{'segment': i, 'poses': [{'T_base_from_flange': t.tolist()} for t in path]}
                    for i, path in enumerate(phases)]
        doc = from_flange_payload(dict(
            target_frame='zero_tool_flange', base_frame='current_robot_base', tcp_compensation_applied=True,
            settings={'tcp_pose': [0, 0, .373, 0, 0, 0]}, segments=segments,
            base_position_compensation={'T_capture_base_from_current_base': np.eye(4).tolist()}))
        if tcp_tolerance is not None or step_overrides is not None:
            spec, _ = spec_for(doc)
            if tcp_tolerance is not None:
                spec.update(position_reference='tcp', default=tcp_tolerance)
            if step_overrides is not None:
                spec['max_segment_step_deg_by_point'] = step_overrides
            doc.metadata['ik_constraints'] = spec
        geom = save_geometry(doc, self.root / 'nominal_geometry.json')
        self.report = self.root / 'ik_report.json'
        self.source = geom
        self.source_hash = editor_program.digest(geom)
        return geom

    def solve(self, phases, *, seed=None, check_ground=True, cancel=None, tcp_tolerance=None,
              step_overrides=None, **search_options):
        geom = self.geometry(phases, tcp_tolerance=tcp_tolerance, step_overrides=step_overrides)
        return audit_geometry(geom, MODELS, self.settings, self.start if seed is None else seed, self.report,
                              cancel=cancel, options={'solve_mode': editor_program.CONTINUOUS_IK_MODE,
                               'budget': 2, 'multiple_seeds': False, 'check_ground': check_ground, **search_options})

    def pose(self, q):
        return self.arm.fk(np.deg2rad(q))

    def test_offline_seed_is_not_a_pose_and_all_phases_are_preserved(self):
        a,b,c = (self.pose(self.start + delta) for delta in (0., .1, .2))
        result = self.solve([[a, b], [], [c]], seed=[0.] * 7)
        self.assertTrue(result['geometric_checks_passed'], result['failures'])
        elapsed = result['timing']['audit_wall_seconds']
        self.assertGreater(elapsed, 0.)
        self.assertEqual(json.loads(self.report.read_text(encoding='utf-8'))['timing']['audit_wall_seconds'], elapsed)
        self.assertEqual(result['input_seed_joint_deg'], [0.] * 7)
        self.assertEqual(result['seed_joint_deg'], result['rows'][0]['joint_deg'])
        self.assertFalse(result['check_scope']['seed_to_first_checked'])
        self.assertEqual(result['continuous_validation']['checked_adjacent_edges'], 2)
        path = editor_program.export(self.report, MODELS)
        program, sha = load_program(path)
        self.assertEqual([p['name'] for p in program['phases']], ['segment_1', 'segment_3'])
        self.assertEqual([len(p['waypoints_deg']) for p in program['phases']], [2, 1])
        self.assertTrue(program['kinematic_validation'])
        self.assertFalse(program['hardware_authorized'])
        self.assertEqual(editor_program.digest(self.source), self.source_hash)
        current = program['expected_start_joint_deg']
        self.assertIn('rxr75_singularity_clearance_and_sdk_samples',
                      audit_entry(program, path, sha, current)['checks'])
        current = list(current)
        current[3] = -.5
        with self.assertRaisesRegex(RobotError, '肘部奇异位'):
            audit_entry(program, path, sha, current)

    def test_missing_point_cannot_be_skipped_or_exported(self):
        first = self.pose(self.start)
        far = first.copy()
        far[0, 3] += 3.
        result = self.solve([[first, far, self.pose(self.start + .2)]])
        self.assertEqual([row['ik_ok'] for row in result['rows']], [True, False, True])
        self.assertEqual(result['continuous_validation']['ik_missing_points'], 1)
        self.assertIn('不能跨过', result['rows'][2]['reason'])
        self.assertEqual(result['rows'][2]['check_detail'], dict(kind='missing_predecessor', segment=0, index=1))
        with self.assertRaisesRegex(ValueError, '无解/奇异'):
            editor_program.export(self.report, MODELS)
        self.assertFalse(list(self.root.rglob('joint_program.json')))

    def test_point_only_checks_endpoints_then_tests_the_same_joint_solutions(self):
        phases = [[self.pose(self.start + d) for d in (.1, .2, .3)]]
        source = self.geometry(phases)
        payload = json.loads(source.read_bytes())
        payload.update(reference_cloud='missing_reference.xyz', T_base_from_reference=np.eye(4).tolist())
        source.write_text(json.dumps(payload), encoding='utf-8')
        options = dict(solve_mode=editor_program.CONTINUOUS_IK_MODE, budget=2,
                       multiple_seeds=False, check_ground=True, point_cloud_mode='disabled')
        fail = AssertionError('point-only made a path check')
        with patch.object(OfficialBackend,'check_edge',side_effect=fail), \
             patch.object(singular,'check_state',side_effect=fail), \
             patch('calib.continuous_ik._interpolation',side_effect=fail), \
             patch('cleanbot_hardware.point_cloud_collision.snapshot_reference',side_effect=fail):
            points = audit_geometry(source, MODELS, self.settings, self.start, self.report,
                                    options=dict(options,point_only=True))
        self.assertEqual(points['verification_mode'], 'point_only')
        self.assertTrue(all(row['ik_ok'] for row in points['rows']))
        self.assertTrue(all(row['point_checked'] and not row['edge_checked'] for row in points['rows']))
        self.assertFalse(points['check_scope']['adjacent_joint_segments_checked'])
        self.assertTrue(points['check_scope']['ground_checked'])
        self.assertFalse(points['geometric_checks_passed'])
        self.assertEqual(points['checked_states'], 3)
        self.assertEqual(points['failures'], [])
        timing = points['timing']
        self.assertGreater(timing['phase_seconds']['local_point_solve'], 0.)
        self.assertGreater(timing['phase_seconds']['endpoint_checks'], 0.)
        self.assertNotIn('edge_checks', timing['phase_seconds'])
        self.assertNotIn('reference_curve_checks', timing['phase_seconds'])
        self.assertLessEqual(sum(timing['phase_seconds'].values()), timing['solve_wall_seconds'] + 1e-6)
        with self.assertRaisesRegex(ValueError, '完成路径测试'):
            editor_program.export(self.report, MODELS)
        test_report = self.root / 'path_test.json'
        with patch('calib.continuous_ik._continue_point',side_effect=AssertionError('test ran local IK')), \
             patch.object(OfficialBackend,'solve',side_effect=AssertionError('test ran SDK IK')):
            tested = audit_geometry(source, MODELS, self.settings, self.start, test_report,
                options=options, verify_rows=points['rows'])
        self.assertTrue(tested['geometric_checks_passed'], tested['failures'])
        self.assertEqual(tested['verification_mode'], 'existing_solutions')
        self.assertEqual([r['joint_deg'] for r in tested['rows']], [r['joint_deg'] for r in points['rows']])
        self.assertGreater(tested['timing']['phase_seconds']['endpoint_checks'], 0.)
        self.assertGreater(tested['timing']['phase_seconds']['edge_checks'], 0.)
        self.assertGreater(tested['timing']['phase_seconds']['reference_curve_checks'], 0.)
        self.assertTrue(editor_program.export(test_report, MODELS).is_file())

    def test_point_only_replaces_a_blocked_solution_with_multi_seed_option_off(self):
        original_check = OfficialBackend.check_state
        tolerance = dict(xyz_min_mm=[0.]*3, xyz_max_mm=[0.]*3,
                         rpy_min_deg=[-30., -30., -180.], rpy_max_deg=[30., 30., 180.])

        def reject_near_seed(backend, q):
            if np.linalg.norm(q - self.start) < 1.:
                raise ValueError('测试障碍挡住原关节解')
            original_check(backend, q)

        with patch.object(OfficialBackend, 'check_state', new=reject_near_seed), \
             patch.object(OfficialBackend, 'check_edge', side_effect=AssertionError('point-only checked an edge')):
            report = self.solve([[self.pose(self.start), self.pose(self.start + .15)]],
                                point_only=True, tcp_tolerance=tolerance)
        first, second = report['rows']
        self.assertEqual(report['failures'], [])
        self.assertGreaterEqual(report['endpoint_recovered_points'], 1)
        self.assertGreater(first['rejection_counts']['测试障碍挡住原关节解'], 0)
        self.assertGreaterEqual(np.linalg.norm(np.asarray(first['joint_deg']) - self.start), 1.)
        self.assertLessEqual(first['nominal_tcp_error_mm'], .02)
        self.assertEqual(second['primary_seed_joint_deg'], first['joint_deg'])

    def test_step_rejection_retries_within_joint_and_target_limits(self):
        seed = [-40.405133, 14.050165, -54.038486, -66.462874, 6.521177, -51.788218, 48.472392]
        poses = [self.pose(seed)]
        for xyz in ([-.301437, .066297, -.104551], [-.327953, .048610, .012705]):
            target = np.diag([1., -1., -1., 1.])
            target[:3, 3] = xyz
            poses.append(target)
        tolerance = {'xyz_min_mm': [-20.] * 3, 'xyz_max_mm': [20.] * 3,
                     'rpy_min_deg': [-30., -30., -180.], 'rpy_max_deg': [30., 30., 180.]}
        result = self.solve([poses], seed=seed, tcp_tolerance=tolerance)

        self.assertTrue(result['geometric_checks_passed'], result['failures'])
        self.assertTrue(result['continuous_validation']['interpolation']['passed'])
        rows = result['rows']
        self.assertEqual(len(rows), 3)
        for previous, row in zip(rows, rows[1:]):
            self.assertEqual(row['reference_kind'], 'step_bounded_continuation')
            self.assertTrue(any('段内相邻关节 J2 步差' in reason for reason in row['rejection_counts']))
            self.assertEqual(row['offset_xyz_mm_rpy_deg'][:3], [0.] * 3)
            self.assertLess(row['nominal_tcp_error_mm'], .02)
            singular.check_step(np.asarray(previous['joint_deg']), np.asarray(row['joint_deg']), True)
        program, _ = load_program(editor_program.export(self.report, MODELS))
        self.assertEqual(len(program['phases'][0]['waypoints_deg']), 3)
        self.assertFalse(program['hardware_authorized'])

    def test_configured_step_and_retry_bind_every_point_to_the_report(self):
        a, b, c = (self.pose(self.start + delta) for delta in (0., .1, .2))
        result = self.solve([[a, b, c]], max_segment_step_deg=24., retry_target=[0, 1])
        self.assertTrue(result['geometric_checks_passed'], result['failures'])
        self.assertEqual(result['continuous_validation']['max_segment_step_deg'], 24.)
        self.assertEqual(result['continuous_validation']['checked_adjacent_edges'], 2)
        self.assertEqual(result['secondary_retry'], dict(target=dict(segment=0, index=1),
            window=dict(segment=0, start_index=0, end_index=2), scope='full_path_recheck'))
        self.assertTrue(result['rows'][0]['secondary_retry_lookahead_passed'])
        self.assertEqual(result['rows'][1]['reference_kind'], 'secondary_retry_lookahead')
        self.assertEqual(result['rows'][1]['ik_calls'], 0)
        self.assertTrue(all(row['edge_checked'] for row in result['rows']))
        path = editor_program.export(self.report, MODELS)
        program, _ = load_program(path)
        self.assertEqual(program['max_segment_step_deg'], 24.)
        tampered = dict(program, max_segment_step_deg=25.)
        with self.assertRaisesRegex(ValueError, '步差上限.*不一致'):
            editor_program.validate(tampered, path)
        tampered.pop('max_segment_step_deg')
        with self.assertRaisesRegex(ValueError, '步差上限须为'):
            editor_program.validate(tampered, path)

        for invalid in ((0, 3), (True, 0), (0,)):
            with self.assertRaisesRegex(ValueError, '二次处理'):
                self.solve([[a, b, c]], retry_target=invalid)

    def test_step_limit_value_changes_the_step_check_only(self):
        first = self.start.copy()
        last = first.copy()
        last[3] += 20.67
        with self.assertRaisesRegex(ValueError, 'J4.*20.67° 超过 15°'):
            singular.check_step(first, last, True)
        singular.check_step(first, last, True, max_segment_step_deg=21.)
        with self.assertRaisesRegex(ValueError, '肘部奇异位'):
            singular.check_edge(first, last)
        for invalid in (None, True, float('nan'), float('inf'), 0, -1, 361, '15'):
            with self.assertRaisesRegex(ValueError, '步差上限'):
                singular.validate_max_segment_step_deg(invalid)

    def test_local_pose_edit_revalidates_reused_points_and_resolves_stale_neighbors(self):
        path = [self.pose(self.start + delta) for delta in np.linspace(0., .7, 8)]
        original = self.solve([path])
        self.assertTrue(original['geometric_checks_passed'], original['failures'])
        previous = copy.deepcopy(original['rows'])
        previous[6]['joint_deg'][3] += 4.
        stale_edge_target = previous[5]['joint_deg']
        path[3] = self.pose(self.start + .35)
        doc = load_geometry_document(self.geometry([path]))
        spec, _ = spec_for(doc)
        backend = OfficialBackend(MODELS, self.settings)
        check_edge = backend.check_edge
        rejected_starts = []

        def fail_stale_edge_once(start, goal, **options):
            if not rejected_starts and np.array_equal(goal, stale_edge_target):
                rejected_starts.append(start.tolist())
                raise ValueError('测试：旧候选的当前入边不通过')
            return check_edge(start, goal, **options)

        with patch.object(backend, 'check_edge', side_effect=fail_stale_edge_once):
            result = solve_continuous(flange_payload(doc), self.start, backend, spec, budget=2,
                multiple_seeds=False, joint_preference=None, progress=None, cancel=None,
                retry_target=(0, 3), reuse_rows=previous)
        self.assertTrue(result['geometric_checks_passed'], result['failures'])
        self.assertTrue(result['continuous_validation']['interpolation']['passed'])
        self.assertEqual(rejected_starts, [result['rows'][4]['joint_deg']])
        self.assertEqual(result['secondary_retry']['reused_points'], 2)
        self.assertEqual(result['secondary_retry']['resolved_points'], 6)
        self.assertEqual([row['index'] for row in result['rows']
            if row['reference_kind'] == 'revalidated_previous_solution'], [0, 7])
        self.assertTrue(all(row['edge_checked'] for row in result['rows']))
        self.assertEqual(result['rows'][5]['previous_solution_rejection'],
                         {'reason': '测试：旧候选的当前入边不通过'})
        self.assertIn('fk_residual', result['rows'][6]['previous_solution_rejection'])

    def test_point_step_limit_applies_to_one_edge_and_is_bound_to_source(self):
        shifted = self.start.copy()
        shifted[0] += 2.
        a, b, c = (self.pose(q) for q in (self.start, shifted, shifted + .01))
        unchanged = self.solve([[a, b, c]], max_segment_step_deg=.1)
        self.assertFalse(unchanged['rows'][1]['edge_checked'])
        self.assertEqual(unchanged['rows'][1]['check_detail']['maximum_deg'], .1)

        key = 'max_segment_step_deg_by_point'
        result = self.solve([[a, b, c]], max_segment_step_deg=.1, step_overrides={'0:1': 4.}, retry_target=[0, 1])
        self.assertTrue(result['geometric_checks_passed'], result['failures'])
        rows = result['rows']
        self.assertEqual(rows[1]['max_segment_step_deg'], 4.)
        self.assertEqual(rows[2]['max_segment_step_deg'], .1)
        self.assertTrue(rows[0]['secondary_retry_lookahead_passed'])
        self.assertEqual(rows[1]['reference_kind'], 'secondary_retry_lookahead')
        self.assertEqual(result['continuous_validation'][key], {'0:1': 4.})
        path = editor_program.export(self.report, MODELS)
        program, _ = load_program(path)
        self.assertEqual(program[key], {'0:1': 4.})

        ordinary = dict(result, search_mode='bounded_candidates')
        ordinary.pop('continuous_validation')
        with self.assertRaisesRegex(ValueError, '逐点步差上限.*完成连续重解'):
            editor_program.require_handoff_scope(ordinary)
        missing_override = dict(program)
        missing_override.pop(key)
        with self.assertRaisesRegex(ValueError, '逐点步差上限.*不一致'):
            editor_program.validate(missing_override, path)
        report_path = path.with_name('ik_report.json')
        contrived = json.loads(report_path.read_text(encoding='utf-8'))
        contrived['constraints'][key] = {'0:1': .1}
        contrived['continuous_validation'][key] = {'0:1': .1}
        report_path.write_text(json.dumps(contrived), encoding='utf-8')
        tampered = copy.deepcopy(program)
        tampered[key] = {'0:1': .1}
        tampered['evidence']['report_sha256'] = editor_program.digest(report_path)
        with self.assertRaisesRegex(ValueError, '几何源的逐点步差上限.*不一致'):
            editor_program.validate(tampered, path)

        source_path = path.with_name('nominal_geometry.json')
        source = json.loads(source_path.read_text(encoding='utf-8'))
        source['ik_constraints'][key] = {'0:1': .1}
        source_path.write_text(json.dumps(source), encoding='utf-8')
        tampered['evidence']['geometry_sha256'] = editor_program.digest(source_path)
        contrived['source_sha256'] = tampered['evidence']['geometry_sha256']
        report_path.write_text(json.dumps(contrived), encoding='utf-8')
        tampered['evidence']['report_sha256'] = editor_program.digest(report_path)
        with self.assertRaisesRegex(ValueError, '步差.*超过 0.1°'):
            editor_program.validate(tampered, path)

    def test_analysis_and_cancel_cannot_export(self):
        result = self.solve([[self.pose(self.start)]], check_ground=False)
        self.assertTrue(result['geometric_checks_passed'])
        with self.assertRaisesRegex(ValueError, '真机交接'):
            editor_program.export(self.report, MODELS)
        self.report.unlink()
        with self.assertRaisesRegex(ValueError, '取消'):
            self.solve([[self.pose(self.start)]], cancel=lambda: True)
        self.assertFalse(self.report.exists())

    def test_rejects_singular_branch_and_failed_sdk_analysis(self):
        a,b = self.start.copy(),self.start.copy()
        a[3],b[3] = -11.,11.
        singular.check_box(a,a)
        singular.check_box(b,b)
        with self.assertRaisesRegex(ValueError, '肘部奇异位'):
            singular.check_edge(a,b)
        a[3]=b[3]=-45.;a[1:3]=[76.,-12.];b[1:3]=[104.,12.]
        singular.check_box(a,a)
        singular.check_box(b,b)
        with self.assertRaisesRegex(ValueError, 'J2=90'):
            singular.check_edge(a,b)
        backend = OfficialBackend(MODELS, self.settings, check_ground=False)
        with patch.object(backend.algo, 'rm_algo_universal_singularity_analyse', return_value=-2):
            with self.assertRaisesRegex(ValueError, '无法完成奇异复核'):
                singular.check_state(backend.algo, self.start)

    def test_retimed_curve_checks_more_than_its_endpoints(self):
        a,b = self.start.copy(),self.start.copy()
        b[0] += 2.
        plan = build({'phases': [{'name':'segment_1','waypoints_deg': [a.tolist(),b.tolist()]}]},
                     [180.]*7,[600.]*7,sample_period_s=.005)

        class FakeAlgo:
            def rm_algo_universal_singularity_analyse(self,q,threshold):
                return -1 if a[0]+.8 < q[0] < a[0]+1.2 else 0

        with self.assertRaisesRegex(ValueError, '第 2 点的入边.*奇异区'):
            singular.check_plan(plan,FakeAlgo())

    def test_editor_button_reports_a_missing_point_then_hands_off_a_valid_recheck(self):
        from PyQt5 import QtCore, QtWidgets
        import config
        from robot.arm_client import ArmClient
        from ui.lifecycle import dispose_closed_window
        from ui.main_window import MainWindow

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        data = self.root / 'motion_data'
        data.mkdir()
        for name in editor_program.ASSETS:
            shutil.copy2(MODELS / name, data / name)
        (data / 'config.json').write_text(json.dumps(asdict(HardwareConfig())), encoding='utf-8')
        saved = {name: self.root / value.relative_to(config.ROOT_DIR) for name, value in vars(config).items()
                 if isinstance(value, Path) and value.is_relative_to(config.ROOT_DIR)}
        config_patch = patch.multiple(config, **saved)
        config_patch.start()
        self.addCleanup(config_patch.stop)
        arm_guard = patch.object(ArmClient, 'connect', side_effect=AssertionError('editor connected'))
        arm_guard.start()
        self.addCleanup(arm_guard.stop)
        QtCore.QSettings.setDefaultFormat(QtCore.QSettings.IniFormat)
        QtCore.QSettings.setPath(QtCore.QSettings.IniFormat,QtCore.QSettings.UserScope,str(self.root/'settings'))
        window = MainWindow()
        self.addCleanup(dispose_closed_window, app, window)
        self.addCleanup(app.processEvents)
        self.addCleanup(window.close)
        author = window.authoring_panel
        panel = author.ik_panel
        window.tabs.setCurrentIndex(5)
        author.ik_toggle.setChecked(True)
        author.reference.edit_output.setText(str(self.root / 'editor_result'))

        def wait_idle():
            self.assertIsNotNone(panel.worker)
            self.assertFalse(panel.continuous_btn.isEnabled())
            until = time.monotonic() + 15
            while panel.worker is not None and time.monotonic() < until:
                app.processEvents()
                time.sleep(.005)
            self.assertIsNone(panel.worker)
            self.assertTrue(panel.continuous_btn.isEnabled())

        def run():
            for field,value in zip(panel.seed_fields,self.start):
                field.setValue(float(value))
            panel.check_scope.setCurrentIndex(panel.check_scope.findData(True))
            panel.joint_priority.setChecked(False)
            panel.multiple.setChecked(False)
            panel.continuous_btn.click()
            wait_idle()

        first = self.pose(self.start)
        far = first.copy(); far[0, 3] += 3.
        author.import_path(self.geometry([[first, far]]))
        run()
        self.assertIn('第1段第2点',panel.status.text())
        self.assertFalse(panel.path_test_btn.isEnabled())
        author.send()
        self.assertIsNone(window.trajectory_panel.service.program)
        self.assertFalse(list((self.root / 'editor_result').rglob('joint_program.json')))
        author.import_path(self.geometry([[first, self.pose(self.start + .1)]]))
        run()
        self.assertEqual(panel.result['verification_mode'],'point_only')
        self.assertIn('本地逐点求解',panel.ik_timing.text())
        self.assertIn('单点碰撞与限位',panel.ik_timing.text())
        self.assertNotIn('插值曲线检查',panel.ik_timing.text())
        self.assertTrue(panel.apply_result_btn.isEnabled())
        self.assertTrue(panel.path_test_btn.isEnabled())
        self.assertEqual(panel.result_model.index(0,1).data(),'通过')
        self.assertEqual(panel.result_model.index(0,2).data(),'待测试')
        panel.max_segment_step.setValue(panel.max_segment_step.value()+1.)
        self.assertTrue(panel.path_test_btn.isEnabled())
        panel.cloud_mode.setCurrentIndex(panel.cloud_mode.findData('disabled'))
        self.assertFalse(panel.path_test_btn.isEnabled())
        run()
        self.assertTrue(panel.path_test_btn.isEnabled())
        execution=window.trajectory_panel
        original=tuple(tuple(row['joint_deg']) for row in panel.result['rows'])
        author.send()
        self.assertEqual(window.tabs.currentIndex(),7)
        self.assertIsNone(execution.service.program)
        self.assertIsNone(execution.service.path)
        self.assertFalse(execution.window.execute_btn.isEnabled())
        self.assertEqual(len(execution.compact.live_view.canvas.targets),2)
        self.assertFalse(execution.compact.prepare_btn.isHidden())
        self.assertIn('检查路径并加载',execution.compact.prepare_btn.text())
        panel.max_segment_step.setValue(panel.max_segment_step.value()+1.)
        self.assertIsNone(execution.pending_ik)
        self.assertFalse(execution.compact.live_view.canvas.targets)
        author.send()
        with patch.object(OfficialBackend,'check_edge',side_effect=ValueError('测试：中途碰撞')):
            execution.compact.prepare_btn.click()
            wait_idle()
        self.assertIsNone(execution.service.program)
        self.assertFalse(execution.window.execute_btn.isEnabled())
        self.assertIn('中途碰撞',execution.window.progress.text())
        execution.compact.prepare_btn.click()
        wait_idle()
        self.assertIn('奇异与插值检查通过',panel.status.text())
        self.assertIn('插值曲线检查',panel.ik_timing.text())
        self.assertEqual(window.tabs.currentIndex(),7)
        self.assertIsNone(execution.pending_ik)
        self.assertTrue(execution.compact.prepare_btn.isHidden())
        program=execution.service.program
        self.assertIsNotNone(program)
        self.assertEqual(tuple(map(tuple,program['phases'][0]['waypoints_deg'])),original)
        self.assertEqual(program['kinematic_validation'],singular.POLICY)
        self.assertIsNone(window.trajectory_panel.service.client)

        run()
        author.send()
        from types import SimpleNamespace
        execution.service.client=SimpleNamespace(config=execution.service.config)
        self.addCleanup(setattr,execution.service,'client',None)
        with patch.object(execution.window,'operation_guard',return_value=''), \
             patch.object(execution,'can_acquire',return_value=''), \
             patch.object(execution.window,'_submit_checked_execution') as dispatch:
            execution.window.update_buttons()
            self.assertFalse(execution.window.execute_btn.isEnabled())
            execution.window.execute()
            self.assertIsNone(panel.worker)
            dispatch.assert_not_called()
            self.assertIsNone(execution.service.program)
            execution.compact.prepare_btn.click()
            execution.request_stop()
            wait_idle()
            self.assertIn('路径测试已取消',panel.status.text())
            dispatch.assert_not_called()
            self.assertIsNone(execution.service.program)
            execution.compact.skip_sampled_path.setChecked(True)
            execution.compact.confirm.setChecked(True)
            self.assertTrue(execution.window.execute_btn.isEnabled())
            with patch.object(OfficialBackend,'check_edge',side_effect=AssertionError('unexpected path scan')):
                execution.window.execute_btn.click()
            self.assertIsNone(panel.worker)
            dispatch.assert_called_once_with(True,execution.service.stop_epoch)
            self.assertEqual(execution.service.program['sampled_path_policy'],editor_program.SAMPLED_PATH_SKIPPED)
            self.assertEqual(tuple(map(tuple,execution.service.program['phases'][0]['waypoints_deg'])),original)
            self.assertFalse(execution.compact.confirm.isChecked())
        execution.service.client=None


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0]], verbosity=2)
