"""Offline regression tests for registered-cloud pose, edge and bundle checks."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'd405_handeye'))
MODELS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/'models'/'rm75'

from calib.geometry_ik_audit import OfficialBackend, audit_geometry
from calib.trajectory_document import from_flange_payload, save_geometry
from cleanbot_hardware import board_settings, editor_program
from cleanbot_hardware.client import load_program
from cleanbot_hardware.offline_kinematics import Arm
from cleanbot_hardware.point_cloud_collision import (ASSET, LEGACY_POLICY, POLICY,
    PointCloudCollision, PointCloudCollisionError, file_sha256, snapshot_reference)
from cleanbot_hardware.restriction_points import RestrictionModel, camera_template, empty_config


class PointCloudTests(unittest.TestCase):
    q = np.array([-12.814, 1.974, -5.475, -25.969, 5.767, -1.753, 89.380])
    settings = copy.deepcopy(board_settings.DEFAULTS)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        guard = patch('socket.create_connection', side_effect=AssertionError('offline check connected'))
        guard.start()
        self.addCleanup(guard.stop)
        self.geometry = RestrictionModel(MODELS, empty_config(), self.settings['tool_geometry_mm'])
        self.arm = Arm(MODELS / 'physical_model.urdf')

    def _xyz(self, *points):
        return np.array([*points, [3., 3., 3.], [3.1, 3.1, 3.1], [3.2, 3.2, 3.2]])

    def _link_center(self, name):
        geometry = self.geometry
        i = geometry.names.index(name)
        box = geometry.transforms(self.q)[geometry.slots[i]] @ geometry.origins[i]
        return box[:3, 3] + box[:3, :3] @ geometry.box_centers[i]

    def test_cloud_excludes_brush_shaft_and_head(self):
        flange = self.geometry.transforms(self.q)[-1]
        centers = [flange[:3, 3] + (lo + hi)/2*flange[:3, 2]
                   for _, lo, hi, _ in self.geometry.tool_capsules]
        PointCloudCollision(self.geometry, self._xyz(*centers)).check_state(self.q)

    def test_cloud_catches_arm_and_enabled_camera(self):
        flange = self.geometry.transforms(self.q)[-1]
        camera = camera_template()
        camera.update(enabled=True, center_mm=[210., 0., 35.])
        other = RestrictionModel(MODELS, dict(empty_config(), camera=camera), self.settings['tool_geometry_mm'])
        point = (flange @ other.camera_origin)[:3, 3]
        PointCloudCollision(self.geometry, self._xyz(point)).check_state(self.q)
        with self.assertRaises(PointCloudCollisionError) as error:
            PointCloudCollision(other, self._xyz(point)).check_state(self.q)
        self.assertEqual(error.exception.detail['link'], 'flange_camera')
        with self.assertRaises(PointCloudCollisionError) as error:
            PointCloudCollision(self.geometry, self._xyz(self._link_center('base_link'))).check_state(self.q)
        self.assertEqual(error.exception.detail['link'], 'base_link')

    def test_endpoints_clear_but_arm_sweep_hits(self):
        scene = PointCloudCollision(self.geometry, self._xyz(self._link_center('Link4')))
        q1, q2 = self.q.copy(), self.q.copy()
        q1[0] -= 25
        q2[0] += 25
        scene.check_state(q1)
        scene.check_state(q2)
        backend = OfficialBackend.__new__(OfficialBackend)
        backend.cancel = None
        backend.checked = 0
        backend.low = self.q - 180
        backend.high = self.q + 180
        backend.ground = None
        backend.restrictions = self.geometry
        backend.algo = type('Algo', (), {'rm_algo_safety_robot_self_collision_detection': lambda *_: 0})()
        backend.point_cloud = scene
        with self.assertRaises(PointCloudCollisionError) as error:
            backend.check_edge(q1, q2)
        detail = error.exception.check_detail
        self.assertIn(detail['link'], self.geometry.names)
        self.assertLess(0., detail['edge_fraction'])
        self.assertLess(detail['edge_fraction'], 1.)

    def _source(self, ref, *, blocked=False, second=False):
        obstacle = self._link_center('base_link') if blocked else np.array([2., 2., 2.])
        native = self._xyz(obstacle)
        matrix = np.eye(4)
        matrix[:3, 3] = [.15, -.3, .2]
        np.savetxt(ref, 1000 * (native - matrix[:3, 3]))
        flange = self.arm.fk(np.deg2rad(self.q))
        poses = [{'T_base_from_flange': flange.tolist()}]
        if second:
            other=self.arm.fk(np.deg2rad(self.q+np.array([.2,0,0,0,0,0,0])))
            poses.append({'T_base_from_flange': other.tolist()})
        payload = dict(target_frame='zero_tool_flange', base_frame='current_robot_base',
            tcp_compensation_applied=True, reference_cloud=str(ref), T_base_from_reference=matrix.tolist(),
            settings={'tcp_pose': [0, 0, .373, 0, 0, 0]},
            input_unit_normalization={'original_loaded_files': {'reference': {
                'path': str(ref), 'scale': .001, 'sha256': file_sha256(ref)}}},
            base_position_compensation={'T_capture_base_from_current_base': np.eye(4).tolist(),
                'T_current_base_from_reference': matrix.tolist()},
            segments=[{'segment': 0, 'poses':poses}])
        path = save_geometry(from_flange_payload(payload), self.root / 'nominal_geometry.json')
        return path, payload, native

    def test_snapshot_rejects_changed_reference_and_applies_units_and_transform(self):
        ref = self.root / 'from_5.xyz'
        path, payload, xyz = self._source(ref)
        frozen, info = snapshot_reference(payload, path, self.root / ASSET)
        self.assertEqual(info['input_unit'], 'mm')
        self.assertEqual(info['points'], len(xyz))
        np.testing.assert_allclose(frozen, xyz, atol=1e-12)
        ref.write_text('1 2 3\n2 3 4\n3 4 5\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '已变化'):
            snapshot_reference(payload, path, self.root / ASSET)
        mismatched = copy.deepcopy(payload)
        mismatched['T_base_from_reference'][0][3] = .02
        with self.assertRaisesRegex(ValueError, '矩阵不一致'):
            snapshot_reference(mismatched, path, self.root / ASSET)

    def test_both_ik_modes_reject_a_cloud_collision(self):
        path, _, _ = self._source(self.root / 'reference.xyz', blocked=True)
        report_path = self.root / 'ik_report.json'
        for mode in (None, editor_program.CONTINUOUS_IK_MODE):
            with self.subTest(mode=mode):
                report = audit_geometry(path, MODELS, self.settings, self.q, report_path,
                    options={'budget': 1, 'multiple_seeds': False, 'solve_mode': mode, 'check_ground': True})
                self.assertTrue(report['check_scope']['point_cloud_collision_checked'], report['failures'])
                self.assertFalse(report['geometric_checks_passed'])
                self.assertEqual(report['rows'][0]['check_detail']['kind'], 'point_cloud_collision')
                self.assertTrue(report['rows'][0]['ik_ok'])
                with self.assertRaisesRegex(ValueError, '碰撞|失败|未通过'):
                    editor_program.export(report_path, MODELS)

    def test_point_only_reports_unavoidable_base_collision_without_accepting_the_seed(self):
        path, _, _ = self._source(self.root / 'reference.xyz', blocked=True, second=True)
        report_path = self.root / 'ik_report.json'
        with patch.object(OfficialBackend, 'check_edge', side_effect=AssertionError('point-only checked an edge')):
            report = audit_geometry(path, MODELS, self.settings, self.q, report_path, options={
                'budget':1, 'multiple_seeds':False, 'solve_mode':editor_program.CONTINUOUS_IK_MODE,
                'check_ground':True, 'point_only':True})
        first, second = report['rows']
        self.assertTrue(report['check_scope']['point_cloud_collision_checked'])
        self.assertFalse(report['check_scope']['adjacent_joint_segments_checked'])
        self.assertEqual(report['point_checked_points'], 0)
        self.assertEqual(report['endpoint_recovered_points'], 0)
        self.assertTrue(first['ik_ok'])
        self.assertGreater(first['endpoint_rejections'], 1)
        self.assertEqual(first['failure_stage'], 'endpoint')
        self.assertEqual(first['check_detail']['kind'], 'point_cloud_collision')
        self.assertEqual(first['check_detail']['link'], 'base_link')
        self.assertEqual(second['primary_seed_source'], {'kind':'initial_joint_seed'})
        self.assertEqual(len(report['failures']), 2)

    def test_manual_mode_blocks_handoff_until_manual_scan_passes_without_ik(self):
        from calib.manual_cloud_review import review
        for blocked, mode in ((False,editor_program.CONTINUOUS_IK_MODE),(True,None)):
            with self.subTest(blocked=blocked):
                path,_,_=self._source(self.root/'reference.xyz',blocked=blocked,second=not blocked)
                report_path=self.root/'ik_report.json'
                report=audit_geometry(path,MODELS,self.settings,self.q,report_path,
                    options={'budget':1,'multiple_seeds':False,'check_ground':True,
                             'solve_mode':mode,'point_cloud_mode':'manual'})
                self.assertTrue(report['geometric_checks_passed'],report['failures'])
                self.assertEqual(report['point_cloud_review']['status'],'pending')
                self.assertFalse(report['check_scope']['point_cloud_collision_checked'])
                with self.assertRaisesRegex(ValueError,'避碰尚未通过'):
                    editor_program.export(report_path,MODELS)
                frozen=report_path.read_bytes()
                directory=self.root/('blocked' if blocked else 'pass');directory.mkdir()
                target=directory/'ik_report.json'
                with patch.object(OfficialBackend,'solve',side_effect=AssertionError('manual audit ran IK')):
                    result=review(report_path,MODELS,target)
                self.assertEqual(frozen,report_path.read_bytes())
                self.assertEqual(report['rows'],result['rows'])
                self.assertEqual(result['point_cloud_review']['status'],'failed' if blocked else 'passed')
                if blocked:
                    reason=result['point_cloud_review']['failure']
                    self.assertEqual(reason['check_detail']['kind'],'point_cloud_collision')
                    with self.assertRaisesRegex(ValueError,'避碰尚未通过'):
                        editor_program.export(target,MODELS)
                else:
                    self.assertTrue(result['point_cloud_review']['curve_checked'])
                    saved=editor_program.export(target,MODELS)
                    program,_=load_program(saved)
                    self.assertTrue(program['evidence']['point_cloud'])
                    self.assertFalse(program['hardware_authorized'])

    def test_explicit_disabled_mode_preserves_other_checks_and_is_not_marked_as_passed(self):
        from calib.manual_cloud_review import review
        from cleanbot_hardware.contact_ik import rebuild
        from cleanbot_hardware.runtime_entry import audit_entry
        ref=self.root/'reference.xyz'
        path,_,_=self._source(ref,blocked=True,second=True)
        report_path=self.root/'ik_report.json'
        ref.unlink()
        with patch('cleanbot_hardware.point_cloud_collision.snapshot_reference',
                   side_effect=AssertionError('disabled mode read the cloud')):
            result=audit_geometry(path,MODELS,self.settings,self.q,report_path,
                options={'budget':1,'multiple_seeds':False,'check_ground':True,'point_cloud_mode':'disabled'})
            self.assertTrue(result['geometric_checks_passed'],result['failures'])
            self.assertEqual(result['point_cloud_review']['status'],'disabled')
            self.assertFalse(result['check_scope']['point_cloud_collision_checked'])
            for check in ('ground_checked','joint_limits_checked','self_tool_collision_checked',
                          'adjacent_joint_segments_checked'):
                self.assertTrue(result['check_scope'][check])
            self.assertNotIn('point_cloud_check',result)
            self.assertFalse((self.root/ASSET).exists())
            alt=self.root/'review';alt.mkdir()
            with self.assertRaisesRegex(ValueError,'避碰已关闭'):
                review(report_path,MODELS,alt/'ik_report.json')
            saved=editor_program.export(report_path,MODELS)
            program,digest=load_program(saved)
            self.assertTrue(program['evidence']['point_cloud_disabled'])
            self.assertNotIn('point_cloud',program['evidence'])
            self.assertNotIn('bound_registered_reference_cloud',
                audit_entry(program,saved,digest,program['expected_start_joint_deg'])['checks'])
            inconsistent=copy.deepcopy(program)
            inconsistent['evidence']['point_cloud']={'path':ASSET}
            with self.assertRaisesRegex(ValueError,'关闭状态'):
                editor_program.validate(inconsistent,saved)
            malformed=copy.deepcopy(result)
            malformed['point_cloud_review']['status']='pending'
            with self.assertRaisesRegex(ValueError,'关闭状态'):
                editor_program.require_handoff_scope(malformed)
            again=rebuild(saved,0,self.root/'rebuild',expected_sha256=digest)
            rebuilt,_=load_program(again['program_path'])
            self.assertTrue(rebuilt['evidence']['point_cloud_disabled'])
            self.assertNotIn('point_cloud',rebuilt['evidence'])
            fresh=json.loads(Path(again['report_path']).read_text(encoding='utf-8'))
            self.assertEqual(fresh['point_cloud_review']['status'],'disabled')
            self.assertTrue(fresh['check_scope']['singularity_checked'])

    def test_clear_report_binds_cloud_to_portable_bundle(self):
        ref = self.root / 'reference.xyz'
        path, _, _ = self._source(ref)
        report_path = self.root / 'ik_report.json'
        report = audit_geometry(path, MODELS, self.settings, self.q, report_path,
            options={'budget': 1, 'multiple_seeds': False, 'check_ground': True})
        self.assertTrue(report['geometric_checks_passed'], report['failures'])
        self.assertTrue(report['check_scope']['point_cloud_collision_checked'])
        self.assertEqual(report['point_cloud_check']['policy'], POLICY)
        ref.unlink()
        saved = editor_program.export(report_path, MODELS)
        program, digest = load_program(saved)
        self.assertFalse(program['hardware_authorized'])
        self.assertEqual(program['evidence']['point_cloud']['sha256'], report['point_cloud_check']['asset_sha256'])
        from cleanbot_hardware.runtime_entry import audit_entry
        current = program['expected_start_joint_deg']
        self.assertIn('bound_registered_reference_cloud', audit_entry(program, saved, digest, current)['checks'])
        omitted = copy.deepcopy(program)
        omitted['evidence'].pop('point_cloud')
        with self.assertRaisesRegex(ValueError, '点云快照绑定'):
            editor_program.validate(omitted, saved)
        (saved.parent / ASSET).write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, '检查包内容变化'):
            editor_program.validate(program, saved)

    def test_legacy_cloud_bundle_rechecks_with_current_scope(self):
        from cleanbot_hardware.contact_ik import rebuild
        ref = self.root / 'reference.xyz'
        path, _, _ = self._source(ref, second=True)
        report_path = self.root / 'ik_report.json'
        report = audit_geometry(path, MODELS, self.settings, self.q, report_path,
            options={'budget': 1, 'multiple_seeds': False, 'check_ground': True})
        self.assertTrue(report['geometric_checks_passed'], report['failures'])
        record = report['point_cloud_check']
        record.update(policy=LEGACY_POLICY, brush_face_depth_mm=2., brush_contact_path_mm=6.)
        report_path.write_text(json.dumps(report, ensure_ascii=False), encoding='utf-8')
        saved = editor_program.export(report_path, MODELS)
        program, digest = load_program(saved)
        self.assertEqual(editor_program.validate(program, saved)['point_cloud_check']['policy'], LEGACY_POLICY)
        ref.unlink()
        result = rebuild(saved, 0, self.root / 'rebuild', expected_sha256=digest)
        rebuilt = json.loads(Path(result['report_path']).read_text(encoding='utf-8'))
        self.assertEqual(rebuilt['point_cloud_check']['policy'], POLICY)
        self.assertEqual(rebuilt['point_cloud_check']['asset_sha256'], record['asset_sha256'])
        self.assertNotIn('brush_face_depth_mm', rebuilt['point_cloud_check'])
        self.assertNotIn('brush_contact_path_mm', rebuilt['point_cloud_check'])


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0]], verbosity=2)
