"""Restriction runtime preflight tests: fake bindings/model only, never SDK I/O."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'd405_handeye'))
from cleanbot_hardware.client import RobotError
from cleanbot_hardware.restriction_runtime import audit_restrictions
from cleanbot_hardware.restriction_points import RestrictionCollisionError, config_digest


class FakeModel:
    def __init__(self, root=None, config=None, tool=None):
        self.root = root; self.config = config; self.tool = tool
        self.samples = []; self.on_state = None; self.collide = None

    def check_state(self, q):
        q = np.asarray(q, float).copy(); self.samples.append(q)
        if self.on_state: self.on_state(q)
        if self.collide and self.collide(q):
            raise RestrictionCollisionError({'point_id': 'no-go-1', 'label': '限位球',
                'link': 'Link3', 'distance_mm': 2., 'radius_mm': 10.,
                'clearance_mm': 3., 'gap_mm': -11.})
        return {'checked': True, 'enabled_point_count': 1,
            'minimum_clearance_mm': 50. - float(abs(q[0]))}


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.path = self.root / 'joint_program.json'; (self.root / 'models').mkdir()
        self.config = {'schema': 'cleanbot.restriction_points.v1', 'frame': 'current_robot_base',
            'units': 'mm', 'enabled': True, 'clearance_mm': 3., 'points': [
                {'id': 'no-go-1', 'label': '限位球', 'center_mm': [500., 0., 0.],
                 'radius_mm': 10., 'enabled': True}]}
        self.program = {'schema': 'cleanbot.editor_joint_program.v1',
            'restriction_config': self.config, 'tool_geometry_mm':
                {'shaft_diameter': 20., 'head_diameter': 50., 'total_length': 373.},
            'expected_start_joint_deg': [0.] * 7, 'phases': [
                {'name': 'segment_1', 'waypoints_deg': [[0.] * 7, [.6] + [0.] * 6]},
                {'name': 'segment_2', 'waypoints_deg': [[1.2] + [0.] * 6]}]}
        self.path.write_text(json.dumps(self.program), encoding='utf-8')
        for name in ('nominal_geometry.json', 'ik_report.json',
                     'models/physical_model.urdf', 'models/model_bounds.json'):
            (self.root / name).write_text('BOUND TEST DATA ' + name, encoding='utf-8')
        self.original = {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        self.sha = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.validations = 0

    def tearDown(self): self.temp.cleanup()

    def loader(self, path):
        return json.loads(Path(path).read_text(encoding='utf-8')), hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def validator(self, program, path):
        self.validations += 1
        for file, original in self.original.items():
            if file == self.path: continue
            if file.read_bytes() != original: raise ValueError('bound asset changed: ' + file.name)
        if program['restriction_config'] != self.config: raise ValueError('restriction binding changed')
        return {'model_sha256': {'physical_model.urdf': 'synthetic', 'model_bounds.json': 'synthetic'}}

    def audit(self, model=None, current=None, **kwargs):
        model = model or FakeModel()
        with patch('cleanbot_hardware.restriction_runtime.load_program', side_effect=self.loader), \
             patch('cleanbot_hardware.restriction_runtime.validate', side_effect=self.validator):
            return audit_restrictions(self.program, self.path, self.sha,
                current or [.1] + [0.] * 6, model_factory=lambda *a: model, **kwargs)

    def test_near_seed_still_checks_actual_entry_and_all_edges(self):
        model = FakeModel(); before = copy.deepcopy(self.program)
        result = self.audit(model)
        self.assertTrue(result['passed'] and result['checked'])
        self.assertEqual(result['checked_edges'], 3)
        self.assertEqual(result['checked_states'], len(model.samples))
        self.assertTrue(np.allclose(model.samples[0], [.1] + [0.] * 6))
        self.assertTrue(any(np.allclose(q, [0.] * 7) for q in model.samples))
        self.assertTrue(np.allclose(model.samples[-1], [1.2] + [0.] * 6))
        self.assertLessEqual(max(np.max(np.abs(b - a)) for a, b in zip(model.samples, model.samples[1:])), .15 + 1e-12)
        self.assertEqual(self.validations, 2)
        self.assertEqual(result['restriction_config_sha256'], config_digest(self.config))
        self.assertEqual(self.program, before)
        self.assertEqual(self.original, {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()})
        self.assertFalse(result['physical_motion_sent'] or result['opens_controller_connection']
            or result['move_to_old_seed'] or result['point_cloud_checked'])

    def test_selected_segment_checks_current_entry_without_skipped_targets(self):
        model=FakeModel();model.collide=lambda q:abs(q[0])<1e-9
        result=self.audit(model,phase_index=1)
        self.assertEqual((result['phase_index'],result['checked_edges'],result['target_count']),(1,1,1))
        self.assertTrue(np.allclose(model.samples[-1],[1.2]+[0.]*6))

    def test_runtime_requires_matching_cylinder_evidence_for_every_sample(self):
        self.config['cylinders']=[{'id':'test-cylinder','label':'cylinder','enabled':True,
            'center_mm':[600.,0.,0.],'rpy_deg':[0.,20.,0.],'radius_mm':25.,'height_mm':150.}]
        self.path.write_text(json.dumps(self.program),encoding='utf-8')
        self.sha=hashlib.sha256(self.path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(RobotError,'actual_current.*圆柱禁区数量'):
            self.audit(FakeModel())

        class CylinderModel(FakeModel):
            def check_state(self,q):
                return dict(super().check_state(q),enabled_cylinder_count=1)

        model=CylinderModel();report=self.audit(model)
        self.assertTrue(report['passed'] and report['checked'])
        self.assertEqual(report['enabled_cylinder_count'],1)
        self.assertEqual(report['checked_states'],len(model.samples))

    def test_near_seed_current_collision_not_skipped(self):
        model = FakeModel(); model.collide = lambda q: abs(q[0] - .1) < 1e-9
        with self.assertRaisesRegex(RobotError, 'actual_current.*no-go-1.*Link3'):
            self.audit(model)
        self.assertEqual(len(model.samples), 1)

    def test_safe_endpoints_but_middle_collision_rejected(self):
        model = FakeModel(); model.collide = lambda q: .2 < q[0] < .4
        with self.assertRaisesRegex(RobotError, 'segment_1.*目标索引=1.*no-go-1'):
            self.audit(model)

    def test_second_segment_collision_not_just_entry_checked(self):
        model = FakeModel(); model.collide = lambda q: .8 < q[0] < 1.
        with self.assertRaisesRegex(RobotError, 'segment_2.*no-go-1'):
            self.audit(model)

    def test_cancel_before_and_during_sampling(self):
        model = FakeModel()
        with self.assertRaisesRegex(RobotError, '停止'):
            self.audit(model, cancel=lambda: True)
        self.assertFalse(model.samples)
        cancelled = [False]; model.on_state = lambda q: cancelled.__setitem__(0, True)
        with self.assertRaisesRegex(RobotError, '停止'):
            self.audit(model, cancel=lambda: cancelled[0])
        self.assertEqual(len(model.samples), 1)

    def test_program_and_all_bound_assets_changed_during_check_refused(self):
        for name in ('joint_program.json', 'nominal_geometry.json', 'ik_report.json',
                     'models/physical_model.urdf', 'models/model_bounds.json'):
            file = self.root / name; raw = file.read_bytes(); model = FakeModel()
            model.on_state = lambda q, file=file, raw=raw: file.write_bytes(raw + b' ')
            with self.subTest(name=name), self.assertRaisesRegex(RobotError, '变化|绑定失效'):
                self.audit(model)
            file.write_bytes(raw)

    def test_wrong_digest_rejected_before_model(self):
        self.sha = '0' * 64
        with self.assertRaisesRegex(RobotError, '程序已变化'):
            self.audit()

    def test_not_checked_or_wrong_count_is_not_passed(self):
        for answer in ({'checked': False, 'enabled_point_count': 1},
                       {'checked': True, 'enabled_point_count': 0}, None):
            model = FakeModel(); model.check_state = lambda q, answer=answer: answer
            with self.subTest(answer=answer), self.assertRaisesRegex(RobotError, '未确认|数量'):
                self.audit(model)

    def test_disabled_config_explicitly_not_checked_and_no_model_created(self):
        self.config['enabled'] = False
        self.path.write_text(json.dumps(self.program), encoding='utf-8')
        self.sha = hashlib.sha256(self.path.read_bytes()).hexdigest()
        with patch('cleanbot_hardware.restriction_runtime.load_program', side_effect=self.loader), \
             patch('cleanbot_hardware.restriction_runtime.validate', side_effect=self.validator):
            result = audit_restrictions(self.program, self.path, self.sha, [0.] * 7,
                model_factory=lambda *a: self.fail('disabled config cannot claim model checks'))
        self.assertTrue(result['passed']); self.assertFalse(result['checked'])
        self.assertEqual(result['checked_states'], 0)
        self.assertEqual(result['enabled_point_count'], 0)
        self.assertEqual(self.validations, 2)

    def test_model_uses_only_bound_bundle_inputs(self):
        captured = []
        def factory(*args): captured.append(args); return FakeModel(*args)
        with patch('cleanbot_hardware.restriction_runtime.load_program', side_effect=self.loader), \
             patch('cleanbot_hardware.restriction_runtime.validate', side_effect=self.validator):
            audit_restrictions(self.program, self.path, self.sha, [0.] * 7, model_factory=factory)
        root, config, tool = captured[0]
        self.assertEqual(root, self.path.parent / 'models')
        self.assertEqual(config_digest(config), config_digest(self.config))
        self.assertEqual(tool, self.program['tool_geometry_mm'])


if __name__ == '__main__': unittest.main(argv=[sys.argv[0]], verbosity=2)
