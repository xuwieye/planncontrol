"""Synthetic forbidden spheres/official geometry only; no robot or network calls."""
import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'd405_handeye'))
MODELS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/'models'/'rm75'
from cleanbot_hardware.offline_kinematics import Arm
from cleanbot_hardware.restriction_points import (RestrictionModel, RestrictionCollisionError,
    empty_config, normalize_config, config_digest)

TOOL = {'shaft_diameter': 20., 'head_diameter': 50., 'total_length': 373.}
Q = [14.133, 86.528, -105.692, -88.331, 92.416, -12.851, 87.489]


def config(center=(10000, 10000, 10000), radius=10., **kwargs):
    result = empty_config()
    result.update(enabled=True, points=[{'id': 'p1', 'label': 'synthetic sphere',
        'center_mm': list(center), 'radius_mm': radius, 'enabled': True}])
    result.update(kwargs)
    return result


class Tests(unittest.TestCase):
    def test_far_near_disabled_and_summary_no_world_height(self):
        model = RestrictionModel(MODELS, config(), TOOL)
        self.assertTrue(model.check(Q)['checked'])
        self.assertGreater(model.check(Q)['minimum_clearance_mm'], 10000)
        summary = model.summary()
        self.assertFalse(summary['world_mount_applied'])
        self.assertFalse(summary['point_cloud_checked'])
        self.assertEqual(len(summary['collision_links']), 9)
        self.assertEqual(summary['frame'], 'current_robot_base')
        model = RestrictionModel(MODELS, config((0, 0, 50)), TOOL)
        with self.assertRaises(RestrictionCollisionError) as caught:
            model.check(Q)
        self.assertEqual(caught.exception.detail['point_id'], 'p1')
        self.assertEqual(caught.exception.detail['link'], 'base_link')
        self.assertIn('current_robot_base', str(caught.exception))
        for case in (empty_config(), config((0, 0, 50), enabled=False)):
            model = RestrictionModel(MODELS, case, TOOL)
            self.assertFalse(model.check(Q)['checked'])
            self.assertIsNone(model.check(Q)['minimum_clearance_mm'])
        case = config((0, 0, 50))
        case['points'][0]['enabled'] = False
        self.assertFalse(RestrictionModel(MODELS, case, TOOL).check(Q)['checked'])

    def test_tangent_rejects_but_positive_gap_passes_and_clearance_expands(self):
        data = json.loads((MODELS / 'model_bounds.json').read_text(encoding='utf-8'))
        box = next(b for b in data['collision_bounds'] if b['link'] == 'right_base_link')
        center = [box['high'][0] * 1000 + 30, -40., 50.]
        with self.assertRaises(RestrictionCollisionError) as caught:
            RestrictionModel(MODELS, config(center, radius=30), TOOL).check([0.] * 7)
        self.assertAlmostEqual(caught.exception.detail['gap_mm'], 0., places=7)
        center[0] += .01
        self.assertGreater(RestrictionModel(MODELS, config(center, radius=30), TOOL).check([0.] * 7)['minimum_clearance_mm'], 0)
        with self.assertRaises(RestrictionCollisionError):
            RestrictionModel(MODELS, config(center, radius=30, clearance_mm=.02), TOOL).check([0.] * 7)

    def test_frame_units_boolean_finite_and_unique_id_validation(self):
        bad = []
        for key, value in (('frame', 'world'), ('units', 'm'), ('enabled', 1), ('enabled', 'true'),
                ('clearance_mm', float('nan')), ('clearance_mm', -1.), ('clearance_mm', True)):
            case = config()
            case[key] = value
            bad.append(case)
        for key, value in (('center_mm', [False, 0, 0]), ('center_mm', [0, 0, float('inf')]),
                ('center_mm', [0, 0]), ('radius_mm', 0), ('radius_mm', True),
                ('enabled', 1), ('enabled', 'false'), ('id', ''), ('id', ' p1 '), ('label', 1)):
            case = config()
            case['points'][0][key] = value
            bad.append(case)
        duplicate = config()
        duplicate['points'].append(copy.deepcopy(duplicate['points'][0]))
        bad.append(duplicate)
        for case in bad:
            with self.subTest(case=case):
                with self.assertRaises(ValueError):
                    normalize_config(case)
        self.assertEqual(normalize_config(config()), config())
        self.assertNotEqual(config_digest(config()), config_digest(config(enabled=False)))
        self.assertNotEqual(config_digest(config()), config_digest(config(clearance_mm=.01)))

    def test_all_configuration_changes_affect_hash_and_snapshot_not_mutated(self):
        original = config()
        model = RestrictionModel(MODELS, original, TOOL)
        frozen = model.config_sha256
        original['points'][0]['center_mm'][0] = 0.
        original['points'][0]['enabled'] = False
        self.assertEqual(model.config_sha256, frozen)
        self.assertTrue(model.check(Q)['checked'])
        for key, value in (('label', 'changed'), ('radius_mm', 15.), ('enabled', False),
                ('center_mm', [9000, 10000, 10000]), ('id', 'new')):
            case = config()
            case['points'][0][key] = value
            self.assertNotEqual(config_digest(case), frozen)
        output = model.summary()
        output['config']['points'][0]['center_mm'][0] = 0.
        self.assertEqual(model.config['points'][0]['center_mm'][0], 10000.)

    def test_large_finite_coordinates_cannot_overflow_squared_norm_and_false_pass(self):
        with self.assertRaises(RestrictionCollisionError):
            RestrictionModel(MODELS, config([1e200, 0, 0], radius=1.5e200), TOOL).check(Q)

    def test_rotated_fk_is_physical_base_and_spheres_transform_to_link_boxes(self):
        model = RestrictionModel(MODELS, config(), TOOL)
        arm = Arm(MODELS / 'physical_model.urdf')
        random = np.random.default_rng(81)
        for q in random.uniform(-35, 35, (8, 7)):
            transforms = model.transforms(q)
            np.testing.assert_allclose(transforms[-1], arm.fk(np.deg2rad(q)), atol=1e-12)
            box_index = 4
            box = transforms[model.slots[box_index]] @ model.origins[box_index]
            local_center = (model.lows[box_index] + model.highs[box_index]) / 2
            center = (box[:3, :3] @ local_center + box[:3, 3]) * 1000
            with self.assertRaises(RestrictionCollisionError):
                RestrictionModel(MODELS, config(center, radius=.001), TOOL).check(q)
        np.testing.assert_allclose(model.transforms([0.] * 7)[0], np.eye(4), atol=0)

    def test_tool_shaft_head_and_contact_detected_without_tcp_or_mount_reapplication(self):
        flange = Arm(MODELS / 'physical_model.urdf').fk(np.deg2rad(Q))
        for local, expected in (([0, 0, .18], 'brush_shaft'), ([0, 0, .36], 'brush_head')):
            center = (flange[:3, :3] @ local + flange[:3, 3]) * 1000
            with self.assertRaises(RestrictionCollisionError) as caught:
                RestrictionModel(MODELS, config(center, radius=1), TOOL).check(Q)
            self.assertEqual(caught.exception.detail['link'], expected)
        center = (flange[:3, :3] @ [.02, 0, .18] + flange[:3, 3]) * 1000
        with self.assertRaises(RestrictionCollisionError) as caught:
            RestrictionModel(MODELS, config(center, radius=10), TOOL).check(Q)
        self.assertEqual(caught.exception.detail['link'], 'brush_shaft')
        self.assertAlmostEqual(caught.exception.detail['gap_mm'], 0., places=7)
        for key in TOOL:
            bad = dict(TOOL)
            bad[key] = False
            with self.assertRaises(ValueError):
                RestrictionModel(MODELS, config(), bad)

    def test_model_coverage_origin_axis_and_digest_mutations_rejected(self):
        for mode in ('missing', 'duplicate', 'origin', 'axis', 'geometry', 'bounds'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                for name in ('physical_model.urdf', 'model_bounds.json'):
                    shutil.copy2(MODELS / name, root / name)
                bound_path = root / 'model_bounds.json'
                data = json.loads(bound_path.read_text(encoding='utf-8'))
                if mode == 'missing':
                    data['collision_bounds'].pop(4)
                elif mode == 'duplicate':
                    data['collision_bounds'].append(copy.deepcopy(data['collision_bounds'][0]))
                elif mode == 'origin':
                    data['collision_bounds'][0]['origin'][0][3] += .1
                elif mode == 'axis':
                    data['joints'][0]['axis'] = [1, 0, 0]
                elif mode == 'geometry':
                    path = root / 'physical_model.urdf'
                    path.write_text(path.read_text(encoding='utf-8').replace('name="Link8"', 'name="Different8"'), encoding='utf-8')
                elif mode == 'bounds':
                    data['collision_bounds'][0]['low'][0] = float('nan')
                bound_path.write_text(json.dumps(data), encoding='utf-8')
                with self.assertRaises((ValueError, KeyError)):
                    RestrictionModel(root, config(), TOOL)

    def test_joint_state_validation_cancellation_and_sampled_edge_interior(self):
        model = RestrictionModel(MODELS, config(), TOOL)
        for q in ([0.] * 6, [False] * 7, [float('nan')] * 7):
            with self.assertRaises(ValueError):
                model.check(q)
        for step in (0, -.1, 1, True):
            with self.assertRaises(ValueError):
                model.check_edge(Q, Q, step_deg=step)
        with self.assertRaisesRegex(ValueError, '取消'):
            model.check_edge(Q, Q, cancel=lambda: True)
        calls = []
        def sample(q):
            calls.append(q.tolist())
            return {'checked': True, 'minimum_clearance_mm': 100 - len(calls), 'nearest': {'sample': len(calls)}}
        model.check = sample
        last = np.asarray(Q) + [.3, 0, 0, 0, 0, 0, 0]
        result = model.check_edge(Q, last)
        self.assertEqual(result['sampled_states'], 4)  # conservative ceil handles float .3 rounding
        np.testing.assert_allclose(calls[0], Q)
        np.testing.assert_allclose(calls[-1], last)
        self.assertLessEqual(np.max(np.abs(np.diff(calls, axis=0))), .15 + 1e-12)
        model.check = lambda q: (_ for _ in ()).throw(RestrictionCollisionError({
            'point_id': 'p', 'label': '', 'link': 'base_link', 'distance_mm': 0.,
            'radius_mm': 1., 'clearance_mm': 0., 'gap_mm': -1.}))
        with self.assertRaises(RestrictionCollisionError) as caught:
            model.check_edge(Q, last)
        self.assertIn('edge_sample_index', caught.exception.detail)

    def test_many_spheres_reuse_model_and_vectorized_checks(self):
        data = config()
        data['points'] = [dict(data['points'][0], id=f'p{i}', center_mm=[10000 + i, 10000, 10000]) for i in range(64)]
        model = RestrictionModel(MODELS, data, TOOL)
        other = RestrictionModel(MODELS, data, TOOL)
        self.assertIs(model.steps, other.steps)
        before = time.perf_counter()
        for _ in range(1361):
            model.check(Q)
        elapsed = time.perf_counter() - before
        print(f'RESTRICTION_PERF_1361_STATES_64_SPHERES_S={elapsed:.3f}')
        self.assertLess(elapsed, 10.)

    def test_actual_joint_edge_can_hit_sphere_even_when_both_targets_are_clear(self):
        model = RestrictionModel(MODELS, config(), TOOL)
        transforms = model.transforms(Q)
        index = model.names.index('Link4')
        box = transforms[model.slots[index]] @ model.origins[index]
        center = (box[:3, :3] @ ((model.lows[index] + model.highs[index]) / 2) + box[:3, 3]) * 1000
        model = RestrictionModel(MODELS, config(center, radius=.1), TOOL)
        first, last = np.array(Q), np.array(Q)
        first[0] -= 50
        last[0] += 50
        self.assertTrue(model.check(first)['checked'])
        self.assertTrue(model.check(last)['checked'])
        with self.assertRaises(RestrictionCollisionError) as caught:
            model.check_edge(first, last)
        self.assertGreater(caught.exception.detail['edge_sample_index'], 0)
        self.assertLess(caught.exception.detail['edge_sample_index'], caught.exception.detail['edge_sample_count'] - 1)


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0]], verbosity=2)
