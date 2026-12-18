"""Offline provenance checks for post-run visual template matching."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'd405_handeye'))
from cleanbot_hardware import point_cloud_collision as pc, visual_binding as vb


class BindingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / 'joint_program.json'
        self.ref = self.root / 'model.npz'
        self.xyz = np.array([[50., 0., 0.], [100., 50., 0.], [50., 70., 30.]])
        np.savez(self.ref, xyz=self.xyz)
        self.matrix = np.array([[0., -1., 0., .50], [1., 0., 0., .03],
                                [0., 0., 1., .12], [0., 0., 0., 1.]])
        self.meta = dict(path=str(self.ref), scale=.001, sha256=pc.file_sha256(self.ref))
        self.data = dict(base_frame='current_robot_base', reference=self.ref.name,
                         convention='p_base = T_base_from_reference @ p_reference',
                         T_base_from_reference=self.matrix.tolist(),
                         T_reference_from_base=np.linalg.inv(self.matrix).tolist())

    def write(self, name, data):
        path = self.root / name
        path.write_text(json.dumps(data), encoding='utf-8')
        return pc.file_sha256(path)

    def registration(self, **fields):
        digest = self.write('registration.json', dict(self.data, **fields))
        return dict(registration_path=str(self.root / 'registration.json'), registration_sha256=digest)

    def bundle(self, *, disabled=False, meta=None):
        geometry = self.root / 'nominal_geometry.json'
        payload = dict(target_frame='zero_tool_flange', base_frame='current_robot_base',
                       tcp_compensation_applied=True, reference_cloud=str(self.ref),
                       settings={'tcp_pose': [0.] * 6}, T_base_from_reference=self.matrix.tolist(),
                       input_unit_normalization={'original_loaded_files': {
                           'reference': self.meta if meta is None else meta}},
                       base_position_compensation={'T_current_base_from_reference': self.matrix.tolist()},
                       segments=[dict(poses=[dict(T_base_from_flange=np.eye(4).tolist())])])
        evidence = dict(geometry=geometry.name, geometry_sha256=self.write(geometry.name, payload),
                        report='ik_report.json')
        report = dict(schema=vb.REPORT_SCHEMA, source=str(geometry),
                      source_sha256=evidence['geometry_sha256'],
                      check_scope={'point_cloud_collision_checked': not disabled})
        if disabled:
            report.update(search_options={'point_cloud_mode': 'disabled'},
                          point_cloud_review={'status': 'disabled'})
            evidence['point_cloud_disabled'] = True
        else:
            _, record = pc.snapshot_reference(payload, geometry, self.root / pc.ASSET)
            report['point_cloud_check'] = dict(record, checked_states=1)
            evidence['point_cloud'] = dict(path=pc.ASSET, sha256=record['asset_sha256'])
        evidence['report_sha256'] = self.write(evidence['report'], report)
        return dict(evidence=evidence)

    def check(self, result, source):
        np.testing.assert_allclose(result['base_from_reference'], self.matrix)
        np.testing.assert_allclose(result['reference']['xyz'], self.xyz * .001)
        self.assertEqual(result['reference']['unit'], 'mm')
        self.assertEqual(result['source'], source)
        self.assertEqual(result['sha256'], self.meta['sha256'])
        self.assertEqual(result['path'], str(self.ref.resolve()))

    def test_no_implicit_discovery(self):
        self.bundle()
        self.registration()
        self.assertIsNone(vb.resolve_reference({}, self.path, {}))

    def test_checked_bundle(self):
        program = self.bundle()
        self.check(vb.resolve_reference(program, self.path, {}), 'program_snapshot')
        with self.assertRaisesRegex(ValueError, '替换'):
            vb.resolve_reference(program, self.path, self.registration())
        (self.root / 'ik_report.json').write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError, '变化'):
            vb.resolve_reference(program, self.path, {})

    def test_disabled_checks_still_use_geometry(self):
        program = self.bundle(disabled=True)
        self.check(vb.resolve_reference(program, self.path, {}), 'program_geometry')
        np.savez(self.ref, xyz=self.xyz + 1.)
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            vb.resolve_reference(program, self.path, {})

    def test_disabled_without_units_or_hash_does_not_guess(self):
        for field in ('sha256', 'scale'):
            meta = dict(self.meta)
            del meta[field]
            program = self.bundle(disabled=True, meta=meta)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, '缺少'):
                vb.resolve_reference(program, self.path, {})

    def test_external_requires_binding_to_this_npy(self):
        asset = self.bundle()['evidence']['point_cloud']
        options = dict(reference_path=str(self.root / pc.ASSET), reference_sha256=asset['sha256'])
        self.check(vb.resolve_reference({}, self.path, options), 'external_snapshot')
        sibling = self.root / 'ik_report.json'
        report = json.loads(sibling.read_text(encoding='utf-8'))
        report['point_cloud_check']['asset_sha256'] = '0' * 64
        self.write(sibling.name, report)
        with self.assertRaisesRegex(ValueError, '没有绑定'):
            vb.resolve_reference({}, self.path, options)
        sibling.unlink()
        self.assertIsNone(vb.resolve_reference({}, self.path, options))
        np.save(self.root / pc.ASSET, self.xyz)
        with self.assertRaisesRegex(ValueError, '变化'):
            vb.resolve_reference({}, self.path, options)

    def test_external_report_wrong_transform_rejected(self):
        asset = self.bundle()['evidence']['point_cloud']
        options = dict(reference_path=str(self.root / pc.ASSET), reference_sha256=asset['sha256'])
        sibling = self.root / 'ik_report.json'
        report = json.loads(sibling.read_text(encoding='utf-8'))
        report['point_cloud_check']['T_current_base_from_reference'] = np.eye(4).tolist()
        self.write(sibling.name, report)
        with self.assertRaisesRegex(ValueError, '顶点'):
            vb.resolve_reference({}, self.path, options)

    def test_registration_reloads_full_mesh(self):
        options = self.registration(reference_scale=.001, reference_sha256=self.meta['sha256'])
        original = vb.rr.load_cloud

        def fake_mesh(path, *, unit, load_mesh):
            self.assertTrue(load_mesh)
            return dict(original(path, unit=unit), triangles=np.array([[0, 1, 2]]))

        with patch.object(vb.rr, 'load_cloud', side_effect=fake_mesh):
            result = vb.resolve_reference({}, self.path, options)
        self.check(result, 'registration')
        np.testing.assert_array_equal(result['reference']['triangles'], [[0, 1, 2]])
        self.registration(reference_scale=.001, reference_sha256='0' * 64)
        with self.assertRaisesRegex(ValueError, '确认后'):
            vb.resolve_reference({}, self.path, options)

    def test_registration_rejects_conflicts(self):
        for key, value in (('reference_scale', True), ('reference_sha256', '0' * 64),
                           ('base_frame', 'capture_robot_base'), ('convention', 'inverse'),
                           ('T_reference_from_base', self.matrix.tolist()),
                           ('base_position_compensation', {
                               'T_capture_base_from_current_base': np.eye(4).tolist(),
                               'T_capture_base_from_reference': np.eye(4).tolist()}),
                           ('base_position_compensation', {'T_current_base_from_reference': np.eye(4).tolist()})):
            fields = dict(reference_scale=.001, reference_sha256=self.meta['sha256'])
            fields[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                vb.resolve_reference({}, self.path, self.registration(**fields))

    def test_legacy_registration_needs_exact_ordered_alignment(self):
        options = self.registration()
        with self.assertRaisesRegex(ValueError, '缺少同目录'):
            vb.resolve_reference({}, self.path, options)
        aligned = self.root / 'reference_aligned_base.ply'
        aligned.touch()
        xyz = vb.rr.transform_points(self.xyz * .001, self.matrix).astype(np.float32)
        original = vb.rr.load_cloud

        def read(path, **kwargs):
            return dict(xyz=xyz) if path == aligned else original(path, **kwargs)

        with patch.object(vb.rr, 'load_cloud', side_effect=read):
            self.check(vb.resolve_reference({}, self.path, options), 'registration_aligned_vertices')
            for xyz in (xyz[::-1], xyz + .001, xyz[:2]):
                with self.assertRaisesRegex(ValueError, '逐顶点'):
                    vb.resolve_reference({}, self.path, options)


if __name__ == '__main__':
    unittest.main(argv=sys.argv[:1], verbosity=2)
