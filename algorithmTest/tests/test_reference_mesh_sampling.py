"""Offline Mesh sampling, metric transforms and original input identity."""
import tempfile
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'d405_handeye'))
from calib import reference_registration as r
from calib.registration_document import load_registration,register_with_history,save_registration
from trajectory_editor.poly_binding import digest


class MeshSamplingTests(unittest.TestCase):
    def test_mesh_surface_sampling_and_registration_keep_original_reference(self):
        o3d,_=r.require_open3d()
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            reference_path=folder/'unequal_box.ply'
            mesh=o3d.geometry.TriangleMesh.create_box(.22,.13,.09)
            reference=dict(xyz=np.asarray(mesh.vertices),triangles=np.asarray(mesh.triangles))
            target=r.pose_mm_deg_to_matrix([350,-210,120,6,-9,17])
            sample,_=r._sample_mesh_surface(reference,.008)
            sensor=np.asarray(r._pcd(o3d,{'xyz':sample}).voxel_down_sample(.008).points)
            source_path=folder/'merged.npz'
            np.savez(source_path,xyz=r.transform_points(sensor,target))
            mesh.scale(1000,center=(0,0,0))
            self.assertTrue(o3d.io.write_triangle_mesh(str(reference_path),mesh))
            original_hash=digest(reference_path)
            data=r.load_inputs(source_path,reference_path,reference_unit='mm')
            self.assertEqual(len(data['reference']['xyz']),8)
            self.assertEqual(len(data['reference']['triangles']),12)
            settings=r.RegistrationSettings(min_points=100)
            result=r.register_clouds(data['source'],data['reference'],settings=settings,
                manual_transform_reference_from_base=np.linalg.inv(target))
            stats=result['reference_sampling']
            self.assertEqual(stats['method'],'mesh_surface_voxel')
            self.assertGreater(stats['reference_sampled_points'],100)
            ratio=stats['sampled_spacing_mm']/stats['d405_spacing_mm']
            self.assertLess(abs(ratio-1),.5)
            np.testing.assert_allclose(result['T_base_from_reference'],target,atol=.006)
            np.testing.assert_allclose(result['reference_aligned'],
                r.transform_points(data['reference']['xyz'],result['T_base_from_reference']))
            files=r.export_results(folder/'out',source=data['source'],reference=data['reference'],
                registration=result)['files']
            np.testing.assert_allclose(r.load_cloud(files['sampled_reference'],unit='m')['xyz'],
                result['reference_points_used'],atol=1e-7)
            save_registration(files['registration'],data,result)
            restored=load_registration(files['registration'],data)
            self.assertEqual(restored['reference_sampling'],stats)
            np.testing.assert_array_equal(restored['reference_points_used'],result['reference_points_used'])
            self.assertEqual(digest(reference_path),original_hash)

    def test_automatic_keeps_existing_point_cloud_and_manual_voxel_is_supported(self):
        o3d,_=r.require_open3d()
        x,y=np.meshgrid(np.arange(20)*.003,np.arange(20)*.003)
        source=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
        dense=np.vstack([source,source+[.001,0,0]])
        values={'xyz':dense}
        auto=r.RegistrationSettings(min_points=20)
        unchanged,report=r.prepare_registration_reference(o3d,source,values,auto)
        self.assertIs(unchanged,dense)
        self.assertIsNone(report)
        settings=r.RegistrationSettings.from_params(dict(reference_sampling='manual',reference_voxel_mm=6))
        settings.min_points=20
        points,report=r.prepare_registration_reference(o3d,source,values,settings)
        self.assertEqual(report['method'],'point_cloud_voxel')
        self.assertEqual(report['voxel_mm'],6.)
        self.assertLess(len(points),len(dense))


class RegistrationRepeatTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / 'merged.npz'
        self.reference = self.root / 'reference.xyz'
        self.points = np.array([[.01, 0, 0], [0, .01, 0], [0, 0, .01]])
        np.savez(self.source, xyz=self.points)
        np.savetxt(self.reference, self.points)
        self.settings = r.RegistrationSettings()
        self.matrix = r.pose_mm_deg_to_matrix([10, -5, 4, 2, 3, 4])
        self.good = dict(T_base_from_reference=self.matrix, source_roi=None,
                         metrics={'median_mm': 8., 'within_10mm': .6})

    def load(self, *, reference_unit='m'):
        return r.load_inputs(self.source, self.reference, source_unit='m', reference_unit=reference_unit)

    def test_identical_request_reuses_the_exact_transform_after_reloading(self):
        with patch('calib.registration_document.register_clouds', return_value=dict(self.good)) as solve:
            register_with_history(self.load(), self.settings, output_dir=self.root)
        self.assertEqual(solve.call_count, 1)
        cache = self.root / 'last_good_registration.json'
        before = cache.read_bytes()
        with patch('calib.registration_document.register_clouds',
                   side_effect=AssertionError('matching request recomputed')):
            repeated = register_with_history(self.load(), self.settings, output_dir=self.root)
        np.testing.assert_array_equal(repeated['T_base_from_reference'], self.matrix)
        self.assertEqual(repeated['registration_reused'], '已复用相同输入和参数的配准')
        self.assertEqual(cache.read_bytes(), before)

    def test_matching_saved_alignment_seeds_auto_and_survives_a_weak_refinement(self):
        data = self.load()
        exported = self.root / 'registration.json'
        save_registration(exported, data, self.good)
        before = exported.read_bytes()
        weak = dict(self.good, T_base_from_reference=np.eye(4),
                    metrics={'median_mm': 20., 'within_10mm': .2})
        with patch('calib.registration_document.register_clouds', return_value=weak) as solve:
            result = register_with_history(data, self.settings, output_dir=self.root)
        self.assertFalse(solve.call_args.kwargs['settings'].use_global)
        np.testing.assert_array_equal(solve.call_args.kwargs['initial_transform'], self.matrix)
        np.testing.assert_array_equal(result['T_base_from_reference'], self.matrix)
        self.assertTrue(r.registration_fit_passed(result['metrics']))
        self.assertEqual(exported.read_bytes(), before)

    def test_changed_units_roi_or_cloud_bytes_do_not_reuse_a_previous_result(self):
        exported = self.root / 'registration.json'
        save_registration(exported, self.load(), self.good)
        weak = dict(self.good, metrics={'median_mm': 20., 'within_10mm': .2})
        for data, roi in ((self.load(reference_unit='mm'), None),
                          (self.load(), [[0, 0, 0], [.1, .1, .1]])):
            with patch('calib.registration_document.register_clouds', return_value=dict(weak)) as solve:
                result = register_with_history(data, self.settings, output_dir=self.root, source_roi=roi)
            self.assertTrue(solve.call_args.kwargs['settings'].use_global)
            self.assertIsNone(solve.call_args.kwargs['initial_transform'])
            self.assertFalse(r.registration_fit_passed(result['metrics']))
        loaded = self.load()
        np.savez(self.source, xyz=self.points + .01)
        with self.assertRaisesRegex(r.ReferenceRegistrationError, '已变化'):
            register_with_history(loaded, self.settings, output_dir=self.root)
        with patch('calib.registration_document.register_clouds', return_value=dict(weak)) as solve:
            register_with_history(self.load(), self.settings, output_dir=self.root)
        self.assertIsNone(solve.call_args.kwargs['initial_transform'])


if __name__=='__main__':
    unittest.main()
