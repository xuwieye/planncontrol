"""Noncommuting frame regression: points, TCP, flange, and file provenance."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'd405_handeye'))
from calib import reference_registration as r, trajectory_document as td


class AlignmentTests(unittest.TestCase):
    def test_known_camera_sample_rejected_before_cloud_loading(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'cloud_00.ply'
            (path.parent / 'scan.json').write_text(json.dumps({
                'frame': 'rgb_optical', 'cloud': {'file': 'cloud_00.npz', 'ply_file': path.name}}))
            with self.assertRaisesRegex(r.ReferenceRegistrationError, 'F_i @ X'):
                r.load_inputs(path, '/nonexistent/reference.xyz')

    def test_ply_header_rejects_detached_sample(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'renamed.ply'
            path.write_text('ply\nformat ascii 1.0\ncomment d405_handeye sample cloud (rgb_optical frame, meters)\nend_header\n')
            with self.assertRaisesRegex(r.ReferenceRegistrationError, '光轴系'):
                r.require_base_source({'path': str(path)})

    def test_sidecar_does_not_misclassify_different_base_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'scan.json').write_text(json.dumps({'cloud': {'file': 'cloud_00.npz', 'frame': 'rgb_optical'}}))
            self.assertEqual(r.require_base_source({'path': str(root / 'base.ply')})['path'], str(root / 'base.ply'))

    def fixture(self, frame='current_robot_base'):
        points = np.array([[1., -2., -.8], [1.1, -2.1, -.9], [1.2, -2.2, -1.]])
        old = r.pose_mm_deg_to_matrix([500, -200, 300, 20, -30, 60])
        settings = r.TrajectorySettings.from_params({'tcp_pose': [12, -9, 373, 8, -12, 22],
            'base_position_enabled': frame != 'capture_robot_base',
            'base_position_xyyaw_mm_deg': [-625, 300, -90]})
        result = r.build_flange_trajectory([points], points, old, settings=settings)
        doc = td.from_result(result, {'T_base_from_reference': old}, reference_path='/reference.xyz')
        doc.frame = frame
        doc.metadata['geometry_template']['base_frame'] = frame
        doc.segments[0].xyz[1] += [.001, -.003, .005]
        doc.segments[0].quat[1] = Rotation.from_euler('xyz', [170, 12, 35], degrees=True).as_quat()
        return doc, old

    def test_rebase_preserves_edited_reference_tcp_pose_for_current_and_capture(self):
        for frame in ('current_robot_base', 'capture_robot_base'):
            with self.subTest(frame=frame):
                doc, old = self.fixture(frame)
                before = td.flange_payload(doc)
                untouched = copy.deepcopy(doc.payload())
                new = r.pose_mm_deg_to_matrix([-800, 1300, -120, -140, 18, 90])
                result = td.rebase_registration(doc, {'T_base_from_reference': new, 'source_path': '/new/merged.npz'}, reference_path='/reference.xyz')
                payload = td.flange_payload(result)
                d = np.asarray(before['base_position_compensation']['T_capture_base_from_current_base'])
                old_ref = old if frame == 'capture_robot_base' else np.linalg.inv(d) @ old
                new_ref = new if frame == 'capture_robot_base' else np.linalg.inv(d) @ new
                for a, b in zip(before['segments'][0]['poses'], payload['segments'][0]['poses']):
                    np.testing.assert_allclose(np.linalg.inv(old_ref) @ a['T_base_from_tool'],
                                               np.linalg.inv(new_ref) @ b['T_base_from_tool'], atol=1e-12)
                self.assertEqual(doc.payload(), untouched)
                self.assertEqual(payload['source_cloud'], '/new/merged.npz')
                self.assertFalse(payload['execution_ready'])
                self.assertEqual(payload['ik_constraints']['points'], {})
                self.assertNotIn('source_sha256', result.metadata)

    def test_same_rebase_is_idempotent(self):
        doc, _ = self.fixture()
        new = r.pose_mm_deg_to_matrix([300, -100, 30, 10, 45, -20])
        once = td.rebase_registration(doc, {'T_base_from_reference': new}, reference_path='/reference.xyz')
        twice = td.rebase_registration(once, {'T_base_from_reference': new}, reference_path='/reference.xyz')
        np.testing.assert_array_equal(once.segments[0].xyz, twice.segments[0].xyz)

    def test_wrong_reference_refused_without_mutation(self):
        doc, old = self.fixture()
        before = copy.deepcopy(doc.payload())
        with self.assertRaisesRegex(ValueError, '同一数采'):
            td.rebase_registration(doc, {'T_base_from_reference': old}, reference_path='/other.xyz')
        self.assertEqual(before, doc.payload())

    def test_manual_icp_transform_cloud_and_tcp_together(self):
        p = np.array([[1., -2., -.9], [1.1, -2.1, -.8], [1.2, -2.2, -.7]])
        a = r.pose_mm_deg_to_matrix([1200, -2300, 0, 180, 0, 90])
        c = r.pose_mm_deg_to_matrix([15, -12, 8, 2, -4, 5])
        m = np.linalg.inv(c @ a)
        settings = r.TrajectorySettings.from_params({'tcp_pose': [0,0,373,0,0,0]})
        result = r.build_flange_trajectory([p], p, m, settings=settings)
        np.testing.assert_allclose(result['tool_matrices'][:,:3,3], r.transform_points(p,m), atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(result['flange_matrices'][:,:3,3]-result['tool_matrices'][:,:3,3],axis=1),.373)


if __name__ == '__main__': unittest.main(argv=sys.argv[:1])
