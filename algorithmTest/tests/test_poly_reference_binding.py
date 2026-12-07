"""Explicit reference identity and independent units; no device imports."""
import json
from pathlib import Path
import hashlib
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'd405_handeye'))
from trajectory_editor.core import Document, Segment
from trajectory_editor.poly_binding import read_binding, sidecar_path
from calib.reference_registration import (load_reference_poly, load_reference_tcp_project,
    relink_reference_tcp_project, load_inputs, ReferenceRegistrationError, UnresolvedTCPReferenceError)
from scipy.spatial.transform import Rotation
from calib.coordinate_trace import input_summary


class PolyBindingTests(unittest.TestCase):
    def fixture(self, root, *, cloud_unit='m', role='tool_tcp'):
        points=np.array([[.71,.23,.97],[.72,.22,.96],[.73,.21,.95]])
        cloud=root/'visual.xyz';np.savetxt(cloud,points*(1000 if cloud_unit=='mm' else 1))
        q=Rotation.from_euler('xyz', [[180,12,55],[160,-7,89],[150,13,-23]],degrees=True).as_quat()
        doc=Document([Segment(points[:2],q[:2],radius_m=[.011,.018]),Segment(),Segment(points[2:],q[2:])],
                     cloud_path=str(cloud),cloud_unit=cloud_unit,frame='ply_file',pose_role=role,default_radius_m=.037)
        doc.export(root/'editor')
        return root/'editor/trajectory.poly',cloud,points

    def test_export_retains_exact_positions_and_reference_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            path,cloud,points=self.fixture(Path(temp))
            binding=read_binding(path)
            self.assertEqual(binding['reference_cloud'],str(cloud.resolve()))
            self.assertEqual(binding['coordinate_frame'],'ply_file')
            result=load_reference_poly(path,cloud)
            np.testing.assert_allclose(np.concatenate(result['segments']),points,atol=1e-12)
            self.assertEqual([len(s) for s in result['quaternions']],[2,1])
            project=load_reference_tcp_project(result['pose_path'],cloud)
            np.testing.assert_allclose(np.concatenate(result['quaternions']),np.concatenate(project['quaternions']))
            for loaded in (result,project):
                self.assertEqual(loaded['default_coverage_radius_m'],.037)
                self.assertEqual([len(r) for r in loaded['coverage_radii_m']],[2,1])
                np.testing.assert_array_equal(np.concatenate(loaded['coverage_radii_m']),[.011,.018,.037])
            self.assertIn('reference_binding',input_summary({'trajectory':result})['trajectory'])

    def test_wrong_reference_rejected_not_silently_interpreted(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);path,cloud,points=self.fixture(root)
            other=root/'survey.xyz';np.savetxt(other,points+[1,-2,-1])
            source=root/'merged.npz';np.savez(source,xyz=points)
            with self.assertRaisesRegex(ReferenceRegistrationError,'当前⑤参考云坐标不同'):
                load_inputs(source,other,path)

    def test_poly_metres_and_cloud_millimetres_are_independent(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);path,cloud,points=self.fixture(root,cloud_unit='mm')
            source=root/'base.npz';np.savez(source,xyz=points)
            result=load_inputs(source,cloud,path,reference_unit='mm')
            np.testing.assert_allclose(result['reference']['xyz'],points)
            np.testing.assert_allclose(np.concatenate(result['trajectory']['segments']),points)
            self.assertEqual(result['trajectory']['scale'],1.)

    def test_poly_change_rejects_stale_binding(self):
        with tempfile.TemporaryDirectory() as temp:
            path,_,_=self.fixture(Path(temp));path.write_text('1 2 3\n')
            with self.assertRaisesRegex(ValueError,'POLY已修改'):read_binding(path)

    def test_same_path_changed_reference_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path,cloud,_=self.fixture(Path(temp));cloud.write_text('9 9 9\n')
            with self.assertRaisesRegex(ValueError,'参考云内容已改变'):read_binding(path)

    def test_flange_export_cannot_receive_tcp_compensation_twice(self):
        with tempfile.TemporaryDirectory() as temp:
            path,cloud,_=self.fixture(Path(temp),role='zero_tool_flange')
            with self.assertRaisesRegex(ValueError,'Base/法兰轨迹请导入'):
                load_reference_poly(path,cloud)

    def test_legacy_unbound_poly_stays_compatible_and_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);path,cloud,points=self.fixture(root)
            sidecar_path(path).unlink()
            result=load_reference_poly(path,cloud,unit='m')
            self.assertNotIn('reference_binding',result)
            self.assertNotIn('quaternions',result)
            self.assertNotIn('coverage_radii_m',result)
            self.assertNotIn('default_coverage_radius_m',result)
            np.testing.assert_allclose(np.concatenate(result['segments']),points)

    def test_identical_cloud_copy_is_same_coordinate(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);path,cloud,points=self.fixture(root)
            copy=root/'same.xyz';copy.write_bytes(cloud.read_bytes())
            np.testing.assert_allclose(np.concatenate(load_reference_poly(path,copy)['segments']),points)

    def test_pose_sidecar_mismatch_cannot_pair_old_attitudes_with_new_positions(self):
        with tempfile.TemporaryDirectory() as temp:
            path,cloud,_=self.fixture(Path(temp))
            project=path.with_name('tcp_poses.json')
            data=json.loads(project.read_bytes())
            data['segments'][0]['xyz_m'][0][0]+=.001
            raw=json.dumps(data).encode();project.write_bytes(raw)
            with self.assertRaisesRegex(ValueError,'配套TCP姿态文件已改变'):
                load_reference_poly(path,cloud)
            meta=sidecar_path(path)
            record=json.loads(meta.read_bytes())
            record['tcp_pose_project']['sha256']=hashlib.sha256(raw).hexdigest()
            meta.write_text(json.dumps(record),encoding='utf-8')
            with self.assertRaisesRegex(ReferenceRegistrationError,'分段/点位不一致'):
                load_reference_poly(path,cloud)

    def test_custom_pose_label_and_cross_machine_cloud_require_matching_content(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            points=np.array([[.01,.02,.03],[.04,.03,.02],[.06,.04,.02]])
            cloud=root/'cloud.xyz';np.savetxt(cloud,points)
            pose=Rotation.from_euler('xyz',[[165,20,-25],[140,8,30],[175,12,66]],degrees=True)
            doc=Document([Segment(points,pose.as_quat())],frame='toiletTrajectory1',cloud_path=str(cloud))
            project=root/'user-project.json';doc.save(project)
            data=json.loads(project.read_bytes())
            self.assertEqual(data['reference_cloud_sha256'],hashlib.sha256(cloud.read_bytes()).hexdigest())
            valid=load_reference_tcp_project(project,cloud)
            np.testing.assert_allclose(Rotation.from_quat(valid['quaternions'][0]).as_matrix(),pose.as_matrix())
            data['cloud_path']=r'M:\previous\machine\cloud.xyz'
            project.write_text(json.dumps(data),encoding='utf-8')
            migrated=load_reference_tcp_project(project,fallback_reference=cloud)
            self.assertEqual(migrated['reference_cloud'],str(cloud.resolve()))
            unknown=root/'other.xyz';np.savetxt(unknown,points+.2)
            with self.assertRaisesRegex(ReferenceRegistrationError,'不可用'):
                load_reference_tcp_project(project,fallback_reference=unknown)
            without_hash=dict(data);without_hash.pop('reference_cloud_sha256')
            project.write_text(json.dumps(without_hash),encoding='utf-8')
            with self.assertRaisesRegex(ReferenceRegistrationError,'不可用'):
                load_reference_tcp_project(project,fallback_reference=cloud)
            data['coordinate_frame']='current_robot_base'
            project.write_text(json.dumps(data),encoding='utf-8')
            with self.assertRaisesRegex(ReferenceRegistrationError,'不能套用'):
                load_reference_tcp_project(project,fallback_reference=cloud)

    def test_direct_pose_project_respects_reference_and_cloud_units(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);path,cloud,points=self.fixture(root,cloud_unit='mm')
            source=root/'base.npz';np.savez(source,xyz=points)
            project=path.with_name('tcp_poses.json')
            loaded=load_inputs(source,cloud,project)
            np.testing.assert_allclose(loaded['reference']['xyz'],points)
            np.testing.assert_allclose(np.concatenate(loaded['trajectory']['segments']),points)
            self.assertEqual(loaded['trajectory']['scale'],1.)
            with self.assertRaisesRegex(ReferenceRegistrationError,'单位'):
                load_inputs(source,cloud,project,reference_unit='m')
            with self.assertRaisesRegex(ReferenceRegistrationError,'参考云不同'):
                load_reference_tcp_project(project,root/'wrong.xyz')

    def test_legacy_windows_relative_path_resolves_from_project_parent(self):
        with tempfile.TemporaryDirectory() as temp:
            path,cloud,points=self.fixture(Path(temp))
            project=path.with_name('tcp_poses.json')
            payload=json.loads(project.read_bytes())
            payload['cloud_path']='..'+chr(92)+cloud.name
            payload.pop('reference_cloud_sha256')
            payload.pop('default_coverage_radius_m')
            for segment in payload['segments']:
                segment.pop('coverage_radius_m',None)
            project.write_text(json.dumps(payload),encoding='utf-8')
            loaded=load_reference_tcp_project(project)
            self.assertEqual(loaded['reference_cloud'],str(cloud.resolve()))
            np.testing.assert_array_equal(np.concatenate(loaded['segments']),points)
            np.testing.assert_array_equal(np.concatenate(loaded['coverage_radii_m']),[.025]*len(points))

    def test_explicit_legacy_relink_does_not_guess_or_overwrite_and_keeps_pose_payload(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);path,cloud,points=self.fixture(root)
            legacy=path.with_name('tcp_poses.json')
            original=json.loads(legacy.read_bytes())
            original.update(cloud_path='..'+chr(92)+'absent'+chr(92)+cloud.name,
                            metadata={'custom':{'keep':[1,2,3]}})
            original.pop('reference_cloud_sha256')
            original['segments'][0]['quaternion_xyzw'][0]=[-.4,.5,-.2,.75]
            legacy.write_text(json.dumps(original),encoding='utf-8')
            original_bytes=legacy.read_bytes()
            rebound=legacy.with_name('rebound.json')
            with self.assertRaises(UnresolvedTCPReferenceError) as unresolved:
                load_reference_tcp_project(legacy,fallback_reference=cloud)
            self.assertEqual(unresolved.exception.declared_path,original['cloud_path'])
            self.assertIsNone(unresolved.exception.expected_sha256)
            with self.assertRaisesRegex(ReferenceRegistrationError,'明确确认'):
                relink_reference_tcp_project(legacy,cloud,rebound)
            self.assertFalse(rebound.exists())
            with self.assertRaisesRegex(ReferenceRegistrationError,'不能覆盖'):
                relink_reference_tcp_project(legacy,cloud,legacy,confirm_unhashed=True)
            result=relink_reference_tcp_project(legacy,cloud,rebound,confirm_unhashed=True)
            payload=json.loads(rebound.read_bytes())
            self.assertEqual(payload,dict(original,cloud_path='../'+cloud.name,
                reference_cloud_sha256=hashlib.sha256(cloud.read_bytes()).hexdigest()))
            self.assertEqual(result['path'],str(rebound))
            self.assertEqual(result['reference_cloud'],str(cloud.resolve()))
            np.testing.assert_array_equal(np.concatenate(result['segments']),points)
            source=root/'base.npz';np.savez(source,xyz=points)
            loaded=load_inputs(source,cloud,rebound)
            np.testing.assert_allclose(loaded['trajectory']['quaternions'][0],result['quaternions'][0])
            with self.assertRaisesRegex(ReferenceRegistrationError,'不能覆盖'):
                relink_reference_tcp_project(legacy,cloud,rebound,confirm_unhashed=True)
            self.assertEqual(legacy.read_bytes(),original_bytes)

    def test_relink_requires_original_hash_when_present(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);path,cloud,points=self.fixture(root)
            project=path.with_name('tcp_poses.json')
            payload=json.loads(project.read_bytes());payload['cloud_path']='lost.xyz'
            project.write_text(json.dumps(payload),encoding='utf-8')
            with self.assertRaises(UnresolvedTCPReferenceError) as unresolved:
                load_reference_tcp_project(project)
            self.assertEqual(unresolved.exception.expected_sha256,payload['reference_cloud_sha256'])
            wrong=root/'wrong.xyz';np.savetxt(wrong,points+.1)
            output=root/'rebound.json'
            with self.assertRaisesRegex(ReferenceRegistrationError,'SHA-256不一致'):
                relink_reference_tcp_project(project,wrong,output,confirm_unhashed=True)
            self.assertFalse(output.exists())
            other=root/'identical.xyz';other.write_bytes(cloud.read_bytes())
            result=relink_reference_tcp_project(project,other,output)
            self.assertEqual(result['reference_cloud_sha256'],payload['reference_cloud_sha256'])
            self.assertEqual(load_reference_tcp_project(output)['reference_cloud'],str(other))


if __name__=='__main__':unittest.main(argv=sys.argv[:1])
