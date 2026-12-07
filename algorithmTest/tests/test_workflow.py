"""Offline regression for coordinate, persistence, schema and connection boundaries."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'d405_handeye'))
import numpy as np
from scipy.spatial.transform import Rotation
from calib import reference_registration as r
from calib import trajectory_document as td
from calib.registration_document import save_registration,load_registration
from trajectory_editor.core import Document,Segment
from cleanbot_hardware.shared_connection import SharedConnectionClient
from cleanbot_hardware.client import HardwareConfig,RobotError,load_program


def generated(yaw=0,enabled=False):
    settings=r.TrajectorySettings.from_params({'tcp_pose':[0,0,373,0,0,0],
        'base_position_enabled':enabled,'base_position_xyyaw_mm_deg':[-625,300,yaw]})
    points=np.array([[.1,.2,.03],[.12,.21,.03],[.14,.22,.03]])
    result=r.build_flange_trajectory([points],points,np.eye(4),settings=settings)
    return result,td.from_result(result,{'T_base_from_reference':np.eye(4)})


class WorkflowTests(unittest.TestCase):
    def test_lightweight_parameters_match_export_without_mutation(self):
        _,doc=generated(-90,True);before=copy.deepcopy(doc.metadata)
        parameters=td.flange_parameters(doc);payload=td.flange_payload(doc)
        self.assertEqual(parameters['tcp_pose'],payload['settings']['tcp_pose'])
        self.assertEqual(parameters['T_capture_base_from_current_base'],
                         payload['base_position_compensation']['T_capture_base_from_current_base'])
        self.assertEqual(doc.metadata,before)
        self.assertTrue(payload['coordinate_trace']['points'],'full saved trace must remain complete')

    def test_lightweight_parameters_preserve_rigid_chain_checks(self):
        _,doc=generated(-90,True)
        doc.metadata['geometry_template']['base_position_compensation']['T_current_base_from_reference'][0][3]+=1
        with self.assertRaisesRegex(ValueError,'矩阵不等于'):td.flange_parameters(doc)

    def test_lightweight_parameters_reject_missing_tcp_and_wrong_role(self):
        _,doc=generated();doc.metadata['geometry_template']['settings'].pop('tcp_pose')
        with self.assertRaisesRegex(ValueError,'TCP'):td.flange_parameters(doc)
        with self.assertRaises(ValueError):td.flange_parameters(Document(frame='current_robot_base'))

    def test_tcp_applied_once(self):
        result,doc=generated()
        payload=td.flange_payload(doc)
        for row in payload['segments'][0]['poses']:
            self.assertAlmostEqual(row['pose_m_rad'][2],.403)
            self.assertAlmostEqual(row['T_base_from_tool'][2][3],.03)

    def test_base_compensation_inverse_not_world_height(self):
        result,doc=generated(-90,True)
        old=np.array([.1,.2,.03,1])
        moved=r.pose_mm_deg_to_matrix([-625,300,0,0,0,-90])
        desired=np.linalg.inv(moved)@old
        actual=np.asarray(td.flange_payload(doc)['segments'][0]['poses'][0]['T_base_from_tool'])[:3,3]
        np.testing.assert_allclose(actual,desired[:3],atol=1e-9)
        self.assertAlmostEqual(actual[2],.03) # no spurious 900mm world offset

    def test_trace_distinguishes_entered_and_applied_base_compensation(self):
        _,uncompensated=generated(-90,False)
        off=td.flange_payload(uncompensated)['coordinate_trace']
        self.assertIn('补偿关闭',off['steps'][0])
        self.assertIn('X +0 mm，Y +0 mm，Yaw +0°',off['steps'][0])
        np.testing.assert_array_equal(off['matrices']['T_captureBase_from_currentBase'],np.eye(4))
        _,compensated=generated(-90,True)
        on=td.flange_payload(compensated)['coordinate_trace']
        self.assertIn('X -625 mm，Y +300 mm，Yaw -90°',on['steps'][0])

    def test_edited_pose_roundtrip(self):
        _,doc=generated()
        doc.segments[0].xyz[1]+=[.001,.002,.003]
        doc.segments[0].quat[1]=Rotation.from_euler('xyz',[170,12,28],degrees=True).as_quat()
        other=td.from_flange_payload(td.flange_payload(doc))
        np.testing.assert_allclose(other.segments[0].xyz,doc.segments[0].xyz)
        np.testing.assert_allclose(Rotation.from_quat(other.segments[0].quat).as_matrix(),
                                   Rotation.from_quat(doc.segments[0].quat).as_matrix())

    def test_matrix_pose_mismatch_rejected(self):
        _,doc=generated();p=td.flange_payload(doc);p['segments'][0]['poses'][0]['pose_m_rad'][0]+=1
        with self.assertRaises(ValueError):td.from_flange_payload(p)

    def test_file_roles_and_approval(self):
        _,doc=generated()
        self.assertEqual(td.classify(td.flange_payload(doc)),'flange_geometry')
        self.assertEqual(td.classify(doc.payload()),'flange_project')
        self.assertFalse(td.flange_payload(doc)['execution_ready'])
        with tempfile.TemporaryDirectory() as t:
            path=td.save_geometry(doc,Path(t)/'g.json')
            with self.assertRaisesRegex(RobotError,'approved hardware'):load_program(path)

    def test_flange_project_roundtrip_and_backup(self):
        _,doc=generated()
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'project.json';doc.save(path);doc.save(path)
            self.assertEqual(len(list(Path(t).glob('project.json.*.bak'))),1)
            other=Document.load(path)
            self.assertEqual(other.pose_role,'zero_tool_flange')
            self.assertIn('geometry_template',other.metadata)
            np.testing.assert_allclose(td.flange_payload(other)['segments'][0]['poses'][0]['T_base_from_flange'],
                                       td.flange_payload(doc)['segments'][0]['poses'][0]['T_base_from_flange'])

    def test_geometry_backup(self):
        _,doc=generated()
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'g.json';td.save_geometry(doc,path);old=path.read_bytes()
            doc.segments[0].xyz[0,0]+=.01;td.save_geometry(doc,path)
            self.assertEqual(next(Path(t).glob('g.json.*.bak')).read_bytes(),old)

    def test_role_not_renamed_tcp(self):
        with self.assertRaises(ValueError):td.flange_payload(Document(frame='current_robot_base'))

    def test_legacy_import_requires_explicit_frame(self):
        _,doc=generated();p=td.flange_payload(doc)
        for key in ('schema','base_frame','target_frame','tcp_compensation_applied'):p.pop(key,None)
        self.assertEqual(td.classify(p),'legacy_flange_geometry')
        with self.assertRaises(ValueError):td.import_legacy(p,'guess')
        converted=td.import_legacy(p,'capture_robot_base')
        self.assertEqual(converted.frame,'capture_robot_base')
        self.assertTrue(converted.metadata['legacy_import'])

    def test_capture_geometry_transform_once(self):
        _,doc=generated();doc.frame='capture_robot_base'
        settings=r.TrajectorySettings.from_params({'base_position_enabled':True,
            'base_position_xyyaw_mm_deg':[-625,300,-90]})
        result=td.capture_to_current(doc,settings)
        transform=np.linalg.inv(r.pose_mm_deg_to_matrix([-625,300,0,0,0,-90]))
        first=np.asarray(td.flange_payload(doc)['segments'][0]['poses'][0]['T_base_from_flange'])
        actual=np.asarray(td.flange_payload(result)['segments'][0]['poses'][0]['T_base_from_flange'])
        np.testing.assert_allclose(actual,transform@first,atol=1e-9)
        with self.assertRaises(ValueError):td.capture_to_current(result,settings)

    def test_edited_tcp_orientation_and_compensation(self):
        points=np.array([[.1,.2,.03],[.12,.21,.03]])
        qs=Rotation.from_euler('xyz',[[180,0,10],[175,2,15]],degrees=True).as_quat()
        s=r.TrajectorySettings.from_params({'orientation_mode':'edited_tcp','tcp_pose':[0,0,373,0,0,0]})
        result=r.build_flange_trajectory([points],points,np.eye(4),settings=s,reference_quaternions=[qs])
        np.testing.assert_allclose(result['tool_matrices'][:,:3,3],points,atol=1e-9)
        np.testing.assert_allclose(result['tool_matrices'][:,:3,:3],Rotation.from_quat(qs).as_matrix(),atol=1e-9)

    def test_original_tcp_z_survives_registration_base_and_rotated_tcp(self):
        points=np.array([[.1,.2,.03],[.12,.21,.03],[.14,.22,.03]])
        original=Rotation.from_euler('xyz',[[165,21,-78],[159,13,35],[150,16,60]],degrees=True).as_matrix()
        q=[Rotation.from_matrix(original).as_quat()]
        m=r.pose_mm_deg_to_matrix([240,-130,60,12,23,-31])
        d=r.pose_mm_deg_to_matrix([-30,80,0,0,0,76])
        k=r.pose_mm_deg_to_matrix([13,8,373,-11,7,24])
        settings=r.TrajectorySettings.from_params({'orientation_mode':'original_tcp_z',
            'base_position_enabled':True,'base_position_xyyaw_mm_deg':[-30,80,76],
            'tcp_pose':[13,8,373,-11,7,24]})
        result=r.build_flange_trajectory([points],points,m,settings=settings,reference_quaternions=q)
        expected=np.linalg.inv(d)@m
        np.testing.assert_allclose(result['tool_matrices'][:,:3,2],original[:,:,2]@expected[:3,:3].T,atol=1e-12)
        np.testing.assert_allclose(result['tool_matrices'][:,:3,3],r.transform_points(points,expected),atol=1e-12)
        np.testing.assert_allclose(result['flange_matrices']@k,result['tool_matrices'],atol=1e-12)
        actual_x=result['tool_matrices'][:,:3,0]@expected[:3,:3]
        tangent=points[1]-points[0]
        projected=tangent-(original[:,:,2]@tangent)[:,None]*original[:,:,2]
        projected/=np.linalg.norm(projected,axis=1)[:,None]
        np.testing.assert_allclose(np.abs(np.einsum('ij,ij->i',projected,actual_x)),np.ones(3),atol=1e-12)
        self.assertFalse(np.allclose(result['tool_matrices'][0,:3,:3],expected[:3,:3]@original[0]))
        self.assertFalse(np.allclose(result['flange_matrices'][:,:3,2],result['tool_matrices'][:,:3,2]))
        saved=td.flange_payload(td.from_result(result,{'T_base_from_reference':m}))
        self.assertEqual(saved['settings']['orientation_mode'],'original_tcp_z')
        np.testing.assert_allclose(saved['segments'][0]['poses'][1]['T_base_from_tool'],
            result['tool_matrices'][1],atol=1e-12)

    def test_original_tcp_z_rejects_missing_pose_and_interpolates_inserted_nodes(self):
        points=np.array([[0.,0.,0.],[.02,0.,0.]])
        source=Rotation.from_euler('x',[[10.],[30.]],degrees=True)
        settings=r.TrajectorySettings.from_params({'orientation_mode':'original_tcp_z','resample_mm':10})
        with self.assertRaisesRegex(r.ReferenceRegistrationError,'缺少逐点原始姿态'):
            r.build_flange_trajectory([points],points,np.eye(4),settings=settings)
        result=r.build_flange_trajectory([points],points,np.eye(4),settings=settings,
            reference_quaternions=[source.as_quat()])
        expect=Rotation.from_euler('x',[[10.],[20.],[30.]],degrees=True).as_matrix()[:,:,2]
        np.testing.assert_allclose(result['tool_matrices'][:,:3,2],expect,atol=1e-12)
        np.testing.assert_allclose(result['tool_matrices'][:,0,3],[0.,.01,.02],atol=1e-12)

    def test_registration_capture_only(self):
        with tempfile.TemporaryDirectory() as t:
            data={'source':{'path':str(Path(t)/'s.npz')},'reference':{'path':str(Path(t)/'r.xyz'),'xyz':np.zeros((3,3))}}
            result={'T_base_from_reference':np.eye(4),'metrics':{}}
            path=Path(t)/'registration.json';save_registration(path,data,result)
            loaded=load_registration(path,data)
            np.testing.assert_allclose(loaded['T_base_from_reference'],np.eye(4))
            data['source']['path']=str(Path(t)/'different.npz')
            with self.assertRaises(ValueError):load_registration(path,data)

    def test_registration_wrong_inverse(self):
        with tempfile.TemporaryDirectory() as t:
            data={'source':{'path':'/source'},'reference':{'path':'/ref','xyz':np.zeros((3,3))}}
            path=Path(t)/'r.json';save_registration(path,data,{'T_base_from_reference':np.eye(4)})
            p=td.read_json(path);p['T_reference_from_base'][0][3]=1;path.write_text(json.dumps(p))
            with self.assertRaises(ValueError):load_registration(path,data)

    def test_borrow_does_not_create_or_delete(self):
        class SDK:
            def rm_create_robot_arm(self,*_):raise AssertionError('no second connection')
            def rm_delete_robot_arm(self):raise AssertionError('must not close shared handle')
        class Owner:
            connected=True;address='192.168.200.1:8080';_lock=threading.RLock();_arm=SDK()
        owner=Owner();cfg=HardwareConfig();client=SharedConnectionClient(cfg,owner,
            {'arm_dof':7,'arm_model':'RXR75II','force_type':'6FB'})
        client.connect();self.assertIs(client.require(),owner._arm);self.assertIs(client.lock,owner._lock)
        client.disconnect();self.assertTrue(owner.connected)

    def test_stale_shared_handle_rejected(self):
        class Owner:
            connected=True;address='192.168.200.1:8080';_lock=threading.RLock();_arm=object()
        owner=Owner();client=SharedConnectionClient(HardwareConfig(),owner,
            {'arm_dof':7,'arm_model':'RXR75II','force_type':'6FB'})
        client.connect();owner._arm=object()
        with self.assertRaises(RobotError):client.require()

    def test_wrong_shared_identity_rejected(self):
        class Owner:
            connected=True;address='192.168.200.1:8080';_lock=threading.RLock();_arm=object()
        with self.assertRaises(RobotError):SharedConnectionClient(HardwareConfig(),Owner(),
            {'arm_dof':6,'arm_model':'RM65','force_type':'6FB'}).connect()


if __name__=='__main__':unittest.main(verbosity=2)
