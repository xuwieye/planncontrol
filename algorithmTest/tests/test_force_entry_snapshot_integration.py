"""Real checked bundles with fake controller/edge backend; no robot access."""
import copy
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from test_connected_exact import bundle
from test_force_entry import Client
from test_runtime_entry import EntryBackend
from cleanbot_hardware import force_entry as entry,editor_program,program_snapshot
from cleanbot_hardware.client import RobotError
from cleanbot_hardware.offline_kinematics import Arm


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.path,self.seed=bundle(self.root,counts=(3,2))
        self.program=json.loads(self.path.read_bytes());self.phase=1
        self.profile_path=self.root/'profile.json'
        values=self.program['tool_tcp_mm_deg']
        self.profile=dict(tool=dict(pose=[*(v/1000 for v in values[:3]),*np.deg2rad(values[3:])]))
        self.profile_path.write_text(json.dumps(self.profile))
        self.backend=EntryBackend()
        self.actual_fk=Arm.fk
        self.target=self.program['phases'][self.phase]['waypoints_deg'][0]
        self.target_pose=self.pose(self.target,values)
        self.client=Client([self.seed[0]+.7,*self.seed[1:]],self.target_pose)
        self.client.pose=self.pose(self.client.q,values)
        self.network_patch=patch.object(socket,'create_connection',side_effect=AssertionError('No robot access'))
        self.network_patch.start()
    def tearDown(self):self.network_patch.stop();self.temp.cleanup()
    def pose(self,q,values):
        tcp=np.eye(4);tcp[:3,3]=np.asarray(values[:3])/1000
        tcp[:3,:3]=Rotation.from_euler('xyz',values[3:],degrees=True).as_matrix()
        brush=self.actual_fk(Arm(self.path.parent/'models/physical_model.urdf'),np.deg2rad(q))@tcp
        return [*brush[:3,3],*Rotation.from_matrix(brush[:3,:3]).as_euler('xyz')]
    def position(self):
        with patch.object(entry,'validate_profile',return_value=copy.deepcopy(self.profile)),\
                patch('calib.geometry_ik_audit.OfficialBackend',return_value=self.backend):
            return entry.position(self.client,self.root,self.path,self.profile_path,self.phase,
                speed_percent=9,cancel=lambda:False,confirmed=True,poll_s=.001)
    def moves(self):return [call for call in self.client.calls if call[0]=='movej']
    def dependencies(self):
        return [self.path,self.path.parent/self.program['evidence']['report'],
            self.path.parent/self.program['evidence']['geometry'],
            self.path.parent/'models/physical_model.urdf',self.path.parent/'models/model_bounds.json']
    def mutate(self,path):
        before=path.stat();path.write_bytes(path.read_bytes()+b' ')
        os.utime(path,ns=(before.st_atime_ns,before.st_mtime_ns))

    def test_two_calls_each_validate_once_and_only_add_first_fk(self):
        validate=editor_program.validate;fk=Arm.fk;count=[0]
        def counted_fk(arm,*args,**kwargs):count[0]+=1;return fk(arm,*args,**kwargs)
        with patch.object(editor_program,'validate',wraps=validate) as full,patch.object(Arm,'fk',counted_fk):
            first=self.position();second=self.position()
        self.assertEqual(full.call_count,2)
        self.assertEqual(count[0],2*(5+1))
        self.assertEqual(len(self.moves()),1) # second invocation is already at start
        self.assertEqual(self.moves()[0],('movej',self.target,9,0,0,0))
        self.assertEqual(self.backend.edges[0][1],self.target)
        for result in (first,second):
            self.assertEqual(result['full_program_validation_count'],1)
            self.assertEqual(result['selected_start_fk_count'],1)
            self.assertIsNone(result['at_contact_start'])
            np.testing.assert_allclose(result['target_brush_pose_m_rad'],self.target_pose,atol=1e-12)
        self.assertTrue(second['already_at_start'])

    def test_selected_pose_uses_original_second_phase_joint_and_rotated_tcp(self):
        validated=program_snapshot.ValidatedEditorBundle.load(self.path)
        values=[12.,-8.,373.,13.,-21.,34.]
        # Isolate the one-FK function: the real-bundle dispatch test above covers
        # source verification. This local object supplies a rotated checked TCP.
        from types import SimpleNamespace
        prepared=SimpleNamespace(program=validated.program,path=validated.path,
            report={'settings':{'tool_tcp_mm_deg':values}},verify=lambda:None)
        with patch.object(Arm,'fk',autospec=True,side_effect=self.actual_fk) as fk:
            tool,pose=entry.selected_start_pose(prepared,self.phase)
        self.assertEqual(fk.call_count,1)
        np.testing.assert_allclose(tool[:3],np.asarray(values[:3])/1000,atol=1e-12)
        np.testing.assert_allclose(pose,self.pose(self.target,values),atol=1e-12)

    def test_each_dependency_changed_during_actual_entry_is_rejected_before_move(self):
        for path in self.dependencies():
            raw=path.read_bytes()
            try:
                self.backend.on_check=lambda:self.mutate(path)
                with self.subTest(path=path.name),self.assertRaises(RobotError):self.position()
                self.assertFalse(self.moves())
            finally:path.write_bytes(raw)

    def test_each_dependency_changed_during_late_dynamics_is_rejected_before_move(self):
        for path in self.dependencies():
            raw=path.read_bytes()
            def dynamics():self.mutate(path);return self.client._keypoint_dynamics
            try:
                self.client.keypoint_dynamics=dynamics
                with self.subTest(path=path.name),self.assertRaises(RobotError):self.position()
                self.assertFalse(self.moves())
            finally:path.write_bytes(raw)

    def test_dependency_changed_during_restriction_model_creation_is_rejected(self):
        path=self.dependencies()[-1]
        with patch('cleanbot_hardware.force_stream.bound_restriction_model',
                side_effect=lambda *args:self.mutate(path)),self.assertRaises(RobotError):self.position()
        self.assertFalse(self.moves())

    def test_late_actual_feedback_drift_is_rejected_without_move(self):
        def dynamics():self.client.q[0]+=1.;return self.client._keypoint_dynamics
        self.client.keypoint_dynamics=dynamics
        with self.assertRaisesRegex(RobotError,'实际关节发生变化'):self.position()
        self.assertFalse(self.moves())

    def test_large_reported_tcp_error_still_completes_joint_positioning(self):
        from utils.transforms import matrix_to_pose, pose_to_matrix
        model_to_reported = np.eye(4)
        model_to_reported[:3,:3] = Rotation.from_euler('x', -26.62, degrees=True).as_matrix()
        model_to_reported[1,3] = .216
        self.client.target_pose = matrix_to_pose(pose_to_matrix(self.target_pose) @ model_to_reported)
        self.client.pose = matrix_to_pose(pose_to_matrix(self.client.pose) @ model_to_reported)

        moved = self.position()
        already = self.position()

        self.assertEqual(self.moves(), [('movej',self.target,9,0,0,0)])
        self.assertEqual(moved['motion_commands_sent'], 1)
        self.assertEqual(already['motion_commands_sent'], 0)
        self.assertTrue(already['already_at_start'])
        for report in (moved, already):
            self.assertTrue(report['completed'])
            self.assertFalse(report['at_contact_start'])
            self.assertFalse(report['force_control_started'])
            self.assertAlmostEqual(report['last_feedback']['tcp_position_error_mm'],216.)
            self.assertAlmostEqual(report['last_feedback']['tcp_angle_error_deg'],26.62)
        self.assertNotIn(('stop',), self.client.calls)


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
