"""Real-URDF batched FK parity, bounded chunks and performance; no device I/O."""
import copy,json,sys,time,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from cleanbot_hardware.offline_kinematics import Arm
from cleanbot_hardware.force_reference import reference_poses,CHUNK_SIZE
from cleanbot_hardware.client import RobotError

MODELS=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'models'/'rm75'
URDF=MODELS if MODELS.is_file() else MODELS/'physical_model.urdf'


def tcp_transform():
    matrix=np.eye(4);matrix[:3,3]=[.07348,-.042,.17646]
    matrix[:3,:3]=Rotation.from_euler('xyz',[37.,-28.,113.],degrees=True).as_matrix()
    return matrix


def scalar_poses(samples,model,tcp):
    poses=np.empty((len(samples),6),np.float32)
    for index,joint in enumerate(samples):
        matrix=model.fk(np.deg2rad(joint))@tcp
        poses[index,:3]=matrix[:3,3]
        poses[index,3:]=Rotation.from_matrix(matrix[:3,:3]).as_euler('xyz')
    return poses


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not URDF.is_file():raise FileNotFoundError('Provide motion_data/physical_model.urdf: '+str(URDF))
        cls.arm=Arm(URDF)
    def setUp(self):self.rng=np.random.default_rng(20261123)
    def joints(self,count):return np.rad2deg(self.rng.uniform(self.arm.limits[:,0],self.arm.limits[:,1],(count,7)))
    def assert_pose_equal(self,actual,expected):
        np.testing.assert_allclose(actual[:,:3],expected[:,:3],atol=1e-7,rtol=0)
        error=(Rotation.from_euler('xyz',actual[:,3:]).inv()*Rotation.from_euler('xyz',expected[:,3:])).magnitude()
        self.assertLess(float(np.max(error,initial=0.)),8e-7)
    def test_real_urdf_random_joint_poses_and_arbitrary_tcp_match_scalar_fk(self):
        joints=np.vstack([np.zeros((1,7)),self.joints(1027),np.rad2deg(self.arm.limits.T)])
        for tcp in (np.eye(4),tcp_transform()):
            with self.subTest(tcp=tcp.tolist()):
                result=reference_poses(joints,self.arm,tcp,lambda:False)
                self.assertEqual(result.shape,(len(joints),6));self.assertEqual(result.dtype,np.float32)
                self.assertTrue(result.flags.c_contiguous)
                self.assert_pose_equal(result,scalar_poses(joints,self.arm,tcp))
    def test_fixed_eighth_transform_and_non_axis_aligned_joint_rotations(self):
        model=copy.deepcopy(self.arm)
        fixed=np.eye(4);fixed[:3,:3]=Rotation.from_euler('xyz',[.3,-.2,.7]).as_matrix();fixed[:3,3]=[.03,-.04,.05]
        model.steps[-1]=(fixed,np.array([0.,0.,1.]),False)
        origin,_,active=model.steps[2];model.steps[2]=(origin,np.array([.3,.4,.5]),active)
        joints=self.joints(117);tcp=tcp_transform()
        self.assert_pose_equal(reference_poses(joints,model,tcp,lambda:False),scalar_poses(joints,model,tcp))
    def test_valid_arm_batch_never_calls_scalar_fk(self):
        joints=self.joints(CHUNK_SIZE+7)
        with patch.object(self.arm,'fk',side_effect=AssertionError('Scalar FK must not run on batched Arm')):
            result=reference_poses(joints,self.arm,tcp_transform(),lambda:False)
        self.assertEqual(result.shape,(len(joints),6))
    def test_scalar_fallback_keeps_fk_radians_and_tcp_semantics(self):
        calls=[]
        def fk(joint):
            calls.append(joint.copy());matrix=np.eye(4);matrix[:3,:3]=Rotation.from_rotvec(joint[:3]).as_matrix()
            matrix[:3,3]=joint[3:6]*.1;return matrix
        model=SimpleNamespace(fk=fk);joints=self.joints(71);tcp=tcp_transform()
        actual=reference_poses(joints,model,tcp,lambda:False)
        self.assertEqual(len(calls),len(joints));np.testing.assert_allclose(calls,np.deg2rad(joints))
        self.assert_pose_equal(actual,scalar_poses(joints,model,tcp))
    def test_chunk_boundaries_and_noncontiguous_inputs_preserve_order(self):
        joints=self.joints(CHUNK_SIZE*2+13);noncontiguous=joints[::-1]
        self.assertFalse(noncontiguous.flags.c_contiguous)
        actual=reference_poses(noncontiguous,self.arm,tcp_transform(),lambda:False)
        selected=[0,CHUNK_SIZE-1,CHUNK_SIZE,CHUNK_SIZE+1,len(joints)-1]
        self.assert_pose_equal(actual[selected],scalar_poses(noncontiguous[selected],self.arm,tcp_transform()))
    def test_cancel_before_and_between_chunks(self):
        joints=self.joints(CHUNK_SIZE*2+3)
        with self.assertRaisesRegex(RobotError,'已取消'):reference_poses(joints,self.arm,np.eye(4),lambda:True)
        calls=[]
        def cancel():calls.append(True);return len(calls)>=3
        with self.assertRaisesRegex(RobotError,'已取消'):reference_poses(joints,self.arm,np.eye(4),cancel)
        self.assertEqual(len(calls),3)
    def test_scalar_fallback_can_cancel_without_processing_all_points(self):
        calls=[]
        model=SimpleNamespace(fk=lambda q:calls.append(q.copy()) or np.eye(4))
        checks=[]
        def cancel():checks.append(True);return len(checks)>=3
        with self.assertRaisesRegex(RobotError,'已取消'):reference_poses(np.zeros((200,7)),model,np.eye(4),cancel)
        self.assertEqual(len(calls),64)
    def test_invalid_samples_tcp_models_and_fk_results_are_rejected(self):
        invalid_samples=([],np.zeros((0,7)),np.zeros(7),np.zeros((2,6)),np.full((2,7),np.nan),
            np.full((2,7),np.inf),np.ones((2,7),bool),np.ones((2,7),complex),[['x']*7])
        for samples in invalid_samples:
            with self.subTest(samples=repr(samples)),self.assertRaises((ValueError,TypeError)):
                reference_poses(samples,self.arm,np.eye(4),lambda:False)
        for tcp in (np.zeros((3,3)),np.full((4,4),np.nan),np.diag([2.,1.,1.,1.]),np.zeros((4,4))):
            with self.subTest(tcp=tcp.tolist()),self.assertRaises(ValueError):
                reference_poses(np.zeros((2,7)),self.arm,tcp,lambda:False)
        for steps in ([],self.arm.steps[:-1],[(np.eye(4),[0,0,1],True)]*8):
            with self.subTest(steps=len(steps)),self.assertRaises(ValueError):
                reference_poses(np.zeros((2,7)),SimpleNamespace(steps=steps,fk=lambda q:np.eye(4)),np.eye(4),None)
        with self.assertRaises(ValueError):reference_poses(np.zeros((2,7)),object(),np.eye(4),None)
        with self.assertRaises(ValueError):reference_poses(np.zeros((2,7)),self.arm,np.eye(4),True)
        with self.assertRaises(ValueError):
            reference_poses(np.zeros((2,7)),SimpleNamespace(fk=lambda q:np.zeros((4,4))),np.eye(4),None)
    def test_high_sample_count_benchmark_and_spot_parity(self):
        joints=self.joints(120_000).astype(np.float32);tcp=tcp_transform()
        start=time.perf_counter();actual=reference_poses(joints,self.arm,tcp,lambda:False);batch_s=time.perf_counter()-start
        subset=joints[:1024];start=time.perf_counter();expected=scalar_poses(subset,self.arm,tcp);scalar_s=time.perf_counter()-start
        self.assert_pose_equal(actual[:len(subset)],expected)
        self.assert_pose_equal(actual[-11:],scalar_poses(joints[-11:],self.arm,tcp))
        self.assertEqual(actual.nbytes,120_000*6*4)
        # Broad relative bound avoids assuming the current host's CPU speed.
        projected=scalar_s*len(joints)/len(subset)
        self.assertLess(batch_s,projected)
        print(json.dumps(dict(force_reference_samples=len(joints),batch_seconds=batch_s,
            scalar_subset_seconds=scalar_s,scalar_subset_count=len(subset),
            projected_scalar_seconds=projected,projected_speedup=projected/max(batch_s,1e-9),
            maximum_chunk_samples=CHUNK_SIZE,controller_connections=0,motion_commands_sent=0)),flush=True)


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
