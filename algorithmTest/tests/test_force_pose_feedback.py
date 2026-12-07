"""Replay the controller TCP readback signature without opening a robot session."""
from pathlib import Path
import sys
from threading import RLock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'d405_handeye'))
from cleanbot_hardware import force_pose_feedback as feedback
from cleanbot_hardware.client import RobotError
from utils.transforms import matrix_to_pose, pose_to_matrix


class Tests(unittest.TestCase):
    def setUp(self):
        self.flange = pose_to_matrix([-.6, .01, .103, -np.pi, 0., -2.88])
        self.tool = pose_to_matrix([0., 0., .373, 0., 0., 0.])
        self.nominal = self.flange @ self.tool
        j8 = pose_to_matrix([0., .0962, 0., -np.pi/2, 0., 0.])
        self.model = SimpleNamespace(steps=[(j8,None,False)],fk=lambda q:self.flange)
        self.profile = {'context':{'robot_info':{'arm_model':'RXR75II','force_type':'6FB'}}}
        self.limits = {'max_offset_mm':10.,'max_tilt_deg':15.,'max_read_latency_s':.2}
        ratio = Rotation.from_euler('x',-26.6203,degrees=True).as_matrix()
        lever = np.array([0.,0.,.4692])
        transform = np.eye(4)
        transform[:3,:3] = ratio
        transform[:3,3] = ratio@lever - lever
        self.raw = matrix_to_pose(self.nominal@transform)
        self.raw[3:] = (np.trunc(np.array(self.raw[3:])*1000)/1000).tolist()
        self.state = {'pose':self.raw, 'joint':[0.]*7}
        force = np.array([.115,-1.302,-.872])
        work_force = self.nominal[:3,:3]@force
        self.sample = {'state':self.state, 'force_state_skew_s':.02,
                       'force':{'tool_zero_force_data':[*force,0.,0.,0.],
                                'work_zero_force_data':[*work_force,0.,0.,0.]}}

    def verified_transform(self,sdk_pose=None):
        if sdk_pose is None:
            sdk_pose = matrix_to_pose(self.nominal)
        with patch.object(feedback,'read_sample',return_value=self.sample), \
                patch.object(feedback,'connected_sdk_pose',return_value=sdk_pose):
            return feedback.verify_readback_transform(object(),self.profile,self.model,self.tool,
                self.state,matrix_to_pose(self.nominal),self.limits)

    def test_offset_is_converted_to_the_verified_brush_frame(self):
        self.assertGreater(feedback.pose_errors(matrix_to_pose(self.nominal),self.raw)[0],216.)
        transform, evidence = self.verified_transform()
        normalized = matrix_to_pose(pose_to_matrix(self.raw)@transform)
        mm, deg = feedback.pose_errors(matrix_to_pose(self.nominal),normalized)
        self.assertLess(mm,.4)
        self.assertLess(deg,.1)
        self.assertAlmostEqual(evidence['roll_deg'],-26.6203,places=4)
        self.assertGreater(evidence['raw_force_error_n'],.65)

    def test_shared_sdk_sampler_produces_the_required_timing_fields(self):
        force_data = dict(force_data=[0.]*6,zero_force_data=[0.]*6,**self.sample['force'])
        sdk = SimpleNamespace(rm_get_force_data=lambda:(0,force_data),
                              rm_get_current_arm_state=lambda:(0,self.state))
        client = SimpleNamespace(lock=RLock(),require=lambda:sdk)
        with patch.object(feedback,'connected_sdk_pose',return_value=matrix_to_pose(self.nominal)):
            _, evidence = feedback.verify_readback_transform(client,self.profile,self.model,self.tool,
                self.state,matrix_to_pose(self.nominal),self.limits)
        self.assertLess(evidence['model_force_error_n'],.001)

    def test_sdk_kinematics_must_agree(self):
        with self.assertRaisesRegex(RobotError,'SDK.*复核未通过'):
            self.verified_transform(sdk_pose=self.raw)

    def test_force_directions_must_independently_agree(self):
        self.sample['force']['work_zero_force_data'][1] += 1.
        with self.assertRaisesRegex(RobotError,'Base力'):
            self.verified_transform()

    def test_other_offset_does_not_get_treated_as_readback_discrepancy(self):
        self.state['pose'][0] += .03
        with self.assertRaisesRegex(RobotError,'腕部回读坐标差不符'):
            self.verified_transform()


if __name__=='__main__':
    unittest.main(argv=[sys.argv[0]], verbosity=2)
