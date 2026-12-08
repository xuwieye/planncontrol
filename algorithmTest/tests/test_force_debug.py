"""Pure diagnostic field contracts; no network, files or device APIs."""
import copy,json,math,re,sys,unittest
from datetime import datetime,timezone
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from cleanbot_hardware.force_debug import debug_fields


class Tests(unittest.TestCase):
    def fields(self,**options):
        values=dict(state=dict(joint=[1.]*7,pose=[.003,.004,0.,0.,0.,0.],
            force=dict(tool_zero_force_data=[0.,0.,4.,0.,0.,0.]),_feedback_monotonic=10.),
            joint_reference=[2.]*7,reference_pose=[0.]*6,target_force_z=5.,
            contact=dict(stage='streaming',contact_present=True,lost_for_s=.2),trajectory_index=3,
            force_control_enabled=True,now=10.025)
        values.update(options);return debug_fields(**values)

    def test_positive_signed_force_and_units(self):
        data=self.fields()
        self.assertEqual(data['target_force_z'],5.)
        self.assertEqual(data['measured_force_z'],4.)
        self.assertEqual(data['force_error_z'],1.)
        self.assertTrue(data['contact_detected'])
        self.assertEqual(data['contact_lost_duration_ms'],200.)
        self.assertAlmostEqual(data['tcp_position_error_mm'],5.)
        self.assertAlmostEqual(data['force_feedback_age_ms'],25.)
        self.assertEqual(data['trajectory_index'],3)
        self.assertEqual(data['execution_phase'],'streaming')

    def test_negative_signed_physical_force_is_not_normalized_twice(self):
        state=dict(force=dict(tool_zero_force_data=[0.,0.,-4.,0.,0.,0.]))
        data=self.fields(state=state,target_force_z=-5.)
        self.assertEqual(data['target_force_z'],-5.)
        self.assertEqual(data['measured_force_z'],-4.)
        self.assertEqual(data['force_error_z'],-1.)

    def test_timestamp_is_utc_iso8601_with_milliseconds(self):
        before=datetime.now(timezone.utc);value=self.fields()['timestamp'];after=datetime.now(timezone.utc)
        self.assertRegex(value,r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$')
        stamp=datetime.fromisoformat(value.replace('Z','+00:00'))
        self.assertLessEqual(before.timestamp()-.001,stamp.timestamp())
        self.assertLessEqual(stamp.timestamp(),after.timestamp())

    def test_missing_feedback_and_references_are_explicitly_unknown(self):
        data=self.fields(state=None,joint_reference=None,reference_pose=None,target_force_z=None,
            contact=None,trajectory_index=None,force_control_enabled=None,now=None)
        for key in ('target_force_z','measured_force_z','force_error_z','contact_lost_duration_ms',
                'tcp_position_error_mm','tcp_orientation_error_deg','force_feedback_age_ms',
                'joint_reference','joint_feedback','trajectory_index','force_control_enabled'):
            self.assertIsNone(data[key],key)
        self.assertIsNone(data['contact_detected'])
        self.assertIsNone(data['execution_phase'])
        json.dumps(data,allow_nan=False)

    def test_missing_contact_is_unknown_and_explicit_no_contact_remains_false(self):
        self.assertIsNone(self.fields(contact={})['contact_detected'])
        self.assertIsNone(self.fields(contact={'contact_present':None})['contact_detected'])
        self.assertIsNone(self.fields(contact={'contact_present':'false'})['contact_detected'])
        self.assertIs(self.fields(contact={'contact_present':False})['contact_detected'],False)
        self.assertIs(self.fields(contact={'contact_present':True})['contact_detected'],True)

    def test_orientation_error_uses_rotation_distance_across_wrap(self):
        state=dict(pose=[0.,0.,0.,0.,0.,math.radians(-179.)])
        data=self.fields(state=state,reference_pose=[0.,0.,0.,0.,0.,math.radians(179.)])
        self.assertAlmostEqual(data['tcp_orientation_error_deg'],2.)
        self.assertEqual(data['tcp_position_error_mm'],0.)

    def test_input_snapshots_are_immutable_and_copied(self):
        state=dict(joint=[1.]*7,pose=[0.]*6,force=dict(tool_zero_force_data=[0.,0.,4.,0.,0.,0.]))
        reference=[2.]*7;pose=[0.]*6;contact=dict(stage='streaming',contact_present=True,lost_for_s=.2)
        before=copy.deepcopy((state,reference,pose,contact))
        data=self.fields(state=state,joint_reference=reference,reference_pose=pose,contact=contact)
        self.assertEqual((state,reference,pose,contact),before)
        data['joint_reference'][0]=100.;data['joint_feedback'][0]=200.
        self.assertEqual(reference[0],2.);self.assertEqual(state['joint'][0],1.)

    def test_force_control_false_and_unknown_exit_are_distinct(self):
        self.assertIs(self.fields(force_control_enabled=False)['force_control_enabled'],False)
        self.assertIsNone(self.fields(force_control_enabled=None)['force_control_enabled'])
        self.assertIsNone(self.fields(force_control_enabled=0)['force_control_enabled'])
        data=self.fields(execution_phase='stopped',stop_reason='contact_lost',force_control_enabled=False)
        self.assertEqual(data['execution_phase'],'stopped')
        self.assertEqual(data['force_control_stop_reason'],'contact_lost')

    def test_invalid_vectors_or_nonfinite_values_do_not_invent_zero(self):
        state=dict(joint=[1.]*6,pose=[float('nan')]*6,
            force=dict(tool_zero_force_data=[0.,0.,float('inf'),0.,0.,0.]),_feedback_monotonic=float('nan'))
        data=self.fields(state=state,joint_reference=[True]*7,target_force_z=float('nan'),trajectory_index=True)
        for key in ('joint_feedback','joint_reference','measured_force_z','target_force_z','force_error_z',
                'tcp_position_error_mm','tcp_orientation_error_deg','force_feedback_age_ms','trajectory_index'):
            self.assertIsNone(data[key],key)
        json.dumps(data,allow_nan=False)

    def test_numpy_vectors_are_copied_to_json_serializable_lists(self):
        data=self.fields(joint_reference=np.arange(7),trajectory_index=np.int64(2))
        self.assertEqual(data['joint_reference'],[float(v) for v in range(7)])
        self.assertEqual(data['trajectory_index'],2)
        json.dumps(data,allow_nan=False)

    def test_feedback_age_clamps_future_receipt_to_zero(self):
        data=self.fields(now=9.)
        self.assertEqual(data['force_feedback_age_ms'],0.)


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
