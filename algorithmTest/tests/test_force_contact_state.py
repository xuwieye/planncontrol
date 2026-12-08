"""Deterministic contact lifecycle regression tests; no SDK or device calls."""
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]

from cleanbot_hardware.force_contact import ContactTracker,failure_message
from cleanbot_hardware.force_stream import DEFAULT_LIMITS,validate_limits
from cleanbot_hardware.force_wiping import WipingSettings


class Tests(unittest.TestCase):
    def make_tracker(self,**overrides):
        self.limits={**DEFAULT_LIMITS,**overrides}
        return ContactTracker(WipingSettings(),self.limits)

    def update(self,tracker,now,force,*,started=True,origin=0.):
        return tracker.update(now,force,started=started,origin=origin)

    def verify(self,tracker):
        self.update(tracker,0.,5.)
        snapshot=self.update(tracker,self.limits['contact_settle_s']+.01,5.)
        self.assertTrue(snapshot['contact_verified'])
        self.assertTrue(tracker.verified)
        self.assertEqual(snapshot['stage'],'streaming')
        self.assertIsNone(snapshot['failure_code'])
        return snapshot

    def test_prestart_force_does_not_count_as_contact_history_or_stability(self):
        tracker=self.make_tracker()
        self.update(tracker,10.,5.,started=False,origin=None)
        snapshot=self.update(tracker,20.,5.,started=False,origin=None)
        self.assertEqual(snapshot['stage'],'prestart')
        self.assertTrue(snapshot['contact_present'])
        self.assertTrue(snapshot['in_force'])
        self.assertFalse(snapshot['contact_ever_detected'])
        self.assertFalse(snapshot['contact_verified'])
        self.assertFalse(tracker.verified)
        self.assertEqual(snapshot['stable_for_s'],0.)
        self.assertEqual(snapshot['lost_for_s'],0.)
        self.assertEqual(snapshot['activation_elapsed_s'],0.)
        self.assertIsNone(snapshot['failure_code'])
        snapshot=self.update(tracker,21.,5.,origin=21.)
        self.assertFalse(snapshot['contact_verified'])
        self.assertEqual(snapshot['stable_for_s'],0.)

    def test_prestart_threshold_spike_does_not_arm_lost_contact_timer(self):
        tracker=self.make_tracker(contact_timeout_s=3.,lost_contact_s=1.)
        self.update(tracker,0.,1.2,started=False,origin=None)
        self.update(tracker,.2,-.7,origin=.2)
        snapshot=self.update(tracker,1.5,-.7,origin=.2)
        self.assertFalse(snapshot['contact_present'])
        self.assertFalse(snapshot['contact_ever_detected'])
        self.assertFalse(snapshot['contact_verified'])
        self.assertEqual(snapshot['lost_for_s'],0.)
        self.assertEqual(snapshot['stage'],'establishing_contact')
        self.assertIsNone(snapshot['failure_code'])

    def test_started_single_threshold_spike_is_not_stable_contact(self):
        tracker=self.make_tracker(contact_timeout_s=3.,lost_contact_s=1.)
        spike=self.update(tracker,0.,1.2)
        self.assertTrue(spike['contact_present'])
        self.assertTrue(spike['contact_ever_detected'])
        self.update(tracker,.1,.2)
        snapshot=self.update(tracker,1.3,.2)
        self.assertFalse(snapshot['contact_present'])
        self.assertTrue(snapshot['contact_ever_detected'])
        self.assertFalse(snapshot['contact_verified'])
        self.assertEqual(snapshot['lost_for_s'],0.)
        self.assertIsNone(snapshot['failure_code'])
        timeout=self.update(tracker,3.1,.2)
        self.assertEqual(timeout['failure_code'],'contact_not_established')

    def test_force_must_remain_in_target_band_for_full_settle_time(self):
        tracker=self.make_tracker(contact_settle_s=1.)
        self.update(tracker,0.,4.5)
        snapshot=self.update(tracker,.99,5.2)
        self.assertFalse(snapshot['contact_verified'])
        snapshot=self.update(tracker,1.01,5.7)
        self.assertTrue(snapshot['contact_verified'])
        self.assertGreaterEqual(snapshot['stable_for_s'],1.)
        self.assertEqual(snapshot['stage'],'streaming')

    def test_stability_interruption_restarts_timer(self):
        tracker=self.make_tracker(contact_settle_s=1.)
        self.update(tracker,0.,5.)
        self.update(tracker,.8,5.)
        interrupted=self.update(tracker,.9,3.)
        self.assertEqual(interrupted['stable_for_s'],0.)
        self.update(tracker,1.,5.)
        self.assertFalse(self.update(tracker,1.9,5.)['contact_verified'])
        self.assertTrue(self.update(tracker,2.01,5.)['contact_verified'])

    def test_establishment_timeout_remains_active_after_threshold_detection(self):
        tracker=self.make_tracker(contact_timeout_s=3.,contact_settle_s=1.)
        self.update(tracker,0.,2.)
        snapshot=self.update(tracker,3.01,2.)
        self.assertTrue(snapshot['contact_present'])
        self.assertTrue(snapshot['contact_ever_detected'])
        self.assertFalse(snapshot['contact_verified'])
        self.assertEqual(snapshot['failure_code'],'contact_not_established')
        self.assertEqual(snapshot['stage'],'establishing_contact')

    def test_first_stable_observation_after_establishment_deadline_never_verifies(self):
        tracker=self.make_tracker(contact_timeout_s=1.,contact_settle_s=1.)
        self.update(tracker,0.,5.)
        self.assertFalse(self.update(tracker,.99,5.)['contact_verified'])
        snapshot=self.update(tracker,1.01,5.)
        self.assertGreaterEqual(snapshot['stable_for_s'],1.)
        self.assertEqual(snapshot['failure_code'],'contact_not_established')
        self.assertEqual(snapshot['stage'],'establishing_contact')
        self.assertFalse(snapshot['contact_verified'])
        self.assertFalse(tracker.verified)
        later=self.update(tracker,2.,5.)
        self.assertEqual(later['failure_code'],'contact_not_established')
        self.assertFalse(tracker.verified)

    def test_wide_force_tolerance_below_contact_threshold_never_accumulates_stability(self):
        tracker=self.make_tracker(contact_tolerance_n=5.,contact_threshold_n=1.,contact_timeout_s=3.)
        self.update(tracker,0.,.5)
        snapshot=self.update(tracker,1.1,.5)
        self.assertTrue(snapshot['in_force'])
        self.assertFalse(snapshot['contact_present'])
        self.assertFalse(snapshot['contact_ever_detected'])
        self.assertEqual(snapshot['stable_for_s'],0.)
        self.assertFalse(snapshot['contact_verified'])
        self.assertFalse(tracker.verified)
        self.assertIsNone(snapshot['failure_code'])
        timeout=self.update(tracker,3.1,.5)
        self.assertEqual(timeout['failure_code'],'contact_not_established')
        self.assertEqual(timeout['stable_for_s'],0.)
        self.assertFalse(tracker.verified)

    def test_verified_contact_lost_for_configured_time_stops(self):
        tracker=self.make_tracker(lost_contact_s=1.,force_error_timeout_s=2.)
        self.verify(tracker)
        first=self.update(tracker,1.1,.1)
        self.assertEqual(first['lost_for_s'],0.)
        self.assertFalse(first['contact_present'])
        self.assertTrue(first['contact_verified'])
        self.assertTrue(first['contact_ever_detected'])
        self.assertIsNone(self.update(tracker,2.09,.1)['failure_code'])
        failed=self.update(tracker,2.11,.1)
        self.assertEqual(failed['failure_code'],'contact_lost')
        self.assertGreater(failed['lost_for_s'],1.)
        self.assertTrue(tracker.verified)

    def test_short_contact_loss_recovery_resets_loss_timer(self):
        tracker=self.make_tracker(lost_contact_s=1.,force_error_timeout_s=3.)
        self.verify(tracker)
        self.update(tracker,1.1,.1)
        recovered=self.update(tracker,1.7,5.)
        self.assertEqual(recovered['lost_for_s'],0.)
        self.assertEqual(recovered['force_error_for_s'],0.)
        self.assertTrue(recovered['contact_present'])
        self.assertIsNone(recovered['failure_code'])
        self.update(tracker,1.8,.2)
        snapshot=self.update(tracker,2.7,.2)
        self.assertLess(snapshot['lost_for_s'],1.)
        self.assertIsNone(snapshot['failure_code'])

    def test_force_error_timeout_applies_after_stable_contact(self):
        tracker=self.make_tracker(force_error_timeout_s=2.)
        self.verify(tracker)
        self.update(tracker,1.1,2.)
        self.assertIsNone(self.update(tracker,3.09,2.)['failure_code'])
        failed=self.update(tracker,3.11,2.)
        self.assertTrue(failed['contact_present'])
        self.assertEqual(failed['lost_for_s'],0.)
        self.assertEqual(failed['failure_code'],'force_error')
        self.assertGreater(failed['force_error_for_s'],2.)

    def test_force_error_timer_is_not_armed_while_establishing(self):
        tracker=self.make_tracker(contact_timeout_s=5.,force_error_timeout_s=1.)
        self.update(tracker,0.,2.)
        snapshot=self.update(tracker,2.,2.)
        self.assertEqual(snapshot['stage'],'establishing_contact')
        self.assertEqual(snapshot['force_error_for_s'],0.)
        self.assertFalse(snapshot['contact_verified'])
        self.assertIsNone(snapshot['failure_code'])

    def test_zero_time_origin_is_valid_for_settling_and_elapsed(self):
        tracker=self.make_tracker(contact_settle_s=.2)
        self.update(tracker,0.,5.)
        snapshot=self.update(tracker,.21,5.)
        self.assertTrue(snapshot['contact_verified'])
        self.assertAlmostEqual(snapshot['stable_for_s'],.21)
        self.assertAlmostEqual(snapshot['activation_elapsed_s'],.21)

    def test_measured_input_is_already_sign_normalized(self):
        self.limits=dict(DEFAULT_LIMITS)
        settings=WipingSettings(tool_z_sign=-1)
        tracker=ContactTracker(settings,self.limits)
        # A raw tool Fz of -5 N is normalized once by the caller.
        raw_tool_z=-5.
        normalized=raw_tool_z*settings.tool_z_sign
        self.update(tracker,0.,normalized)
        snapshot=self.update(tracker,1.01,normalized)
        self.assertTrue(snapshot['contact_verified'])
        self.assertAlmostEqual(snapshot['signed_force_error_n'],0.)

    def test_timeout_diagnostic_explains_measured_target_and_stage(self):
        tracker=self.make_tracker(contact_timeout_s=3.)
        self.update(tracker,0.,-.7)
        failed=self.update(tracker,3.1,-.7)
        message=failure_message(failed,self.limits)
        self.assertIsInstance(message,str)
        self.assertIn('单点恒力',message)
        self.assertIn('5',message)
        self.assertIn('-0.7',message)
        self.assertIn('3',message)
        self.assertFalse(failed['contact_verified'])

    def test_loss_and_force_error_diagnostics_use_distinct_causes(self):
        tracker=self.make_tracker(lost_contact_s=.5,force_error_timeout_s=2.)
        self.verify(tracker)
        self.update(tracker,1.1,.2)
        lost=self.update(tracker,1.7,.2)
        self.assertIn('持续失去接触',failure_message(lost,self.limits))
        tracker=self.make_tracker(force_error_timeout_s=.5)
        self.verify(tracker)
        self.update(tracker,1.1,2.)
        deviation=self.update(tracker,1.7,2.)
        self.assertIn('恒力偏差',failure_message(deviation,self.limits))

    def test_range_validation_requires_complete_finite_ordered_pair(self):
        settings=WipingSettings()
        self.assertIsNone(validate_limits({},settings)['contact_min_force_n'])
        good=validate_limits({'contact_min_force_n':1.,'contact_max_force_n':10.},settings)
        self.assertEqual(good['contact_max_force_n'],10.)
        for lower,upper in ((1,None),(None,10),(True,10),(1,True),(float('nan'),10),
                (1,float('inf')),(0,10),(5,10),(1,5),(10,1),(1,16)):
            with self.subTest(lower=lower,upper=upper),self.assertRaises(ValueError):
                validate_limits({'contact_min_force_n':lower,'contact_max_force_n':upper},settings)

    def test_range_does_not_apply_inactive_legacy_contact_threshold_relationship(self):
        settings=WipingSettings(target_force_n=.5)
        limits=validate_limits({'contact_min_force_n':.1,'contact_max_force_n':1.},settings)
        self.assertEqual(limits['contact_threshold_n'],1.)
        tracker=ContactTracker(settings,limits)
        self.assertTrue(tracker.update(0.,.2,started=True,origin=0.)['contact_present'])
        with self.assertRaises(ValueError):validate_limits({},settings)

    def test_range_establishes_contact_without_claiming_target_stability(self):
        tracker=self.make_tracker(contact_min_force_n=1.,contact_max_force_n=10.,contact_settle_s=.2,
            force_error_timeout_s=.1)
        self.update(tracker,0.,2.)
        snapshot=self.update(tracker,.21,2.)
        self.assertTrue(snapshot['contact_verified']);self.assertTrue(snapshot['contact_force_in_range'])
        self.assertFalse(snapshot['in_force']);self.assertFalse(snapshot['target_force_verified'])
        self.assertEqual(snapshot['contact_acceptance_policy'],'contact_force_range')
        snapshot=self.update(tracker,4.,2.)
        self.assertIsNone(snapshot['failure_code']);self.assertFalse(snapshot['target_force_verified'])
        self.update(tracker,4.1,5.)
        snapshot=self.update(tracker,4.31,5.)
        self.assertTrue(snapshot['target_force_verified']);self.assertGreaterEqual(snapshot['target_force_stable_for_s'],.2)
        self.assertFalse(self.update(tracker,4.32,2.)['target_force_verified'])

    def test_range_prestart_history_is_empty_and_high_force_fails_immediately(self):
        tracker=self.make_tracker(contact_min_force_n=1.,contact_max_force_n=10.,contact_settle_s=.2)
        self.update(tracker,1.,5.,started=False,origin=None)
        snapshot=self.update(tracker,3.,5.,started=False,origin=None)
        self.assertFalse(snapshot['contact_verified']);self.assertFalse(snapshot['contact_ever_detected'])
        self.assertFalse(snapshot['target_force_verified']);self.assertEqual(snapshot['target_force_stable_for_s'],0.)
        self.assertFalse(self.update(tracker,4.,2.,origin=4.)['contact_verified'])
        failed=self.update(tracker,4.01,10.01,started=False,origin=None)
        self.assertEqual(failed['failure_code'],'contact_force_high');self.assertEqual(failed['stage'],'prestart')
        self.assertIn('允许上限10N',failure_message(failed,self.limits))

    def test_range_establishing_below_lower_limit_waits_for_contact_timeout(self):
        tracker=self.make_tracker(contact_min_force_n=1.,contact_max_force_n=10.,contact_settle_s=.2,
            contact_timeout_s=3.,lost_contact_s=.1)
        self.update(tracker,0.,.9)
        snapshot=self.update(tracker,2.,.9)
        self.assertIsNone(snapshot['failure_code']);self.assertEqual(snapshot['lost_for_s'],0.)
        snapshot=self.update(tracker,3.01,.9)
        self.assertEqual(snapshot['failure_code'],'contact_not_established')
        self.assertIn('区间接触',failure_message(snapshot,self.limits))

    def test_range_boundaries_included_and_pulses_restart_settle(self):
        tracker=self.make_tracker(contact_min_force_n=1.,contact_max_force_n=10.,contact_settle_s=.2)
        self.update(tracker,0.,1.)
        self.assertTrue(self.update(tracker,.1,10.)['contact_force_in_range'])
        snapshot=self.update(tracker,.11,.99)
        self.assertEqual(snapshot['stable_for_s'],0.)
        self.update(tracker,.2,1.)
        self.assertFalse(self.update(tracker,.39,10.)['contact_verified'])
        self.assertTrue(self.update(tracker,.41,10.)['contact_verified'])

    def test_range_verified_low_force_loses_contact_and_high_force_takes_priority(self):
        tracker=self.make_tracker(contact_min_force_n=1.,contact_max_force_n=10.,contact_settle_s=.2,
            lost_contact_s=.2,force_error_timeout_s=.01)
        self.update(tracker,0.,2.);self.update(tracker,.21,2.)
        self.update(tracker,.3,.5)
        self.assertIsNone(self.update(tracker,.49,.5)['failure_code'])
        self.assertEqual(self.update(tracker,.51,.5)['failure_code'],'contact_lost')
        self.assertEqual(self.update(tracker,.52,10.01)['failure_code'],'contact_force_high')

    def test_explicit_none_range_keeps_legacy_target_band_behavior(self):
        tracker=self.make_tracker(contact_min_force_n=None,contact_max_force_n=None,contact_timeout_s=.5)
        self.update(tracker,0.,2.)
        snapshot=self.update(tracker,.51,2.)
        self.assertEqual(snapshot['failure_code'],'contact_not_established')
        self.assertEqual(snapshot['contact_acceptance_policy'],'target_force_band')
        self.assertIsNone(snapshot['contact_force_in_range'])


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
