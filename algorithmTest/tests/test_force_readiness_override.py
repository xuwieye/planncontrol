"""Explicit diagnostic exceptions preserve measured failures and bound evidence.

Only synthetic getter-only controllers are used. These tests never start force
control, write calibration data, zero a sensor or access a real controller.
"""
import json,os,sys,threading,unittest
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
import test_force_readiness_diagnostics as fixture
from cleanbot_hardware import force_calibration as api,force_execution as execution
from cleanbot_hardware.client import RobotError
from cleanbot_hardware.force_commissioning import Thresholds
from cleanbot_hardware.force_wiping import WipingSettings


class Tests(unittest.TestCase):
    setUp=fixture.Tests.setUp
    tearDown=fixture.Tests.tearDown
    build=fixture.Tests.build
    readiness=fixture.Tests.readiness
    assert_no_profile=fixture.Tests.assert_no_profile

    def capture(self,client,root,**kw):
        if getattr(self,'communication_error',False):
            raise RobotError('simulated get_force timeout')
        result=fixture.Tests.capture(self,client,root,**kw)
        if getattr(self,'hard_quality_check',None):
            result['quality']['checks'][self.hard_quality_check]=False
            result['quality']['observed_thresholds_passed']=False
            api.write(result['report_path'],result)
        if getattr(self,'omit_quality_check',None):
            result['quality']['checks'].pop(self.omit_quality_check)
            api.write(result['report_path'],result)
        if getattr(self,'change_context',False):client.tool['payload']=.8
        return result

    def noisy_bias(self):
        self.raw_z_std=.219
        self.compensated_wrench=[-.5671,-1.55975,-1.43805,0,0,0]

    def rewrite_readiness(self,profile,change):
        ready_path=Path(profile['compensation_report'])
        ready=json.loads(ready_path.read_text(encoding='utf-8'))
        change(ready)
        api.write(ready_path,ready)
        profile['compensation_report_sha256']=api.sha(ready_path)
        api.write(profile['report_path'],profile)
        return ready

    def test_default_still_requires_observed_thresholds(self):
        self.noisy_bias()
        with self.assertRaisesRegex(RobotError,'剩余合力'):self.build()
        report=self.readiness()
        self.assertFalse(report['observed_readiness_passed'])
        self.assertFalse(report['diagnostic_thresholds_skipped_by_operator'])
        self.assertEqual(report['skipped_failed_checks'],[])
        self.assertIn('residual_force_within_threshold',report['blocking_failed_checks'])
        self.assert_no_profile()

    def test_explicit_skip_preserves_failure_and_imports_bound_profile(self):
        self.noisy_bias()
        profile=self.build(skip_diagnostic_thresholds=True)
        ready=self.readiness()
        codes={'raw_force_noise_within_threshold','residual_force_within_threshold'}
        for value in (profile,ready):
            self.assertTrue(value['diagnostic_thresholds_skipped_by_operator'])
            self.assertEqual(set(value['skipped_failed_checks']),codes)
            self.assertEqual(value['blocking_failed_checks'],[])
        self.assertFalse(profile['single_pose_readiness_passed'])
        self.assertFalse(profile['software_residual_validation_passed'])
        self.assertFalse(ready['observed_readiness_passed'])
        self.assertEqual(set(ready['failed_check_codes']),codes)
        self.assertEqual(len(ready['failed_checks']),2)
        self.assertGreater(ready['maximum_force_norm_n'],2.)
        self.assertTrue(Path(ready['capture_path']).is_file())
        self.assertFalse(ready['controller_parameters_written'])
        self.assertFalse(ready['software_wrench_compensation_applied'])
        self.assertEqual(ready['motion_commands_sent'],0)
        loaded=execution.load_profile_file(profile['report_path'])
        validated=execution.validate_profile(self.client,profile['report_path'])
        for value in (loaded,validated):
            self.assertEqual(value['tool'],profile['tool'])
            self.assertTrue(value['diagnostic_thresholds_skipped_by_operator'])
            self.assertFalse(value['single_pose_readiness_passed'])
        self.assertTrue(all(call.startswith('get_') for call in self.client.calls))

    def test_skip_does_not_accept_motion_timing_or_incomplete_quality(self):
        for key in ('stationary_within_0_2deg','enough_samples','gaps_within_threshold',
                    'read_latency_within_threshold','host_timestamps_monotonic','no_read_errors'):
            with self.subTest(check=key):
                self.hard_quality_check=key
                with self.assertRaises(RobotError):self.build(skip_diagnostic_thresholds=True)
                self.assert_no_profile()

    def test_skip_does_not_accept_large_force_jumps(self):
        self.raw_z_std=1.1  # Alternating samples differ by2.2N, beyond the2N jump limit.
        with self.assertRaisesRegex(RobotError,'raw_force_jump_within_threshold'):
            self.build(skip_diagnostic_thresholds=True)
        self.assert_no_profile()

    def test_skip_does_not_accept_context_change(self):
        self.change_context=True
        with self.assertRaisesRegex(RobotError,'活动工具'):
            self.build(skip_diagnostic_thresholds=True)
        self.assert_no_profile()

    def test_skip_does_not_accept_failed_communication(self):
        self.communication_error=True
        with self.assertRaisesRegex(RobotError,'timeout'):
            self.build(skip_diagnostic_thresholds=True)
        self.assert_no_profile()

    def test_skip_cannot_accept_missing_required_acquisition_check(self):
        self.noisy_bias();self.omit_quality_check='stationary_within_0_2deg'
        with self.assertRaises(RobotError):self.build(skip_diagnostic_thresholds=True)
        report=self.readiness()
        self.assertIn('invalid_quality_checks',report['blocking_failed_checks'])
        self.assert_no_profile()

    def test_rehashed_quality_with_missing_required_check_is_rejected(self):
        self.noisy_bias();profile=self.build(skip_diagnostic_thresholds=True)
        ready=json.loads(Path(profile['compensation_report']).read_text(encoding='utf-8'))
        quality_path=Path(ready['quality_report'])
        observed=json.loads(quality_path.read_text(encoding='utf-8'))
        observed['quality']['checks'].pop('stationary_within_0_2deg')
        api.write(quality_path,observed)
        self.rewrite_readiness(profile,lambda report:report.update(quality_report_sha256=api.sha(quality_path)))
        # All file hashes now match. Rejection must come from the missing
        # acquisition evidence rather than the earlier byte-integrity guard.
        with self.assertRaises(RobotError) as caught:
            execution.validate_profile(self.client,profile['report_path'])
        self.assertNotIn('原始数据已变化',str(caught.exception))

    def test_legacy_passed_profile_without_override_fields_remains_valid(self):
        profile=self.build()
        for key in ('diagnostic_thresholds_skipped_by_operator','skipped_failed_checks','blocking_failed_checks'):
            profile.pop(key,None)
        api.write(profile['report_path'],profile)
        self.assertTrue(execution.validate_profile(self.client,profile['report_path'])['single_pose_readiness_passed'])

    def test_profile_exception_needs_matching_readiness_exception(self):
        self.noisy_bias();profile=self.build(skip_diagnostic_thresholds=True)
        self.rewrite_readiness(profile,lambda ready:ready.pop('diagnostic_thresholds_skipped_by_operator'))
        with self.assertRaises(RobotError):execution.validate_profile(self.client,profile['report_path'])

    def test_even_rehashed_matching_unknown_exception_is_rejected(self):
        self.noisy_bias();profile=self.build(skip_diagnostic_thresholds=True)
        profile['skipped_failed_checks'].append('stationary_within_0_2deg')
        def alter(ready):ready['skipped_failed_checks']=list(profile['skipped_failed_checks'])
        self.rewrite_readiness(profile,alter)
        with self.assertRaises(RobotError):execution.validate_profile(self.client,profile['report_path'])

    def test_exception_cannot_relabel_failed_measurement_as_pass(self):
        self.noisy_bias();profile=self.build(skip_diagnostic_thresholds=True)
        profile['single_pose_readiness_passed']=True
        api.write(profile['report_path'],profile)
        with self.assertRaises(RobotError):execution.validate_profile(self.client,profile['report_path'])

    def test_gui_choice_defaults_off_and_is_forwarded_to_profile(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PyQt5 import QtWidgets
        from ui.panels.force_calibration_panel import ForceCalibrationPanel
        application=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        errors=[]
        def submit(name,operation,callback=None,**kwargs):
            try:
                result=operation()
                if callback:callback(result)
                return result
            except Exception as error:errors.append(str(error))
        target=QtWidgets.QLineEdit();settings=dict(tool_tcp_mm_deg=[0,0,176.46,0,0,0])
        content=SimpleNamespace(current_settings=WipingSettings,status=QtWidgets.QLabel(),
            visual=SimpleNamespace(real_panel=SimpleNamespace(thresholds=Thresholds)))
        service=SimpleNamespace(data_root=self.root,settings=settings,program=None,
            require=lambda:self.client,force_cancel=threading.Event())
        owner=SimpleNamespace(service=service,content=content,
            window=SimpleNamespace(submit=submit,real_force_sample=SimpleNamespace(emit=lambda row:None)),
            host=SimpleNamespace(controller_owned=False,_robot_pending=False,
                trajectory_panel=SimpleNamespace(compact=SimpleNamespace(force_profile=target))))
        panel=ForceCalibrationPanel(owner)
        self.assertFalse(panel.skip_diagnostic_thresholds.isChecked())
        panel.external_confirm.setChecked(True);panel.sign_confirmed.setChecked(True)
        panel.quick_no_contact.setChecked(True);panel.skip_diagnostic_thresholds.setChecked(True)
        self.noisy_bias();panel.quick_profile.click();application.processEvents()
        self.assertEqual(errors,[])
        self.assertTrue(target.text().endswith('_profile.json'))
        profile=execution.load_profile_file(target.text())
        self.assertTrue(profile['diagnostic_thresholds_skipped_by_operator'])
        self.assertFalse(profile['single_pose_readiness_passed'])
        panel.close();panel.deleteLater();application.processEvents()


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
