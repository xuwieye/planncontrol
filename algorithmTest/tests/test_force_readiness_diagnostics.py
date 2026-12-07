"""Readiness thresholds and diagnostics use synthetic getter-only samples.

No controller is accessed. The constant compensated bias is intentionally kept
separate from raw sensor noise so a failure cannot be called a capture error.
"""
import json,math,sys,unittest,uuid
from dataclasses import asdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
import test_force_profile_guidance as existing_fixture
from cleanbot_hardware import force_calibration as api,force_commissioning as fc
from cleanbot_hardware.client import RobotError


class Tests(unittest.TestCase):
    # Reuse the established fake controller and patch, without inheriting its
    # unrelated GUI/execution tests or performing a real four-second capture.
    setUp=existing_fixture.Tests.setUp
    tearDown=existing_fixture.Tests.tearDown
    build=existing_fixture.Tests.build

    def capture(self,client,root,**kw):
        self.assertEqual(kw['duration_s'],4.)
        self.assertEqual(kw['frequency_hz'],10)
        self.assertTrue(kw['no_contact_confirmed'])
        self.captured_thresholds=kw['thresholds']
        folder=self.root/'captures'/uuid.uuid4().hex;folder.mkdir(parents=True)
        context=fc.read_context(client);rows=[]
        for i in range(40):
            row=fc.read_sample(client);t=i*.1+1
            row.update(request_monotonic_s=t,response_monotonic_s=t+.001,read_latency_s=.001,
                state_request_monotonic_s=t+.002,state_response_monotonic_s=t+.003,force_state_skew_s=.002)
            row['force']['force_data'][2]=(-1 if i%2 else 1)*getattr(self,'raw_z_std',0.)
            row['force']['tool_zero_force_data']=list(getattr(self,'compensated_wrench',
                [0,0,self.force,0,0,self.torque]))
            rows.append(row)
            if kw.get('on_sample'):kw['on_sample'](row)
        capture=folder/'force_capture.jsonl'
        capture.write_text('\n'.join(json.dumps(dict(event='sample',**r)) for r in rows),encoding='utf-8')
        result=dict(capture_path=str(capture),report_path=str(folder/'quality_report.json'),
            header={'context':context},quality=fc.summarize(rows,kw['thresholds'],frames_unchanged=True),cancelled=False)
        api.write(result['report_path'],result)
        return result

    def readiness(self):
        paths=list((self.root/'force_configuration').glob('*_controller_readiness.json'))
        self.assertEqual(len(paths),1)
        return json.loads(paths[0].read_text(encoding='utf-8'))

    def assert_no_profile(self):
        self.assertFalse(list((self.root/'force_configuration').glob('*_profile.json')))
        self.assertTrue(all(call.startswith('get_') for call in self.client.calls))

    def test_caller_thresholds_reach_capture_and_are_recorded(self):
        self.raw_z_std=.219
        self.compensated_wrench=[-.5671,-1.55975,-1.43805,0,0,0]
        thresholds=fc.Thresholds(noise_force_n=.25,residual_force_n=3.)
        profile=self.build(thresholds=thresholds)
        self.assertEqual(self.captured_thresholds,thresholds)
        report=self.readiness()
        self.assertEqual(report['thresholds'],asdict(thresholds))
        self.assertEqual(report['thresholds_source'],'caller_diagnostic_values')
        self.assertEqual(report['failed_quality_checks'],[])
        self.assertTrue(report['capture_completed'])
        self.assertTrue(report['observed_readiness_passed'])
        self.assertTrue(Path(profile['report_path']).is_file())
        self.assertFalse(report['controller_parameters_written'])
        self.assertFalse(report['software_wrench_compensation_applied'])

    def test_invalid_diagnostic_thresholds_fail_before_any_getter(self):
        for value in (0.,-1.,float('nan'),float('inf')):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.build(thresholds=fc.Thresholds(noise_force_n=value))
                self.assertEqual(self.client.calls,[])
                self.assertFalse((self.root/'force_configuration').exists())

    def test_completed_noisy_capture_identifies_axis_value_and_limit(self):
        self.raw_z_std=.219
        with self.assertRaises(RobotError) as caught:self.build()
        text=str(caught.exception)
        for expected in ('Z','0.219','0.2','raw_force_noise_within_threshold'):
            self.assertIn(expected,text)
        self.assertNotIn('采集不完整',text)
        report=self.readiness()
        self.assertTrue(report['capture_completed'])
        self.assertEqual(report['sample_count'],40)
        self.assertAlmostEqual(report['duration_s'],3.9)
        self.assertEqual(report['failed_quality_checks'],['raw_force_noise_within_threshold'])
        self.assertFalse(report['observed_readiness_passed'])
        self.assert_no_profile()

    def test_quiet_constant_residual_is_reported_as_bias_not_missing_capture(self):
        self.compensated_wrench=[-.5671,-1.55975,-1.43805,0,0,0]
        expected_norm=math.sqrt(sum(x*x for x in self.compensated_wrench[:3]))
        with self.assertRaisesRegex(RobotError,'剩余合力') as caught:self.build()
        self.assertNotIn('采集不完整',str(caught.exception))
        self.assertNotIn('raw_force_noise_within_threshold',str(caught.exception))
        report=self.readiness()
        self.assertTrue(report['capture_completed'])
        self.assertEqual(report['failed_quality_checks'],[])
        for observed,expected in zip(report['tool_wrench_mean_n_nm'],self.compensated_wrench):
            self.assertAlmostEqual(observed,expected)
        self.assertLess(max(report['tool_wrench_std_n_nm']),1e-12)
        self.assertAlmostEqual(report['mean_force_norm_n'],expected_norm)
        self.assertAlmostEqual(report['maximum_force_norm_n'],expected_norm)
        self.assert_no_profile()

    def test_combined_failures_keep_independent_quality_and_residual_evidence(self):
        self.raw_z_std=.219
        self.compensated_wrench=[-.5671,-1.55975,-1.43805,0,0,0]
        with self.assertRaises(RobotError) as caught:self.build()
        self.assertIn('raw_force_noise_within_threshold',str(caught.exception))
        self.assertIn('剩余合力',str(caught.exception))
        report=self.readiness()
        self.assertTrue(report['capture_completed'])
        self.assertEqual(report['failed_quality_checks'],['raw_force_noise_within_threshold'])
        self.assertGreater(report['mean_force_norm_n'],report['residual_force_limit_n'])
        self.assert_no_profile()

    def test_omitted_thresholds_keep_defaults_and_record_their_source(self):
        self.build()
        report=self.readiness()
        self.assertEqual(report['thresholds'],asdict(fc.Thresholds()))
        self.assertEqual(report['thresholds_source'],'software_diagnostic_defaults')
        self.assertEqual(report['residual_force_limit_n'],1.)
        self.assertTrue(report['capture_completed'])
        self.assertEqual(report['failed_quality_checks'],[])


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
