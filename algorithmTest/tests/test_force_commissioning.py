"""Synthetic fixtures only: read-only API contract, recording and residual checks."""
import copy,ctypes as C,hashlib,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from test_editor_handoff import fixture
from cleanbot_hardware.client import RealManClient,HardwareConfig,RobotError
from cleanbot_hardware import force_commissioning as fc
from cleanbot_hardware import board_settings
from cleanbot_hardware.gui_service import GuiService


class ReadSDK:
    def __init__(self):self.calls=[];self.frame=0;self.fail=False;self.nan=False;self.missing=False
    def __getattr__(self,name):raise AssertionError('Unexpected SDK access: '+name)
    def rm_get_force_data(self):
        self.calls.append('force');data={k:[.1,.2,.3,.001,.002,.003] for k in fc.FIELDS}
        if self.nan:data['force_data'][1]=float('nan')
        if self.missing:del data['tool_zero_force_data']
        return (1 if self.fail else 0),data
    def rm_get_current_arm_state(self):
        self.calls.append('state');return 0,dict(joint=[0.]*7,pose=[0.]*6,err=[])
    def rm_get_current_tool_frame(self):
        self.calls.append('tool');return 0,dict(name='test_tool',pose=[0.]*6,payload=0.,frame=self.frame)
    def rm_get_current_work_frame(self):self.calls.append('work');return 0,dict(name='Base',pose=[0.]*6)


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.data,_,_=fixture(self.root);self.sdk=ReadSDK();self.client=RealManClient(HardwareConfig())
        self.client.arm=self.sdk;self.client.info={'arm_dof':7,'arm_model':'RXR75II','force_type':'6FB'}
    def tearDown(self):self.temp.cleanup()
    def capture(self,**kw):
        return fc.capture(self.client,self.data,duration_s=.12,frequency_hz=20,
            no_contact_confirmed=True,settings=copy.deepcopy(board_settings.DEFAULTS),**kw)
    def test_real_getters_units_and_host_timing_only(self):
        s=fc.read_sample(self.client);fc.validate_sample(s)
        self.assertEqual(self.sdk.calls,['force','state'])
        self.assertEqual(s['force']['force_data'],[.1,.2,.3,.001,.002,.003])
        self.assertIsNone(s['device_sample_timestamp']);self.assertFalse(s['sensor_and_pose_hardware_synchronized'])
    def test_ctypes_arrays_capture_and_json_without_unit_scaling(self):
        expected=[.125,-.25,.375,-.5,.625,-.75]
        for array_type in (C.c_float,C.c_double):
            with self.subTest(array_type=array_type):
                data={name:(array_type*6)(*expected) for name in fc.FIELDS}
                with patch.object(self.sdk,'rm_get_force_data',return_value=(0,data)):
                    r=self.capture()
                self.assertGreater(r['quality']['sample_count'],0)
                rows=[json.loads(line) for line in Path(r['capture_path']).read_text().splitlines()]
                sample=next(row for row in rows if row.get('event')=='sample')
                for name in fc.FIELDS:self.assertEqual(sample['force'][name],expected)
                self.assertEqual(rows[-1]['event'],'completed')
    def test_installed_sdk_struct_to_dict_preserves_arrays(self):
        try:from Robotic_Arm.rm_ctypes_wrap import rm_force_data_t
        except ImportError:self.skipTest('RealMan SDK struct unavailable')
        data=rm_force_data_t();expected=[.125,-.25,.375,-.5,.625,-.75]
        for name in fc.FIELDS:
            for i,value in enumerate(expected):getattr(data,name)[i]=value
        with patch.object(self.sdk,'rm_get_force_data',return_value=(0,data.to_dict())):
            sample=fc.read_sample(self.client)
        fc.validate_sample(sample)
        for name in fc.FIELDS:self.assertEqual(sample['force'][name],expected)
    def test_malformed_sdk_fields_remain_rejected(self):
        for value in (None,{},'123456',C.c_float*6,(C.c_float*5)(*range(5)),
                      (C.c_float*7)(*range(7)),(C.c_float*6)(float('nan'),0,0,0,0,0),
                      (C.c_int*6)(*range(6))):
            data={name:[0.]*6 for name in fc.FIELDS};data['force_data']=value
            with self.subTest(value_type=type(value).__name__),self.assertRaisesRegex(RobotError,'SDK字段类型'):
                fc.normalize_force_data(data)
        for data in (None,[],[0.]*6):
            with self.assertRaises(RobotError):fc.normalize_force_data(data)
        # Disk records must remain ordinary finite JSON vectors.
        rows=self.samples();rows[0]['force']['force_data']=(C.c_float*6)(*range(6))
        with self.assertRaises(RobotError):fc.validate_sample(rows[0])
    def test_nan_missing_disconnect_and_sdk_error_fail_without_filling_zero(self):
        for mode in ('nan','missing','fail'):
            setattr(self.sdk,mode,True)
            with self.assertRaises(RobotError):fc.read_sample(self.client)
            setattr(self.sdk,mode,False)
        self.client.arm=None
        with self.assertRaises(RobotError):fc.read_sample(self.client)
    def test_capture_is_persistent_read_only_no_acceptance_and_no_cache(self):
        r=self.capture();q=r['quality'];self.assertGreater(q['sample_count'],0)
        self.assertFalse(q['observed_thresholds_passed'] or q['stage_1_accepted'] or r['force_control_enabled'])
        packets=[json.loads(l) for l in Path(r['capture_path']).read_text().splitlines()]
        self.assertEqual(packets[-1]['event'],'completed');self.assertTrue(packets[-1]['frames_unchanged'])
        self.assertEqual(r['header']['model_sha256'],hashlib.sha256((self.data/'physical_model.urdf').read_bytes()).hexdigest())
        self.assertFalse(self.client.motion_lock.locked());self.assertTrue(set(self.sdk.calls)<={'tool','work','state','force'})
    def test_full_capture_with_enough_samples_writes_json_and_terminal(self):
        # Short smoke captures missed NumPy.bool_ once enough_samples became true.
        report=fc.summarize(self.samples(),fc.Thresholds(),frames_unchanged=True)
        json.dumps(report,allow_nan=False)
        self.assertTrue(all(type(v) is bool for v in report['checks'].values()))
        result=fc.capture(self.client,self.data,duration_s=3.2,frequency_hz=20,
            no_contact_confirmed=True,settings=copy.deepcopy(board_settings.DEFAULTS))
        disk=json.loads(Path(result['report_path']).read_text())
        self.assertTrue(disk['quality']['checks']['enough_samples'])
        self.assertTrue(disk['quality']['observed_thresholds_passed'])
        rows=[json.loads(line) for line in Path(result['capture_path']).read_text().splitlines()]
        self.assertEqual(rows[-1]['event'],'completed');self.assertTrue(rows[-1]['frames_unchanged'])
    def test_failure_is_recorded_once_without_retry(self):
        self.sdk.fail=True
        with self.assertRaisesRegex(RobotError,'质量报告'):self.capture()
        log=next((self.data/'force_commissioning').glob('*/force_capture.jsonl'))
        rows=[json.loads(l) for l in log.read_text().splitlines()]
        self.assertEqual(rows[-1]['event'],'failed');self.assertEqual(self.sdk.calls.count('force'),1)
        self.assertFalse(self.client.motion_lock.locked())
    def test_motion_lock_exclusion_cancel_and_frame_changes(self):
        self.client.motion_lock.acquire()
        with self.assertRaisesRegex(RobotError,'占用'):self.capture()
        self.client.motion_lock.release()
        r=self.capture(cancel=lambda:True);self.assertTrue(r['cancelled'])
        self.assertFalse(r['quality']['observed_thresholds_passed'])
        r=self.capture(on_sample=lambda s:setattr(self.sdk,'frame',1))
        self.assertFalse(r['quality']['checks']['frames_unchanged'])
    def samples(self,q=(0,)*7):
        s=fc.read_sample(self.client);rows=[]
        for i in range(40):
            r=copy.deepcopy(s);t=1.+i*.1
            r.update(request_monotonic_s=t,response_monotonic_s=t+.001,state_request_monotonic_s=t+.002,
                state_response_monotonic_s=t+.003,read_latency_s=.001,force_state_skew_s=.002,sequence=i+1)
            r['state']['joint']=list(q);rows.append(r)
        return rows
    def record(self,name,q=(0,)*7):
        p=self.root/(name+'.jsonl')
        header=dict(event='header',schema='cleanbot.real_force_capture.v1',source='sdk_rm_get_force_data',
            no_contact_confirmed=True,settings=copy.deepcopy(board_settings.DEFAULTS),pose_label=name,context=fc.read_context(self.client),
            model_sha256=hashlib.sha256((self.data/'physical_model.urdf').read_bytes()).hexdigest(),
            fixture='SYNTHETIC UNIT TEST ONLY; NOT FIELD EVIDENCE')
        self.write(p,[header,*[dict(event='sample',**r) for r in self.samples(q)],
            dict(event='completed',frames_unchanged=True,cancelled=False)])
        return p
    def write(self,p,rows):p.write_text('\n'.join(json.dumps(r) for r in rows),encoding='utf-8')
    def test_statistics_noise_jump_timing_and_stationarity(self):
        rows=self.samples();r=fc.summarize(rows,fc.Thresholds(),frames_unchanged=True)
        self.assertTrue(r['observed_thresholds_passed']);self.assertFalse(r['stage_1_accepted'])
        rows[10]['force']['force_data'][0]+=5;rows[10]['state']['joint'][0]=1
        r=fc.summarize(rows,fc.Thresholds(),frames_unchanged=True)
        self.assertFalse(r['checks']['raw_force_jump_within_threshold'] or r['stationary_within_0_2deg'])
        rows=self.samples();rows[10]['read_latency_s']=float('nan')
        with self.assertRaises(ValueError):fc.summarize(rows,fc.Thresholds(),frames_unchanged=True)
    def test_three_gravity_directions_and_residuals_not_calibration(self):
        paths=[self.record(str(i),q) for i,q in enumerate(([0]*7,[0,60,0,0,0,0,0],[0,-60,0,0,0,0,0]))]
        r=fc.verify_compensation(paths,fc.Thresholds(),self.data)
        self.assertTrue(r['sufficiently_distinct_gravity_orientations'])
        self.assertTrue(r['observed_validation_passed']);self.assertFalse(r['stage_2_accepted'] or r['calibration_written'])
        self.assertFalse(fc.verify_compensation(paths,fc.Thresholds(residual_force_n=.1),self.data)['observed_validation_passed'])
        for path in paths:
            rows=[json.loads(l) for l in path.read_text().splitlines()]
            for row in rows:
                if row.get('event')=='sample':row['state']['joint']=[0]*7
            self.write(path,rows)
        self.assertFalse(fc.verify_compensation(paths,fc.Thresholds(),self.data)['sufficiently_distinct_gravity_orientations'])
    def test_missing_terminal_samples_can_be_analyzed_but_never_pass(self):
        paths=[self.record(str(i),q) for i,q in enumerate(([0]*7,[0,60,0,0,0,0,0],[0,-60,0,0,0,0,0]))]
        raw={path:path.read_text() for path in paths}
        for path in paths:self.write(path,[json.loads(line) for line in path.read_text().splitlines()][:-1])
        broken={path:path.read_bytes() for path in paths}
        result=fc.verify_compensation(paths,fc.Thresholds(),self.data)
        self.assertEqual(result['incomplete_record_count'],3)
        self.assertFalse(result['all_record_quality_passed'] or result['observed_validation_passed'])
        self.assertTrue(result['residual_thresholds_passed'])
        self.assertTrue(all(p['sample_count']==40 for p in result['poses']))
        self.assertEqual(broken,{path:path.read_bytes() for path in paths})
        json.dumps(result,allow_nan=False)
    def test_complete_but_noisy_records_get_a_diagnostic_report_not_a_pass(self):
        paths=[self.record(str(i)) for i in range(3)]
        rows=[json.loads(line) for line in paths[0].read_text().splitlines()]
        rows[10]['force']['force_data'][0]+=5;self.write(paths[0],rows)
        result=fc.verify_compensation(paths,fc.Thresholds(),self.data)
        self.assertFalse(result['all_record_quality_passed'] or result['observed_validation_passed'])
    def test_record_rejects_duplicate_cancelled_model_and_bad_numeric(self):
        paths=[self.record(str(i)) for i in range(3)]
        with self.assertRaises(ValueError):fc.verify_compensation([paths[0]]*3,fc.Thresholds(),self.data)
        raw=paths[0].read_text()
        for mode in ('cancel','model','nan','contact','time'):
            rows=[json.loads(l) for l in raw.splitlines()]
            if mode=='cancel':rows[-1]['cancelled']=True
            if mode=='model':rows[0]['model_sha256']='bad'
            if mode=='contact':rows[0]['no_contact_confirmed']=False
            if mode=='nan':rows[1]['force']['force_data'][0]=float('nan')
            if mode=='time':rows[1]['read_latency_s']=.5
            self.write(paths[0],rows)
            with self.subTest(mode=mode),self.assertRaises((ValueError,RobotError)):
                fc.verify_compensation(paths,fc.Thresholds(),self.data)
    def test_service_releases_busy_and_revokes_motion_on_error(self):
        service=GuiService(HardwareConfig(allow_motion=True));service.data_root=self.data
        service.settings=copy.deepcopy(board_settings.DEFAULTS);service.client=self.client
        with patch.object(fc,'capture',side_effect=RuntimeError('test')):
            with self.assertRaises(RuntimeError):service.capture_real_force(duration_s=4,frequency_hz=10,
                pose_label='test',no_contact_confirmed=True,thresholds=fc.Thresholds())
        self.assertFalse(service.busy or service.capturing_force or service.config.allow_motion)
        service.cancel_force_capture();self.assertTrue(service.force_capture_cancel.is_set())

if __name__=='__main__':sys.argv=sys.argv[:1];unittest.main(verbosity=2)
