"""No CANFD precompute geometry scan; entry and live monitors remain separate."""
import copy,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from test_connected_exact import bundle,QueueSDK
from cleanbot_hardware.client import HardwareConfig,RealManClient,RobotError,load_program
from cleanbot_hardware.gui_service import GuiService
from cleanbot_hardware import continuous_execution_plan as cp
from cleanbot_hardware.continuous_joint_plan import build,evaluate
from cleanbot_hardware.canfd_stream import samples_for


class EntryBackend:
    calls=[];fail=False
    def __init__(self,*args,**kwargs):pass
    def check_state(self,q):
        self.calls.append(np.asarray(q).tolist())
        if self.fail:raise ValueError('test entry collision')


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.path,self.seed=bundle(self.root)
        self.program,self.digest=load_program(self.path)
        self.raw=self.path.read_bytes();EntryBackend.calls=[];EntryBackend.fail=False
    def tearDown(self):self.tmp.cleanup()
    def prepare(self,**kwargs):
        return cp.prepare(self.program,self.path,[100]*7,[200]*7,speed_percent=60,**kwargs)

    def test_precompute_never_calls_geometry_backend_or_sample_audit(self):
        with patch('calib.geometry_ik_audit.OfficialBackend.__init__',side_effect=AssertionError('no precompute backend')),\
            patch('cleanbot_hardware.continuous_curve_audit.audit',side_effect=AssertionError('no sample audit')):
            plan=self.prepare()
        self.assertFalse(plan['curve_geometry_checked'] or plan['curve_audit']['passed'])
        self.assertEqual(plan['curve_audit']['checked_curve_samples'],0)
        self.assertIsNone(plan['entry_curve_audit'])
        self.assertEqual(plan['computation_policy']['mode'],'recompute_every_request')
        self.assertFalse((self.path.parent/'.continuous_curve_cache').exists())
        self.assertEqual(self.raw,self.path.read_bytes())
        self.assertEqual(plan['phases'],self.program['phases'])

    def test_second_precompute_rebuilds_without_cache_io(self):
        first=self.prepare()
        with patch.object(cp,'build',wraps=cp.build) as builder:
            second=self.prepare()
        self.assertEqual(builder.call_count,1)
        self.assertNotIn('time_plan_cache',second)
        self.assertFalse((self.path.parent/'.continuous_time_cache').exists())
        self.assertEqual(first['edges'],second['edges'])
        self.assertFalse(second['curve_audit']['passed'])

    def test_new_speed_or_frequency_builds_without_geometry_cache_gate(self):
        self.prepare()
        for speed,period in ((20,.005),(60,.02),(100,.005)):
            plan=cp.prepare(self.program,self.path,[100]*7,[200]*7,
                speed_percent=speed,sample_period_s=period)
            self.assertEqual(plan['speed_percent'],speed)
            self.assertEqual(plan['period_s'],period)
            self.assertFalse(plan['curve_audit']['passed'])
            self.assertEqual(plan['phases'],self.program['phases'])

    def test_old_cache_is_neither_read_nor_modified(self):
        first=self.prepare()
        for name in ('.continuous_time_cache','.continuous_curve_cache'):
            folder=self.path.parent/name;folder.mkdir()
            (folder/'invalid.json').write_bytes(b'old invalid cache')
        before={p:p.read_bytes() for p in self.path.parent.glob('.continuous*/*')}
        original_read=Path.read_bytes
        def no_cache_read(path):
            if any(part.startswith('.continuous') for part in path.parts):
                raise AssertionError('must not read old caches')
            return original_read(path)
        with patch.object(Path,'read_bytes',no_cache_read):next_plan=self.prepare()
        self.assertEqual(before,{p:p.read_bytes() for p in before})
        self.assertFalse(next_plan['curve_audit']['passed'])
        self.assertEqual(first['edges'],next_plan['edges'])

    def test_only_actual_to_first_is_sample_checked_and_combination_matches_full_builder(self):
        seed=[x+.25 for x in self.seed]
        p=self.prepare(entry_joint_deg=seed,entry_backend_factory=EntryBackend)
        self.assertTrue(p['entry_curve_audit']['passed'])
        self.assertEqual(p['entry_curve_audit']['total_curve_edges'],1)
        self.assertEqual(p['entry_curve_audit']['sampling'],'uniform_joint_chord_float32')
        self.assertLessEqual(len(EntryBackend.calls),3)
        self.assertFalse(p['curve_audit']['passed'])
        self.assertGreater(len(EntryBackend.calls),0)
        first=np.asarray(self.program['phases'][0]['waypoints_deg'][0]);start=np.asarray(seed)
        for q in EntryBackend.calls:
            self.assertTrue(np.all(np.asarray(q)>=np.minimum(start,first)-.001))
            self.assertTrue(np.all(np.asarray(q)<=np.maximum(start,first)+.001))
        direct=build(self.program,[100]*7,[200]*7,speed_percent=60,entry_joint_deg=seed)
        self.assertEqual(p['knots'],direct['knots'])
        self.assertEqual(p['edges'],direct['edges'])
        for k in p['knots']:
            np.testing.assert_allclose(samples_for(p,None)[k['tick']],k['joint_deg'],atol=2e-5,rtol=0)
        for t in np.linspace(0,p['duration_s'],30):
            self.assertEqual(evaluate(p,float(t)),evaluate(direct,float(t)))

    def test_entry_failure_still_fails_without_labeling_internal_geometry_checked(self):
        EntryBackend.fail=True
        with self.assertRaisesRegex(RobotError,'进场曲线检查失败.*test entry collision'):
            self.prepare(entry_joint_deg=self.seed,entry_backend_factory=EntryBackend)

    def test_changed_actual_entry_rebuilds_math_and_fresh_entry_checks(self):
        self.prepare();original=cp.build;counts=[]
        def counted(program,*args,**kwargs):
            counts.append(sum(len(p['waypoints_deg']) for p in program['phases']))
            return original(program,*args,**kwargs)
        with patch.object(cp,'build',side_effect=counted):
            p=self.prepare(entry_joint_deg=self.seed,entry_backend_factory=EntryBackend)
        self.assertEqual(counts,[sum(len(row['waypoints_deg']) for row in self.program['phases']),1])
        before=len(EntryBackend.calls)
        repeated=self.prepare(entry_joint_deg=self.seed,entry_backend_factory=EntryBackend)
        self.assertGreater(len(EntryBackend.calls),before)
        self.assertEqual(repeated['entry_curve_audit']['reused_curve_edges'],0)

    def test_alternate_teach_planner_also_does_not_use_geometry_or_shape_cache(self):
        from cleanbot_hardware import continuous_curve_audit as ca
        with patch('calib.geometry_ik_audit.OfficialBackend',EntryBackend):
            first=ca.prepare(self.program,self.path,[100]*7,[200]*7)
            count=len(EntryBackend.calls)
            second=ca.prepare(self.program,self.path,[100]*7,[200]*7)
        self.assertGreater(count,0);self.assertEqual(len(EntryBackend.calls),count*2)
        self.assertEqual(first['edges'],second['edges'])
        self.assertEqual(second['curve_audit']['reused_curve_edges'],0)
        self.assertFalse(list(self.path.parent.glob('.continuous*')))
        with self.assertRaisesRegex(RobotError,'缓存已停用'):
            ca.prepare(self.program,self.path,[100]*7,[200]*7,cached_internal_only=True)

    def test_cancel_or_changed_source_still_prevents_plan_result(self):
        with self.assertRaisesRegex(RobotError,'取消'):self.prepare(cancel=lambda:True)
        changed=copy.deepcopy(self.program);changed['phases'][0]['waypoints_deg'][0][0]+=.1
        with self.assertRaisesRegex(RobotError,'原关节程序发生变化'):
            cp.prepare(changed,self.path,[100]*7,[200]*7)

    def test_canfd_gui_service_saves_without_scanning_or_moving(self):
        service=GuiService(HardwareConfig(execution_mode='canfd_stream',speed_percent=60))
        service.data_root=self.root/'data';service.import_program(self.path)
        client=RealManClient(service.config);client.arm=QueueSDK();service.client=client
        with patch('calib.geometry_ik_audit.OfficialBackend.__init__',side_effect=AssertionError('no precompute backend')),\
            patch('cleanbot_hardware.continuous_curve_audit.audit',side_effect=AssertionError('no precompute audit')):
            result=service.prepare_time_plan(continuous=True)
        plan=json.loads(Path(result['plan_path']).read_text())
        self.assertFalse(result['curve_geometry_checked'] or result['curve_audit']['passed'])
        self.assertEqual(plan['phases'],service.program['phases'])
        self.assertFalse(client.arm.moves or client.arm.calls)
        self.assertFalse(service.busy or service.config.allow_motion)

    def test_200hz_plan_after_speed60_change_keeps_C2_and_bounds(self):
        p=self.prepare()
        for left,right in zip(p['edges'][:-1],p['edges'][1:]):
            a=np.asarray(left['control_deg']);b=np.asarray(right['control_deg'])
            for order in (1,2):
                a=(6-order)*np.diff(a,axis=0)/left['duration_s']
                b=(6-order)*np.diff(b,axis=0)/right['duration_s']
                np.testing.assert_allclose(a[-1],b[0],atol=1e-8,rtol=0)
        for name,limit in p['derivative_limits'].items():
            self.assertTrue(np.all(np.asarray(p['peak_derivative_bounds'][name])<=np.asarray(limit)*(1+1e-9)))

    def test_direct_preview_at_50_hz_exports_exact_selected_scope_without_motion(self):
        root=self.root/'dense';root.mkdir()
        path,_=bundle(root,joint_step_deg=.001)
        service=GuiService(HardwareConfig(execution_mode='canfd_stream',canfd_frequency_hz=50,
            canfd_interpolate_points=False,speed_percent=60))
        service.data_root=self.root/'data';service.import_program(path);service.set_execution_phase(1)
        client=RealManClient(service.config);client.arm=QueueSDK();service.client=client
        result=service.prepare_time_plan(continuous=True)
        plan=json.loads(Path(result['plan_path']).read_text(encoding='utf-8'))
        self.assertFalse(result['interpolate_points'])
        self.assertTrue(result['direct_dynamics']['passed'])
        self.assertIsNone(plan['entry_curve_audit'])
        phase=service.program['phases'][1]
        self.assertEqual(plan['phases'],[phase])
        self.assertEqual(plan['sample_count'],len(phase['waypoints_deg']))
        np.testing.assert_array_equal(samples_for(plan,None), np.asarray(phase['waypoints_deg'],dtype=np.float32))
        self.assertFalse(client.arm.moves or client.arm.calls)


if __name__=='__main__':sys.argv=sys.argv[:1];unittest.main(verbosity=2)
