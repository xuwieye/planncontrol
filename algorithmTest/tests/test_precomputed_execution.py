"""Execution reuses proved curves, checks entry only, never scans missing curves."""
import copy,json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from cleanbot_hardware import continuous_curve_audit as ca
from cleanbot_hardware.continuous_curve_cache import CurveCache
from cleanbot_hardware.continuous_joint_plan import build
from cleanbot_hardware import continuous_curve_preset as presets
from cleanbot_hardware.client import RobotError

class Backend:
    def __init__(self):self.calls=0
    def check_state(self,q):self.calls+=1

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.program={'phases':[{'name':'p','waypoints_deg':[[float(i)]*7 for i in (0,1,2,3,2)]}]}
        self.ctx=b'bound-source-model-tool-restrictions-implementation'
        ca._PASSED_EDGES.clear()
    def tearDown(self):self.tmp.cleanup()
    def audit(self,p,**kw):
        backend=Backend();cache=CurveCache(self.root,self.ctx)
        result=ca.audit(p,backend,cache_context=self.ctx,persistent_cache=cache,**kw)
        return result,backend
    def test_missing_internal_cache_fails_before_entry_or_full_scan(self):
        p=build(self.program,[30]*7,[100]*7,entry_joint_deg=[-.5]*7)
        b=Backend()
        with self.assertRaisesRegex(RobotError,'预计算.*未下发|尚未预计算'):
            ca.audit(p,b,cache_context=self.ctx,persistent_cache=CurveCache(self.root,self.ctx),cached_after_edge=1)
        self.assertEqual(b.calls,0)
    def test_prepare_internal_without_entry_then_only_fresh_entry_is_checked(self):
        for period in (.005,.02):
            offline=build(self.program,[30]*7,[100]*7,speed_percent=30,sample_period_s=period)
            self.audit(offline);ca._PASSED_EDGES.clear()
            runtime=build(self.program,[30]*7,[100]*7,speed_percent=30,sample_period_s=period,
                entry_joint_deg=[-.5 if period==.005 else -.6]*7)
            self.assertEqual([e['control_deg'] for e in runtime['edges'][1:]],
                [e['control_deg'] for e in offline['edges']])
            result,b=self.audit(runtime,cached_after_edge=1)
            self.assertTrue(result['passed']);self.assertGreater(b.calls,0)
            self.assertEqual(result['newly_checked_curve_edges'],1)
            self.assertEqual(result['persistent_cached_edges'],4)
            ca._PASSED_EDGES.clear();result,b=self.audit(runtime,cached_after_edge=1)
            self.assertEqual(b.calls,0);self.assertEqual(result['persistent_cached_edges'],5)
    def test_modified_curve_or_context_cannot_reuse_previous_proof(self):
        p=build(self.program,[30]*7,[100]*7);self.audit(p);ca._PASSED_EDGES.clear()
        changed=copy.deepcopy(p);changed['edges'][2]['control_deg'][2][0]+=.01
        for plan,ctx in ((changed,self.ctx),(p,self.ctx+b'new-tool')):
            b=Backend()
            with self.assertRaises(RobotError):
                ca.audit(plan,b,cache_context=ctx,persistent_cache=CurveCache(self.root,ctx),cached_after_edge=0)
            self.assertEqual(b.calls,0)
    def test_corrupt_signed_cache_cannot_approve_execution(self):
        p=build(self.program,[30]*7,[100]*7);self.audit(p);ca._PASSED_EDGES.clear()
        cache=CurveCache(self.root,self.ctx);row=json.loads(cache.path.read_text());row['passed_curve_sha256']=[]
        cache.path.write_text(json.dumps(row))
        with self.assertRaises(RobotError):self.audit(p,cached_after_edge=0)
    def test_shape_hint_does_not_grant_geometry_approval(self):
        key=presets.profile_key(self.ctx,[30]*7,[100]*7,30,6000,.02)
        self.assertIsNone(presets.save(self.root,key,[0.]*5))
        scales=presets.read(self.root,key,5);self.assertEqual(scales,[0.]*5)
        p=build(self.program,[30]*7,[100]*7,speed_percent=30,sample_period_s=.02,tangent_scale=scales)
        with self.assertRaises(RobotError):self.audit(p,cached_after_edge=0)
        self.audit(p);ca._PASSED_EDGES.clear()
        self.assertTrue(self.audit(p,cached_after_edge=0)[0]['passed'])
        self.assertIsNone(presets.read(self.root,key,6))
        changed=presets.profile_key(self.ctx,[30]*7,[100]*7,40,6000,.02)
        self.assertIsNone(presets.read(self.root,changed,5))
    def test_original_targets_and_derivative_limits_remain_with_shape_hint(self):
        scales=[0,0,1,0,0]
        p=build(self.program,[30]*7,[100]*7,speed_percent=30,sample_period_s=.02,tangent_scale=scales)
        self.assertEqual(p['phases'],self.program['phases'])
        for k,v in p['derivative_limits'].items():
            self.assertTrue(np.all(np.asarray(p['peak_derivative_bounds'][k])<=np.asarray(v)*(1+1e-9)))
    def test_cancel_interrupts_cache_lookup_with_no_model_calls(self):
        p=build(self.program,[30]*7,[100]*7);b=Backend()
        with self.assertRaisesRegex(RobotError,'取消'):
            ca.audit(p,b,cancel=lambda:True,cache_context=self.ctx,cached_after_edge=0)
        self.assertEqual(b.calls,0)

if __name__=='__main__':unittest.main(verbosity=2,argv=sys.argv[:1])
