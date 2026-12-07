"""No SDK/device: exact-curve persistence, invalidation, corruption, cancellation."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'d405_handeye'))
from cleanbot_hardware import continuous_curve_audit as ca
from cleanbot_hardware.continuous_curve_cache import CurveCache,context,canonical
from cleanbot_hardware.continuous_joint_plan import build


class Backend:
    def __init__(self,reject=False):self.calls=0;self.reject=reject
    def check_state(self,q):
        self.calls+=1
        if self.reject:raise ValueError('curve rejection')


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.program={'phases':[{'name':'path','waypoints_deg':[[float(i)]*7 for i in range(5)]}]}
        self.plan=build(self.program,[20]*7,[100]*7,entry_joint_deg=[-.1]*7)
        self.ctx=b'current-source-model-settings-SDK-checker';ca._PASSED_EDGES.clear()
    def tearDown(self):self.tmp.cleanup()
    def run_audit(self,plan=None,ctx=None,backend=None,**kw):
        ctx=ctx or self.ctx;cache=CurveCache(self.root,ctx);backend=backend or Backend()
        return ca.audit(plan or self.plan,backend,cache_context=ctx,persistent_cache=cache,**kw),backend,cache
    def test_reopen_cache_reuses_all_curves_with_no_state_checks(self):
        first,b,_=self.run_audit();self.assertTrue(b.calls>0 and first['passed'])
        ca._PASSED_EDGES.clear()
        second,b,_=self.run_audit();self.assertTrue(second['passed']);self.assertEqual(b.calls,0)
        self.assertEqual(second['persistent_cached_edges'],5);self.assertEqual(second['checked_curve_samples'],0)
    def test_another_process_reads_same_cache(self):
        _,_,cache=self.run_audit()
        code="import sys;sys.path.insert(0,sys.argv[1]);from cleanbot_hardware.continuous_curve_cache import CurveCache;c=CurveCache(sys.argv[2],bytes.fromhex(sys.argv[3]));assert len(c.keys)==5;print('cross-process cache PASS')"
        p=subprocess.run([sys.executable,'-c',code,str(ROOT/'d405_handeye'),str(self.root),self.ctx.hex()],capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)
    def test_actual_start_changed_rechecks_entry_only(self):
        self.run_audit();ca._PASSED_EDGES.clear()
        plan=build(self.program,[20]*7,[100]*7,entry_joint_deg=[-.2]*7)
        result,b,_=self.run_audit(plan);self.assertTrue(result['passed'] and b.calls>0)
        self.assertEqual(result['persistent_cached_edges'],4);self.assertEqual(result['newly_checked_curve_edges'],1)
    def test_source_model_tool_restrictions_or_checker_change_invalidates(self):
        self.run_audit();ca._PASSED_EDGES.clear()
        for change in ['source','model','tool','restrictions','SDK','checker']:
            result,b,_=self.run_audit(ctx=self.ctx+change.encode())
            self.assertTrue(result['passed'] and b.calls>0);self.assertEqual(result['persistent_cached_edges'],0)
    def test_modified_controls_are_checked_even_with_same_context(self):
        self.run_audit();ca._PASSED_EDGES.clear();plan=copy.deepcopy(self.plan)
        plan['edges'][2]['control_deg'][2][0]+=.01
        result,b,_=self.run_audit(plan);self.assertEqual(result['persistent_cached_edges'],4)
        self.assertGreater(b.calls,0)
    def test_time_change_with_changed_controls_does_not_reuse_old_geometry(self):
        self.run_audit();ca._PASSED_EDGES.clear()
        plan=build(self.program,[20]*7,[100]*7,speed_percent=30,entry_joint_deg=[-.1]*7)
        result,b,_=self.run_audit(plan)
        old={canonical(x['control_deg']) for x in self.plan['edges']}
        expected=sum(canonical(x['control_deg']) in old for x in plan['edges'])
        self.assertEqual(result['persistent_cached_edges'],expected)
    def test_corrupt_file_cannot_approve_any_curve(self):
        _,_,cache=self.run_audit();ca._PASSED_EDGES.clear()
        row=json.loads(cache.path.read_text());row['passed_curve_sha256'].append('f'*64)
        cache.path.write_text(json.dumps(row))
        result,b,new=self.run_audit();self.assertTrue(b.calls>0 and result['passed'])
        self.assertIn('摘要',result['cache_error'])
    def test_missing_key_cannot_reuse_signed_file(self):
        self.run_audit();ca._PASSED_EDGES.clear();(self.root/'key.bin').unlink()
        result,b,_=self.run_audit();self.assertTrue(b.calls>0);self.assertEqual(result['persistent_cached_edges'],0)
    def test_failed_curve_never_saved_as_passed(self):
        result,b,cache=self.run_audit(backend=Backend(reject=True))
        self.assertFalse(result['passed']);self.assertEqual(len(cache.keys),0)
        ca._PASSED_EDGES.clear();result,b,_=self.run_audit();self.assertGreater(b.calls,0)
    def test_cancellation_saves_completed_edges_but_does_not_return_pass(self):
        backend=Backend()
        result,_,_=self.run_audit(backend=backend,cancel=lambda:backend.calls>50)
        self.assertFalse(result['passed']);self.assertIn('取消',result['reason'])
        cached=CurveCache(self.root,self.ctx);self.assertGreater(len(cached.keys),0)
        self.assertLess(len(cached.keys),5)
    def test_progress_explains_reuse_and_new_work(self):
        self.run_audit();ca._PASSED_EDGES.clear();events=[]
        self.run_audit(progress=events.append)
        self.assertEqual(events[-1]['reused_edges'],5);self.assertEqual(events[-1]['checked_curve_samples'],0)
    def test_context_stable_and_scope_complete(self):
        a=context('source',{'tcp':1},{'ground':True},{'urdf':'abc'},'backend',{'checker':'x'})
        b=context('source',{'tcp':1},{'ground':True},{'urdf':'abc'},'backend',{'checker':'x'})
        self.assertEqual(a,b)
        self.assertNotEqual(a,context('source',{'tcp':2},{'ground':True},{'urdf':'abc'},'backend',{'checker':'x'}))


if __name__=='__main__':sys.argv=sys.argv[:1];unittest.main(verbosity=2)
