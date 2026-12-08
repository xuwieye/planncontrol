"""Bounded IK target search with synthetic SDK: no hardware/network dependencies."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from calib import ik_constraints as b
from calib import trajectory_document as td
from test_workflow import generated

class Backend:
    low=np.full(7,-10000.);high=np.full(7,10000.)
    def __init__(self,accept=lambda t:True,point=lambda t:True,edge=lambda a,b:True):
        self.accept=accept;self.point=point;self.edge=edge;self.calls=[];self.targets={};self.edges=[]
    def solve(self,seed,target):
        self.calls.append((seed.copy(),target.copy()))
        if not self.accept(target):return 1,[]
        q=np.zeros(7);q[0]=len(self.calls);self.targets[q[0]]=target.copy();return 0,q
    def fk(self,q):return self.targets[q[0]].copy()
    def check_state(self,q):
        if not self.point(self.targets[q[0]]):raise ValueError('synthetic collision')
    def check_edge(self,a,z):
        self.edges.append((a.copy(),z.copy()))
        if not self.edge(a,z):raise ValueError('synthetic edge collision')

def fixture():
    _,doc=generated();spec,_=b.spec_for(doc)
    return doc,td.flange_payload(doc),spec

class Tests(unittest.TestCase):
    def test_step_overrides_require_canonical_segment_incoming_edges(self):
        self.assertEqual(b.validate_step_overrides({'1:1':21.25},[3,2]),{'1:1':21.25})
        for invalid in ({'0:0':21.},{'01:1':21.},{'1:2':21.},{'0:1':True},
                        {'0:1':0.},{'0:1':float('inf')},None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                b.validate_step_overrides(invalid,[3,2])

    def test_unlimited_search_passes_past_old_64_and_reports_maximum(self):
        _,p,s=fixture();limits=copy.deepcopy(b.ZERO)
        limits['xyz_min_mm']=[-1]*3;limits['xyz_max_mm']=[1]*3
        limits['rpy_min_deg']=[-5]*3;limits['rpy_max_deg']=[5]*3;s['default']=limits
        backend=Backend(accept=lambda t:len(backend.calls)>70)
        report=b.solve_points(p,[0]*7,backend,s,budget=None,multiple_seeds=False)
        self.assertEqual(report['rows'][0]['ik_calls'],71)
        self.assertTrue(report['geometric_checks_passed'])
        self.assertEqual(report['search_mode'],'all_sampled_candidates')
        self.assertEqual(report['ik_call_statistics'],{'total':73,'max_per_point':71,
            'max_successful_point':71,'max_locations':[{'segment':0,'index':0}],'processed_points':3})
        self.assertTrue(all(r['search_budget'] is None and r['search_stop_reason']=='passed_path' for r in report['rows']))

    def test_unlimited_exhausts_finite_candidates_then_continues_every_point(self):
        _,p,s=fixture();limits=copy.deepcopy(b.ZERO)
        limits['rpy_min_deg'][2]=-180;limits['rpy_max_deg'][2]=180;s['default']=limits
        backend=Backend(accept=lambda t:False);progress=[]
        report=b.solve_points(p,[0]*7,backend,s,budget=None,multiple_seeds=False,progress=lambda n,t:progress.append((n,t)))
        self.assertEqual(len(report['rows']),3)
        self.assertEqual([r['ik_calls'] for r in report['rows']],[9]*3)
        self.assertTrue(all(r['search_stop_reason']=='sampled_candidates_exhausted' for r in report['rows']))
        self.assertTrue(all(not r['search_is_exhaustive'] for r in report['rows']))
        self.assertIn('有限候选',report['rows'][0]['reason'])
        self.assertEqual(report['ik_call_statistics']['max_successful_point'],0)
        self.assertIn('单点最高9',progress[-1][1]);self.assertEqual(progress[-1][0],100)
        self.assertFalse(report['hardware_authorized'])

    def test_unlimited_has_no_hidden_4096_cap(self):
        from unittest.mock import patch
        _,p,s=fixture();p['segments'][0]['poses']=p['segments'][0]['poses'][:1]
        s['point_counts']=[1];backend=Backend(accept=lambda t:False)
        with patch.object(b,'offsets',return_value=[(0,)*6]*4101):
            report=b.solve_points(p,[0]*7,backend,s,budget=None,multiple_seeds=False)
        self.assertEqual(report['ik_calls'],4101)

    def test_cancel_unlimited_after_last_sdk_call_never_returns_finished_report(self):
        _,p,s=fixture();backend=Backend(accept=lambda t:False)
        with self.assertRaisesRegex(ValueError,'取消'):
            b.solve_points(p,[0]*7,backend,s,budget=None,cancel=lambda:len(backend.calls)>=1)
        self.assertEqual(len(backend.calls),1)

    def test_invalid_budget_does_not_call_sdk(self):
        _,p,s=fixture();backend=Backend()
        for value in (0,-1,4097,True,False,'unlimited',1.5):
            with self.assertRaises(ValueError):b.solve_points(p,[0]*7,backend,s,budget=value)
        self.assertFalse(backend.calls)

    def test_default_zero_is_exact_and_no_authorization(self):
        doc,p,s=fixture();backend=Backend();r=b.solve_points(p,[0]*7,backend,s,multiple_seeds=False)
        self.assertEqual(len(backend.calls),3)
        self.assertTrue(r['geometric_checks_passed'])
        self.assertFalse(r['hardware_authorized']);self.assertFalse(r['physical_motion_sent'])
        for row in r['rows']:np.testing.assert_allclose(row['offset_xyz_mm_rpy_deg'],[0]*6)
    def test_sequential_seed_uses_previous_solution(self):
        _,p,s=fixture();backend=Backend();r=b.solve_points(p,[2]*7,backend,s,multiple_seeds=False)
        np.testing.assert_allclose(backend.calls[0][0],[2]*7)
        for i in (1,2):np.testing.assert_allclose(backend.calls[i][0],r['rows'][i-1]['joint_deg'])
        self.assertEqual(r['rows'][0]['primary_seed_source'],{'kind':'initial_joint_seed'})
        for i in (1,2):
            self.assertEqual(r['rows'][i]['primary_seed_joint_deg'],r['rows'][i-1]['joint_deg'])
            self.assertEqual(r['rows'][i]['primary_seed_source']['index'],i-1)

    def test_primary_seed_crosses_segments_and_unsolved_point_does_not_replace_it(self):
        _,p,_=fixture();poses=p['segments'][0]['poses'];p['segments']=[{'poses':poses[:1]},{'poses':poses[1:]}]
        doc=td.from_flange_payload(p);spec,_=b.spec_for(doc);backend=Backend()
        original=backend.solve
        def fail_middle(seed,target):
            if len(backend.calls)==1:
                backend.calls.append((seed.copy(),target.copy()));return 1,[]
            return original(seed,target)
        backend.solve=fail_middle
        r=b.solve_points(p,[2]*7,backend,spec,multiple_seeds=False)
        self.assertFalse(r['rows'][1]['ik_ok'])
        self.assertEqual(r['rows'][2]['primary_seed_joint_deg'],r['rows'][0]['joint_deg'])
        self.assertEqual(r['rows'][2]['primary_seed_source'],{'kind':'previous_ik_solution','segment':0,'index':0})
    def test_search_is_bounded_and_never_moves_nominal(self):
        _,p,s=fixture();before=copy.deepcopy(p)
        limits=copy.deepcopy(b.ZERO);limits['xyz_max_mm'][0]=3;s['points']['0:0']=limits
        backend=Backend(accept=lambda t:t[0,3]>.102)
        r=b.solve_points(p,[0]*7,backend,s,multiple_seeds=False,budget=10)
        self.assertEqual(r['rows'][0]['offset_xyz_mm_rpy_deg'][0],3)
        for _,t in backend.calls[:2]:self.assertTrue(.1-1e-9<=t[0,3]<=.103+1e-9)
        self.assertEqual(p,before)
    def test_positive_only_range_excludes_nominal(self):
        limits=copy.deepcopy(b.ZERO);limits['xyz_min_mm'][0]=1;limits['xyz_max_mm'][0]=2
        self.assertTrue(all(1<=x[0]<=2 for x in b.offsets(limits)))
    def test_tcp_mode_preserves_contact_under_tilt(self):
        nominal=np.eye(4);tcp=np.eye(4);tcp[2,3]=.373
        candidate=b.candidate_matrix(nominal,tcp,[0,0,0,10,15,0],'tcp')
        np.testing.assert_allclose((candidate@tcp)[:3,3],(nominal@tcp)[:3,3],atol=1e-10)
        self.assertGreater(np.linalg.norm(candidate[:3,3]),.01)
    def test_flange_mode_keeps_flange_xyz(self):
        n=np.eye(4);k=np.eye(4);k[2,3]=.373
        c=b.candidate_matrix(n,k,[1,2,3,5,10,15],'flange')
        np.testing.assert_allclose(c[:3,3],[.001,.002,.003])
        np.testing.assert_allclose(c[:3,:3],Rotation.from_euler('xyz',[5,10,15],degrees=True).as_matrix())
    def test_invalid_bounds(self):
        for change in ({'xyz_min_mm':[1,0,0]},{'rpy_max_deg':[180.001,0,0]},
                       {'rpy_min_deg':[-180.001,0,0]},{'xyz_min_mm':[float('nan'),0,0]}):
            limits=copy.deepcopy(b.ZERO);limits.update(change)
            with self.assertRaises(ValueError):b.validate_tolerance(limits)
    def test_three_digit_angle_bounds_roundtrip(self):
        doc,_,spec=fixture();limits=copy.deepcopy(b.ZERO)
        limits['rpy_min_deg']=[-180,-120,-150.125];limits['rpy_max_deg']=[180,135,160.875]
        self.assertEqual(b.validate_tolerance(limits),limits)
        spec['points']['0:0']=limits;doc.metadata['ik_constraints']=spec
        with tempfile.TemporaryDirectory() as temp:
            path=td.save_geometry(doc,Path(temp)/'wide_angles.json')
            self.assertEqual(b.spec_for(td.load_geometry_document(path))[0]['points']['0:0'],limits)
    def test_large_angle_samples_include_interiors(self):
        limits=copy.deepcopy(b.ZERO);limits['rpy_min_deg'][2]=-180;limits['rpy_max_deg'][2]=180
        samples=b.offsets(limits);yaw={float(x[5]) for x in samples}
        self.assertTrue({-180,-90,0,90,180}<=yaw)
        self.assertTrue(all(-180<=x[5]<=180 and list(x[:5])==[0]*5 for x in samples))
    def test_three_digit_tcp_tilt_keeps_contact(self):
        n=np.eye(4);k=np.eye(4);k[2,3]=.373
        c=b.candidate_matrix(n,k,[0,0,0,120,-135,180],'tcp')
        np.testing.assert_allclose((c@k)[:3,3],(n@k)[:3,3],atol=1e-10)
        np.testing.assert_allclose(c[:3,:3],Rotation.from_euler('xyz',[120,-135,180],degrees=True).as_matrix())
    def test_budget_is_not_unreachability_proof(self):
        _,p,s=fixture();limits=copy.deepcopy(b.ZERO);limits['rpy_min_deg']=[-5]*3;limits['rpy_max_deg']=[5]*3;s['default']=limits
        backend=Backend(accept=lambda t:False)
        r=b.solve_points(p,[0]*7,backend,s,budget=2)
        self.assertEqual(len(backend.calls),6)
        self.assertTrue(all(not x['search_is_exhaustive'] for x in r['rows']))
        self.assertFalse(r['geometric_checks_passed'])
    def test_endpoint_and_edge_failures_not_approved(self):
        _,p,s=fixture()
        for backend in (Backend(point=lambda t:False),Backend(edge=lambda a,z:False)):
            r=b.solve_points(p,[0]*7,backend,s,multiple_seeds=False)
            self.assertEqual(r['ik_points'],3);self.assertFalse(r['geometric_checks_passed'])
            self.assertEqual(len(r['failures']),3)
    def test_constraints_persist_in_geometry_and_project(self):
        doc,_,s=fixture();s['points']['0:1']=copy.deepcopy(b.ZERO);s['points']['0:1']['xyz_min_mm'][1]=-2
        doc.metadata['ik_constraints']=s
        with tempfile.TemporaryDirectory() as temp:
            path=td.save_geometry(doc,Path(temp)/'geometry.json');loaded=td.load_geometry_document(path)
            spec,reset=b.spec_for(loaded);self.assertFalse(reset);self.assertEqual(spec,s)
            self.assertEqual(json.loads(path.read_text(encoding='utf-8'))['segments'][0]['poses'][1]['ik_tolerance']['xyz_min_mm'][1],-2)
            project=Path(temp)/'project.json';doc.save(project)
            from trajectory_editor.core import Document
            self.assertEqual(b.spec_for(Document.load(project))[0],s)
    def test_geometry_edit_resets_old_point_mapping_to_zero(self):
        doc,_,s=fixture();s['points']['0:0']=copy.deepcopy(b.ZERO);s['points']['0:0']['xyz_max_mm'][0]=5
        doc.metadata['ik_constraints']=s;doc.segments[0].xyz[0,0]+=.01
        spec,reset=b.spec_for(doc);self.assertTrue(reset);self.assertEqual(spec['points'],{})
    def test_empty_segments_preserve_point_bounds_numbering(self):
        from trajectory_editor.core import Segment
        doc,_,_=fixture();doc.segments.insert(0,Segment());doc.segments.append(Segment())
        spec,_=b.spec_for(doc);spec['points']['1:1']=copy.deepcopy(b.ZERO)
        spec['points']['1:1']['xyz_max_mm'][0]=2;doc.metadata['ik_constraints']=spec
        with tempfile.TemporaryDirectory() as temp:
            path=td.save_geometry(doc,Path(temp)/'g.json');loaded=td.load_geometry_document(path)
            restored,reset=b.spec_for(loaded);self.assertFalse(reset);self.assertEqual(restored,spec)
            self.assertEqual([len(s.xyz) for s in loaded.segments],[0,3,0])
            report=b.solve_points(td.flange_payload(loaded),[0]*7,Backend(),restored,multiple_seeds=False)
            self.assertEqual([r['segment'] for r in report['rows']],[1]*3)
            self.assertEqual(report['rows'][1]['tolerance']['xyz_max_mm'][0],2)
    def test_cancellation_before_sdk(self):
        _,p,s=fixture();backend=Backend()
        with self.assertRaisesRegex(ValueError,'取消'):b.solve_points(p,[0]*7,backend,s,cancel=lambda:True)
        self.assertFalse(backend.calls)
    def test_invalid_seed_rejected(self):
        _,p,s=fixture();backend=Backend()
        for seed in ([0]*6,[float('nan')]*7,[True]*7,[20000]*7):
            with self.assertRaises(ValueError):b.solve_points(p,seed,backend,s)
        self.assertFalse(backend.calls)

if __name__=='__main__':unittest.main(verbosity=2)
