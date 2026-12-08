"""Runtime entry checks use mock backends/SDK only; native coverage is separate."""
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from test_editor_handoff import fixture
from test_api_speed_and_trace import SDK
from cleanbot_hardware.editor_program import export,digest
from cleanbot_hardware.client import RealManClient,HardwareConfig,RobotError,load_program
from cleanbot_hardware.runtime_entry import audit_entry,_guarded_waypoints


class EntryBackend:
    def __init__(self,root=None,settings=None,cancel=None,**options):
        self.root=root;self.settings=settings;self.cancel=cancel;self.options=options
        self.checked=0;self.edges=[];self.on_check=None;self.failure=None
    def check_edge(self,a,b):
        self.edges.append((a.tolist(),b.tolist()));self.checked+=3
        if self.on_check:self.on_check()
        if self.cancel and self.cancel():raise ValueError('mock entry cancelled')
        if self.failure:raise ValueError(self.failure)


class SplitApproachTests(unittest.TestCase):
    def setUp(self):
        self.a=np.array([-5.,137.,-91.,-115.,97.,-8.,96.])
        self.b=np.array([-34.,-16.,1.,-28.,-3.,-18.,79.])
    def test_rejects_direct_box_then_splits_unchanged_joint_line_if_allowed(self):
        with self.assertRaises(ValueError) as err:_guarded_waypoints(self.a,self.b,False)
        self.assertEqual(err.exception.check_detail['kind'],'singularity_shoulder')
        points,ranges=_guarded_waypoints(self.a,self.b,True)
        self.assertEqual(len(points),2);np.testing.assert_array_equal(points[0],(self.a+self.b)/2)
        np.testing.assert_array_equal(points[1],self.b)
        self.assertTrue(all(min(pair)>=10 for pair in ranges))
    def test_does_not_add_midpoint_when_direct_is_ordinary_or_rejects_elbow(self):
        p,_=_guarded_waypoints(self.a,(self.a+self.b)/2,True)
        self.assertEqual(len(p),1)
        with self.assertRaises(ValueError) as err:
            _guarded_waypoints(self.a,self.b*np.array([1,1,1,-1,1,1,1]),True)
        self.assertEqual(err.exception.check_detail['kind'],'singularity_elbow')


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.data,self.report_path,self.report=fixture(self.root);self.path=export(self.report_path,self.data)
        self.program,self.sha=load_program(self.path)
        self.current=self.program['expected_start_joint_deg'].copy();self.current[0]+=.277
    def tearDown(self):self.temp.cleanup()
    def check(self,backend=None,**kwargs):
        backend=backend or EntryBackend()
        return audit_entry(self.program,self.path,self.sha,self.current,backend_factory=lambda *a,**k:backend,**kwargs)
    def test_actual_to_first_not_old_seed_targets_or_evidence_unchanged(self):
        before={p:p.read_bytes() for p in self.path.parent.rglob('*') if p.is_file()}
        backend=EntryBackend();result=self.check(backend)
        self.assertEqual(backend.edges,[(self.current,self.program['phases'][0]['waypoints_deg'][0])])
        self.assertTrue(result['passed'] and result['original_joint_targets_unchanged'])
        self.assertFalse(result['move_to_old_seed'] or result['physical_motion_sent'])
        self.assertAlmostEqual(result['maximum_seed_difference_deg'],.277)
        self.assertEqual(before,{p:p.read_bytes() for p in self.path.parent.rglob('*') if p.is_file()})
    def test_bound_model_settings_used_not_another_gui_config(self):
        captured=[]
        def factory(root,settings,cancel,**options):
            captured.append((root,settings,options));return EntryBackend()
        audit_entry(self.program,self.path,self.sha,self.current,backend_factory=factory)
        root,settings,options=captured[0]
        self.assertEqual(root,self.path.parent/'models');self.assertEqual(settings,self.report['settings'])
        self.assertTrue(options['check_ground'])
    def test_model_entry_rejection_reports_actual_reason(self):
        backend=EntryBackend();backend.failure='official self/tool collision code 1'
        with self.assertRaisesRegex(RobotError,'self/tool collision code 1'):self.check(backend)
    def test_cancel_before_and_during_entry(self):
        with self.assertRaisesRegex(RobotError,'停止'):self.check(cancel=lambda:True)
        stop=threading.Event();backend=EntryBackend();backend.on_check=stop.set
        with self.assertRaisesRegex(RobotError,'停止'):self.check(backend,cancel=stop.is_set)
    def test_changed_file_or_model_during_check_refused(self):
        for name in ('joint_program.json','models/physical_model.urdf'):
            path=self.path.parent/name;raw=path.read_bytes();backend=EntryBackend()
            backend.on_check=lambda:path.write_bytes(raw+b' ')
            with self.subTest(name=name),self.assertRaises(RobotError):self.check(backend)
            path.write_bytes(raw)
    def test_wrong_program_digest_refused_before_checker(self):
        with self.assertRaisesRegex(RobotError,'程序已变化'):
            audit_entry(self.program,self.path,'0'*64,self.current,backend_factory=lambda *a,**k:self.fail('must not check'))
    def client(self):
        cfg=HardwareConfig(start_tolerance_deg=.15,approved_program_sha256=self.sha,allow_motion=True,
            environment_profile='operator_verified_site',speed_percent=30,poll_s=.001)
        sdk=SDK();sdk.q=self.current.copy();sdk.rm_get_joint_degree=lambda:(0,sdk.q.copy())
        sdk.rm_get_joint_max_speed=lambda:(0,[100]*7);sdk.rm_get_joint_max_acc=lambda:(0,[100]*7)
        client=RealManClient(cfg);client.arm=sdk;return client,sdk
    def test_client_moves_only_original_targets_after_fresh_entry(self):
        client,sdk=self.client();backend=EntryBackend();notices=[];client.entry_audit_feedback=notices.append
        with patch('calib.geometry_ik_audit.OfficialBackend',return_value=backend):
            client.execute_program(self.path,confirm_hardware=True)
        self.assertEqual([c[0] for c in sdk.calls],self.program['phases'][0]['waypoints_deg'])
        self.assertTrue(all(c[1]==30 for c in sdk.calls))
        self.assertEqual(backend.edges[0][0],self.current)
        self.assertEqual([n['status'] for n in notices],['checking','passed'])
    def test_client_rechecks_feedback_after_audit_and_before_dispatch(self):
        client,sdk=self.client();backend=EntryBackend();backend.on_check=lambda:sdk.q.__setitem__(0,sdk.q[0]+2)
        with patch('calib.geometry_ik_audit.OfficialBackend',return_value=backend),self.assertRaisesRegex(RobotError,'实际关节发生变化'):
            client.execute_program(self.path,confirm_hardware=True)
        self.assertFalse(sdk.calls)
    def test_client_cancel_and_entry_failure_never_dispatch(self):
        for reason in ('collision','stop'):
            client,sdk=self.client();backend=EntryBackend();cancel=threading.Event()
            if reason=='collision':backend.failure='mock self collision'
            else:backend.on_check=cancel.set
            with patch('calib.geometry_ik_audit.OfficialBackend',return_value=backend),self.assertRaises(RobotError):
                client.execute_program(self.path,confirm_hardware=True,cancel_event=cancel)
            self.assertFalse(sdk.calls)


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
