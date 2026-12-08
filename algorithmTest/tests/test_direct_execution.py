"""Automatic preflight + execution uses a synthetic report and mock SDK only."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from test_editor_handoff import fixture
from test_connected_exact import bundle
from test_api_speed_and_trace import SDK
from test_runtime_entry import EntryBackend
from cleanbot_hardware.editor_program import export
from cleanbot_hardware.board_service import BoardService
from cleanbot_hardware.client import HardwareConfig,RealManClient,RobotError


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        data,report_path,report=fixture(self.root);self.path=export(report_path,data)
        service=BoardService(HardwareConfig(poll_s=.001),data,lambda:'')
        service.import_program(self.path)
        service.configure(ip='192.168.200.1',port=8080,speed_percent=30,base_xyyaw_mm_deg=[0,0,0])
        sdk=SDK();sdk.q=report['seed_joint_deg'].copy()
        sdk.rm_get_joint_degree=lambda:(0,sdk.q.copy())
        sdk.rm_get_joint_max_speed=lambda:(0,[100]*7);sdk.rm_get_joint_max_acc=lambda:(0,[100]*7)
        self.client=RealManClient(service.config);self.client.arm=sdk;service.client=self.client
        self.service=service;self.sdk=sdk;self.points=[r['joint_deg'] for r in report['rows']]
    def tearDown(self):self.temp.cleanup()
    def moves(self):return [c for c in self.sdk.calls if c[0]!='stop']
    def run_confirmed(self):return self.service.execute_checked(operator_confirmed=True,controller_identity_confirmed=True)
    def test_one_explicit_request_checks_then_executes_exact_targets(self):
        with patch.object(self.client,'preflight',wraps=self.client.preflight) as check:
            self.assertFalse(self.service.prechecked)
            self.assertTrue(self.run_confirmed()['completed'])
            self.assertEqual(check.call_count,1)
        self.assertEqual([c[0] for c in self.moves()],self.points)
        self.assertTrue(all(c[1]==30 for c in self.moves()))
        self.assertFalse(self.service.prechecked or self.service.config.allow_motion or self.service.busy)
    def test_selected_middle_phase_audits_actual_entry_and_stops_at_its_end(self):
        folder=self.root/'multiple';folder.mkdir()
        path,seed=bundle(folder,counts=(4,3,2));raw=path.read_bytes()
        self.service.import_program(path)
        self.service.configure(ip='192.168.200.1',port=8080,speed_percent=30,base_xyyaw_mm_deg=[0,0,0])
        self.sdk.q=seed.copy()
        self.service.set_execution_phase(1)
        phase=self.service.program['phases'][1];targets=phase['waypoints_deg']
        backend=EntryBackend();reached=[]
        with patch('calib.geometry_ik_audit.OfficialBackend',return_value=backend):
            result=self.service.execute_checked(operator_confirmed=True,controller_identity_confirmed=True,
                expected_selection=self.service.execution_selection,on_point=lambda p,i,_:reached.append((p,i)))
        self.assertEqual(backend.edges,[(seed,targets[0])])
        self.assertEqual(self.client.last_entry_audit['phase_index'],1)
        self.assertEqual([c[0] for c in self.moves()],targets)
        self.assertEqual(reached,[(phase['name'],i) for i in range(len(targets))])
        self.assertEqual((result['phase_index'],result['phase_name']),(1,phase['name']))
        self.assertEqual(path.read_bytes(),raw)
        record,=self.service.data_root.glob('runs/selected_phase_*.jsonl')
        requested=json.loads(record.read_text(encoding='utf-8').splitlines()[0])
        self.assertEqual((requested['phase_index'],requested['phase_name']),(1,phase['name']))
    def test_switching_away_and_back_cancels_a_stale_authorization(self):
        self.service.set_execution_phase(0)
        selection=self.service.execution_selection
        self.service.set_execution_phase(None);self.service.set_execution_phase(0)
        with self.assertRaisesRegex(RobotError,'执行范围或文件已改变'):
            self.service.execute_checked(operator_confirmed=True,controller_identity_confirmed=True,
                expected_selection=selection)
        self.assertFalse(self.moves())
        self.service.import_program(self.path)
        self.assertIsNone(self.service.execution_phase_index)
    def test_rejected_selected_entry_never_moves_even_from_old_seed(self):
        self.service.set_execution_phase(0)
        backend=EntryBackend();backend.failure='mock selected entry obstruction'
        with patch('calib.geometry_ik_audit.OfficialBackend',return_value=backend), \
             self.assertRaisesRegex(RobotError,'mock selected entry obstruction'):
            self.run_confirmed()
        self.assertFalse(self.moves())
    def test_missing_confirmation_never_checks_or_moves(self):
        with patch.object(self.service,'precheck',side_effect=AssertionError('must not precheck')):
            for args in ({},{'operator_confirmed':True},{'controller_identity_confirmed':True}):
                with self.assertRaises(RobotError):self.service.execute_checked(**args)
        self.assertFalse(self.sdk.calls)
    def test_start_mismatch_runs_entry_check_then_exact_original_targets(self):
        self.sdk.q[0]+=5
        backend=EntryBackend()
        with patch('calib.geometry_ik_audit.OfficialBackend',return_value=backend):self.run_confirmed()
        self.assertEqual([c[0] for c in self.moves()],self.points)
        self.assertEqual(len(backend.edges),1)  # one full audit, then only a current-joint re-read.
    def test_unchecked_or_failed_new_entry_never_moves(self):
        self.sdk.q[0]+=5;backend=EntryBackend();backend.failure='mock tool collision'
        with patch('calib.geometry_ik_audit.OfficialBackend',return_value=backend),self.assertRaisesRegex(RobotError,'mock tool collision'):
            self.run_confirmed()
        self.assertFalse(self.moves())
    def test_power_alarm_and_file_changes_still_block(self):
        self.sdk.rm_get_arm_power_state=lambda:(0,0)
        with self.assertRaisesRegex(RobotError,'powered'):self.run_confirmed()
        self.sdk.rm_get_arm_power_state=lambda:(0,1)
        self.sdk.rm_get_current_arm_state=lambda:(0,{'joint':self.sdk.q,'err':{'err':[123]}})
        with self.assertRaisesRegex(RobotError,'alarm'):self.run_confirmed()
        self.sdk.rm_get_current_arm_state=lambda:(0,{'joint':self.sdk.q,'err':{'err':[]}})
        self.path.write_bytes(self.path.read_bytes()+b' ')
        with self.assertRaisesRegex(RobotError,'变化'):self.run_confirmed()
        self.assertFalse(self.moves())
    def test_stop_during_preflight_cancels_no_automatic_resume(self):
        original=self.client.preflight
        def stopping(*args,**kwargs):
            result=original(*args,**kwargs);self.service.stop();return result
        with patch.object(self.client,'preflight',side_effect=stopping):
            with self.assertRaisesRegex(RobotError,'停止'):self.run_confirmed()
        self.assertFalse(self.moves())
        # A separate, explicitly confirmed new request is required after stop.
        self.assertTrue(self.run_confirmed()['completed'])
        self.assertEqual(len(self.moves()),len(self.points))
    def test_stop_between_preflight_and_executor_still_cancels(self):
        original=self.service.execute
        def stopping(**kwargs):self.service.stop();return original(**kwargs)
        with patch.object(self.service,'execute',side_effect=stopping):
            with self.assertRaises(RobotError):self.run_confirmed()
        self.assertFalse(self.moves())
    def test_dispatch_failure_restores_read_only_and_stops(self):
        self.sdk.rm_movej=lambda *_:1
        with self.assertRaisesRegex(RobotError,'movej'):self.run_confirmed()
        self.assertIn(('stop',),self.sdk.calls)
        self.assertFalse(self.service.busy or self.client.config.allow_motion)

if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
