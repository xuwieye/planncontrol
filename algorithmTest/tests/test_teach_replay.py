"""Full upload/start lifecycle with fake SDK, never a physical controller."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from test_controller_program import ProgramSDK
from test_connected_exact import bundle
from cleanbot_hardware import controller_program as cp,continuous_curve_audit as ca
from cleanbot_hardware.client import HardwareConfig,RealManClient,RobotError,load_program


class TeachSDK(ProgramSDK):
    def rm_set_timeout(self,value):
        if not hasattr(self,'timeouts'):self.timeouts=[]
        self.timeouts.append(value)

    def rm_send_project(self,req):
        self.uploads.append(req);req.payload=Path(req.project_path).read_bytes()
        self.saved[req.save_id]={'id':req.save_id,'trajectory_name':Path(req.project_path).name}
        self.final=[x/1000 for x in json.loads(req.payload.splitlines()[-1])['point']]
        if self.cancel_on_upload:self.cancel_on_upload()
        return self.upload_error,-1 if self.upload_error==0 else 18


class Backend:
    def __init__(self,*a,**kw):pass
    def check_state(self,q):pass


def request(path,slot,speed,project_type=0):
    return SimpleNamespace(project_path=str(path),save_id=slot,plan_speed=speed,
        only_save=1,auto_start=0,step_flag=0,project_type=project_type)


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.path,seed=bundle(self.root);self.program,digest=load_program(self.path)
        self.sdk=TeachSDK();self.sdk.q=seed.copy()
        self.client=RealManClient(HardwareConfig(execution_mode='teach_replay',speed_percent=30,
            poll_s=.001,allow_motion=True,approved_program_sha256=digest,environment_profile='operator_verified_site'))
        self.client.arm=self.sdk
        self.prepare=ca.prepare
        self.patches=[patch.object(cp,'project_request',side_effect=request),
            patch.object(cp,'query_program_catalog',side_effect=lambda *a,**kw:list(self.sdk.saved.values())),
            patch.object(ca,'prepare',side_effect=lambda *a,**kw:self.prepare(*a,**kw,backend_factory=Backend))]
        for p in self.patches:p.start()
    def tearDown(self):
        for p in reversed(self.patches):p.stop()
        self.temp.cleanup()
    def run_program(self):self.client.execute_program(self.path,confirm_hardware=True)
    def test_selected_phase_mapping_and_samples_exclude_other_targets(self):
        from test_runtime_entry import EntryBackend
        reached=[];seed=self.sdk.q.copy()
        with patch('calib.geometry_ik_audit.OfficialBackend',return_value=EntryBackend()):
            self.client.execute_program(self.path,confirm_hardware=True,phase_index=1,
                on_point=lambda p,i,_:reached.append((p,i)))
        summary=self.client.last_connected_summary
        plan=json.loads(Path(summary['continuous_plan_path']).read_text(encoding='utf-8'))
        phase=self.program['phases'][1];targets=phase['waypoints_deg']
        self.assertEqual(plan['phases'],[phase])
        self.assertEqual(plan['knots'][0]['joint_deg'],seed)
        self.assertEqual(plan['knots'][-1]['joint_deg'],targets[-1])
        self.assertEqual(reached,[(phase['name'],len(targets)-1)])
    def test_whole_teach_file_save_only_then_one_run_no_movej_and_once_speed_scaling(self):
        raw=self.path.read_bytes();self.run_program();req=self.sdk.uploads[0]
        self.assertEqual((req.project_type,req.only_save,req.auto_start,req.step_flag,req.plan_speed),(1,1,0,0,100))
        self.assertEqual(self.sdk.starts,[(100,100,0)])
        self.assertFalse(self.sdk.moves)
        self.assertEqual(self.sdk.timeouts,[10000,self.client.config.sdk_timeout_ms])
        summary=self.client.last_connected_summary
        self.assertEqual(summary['mode'],'teach_replay')
        self.assertTrue(summary['curve_audit']['passed'] and summary['completed'])
        plan=json.loads(Path(summary['continuous_plan_path']).read_text(encoding='utf-8'))
        self.assertEqual(plan['phases'],self.program['phases'])
        self.assertEqual(plan['speed_percent'],30)
        rows=[json.loads(s)['point'] for s in req.payload.splitlines()]
        for k in plan['knots']:self.assertEqual(rows[k['tick']],[round(x*1000) for x in k['joint_deg']])
        self.assertEqual(raw,self.path.read_bytes())
    def test_upload_failure_never_runs_or_falls_back(self):
        self.sdk.upload_error=1
        with self.assertRaisesRegex(RobotError,'工程行=18'):self.run_program()
        self.assertFalse(self.sdk.starts or self.sdk.moves)
        self.assertEqual(self.sdk.timeouts,[10000,self.client.config.sdk_timeout_ms])
    def test_cancel_after_upload_never_runs(self):
        self.sdk.cancel_on_upload=self.client.cancelled.set
        with self.assertRaisesRegex(RobotError,'停止'):self.run_program()
        self.assertFalse(self.sdk.starts or self.sdk.moves)
    def test_receive_error_does_not_invent_a_rejected_engineering_line(self):
        self.sdk.upload_error=-2
        with self.assertRaisesRegex(RobotError,'不能认定坏行/长度错误'):self.run_program()
        self.assertFalse(self.sdk.starts or self.sdk.moves)
        self.assertEqual(self.sdk.timeouts,[10000,self.client.config.sdk_timeout_ms])
    def test_failed_new_curve_never_uploads(self):
        with patch.object(ca,'prepare',side_effect=RobotError('new curve rejected')):
            with self.assertRaisesRegex(RobotError,'new curve rejected'):self.run_program()
        self.assertFalse(self.sdk.uploads or self.sdk.starts or self.sdk.moves)
    def test_pause_or_other_program_cannot_be_completed(self):
        self.sdk.wrong_id=True
        with self.assertRaisesRegex(RobotError,'其他控制器程序'):self.run_program()
        self.assertIn(('stop',),self.sdk.calls)
        self.assertFalse(self.client.last_connected_summary.get('completed'))

    def test_near_old_seed_starts_at_actual_feedback_not_old_seed(self):
        actual=self.sdk.q.copy();actual[0]+=.5;self.sdk.q=actual.copy()
        checked=self.client.preflight(self.program,self.client.config.approved_program_sha256,program_path=self.path)
        self.assertEqual(checked['start_joint_deg'],actual)
        self.run_program()
        first=json.loads(self.sdk.uploads[0].payload.splitlines()[0])['point']
        self.assertEqual(first,[round(x*1000) for x in actual])
        self.assertEqual(self.client.last_connected_summary['first_sample_joint_deg'],actual)

    def test_subdegree_drift_during_upload_never_starts_fixed_period_replay(self):
        def drift():self.sdk.q[0]+=.02
        self.sdk.cancel_on_upload=drift
        with self.assertRaisesRegex(RobotError,'首样本与实际反馈不一致'):self.run_program()
        self.assertEqual(len(self.sdk.uploads),1)
        self.assertFalse(self.sdk.starts or self.sdk.moves)

    def test_measured_idle_feedback_noise_does_not_borrow_old_seed_tolerance(self):
        self.sdk.cancel_on_upload=lambda:self.sdk.q.__setitem__(0,self.sdk.q[0]+.004)
        self.run_program()
        self.assertEqual(len(self.sdk.starts),1)
        self.assertLess(cp.REPLAY_START_FEEDBACK_TOLERANCE_DEG,.011)

    def test_drift_after_idle_read_is_checked_again_immediately_before_run(self):
        original=self.sdk.rm_get_arm_current_trajectory
        def idle():
            result=original()
            if self.sdk.uploads and not self.sdk.starts:self.sdk.q[0]+=.02
            return result
        self.sdk.rm_get_arm_current_trajectory=idle
        with self.assertRaisesRegex(RobotError,'首样本与实际反馈不一致'):self.run_program()
        self.assertFalse(self.sdk.starts or self.sdk.moves)


if __name__=='__main__':
    sys.argv=sys.argv[:1];unittest.main(verbosity=2)
