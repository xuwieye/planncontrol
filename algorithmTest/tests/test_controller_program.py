"""Whole-program lifecycle and native file semantics; synthetic SDK only."""
from dataclasses import replace
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'd405_handeye'), str(ROOT / 'tests')]
from test_connected_exact import QueueSDK, bundle
from cleanbot_hardware.client import HardwareConfig, RealManClient, RobotError, load_program
from cleanbot_hardware import controller_program as cp


class ProgramSDK(QueueSDK):
    def __init__(self):
        super().__init__()
        self.saved = {}; self.uploads = []; self.starts = []; self.upload_error = 0
        self.ticks = None; self.active_id = None; self.final = None
        self.cancel_on_upload = None; self.wrong_id = False; self.stall = False
        self.premature_idle = False
    def rm_get_current_tool_frame(self):return 0, {'name': 'Brush', 'pose': [0, 0, .373, 0, 0, 0]}
    def rm_get_current_work_frame(self):return 0, {'name': 'Captured', 'pose': [.1, .2, .3, 0, 0, .2]}
    def rm_send_project(self, request):
        self.uploads.append(request)
        payload = Path(request.project_path).read_bytes()
        request.payload = payload
        self.saved[request.save_id] = {'id': request.save_id, 'trajectory_name': Path(request.project_path).name}
        self.final = [v / 1000 for v in json.loads(payload.decode().splitlines()[-1])['joint']]
        if self.cancel_on_upload:self.cancel_on_upload()
        return self.upload_error, -1 if not self.upload_error else 18
    def rm_set_program_id_run(self, slot, speed, block):
        self.starts.append((slot, speed, block)); self.active_id = slot; self.ticks = 0
        return 0
    def rm_get_program_run_state(self):
        if self.ticks is None:return 0, {'id': 0, 'run_state': 0}
        self.ticks += 1
        active = self.ticks < 4 or self.stall
        if not active and not self.premature_idle:self.q = self.final.copy()
        return 0, {'id': 98 if self.wrong_id else self.active_id, 'run_state': int(active), 'plan_num': self.ticks}
    def rm_get_arm_current_trajectory(self):
        active = self.ticks is not None and (self.ticks < 4 or self.stall)
        return {'return_code': 0, 'trajectory_type': int(active)}
    def rm_delete_program_trajectory(self, slot):
        self.calls.append(('delete_program', slot));self.saved.pop(slot);return 0


def request(path, slot, speed):
    return SimpleNamespace(project_path=str(path), save_id=slot, plan_speed=speed,
                           only_save=1, step_flag=0, auto_start=0, project_type=0)


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.path, self.seed = bundle(self.root)
        self.program, digest = load_program(self.path)
        self.sdk = ProgramSDK(); self.sdk.q = self.seed.copy()
        self.sdk.saved[100] = {'id': 100, 'trajectory_name': 'Operator_existing.txt'}
        cfg = HardwareConfig(execution_mode=cp.MODE, speed_percent=60, blend_percent=35,
            poll_s=.001, allow_motion=True, approved_program_sha256=digest,
            environment_profile='operator_verified_site')
        self.client = RealManClient(cfg); self.client.arm = self.sdk
        self.patches = [patch.object(cp, 'project_request', side_effect=request),
                        patch.object(cp, 'query_program_catalog', side_effect=lambda *a, **kw: list(self.sdk.saved.values()))]
        for p in self.patches:p.start()
    def tearDown(self):
        for p in reversed(self.patches):p.stop()
        self.temp.cleanup()
    def execute(self):self.client.execute_program(self.path, confirm_hardware=True)

    def test_selected_phase_payload_has_selected_ingress_and_terminal_nodes(self):
        from test_runtime_entry import EntryBackend
        backend=EntryBackend();reached=[]
        with patch('calib.geometry_ik_audit.OfficialBackend',return_value=backend):
            self.client.execute_program(self.path,confirm_hardware=True,phase_index=1,
                on_point=lambda p,i,_:reached.append((p,i)))
        targets=self.program['phases'][1]['waypoints_deg']
        req,=self.sdk.uploads
        nodes=[json.loads(line) for line in req.payload.decode().splitlines()][2:]
        self.assertEqual([n['joint'] for n in nodes],[[round(v*1000) for v in q] for q in targets])
        self.assertEqual((nodes[0]['r'],nodes[-1]['r']),(0,0))
        self.assertEqual(backend.edges,[(self.seed,targets[0])])
        self.assertEqual(reached,[('segment_2',len(targets)-1)])
    def test_one_upload_start_no_movej_or_64_stop_all_phases_joined_and_only_final_verified(self):
        callbacks = []; progress = []; self.client.motion_feedback = progress.append
        raw = self.path.read_bytes()
        self.client.execute_program(self.path, confirm_hardware=True,
            on_point=lambda p, i, s: callbacks.append((p, i)))
        self.assertEqual(len(self.sdk.uploads), 1); self.assertEqual(self.sdk.starts, [(99, 60, 0)])
        self.assertFalse(self.sdk.moves)
        req = self.sdk.uploads[0]
        self.assertEqual((req.only_save, req.step_flag, req.auto_start, req.project_type), (1, 0, 0, 0))
        nodes = [json.loads(line) for line in req.payload.decode().splitlines()]
        self.assertEqual(nodes[0], {'file': 7, 'global_r': 100})
        self.assertEqual(nodes[1]['Cmd_Type'], 'MOVEJ')
        self.assertEqual((nodes[1]['Tool'], nodes[1]['Frame'], nodes[1]['speed']), ('Brush', 'Captured', 100))
        self.assertTrue(all(n['parent_number'] == 1 for n in nodes[2:]))
        self.assertEqual([n['r'] for n in nodes[2:]], [0] + [35] * 7 + [0])
        targets = [q for phase in self.program['phases'] for q in phase['waypoints_deg']]
        self.assertEqual([n['joint'] for n in nodes[2:]], [[round(v * 1000) for v in q] for q in targets])
        self.assertEqual(callbacks, [('segment_2', 2)])
        self.assertTrue(any(p['motion_progress']['stage'] == 'preloading_program' for p in progress))
        self.assertTrue(all(p['motion_progress']['command_acceptance_is_not_arrival'] for p in progress))
        summary = self.client.last_connected_summary
        self.assertTrue(summary['whole_program_preloaded'] and summary['completed'])
        self.assertEqual(summary['host_batch_boundaries'], 0)
        self.assertFalse(self.client._connection_queue_pending)
        self.assertTrue(summary['temporary_controller_program_deleted'])
        self.assertEqual(self.sdk.saved, {100: {'id': 100, 'trajectory_name': 'Operator_existing.txt'}})
        self.assertEqual(raw, self.path.read_bytes())
        self.assertTrue(Path(summary['generated_program_path']).is_file())

    def test_1361_targets_no_artificial_boundary_and_170_degree_branch_not_reselected(self):
        root = self.root / 'large'; root.mkdir(); path, _ = bundle(root, (841, 520))
        program, digest = load_program(path)
        self.client.config = replace(self.client.config, approved_program_sha256=digest)
        self.client.execute_program(path, confirm_hardware=True)
        nodes = [json.loads(line) for line in self.sdk.uploads[0].payload.decode().splitlines()][2:]
        self.assertEqual(len(nodes), 1361)
        self.assertEqual([i for i, n in enumerate(nodes) if n['r'] == 0], [0, 1360])
        self.assertEqual([n['joint'] for n in nodes],
            [[round(v*1000) for v in q] for p in program['phases'] for q in p['waypoints_deg']])
        self.assertEqual(len(self.sdk.starts), 1)
        # Use the user's frozen actual file too, including the large branch jump.
        fixture = ROOT.parents[1] / 'outputs/continuous_motion_20261104/original_bundle'
        if fixture.exists():
            actual = json.loads((fixture / 'joint_program.json').read_text(encoding='utf-8'))
            payload, mapping, error = cp.build(actual, fixture/'models/physical_model.urdf',
                {'name':'Arm_Tip','pose':[0]*6}, {'name':'World','pose':[0]*6}, 50)
            self.assertEqual(len(mapping), 1361)
            self.assertLessEqual(error, .000500001)
            self.assertGreater(max(abs(a-b) for p in actual['phases'] for first, last in
                zip(p['waypoints_deg'],p['waypoints_deg'][1:]) for a,b in zip(first,last)), 170)

    def test_upload_failure_never_starts_or_falls_back(self):
        self.sdk.upload_error = 1
        with self.assertRaisesRegex(RobotError, '工程行=18'):self.execute()
        self.assertFalse(self.sdk.starts or self.sdk.moves)
        self.assertNotIn(('stop',), self.sdk.calls)
    def test_cancel_after_save_only_never_runs(self):
        self.sdk.cancel_on_upload = self.client.cancelled.set
        with self.assertRaisesRegex(RobotError, '收到停止'):self.execute()
        self.assertFalse(self.sdk.starts)
    def test_library_full_no_upload_or_overwrite(self):
        self.sdk.saved = {i: {'id':i,'trajectory_name':f'User{i}.txt'} for i in range(1,101)}
        with self.assertRaisesRegex(RobotError, '已满'):self.execute()
        self.assertFalse(self.sdk.uploads or self.sdk.starts)
    def test_wrong_program_id_stops_and_never_replays(self):
        self.sdk.wrong_id = True
        with self.assertRaisesRegex(RobotError, '其他控制器程序'):self.execute()
        self.assertEqual(len(self.sdk.starts), 1)
        self.assertEqual(self.sdk.calls[-2:], [('stop',), ('clear',)])
    def test_idle_without_endpoint_is_not_success(self):
        self.sdk.premature_idle = True; clock = [0.]
        def advance():clock[0] += .1; return clock[0]
        with patch.object(cp.time, 'monotonic', side_effect=advance), patch.object(cp.time,'sleep'):
            with self.assertRaisesRegex(RobotError, '无关节进展'):self.execute()
        self.assertFalse(self.client.last_connected_summary.get('completed'))
        self.assertEqual(len(self.sdk.starts),1)
    def test_stop_during_run_no_later_commands_or_restart(self):
        self.sdk.stall = True
        original = self.sdk.rm_get_program_run_state
        def read():
            result = original()
            if self.sdk.ticks and self.sdk.ticks >= 2:self.client.cancelled.set()
            return result
        self.sdk.rm_get_program_run_state = read
        with self.assertRaisesRegex(RobotError, '收到停止'):self.execute()
        self.assertEqual(self.sdk.calls[-2:], [('stop',), ('clear',)])
        self.assertEqual(len(self.sdk.starts), 1)
    def test_mode_and_blend_changes_are_preference_only(self):
        from cleanbot_hardware.gui_service import GuiService
        service = GuiService(HardwareConfig())
        service.client = self.client; service.set_execution_mode(cp.MODE); service.set_blend_percent(50)
        self.assertFalse(self.sdk.calls or self.sdk.uploads or self.sdk.starts)
        self.assertFalse(service.config.allow_motion)


if __name__ == '__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
