"""Controller-resident MoveJ program, using the official pendant's flat format.

The program is uploaded in full BEFORE starting. No host queue batching, live
refill, per-node wait, CANFD scheduling, IK or joint-angle unwrapping is used.
Format evidence and limitations are in docs/CONTROLLER_PROGRAM_MOTION.md.
"""
import hashlib
import importlib
import json
from pathlib import Path
import re
import tempfile
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .client import RobotError, check, program_for_execution, vector
from .connected_exact import phase_timeout
from .offline_kinematics import Arm
from .program_catalog import query_program_catalog

MODE = 'controller_program'
# Idle feedback changed by 0.003--0.004deg in save-only hardware checks.
# Allow 0.01deg plus float slack; the old 1deg MoveJ seed rule does not apply.
REPLAY_START_FEEDBACK_TOLERANCE_DEG = .010001


def validate(program, arm):
    if (program.get('schema') != 'cleanbot.editor_joint_program.v1' or
            program.get('execution_profile') != 'editor_checked_movej_stop.v1'):
        raise RobotError('整段连续只接受⑥完整检查的关节程序')
    for name in ('rm_send_project', 'rm_set_program_id_run', 'rm_get_program_run_state',
                 'rm_get_arm_current_trajectory', 'rm_set_arm_delete_trajectory',
                 'rm_get_current_tool_frame', 'rm_get_current_work_frame'):
        if not callable(getattr(arm, name, None)):
            raise RobotError('整段程序需要官方SDK接口 ' + name)


def project_request(path, slot, speed, project_type=0):
    """Save only. Starting the program is a SEPARATE, cancellable step."""
    cls = importlib.import_module('Robotic_Arm.rm_robot_interface').rm_send_project_t
    if len(str(path).encode('utf-8')) >= 300:
        raise RobotError('整段程序临时文件路径超过SDK长度')
    return cls(project_path=str(path), plan_speed=speed, only_save=1,
               save_id=slot, step_flag=0, auto_start=0, project_type=project_type)


def frame_matrix(frame):
    pose = vector(frame.get('pose'), 6, 'current frame pose m/rad')
    if not isinstance(frame.get('name'), str) or not frame['name']:
        raise RobotError('当前坐标系缺少名称；不猜测或切换控制器坐标系')
    matrix = np.eye(4)
    matrix[:3, 3] = pose[:3]
    matrix[:3, :3] = Rotation.from_euler('xyz', pose[3:]).as_matrix()
    return matrix


def build(program, model_path, tool, work, blend, cancelled=lambda: False):
    """Keep source q/order; serialize at the vendor's 0.001 degree resolution.

    One MOVEJ block spans all source phases. First target is the unblended
    approach; all other interior points have r=blend; only final has r=0.
    Pose fields describe the existing frames for pendant display, not new IK.
    """
    arm = Arm(model_path)
    tool_matrix = frame_matrix(tool)
    inverse_work = np.linalg.inv(frame_matrix(work))
    # Match the official program_start default: global blend multiplier 100%.
    # Zero here would suppress per-waypoint blend on supporting firmware.
    header = {'file': 7, 'global_r': 100}
    move = {'name': 'MOVEJ', 'num': 1, 'blocklyType': 'MOVE', 'Cmd_Type': 'MOVEJ',
            'speed': 100, 'Frame': work['name'], 'Tool': tool['name'],
            'enabled': True, 'parent_number': 0}
    nodes = [header, move]
    sources = [(phase['name'], i, q) for phase in program['phases']
               for i, q in enumerate(phase['waypoints_deg'])]
    maximum_quantization = 0.
    mapping = []
    for index, (phase, point_index, q) in enumerate(sources):
        if cancelled():
            raise RobotError('整段程序准备收到停止；未启动')
        q = vector(q, 7, 'source joint target')
        joint = [int(round(v * 1000)) for v in q]
        maximum_quantization = max(maximum_quantization,
            max(abs(a / 1000 - b) for a, b in zip(joint, q)))
        matrix = inverse_work @ arm.fk(np.deg2rad(q)) @ tool_matrix
        pose = [int(round(v * 1e6)) for v in matrix[:3, 3]] + [
            int(round(v * 1000)) for v in Rotation.from_matrix(matrix[:3, :3]).as_euler('xyz')]
        r = blend if 0 < index < len(sources) - 1 else 0
        nodes.append({'name': f'P{index + 1}', 'num': index + 2,
            'blocklyType': 'wayPoint', 'global': False, 'r': r,
            'joint': joint, 'pose': pose, 'enabled': True, 'parent_number': 1,
            'Frame': work['name'], 'Tool': tool['name'], 'speed': 100})
        mapping.append({'phase': phase, 'index': point_index,
                        'joint_deg': q, 'program_num': index + 2})
    payload = ('\r\n'.join(json.dumps(n, separators=(',', ':'), ensure_ascii=False,
                                        allow_nan=False) for n in nodes) + '\r\n').encode('utf-8')
    return payload, mapping, maximum_quantization


def _error(first, last):
    return max(abs(a - b) for a, b in zip(first, last))


def _name_matches(name, stem):
    # The controller may add an ID prefix, upload timestamp and a second .txt.
    return bool(re.fullmatch(r'(?:[1-9][0-9]{0,2}_)?' + re.escape(stem) +
                            r'(?:[0-9]{2}_[0-9]{2}_[0-9]{2})?(?:\.txt){1,2}', name))


def execute(client, program, checked, program_path, cancelled, on_point, mark_started):
    validate(program, client.require())
    cfg = client.config
    phase_index = checked.get('phase_index')
    motion_program = program_for_execution(program, phase_index)
    phase_scope = {} if phase_index is None else {'phase_index':phase_index}
    teaching = cfg.execution_mode == 'teach_replay'
    mode = 'teach_replay' if teaching else MODE
    run_speed = 100 if teaching else cfg.speed_percent
    summary = {'mode': mode, 'blend_r': None if teaching else cfg.blend_percent,
        'blend_unit': 'percent_coefficient', 'host_batch_boundaries': 0,
        'whole_program_preloaded': False, 'all_original_targets_sent': False,
        'all_intermediate_arrivals_individually_verified': False,
        'feedback_verified_endpoints': 0, 'sent_targets': 0,
        'program_speed_percent': run_speed, 'node_speed_percent': 100,
        'lookahead_kind': 'entire_controller_program',
        'lookahead_requested_s_ignored': cfg.lookahead_s,
        'blended_path_geometry_verified': False,
        'limitations': 'Approach and final r=0; interior blend may cut corners. '
            'No host-imposed batch stops. Controller may still slow/stop at reversals, '
            'singularities or discontinuities. Command acceptance is not arrival. '
            'No automatic replay. Joint-file resolution is 0.001 degree.'}
    client.last_connected_summary = summary

    def stopped():
        if cancelled():
            raise RobotError('整段连续收到停止；不启动、续发或自动重发')

    def read_run():
        with client.lock:
            code, run = client.require().rm_get_program_run_state()
        check(code, 'controller program state')
        if type(run.get('run_state')) is not int or run['run_state'] not in (0, 1, 2):
            raise RobotError('控制器程序状态无效；不能当作已结束')
        return run

    def frames():
        values = []
        with client.lock:
            for name in ('rm_get_current_tool_frame', 'rm_get_current_work_frame'):
                code, frame = getattr(client.require(), name)()
                check(code, name)
                frame_matrix(frame)
                values.append(frame)
        return values

    def emit(state, stage, mapping=None, **detail):
        callback = getattr(client, 'motion_feedback', None)
        if callback:
            target = mapping['joint_deg'] if mapping else motion_program['phases'][0]['waypoints_deg'][0]
            callback(dict(state, motion_progress={
                'phase': mapping['phase'] if mapping else motion_program['phases'][0]['name'],
                'index': mapping['index'] if mapping else 0,
                'execution_mode': mode, 'stage': stage,
                'api_speed_percent': cfg.speed_percent, 'blend_r': None if teaching else cfg.blend_percent,
                'target_joint_deg': target, 'maximum_target_error_deg': _error(state['joint'], target),
                'command_acceptance_is_not_arrival': True,
                'controller_joint_max_speed_acc': client._keypoint_dynamics,
                **detail}))

    stopped()
    if read_run()['run_state'] != 0:
        raise RobotError('控制器有正在运行或暂停的程序；未上传或启动新程序')
    tool, work = frames()
    if teaching:
        from .continuous_curve_audit import prepare
        from .continuous_joint_plan import payload as make_payload, save
        initial = client.verified_feedback()['state']
        emit(initial, 'planning_continuous_curve')
        velocity, acceleration = client._keypoint_dynamics
        def curve_progress(detail):
            emit(initial, detail['stage'], checked_curve_samples=detail['checked_curve_samples'],
                 checked_edge=detail['edge'], curve_edges=detail['edges'])
        plan = prepare(program, program_path, velocity, acceleration,
            speed_percent=cfg.speed_percent, jerk_deg_s3=cfg.plan_jerk_deg_s3,
            entry_joint_deg=vector(initial['joint'],7,'actual replay first sample'),
            cancel=cancelled, progress=curve_progress, **phase_scope)
        payload, serialization = make_payload(plan, cancelled)
        mapping = [dict(phase=p['name'], index=i, joint_deg=q)
                   for p in motion_program['phases'] for i, q in enumerate(p['waypoints_deg'])]
        quantization = serialization['maximum_serialization_error_deg']
        summary.update(plan_summary=plan['summary'], curve_audit=plan['curve_audit'],
            fixed_period_s=plan['period_s'], period_evidence=plan['period_evidence'],
            original_targets_preserved=True, controller_replay_speed_percent=100,
            selected_speed_applied_in_time_plan_once=True,
            first_sample_source='fresh_independently_compared_actual_joint_feedback',
            first_sample_joint_deg=plan['knots'][0]['joint_deg'],
            first_sample_feedback_tolerance_deg=REPLAY_START_FEEDBACK_TOLERANCE_DEG,
            **serialization,
            limitations='C2 planned reference, all original knots retained at sample ticks. '
                'Reversals may require slowing/stopping. 0.001deg quantization. '
                'Sampled curve model audit is not continuous collision or dynamic tracking proof. '
                'No physical tracking accuracy or playback-time acceptance test yet.')
        import uuid
        folder = Path(program_path).parent / 'continuous_plans' / (time.strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:8])
        saved_plan = save(plan, folder, cancelled)
        summary['continuous_plan_path'] = saved_plan['plan_path']
    else:
        payload, mapping, quantization = build(motion_program, Path(program_path).parent / 'models/physical_model.urdf',
                                             tool, work, cfg.blend_percent, cancelled)
    digest = hashlib.sha256(payload).hexdigest()
    stem = ('CBT_' if teaching else 'CBP_') + digest[:16]
    archive = Path(program_path).parent / 'controller_programs' / (stem + '.txt')
    archive.parent.mkdir(exist_ok=True)
    if archive.exists():
        if archive.read_bytes() != payload:
            raise RobotError('已存的整段程序文件内容不匹配；未覆盖或启动')
    else:
        with archive.open('xb') as stream:
            stream.write(payload)
    summary.update(program_sha256=digest, serialized_targets=len(mapping),
        maximum_serialization_error_deg=quantization, current_tool=tool, current_work=work,
        frames_changed_by_application=False, generated_program_path=str(archive))
    before = client.healthy_powered()
    emit(before, 'preloading_program')
    # Python parses this read-only catalog; do not use the SDK's C catalog
    # parser, which has crashed on this controller's long program list.
    catalog = query_program_catalog(cfg.ip, cfg.port, should_stop=cancelled)
    occupied = {row['id'] for row in catalog}
    slot = next((i for i in range(100, 0, -1) if i not in occupied), None)
    if slot is None:
        raise RobotError('控制器程序库已满；未覆盖现有程序，请在官方示教器整理程序库')
    summary['controller_program_id'] = slot
    with tempfile.TemporaryDirectory(prefix='cleanbot_program_') as folder:
        path = Path(folder) / (stem + '.txt')
        path.write_bytes(payload)
        request = project_request(path, slot, run_speed, 1) if teaching else project_request(path, slot, run_speed)
        with client.lock:
            stopped()
            arm = client.require()
            timeout_setter = getattr(arm, 'rm_set_timeout', None)
            adjusted_timeout = teaching and callable(timeout_setter)
            if adjusted_timeout:
                summary['upload_receive_timeout_ms'] = max(cfg.sdk_timeout_ms, 10000)
                timeout_setter(summary['upload_receive_timeout_ms'])
            try:
                code, line = arm.rm_send_project(request)
            finally:
                if adjusted_timeout:
                    timeout_setter(cfg.sdk_timeout_ms)
        summary.update(upload_return_code=code, upload_error_line=line)
        if code != 0:
            if code in (-1, -2, -3):
                raise RobotError(f'整段程序上传通信失败或响应超时：SDK={code}，附带行字段={line}；'
                    '通信未完成时该行字段不能认定坏行/长度错误；保存结果未确认，未启动，不自动重发')
            raise RobotError(f'整段程序上传/格式校验失败：SDK={code}，工程行={line}；'
                             '尚未启动运动，不自动改用分批或重发')
    summary.update(whole_program_preloaded=True, all_original_targets_sent=True,
                   sent_targets=len(mapping))
    stopped()
    # Re-read the catalog to bind the chosen slot to this exact generated name.
    catalog = query_program_catalog(cfg.ip, cfg.port, should_stop=cancelled)
    saved = [row for row in catalog if row['id'] == slot]
    if len(saved) != 1 or not _name_matches(saved[0]['trajectory_name'], stem):
        raise RobotError('上传后的控制器程序编号/名称未匹配；未启动运动')
    summary['controller_program_name'] = saved[0]['trajectory_name']
    if frames() != [tool, work]:
        raise RobotError('准备期间控制器坐标系改变；未启动运动')
    before = client.healthy_powered()
    def check_start(state):
        expected = plan['knots'][0]['joint_deg'] if teaching else checked['start_joint_deg']
        tolerance = REPLAY_START_FEEDBACK_TOLERANCE_DEG if teaching else cfg.start_tolerance_deg
        error = _error(state['joint'], expected)
        if error > tolerance:
            raise RobotError(('示教复现首样本与实际反馈不一致' if teaching else '整段预载期间机械臂起点改变')+
                f'：最大差={error:.6f}°，允许反馈差={tolerance:.6f}°；请重新准备，未启动运动、不自动重发')
    check_start(before)
    if read_run()['run_state'] != 0:
        raise RobotError('预载期间其他程序启动/暂停；未启动运动')
    with client.lock:
        stopped()
        active = client.require().rm_get_arm_current_trajectory()
        check(active.get('return_code'), 'program start planning state')
        if active.get('trajectory_type') != 0:
            raise RobotError('预载期间机械臂开始其他运动；未启动程序')
        if teaching:
            # Last read immediately before the explicit run, within the shared
            # SDK lock. No stale seed or pre-upload feedback authorizes replay.
            check_start(client.verified_feedback()['state'])
        # Set before the call: timeout is an unknown dispatch outcome.
        client._connection_queue_pending = True
        mark_started()
        check(client.require().rm_set_program_id_run(slot, run_speed, 0),
              f'启动整段程序 ID={slot}')

    started = time.monotonic()
    timeout = phase_timeout(client, before['joint'], [row['joint_deg'] for row in mapping])
    if teaching:
        timeout = max(timeout, 2 * plan['duration_s'] + 30)
    final = mapping[-1]
    active_seen = False
    stable = 0
    last_progress = started
    progress_q = before['joint']
    while True:
        stopped()
        state = client.healthy_powered()
        run = read_run()
        with client.lock:
            active = client.require().rm_get_arm_current_trajectory()
        check(active.get('return_code'), 'controller program planning state')
        kind = active.get('trajectory_type')
        if type(kind) is not int or kind < 0:
            raise RobotError('整段程序规划反馈无效；不能当作已空闲')
        if run['run_state'] in (1, 2):
            if run.get('id') != slot:
                raise RobotError('其他控制器程序占用运行；不自动续跑')
            active_seen = True
        elif active_seen and run.get('id') not in (0, slot):
            raise RobotError('控制器运行程序编号改变；不能确认原程序完成')
        if run.get('err_num', 0):
            raise RobotError('控制器程序报告运行错误：' + str(run))
        if run['run_state'] == 2:
            raise RobotError('控制器程序暂停；结束本次任务，不自动恢复')
        if _error(state['joint'], progress_q) > .05:
            last_progress = time.monotonic()
            progress_q = list(state['joint'])
        now = time.monotonic()
        nearest = min(range(len(mapping)), key=lambda i: _error(state['joint'], mapping[i]['joint_deg']))
        distance = _error(state['joint'], final['joint_deg'])
        emit(state, 'executing_program', mapping[nearest],
             controller_program_id=slot, controller_program_run_state=run,
             controller_trajectory_type=kind, nearest_original_point_one_based=nearest + 1,
             nearest_original_joint_error_deg=_error(state['joint'], mapping[nearest]['joint_deg']),
             final_target_error_deg=distance, elapsed_s=round(now - started, 3), timeout_s=round(timeout, 3))
        stable = stable + 1 if active_seen and run['run_state'] == 0 and kind == 0 and distance <= cfg.target_tolerance_deg else 0
        if stable >= 3:
            with client.lock:
                stopped()
                client._connection_queue_pending = False
            summary.update(feedback_verified_endpoints=1, completed=True, elapsed_s=now - started)
            if on_point:
                on_point(final['phase'], final['index'], state)
            # Remove only this temporary controller program after verified idle
            # completion. The local generated file and run journal are retained.
            # A cleanup failure does not turn a completed motion into a replay.
            try:
                if not cancelled() and callable(getattr(client.require(), 'rm_delete_program_trajectory', None)):
                    catalog = query_program_catalog(cfg.ip, cfg.port, should_stop=cancelled)
                    owned = [row for row in catalog if row['id'] == slot and
                             _name_matches(row['trajectory_name'], stem)]
                    if len(owned) == 1:
                        with client.lock:
                            stopped()
                            check(client.require().rm_delete_program_trajectory(slot), 'delete completed temporary program')
                        summary['temporary_controller_program_deleted'] = True
                    else:
                        summary['cleanup_warning'] = '编号/名称已改变，未删除；已完成运动不会重发'
            except Exception as error:
                summary['cleanup_warning'] = str(error)
            return summary
        if not active_seen and now - started > 10:
            raise RobotError(f'整段程序启动未确认：ID={slot}；运行状态={run}；不自动重发')
        if active_seen and now - last_progress > 5 and distance > cfg.target_tolerance_deg:
            raise RobotError(f'整段程序超过5s无关节进展：ID={slot}，运行状态={run}，'
                             f'最近目标={nearest + 1}，末点误差={distance:.4f}°；不自动重发')
        if now - started > timeout:
            raise RobotError(f'整段程序完成确认超时：ID={slot}，末点误差={distance:.4f}°；不自动重发')
        time.sleep(cfg.poll_s)
