"""Warm-start current-Base point IK from an earlier registered trajectory."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from calib.ik_constraints import candidate_matrix
from calib.reference_registration import validate_rigid_matrix
from calib.trajectory_document import classify, flange_payload, load_geometry_document
from cleanbot_hardware.editor_program import REPORT_SCHEMA
from cleanbot_hardware.point_cloud_collision import file_sha256, geometry_reference
from cleanbot_hardware.rxr75_singularity import ANGLE_MARGIN_DEG
from utils.transforms import pose_to_matrix


def _reference_identity(binding, record, *, path=None):
    digest = binding.get('expected_input_sha256') or record.get('raw_input_sha256')
    scale = {'mm': .001, 'm': 1.}.get(binding['input_unit'], record.get('raw_input_scale'))
    if path is not None and not record:
        reference = Path(binding['reference_cloud']).expanduser()
        actual = file_sha256(path.parent / reference)
        if digest is not None and digest != actual:
            raise ValueError('当前参考云已变化，请在⑤重新配准')
        digest = actual
    if not isinstance(digest, str) or len(digest) != 64 or scale not in (.001, 1.):
        raise ValueError('两轮轨迹都需要可核对的参考云文件摘要和单位')
    return digest, scale


def _match_trajectory(baseline, payload, transition, old_tcp, new_tcp, tcp_changed):
    old_segments, new_segments = baseline['segments'], payload['segments']
    if [len(s['poses']) for s in old_segments] != [len(s['poses']) for s in new_segments]:
        raise ValueError('首轮与当前轨迹的段数或点数不同')
    old_nominal = np.asarray([p['T_base_from_flange'] for s in old_segments for p in s['poses']])
    nominal = np.asarray([p['T_base_from_flange'] for s in new_segments for p in s['poses']])
    mapped_old = transition @ old_nominal
    corrections = []
    if tcp_changed:
        corrections.append(('preserve_tcp_pose', old_tcp @ np.linalg.inv(new_tcp)))
        if all(geometry['settings'].get('orientation_mode') == 'base_negative_z'
               for geometry in (baseline, payload)):
            # The fixed Base-Z generator retains the flange orientation.
            contact_shift = np.eye(4)
            contact_shift[:3, 3] = old_tcp[:3, 3] - new_tcp[:3, 3]
            corrections.append(('preserve_contact_and_flange_rotation', contact_shift))
    corrections.append(('preserve_flange_pose', np.eye(4)))
    for mode, correction in corrections:
        if np.allclose(nominal, mapped_old @ correction, atol=1e-6, rtol=0):
            return old_nominal, nominal, mode, correction
    raise ValueError('首轮与当前轨迹不符合配准和TCP变换，请核对原轨迹、点序与姿态生成方式')


def prepare(report_path, current_path, payload, spec, model_hashes, current_cloud, cancel):
    """Bind the first report and derive targets and per-point seeds in order."""
    report_path = Path(report_path).resolve()
    raw = report_path.read_bytes()
    old = json.loads(raw)
    if (old.get('schema') != REPORT_SCHEMA or old.get('model_sha256') != model_hashes
            or old.get('controller_connected') is not False or old.get('physical_motion_sent') is not False):
        raise ValueError('请选择同一机械臂模型在⑥生成的首轮离线IK报告')
    source = Path(old['source'])
    # A copied report and its geometry can be reused when their bytes still bind.
    adjacent = report_path.parent / source.name
    source = adjacent if adjacent.is_file() else source
    geometry = source.read_bytes()
    if hashlib.sha256(geometry).hexdigest() != old.get('source_sha256'):
        raise ValueError('首轮IK报告和绑定的名义轨迹内容不一致')
    baseline = json.loads(geometry)
    if classify(baseline) != 'flange_geometry':
        baseline = flange_payload(load_geometry_document(source))
    previous_binding = geometry_reference(baseline)
    current_binding = geometry_reference(payload)
    if previous_binding is None or current_binding is None:
        raise ValueError('首轮与当前轨迹都需要绑定⑤配准参考云')
    if _reference_identity(previous_binding, old.get('point_cloud_check') or {}) != _reference_identity(
            current_binding, current_cloud or {}, path=current_path):
        raise ValueError('首轮与当前轨迹的参考云文件或单位不同')
    old_tcp_pose = baseline['settings']['tcp_pose']
    new_tcp_pose = payload['settings']['tcp_pose']
    old_tcp = pose_to_matrix(old_tcp_pose)
    tool = pose_to_matrix(new_tcp_pose)
    tcp_changed = not np.allclose(old_tcp, tool, atol=1e-9, rtol=0)
    transition = (np.asarray(current_binding['T_current_base_from_reference'])
                  @ np.linalg.inv(previous_binding['T_current_base_from_reference']))
    old_poses, current_poses, mode, correction = _match_trajectory(
        baseline, payload, transition, old_tcp, tool, tcp_changed)
    rows = old.get('rows')
    if not isinstance(rows, list) or len(rows) != len(current_poses):
        raise ValueError('首轮IK报告缺少完整的逐点关节角')
    reframe_angles = not np.allclose(correction[:3, :3], np.eye(3), atol=1e-9, rtol=0)
    seed, targets, offsets = [], [], []
    position_reference = spec['position_reference']
    point_frame = tool if position_reference == 'tcp' else np.eye(4)
    for sid, segment in enumerate(payload['segments']):
        for index in range(len(segment['poses'])):
            if cancel and cancel():
                raise ValueError('配准复用逆解已取消')
            flat_index = len(seed)
            row = rows[flat_index]
            old_nominal, nominal = old_poses[flat_index], current_poses[flat_index]
            if ((row.get('segment'), row.get('index')) != (sid, index) or row.get('ik_ok') is not True
                    or not np.allclose(row['nominal_T_base_from_flange'], old_nominal, atol=1e-8, rtol=0)):
                raise ValueError(f'首轮报告第{sid+1}段第{index+1}点缺少匹配的关节解')
            q = np.asarray(row['joint_deg'], dtype=float)
            if q.shape != (7,) or not np.isfinite(q).all():
                raise ValueError('首轮IK报告的关节角无效')
            selected = transition @ validate_rigid_matrix(row['selected_T_base_from_flange']) @ correction
            delta = np.asarray(row['offset_xyz_mm_rpy_deg'], dtype=float).copy()
            if delta.shape != (6,) or not np.isfinite(delta).all():
                raise ValueError('首轮IK报告的位姿偏差无效')
            delta[:3] = ((selected @ point_frame)[:3, 3] - (nominal @ point_frame)[:3, 3]) * 1000
            if reframe_angles:
                delta[3:] = Rotation.from_matrix(nominal[:3, :3].T @ selected[:3, :3]).as_euler('xyz', degrees=True)
            tolerance = spec['points'].get(f'{sid}:{index}', spec['default'])
            delta = np.clip(delta, np.r_[tolerance['xyz_min_mm'], tolerance['rpy_min_deg']],
                            np.r_[tolerance['xyz_max_mm'], tolerance['rpy_max_deg']])
            seed.append(q)
            targets.append(candidate_matrix(nominal, tool, delta, position_reference))
            offsets.append(delta)
    if file_sha256(source) != old['source_sha256']:
        raise ValueError('读取期间首轮名义轨迹已变化')
    evidence = dict(source_report=str(report_path), source_report_sha256=hashlib.sha256(raw).hexdigest(),
                    source_geometry_sha256=old['source_sha256'], T_newBase_from_oldBase=transition.tolist(),
                    tcp_changed=tcp_changed, geometry_match=mode, first_tcp_pose_m_rad=old_tcp_pose,
                    current_tcp_pose_m_rad=new_tcp_pose)
    return np.deg2rad(seed), np.asarray(targets), np.asarray(offsets), evidence


def _solve_batch(arm, seed, target, tool, cancel):
    """Batched damped least-squares correction with the original elbow branch."""
    low = np.broadcast_to(arm.limits[:, 0] + np.deg2rad(3.21), seed.shape).copy()
    high = np.broadcast_to(arm.limits[:, 1] - np.deg2rad(3.21), seed.shape).copy()
    positive = seed[:, 3] > 0
    low[positive, 3] = max(low[0, 3], np.deg2rad(ANGLE_MARGIN_DEG))
    high[~positive, 3] = min(high[0, 3], -np.deg2rad(ANGLE_MARGIN_DEG))
    q = np.clip(seed, low, high)
    target_tcp = target @ tool
    transform = np.empty((len(q), 4, 4))
    joint_axes = np.empty((len(q), 7, 3))
    joint_positions = np.empty_like(joint_axes)
    rotation = np.broadcast_to(np.eye(4), transform.shape).copy()
    # Scale rotation like a position residual at a 250 mm lever.
    angular_weight = .25
    damping = np.eye(6) * 1e-6
    for _ in range(12):
        if cancel and cancel():
            raise ValueError('配准复用逆解已取消')
        transform[:] = np.eye(4)
        for index, (origin, axis, active) in enumerate(arm.steps):
            transform = transform @ origin
            if active:
                joint_positions[:, index] = transform[:, :3, 3]
                joint_axes[:, index] = transform[:, :3, :3] @ axis
                rotation[:, :3, :3] = Rotation.from_rotvec(q[:, index, None] * axis).as_matrix()
                transform = transform @ rotation
        tcp = transform @ tool
        translation_error = target_tcp[:, :3, 3] - tcp[:, :3, 3]
        angular_error = Rotation.from_matrix(
            target_tcp[:, :3, :3] @ tcp[:, :3, :3].transpose(0, 2, 1)).as_rotvec()
        converged = ((np.linalg.norm(translation_error, axis=1) < 5e-6)
                     & (np.linalg.norm(angular_error, axis=1) < np.deg2rad(.005)))
        if np.all(converged):
            break
        axes = joint_axes[~converged]
        levers = tcp[~converged, None, :3, 3] - joint_positions[~converged]
        jacobian = np.concatenate(
            (np.cross(axes, levers), angular_weight * axes), axis=2).transpose(0, 2, 1)
        transpose = jacobian.transpose(0, 2, 1)
        error = np.column_stack((translation_error[~converged], angular_weight * angular_error[~converged]))
        update = (transpose @ np.linalg.solve(jacobian @ transpose + damping, error[..., None]))[..., 0]
        largest = np.max(np.abs(update), axis=1, keepdims=True)
        update /= np.maximum(1., largest / np.deg2rad(5.))
        q[~converged] = np.clip(q[~converged] + update, low[~converged], high[~converged])
    return np.rad2deg(q)


def candidates(arm, tool, prepared, cancel=None):
    """Parallel numeric batches. SDK FK and all collision checks stay in the caller."""
    seeds, targets, offsets, evidence = prepared
    cores = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    workers = min(4, cores, max(1, len(seeds) // 64))
    if workers == 1:
        goals = _solve_batch(arm, seeds, targets, tool, cancel)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            slices = np.array_split(np.arange(len(seeds)), workers)
            futures = [pool.submit(_solve_batch, arm, seeds[chunk], targets[chunk], tool, cancel)
                       for chunk in slices]
            goals = np.concatenate([future.result() for future in futures])
    return list(zip(goals, targets, offsets)), dict(evidence, worker_count=workers)
