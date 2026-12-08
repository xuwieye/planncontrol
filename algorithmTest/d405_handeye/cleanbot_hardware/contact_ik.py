"""Offline continuation of one contact phase from its checked geometry bundle."""
import json
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from calib.geometry_ik_audit import OfficialBackend, audit_scope
from calib.ik_constraints import candidate_matrix, geometry_key, spec_for
from calib.trajectory_document import flange_payload, load_geometry_document
from trajectory_editor.core import atomic_write

from . import editor_program
from .client import load_program
from .restriction_points import config_digest, empty_config


def _pose_error(target, actual):
    position_mm = 1000 * np.linalg.norm(target[:3, 3] - actual[:3, 3])
    rotation_deg = np.rad2deg(Rotation.from_matrix(target[:3, :3].T @ actual[:3, :3]).magnitude())
    return float(position_mm), float(rotation_deg)


def _continue_point(arm, nominal, tool, previous, bounds, tolerance, position_reference, *,
                    start=None, joint_weights=None, joint_anchor=None, stop=None):
    """Shared ⑥/⑧ local continuation. Returns a candidate for independent checks."""
    lower = np.r_[tolerance['xyz_min_mm'], tolerance['rpy_min_deg']]
    upper = np.r_[tolerance['xyz_max_mm'], tolerance['rpy_max_deg']]
    offset = np.clip(np.zeros(6), lower, upper)
    closest_nominal = candidate_matrix(nominal, tool, offset, position_reference)
    reference = closest_nominal @ tool
    seed = np.clip(previous if start is None else start, *bounds)
    weights = np.ones(len(previous)) if joint_weights is None else joint_weights
    anchor, anchor_weight = (0., 0.) if joint_anchor is None else joint_anchor
    joint_jacobian = np.diag(weights)
    anchor_jacobian = np.r_[anchor_weight, np.zeros(len(previous) - 1)]

    def joint_error(q):
        delta = weights * (q - previous)
        return np.r_[delta, anchor_weight * (q[0] - anchor)] if anchor_weight else delta

    def residual(q):
        if stop is not None:
            stop()
        _, point, z, _, _ = arm.fk(q, True, tool=tool)
        return np.r_[200 * (point - reference[:3, 3]), .12 * (z - reference[:3, 2]), .18 * joint_error(q)]

    def jacobian(q):
        _, _, _, point_jac, z_jac = arm.fk(q, True, tool=tool)
        blocks = [200 * point_jac, .12 * z_jac, .18 * joint_jacobian]
        if anchor_weight:blocks.append(.18 * anchor_jacobian)
        return np.vstack(blocks)

    result = least_squares(residual, seed, jac=jacobian, bounds=bounds, max_nfev=80,
                           ftol=1e-9, gtol=1e-9, xtol=1e-9)
    flange = arm.fk(result.x)
    offset[3:] = Rotation.from_matrix(nominal[:3, :3].T @ flange[:3, :3]).as_euler('xyz', degrees=True)
    if position_reference == 'flange':
        # Keep the TCP point fixed only if the corresponding flange stays within its bounds.
        offset[:3] = 1000 * (reference[:3, 3] - flange[:3, :3] @ tool[:3, 3] - nominal[:3, 3])
    bounded = np.clip(offset, lower, upper)
    selected = candidate_matrix(nominal, tool, bounded, position_reference)
    if np.allclose(bounded, offset, rtol=0, atol=1e-7) and _pose_error(selected @ tool, flange @ tool)[0] <= .02:
        return result.x, selected, bounded, result.nfev

    # Tight pose bounds can disallow the relaxed posture. Track the bounded pose
    # explicitly with the same local seed and the same joint limits.
    target_tcp = selected @ tool

    def exact_residual(q):
        if stop is not None:
            stop()
        actual = arm.fk(q) @ tool
        orientation = Rotation.from_matrix(target_tcp[:3, :3].T @ actual[:3, :3]).as_rotvec()
        return np.r_[200 * (actual[:3, 3] - target_tcp[:3, 3]), orientation, .001 * joint_error(q)]

    exact = least_squares(exact_residual, result.x, bounds=bounds, max_nfev=80,
                          ftol=1e-9, gtol=1e-9, xtol=1e-9)
    return exact.x, selected, bounded, result.nfev + exact.nfev


def rebuild(program_path, phase_index, output_root, *, expected_sha256, cancel=None, progress=None):
    """Produce a new audited program for the selected phase without controller I/O."""
    def check_cancel():
        if cancel and cancel():
            raise ValueError('离线重解已取消。')

    check_cancel()
    started = time.monotonic()
    program_path = Path(program_path).resolve()
    program, source_sha = load_program(program_path)
    if source_sha != expected_sha256 or program.get('schema') != editor_program.SCHEMA:
        raise ValueError('请选择当前已导入且有完整⑥检查包的关节程序。')
    phases = program['phases']
    if type(phase_index) is not int or not 0 <= phase_index < len(phases):
        raise ValueError('请选择要重解的接触段。')

    root = program_path.parent
    evidence = program['evidence']
    geometry = editor_program._asset(root, evidence['geometry'], evidence['geometry_sha256'])
    report_path = editor_program._asset(root, evidence['report'], evidence['report_sha256'])
    original = json.loads(report_path.read_text(encoding='utf-8'))
    models = root / 'models'
    model_sha = editor_program.model_hashes(models)
    if model_sha != original['model_sha256']:
        raise ValueError('重解所用模型与原检查包不一致。')
    doc = load_geometry_document(geometry)
    spec, reset = spec_for(doc)
    if reset or spec != original['constraints']:
        raise ValueError('名义几何和原报告的逐点容差不一致。请从⑥重新检查导出。')
    segment_ids = [index for index, segment in enumerate(doc.segments) if len(segment.xyz)]
    if [len(doc.segments[sid].xyz) for sid in segment_ids] != [len(p['waypoints_deg']) for p in phases]:
        raise ValueError('关节程序与名义几何的分段不同。请从⑥重新导出。')
    sid = segment_ids[phase_index]
    phase = phases[phase_index]
    old_rows = [row for row in original['rows'] if row['segment'] == sid]
    total = len(old_rows)

    doc.segments = [doc.segments[sid]]
    template = doc.metadata['geometry_template']
    if sid < len(template.get('segments', [])):
        template['segments'] = [template['segments'][sid]]
    spec['nominal_geometry_sha256'] = geometry_key(doc)
    spec['point_counts'] = [total]
    spec['points'] = {f'0:{index}': spec['points'][f'{sid}:{index}']
                      for index in range(total) if f'{sid}:{index}' in spec['points']}
    overrides = spec.pop('max_segment_step_deg_by_point', {})
    selected_overrides = {f'0:{index}': overrides[f'{sid}:{index}']
                          for index in range(1,total) if f'{sid}:{index}' in overrides}
    if selected_overrides:
        spec['max_segment_step_deg_by_point'] = selected_overrides
    doc.metadata['ik_constraints'] = spec
    payload = flange_payload(doc)
    settings = original['settings']
    restrictions = original.get('restriction_config', empty_config())
    from .point_cloud_collision import (
        ASSET, bound_scene, cloud_check_disabled, record_cloud_check, snapshot_reference,
    )
    cloud_disabled = cloud_check_disabled(original)
    scene = bound_scene(program, original, root, payload)
    # Old bundles did not carry a Base cloud. A new re-solve still audits
    # its declared ⑤ source, and a missing one does not opt out silently.
    ref = None
    run = Path(output_root).resolve() / (time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
    run.mkdir(parents=True)
    if scene is not None:
        asset = evidence['point_cloud']
        shutil.copy2(editor_program._asset(root, asset['path'], asset['sha256']), run / ASSET)
        editor_program._asset(run, asset['path'], asset['sha256'])
        ref = original['point_cloud_check']
    elif not cloud_disabled and payload.get('reference_cloud'):
        scene, ref = snapshot_reference(payload, geometry, run / ASSET, cancel)
    backend = OfficialBackend(models, settings, cancel, restriction_config=restrictions, point_cloud_scene=scene)

    from calib.continuous_ik import solve_continuous
    source_policy = original.get('joint_preference') or original.get('source_joint_preference')
    source_seed = original.get('source_joint_preference_seed_deg',
                               original.get('input_seed_joint_deg', original['seed_joint_deg']))
    step_limit = editor_program.max_segment_step_deg(original)
    if 'continuous_validation' not in original:
        geometry_limit = editor_program.geometry_max_segment_step_deg(payload)
        if geometry_limit is not None:
            step_limit = geometry_limit
    check = solve_continuous(payload, phase['waypoints_deg'][0], backend, spec, budget=16,
                             multiple_seeds=True, joint_preference=source_policy,
                             policy_reference=source_seed, first_solution=old_rows[0], cancel=cancel,
                             max_segment_step_deg=step_limit,
                             progress=(lambda percent, _message: progress(min(total, percent * total // 85), total))
                             if progress else None)
    rows = check['rows']
    if not check['geometric_checks_passed']:
        first = check['failures'][0]
        raise ValueError(f'第 {phase_index + 1} 段第 {first["index"] + 1} 点重解失败：{first["reason"]}。'
                         '请到⑥调整容差或首点种子，未替换原程序。')
    max_tcp_error = max(row['nominal_tcp_error_mm'] for row in rows)

    check_cancel()
    if (editor_program.digest(program_path) != source_sha
            or editor_program.digest(geometry) != evidence['geometry_sha256']
            or editor_program.digest(report_path) != evidence['report_sha256']
            or editor_program.model_hashes(models) != model_sha):
        raise ValueError('重解期间源检查包发生变化。请重新导入后再重解。')
    if 'point_cloud' in evidence:
        editor_program._asset(root, ASSET, evidence['point_cloud']['sha256'])
    source = run / 'nominal_geometry.json'
    atomic_write(source, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    before = float(np.max(np.abs(np.diff(phase['waypoints_deg'], axis=0)), initial=0.))
    after = float(np.max(np.abs(np.diff([row['joint_deg'] for row in rows], axis=0)), initial=0.))
    verified = backend.restrictions.summary()
    scope = audit_scope({'check_ground': True})
    scope.update(restriction_points_checked=verified['enabled'],
                 camera_collision_checked=verified.get('camera_enabled', False),
                 environment_boxes_checked=verified.get('enabled_box_count', 0) > 0,
                 singularity_checked=True, continuous_interpolation_checked=True, seed_to_first_checked=False)
    if 'enabled_cylinder_count' in verified:
        scope['environment_cylinders_checked']=verified['enabled_cylinder_count']>0
    receipt = dict(source_program_path=str(program_path), source_program_sha256=source_sha,
                   source_phase_index=phase_index, source_phase_name=phase['name'],
                   source_geometry_sha256=evidence['geometry_sha256'],
                   source_report_sha256=evidence['report_sha256'], points=total,
                   max_segment_step_deg=step_limit,
                   maximum_adjacent_joint_step_before_deg=before,
                   maximum_adjacent_joint_step_after_deg=after, maximum_nominal_tcp_error_mm=max_tcp_error,
                   closest_j4_deg=check['continuous_validation']['closest_j4_deg'])
    if selected_overrides:
        receipt['max_segment_step_deg_by_point'] = selected_overrides
    report = dict(check, schema=editor_program.REPORT_SCHEMA, source=str(source),
                  source_sha256=editor_program.digest(source), controller_connected=False,
                  physical_motion_sent=False, hardware_authorized=False, execution_ready=False,
                  settings=settings, model_sha256=model_sha, seed_source='checked_phase_first_joint',
                  audit_step_deg=.15, checked_states=backend.checked, check_scope=scope, tool_envelope=backend.tool_envelope,
                  restriction_config=restrictions, restriction_config_sha256=config_digest(restrictions),
                  restriction_check=verified, source_joint_preference=source_policy,
                  source_joint_preference_seed_deg=source_seed,
                  search_options={'max_segment_step_deg':step_limit},
                  limitations=[*original.get('limitations', []), '本次仅复核所选段的名义路径，未验证实机力控补偿后的位形。'],
                  contact_rebuild=receipt)
    if ref is not None:
        record_cloud_check(report, ref, backend.point_cloud.checked_states)
    elif cloud_disabled:
        report['search_options']['point_cloud_mode'] = 'disabled'
        report['point_cloud_review'] = {'status':'disabled'}
    report_path = run / 'ik_report.json'
    atomic_write(report_path, json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    check_cancel()
    path = editor_program.export(report_path, models)
    check_cancel()
    return dict(receipt, program_path=str(path), report_path=str(path.with_name('ik_report.json')),
                elapsed_s=time.monotonic() - started)
