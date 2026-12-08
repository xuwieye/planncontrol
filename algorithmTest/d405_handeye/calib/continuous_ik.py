"""⑥ offline continuation using the same local solver as ⑧ contact rebuild."""
from collections import defaultdict
import time

import numpy as np

from calib import ik_constraints as ik
from calib import joint_preference as joints
from cleanbot_hardware import rxr75_singularity as singular
from cleanbot_hardware.contact_ik import _continue_point, _pose_error
from cleanbot_hardware.continuous_curve_audit import audit as audit_curve
from cleanbot_hardware.continuous_joint_plan import build
from cleanbot_hardware.editor_program import CONTINUOUS_IK_MODE as MODE
from utils.transforms import pose_to_matrix


PREFERRED_ELBOW_DEG = 25.
_FK_MM = .02
_FK_DEG = .02


def _branches(low, high, previous, linked):
    """Stay on the incoming J4 branch; for the first point try the other too."""
    q4 = float(np.rad2deg(previous[3]))
    sides = [-1, 1] if q4 <= 0 else [1, -1]
    for side in sides[:1] if linked else sides:
        safe_low, safe_high = low.copy(), high.copy()
        margin = np.deg2rad(singular.ANGLE_MARGIN_DEG)
        if side < 0:
            safe_high[3] = min(safe_high[3], -margin)
        else:
            safe_low[3] = max(safe_low[3], margin)
        if np.any(safe_low >= safe_high):
            continue
        if side < 0:
            preferred_low, preferred_high = safe_low.copy(), safe_high.copy()
            # Favor a bent elbow with room at the lower stop too. If we have
            # already taken a safe solution outside the preferred corridor,
            # move the preference back gradually instead of jumping branches.
            preferred_low[3] = max(low[3], min(low[3] + np.deg2rad(3.79), previous[3] + np.deg2rad(.5))
                                   if linked else low[3] + np.deg2rad(3.79))
            preferred_high[3] = min(safe_high[3], np.deg2rad(max(-PREFERRED_ELBOW_DEG, q4 - .5)
                                     if linked else -PREFERRED_ELBOW_DEG))
            if np.all(preferred_low < preferred_high):
                yield preferred_low, preferred_high
        yield safe_low, safe_high


def _weight_arguments(policy, initial):
    if not policy['enabled']:
        return {}
    w = np.asarray(policy['weights'])
    # Apply the configured relative preference as a mild bias. No axis
    # becomes effectively free, and the soft J1 anchor cannot dominate
    # the continuity objective when very large weights were entered.
    scale = max(w.max(), 1.)
    weight = .85 + .15 * np.sqrt(w / scale)
    anchor = .04 * np.sqrt(w[0] / scale * policy['j1_anchor_weight'] / (1. + policy['j1_anchor_weight']))
    return {'joint_weights': weight, 'joint_anchor': (np.deg2rad(initial[0]), anchor)}


def _step_intervals(low, high, previous, max_step_rad):
    for branch_low, branch_high in _branches(low, high, previous, True):
        lower = np.maximum(branch_low, previous - max_step_rad)
        upper = np.minimum(branch_high, previous + max_step_rad)
        if np.all(lower < upper):
            yield lower, upper


def _retry_scope(target, counts):
    if target is None:
        return None
    if not isinstance(target, (tuple, list)) or len(target) != 2 or any(type(i) is not int for i in target):
        raise ValueError('二次处理需要有效的段号和点号')
    segment, index = target
    if not 0 <= segment < len(counts) or not 0 <= index < counts[segment]:
        raise ValueError('二次处理选点已不在当前轨迹中')
    return dict(target=dict(segment=segment, index=index),
                window=dict(segment=segment, start_index=max(0, index - 2),
                            end_index=min(counts[segment] - 1, index + 1)),
                scope='full_path_recheck')


def _add_retry_seeds(references, previous, low, high):
    for axis in (3, 5, 6):
        for offset in (-12., 12.):
            guess = previous.copy()
            guess[axis] += offset
            guess = np.clip(guess, low, high)
            if not any(np.allclose(guess, original, rtol=0, atol=1e-8) for original in references):
                references.append(guess)


def _prior_candidate(row, nominal, tool, tolerance, position_reference, *, tested, allow_new_bounds=False):
    if (row.get('ik_ok') is not True
            or (tested and not all(row.get(flag) is True for flag in ('point_checked', 'edge_checked')))
            or row.get('position_reference') != position_reference
            or (not allow_new_bounds and row.get('tolerance') != tolerance)):
        return None
    try:
        old_nominal = np.asarray(row.get('nominal_T_base_from_flange'), float)
        if old_nominal.shape != nominal.shape or not np.allclose(old_nominal, nominal, atol=1e-9, rtol=0.):
            return None
        q = ik.vector(row.get('joint_deg'), 7, '先前关节候选')
        delta = ik.vector(row.get('offset_xyz_mm_rpy_deg'), 6, '先前候选偏差')
    except (TypeError, ValueError):
        return None
    low = np.r_[tolerance['xyz_min_mm'], tolerance['rpy_min_deg']]
    high = np.r_[tolerance['xyz_max_mm'], tolerance['rpy_max_deg']]
    if np.any(delta < low - 1e-7) or np.any(delta > high + 1e-7):
        return None
    return q, ik.candidate_matrix(nominal, tool, delta, position_reference), delta


def _tilt_search_ranges(tolerance):
    """Keep the 30 degree continuation target during a wider tilt search."""
    narrow = dict(tolerance, rpy_min_deg=tolerance['rpy_min_deg'].copy(),
                  rpy_max_deg=tolerance['rpy_max_deg'].copy())
    for axis in (0, 1):
        low, high = narrow['rpy_min_deg'][axis], narrow['rpy_max_deg'][axis]
        if low <= 30. and high >= -30.:
            narrow['rpy_min_deg'][axis] = max(low, -30.)
            narrow['rpy_max_deg'][axis] = min(high, 30.)
    return (tolerance,) if narrow == tolerance else (narrow, tolerance)


def _nearby_offsets(tolerance, centers):
    lower = np.r_[tolerance['xyz_min_mm'], tolerance['rpy_min_deg']]
    upper = np.r_[tolerance['xyz_max_mm'], tolerance['rpy_max_deg']]
    seen = set()
    for radius in (0., 4., 8., 15., 25., 40.):
        steps = ((0, 0.),) if radius == 0. else tuple(
            (axis, sign * radius) for axis in (3, 4, 5) for sign in (-1, 1))
        for center in centers:
            for axis, change in steps:
                candidate = np.array(center, dtype=float)
                candidate[axis] += change
                candidate = np.clip(candidate, lower, upper)
                key = tuple(np.round(candidate, 7))
                if key not in seen:
                    seen.add(key)
                    yield candidate


def build_reference_curve(rows, cancel):
    phases = []
    for row in rows:
        name = f'segment_{row["segment"] + 1}'
        if not phases or name != phases[-1]['name']:
            phases.append({'name': name, 'waypoints_deg': []})
        phases[-1]['waypoints_deg'].append(row['joint_deg'])
    # Representative C2 curve, independent of live controller speed limits.
    # The separate joint-box proof covers the documented angular regions for
    # all monotone retimings; the SDK checks this particular offline shape.
    return build({'phases': phases}, [180.] * 7, [600.] * 7, speed_percent=40,
                 sample_period_s=.02, cancel=cancel)


def _interpolation(rows, backend, stop, progress, cancel, phase_seconds):
    if len(rows) == 1:
        return {'passed': True, 'checked_curve_samples': 0, 'total_curve_edges': 0, 'period_s': .02}
    started = time.perf_counter()
    plan = build_reference_curve(rows, cancel)
    phase_seconds['reference_curve_build'] += time.perf_counter() - started

    class GuardedModel:
        def point_cloud_sample_count(self, velocity):
            test=getattr(backend, 'point_cloud_sample_count', None)
            return test(velocity) if test else 1

        def check_state(self, q):
            stop()
            # The shared curve audit also tests millidegree file quantization;
            # the unrounded control boxes are checked separately.
            singular.check_state(backend.algo, q, numerical_tolerance=.00075)
            backend.check_state(q)

    def emit(data):
        if progress:
            progress(85 + int(14 * (data['edge'] + 1) / max(1, data['edges'])),
                     f'⑥连续重解：检查插值路径 {data["edge"] + 1}/{data["edges"]} 条边')

    started = time.perf_counter()
    try:
        result = audit_curve(plan, GuardedModel(), cancel=cancel, progress=emit)
    finally:
        phase_seconds['reference_curve_checks'] += time.perf_counter() - started
        stop()
    if getattr(backend,'point_cloud',None) is not None:result['point_cloud_checked']=True
    return dict(result, period_s=plan['period_s'], scheduled_samples=plan['sample_count'],
                reference_speed_percent=plan['speed_percent'], total_curve_edges=len(plan['edges']))


def solve_continuous(payload, seed, backend, spec, *, budget, multiple_seeds, joint_preference,
                     progress, cancel, first_solution=None, policy_reference=None,
                     max_segment_step_deg=singular.MAX_SEGMENT_STEP_DEG, retry_target=None, reuse_rows=None,
                     point_only=False, verify_rows=None, registered_seed=None, candidate_rows=None,
                     optimize_path=False):
    """Solve every original point and certify adjacent paths only in path modes."""
    started = time.perf_counter()
    phase_seconds = defaultdict(float)
    budget = ik.validate_budget(budget)
    max_segment_step_deg = singular.validate_max_segment_step_deg(max_segment_step_deg)
    policy = joints.validate(joint_preference)
    if joint_preference is None:
        policy['enabled'] = False
    initial = ik.vector(seed, 7, '初始关节种子（deg）')
    policy_seed = initial if policy_reference is None else ik.vector(policy_reference, 7, '关节偏好参考')
    if np.any(initial < backend.low) or np.any(initial > backend.high):
        raise ValueError('初始关节种子超出模型关节范围，请核对单位')
    low = np.deg2rad(backend.low + 3.21)
    high = np.deg2rad(backend.high - 3.21)
    if policy['enabled'] and policy['j1_max_deviation_deg'] is not None:
        band = policy['j1_max_deviation_deg'] + 1e-6
        low[0] = max(low[0], np.deg2rad(policy_seed[0] - band))
        high[0] = min(high[0], np.deg2rad(policy_seed[0] + band))
    if np.any(low >= high):
        raise ValueError('配置的关节限制没有可用于连续重解的区间')
    counts = [len(s['poses']) for s in payload['segments']]
    secondary_retry = _retry_scope(retry_target, counts)
    window = secondary_retry['window'] if secondary_retry else None
    total = sum(counts)
    verify_only = verify_rows is not None
    if verify_only and (point_only or window is not None or first_solution is not None or reuse_rows is not None
            or not isinstance(verify_rows, (tuple, list)) or len(verify_rows) != total):
        raise ValueError('路径测试需要当前轨迹的完整逐点关节解')
    if reuse_rows is not None and (window is None or first_solution is not None or
            not isinstance(reuse_rows, (tuple, list)) or len(reuse_rows) != total):
        raise ValueError('局部重解需要与当前轨迹匹配的完整连续重解结果')
    if candidate_rows is not None and (verify_only or reuse_rows is not None or registered_seed is not None
            or not isinstance(candidate_rows, (tuple, list)) or len(candidate_rows) != total):
        raise ValueError('容差复用需要与当前轨迹匹配的逐点结果')
    if optimize_path and (candidate_rows is None or point_only or first_solution is not None):
        raise ValueError('路径选解需要当前轨迹的一组逐点候选')
    spec = ik.validate_spec(spec, counts)
    step_overrides = spec.get('max_segment_step_deg_by_point', {})
    position_reference = spec['position_reference']
    tool = pose_to_matrix(payload['settings']['tcp_pose'])
    weights = _weight_arguments(policy, policy_seed)
    rows = []
    path_alternatives = {}
    previous = initial.copy()
    previous_point = None
    last_update = 0.
    retry_proposal = None

    def timed(stage, action, *args, **kwargs):
        before = time.perf_counter()
        try:
            return action(*args, **kwargs)
        finally:
            phase_seconds[stage] += time.perf_counter() - before

    def check_endpoint(q):
        singular.check_state(backend.algo, q)
        backend.check_state(q)

    def check_adjacent(first, last):
        singular.check_edge(first, last)
        backend.check_edge(first, last, check_singularity=True)

    def stop():
        if cancel and cancel():
            raise ValueError('⑥连续重解已取消；未运动')

    mapped = None
    if registered_seed is not None:
        if not point_only or window is not None or first_solution is not None:
            raise ValueError('配准复用用于当前轨迹的逐点逆解')
        from calib.registration_ik import candidates
        if progress:
            progress(0, '按首轮对应关节角并行求解当前配准轨迹')
        mapped, registration = timed('registration_parallel_solve', candidates, backend.arm, tool, registered_seed, cancel)

    for sid, segment in enumerate(payload['segments']):
        for index, item in enumerate(segment['poses']):
            stop()
            nominal = np.asarray(item['T_base_from_flange'], float)
            point_key = f'{sid}:{index}'
            tolerance = spec['points'].get(point_key, spec['default'])
            step_limit = step_overrides.get(point_key, max_segment_step_deg)
            max_step_rad = np.deg2rad(step_limit - .001)
            # Only the actual neighboring point may certify an incoming edge.
            incoming = np.asarray(rows[-1]['joint_deg']) if rows and rows[-1]['point_checked'] else None
            missing_incoming = bool(rows and incoming is None)
            seed_rad = np.deg2rad(previous)
            used = evaluations = 0
            endpoint_rejections = 0
            fallback = winner = None
            saw_step_rejection = False
            no_solution = '现有容差与求解种子下未找到可达解'
            reason = no_solution
            last_residual = None
            causes = {}
            previous_solution_rejection = None
            lookahead_candidate = None
            lookahead_tried = []
            lookahead_target = None
            if secondary_retry and secondary_retry['target'] == {'segment':sid,'index':index + 1}:
                lookahead_target = np.asarray(segment['poses'][index + 1]['T_base_from_flange'], float)
                next_key = f'{sid}:{index + 1}'
                lookahead_tolerance = spec['points'].get(next_key, spec['default'])
                lookahead_step_rad = np.deg2rad(step_overrides.get(next_key, max_segment_step_deg) - .001)
            base_row = dict(segment=sid, index=index, nominal_T_base_from_flange=nominal.tolist(),
                            position_reference=position_reference, tolerance=tolerance,
                            primary_seed_joint_deg=previous.tolist(),
                            primary_seed_source=({'kind': 'previous_checked_solution', **previous_point}
                                                 if previous_point else {'kind': 'initial_joint_seed'}))
            if index > 0:
                base_row['max_segment_step_deg'] = step_limit

            def prefer_linkable(row, joints_deg):
                nonlocal evaluations, lookahead_candidate, retry_proposal
                if point_only or lookahead_target is None or first_solution is not None:
                    return row
                if lookahead_candidate is None:
                    lookahead_candidate = row
                if any(np.max(np.abs(joints_deg - tested)) < .02 for tested in lookahead_tried):
                    return None
                lookahead_tried.append(joints_deg.copy())
                q_rad = np.deg2rad(joints_deg)
                for interval in _step_intervals(low, high, q_rad, lookahead_step_rad):
                    q, target, delta, count = timed('local_point_solve', _continue_point,
                        backend.arm, lookahead_target, tool, q_rad, interval,
                        lookahead_tolerance, position_reference, start=q_rad, stop=stop, **weights)
                    evaluations += count
                    next_joints = np.rad2deg(q)
                    actual = timed('official_fk', backend.fk, next_joints)
                    pe, re = _pose_error(target, actual)
                    tcp_error, _ = _pose_error(target @ tool, actual @ tool)
                    if max(pe, tcp_error) > _FK_MM or re > _FK_DEG:
                        continue
                    try:
                        joints.check_j1(next_joints, policy_seed, policy)
                        timed('endpoint_checks', check_endpoint, next_joints)
                        timed('edge_checks', check_adjacent, joints_deg, next_joints)
                    except (ValueError, RuntimeError):
                        stop()
                        continue
                    retry_proposal = (sid, index + 1, next_joints, target, delta)
                    row['secondary_retry_lookahead_passed'] = True
                    return row
                return lookahead_candidate if len(lookahead_tried) == 4 else None

            def assess(q, target, delta, kind):
                nonlocal reason, last_residual, fallback, saw_step_rejection, endpoint_rejections
                actual = timed('official_fk', backend.fk, q)
                pe, re = _pose_error(target, actual)
                tcp_error, _ = _pose_error(target @ tool, actual @ tool)
                mm_limit, deg_limit = (1., .2) if kind=='preserved_checked_contact_start' else (_FK_MM, _FK_DEG)
                if max(pe, tcp_error) > mm_limit or re > deg_limit:
                    last_residual = dict(flange_mm=pe, tcp_mm=tcp_error, rotation_deg=re)
                    return None
                row = dict(base_row, ik_ok=True, point_checked=False, edge_checked=False,
                           joint_deg=q.tolist(), selected_T_base_from_flange=target.tolist(),
                           offset_xyz_mm_rpy_deg=delta.tolist(), reference_kind=kind,
                           position_error_mm=pe, tcp_error_mm=tcp_error, rotation_error_deg=re,
                           nominal_tcp_error_mm=_pose_error(nominal @ tool, actual @ tool)[0])
                try:
                    joints.check_j1(q, policy_seed, policy)
                    timed('endpoint_checks', backend.check_state if point_only else check_endpoint, q)
                    row['point_checked'] = True
                    if point_only:
                        return row
                    if missing_incoming:
                        predecessor = rows[-1]
                        row['check_detail'] = dict(kind='missing_predecessor',
                                                   segment=predecessor['segment'], index=predecessor['index'])
                        raise ValueError('上一点未通过，不能跨过该点确认相邻连线')
                    if incoming is not None:
                        timed('edge_checks', singular.check_step, incoming, q, rows[-1]['segment'] == sid,
                              max_segment_step_deg=step_limit)
                        timed('edge_checks', check_adjacent, incoming, q)
                    row['edge_checked'] = True
                except (ValueError, RuntimeError) as error:
                    stop()
                    reason = str(error)
                    if not row['point_checked']:
                        endpoint_rejections += 1
                    row.update(reason=reason, failure_stage='incoming_edge' if row['point_checked'] else 'endpoint')
                    detail = getattr(error, 'check_detail', None)
                    if isinstance(detail, dict):
                        row['check_detail'] = detail
                        saw_step_rejection |= not point_only and detail.get('kind') == 'continuity_joint_step'
                    if isinstance(getattr(error, 'detail', None), dict):
                        row['restriction_collision'] = error.detail
                    if fallback is None or (row['point_checked'] and not fallback['point_checked']):
                        fallback = row
                    causes[reason] = causes.get(reason, 0) + 1
                    # A valid endpoint after a failed predecessor is still
                    # useful in diagnostics. No search can repair the gap here.
                    return row if missing_incoming and row['point_checked'] else None
                return prefer_linkable(row, q)

            def search(references, *, replace_rejected=False, search_tolerance=tolerance):
                nonlocal used, evaluations
                linked = previous_point is not None if point_only else incoming is not None
                for interval in _branches(low, high, seed_rad, linked):
                    for guess in references:
                        stop()
                        start = np.deg2rad(guess)
                        # Change the local objective as well as the starting guess.
                        # The original objective can converge back to a blocked pose.
                        reference = np.clip(start, *interval) if replace_rejected else seed_rad
                        q, target, delta, count = timed('local_point_solve', _continue_point,
                            backend.arm, nominal, tool, reference, interval, search_tolerance, position_reference,
                            start=start, stop=stop, **weights)
                        evaluations += count
                        rejected_before = endpoint_rejections
                        candidate = assess(np.rad2deg(q), target, delta, 'local_continuation')
                        if candidate is not None:
                            return candidate
                        if point_only and not replace_rejected and endpoint_rejections > rejected_before:
                            # The official solver seeded at this same pose can
                            # immediately return the same colliding solution.
                            continue
                        if budget is None or used < budget:
                            used += 1
                            code, official = timed('official_ik', backend.solve,
                                                   np.rad2deg(reference if replace_rejected else q), target)
                            stop()
                            if code == 0:
                                official = ik.vector(official, 7, '官方IK关节解')
                                candidate = assess(official, target, delta, 'official_fallback')
                                if candidate is not None:
                                    return candidate
                            else:
                                label = f'官方逆解返回码 {code}'
                                causes[label] = causes.get(label, 0) + 1
                return None

            def explore_attitudes(hint):
                nonlocal used
                previous_delta = rows[-1].get('offset_xyz_mm_rpy_deg') if rows else None
                centers = [x for x in (hint[2] if hint is not None else None,
                            previous_delta, fallback['offset_xyz_mm_rpy_deg'] if fallback else None, np.zeros(6))
                           if x is not None]
                seeds = [previous] if hint is None or np.allclose(previous, hint[0]) else [previous, hint[0]]
                viable = []
                tried = [hint[0]] if hint is not None else []
                limit = used + 72
                if budget is not None:
                    limit = min(limit, budget)
                for offset in _nearby_offsets(tolerance, centers):
                    if used >= limit:
                        break
                    target = ik.candidate_matrix(nominal, tool, offset, position_reference)
                    for guess in seeds:
                        if used >= limit:
                            break
                        stop()
                        used += 1
                        code, q = timed('official_ik', backend.solve, guess, target)
                        if code != 0:
                            label = f'官方逆解返回码 {code}'
                            causes[label] = causes.get(label, 0) + 1
                            continue
                        q = ik.vector(q, 7, '姿态候选关节角')
                        if any(np.max(np.abs(q - old)) < .02 for old in tried):
                            continue
                        tried.append(q)
                        candidate = assess(q, target, offset, 'attitude_candidate')
                        if candidate is None:
                            continue
                        viable.append(candidate)
                        break
                    if len(viable) >= (6 if optimize_path else 3):
                        break
                if not viable:
                    return None
                def score(candidate):
                    q = np.asarray(candidate['joint_deg'])
                    delta = candidate['offset_xyz_mm_rpy_deg']
                    tilt = np.rad2deg(np.arccos(np.clip(
                        (nominal @ tool)[:3, 2] @ (np.asarray(candidate['selected_T_base_from_flange']) @ tool)[:3, 2],
                        -1., 1.)))
                    return (np.linalg.norm(delta[:3]), joints.cost(q, previous, policy_seed, policy), tilt)
                for candidate in viable:
                    candidate['attitude_selection_score'] = [float(value) for value in score(candidate)]
                    candidate['attitude_candidates_passed'] = len(viable)
                viable.sort(key=lambda candidate: candidate['attitude_selection_score'])
                if optimize_path:
                    path_alternatives[len(rows)] = viable[1:]
                return viable[0]

            in_retry_window = window is not None and sid == window['segment'] and window['start_index'] <= index <= window['end_index']
            pose_hint = None
            if candidate_rows is not None:
                prior = candidate_rows[len(rows)]
                if not isinstance(prior, dict) or (prior.get('segment'), prior.get('index')) != (sid, index):
                    raise ValueError('容差复用的关节候选与当前段号、点号不匹配')
                if prior.get('point_checked') is True:
                    pose_hint = _prior_candidate(prior, nominal, tool, tolerance, position_reference,
                                                 tested=False, allow_new_bounds=True)
                if pose_hint is not None and (not optimize_path or prior.get('failure_stage')!='interpolation'):
                    winner = assess(*pose_hint, 'revalidated_tolerance_candidate')
            if verify_only:
                prior = verify_rows[len(rows)]
                if not isinstance(prior, dict) or (prior.get('segment'), prior.get('index')) != (sid, index):
                    raise ValueError('路径测试的关节解与当前段号、点号不匹配')
                candidate = _prior_candidate(prior, nominal, tool, tolerance, position_reference, tested=False)
                if candidate is None:
                    raise ValueError(f'第{sid+1}段第{index+1}点的关节解与当前位姿或容差不一致')
                winner = assess(*candidate, 'frozen_point_solution')
                if winner is None and fallback is None and last_residual is not None:
                    reason = '现有关节解未通过正解复核'
            elif reuse_rows is not None:
                prior = reuse_rows[len(rows)]
                if not isinstance(prior, dict) or (prior.get('segment'), prior.get('index')) != (sid, index):
                    raise ValueError('局部重解前后的轨迹点号不匹配')
                if not in_retry_window and not missing_incoming:
                    candidate = _prior_candidate(prior, nominal, tool, tolerance, position_reference,
                                                 tested=not point_only)
                    if candidate is not None:
                        winner = assess(*candidate, 'revalidated_previous_solution')
                        if winner is None:
                            previous_solution_rejection = ({'reason': reason} if fallback is not None
                                                           else {'fk_residual': last_residual})
                            # A stale row is only a hint. Use fresh searches to
                            # classify an unresolved row and select diagnostics.
                            fallback, last_residual, reason = None, None, no_solution
                            causes.clear()
            if mapped is not None:
                q, target, delta = mapped[len(rows)]
                # Let the existing continuous search handle an unexpected jump.
                if incoming is None or rows[-1]['segment'] != sid or np.max(np.abs(q - incoming)) <= step_limit:
                    winner = assess(q, target, delta, 'registration_warm_start')
            fixed_first = first_solution is not None and not rows
            if retry_proposal is not None and retry_proposal[:2] == (sid, index):
                q, target, delta = retry_proposal[2:]
                retry_proposal = None
                winner = assess(q, target, delta, 'secondary_retry_lookahead')
            if not verify_only and winner is None and incoming is None and not rows:
                # Prefer the supplied pose only when it really matches the
                # closest nominal target (within FK roundoff). Otherwise
                # solve instead of spending the allowed XYZ range on framing.
                lo = np.r_[tolerance['xyz_min_mm'], tolerance['rpy_min_deg']]
                hi = np.r_[tolerance['xyz_max_mm'], tolerance['rpy_max_deg']]
                neutral = np.clip(np.zeros(6), lo, hi)
                target = ik.candidate_matrix(nominal, tool, neutral, position_reference)
                if fixed_first:
                    fixed = ik.vector(first_solution['joint_deg'], 7, '原接触段首个关节目标')
                    delta = ik.vector(first_solution['offset_xyz_mm_rpy_deg'], 6, '原首点容差偏移')
                    if np.any(delta < lo - 1e-7) or np.any(delta > hi + 1e-7):
                        raise ValueError('原接触段首点超出当前轨迹容差，请在⑥重解')
                    target = ik.candidate_matrix(nominal, tool, delta, position_reference)
                    reason = '原接触段首点未通过SDK正解复核'
                    winner = assess(fixed, target, delta, 'preserved_checked_contact_start')
                elif max(_pose_error(target @ tool, timed('official_fk', backend.fk, initial) @ tool)) <= _FK_MM:
                    winner = assess(initial, target, neutral, 'matching_initial_seed')

            if not verify_only and winner is None and not fixed_first:
                references = ik.seed_variants(previous, initial, backend.low, backend.high,
                                              multiple_seeds or in_retry_window, policy)
                if in_retry_window:
                    _add_retry_seeds(references, previous, np.rad2deg(low), np.rad2deg(high))
                if optimize_path and pose_hint is not None and not missing_incoming:
                    winner = explore_attitudes(pose_hint)
                    if winner is None and prior.get('failure_stage') == 'interpolation':
                        winner = assess(*pose_hint, 'revalidated_tolerance_candidate')
                search_ranges = _tilt_search_ranges(tolerance) if point_only or optimize_path else (tolerance,)
                for search_range in search_ranges:
                    if winner is not None:
                        break
                    winner = search(references, search_tolerance=search_range)
                if point_only and winner is None and endpoint_rejections:
                    alternatives = ik.seed_variants(previous, initial, backend.low, backend.high, True, policy)
                    _add_retry_seeds(alternatives, previous, np.rad2deg(low), np.rad2deg(high))
                    winner = search(alternatives[1:], replace_rejected=True)
                if winner is None and (optimize_path or (point_only and len(search_ranges) > 1)):
                    if (pose_hint is None and not missing_incoming) or point_only:
                        winner = explore_attitudes(pose_hint)
            if not verify_only and winner is None and saw_step_rejection:
                # Enforce the existing step limit during the solve, leaving
                # one millidegree for rounding at the joint targets.
                for lower, upper in _step_intervals(low, high, seed_rad, max_step_rad):
                    for guess in references:
                        stop()
                        q, target, delta, count = timed('local_point_solve', _continue_point,
                            backend.arm, nominal, tool, seed_rad, (lower, upper), tolerance, position_reference,
                            start=np.deg2rad(guess), stop=stop, **weights)
                        evaluations += count
                        winner = assess(np.rad2deg(q), target, delta, 'step_bounded_continuation')
                        if winner is not None:
                            break
                    if winner is not None:
                        break
            row = winner or lookahead_candidate or fallback
            if row is None:
                row = dict(base_row, ik_ok=False, point_checked=False, edge_checked=False, joint_deg=None,
                           selected_T_base_from_flange=None, offset_xyz_mm_rpy_deg=None,
                           reason=reason, failure_stage='ik', last_fk_residual=last_residual)
            row.update(ik_calls=used, solver_evaluations=evaluations, rejection_counts=causes)
            if point_only:
                row['endpoint_rejections'] = endpoint_rejections
            if previous_solution_rejection is not None:
                row['previous_solution_rejection'] = previous_solution_rejection
            if row['point_checked']:
                previous = np.asarray(row['joint_deg'])
                previous_point = dict(segment=sid, index=index)
            rows.append(row)
            now = time.monotonic()
            if progress and (now - last_update >= .25 or len(rows) == total):
                title = '逐点求解' if point_only else '路径测试' if verify_only else '连续重解'
                status = row['point_checked'] if point_only else row['edge_checked']
                progress(int(len(rows) * (99 if point_only else 85) / max(1, total)),
                         f'⑥{title} {len(rows)}/{total}；第{sid+1}段第{index+1}点'+
                         ('通过' if status else '未通过，可查看原因'))
                last_update = now

    stop()
    curve = None
    if not point_only and rows and all(row['edge_checked'] for row in rows):
        curve = _interpolation(rows, backend, stop, progress, cancel, phase_seconds)
        if not curve['passed'] and optimize_path:
            # A straight edge and its retimed curve have different geometry.
            # Try other verified candidates near the failed curve before
            # reporting failure, with the rest of the selected path fixed.
            failed = curve['failed_edge']
            repaired = False
            for row_index in (failed + 1, failed):
                for alternative in path_alternatives.get(row_index, ()):
                    stop()
                    original = rows[row_index]
                    trial = dict(original, **{key: alternative[key] for key in (
                        'joint_deg','selected_T_base_from_flange','offset_xyz_mm_rpy_deg','reference_kind',
                        'position_error_mm','tcp_error_mm','rotation_error_deg','nominal_tcp_error_mm',
                        'attitude_selection_score','attitude_candidates_passed')})
                    q = np.asarray(trial['joint_deg'])
                    if row_index + 1 < len(rows):
                        following = rows[row_index + 1]
                        target = np.asarray(following['joint_deg'])
                        try:
                            timed('edge_checks', singular.check_step, q, target,
                                  following['segment'] == trial['segment'],
                                  max_segment_step_deg=following.get('max_segment_step_deg',max_segment_step_deg))
                            timed('edge_checks', check_adjacent, q, target)
                        except (ValueError, RuntimeError):
                            stop()
                            continue
                    rows[row_index] = trial
                    candidate_curve = _interpolation(rows, backend, stop, progress, cancel, phase_seconds)
                    if candidate_curve['passed']:
                        curve = candidate_curve
                        repaired = True
                        break
                    rows[row_index] = original
                if repaired:
                    break
        if not curve['passed']:
            row = rows[curve['failed_edge'] + 1]
            row.update(edge_checked=False, failure_stage='interpolation',
                       reason=f'相邻插值路径未通过：{curve["reason"]}', interpolated_failure=curve)
            if 'check_detail' in curve:row['check_detail']=curve['check_detail']
    checked = 'point_checked' if point_only else 'edge_checked'
    failures = [{'segment': row['segment'], 'index': row['index'], 'stage': row.get('failure_stage'),
                 'reason': row['reason']} for row in rows if not row[checked]]
    boxes = []
    if not point_only and rows and not failures:
        before = time.perf_counter()
        angles = np.asarray([row['joint_deg'] for row in rows])
        boxes = [singular.check_box(angles[0], angles[0])]
        boxes.extend(singular.check_edge(a, b) for a, b in zip(angles[:-1], angles[1:]))
        phase_seconds['edge_checks'] += time.perf_counter() - before
    summary = dict(policy=singular.POLICY, passed=bool(boxes), angle_margin_deg=singular.ANGLE_MARGIN_DEG,
                   sdk_min_singular_value=singular.SDK_MIN_SINGULAR_VALUE,
                   checked_adjacent_edges=max(0, len(boxes) - 1),
                   closest_j4_deg=min((e for e, _ in boxes), default=None),
                   closest_shoulder_deg=min((s for _, s in boxes), default=None),
                   ik_missing_points=sum(not row['ik_ok'] for row in rows),
                   max_segment_step_deg=max_segment_step_deg, interpolation=curve)
    if step_overrides:
        summary['max_segment_step_deg_by_point'] = dict(step_overrides)
    if reuse_rows is not None:
        reused_points = sum(row.get('reference_kind') == 'revalidated_previous_solution' for row in rows)
        secondary_retry.update(reused_points=reused_points, resolved_points=total - reused_points)
    # Offline authoring input is a branch hint, not a required execution pose.
    # The first verified goal is the authored start; ⑧ checks actual ingress.
    first = rows[0]['joint_deg'] if rows and rows[0]['point_checked'] else initial.tolist()
    elapsed = time.perf_counter() - started
    if mapped is not None:
        mapped_points = sum(row.get('reference_kind') == 'registration_warm_start' and row['point_checked']
                            for row in rows)
        registration.update(mapped_points=mapped_points, fallback_points=total-mapped_points)
    retained = sum(row.get('reference_kind') == 'revalidated_tolerance_candidate' for row in rows)
    optimized = sum(row.get('reference_kind') == 'attitude_candidate' for row in rows)
    return dict(rows=rows, failures=failures, points=len(rows), ik_points=sum(row['ik_ok'] for row in rows),
                point_checked_points=sum(row['point_checked'] for row in rows), geometric_checks_passed=bool(boxes),
                ik_call_statistics=ik.call_statistics(rows), constraints=spec, seed_joint_deg=first,
                input_seed_joint_deg=initial.tolist(), joint_preference=policy, search_mode=MODE,
                joint_motion_statistics=joints.statistics(rows, initial, policy),
                solver_evaluations=sum(row['solver_evaluations'] for row in rows),
                continuous_validation=summary, elapsed_s=elapsed,
                timing=dict(solve_wall_seconds=elapsed, phase_seconds=dict(phase_seconds)),
                verification_mode='point_only' if point_only else 'existing_solutions' if verify_only else 'full',
                **({'endpoint_recovered_points':sum(row['point_checked'] and row['endpoint_rejections'] > 0
                                                     for row in rows)} if point_only else {}),
                **({'registration_warm_start':registration} if mapped is not None else {}),
                **({'candidate_selection':dict(retained_points=retained, searched_points=optimized,
                    path_optimized=optimize_path)} if candidate_rows is not None or optimized else {}),
                **({'secondary_retry':secondary_retry} if secondary_retry else {}),
                hardware_authorized=False, physical_motion_sent=False)
