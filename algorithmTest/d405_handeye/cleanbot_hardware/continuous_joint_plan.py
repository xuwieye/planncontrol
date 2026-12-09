"""C2 joint interpolation and bounded retiming; no controller connection or IK.

Every original target is retained. Shared knot velocities are shape preserving;
accelerations are zero at knots. This is bounded quintic Hermite interpolation,
not an optimal minimum-jerk solver, Cartesian path planner or servo controller.
"""
import bisect
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .canfd_profile import MOTION_FREQUENCIES_HZ, profile
from .timed_joint_plan import _positive, _joint, target_digest

SCHEMA = 'cleanbot.continuous_joint_plan.v1'
# Current third-generation official pendant: slider unit ms, step=5,
# total=5*line_count, clip indices=time_ms/5. See docs/TEACH_REPLAY.md.
PERIOD_S = .005
PERIOD_EVIDENCE = 'current_controller_official_pendant_5ms_per_line'
PLAN_PERIODS_S = {profile(hz)['period_s']: hz for hz in MOTION_FREQUENCIES_HZ}


def _cancel(cancel):
    if cancel and cancel():
        raise ValueError('连续时间规划已取消；未运动')


def _split(control):
    """Half subdivision, arbitrary trailing dimensions, curve axis=1."""
    rows = [control]
    while rows[-1].shape[1] > 1:
        rows.append((rows[-1][:, :-1] + rows[-1][:, 1:]) / 2)
    left = np.stack([r[:, 0] for r in rows], axis=1)
    right = np.stack([r[:, -1] for r in rows[::-1]], axis=1)
    return np.concatenate([left, right], axis=0)


def derivative_bounds(control, durations):
    """Conservative analytic Bernstein convex-hull bounds, not sampled peaks.

    Three subdivisions tighten the hull. Differentiation precedes subdivision,
    so values remain in physical deg/s^k, without an extra factor of 2.
    """
    values = control
    result = []
    for order in (1, 2, 3):
        values = (6 - order) * np.diff(values, axis=1) / durations[:, None, None]
        sub = values
        for _ in range(3):
            sub = _split(sub)
        result.append(np.max(np.abs(sub.reshape(8, len(control), sub.shape[1], 7)), axis=(0, 2)))
    return result


def _controls(q, durations, stop, tangent_scale):
    slopes = np.diff(q, axis=0) / durations[:, None]
    velocity = np.zeros_like(q)
    if len(q) > 2:
        a, b = slopes[:-1], slopes[1:]
        same = (a * b) > 0
        # Bounded harmonic mean; <= min secant ensures ordered Bezier controls.
        harmonic = np.divide(2 * a * b, a + b, out=np.zeros_like(a), where=same)
        velocity[1:-1] = np.where(same,
            np.sign(a) * np.minimum(np.abs(harmonic), .8 * np.minimum(np.abs(a), np.abs(b))), 0)
    velocity *= np.asarray(tangent_scale)[:, None]
    velocity[list(stop)] = 0
    t = durations[:, None]
    control = np.stack([q[:-1], q[:-1] + t * velocity[:-1] / 5,
        q[:-1] + 2 * t * velocity[:-1] / 5,
        q[1:] - 2 * t * velocity[1:] / 5, q[1:] - t * velocity[1:] / 5, q[1:]], axis=1)
    return control, velocity


def _timing_limits(velocity_deg_s, acceleration_deg_s2, jerk_deg_s3, speed_percent, sample_period_s):
    if type(sample_period_s) not in (int,float) or sample_period_s not in PLAN_PERIODS_S:
        raise ValueError('连续曲线采样周期须为5、20或100ms')
    if type(speed_percent) is not int or not 1 <= speed_percent <= 100:
        raise ValueError('规划速度须为1～100整数')
    velocity = np.asarray(_positive(velocity_deg_s, '速度'), float)
    acceleration = np.asarray(_positive(acceleration_deg_s2, '加速度'), float)
    jerk = None
    if jerk_deg_s3 is not None:
        values = [jerk_deg_s3] * 7 if np.isscalar(jerk_deg_s3) else jerk_deg_s3
        jerk = np.asarray(_positive(values, '规划jerk'), float) * speed_percent / 100
    return velocity * speed_percent / 100, acceleration * speed_percent / 100, jerk


def _targets(program, entry_joint_deg=None):
    phases = copy.deepcopy(program.get('phases'))
    if not isinstance(phases, list) or not phases:
        raise ValueError('没有原始关节目标')
    targets, mapping = [], []
    if entry_joint_deg is not None:
        targets.append(_joint(entry_joint_deg)); mapping.append({'phase': 'actual_entry', 'index': -1})
    for phase in phases:
        if not isinstance(phase.get('name'), str) or not phase.get('waypoints_deg'):
            raise ValueError('轨迹段格式错误；不能删除空段')
        for i, q in enumerate(phase['waypoints_deg']):
            targets.append(_joint(q)); mapping.append({'phase': phase['name'], 'index': i})
    return phases, np.asarray(targets, float), mapping


def build(program, velocity_deg_s, acceleration_deg_s2, *, speed_percent=100,
          jerk_deg_s3=6000., entry_joint_deg=None, tangent_scale=None, cancel=None,sample_period_s=PERIOD_S):
    """Retime a C2 curve, with None disabling only the optional jerk bound."""
    v, a, j = _timing_limits(velocity_deg_s, acceleration_deg_s2, jerk_deg_s3, speed_percent, sample_period_s)
    period = float(sample_period_s)
    phases, q, mapping = _targets(program, entry_joint_deg)
    if len(q) < 2:
        raise ValueError('连续轨迹至少需要两个点')
    delta = np.abs(np.diff(q, axis=0))
    minimum_durations = [np.max(1.875 * delta / v, axis=1),
        np.max(np.sqrt((10 / math.sqrt(3)) * delta / a), axis=1), np.full(len(delta), period)]
    if j is not None:
        minimum_durations.append(np.max(np.cbrt(60 * delta / j), axis=1))
    duration = np.maximum.reduce(minimum_durations)
    counts = np.maximum(1, np.ceil(duration / period)).astype(np.int64)
    stop = {0, len(q) - 1}
    if entry_joint_deg is not None:
        stop.add(1)  # Exact unblended approach; no accidental curved entry.
    scales = np.ones(len(q)) if tangent_scale is None else np.asarray(tangent_scale, float)
    if scales.shape != (len(q),) or not np.all(np.isfinite(scales)) or np.any((scales < 0) | (scales > 1)):
        raise ValueError('切向缩放须为每点0～1')
    for iteration in range(30):
        _cancel(cancel)
        duration = counts * period
        control, knot_velocity = _controls(q, duration, stop, scales)
        bounds = derivative_bounds(control, duration)
        factors = np.maximum(np.max(bounds[0] / v, axis=1), np.sqrt(np.max(bounds[1] / a, axis=1)))
        if j is not None:
            factors = np.maximum(factors, np.cbrt(np.max(bounds[2] / j, axis=1)))
        if np.max(factors) <= 1 + 1e-10:
            break
        counts = np.maximum(counts, np.ceil(counts * np.where(factors > 1, factors * 1.002, 1))).astype(np.int64)
    else:
        raise ValueError('连续时间约束迭代未收敛；未生成可下发文件')
    ticks = np.r_[0, np.cumsum(counts)]
    monotone = np.diff(control, axis=1) * np.sign(np.diff(q, axis=0))[:, None, :]
    if np.min(monotone) < -1e-9:
        raise ValueError('内部错误：曲线控制点非单调')
    original_offset = int(entry_joint_deg is not None)
    period_evidence = (PERIOD_EVIDENCE if period == PERIOD_S
                       else f'operator_selected_CANFD_{PLAN_PERIODS_S[period]}Hz_low_follow')
    return {'schema': SCHEMA, 'phases': phases, 'original_target_sha256': target_digest(phases),
        'entry_joint_deg': entry_joint_deg, 'period_s': period, 'period_evidence': period_evidence,
        'speed_percent': speed_percent, 'derivative_limits': {'velocity_deg_s': v.tolist(),
            'acceleration_deg_s2': a.tolist(), 'jerk_deg_s3': j.tolist() if j is not None else None},
        'peak_derivative_bounds': dict(zip(('velocity_deg_s', 'acceleration_deg_s2', 'jerk_deg_s3'),
            [np.max(b, axis=0).tolist() for b in bounds])),
        'knots': [dict(m, tick=int(tick), time_s=float(tick * period), joint_deg=row.tolist(),
                      velocity_deg_s=speed.tolist(), acceleration_deg_s2=[0.] * 7)
                  for m, tick, row, speed in zip(mapping, ticks, q, knot_velocity)],
        'edges': [{'duration_s': float(t), 'ticks': int(n), 'control_deg': c.tolist()}
                  for t, n, c in zip(duration, counts, control)],
        'tangent_scale': scales.tolist(), 'duration_s': float(ticks[-1] * period),
        'sample_count': int(ticks[-1] + 1),
        'summary': {'original_points': len(q) - original_offset, 'planned_knots': len(q),
            'duration_s': float(ticks[-1] * period), 'sample_count': int(ticks[-1] + 1),
            'interior_nonstationary_knots': int(np.sum(np.max(np.abs(knot_velocity[1:-1]), axis=1) > 1e-9)),
            'interior_stationary_knots': int(np.sum(np.max(np.abs(knot_velocity[1:-1]), axis=1) <= 1e-9)),
            'maximum_original_joint_step_deg': float(np.max(delta[original_offset:], initial=0.)),
            'edges_over_45_deg': int(np.sum(np.max(delta[original_offset:], axis=1) > 45)),
            'retiming_iterations': iteration + 1},
        'physical_motion_sent': False, 'curve_geometry_checked': False,
        'algorithm': 'monotone quintic Bezier/Hermite C2 + shared tangents + Bernstein derivative bounds + tick retiming',
        'limitations': ['每个原关节目标保留；轴反向时该轴速度为0，必要时整臂仍会减速/停止',
            '中间曲线不同于原关节直线，必须重新检查；TCP曲线不保证等于原接触曲线',
            ('规划未限制jerk；报告记录曲线jerk上界' if j is None
             else 'C2不代表jerk连续或最优；jerk为规划输入，不是负载和真实跟踪验证'),
            '控制器5ms来自当前官方示教页面；实际回放时间和跟踪误差仍须实测',
            'TXT量化为0.001°，其差分加速度/jerk不能当作解析曲线导数']}


_DERIVATIVES = ('velocity_deg_s', 'acceleration_deg_s2', 'jerk_deg_s3')


def build_direct(program, velocity_deg_s, acceleration_deg_s2, *, speed_percent=100,
                 jerk_deg_s3=6000., cancel=None, sample_period_s=PERIOD_S):
    """One original joint target per tick. Chord controls are for offline checks."""
    _cancel(cancel)
    if jerk_deg_s3 is None:
        raise ValueError('原始关节点直发要求有限的规划jerk上限')
    limits = _timing_limits(velocity_deg_s, acceleration_deg_s2, jerk_deg_s3, speed_percent, sample_period_s)
    period = float(sample_period_s)
    phases, joints, mapping = _targets(program)
    count = len(joints)
    duration = (count - 1) * period
    delta = np.abs(np.diff(joints, axis=0)).max(axis=1)
    edges = [dict(ticks=1, duration_s=period, direct_target=True,
                  control_deg=np.linspace(a, b, 6).tolist())
             for a, b in zip(joints, joints[1:])]
    return dict(schema=SCHEMA, phases=phases, original_target_sha256=target_digest(phases),
        interpolate_points=False, entry_joint_deg=None, period_s=period, speed_percent=speed_percent,
        derivative_limits={name: limit.tolist() for name, limit in zip(_DERIVATIVES, limits)},
        peak_derivative_bounds={}, tangent_scale=[0.] * count, edges=edges,
        knots=[dict(location, tick=i, time_s=i*period, joint_deg=q.tolist())
               for i, (location, q) in enumerate(zip(mapping, joints))],
        duration_s=duration, sample_count=count, physical_motion_sent=False, curve_geometry_checked=False,
        summary=dict(original_points=count, planned_knots=count, duration_s=duration, sample_count=count,
            interior_nonstationary_knots=None, interior_stationary_knots=None,
            maximum_original_joint_step_deg=float(delta.max(initial=0.)),
            edges_over_45_deg=int(np.count_nonzero(delta > 45)), retiming_iterations=0),
        algorithm='CANFD original joint targets, one target per tick',
        limitations=['点间直线仅供模型检查；控制器实际过渡和停止距离需另行验证。'])


def check_direct_dynamics(plan):
    """Check discrete float32 commands, including the approach boundary and final hold."""
    knots = plan['knots']
    first = int(plan['entry_joint_deg'] is not None)
    reference = np.asarray([k['joint_deg'] for k in knots[first:]], dtype=np.float32)
    period = plan['period_s']
    if first:
        edge = plan['edges'][0]
        n = edge['ticks']
        prefix = [bezier(edge['control_deg'], max(0, n - offset) / n) for offset in (3, 2, 1)]
    else:
        prefix = [reference[0]] * 3
    # Sender holds the final target while confirming actual feedback.
    commands = np.asarray([*prefix, *reference, *([reference[-1]] * 3)], dtype=np.float32).astype(float)
    peaks = {}
    for order, label in enumerate(_DERIVATIVES, 1):
        values = np.abs(np.diff(commands, n=order, axis=0)[3-order:]) / period**order
        limit = np.asarray(plan['derivative_limits'][label])
        peaks[label] = values.max(axis=0).tolist()
        exceeded = np.argwhere(values > limit * (1 + 1e-9))
        if len(exceeded):
            row, joint = exceeded[0]
            knot = knots[first + min(int(row), len(reference) - 1)]
            name, unit = (('关节速度', '°/s'), ('关节加速度', '°/s²'), ('关节jerk', '°/s³'))[order-1]
            raise ValueError(f'{knot["phase"]} 第 {knot["index"]+1} 点（含进场衔接或末点保持）：'
                             f'J{joint+1} {name} {values[row,joint]:.3f} {unit} 超过 {limit[joint]:.3f} {unit}')
    return dict(passed=True, scope='discrete_float32_samples_and_endpoint_holds', peak_differences=peaks)


def bezier(control, u):
    values = np.array(control, float, copy=True)
    while values.shape[-2] > 1:
        values = (1 - u) * values[..., :-1, :] + u * values[..., 1:, :]
    return values[..., 0, :]


def evaluate(plan, time_s):
    if not isinstance(time_s, (int, float)) or not math.isfinite(time_s):
        raise ValueError('时间必须为有限数')
    t = min(max(0., time_s), plan['duration_s'])
    if not plan['edges']:
        return {'joint_deg': plan['knots'][0]['joint_deg'], **{label: [0.] * 7 for label in _DERIVATIVES}}
    i = min(len(plan['edges']) - 1, max(0, bisect.bisect_right([k['time_s'] for k in plan['knots']], t) - 1))
    edge = plan['edges'][i]; T = edge['duration_s']
    if edge.get('direct_target'):
        knot = plan['knots'][i+1 if t >= plan['duration_s'] else i]
        return {'joint_deg': knot['joint_deg'], **dict.fromkeys(_DERIVATIVES)}
    u = min(1., max(0., (t - plan['knots'][i]['time_s']) / T))
    values = np.asarray(edge['control_deg'], float); result = {'joint_deg': bezier(values, u).tolist()}
    for order, label in enumerate(('velocity_deg_s', 'acceleration_deg_s2', 'jerk_deg_s3'), 1):
        values = (6 - order) * np.diff(values, axis=0) / T
        result[label] = bezier(values, u).tolist()
    return result


def sample_chunks(plan, cancel=None):
    """Bounded chunks; every original knot occurs at an integer sample tick."""
    for i, edge in enumerate(plan['edges']):
        _cancel(cancel)
        if edge.get('direct_target'):
            yield np.asarray([plan['knots'][i]['joint_deg']])
            continue
        # Avoid duplicate edge boundaries. The last endpoint is appended below.
        for start in range(0, edge['ticks'], 4096):
            _cancel(cancel)
            u = np.arange(start, min(start + 4096, edge['ticks'])) / edge['ticks']
            values = np.broadcast_to(edge['control_deg'], (len(u), 6, 7)).copy()
            yield bezier(values, u[:, None, None])
    yield np.asarray([plan['knots'][-1]['joint_deg']])


def payload(plan, cancel=None):
    result = bytearray(); peak_step = 0.; last = None; quantization = 0.
    for chunk in sample_chunks(plan, cancel):
        rounded = np.rint(chunk * 1000).astype(np.int64)
        quantization = max(quantization, float(np.max(np.abs(rounded / 1000 - chunk))))
        previous = rounded if last is None else np.vstack([last, rounded])
        if len(previous) > 1:
            peak_step = max(peak_step, float(np.max(np.abs(np.diff(previous, axis=0)))) / 1000)
        for row in rounded:
            result.extend((json.dumps({'point': row.tolist()}, separators=(',', ':')) + '\r\n').encode('ascii'))
        last = rounded[-1]
    return bytes(result), {'maximum_serialization_error_deg': quantization,
        'maximum_sample_joint_step_deg': peak_step,
        'payload_sha256': hashlib.sha256(result).hexdigest(), 'payload_bytes': len(result)}


def save(plan, output, cancel=None):
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    data, info = payload(plan, cancel)
    plan = dict(plan, serialization=info)
    from trajectory_editor.core import atomic_write
    atomic_write(output / 'continuous_joint_plan.json', json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    (output / 'teach_trajectory.txt').write_bytes(data)
    return dict(plan['summary'], **info, plan_path=str(output / 'continuous_joint_plan.json'),
                trajectory_path=str(output / 'teach_trajectory.txt'), physical_motion_sent=False)
