"""Subdivide an already prepared ordinary CANFD curve for 200 Hz transport."""
import copy
import math

from .client import RobotError
from .continuous_joint_plan import PERIOD_S


_SUBDIVISIONS = {.1: 20, .02: 4, PERIOD_S: 1}


def _matches_time(value, ticks, period):
    return type(value) in (int, float) and math.isclose(
        value, ticks * period, abs_tol=1e-9, rel_tol=0.0)


def high_follow_sample_plan(plan):
    """Preserve q(t), original targets and all existing audit evidence."""
    period = plan.get('period_s')
    if type(period) not in (int, float) or period not in _SUBDIVISIONS:
        raise RobotError('CANFD参考曲线周期不支持高跟随细分；未下发运动')

    knots, edges = plan.get('knots'), plan.get('edges')
    if (not isinstance(knots, list) or not isinstance(edges, list)
            or len(knots) != len(edges) + 1):
        raise RobotError('CANFD参考曲线的边与节点数量不一致；未下发运动')

    if plan.get('interpolate_points') is False or any(edge.get('direct_target') for edge in edges):
        raise RobotError('原始关节点直发不能细分为高跟随曲线；未下发运动')

    tick = 0
    for index, knot in enumerate(knots):
        if (type(knot.get('tick')) is not int or knot['tick'] != tick
                or not _matches_time(knot.get('time_s'), tick, period)):
            raise RobotError('CANFD参考曲线的节点时间轴不一致；未下发运动')
        if index < len(edges):
            edge = edges[index]
            count = edge.get('ticks')
            if (type(count) is not int or count < 1
                    or not _matches_time(edge.get('duration_s'), count, period)):
                raise RobotError('CANFD参考曲线的边时长不一致；未下发运动')
            tick += count

    if (plan.get('sample_count') != tick + 1
            or not _matches_time(plan.get('duration_s'), tick, period)):
        raise RobotError('CANFD参考曲线的总时长或样本数量不一致；未下发运动')

    factor = _SUBDIVISIONS[period]
    if factor == 1:
        return plan

    result = copy.deepcopy(plan)
    # Only integer indices change. The original wall times remain authoritative.
    for knot in result['knots']:
        knot['tick'] *= factor
    for edge in result['edges']:
        edge['ticks'] *= factor
    result['period_s'] = PERIOD_S
    result['sample_count'] = tick * factor + 1
    result['summary']['sample_count'] = result['sample_count']
    result['period_evidence'] = 'CANFD_200Hz_high_follow_interpolated_transport'
    result['sampling_reuse'] = dict(source_period_s=period, target_period_s=PERIOD_S,
        subdivision_factor=factor, control_points_unchanged=True, time_axis_unchanged=True,
        original_targets_preserved=True, physical_tracking_validated=False)
    return result