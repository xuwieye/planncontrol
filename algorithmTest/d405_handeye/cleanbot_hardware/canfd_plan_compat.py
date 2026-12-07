"""Reuse an authenticated 20ms curve at 5ms without changing q(t).

The caller still obtains the plan from the normal current-context checker.
This module never reads standalone plan files or creates check evidence.
"""
import copy
import math

from .client import RobotError

_MISSING = '连续曲线尚未预计算或参数已变化：'


def resample_checked_50hz(plan):
    if (plan.get('period_s') != .02 or
        plan.get('curve_geometry_checked') is not True or
        plan.get('curve_audit', {}).get('passed') is not True):
        raise RobotError('仅能细分已核验的20ms连续曲线；未下发运动')
    knots = plan['knots']; edges = plan['edges']
    if len(knots) != len(edges) + 1 or not edges:
        raise RobotError('细分曲线的边/节点不一致；未下发运动')
    tick = 0
    for i, knot in enumerate(knots):
        if (type(knot['tick']) is not int or knot['tick'] != tick or
            not math.isclose(knot['time_s'], tick * .02, abs_tol=1e-9, rel_tol=0)):
            raise RobotError('细分曲线的时间轴不一致；未下发运动')
        if i < len(edges):
            edge = edges[i]; count = edge['ticks']
            if (type(count) is not int or count < 1 or
                not math.isclose(edge['duration_s'], count * .02, abs_tol=1e-9, rel_tol=0)):
                raise RobotError('细分曲线的边时长不一致；未下发运动')
            tick += count
    if (plan['sample_count'] != tick + 1 or
        not math.isclose(plan['duration_s'], tick * .02, abs_tol=1e-9, rel_tol=0)):
        raise RobotError('细分曲线的总时长不一致；未下发运动')
    result = copy.deepcopy(plan)
    # Only the integer sampling grid changes. All control points, derivatives,
    # durations, original targets and the freshly obtained audit are unchanged.
    for knot in result['knots']:
        knot['tick'] *= 4
    for edge in result['edges']:
        edge['ticks'] *= 4
    result['period_s'] = .005
    result['sample_count'] = tick * 4 + 1
    result['summary']['sample_count'] = result['sample_count']
    result['period_evidence'] = 'CANFD_200Hz_high_follow_resampled_checked_20ms_curve'
    result['sampling_reuse'] = dict(source_period_s=.02, target_period_s=.005,
        subdivision_factor=4, control_points_unchanged=True, time_axis_unchanged=True,
        curve_audit_reused=True, original_targets_preserved=True,
        physical_tracking_validated=False)
    result['curve_audit']['sampling_reuse'] = copy.deepcopy(result['sampling_reuse'])
    return result


def prepare_for_frequency(prepare, *args, sample_period_s, **kwargs):
    """Prefer the selected period; reuse 20ms only for an exact cache miss.

    There is no transport-mode fallback: a 200Hz request still sends 200Hz in
    high-follow mode. Geometry, binding and actual-entry failures still stop.
    """
    try:
        return prepare(*args, sample_period_s=sample_period_s, **kwargs)
    except RobotError as error:
        if (sample_period_s != .005 or kwargs.get('cached_internal_only') is not True or
            not str(error).startswith(_MISSING)):
            raise
    # prepare authenticates the current source/model/tool/restrictions and
    # checks the actual->first entry. A JSON passed flag never authorizes this.
    return resample_checked_50hz(prepare(*args, sample_period_s=.02, **kwargs))
