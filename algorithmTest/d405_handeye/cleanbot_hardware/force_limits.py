"""Compensated tool-frame force and torque protection shared by both transports."""
import math


TOOL_FORCE_LIMIT_KEYS = ('max_force_x_n', 'max_force_y_n', 'max_force_z_n')
DEFAULT_WRENCH_LIMITS = {**dict.fromkeys(TOOL_FORCE_LIMIT_KEYS, 15.), 'max_torque_nm': 2.}
DEFAULT_EXECUTION_LIMITS = dict(
    DEFAULT_WRENCH_LIMITS, max_offset_mm=10., max_tilt_deg=15.,
    contact_threshold_n=1., contact_timeout_s=5., contact_tolerance_n=.75, contact_settle_s=1.,
    force_error_timeout_s=2., lost_contact_s=1., segment_timeout_s=60., max_read_latency_s=.2,
    contact_min_force_n=None, contact_max_force_n=None)


def positive_limit(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def wrench_thresholds(limits):
    # Explicit legacy requests keep the old scalar guard. New limits use three axes.
    legacy = 'max_force_n' in limits
    if legacy and any(key in limits for key in TOOL_FORCE_LIMIT_KEYS):
        raise ValueError('合力上限与分轴上限不能同时配置')
    force = ('max_force_n',) if legacy else TOOL_FORCE_LIMIT_KEYS
    required = (*force, 'max_torque_nm')
    if not all(key in limits for key in required):
        raise ValueError('力与力矩保护边界不完整')
    return {key: limits[key] for key in required}


def normalize_limits(values, defaults):
    if not isinstance(values, dict) or set(values) - (defaults.keys() | {'max_force_n'}):
        raise ValueError('未知力控边界')
    result = {**defaults, **values}
    if 'max_force_n' in values:
        # Keep only the old scalar when an older caller explicitly requested it.
        for key in TOOL_FORCE_LIMIT_KEYS:
            if key not in values:
                result.pop(key, None)
    wrench_thresholds(result)
    for key, value in result.items():
        if key in ('contact_min_force_n', 'contact_max_force_n') and value is None:
            continue
        if not positive_limit(value):
            raise ValueError('无效力控边界：'+key)
    return result


def tool_z_force_limit(limits):
    return limits['max_force_n'] if 'max_force_n' in limits else limits['max_force_z_n']


def wrench_limit_reason(limits):
    torque = f"合力矩超过{limits['max_torque_nm']:g} N·m"
    if 'max_force_n' in limits:
        return f"工具补偿外力合力超过{limits['max_force_n']:g} N，或{torque}"
    values = ' / '.join(f'{limits[key]:g}' for key in TOOL_FORCE_LIMIT_KEYS)
    return f'工具补偿外力超过分轴上限（|Fx| / |Fy| / |Fz| 为 {values} N），或{torque}'


def wrench_violations(wrench, limits):
    values = [('torque_norm', '合力矩', math.hypot(*wrench[3:]), limits['max_torque_nm'], 'N·m')]
    if 'max_force_n' in limits:
        values.insert(0, ('force_norm', '合力', math.hypot(*wrench[:3]), limits['max_force_n'], 'N'))
    else:
        values[:0] = [(axis, '工具 '+axis, float(value), limits[key], 'N')
                      for axis, value, key in zip(('Fx', 'Fy', 'Fz'), wrench[:3], TOOL_FORCE_LIMIT_KEYS)]
    return [dict(channel=channel, label=label, measured=value, limit=limit, unit=unit)
            for channel, label, value, limit, unit in values if abs(value) > limit]


def wrench_stop_message(violations):
    readings = '，'.join(f'{v["label"]} {v["measured"]:+.3f} {v["unit"]}（绝对值上限 {v["limit"]:g} {v["unit"]}）'
                       for v in violations)
    return '实测力或力矩超过配置边界。'+readings+'。'
