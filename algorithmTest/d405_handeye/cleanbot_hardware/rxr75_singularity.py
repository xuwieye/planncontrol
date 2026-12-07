"""Model-space clearance for the RXR75 branch, independent of a controller."""
import math

import numpy as np


# Application clearance, not the controller's internal alarm thresholds.
ANGLE_MARGIN_DEG = 10.
SDK_MIN_SINGULAR_VALUE = .01
POLICY = 'rxr75_singularity_v1'
MAX_SEGMENT_STEP_DEG = 15.
MIN_CONFIGURED_STEP_DEG = .01
MAX_CONFIGURED_STEP_DEG = 360.


def _distance(lo, hi, target):
    return float(max(lo - target, target - hi, 0.))


def clearances(low, high):
    """Lower bounds for any joint vector in the given axis-aligned region.

    RXR75 manual: J4=0, or J2=90 and J3=0/180. Include the wrapped -180
    equivalent. Endpoints of an axis-monotone interpolator bound its curve
    for any speed, period or tangent choice.
    """
    return (_distance(low[3], high[3], 0.),
            math.hypot(_distance(low[1], high[1], 90.),
                       min(_distance(low[2], high[2], center) for center in (0., -180., 180.))))


def _error(message, **detail):
    error = ValueError(message)
    error.check_detail = detail
    return error


def check_box(low, high, *, numerical_tolerance=1e-8):
    elbow, shoulder = clearances(low, high)
    for distance, kind, name, axes in (
            (elbow, 'singularity_elbow', 'J4=0° 肘部奇异位', (3,)),
            (shoulder, 'singularity_shoulder', 'J2=90° 且 J3=0°/±180° 的奇异位', (1, 2))):
        if distance + numerical_tolerance < ANGLE_MARGIN_DEG:
            raise _error(f'关节范围距{name}只留 {distance:.3f}°，要求至少 {ANGLE_MARGIN_DEG:g}°',
                         kind=kind, clearance_deg=distance, required_deg=ANGLE_MARGIN_DEG,
                         joint_ranges_deg={f'J{i+1}': [float(low[i]), float(high[i])] for i in axes})
    return elbow, shoulder


def check_edge(a, b):
    return check_box(np.minimum(a, b), np.maximum(a, b))


def validate_max_segment_step_deg(value):
    if type(value) not in (int, float) or not MIN_CONFIGURED_STEP_DEG <= value <= MAX_CONFIGURED_STEP_DEG:
        raise ValueError(f'段内相邻关节步差上限须为 {MIN_CONFIGURED_STEP_DEG:g}～{MAX_CONFIGURED_STEP_DEG:g}°')
    return float(value)


def check_step(a, b, same_segment, *, max_segment_step_deg=MAX_SEGMENT_STEP_DEG):
    if same_segment:
        delta = np.abs(b - a)
        index = int(np.argmax(delta))
        if delta[index] > max_segment_step_deg:
            raise _error(f'段内相邻关节 J{index+1} 步差 {delta[index]:.2f}° 超过 {max_segment_step_deg:g}°；请细分轨迹或调整容差',
                         kind='continuity_joint_step', joint=index+1, step_deg=float(delta[index]),
                         maximum_deg=max_segment_step_deg)


def check_state(algo, q, *, numerical_tolerance=1e-8):
    check_box(q, q, numerical_tolerance=numerical_tolerance)
    analyse = getattr(algo, 'rm_algo_universal_singularity_analyse', None)
    if not callable(analyse):
        raise _error('当前 SDK 缺少离线奇异位检查接口', kind='singularity_check_unavailable')
    code = analyse([float(x) for x in q], SDK_MIN_SINGULAR_VALUE)
    if code != 0:
        message = ('官方离线 SDK 判定该位形处于奇异区' if code == -1 else '官方离线 SDK 无法完成奇异复核')
        raise _error(f'{message}（返回码 {code}，阈值 {SDK_MIN_SINGULAR_VALUE:g}）',
                     kind='singularity_sdk', sdk_code=int(code), singular_value_limit=SDK_MIN_SINGULAR_VALUE)


def check_plan(plan, algo, cancel=None):
    """Check the instantiated nominal Beziers, also for live retiming."""
    from .continuous_joint_plan import bezier
    checked = 0
    for index, edge in enumerate(plan['edges']):
        if cancel and cancel():
            raise ValueError('奇异位检查已取消；未运动')
        control = np.asarray(edge['control_deg'], float)
        try:
            check_box(control.min(axis=0), control.max(axis=0))
        except ValueError as error:
            knot = plan['knots'][index + 1]
            raise ValueError(f'{knot["phase"]} 第 {knot["index"]+1} 点的入边：{error}') from error
        steps = max(1, math.ceil(float(np.max(np.abs(5 * np.diff(control, axis=0)))) / .15))
        for step in range(steps + 1):
            if cancel and cancel():
                raise ValueError('奇异位检查已取消；未运动')
            fraction = step / steps
            q = bezier(control, fraction).astype(np.float32).astype(float)
            try:
                # The angular hull is evaluated on source controls above;
                # the sample is evaluated at the precision actually sent.
                check_state(algo, q, numerical_tolerance=2e-5)
            except ValueError as error:
                knot = plan['knots'][index + 1]
                p = f'{knot["phase"]} 第 {knot["index"]+1} 点'
                raise ValueError(f'{p}的入边 {100*fraction:.1f}%：{error}') from error
            checked += 1
    if not plan['edges']:
        check_state(algo, np.asarray(plan['knots'][0]['joint_deg']))
        checked = 1
    return {'passed': True, 'checked_samples': checked, 'scope':'nominal_joint_reference'}


def offline_algo():
    from Robotic_Arm.rm_robot_interface import Algo, rm_robot_arm_model_e, rm_force_type_e
    return Algo(rm_robot_arm_model_e.RM_MODEL_RXR75II_E, rm_force_type_e.RM_MODEL_RM_ISF_E)
