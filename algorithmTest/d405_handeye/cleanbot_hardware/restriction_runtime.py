"""Offline environment-restriction preflight for the exact imported joint program.

The actual current pose and every original target edge are sampled. No old seed
shortcut, target rewriting, SDK import, controller connection or movement occurs.
This model check is not a continuous swept-volume or point-cloud safety proof.
"""
import copy
import json
import math
from pathlib import Path

import numpy as np

from .client import RobotError, load_program, program_for_execution, vector
from .editor_program import validate
from .restriction_points import RestrictionModel, config_digest, normalize_config, active_config

AUDIT_STEP_DEG = .15


def audit_restrictions(program, path, digest, current_joint_deg, *, cancel=None,
                       model_factory=None, phase_index=None):
    """Check current->first->selected targets against the bundle's frozen restrictions.

    Both binding checks use the normal loader/validator, so changes to the
    program, source geometry, report or either model invalidate the result.
    The caller must still recheck actual feedback before sending movement.
    """
    def stopped():
        if cancel is not None and cancel():
            raise RobotError('限制点完整路径检查收到停止；未下发运动')

    path = Path(path).resolve()
    original = copy.deepcopy(program)

    def fresh():
        stopped()
        try:
            loaded, actual_digest = load_program(path)
            if actual_digest != digest or loaded != original:
                raise RobotError('限制点检查的程序已变化，请重新导入；未下发运动')
            report = validate(loaded, path)
        except RobotError:
            raise
        except Exception as error:
            raise RobotError('限制点检查包绑定失效（程序/源几何/报告/模型）：'
                + str(error) + '；未下发运动') from error
        stopped()
        return loaded, report

    checked, report = fresh()
    try:
        if checked.get('schema') != 'cleanbot.editor_joint_program.v1':
            raise ValueError('仅支持⑥已完整检查且冻结限制配置的关节程序')
        config = normalize_config(checked.get('restriction_config'))
        configured = config['points']
        enabled = [p for p in configured if config['enabled'] and p['enabled']]
        cylinders = config.get('cylinders',[])
        enabled_cylinders = sum(config['enabled'] and row['enabled'] for row in cylinders)
        current = vector(current_joint_deg, 7, 'restriction actual current joints')
        targets = []
        for phase in program_for_execution(checked,phase_index)['phases']:
            for index, q in enumerate(phase['waypoints_deg']):
                targets.append((phase['name'], index, vector(q, 7, 'restriction original target')))
        if not targets:
            raise ValueError('关节程序没有目标点')
    except Exception as error:
        raise RobotError('限制点完整路径检查参数错误：' + str(error) + '；未下发运动') from error

    summary = {'schema': 'cleanbot.runtime_restriction_audit.v1',
        'passed': False, 'checked': False,
        'scope': ('current_to_first_and_all_original_target_edges' if phase_index is None else
            'current_to_first_and_selected_phase_target_edges'),
        'phase_index': phase_index,
        'source_program_sha256': digest, 'restriction_config_sha256': config_digest(config),
        'frame': 'current_robot_base', 'configured_point_count': len(configured),
        'enabled_point_count': len(enabled), 'audit_step_deg': AUDIT_STEP_DEG,
        'enabled_box_count':sum(bool(p['enabled'] and config['enabled']) for p in config.get('boxes',[])),
        'camera_enabled':bool(config.get('camera',{}).get('enabled')),
        'checked_states': 0, 'checked_edges': 0, 'target_count': len(targets),
        'current_joint_deg': current, 'original_seed_joint_deg': checked['expected_start_joint_deg'],
        'first_target_joint_deg': targets[0][2], 'minimum_clearance_mm': None,
        'model_sha256': copy.deepcopy(report.get('model_sha256', {})),
        'original_joint_targets_unchanged': True, 'move_to_old_seed': False,
        'opens_controller_connection': False, 'physical_motion_sent': False,
        'point_cloud_checked': False, 'continuous_collision_proof': False,
        'limitations': 'Only enabled configured restriction regions and conservative URDF/tool bounds; '
            'joint-linear sampled edges are not a continuous swept-volume proof or '
            'controller safety function. No complete cloud/environment/dynamics checks.'}
    if 'cylinders' in config:
        summary.update(configured_cylinder_count=len(cylinders),enabled_cylinder_count=enabled_cylinders)
    if not active_config(config):
        fresh()
        summary.update(passed=True, reason='没有启用的限制点；本次未进行限制点碰撞检查')
        return summary

    stopped()
    try:
        model = (model_factory or RestrictionModel)(path.parent / 'models', config,
            checked['tool_geometry_mm'])
    except Exception as error:
        raise RobotError('无法加载冻结的限制点/URDF模型：' + str(error) + '；未下发运动') from error

    def check_state(q, phase, index, sample, count):
        stopped()
        try:
            result = model.check_state(q)
            if not isinstance(result, dict) or result.get('checked') is not True:
                raise ValueError('启用限制点但检查器未确认已检查，拒绝当作通过')
            if result.get('enabled_point_count') != len(enabled):
                raise ValueError('检查器启用限制点数量与冻结配置不一致')
            if cylinders and result.get('enabled_cylinder_count') != enabled_cylinders:
                raise ValueError('检查器启用圆柱禁区数量与冻结配置不一致')
        except Exception as error:
            detail = getattr(error, 'detail', None)
            suffix = ('；详情=' + json.dumps(detail, ensure_ascii=False, allow_nan=False)
                if detail is not None else '')
            raise RobotError('限制点完整路径检查失败：阶段=' + str(phase)
                + '，目标索引=' + str(index) + '，关节样本=' + str(sample) + '/' + str(count)
                + '，关节角=' + str(np.asarray(q, float).tolist()) + '；' + str(error)
                + suffix + '；原关节目标未修改、未下发运动') from error
        summary['checked_states'] += 1
        clearance = result.get('minimum_clearance_mm')
        if isinstance(clearance, (int, float)) and not isinstance(clearance, bool) and math.isfinite(clearance):
            previous = summary['minimum_clearance_mm']
            summary['minimum_clearance_mm'] = float(clearance) if previous is None else min(previous, float(clearance))
        stopped()

    # Always test the actual current state, even when it is near the old seed.
    check_state(current, 'actual_current', -1, 0, 0)
    previous = np.asarray(current, float)
    for phase, index, values in targets:
        target = np.asarray(values, float)
        count = max(1, math.ceil(float(np.max(np.abs(target - previous))) / AUDIT_STEP_DEG))
        for sample in range(1, count + 1):
            q = previous + (target - previous) * (sample / count)
            check_state(q, phase, index, sample, count)
        summary['checked_edges'] += 1
        previous = target
    fresh()
    summary.update(passed=True, checked=True)
    return summary
