"""Sample the NEW quintic curve, including its quantized file path.

No robot network object or motion call is created. A check of the old joint
polylines is never presented as a check of these new curved transitions.
"""
import copy
from collections import OrderedDict
import hashlib
import json
import math
from pathlib import Path
import threading
import time

import numpy as np

from .client import RobotError, load_program, program_for_execution
from .continuous_joint_plan import bezier, build

# Exact controls and fresh-bound context, plus authenticated on-disk results.
_PASSED_EDGES = OrderedDict()
_CACHE_LOCK = threading.Lock()
_MAX_CACHED_EDGES = 8192


def audit(plan, backend, cancel=None, progress=None, *, cache_context=None, persistent_cache=None,
          cached_after_edge=None, exact_joint_chords=False):
    checked = 0; reused = 0; disk_reused=0;new_edges=0
    started=time.monotonic();next_progress=started+.5
    # Execution never starts a full model scan. Require exact verified internal
    # controls BEFORE spending time on a fresh actual->first entry edge.
    if cached_after_edge is not None:
        missing=[]
        for i,edge in enumerate(plan['edges']):
            if cancel and cancel():raise RobotError('连续曲线缓存校验已取消；未运动')
            if i<cached_after_edge:continue
            key=hashlib.sha256(cache_context+np.asarray(edge['control_deg'],float).tobytes()).digest() if cache_context is not None else None
            with _CACHE_LOCK:memory_hit=key is not None and key in _PASSED_EDGES
            disk_hit=key is not None and persistent_cache is not None and persistent_cache.contains(key)
            if not memory_hit and not disk_hit:missing.append(i)
        if missing:
            raise RobotError(f'连续曲线尚未预计算或参数已变化：{len(missing)}段未命中，首段编号{missing[0]+1}；'
                '请先点击“预计算执行曲线 / 保存缓存（不运动）”。本次不启动整条逐样本检查、未下发运动。')
    def emit(i):
        if progress:progress({'stage':'auditing_continuous_curve','edge':i,'edges':len(plan['edges']),
            'checked_curve_samples':checked,'reused_edges':reused,'persistent_cached_edges':disk_reused,
            'newly_checked_curve_edges':new_edges,'elapsed_s':time.monotonic()-started,
            'cache_error':persistent_cache.error if persistent_cache else None})
    for i, edge in enumerate(plan['edges']):
        if cancel and cancel():
            if persistent_cache:persistent_cache.save()
            raise RobotError('连续曲线检查已取消；未运动')
        control = np.asarray(edge['control_deg'], float)
        key = None
        if cache_context is not None:
            key = hashlib.sha256(cache_context + control.tobytes()).digest()
            with _CACHE_LOCK:
                cached = key in _PASSED_EDGES
                if cached:_PASSED_EDGES.move_to_end(key)
            disk_hit=persistent_cache is not None and persistent_cache.contains(key)
            if cached or disk_hit:
                reused += 1
                disk_reused+=int(disk_hit)
                if persistent_cache and cached:persistent_cache.add(key)
                if i%20==0:emit(i)
                continue
        # Sum of control-polygon infinity-norm lengths bounds curve variation.
        # The derivative control hull also bounds any uniform parameter step.
        if exact_joint_chords:
            variation = np.abs(control[-1] - control[0])
        else:
            variation = np.max(np.abs(5 * np.diff(control, axis=0)), axis=0)
        cloud_count = getattr(backend, 'point_cloud_sample_count', None)
        count = max(1, math.ceil(float(variation.max()) / .15), cloud_count(variation) if cloud_count else 1)
        try:
            for sample in range(count + 1):
                if cancel and cancel():
                    raise RobotError('连续曲线检查已取消；未运动')
                fraction = sample / count
                q = ((1.-fraction)*control[0] + fraction*control[-1] if exact_joint_chords
                     else bezier(control, fraction))
                if exact_joint_chords:
                    q = q.astype(np.float32).astype(float)
                backend.check_state(q)
                rounded = np.rint(q * 1000) / 1000
                if not exact_joint_chords and np.max(np.abs(q - rounded)) > 1e-12:
                    backend.check_state(rounded)
                checked += 1
                if progress and sample%128==0 and time.monotonic()>=next_progress:
                    now=time.monotonic();next_progress=now+.5
                    emit(i)
        except Exception as error:
            if persistent_cache:persistent_cache.save()
            result = {'passed': False, 'failed_edge': i, 'sample': sample, 'samples_in_edge': count,
                'joint_deg': q.tolist(), 'reason': str(error), 'checked_curve_samples': checked}
            detail = getattr(error, 'check_detail', None)
            if isinstance(detail, dict):result['check_detail'] = detail
            return result
        if key is not None:
            with _CACHE_LOCK:
                _PASSED_EDGES[key] = True
                while len(_PASSED_EDGES) > _MAX_CACHED_EDGES:
                    _PASSED_EDGES.popitem(last=False)
            if persistent_cache:persistent_cache.add(key)
        new_edges+=1
        if i%20==0:
            if persistent_cache:persistent_cache.save()
            emit(i)
    if persistent_cache:persistent_cache.save()
    emit(len(plan['edges'])-1)
    return {'passed': True, 'checked_curve_samples': checked, 'process_local_cached_edges': reused-disk_reused,
        'reused_curve_edges':reused,'persistent_cached_edges':disk_reused,
        'newly_checked_curve_edges':new_edges,'total_curve_edges':len(plan['edges']),
        'cache_file':str(persistent_cache.path) if persistent_cache else None,
        'cache_error':persistent_cache.error if persistent_cache else None,
        'joint_parameter_step_bound_deg': .15, 'quantized_states_checked': not exact_joint_chords,
        'continuous_collision_proof': False, 'point_cloud_checked': False}


def prepare(program, path, velocity, acceleration, *, speed_percent=100, jerk_deg_s3=6000.,
            entry_joint_deg=None, cancel=None, progress=None, backend_factory=None,sample_period_s=.005,
            cached_internal_only=False,phase_index=None):
    if type(cached_internal_only) is not bool:raise ValueError('cached_internal_only必须为布尔值')
    if cached_internal_only:raise RobotError('检查缓存已停用；不能以缓存授权执行')
    from .editor_program import validate
    path = Path(path).resolve()
    original, digest = load_program(path)
    if original != program:
        raise RobotError('连续规划的原程序发生变化')
    report = validate(program, path)
    motion_program = program_for_execution(program, phase_index)
    official=backend_factory is None
    if official:
        from calib.geometry_ik_audit import OfficialBackend
        backend_factory = OfficialBackend
    settings = copy.deepcopy(report['settings'])
    restrictions = program.get('restriction_config')
    options = {'check_ground': report.get('check_scope', {}).get('ground_checked', True)}
    if restrictions is not None:
        options['restriction_config'] = restrictions
    if program.get('evidence',{}).get('point_cloud'):
        from .point_cloud_collision import bound_scene
        options['point_cloud_scene']=bound_scene(program,report,path.parent)
    backend = backend_factory(path.parent / 'models', settings, cancel, **options)
    # Historical cache/migration helpers are not consulted by this active path.
    scales = None
    reductions = []
    # If a rounded corner fails, reduce only its two neighboring shared tangents.
    # Zero-tangent fallback retains targets and makes a checked straight edge.
    for attempt in range(5):
        plan = build(motion_program, velocity, acceleration, speed_percent=speed_percent,
            jerk_deg_s3=jerk_deg_s3, entry_joint_deg=entry_joint_deg, tangent_scale=scales, cancel=cancel,
            sample_period_s=sample_period_s)
        result = audit(plan, backend, cancel, progress)
        if result['passed']:
            break
        if cancel and cancel():
            raise RobotError('连续曲线检查已取消；未运动')
        if scales is None:
            scales = np.ones(len(plan['knots']))
        i = result['failed_edge']
        reductions.append(dict(result, attempt=attempt))
        if scales[i] == 0 and scales[i + 1] == 0:
            raise RobotError('连续曲线/原关节连线检查失败：边=' + str(i) + '；' + result['reason'] + '；未下发运动')
        # A local reduction never changes any waypoint or chooses another IK.
        scales[max(0, i):min(len(scales), i + 2)] = 0
    else:
        raise RobotError('连续曲线仍存在未通过的区域：' + str(result) + '；未下发运动')
    if load_program(path) != (original, digest):
        raise RobotError('连续曲线检查期间源程序或绑定文件发生变化')
    plan.update(source_program=str(path), source_program_sha256=digest, curve_geometry_checked=True,
        curve_audit=dict(result, check_ground=options['check_ground'], local_tangent_reductions=reductions,
            point_cloud_checked='point_cloud_scene' in options,
            official_self_tool_collision=True, model_sha256=report['model_sha256'],
            restrictions_configured=restrictions is not None,
            internal_checks='fresh_sample_checks',fresh_checks_limited_to_entry=False,
            shape_hint_used=False),hardware_executable=False,
        computation_policy=dict(mode='recompute_every_request',persistent_cache_read=False,
            persistent_cache_write=False,process_cache_used=False))
    if phase_index is not None:
        plan.update(phase_index=phase_index,phase_name=motion_program['phases'][0]['name'])
    return plan
