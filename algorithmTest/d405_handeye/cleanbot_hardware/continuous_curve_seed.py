"""One-time migration of an explicitly pinned prior checked run. No dispatch."""
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
from .client import load_program
from .continuous_joint_plan import build
from .continuous_curve_cache import canonical,context,implementation_hashes,CurveCache


def seed_verified_history(program_path,plan_path,*,expected_plan_sha256,expected_summary_sha256,cache_root=None):
    """Only the update tool supplies trusted incident-artifact digests.

    Never discover a random JSON whose 'passed' flag grants a reusable check.
    Rebuild all controls and validate current source/report/model bindings too.
    """
    started=time.monotonic();program_path=Path(program_path).resolve();plan_path=Path(plan_path).resolve()
    raw=plan_path.read_bytes();summary_raw=plan_path.with_name('execution_summary.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_plan_sha256:
        raise ValueError('历史计划与更新包固定摘要不一致；未迁移')
    if hashlib.sha256(summary_raw).hexdigest()!=expected_summary_sha256:
        raise ValueError('历史执行汇总与更新包固定摘要不一致；未迁移')
    saved=json.loads(raw);summary=json.loads(summary_raw)
    program,digest=load_program(program_path)
    from .editor_program import validate
    report=validate(program,program_path);audit=saved.get('curve_audit',{})
    if (saved.get('source_program_sha256')!=digest or saved.get('phases')!=program['phases']
        or saved.get('curve_geometry_checked') is not True or audit.get('passed') is not True
        or summary.get('curve_audit')!=audit or audit.get('model_sha256')!=report['model_sha256']
        or audit.get('joint_parameter_step_bound_deg')!=.15 or audit.get('quantized_states_checked') is not True
        or audit.get('official_self_tool_collision') is not True):
        raise ValueError('历史曲线检查与当前文件/模型/检查范围不匹配；未迁移')
    options={'check_ground':report.get('check_scope',{}).get('ground_checked',True)}
    restrictions=program.get('restriction_config')
    if restrictions is not None:options['restriction_config']=restrictions
    if (audit.get('check_ground') is not options['check_ground']
        or audit.get('restrictions_configured') is not (restrictions is not None)):
        raise ValueError('历史工具/地面/限制点检查范围不匹配；未迁移')
    speed=saved['speed_percent'];limits=saved['derivative_limits']
    raw_limits=lambda name:[v*100/speed for v in limits[name]]
    rebuilt=build(program,raw_limits('velocity_deg_s'),raw_limits('acceleration_deg_s2'),
        speed_percent=speed,jerk_deg_s3=raw_limits('jerk_deg_s3'),
        entry_joint_deg=saved['entry_joint_deg'],tangent_scale=saved['tangent_scale'],
        sample_period_s=saved['period_s'])
    for name in ('edges','knots','tangent_scale','phases','original_target_sha256','duration_s','sample_count'):
        if canonical(saved[name])!=canonical(rebuilt[name]):
            raise ValueError('历史曲线不能由原目标和时序参数精确重建：'+name)
    expected_samples=sum(max(1,math.ceil(float(np.max(np.abs(5*np.diff(
        np.asarray(edge['control_deg'],float),axis=0))))/.15))+1 for edge in saved['edges'])
    if audit['checked_curve_samples']!=expected_samples or audit.get('process_local_cached_edges',0)!=0:
        raise ValueError('该历史计划未记录整条完整采样检查；未迁移')
    identity='calib.geometry_ik_audit.OfficialBackend'
    inputs=implementation_hashes()
    ctx=context(digest,report['settings'],options,report['model_sha256'],identity,inputs)
    cache=CurveCache(cache_root or program_path.parent/'.continuous_curve_cache',ctx)
    for edge in saved['edges']:
        cache.add(hashlib.sha256(ctx+np.asarray(edge['control_deg'],float).tobytes()).digest())
    cache.save()
    if cache.error:raise RuntimeError('历史缓存保存失败：'+cache.error)
    if load_program(program_path)!=(program,digest):raise ValueError('缓存迁移期间绑定文件变化')
    return dict(source_program_sha256=digest,history_plan_sha256=expected_plan_sha256,
        history_summary_sha256=expected_summary_sha256,curve_edges=len(saved['edges']),
        cache_file=str(cache.path),cache_context=cache.context,implementation=inputs,
        previous_checked_samples=expected_samples,elapsed_s=time.monotonic()-started,
        controller_connections=0,physical_motion_commands_sent=0)
