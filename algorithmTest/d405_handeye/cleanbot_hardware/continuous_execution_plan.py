"""CANFD command preparation, with separate approach and direct-target checks.

Every request is recomputed without persistent or process-local caches.
Execution checks the known approach endpoints, with separate interior sampling
by default. Explicit exports are records, never computation inputs.
"""
import copy
from pathlib import Path

import numpy as np

from .client import RobotError,program_for_execution
from .continuous_joint_plan import build, build_direct, check_direct_dynamics


def _cancel(cancel):
    if cancel and cancel():raise RobotError('插值时间规划已取消；未运动')


def _geometry_not_checked(plan):
    plan['curve_geometry_checked']=False
    plan['curve_audit']=dict(status='not_performed_operator_request',passed=False,
        checked_curve_samples=0,newly_checked_curve_edges=0,reused_curve_edges=0,
        total_curve_edges=len(plan['edges']),internal_geometry_checked=False,
        joint_range_samples_checked=False,self_collision_checked=False,
        tool_collision_checked=False,restriction_points_checked=False,
        point_cloud_checked=False,continuous_collision_proof=False)


def _internal(program,velocity,acceleration,options):
    points=[q for p in program['phases'] for q in p['waypoints_deg']]
    if len(points)>1:return build(program,velocity,acceleration,**options)
    # A one-target program still has a valid one-sample precomputation.
    p=build(program,velocity,acceleration,entry_joint_deg=points[0],**options)
    p['entry_joint_deg']=None;p['knots']=p['knots'][1:];p['edges']=[]
    p['knots'][0].update(tick=0,time_s=0.)
    p['tangent_scale']=p['tangent_scale'][1:]
    p.update(duration_s=0.,sample_count=1)
    p['summary'].update(planned_knots=1,duration_s=0.,sample_count=1)
    return p


def _with_entry(internal,entry_joint_deg,velocity,acceleration,options):
    first=internal['phases'][0]
    entry=build({'phases':[dict(name=first['name'],waypoints_deg=[first['waypoints_deg'][0]])]},
        velocity,acceleration,entry_joint_deg=entry_joint_deg,**options)
    plan=copy.deepcopy(internal);edge=entry['edges'][0]
    shift=edge['ticks'];period=plan['period_s']
    for knot in plan['knots']:
        knot['tick']+=shift;knot['time_s']=knot['tick']*period
    plan['knots'].insert(0,entry['knots'][0]);plan['edges'].insert(0,edge)
    plan['entry_joint_deg']=list(entry_joint_deg)
    plan['entry_derivative_limits']=entry['derivative_limits']
    plan['tangent_scale'].insert(0,1.)
    plan['duration_s']=plan['knots'][-1]['time_s'];plan['sample_count']+=shift
    if plan.get('interpolate_points', True):
        plan['peak_derivative_bounds']={k:np.maximum(v,entry['peak_derivative_bounds'][k]).tolist()
            for k,v in plan['peak_derivative_bounds'].items()}
        plan['summary']['interior_stationary_knots']+=int(len(internal['knots'])>1)
    else:
        plan['entry_peak_derivative_bounds']=entry['peak_derivative_bounds']
    plan['summary'].update(planned_knots=len(plan['knots']),duration_s=plan['duration_s'],
        sample_count=plan['sample_count'],
        entry_retiming_iterations=entry['summary']['retiming_iterations'])
    return plan


def _model_backend(plan,program,path,report,cancel,backend_factory):
    if backend_factory is None:
        from calib.geometry_ik_audit import OfficialBackend
        backend_factory=OfficialBackend
    options={'check_ground':report.get('check_scope',{}).get('ground_checked',True)}
    restrictions=plan.get('restriction_config')
    if restrictions is not None:options['restriction_config']=restrictions
    if program.get('evidence',{}).get('point_cloud'):
        from .point_cloud_collision import bound_scene
        options['point_cloud_scene']=bound_scene(program,report,path.parent)
    return backend_factory(path.parent/'models',report['settings'],cancel,**options), 'point_cloud_scene' in options


def _check_entry(plan,program,path,report,cancel,progress,backend_factory,*,sample_geometry):
    backend,point_cloud_checked=_model_backend(plan,program,path,report,cancel,backend_factory)
    control=np.asarray(plan['edges'][0]['control_deg'])
    start,goal=control[[0,-1]]
    # The independent rest-to-rest approach travels one straight joint-space
    # chord. Uniform joint spacing covers it without oversampling the quintic.
    linear_entry=np.array_equal(control[:3],np.broadcast_to(start,(3,7))) and np.array_equal(
        control[3:],np.broadcast_to(goal,(3,7)))
    if 'continuous_validation' in report:
        from . import rxr75_singularity as singular
        original=backend
        try:singular.check_box(control.min(axis=0),control.max(axis=0))
        except ValueError as error:raise RobotError('实际姿态→首点进场奇异检查失败：'+str(error)) from error
        class GuardedEntry:
            def point_cloud_sample_count(self,velocity):
                count=getattr(original,'point_cloud_sample_count',None)
                return count(velocity) if count else 1

            def check_state(self,q):
                singular.check_state(original.algo,q,numerical_tolerance=.00075)
                original.check_state(q)
        backend=GuardedEntry()
    if not sample_geometry:
        for name,q in (('实际姿态',start),('轨迹首点',goal)):
            _cancel(cancel)
            try:
                backend.check_state(q.astype(np.float32).astype(float))
            except ValueError as error:
                failure=RobotError(f'实际姿态→首点进场端点检查失败（{name}）：{error}；未下发运动')
                failure.check_detail=getattr(error,'check_detail',None)
                raise failure from error
        return dict(status='endpoints_only_operator_disabled',passed=True,
            scope='actual_and_first_endpoints',sampled_geometry_checked=False,
            checked_endpoints=2,checked_curve_samples=0,internal_curve_checked=False,
            point_cloud_checked=point_cloud_checked,continuous_collision_proof=False,
            official_backend=backend_factory is None,restrictions_configured=plan['restrictions_configured'])

    from .continuous_curve_audit import audit
    # Only this independent actual->first curve is passed to the geometry audit.
    result=audit({'edges':[plan['edges'][0]]},backend,cancel,progress,
        exact_joint_chords=linear_entry)
    if not result['passed']:
        raise RobotError('实际姿态→首点进场曲线检查失败：'+result['reason']+'；未下发运动')
    return dict(result,scope='actual_to_first_only',sampled_geometry_checked=True,internal_curve_checked=False,
        point_cloud_checked=point_cloud_checked,
        official_backend=backend_factory is None,restrictions_configured=plan['restrictions_configured'],
        sampling='uniform_joint_chord_float32' if linear_entry else 'quintic')


def prepare(program,path,velocity,acceleration,*,speed_percent=100,jerk_deg_s3=6000.,
            sample_period_s=.005,entry_joint_deg=None,cancel=None,progress=None,
            entry_backend_factory=None,phase_index=None,interpolate_points=True,validated_bundle=None,
            sample_startup_geometry=True,entry_jerk_deg_s3=6000.):
    """Build fresh CANFD samples. Direct targets must fit the fixed tick grid."""
    from .program_snapshot import ValidatedEditorBundle
    _cancel(cancel);path=Path(path).resolve()
    if validated_bundle is None:
        validated_bundle=ValidatedEditorBundle.load(path,cancel=cancel)
    if not isinstance(validated_bundle,ValidatedEditorBundle):
        raise RobotError('CANFD缺少本次有效程序快照')
    if validated_bundle.program!=program:
        raise RobotError('插值规划的原关节程序发生变化')
    validated_bundle.verify(program=program,path=path)
    digest=validated_bundle.digest
    if type(interpolate_points) is not bool:raise RobotError('CANFD点间插值设置须为布尔值')
    if type(sample_startup_geometry) is not bool:raise RobotError('CANFD启动几何采样设置须为布尔值')
    report=validated_bundle.report
    options=dict(speed_percent=speed_percent,jerk_deg_s3=jerk_deg_s3,
        sample_period_s=sample_period_s,cancel=cancel)
    motion_program=program_for_execution(program,phase_index)
    internal=(_internal(motion_program,velocity,acceleration,options) if interpolate_points else
        build_direct(motion_program,velocity,acceleration,**options))
    _cancel(cancel)
    if entry_joint_deg is None:
        plan=copy.deepcopy(internal)
    else:
        entry_options=options
        if jerk_deg_s3 is None:
            if entry_jerk_deg_s3 is None:raise RobotError('CANFD实际进场必须设置有限的jerk上限')
            entry_options=dict(options,jerk_deg_s3=entry_jerk_deg_s3)
        plan=_with_entry(internal,entry_joint_deg,velocity,acceleration,entry_options)
    _geometry_not_checked(plan)
    plan.update(interpolate_points=interpolate_points,source_program=str(path),source_program_sha256=digest,hardware_executable=False,
        restriction_config=copy.deepcopy(program.get('restriction_config')),
        restrictions_configured=program.get('restriction_config') is not None,
        computation_policy=dict(mode='recompute_every_request',persistent_cache_read=False,
            persistent_cache_write=False,process_cache_used=False),
        entry_curve_audit=None,sample_startup_geometry=sample_startup_geometry)
    if phase_index is not None:
        plan.update(phase_index=phase_index,phase_name=motion_program['phases'][0]['name'])
    if interpolate_points:
        plan['limitations']=[s for s in plan['limitations'] if '必须重新检查' not in s]
        plan['limitations'].append('未检查内部插值曲线的关节范围、自碰撞、工具和限制点；原目标检查不等于新曲线检查')
    else:
        plan['curve_audit']['status']='not_applicable_direct_targets'
        try:plan['direct_dynamics']=check_direct_dynamics(plan)
        except ValueError as error:
            raise RobotError(f'关闭CANFD点间插值后，原始点不满足 {1/sample_period_s:g} Hz 直发条件：'
                             f'{error}；未下发运动') from error
    if entry_joint_deg is not None:
        plan['entry_curve_audit']=_check_entry(plan,program,path,report,cancel,progress,entry_backend_factory,
            sample_geometry=sample_startup_geometry)
    if 'continuous_validation' in report:
        from . import rxr75_singularity as singular
        try:plan['nominal_singularity_audit']=singular.check_plan(internal,singular.offline_algo(),cancel)
        except ValueError as error:raise RobotError('当前规划曲线奇异检查未通过：'+str(error)) from error
    if not interpolate_points and entry_joint_deg is not None:
        if sample_startup_geometry:
            from .continuous_curve_audit import audit
            backend,point_cloud_checked=_model_backend(plan,program,path,report,cancel,entry_backend_factory)
            result=audit(internal,backend,cancel,progress)
            if not result['passed']:
                knot=internal['knots'][result['failed_edge']+1]
                raise RobotError(f'CANFD原始点直发路径检查失败：{knot["phase"]} 第 {knot["index"]+1} 点入边；'
                                 f'{result["reason"]}；未下发运动')
            plan['direct_path_audit']=dict(result,scope='original_targets_and_sampled_joint_chords',
                point_cloud_checked=point_cloud_checked,sampled_geometry_checked=True)
        else:
            plan['direct_path_audit']=dict(status='operator_disabled',passed=False,
                scope='original_targets_and_sampled_joint_chords',sampled_geometry_checked=False,
                checked_curve_samples=0,point_cloud_checked=False,continuous_collision_proof=False)
    _cancel(cancel)
    validated_bundle.verify()
    return plan
