"""Official joint Force_Position_Move using the native 50/200Hz scheduler.

No SDK getters or Python callbacks on the sending thread. A constant first
reference establishes contact before the native contact gate releases the C2
reference. Calibrated tool-frame UDP feedback closes the acceptance checks.
"""
import json
import math
from pathlib import Path
import queue
import socket
import threading
import time
import uuid
import numpy as np
from scipy.spatial.transform import Rotation
from .client import RobotError,check,load_program
from .force_calibration import idle,sha
from .force_execution import validate_profile,match_force_directions,resolve_wiping_speed
from .force_contact import ContactTracker,failure_message,validate_execution_limits
from .force_limits import (DEFAULT_EXECUTION_LIMITS, wrench_limit_reason, wrench_stop_message,
    wrench_thresholds, wrench_violations)
from .force_wiping import TOOL_Z_FORCE_MOTION, make_draft
from .force_udp import ForceUDPFeedback
from .canfd_native import ForceNativeRunner
from .force_reference import reference_poses
from .force_debug import debug_fields
from .force_pose_feedback import encoder_pose, pose_errors, pose_within_limits, verify_readback_transform
from utils.transforms import matrix_to_pose, pose_to_matrix

DEFAULT_LIMITS = dict(DEFAULT_EXECUTION_LIMITS, endpoint_tangential_mm=3.)


def validate_limits(values,settings):
    return validate_execution_limits(values, DEFAULT_LIMITS, settings.target_force_n)


START_TOLERANCE_DEG=.010001


def start_comparison(reference,state,source,captured_at):
    q=np.asarray(state['joint'],float);target=np.asarray(reference,float)
    delta=q-target;axis=int(np.argmax(np.abs(delta)))
    return dict(source=source,reference_joint_deg=target.tolist(),feedback_joint_deg=q.tolist(),
        delta_deg=delta.tolist(),maximum_error_deg=float(abs(delta[axis])),maximum_error_joint=axis+1,
        tolerance_deg=START_TOLERANCE_DEG,receipt_monotonic_s=state.get('_feedback_monotonic'),
        compared_monotonic_s=captured_at,passed=bool(abs(delta[axis])<=START_TOLERANCE_DEG))


def require_start_comparison(detail):
    if not detail['passed']:
        raise RobotError(f"首帧与{detail['source']}实际关节反馈不一致：J{detail['maximum_error_joint']}差"
            f"{detail['maximum_error_deg']:.6f}° > {detail['tolerance_deg']:.6f}°，未开启力位透传")


def tool_offset_components_mm(reference,actual):
    """Project the position difference onto the current reference tool axes."""
    delta=1000.*(np.asarray(actual[:3])-np.asarray(reference[:3]))
    local=Rotation.from_euler('xyz',reference[3:]).inv().apply(delta)
    return float(np.linalg.norm(local[:2])),float(local[2])


def endpoint_tangential_error_mm(reference,actual):
    return tool_offset_components_mm(reference,actual)[0]


def native_stop_detail(code,limits,last_valid,*,tool_z_only=False,trigger=None):
    """Report the rejected native packet when the feedback thread captured it."""
    offset_label='实测TCP相对当前参考点的工具Z偏移' if tool_z_only else '实际TCP与当前参考TCP的位置差'
    reasons={1:('system_alarm','控制器系统报警'),2:('joint_alarm','关节报警'),
        3:('joint_disabled','关节未使能（使能标志非1，具体供电原因未判定）'),
        4:('incompatible_status','控制器运行状态不兼容'),5:('controller_stopped','运行中收到停止/暂停状态'),
        6:('joint_tracking_error','持续关节跟踪偏差超过5°/250ms'),7:('udp_parse_error','原生UDP解析异常'),
        8:('force_or_torque_limit',wrench_limit_reason(limits)),
        9:('tcp_position_limit',f"{offset_label}超过配置上限{limits['max_offset_mm']:g} mm"),
        10:('tcp_orientation_limit',f"实际TCP与当前参考TCP的姿态差超过配置上限{limits['max_tilt_deg']:g}°"),
       11:('tool_z_force_limit','归一工具Z接触力超过配置区间上限'),
       12:('contact_lost',f"实测接触力持续低于接触下限，超过{limits['lost_contact_s']:g}秒"),
       13:('force_error',f"实测力持续超出目标力带，超过{limits['force_error_timeout_s']:g}秒"),
       14:('tcp_feedback_mismatch','控制器回读TCP与实测关节正解差超过1 mm或0.2°'),
       15:('restriction_collision','实测关节触发环境禁区或工具/相机包络避碰')}
    reason_key,reason=reasons.get(code,('unknown_native_feedback_error',f'未知原生反馈错误（code={code}）'))
    thresholds={8:wrench_thresholds(limits),
        9:{'max_offset_mm':limits['max_offset_mm']},10:{'max_tilt_deg':limits['max_tilt_deg']},
        6:{'maximum_joint_tracking_error_deg':5.,'tracking_error_duration_ms':250.},
        11:{key:limits[key] for key in ('contact_min_force_n','contact_max_force_n')
            if limits.get(key) is not None}}
    def context_for(row):
        if not row:return None
        execution=row.get('execution',{});state=row.get('state',{})
        wrench=state.get('force',{}).get('tool_zero_force_data')
        return dict(reference_sample_index=execution.get('reference_sample_index'),
            response_monotonic_s=row.get('response_monotonic_s'),
            tcp_position_error_mm=row.get('tcp_position_error_mm'),
            tcp_orientation_error_deg=row.get('tcp_orientation_error_deg'),
            tool_xy_offset_mm=execution.get('tool_xy_offset_mm'),
            tool_z_offset_mm=execution.get('tool_z_offset_mm'),
            tool_wrench_n_nm=list(wrench) if wrench is not None else None,
            force_norm_n=math.hypot(*wrench[:3]) if wrench is not None else None,
            torque_norm_nm=math.hypot(*wrench[3:]) if wrench is not None else None)
    def format_values(context):
        fields = [f'{label}{context[key]:{number}}{unit}' for key,label,unit,number in (
            ('tcp_position_error_mm','TCP总偏移',' mm','.3f'),('tool_xy_offset_mm','工具XY',' mm','.3f'),
            ('tool_z_offset_mm','工具Z',' mm','+.3f'),('tcp_orientation_error_deg','姿态差','°','.3f'),
            ('torque_norm_nm','合力矩',' N·m','.3f')) if context[key] is not None]
        wrench = context['tool_wrench_n_nm']
        if wrench is not None:
            if 'max_force_n' in limits:
                fields.append(f"合力{context['force_norm_n']:.3f} N")
            else:
                fields.append(f'工具 Fx {wrench[0]:+.3f} / Fy {wrench[1]:+.3f} / Fz {wrench[2]:+.3f} N')
        return '，'.join(fields)

    context=context_for(last_valid)
    trigger_context=context_for(trigger)
    violations = None
    if trigger_context:
        wrench = trigger_context['tool_wrench_n_nm']
        if code == 8 and wrench is not None:
            violations = wrench_violations(wrench, limits)
            if violations:
                reason = wrench_stop_message(violations)
        note=f"触发帧参考样本 {trigger_context['reference_sample_index']}：{format_values(trigger_context)}。"
    else:
        note='最后缓存是此前最近有效反馈，并非触发异常/越界帧；触发帧未导出，其实际数值未知。'
        if context:
            values=format_values(context)
            if values:note+=' 最近有效反馈上下文（不是触发值）：'+values+'。'
        else:note+=' 尚无最近有效反馈可供上下文参考。'
    return dict(native_feedback_error=code,reason_code=reason_key,reason=reason,
        thresholds=thresholds.get(code,{}),trigger_feedback_available=bool(trigger_context),
        trigger_feedback_context=trigger_context, trigger_wrench_violations=violations,
        last_valid_feedback_context=context,feedback_note=note,
        message=f'原生反馈错误code={code}：'+reason+'；'+note)


def bound_restriction_model(program,program_path):
    """Bind this run's frozen model, never a previous ordinary-run checker."""
    from .restriction_points import active_config,RestrictionModel
    config=program.get('restriction_config')
    if config is None or not active_config(config):return None
    return RestrictionModel(Path(program_path).resolve().parent/'models',config,program['tool_geometry_mm'])


def execute(client,root,program_path,profile_path,settings,phase_index,limits,*,cancel,
            on_sample=None,confirmed=False,frequency_hz=200,verify_endpoint_position=True,
            runner_factory=ForceNativeRunner,feedback_factory=ForceUDPFeedback,speed_percent=None,
            visual_servo=None):
    if confirmed is not True:raise RobotError('真实力位透传需要本次明确的运动授权')
    if type(verify_endpoint_position) is not bool:raise ValueError('末点位置验收选项须为布尔值')
    client.last_force_summary=None
    speed=resolve_wiping_speed(client,speed_percent)
    preparation_started=time.monotonic();stage_timings={}
    def timed(label,operation):
        stamp=time.monotonic()
        try:return operation()
        finally:stage_timings[label]=round(time.monotonic()-stamp,6)
    settings.validate();limits=validate_limits(limits,settings)
    sdk_parameters=settings.sdk_parameters()
    tool_z_only=tuple(sdk_parameters['control_mode'])==TOOL_Z_FORCE_MOTION
    if visual_servo is not None and not tool_z_only:
        raise RobotError('视觉伺服仅支持 XY 运动、Z 恒力、姿态随轨迹的关节力位透传')
    from .canfd_profile import force_profile
    timing=force_profile(frequency_hz);period=timing['period_s']
    if cancel():raise RobotError('力位透传准备已取消')
    profile_digest=sha(profile_path)
    profile=timed('initial_profile_validation',lambda:validate_profile(client,profile_path))
    if sha(profile_path)!=profile_digest:raise RobotError('验证期间力传感器配置变化')
    idle(client)
    match_force_directions(profile,settings)
    program,digest=timed('initial_program_validation',lambda:load_program(program_path))
    draft=timed('original_target_fk_and_validation',lambda:make_draft(program,program_path,settings,[phase_index]))
    restriction_model=bound_restriction_model(program,program_path)
    tcp_values=np.asarray(draft['tool_tcp_mm_deg'],float)
    tool_pose=[*(tcp_values[:3]/1000),*np.deg2rad(tcp_values[3:])]
    if not np.allclose(tool_pose,profile['tool']['pose'],atol=1e-5,rtol=0):raise RobotError('⑥轨迹TCP与⑦标定工具不一致')
    points=draft['phases'][phase_index]['points']
    if len(points)<2:raise RobotError('接触段至少需要2点')
    initial=client.verified_feedback()['state'];initial_stamp=time.monotonic()
    first=np.asarray(points[0]['brush_pose_m_rad'])
    from .offline_kinematics import Arm
    model_path=Path(program_path).parent/'models/physical_model.urdf'
    model_hashes=draft.get('model_sha256') or {}
    model_digest=model_hashes.get('physical_model.urdf')
    if model_digest and sha(model_path)!=model_digest:raise RobotError('准备期间轨迹绑定的URDF变化')
    model=Arm(model_path)
    tcp=pose_to_matrix(tool_pose)
    correction=None
    correction_report=None
    nominal=matrix_to_pose(encoder_pose(model,tcp,initial['joint']))
    raw_difference_mm,raw_difference_deg=pose_errors(nominal,initial['pose'])
    # Frame integrity compares the SAME joints, irrespective of the operator's
    # allowed path deviation or how far the arm is from the first way point.
    if raw_difference_mm>1. or raw_difference_deg>.2:
        correction,correction_report=timed('verify_controller_tcp_readback',lambda:verify_readback_transform(
            client,profile,model,tcp,initial,first,limits))

    def checked_pose(state, *, already_normalized=False):
        pose=state['pose']
        if correction is None:return pose
        if not already_normalized:
            pose=matrix_to_pose(pose_to_matrix(pose)@correction)
        joint_pose=matrix_to_pose(encoder_pose(model,tcp,state['joint']))
        distance,angle=pose_errors(joint_pose,pose)
        if distance>1. or angle>.2:
            raise RobotError(f'控制器回读坐标复核失败，换算后与实际关节正解差 {distance:.3f} mm / {angle:.3f}°')
        return pose

    if not pose_within_limits(first,checked_pose(initial),limits):
        raise RobotError('刷头偏离接触段首点，请先定位；未开启力位透传')
    arm=client.require()
    for name in ('rm_start_force_position_move','rm_force_position_move','rm_stop_force_position_move'):
        if not callable(getattr(arm,name,None)):raise RobotError('SDK缺少力位透传接口 '+name)
    velocity,acceleration=client.keypoint_dynamics()
    from .continuous_joint_plan import build
    from .canfd_stream import samples_for
    selected={'phases':[program['phases'][phase_index]]}
    plan_options=dict(speed_percent=speed,
        jerk_deg_s3=client.config.plan_jerk_deg_s3,cancel=cancel,sample_period_s=period)
    # Compute the immutable original-target body before freezing an entry state.
    body_plan=timed('internal_time_plan',lambda:build(selected,velocity,acceleration,**plan_options))
    singular_algo=None;nominal_guard=None
    if 'kinematic_validation' in program:
        from . import rxr75_singularity as singular
        try:
            singular_algo=singular.offline_algo()
            nominal_guard=timed('nominal_singularity_check',lambda:singular.check_plan(body_plan,singular_algo,cancel))
        except ValueError as error:raise RobotError('所选接触段参考曲线奇异检查未通过：'+str(error)) from error
    body_samples=timed('internal_samples',lambda:samples_for(body_plan,cancel))
    body_poses=timed('internal_tcp_reference_fk',lambda:reference_poses(body_samples,model,tcp,cancel))
    plan=body_plan;samples=body_samples;poses=body_poses
    if model_digest and sha(model_path)!=model_digest:raise RobotError('TCP参考生成期间URDF变化')
    # Always precompute before feedback subscription: Python FK and JSON I/O
    # must not delay an already active force loop's watchdog.
    folder=Path(root)/'force_stream_runs'/(time.strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8])
    folder.mkdir(parents=True,exist_ok=False)
    contact_tracker=ContactTracker(settings,limits)
    summary=dict(mode='force_joint_stream',execution_api='rm_start_force_position_move → rm_force_position_move → rm_stop_force_position_move',
        frequency_hz=frequency_hz,period_s=period,settings=settings.__dict__,limits=limits,
        speed_percent=speed,speed_application='joint_time_plan',
        nominal_singularity_audit=nominal_guard,
        effective_sdk_parameters=sdk_parameters,contact_acceptance_policy=contact_tracker.policy,
        runtime_offset_metric='current_reference_tool_z' if tool_z_only else 'tcp_distance',
        contact_min_force_n=limits['contact_min_force_n'],contact_max_force_n=limits['contact_max_force_n'],
        contact_force_in_range=None,target_force_verified=False,target_force_stable_for_s=0.,
        sdk_command_force_z_n=settings.tool_z_sign*settings.target_force_n,
        expected_measured_force_z_n=settings.expected_measured_force_z(),
        measured_force_z_sign=settings.effective_measured_force_z_sign,
        program_path=str(program_path),program_sha256=digest,profile_path=str(profile_path),
        diagnostic_thresholds_skipped_by_operator=profile.get('diagnostic_thresholds_skipped_by_operator',False),
        skipped_failed_checks=profile.get('skipped_failed_checks',[]),
        profile_sha256=profile_digest,model_sha256=model_hashes,phase_index=phase_index,
        completed=False,contact_verified=False,contact_ever_detected=False,start_acknowledged=False,
        endpoint_position_check_enabled=verify_endpoint_position,
        endpoint_position_verified=False if verify_endpoint_position else None,
        original_joint_references_preserved=True,actual_joints_may_differ=True,per_sample_collision_scan=False,
        persistent_cache_used=False,physical_contact_commissioned=False,force_sample_count=0,stop_errors=[],
        stage_timings_s=stage_timings,initial_joint_deg=list(initial['joint']),
        initial_feedback_monotonic_s=initial.get('_feedback_monotonic'),initial_read_monotonic_s=initial_stamp,
        initial_raw_tcp_vs_encoder_fk_mm=raw_difference_mm,initial_raw_tcp_vs_encoder_fk_deg=raw_difference_deg,
        preparation_started_monotonic_s=preparation_started,start_comparisons=[],
        first_sample_source='not_frozen_until_preparation_complete',
        internal_plan_summary=body_plan['summary'])
    if correction_report is not None:summary['controller_pose_correction']=correction_report
    client.last_force_summary=summary
    runner=runner_factory();feedback=feedback_factory(client);monitor=None;publisher=None;vision=None
    native_contact=hasattr(runner,'configure_contact_guard')
    native_restrictions=restriction_model is not None and native_contact
    summary['contact_guard_source']='native_udp' if native_contact else 'python_feedback'
    summary['restriction_guard_source']=('native_udp' if native_restrictions else
        'python_feedback' if restriction_model is not None else None)
    summary['python_watchdog_timeout_ms']=None if native_contact else 100
    ready=threading.Event();end=threading.Event();condition=threading.Condition();messages=queue.Queue(maxsize=128)
    failures=[];latest=[None];latest_record=[None];started=False;start_attempted=False;origin=[None];primary=None;released=[False]
    monitor_progress=dict(stage='starting',last_processed_monotonic_s=None,maximum_processed_gap_ms=0.,
        active_packet_monotonic_s=None,restriction_check_started_monotonic_s=None,
        restriction_checks_completed=0,maximum_restriction_check_wall_ms=0.,
        maximum_restriction_check_cpu_ms=0.)
    runner.configure_frequency(frequency_hz)
    def stopped():
        if cancel():raise RobotError('力位透传已取消，不自动续发')

    def rejected_frame(packet):
        state=packet['state'];stamp=state['_feedback_monotonic'];sent=packet['sent_samples']
        index=min(max(0,sent-1),len(samples)-1);reference=poses[index]
        xy,z=tool_offset_components_mm(reference,state['pose'])
        measured=state['force']['tool_zero_force_data'][2]*settings.effective_measured_force_z_sign
        contact=dict(stage='streaming' if packet['contact_released'] else 'establishing_contact',
            contact_present=measured>=(contact_tracker.minimum if contact_tracker.range_enabled else limits['contact_threshold_n']),
            contact_gate_released=packet['contact_released'],normalized_contact_pressure_n=measured)
        execution=dict(reference_sample_index=index,sent_samples=sent,reference_brush_pose_m_rad=reference.tolist(),
            tool_xy_offset_mm=xy,tool_z_offset_mm=z,**contact)
        fields=debug_fields(state=state,joint_reference=samples[index],reference_pose=reference,
            target_force_z=settings.expected_measured_force_z(),contact=contact,trajectory_index=index,
            force_control_enabled=started,now=time.monotonic())
        return dict(source='controller_udp_native_force_rejected',response_monotonic_s=stamp,state=state,
            execution=execution,feedback_is_trigger_frame=True,native_feedback_error=packet['error'],**fields)

    def publish():
        try:
            with (folder/'force_feedback.jsonl').open('x',encoding='utf-8') as stream:
                while not end.is_set() or not messages.empty():
                    try:row=messages.get(timeout=.02)
                    except queue.Empty:continue
                    stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
                    if on_sample:on_sample(row)
        except BaseException as error:failures.append(error);runner.cancel();ready.set()
    def observe():
        last_emit=0.;endpoint_since=None;current_row=None
        def record(row):
            row['sequence']=summary['force_sample_count']+1
            try:messages.put_nowait(row)
            except queue.Full:summary['visual_log_samples_dropped']=summary.get('visual_log_samples_dropped',0)+1
            summary['force_sample_count']+=1
        try:
            while not end.is_set():
                if cancel():runner.cancel();return
                # Native rejects an unsafe packet before publishing it. A read
                # exception therefore has no current row, only older context.
                current_row=None
                monitor_progress['stage']='waiting_for_udp_frame'
                try:state=runner.read_feedback()
                except socket.timeout:continue
                if state is None:continue
                now=time.monotonic();stamp=state['_feedback_monotonic']
                monitor_progress.update(stage='processing_feedback',active_packet_monotonic_s=stamp)
                current_row=dict(source='controller_udp_force',timestamp_origin='host_kernel_udp_receive',
                    response_monotonic_s=stamp,read_latency_s=max(0,now-stamp),force_state_skew_s=0.,
                    sensor_and_pose_hardware_synchronized=False,force=state.get('force'),state=state)
                sent=state.get('_force_sent_samples')
                if sent is None:sent=runner.stats()['sent_samples']
                k=min(max(0,sent-1),len(samples)-1)
                wrench=np.asarray(state['force']['tool_zero_force_data'],float)
                if wrench.shape!=(6,) or not np.isfinite(wrench).all():raise RobotError('缺少有效的工具六维外力')
                target=poses[k]
                pose=np.asarray(state['pose'] if native_contact else checked_pose(state,already_normalized=True))
                xy_offset,z_offset=tool_offset_components_mm(target,pose)
                error_mm=math.hypot(xy_offset,z_offset)
                angle=(Rotation.from_euler('xyz',target[3:]).inv()*Rotation.from_euler('xyz',pose[3:])).magnitude()
                measured=float(wrench[2]*settings.effective_measured_force_z_sign)
                activation_origin=origin[0]
                active_sample=(started and activation_origin is not None
                    and stamp>=activation_origin and now>=activation_origin)
                if native_contact:
                    contact=contact_tracker.observe_native(stamp,measured,state['_force_contact'])
                    released[0]=contact['contact_verified']
                else:
                    contact=contact_tracker.update(now,measured,started=active_sample,origin=activation_origin)
                in_force=contact['in_force'];tangent_mm=endpoint_tangential_error_mm(poses[-1],pose)
                summary['contact_ever_detected']=contact['contact_ever_detected']
                summary['contact_verified']=contact['contact_verified']
                summary['contact_force_in_range']=contact['contact_force_in_range']
                summary['target_force_verified']=contact['target_force_verified']
                summary['target_force_stable_for_s']=contact['target_force_stable_for_s']
                summary['last_feedback']=dict(sent_samples=sent,reference_sample_index=k,tool_z_force_n=measured,
                    effective_sdk_parameters=summary['effective_sdk_parameters'],
                    normalized_contact_pressure_n=measured,controller_tool_z_force_n=float(wrench[2]),
                    tcp_error_mm=float(error_mm),orientation_error_deg=float(np.rad2deg(angle)),
                    tool_xy_offset_mm=xy_offset,tool_z_offset_mm=z_offset,
                    endpoint_tangential_error_mm=tangent_mm,feedback_age_ms=(now-stamp)*1000,
                    contact_gate_released=released[0],**contact)
                current_row['execution']=dict(phase=draft['phases'][phase_index]['name'],
                    reference_xyz_m=target[:3].tolist(),desired_tool_z_force_n=settings.target_force_n*settings.tool_z_sign,
                    expected_measured_force_z_n=settings.expected_measured_force_z(),
                    reference_brush_pose_m_rad=target.tolist(),
                    contact_detected=contact['contact_present'],**summary['last_feedback'])
                if vision is not None:
                    active = (active_sample and contact['contact_verified'] and contact['contact_present']
                              and contact['stable_for_s'] >= limits['contact_settle_s']
                              and state['arm_current_status']=='move_through_force_pose')
                    visual = vision.feedback(runner,stamp,pose,k,active)
                    current_row['execution']['visual_servo']=visual
                    if 'applied_sample_index' in visual:
                        j=visual['applied_sample_index']
                        visual['sent_joint_deg']=(samples[j]+np.asarray(visual['applied_joint_deg'])).tolist()
                if not native_contact:
                    monitor_progress['stage']='checking_safety'
                    if now-stamp>.1:raise RobotError('力位透传UDP反馈超过100ms')
                    violations = wrench_violations(wrench, limits)
                    if violations:
                        current_row['wrench_limit_violations'] = violations
                        current_row['execution']['failure_code'] = 'force_or_torque_limit'
                        raise RobotError(wrench_stop_message(violations))
                    offset=abs(z_offset) if tool_z_only and active_sample else error_mm
                    if offset>limits['max_offset_mm']:
                        raise RobotError('力位补偿超出工具Z偏移上限' if tool_z_only and active_sample
                            else '力位补偿超出TCP位移配置边界')
                    if angle>np.deg2rad(limits['max_tilt_deg']):
                        raise RobotError('力位补偿超出姿态配置边界')
                    if started and state['arm_current_status'] in ('stop','slow_stop') and now-origin[0]>.1:
                        raise RobotError('力位透传收到控制器停止状态')
                    if contact['failure_code']:raise RobotError(failure_message(contact,limits))
                    if restriction_model is not None and now-last_emit>=.05:
                        check_started=time.monotonic()
                        cpu_started=time.thread_time()
                        monitor_progress.update(stage='checking_restrictions',
                            restriction_check_started_monotonic_s=check_started)
                        try:
                            restriction_model.check_state(state['joint'])
                            monitor_progress['restriction_checks_completed']+=1
                        finally:
                            monitor_progress.update(
                                maximum_restriction_check_wall_ms=max(monitor_progress['maximum_restriction_check_wall_ms'],
                                    (time.monotonic()-check_started)*1000),
                                maximum_restriction_check_cpu_ms=max(monitor_progress['maximum_restriction_check_cpu_ms'],
                                    (time.thread_time()-cpu_started)*1000))
                    if contact['contact_verified'] and not released[0]:
                        runner.release_contact();released[0]=True
                        summary['last_feedback']['contact_gate_released']=True
                        current_row['execution']['contact_gate_released']=True
                    accepted_force=contact['contact_force_in_range'] if contact_tracker.range_enabled else in_force
                    position_ok=not verify_endpoint_position or tangent_mm<=limits['endpoint_tangential_mm']
                    endpoint=(sent>=len(samples) and accepted_force and position_ok
                        and max(abs(v) for v in state['joint_speed_deg_s'])<=.5)
                    endpoint_since=(endpoint_since or now) if endpoint else None
                    settled=endpoint_since is not None and now-endpoint_since>=.1
                    runner.feedback(int(stamp*1e9),settled)
                previous_stamp=monitor_progress['last_processed_monotonic_s']
                if previous_stamp is not None:
                    monitor_progress['maximum_processed_gap_ms']=max(monitor_progress['maximum_processed_gap_ms'],
                        (stamp-previous_stamp)*1000)
                monitor_progress.update(stage='formatting_diagnostics',last_processed_monotonic_s=stamp,
                    restriction_check_started_monotonic_s=None)
                fields=debug_fields(state=state,joint_reference=samples[k],reference_pose=target,
                    target_force_z=settings.expected_measured_force_z(),contact=contact,trajectory_index=k,
                    force_control_enabled=started,now=now)
                current_row.update(fields);summary['last_debug_fields']=fields
                with condition:
                    latest[0]=state;latest_record[0]=current_row
                    summary['last_valid_feedback']=current_row;condition.notify_all()
                ready.set()
                if now-last_emit>=.05:
                    record(current_row);last_emit=now
        except BaseException as error:
            if current_row is not None:
                if 'execution_phase' not in current_row and 'execution' in current_row:
                    current_row.update(debug_fields(state=state,joint_reference=samples[k],reference_pose=target,
                        target_force_z=settings.expected_measured_force_z(),contact=contact,trajectory_index=k,
                        force_control_enabled=started,now=now))
                current_row['failure']=str(error);summary['trigger_feedback']=current_row
                current_row['force_control_stop_reason']=str(error)
                summary['failure_code']=current_row.get('execution',{}).get('failure_code')
                record(current_row)
            failures.append(error);runner.cancel();ready.set()
            with condition:condition.notify_all()
    try:
        stopped();runner.bind_sdk(arm)
        if hasattr(runner,'prepare_realtime'):summary['realtime_setup']=timed('native_realtime_setup',runner.prepare_realtime)
        current_program,current_digest=timed('final_program_validation',lambda:load_program(program_path))
        if current_program!=program or current_digest!=digest:raise RobotError('准备期间源轨迹变化')
        if sha(profile_path)!=summary['profile_sha256']:raise RobotError('准备期间力传感器配置变化')
        if timed('final_profile_validation',lambda:validate_profile(client,profile_path))!=profile:raise RobotError('准备期间力传感器配置或活动工具变化')
        if visual_servo is not None:
            from .visual_servo import VisualServo
            if not native_contact:
                raise RobotError('视觉伺服需要原生接触与位姿保护')
            vision=timed('prepare_visual_servo',lambda:VisualServo(
                visual_servo,program,program_path,model,tcp,body_samples,cancel))
            summary.update(visual_servo=vision.report,original_joint_references_preserved=not vision.correct,
                           nominal_plan_preserved=True)
            if vision.correct:
                from .continuous_joint_plan import _timing_limits
                physical=np.rad2deg(model.limits)
                low,high=client.limits()
                margin=client.config.joint_limit_margin_deg
                bounds=np.column_stack((np.maximum(physical[:,0],low)+margin,
                                        np.minimum(physical[:,1],high)-margin))
                dynamics=_timing_limits(velocity,acceleration,client.config.plan_jerk_deg_s3,speed,period)
            timed('open_visual_depth',vision.open)
            stopped()
        if hasattr(runner,'activate_timing'):
            timed('activate_temporary_cpu_latency_request',runner.activate_timing)
            summary['temporary_cpu_idle_latency_us']=0
        timed('configure_udp_feedback',feedback.open)
        # All heavyweight preparation and controller configuration precedes the
        # new actual-entry read. Only a short rest-to-rest C2 prefix is rebuilt.
        idle(client);fresh=client.verified_feedback()['state'];fresh_stamp=time.monotonic();stopped()
        if not pose_within_limits(first,checked_pose(fresh),limits):
            raise RobotError('准备后刷头偏离接触段首点，请重新定位；未开启力位透传')
        drift=max(abs(a-b) for a,b in zip(fresh['joint'],initial['joint']))
        summary['preparation_joint_drift_deg']=drift
        if drift>.15:raise RobotError(f'准备期间实际关节变化{drift:.6f}° > 0.15°，请停稳并重新定位；未开启力位透传')
        if restriction_model is not None:restriction_model.check_state(fresh['joint'])
        def fresh_entry():
            from .continuous_execution_plan import _with_entry
            entry_program={'phases':[dict(name=selected['phases'][0]['name'],
                waypoints_deg=[selected['phases'][0]['waypoints_deg'][0]])]}
            entry_plan=build(entry_program,velocity,acceleration,entry_joint_deg=list(fresh['joint']),**plan_options)
            if singular_algo is not None:
                try:summary['actual_entry_singularity_audit']=singular.check_plan(entry_plan,singular_algo,cancel)
                except ValueError as error:raise RobotError('当前关节→接触首点奇异检查未通过：'+str(error)) from error
            prefix=samples_for(entry_plan,cancel)[:-1]
            prefix_poses=reference_poses(prefix,model,tcp,cancel)
            combined=_with_entry(body_plan,list(fresh['joint']),velocity,acceleration,plan_options)
            return combined,np.ascontiguousarray(np.concatenate([prefix,body_samples])),\
                np.ascontiguousarray(np.concatenate([prefix_poses,body_poses]))
        plan,samples,poses=timed('fresh_actual_entry_prefix',fresh_entry)
        entry_delta=np.asarray(fresh['joint'],float)-np.asarray(selected['phases'][0]['waypoints_deg'][0],float)
        entry_axis=int(np.argmax(np.abs(entry_delta)))
        summary.update(first_sample_source='fresh_actual_feedback_after_all_heavy_preparation',
            first_sample_joint_deg=samples[0].tolist(),first_sample_feedback_monotonic_s=fresh.get('_feedback_monotonic'),
            first_sample_read_monotonic_s=fresh_stamp,plan_summary=plan['summary'],
            fresh_entry_maximum_joint_difference_deg=float(abs(entry_delta[entry_axis])),
            fresh_entry_maximum_joint_difference_axis=entry_axis+1,
            fresh_entry_joint_delta_deg=entry_delta.tolist(),fresh_entry_duration_s=plan['edges'][0]['duration_s'],
            fresh_entry_sample_count=plan['edges'][0]['ticks'])
        runner.configure_force(settings,limits,poses)
        if correction is not None:runner.configure_pose_feedback(correction)
        if native_contact:runner.configure_contact_guard(settings,limits,model,tcp,verify_endpoint_position)
        if native_restrictions:runner.configure_restriction_guard(model,restriction_model)
        if vision is not None and vision.correct:
            runner.configure_visual_servo(vision.maps,len(samples)-len(body_samples),bounds,*dynamics)
        runner.attach_feedback(feedback,samples,client.config.target_tolerance_deg)
        publisher=threading.Thread(target=publish,name='force-visualization',daemon=True);publisher.start()
        monitor=threading.Thread(target=observe,name='force-feedback',daemon=True);monitor.start()
        if not ready.wait(2):raise RobotError('2秒未收到有效工具坐标力/位姿UDP，未开力位透传')
        if failures:raise RobotError('力位透传反馈准备失败：'+str(failures[0]))
        if vision is not None:
            vision.start(poses,len(samples)-len(body_samples))
            timed('prestart_visual_check',lambda:vision.check_ready(lambda:cancel() or bool(failures)))
        if not native_contact:runner.enable_monitor_watchdog(.1)
        stopped()
        with client.lock:
            # Getters finish before force mode activation and native sends.
            current=client.verified_feedback()['state']
            comparison=start_comparison(samples[0],current,'最新SDK',time.monotonic())
            summary['start_comparisons'].append(comparison);require_start_comparison(comparison)
            idle(client)
            barrier=time.monotonic();deadline=barrier+2
            with condition:
                while True:
                    stopped()
                    if failures:raise RobotError(str(failures[0]))
                    row=latest[0];now=time.monotonic()
                    if row and row['_feedback_monotonic']>=barrier and now-row['_feedback_monotonic']<=.02:
                        comparison=start_comparison(samples[0],row,'新鲜UDP',now)
                        summary['start_comparisons'].append(comparison)
                        status=row['arm_current_status'];speeds=list(row['joint_speed_deg_s'])
                        maximum_speed=max(abs(x) for x in speeds);allowed_statuses=('idle','stop')
                        status_ok=status in allowed_statuses;speed_ok=maximum_speed<=.5
                        reasons=[]
                        if not status_ok:reasons.append('启动前状态仅允许idle或stop')
                        if not speed_ok:reasons.append('关节速度超过停稳阈值')
                        if not comparison['passed']:reasons.append('关节首帧比较未通过')
                        summary['prestart_state_check']=dict(raw_status=status,joint_speed_deg_s=speeds,
                            maximum_joint_speed_deg_s=maximum_speed,maximum_allowed_joint_speed_deg_s=.5,
                            accepted_statuses=list(allowed_statuses),joint_comparison_passed=comparison['passed'],
                            passed=not reasons,reason='；'.join(reasons) if reasons else '状态允许、速度停稳且关节首帧比较通过')
                        require_start_comparison(comparison)
                        if not pose_within_limits(first,row['pose'],limits):
                            raise RobotError('启动前刷头偏离接触段首点，请重新定位；未开启力位透传')
                        if not status_ok or not speed_ok:
                            raise RobotError(f'首帧复核时机械臂未空闲停稳：实际状态={status!r}，'
                                f'最大关节速度{maximum_speed:.6f}°/s，停稳阈值≤0.500000°/s，'
                                '启动前仅允许idle/stop；未开启力位透传')
                        break
                    if now>=deadline:raise RobotError('启动前没有新鲜力位UDP反馈')
                    condition.wait(.01)
            client.cancelled.clear();client._canfd_native=runner;stopped()
            summary['first_sample_age_at_start_ms']=(time.monotonic()-fresh_stamp)*1000
            stage_timings['total_preparation_before_start']=round(time.monotonic()-preparation_started,6)
            if vision is not None:
                if failures:raise RobotError(str(failures[0]))
                if not vision.ready():raise RobotError('开启前视觉反馈失效，未开启力位透传')
            start_attempted=True
            check(arm.rm_start_force_position_move(),'Start_Force_Position_Move未明确成功')
            summary['start_acknowledged']=True;origin[0]=time.monotonic();started=True
            stopped()
            code=runner.run(samples,client.config.point_timeout_s)
            returned=time.monotonic()
            progress=monitor_progress.copy()
            for stamp_key,age_key in (
                ('last_processed_monotonic_s','last_processed_packet_age_ms'),
                ('active_packet_monotonic_s','active_packet_age_ms'),
                ('restriction_check_started_monotonic_s','restriction_check_elapsed_ms'),
            ):
                stamp=progress[stamp_key]
                progress[age_key]=None if stamp is None else max(0.,(returned-stamp)*1000)
            summary['python_monitor_at_native_return']=progress
            summary.update(runner.stats(),native_return_code=code)
            native_error=summary.get('native_feedback_error',0)
            if native_error or code==10:
                packet=runner.read_rejected_feedback() if hasattr(runner,'read_rejected_feedback') else None
                trigger=rejected_frame(packet) if packet and packet['error']==native_error else None
                if trigger:summary['native_trigger_feedback']=trigger
                detail=native_stop_detail(native_error,limits,summary.get('last_valid_feedback'),
                    tool_z_only=tool_z_only,trigger=trigger)
                summary['native_stop_detail']=detail
                if trigger:raise RobotError('力位透传停止：'+detail['message'])
            if failures:
                detail=summary.get('native_stop_detail')
                raise RobotError((detail['message']+'；监视线程：' if detail else '')+str(failures[0]))
            if code:
                endpoint_timeout='末点力/位姿确认超时' if verify_endpoint_position else '末点力/停稳确认超时'
                reasons={1:'取消',2:'发送超出绝对时限',3:'发送周期异常，禁止追赶补发',4:'SDK发送失败',5:'UDP反馈超过100ms',
                    6:endpoint_timeout,7:'参数或ABI无效',8:'实时调度不可用',9:'CPU3不可用',10:'力/位姿/报警越界',
                    11:'原生接触建立超时',12:'力控监视线程超过100ms未更新'
                    + ('（正在检查环境/相机包络）' if progress['stage']=='checking_restrictions' else ''),
                    13:'视觉纠偏超过400ms未获得有效图像与接触反馈',14:'视觉修正超出关节或运动学限值',
                    15:'视觉修正目标触及限制区域',16:'视觉修正量或时间戳无效'}
                detail=summary.get('native_stop_detail')
                raise RobotError('力位透传停止：'+(detail['message'] if code==10 and detail else reasons.get(code,str(code))))
            stopped()
            verified=summary['contact_released'] if native_contact else summary['contact_verified']
            if not verified or not summary.get('native_endpoint_verified'):
                raise RobotError('未取得接触稳定及末点真实反馈确认')
            summary['contact_verified']=True
            summary['completed']=True
            if verify_endpoint_position:summary['endpoint_position_verified']=True
    except BaseException as error:
        primary=error;summary['error']=str(error);runner.cancel()
        raise RobotError(str(error)+'；力位透传报告：'+str(folder/'result.json')) from error
    finally:
        end.set();runner.cancel()
        if start_attempted:
            # Start timeout has unknown state too: always attempt the matching
            # force-stream OFF, never substitute ordinary stop_force_position.
            for method in ('rm_stop_force_position_move','rm_set_arm_stop'):
                try:
                    with client.lock:check(getattr(arm,method)(),method)
                except Exception as error:summary['stop_errors'].append(method+': '+str(error))
        # Force OFF must precede potentially slow logging callbacks and joins.
        if monitor:monitor.join(timeout=1)
        if vision is not None:
            try:vision.close()
            except Exception as error:summary['stop_errors'].append('释放视觉伺服：'+str(error))
        if publisher:publisher.join(timeout=2)
        try:runner.stop_feedback()
        except Exception as error:summary['stop_errors'].append('停止UDP接收：'+str(error))
        client._canfd_native=None
        try:feedback.close()
        except Exception as error:summary['stop_errors'].append('UDP恢复：'+str(error))
        try:runner.close()
        except Exception as error:summary['stop_errors'].append('关闭透传内核：'+str(error))
        # Pair force/joints, contact timers and references from one observation.
        # A trigger is raised before latest is published, so latest alone would
        # mix a previous healthy state with the failing frame's contact timers.
        if summary.get('native_trigger_feedback'):summary['trigger_feedback']=summary.pop('native_trigger_feedback')
        terminal_row=summary.get('trigger_feedback') or latest_record[0]
        execution=terminal_row.get('execution',{}) if terminal_row else {}
        state=terminal_row['state'] if terminal_row else initial
        index=execution.get('reference_sample_index',summary.get('sent_samples',0)-1)
        k=min(max(0,int(index)),len(samples)-1)
        terminal_reference=execution.get('reference_brush_pose_m_rad',poses[k])
        terminal_joint_reference=terminal_row.get('joint_reference',samples[k]) if terminal_row else samples[k]
        summary['terminal_feedback_source']='trigger_feedback' if summary.get('trigger_feedback') else (
            'latest_complete_observation' if terminal_row else 'initial_before_feedback')
        if summary.get('native_stop_detail') and not summary.get('trigger_feedback'):
            summary['terminal_feedback_source']='last_valid_feedback_before_native_stop' if terminal_row else 'initial_before_feedback'
            summary['terminal_feedback_note']=summary['native_stop_detail']['feedback_note']
        reason=str(primary) if primary else 'completed' if summary['completed'] else 'not_started'
        if summary['stop_errors']:reason+='；退出异常：'+'；'.join(summary['stop_errors'])
        terminal=debug_fields(state=state,joint_reference=terminal_joint_reference,reference_pose=terminal_reference,
            target_force_z=settings.expected_measured_force_z(),contact=execution,
            trajectory_index=k,force_control_enabled=None if summary['stop_errors'] else False,
            now=time.monotonic(),stop_reason=reason,execution_phase='stopped')
        if terminal_row:
            for name in ('tool_xy_offset_mm','tool_z_offset_mm'):
                terminal[name]=execution.get(name)
        if terminal_row and terminal_row.get('feedback_is_trigger_frame'):
            terminal['feedback_is_trigger_frame']=True
        if summary.get('native_stop_detail') and not summary.get('trigger_feedback'):
            terminal.update(feedback_is_trigger_frame=False,feedback_context_note=summary['terminal_feedback_note'])
        summary['debug']=terminal
        # Historical evidence, not a reusable trajectory cache. No large JSON
        # serialization lies between fresh-entry capture and force activation.
        summary['report_path']=str(folder/'result.json');summary['log_errors']=[]
        def save_log(label,operation):
            try:operation()
            except Exception as error:summary['log_errors'].append(label+': '+type(error).__name__+': '+str(error))
        save_log('continuous_joint_plan.json',lambda:(folder/'continuous_joint_plan.json').write_text(
            json.dumps(plan,ensure_ascii=False,allow_nan=False),encoding='utf-8'))
        save_log('stop_event.json',lambda:(folder/'stop_event.json').write_text(json.dumps(
            dict(event='force_control_stopped',**terminal),ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8'))
        if publisher is None or not publisher.is_alive():
            def append_terminal():
                with (folder/'force_feedback.jsonl').open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(dict(event='force_control_stopped',**terminal),ensure_ascii=False,allow_nan=False)+'\n')
            save_log('force_feedback.jsonl terminal event',append_terminal)
        if vision is not None:
            vision.finish_inspection(folder,summary)
        save_log('result.json',lambda:(folder/'result.json').write_text(
            json.dumps(summary,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8'))
        if summary['stop_errors']:raise RobotError((str(primary)+'；' if primary else '')+'力控退出失败：'+
            '; '.join(summary['stop_errors'])+'；力位透传报告：'+str(folder/'result.json')+
            ('；日志写入失败：'+'；'.join(summary['log_errors']) if summary['log_errors'] else '')) from primary
        if summary['log_errors']:
            raise RobotError((str(primary)+'；' if primary else '')+'力控已退出；日志写入失败：'+
                '；'.join(summary['log_errors'])+'；力位透传报告：'+str(folder/'result.json')) from primary
    return summary
