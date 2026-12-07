"""Real controller Cartesian force/position execution, never a force simulation.

Uses the documented planned force API, not Python-timed high-frequency streaming.
Only a deliberately selected single contact phase is supported per run. The
operator positions the calibrated brush at its first point before starting.
"""
import json,time,uuid
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .client import RobotError,check,load_program
from .force_calibration import (SCHEMA,READBACK_SCHEMA,EXTERNAL_CALIBRATION_SCHEMA,READINESS_SCHEMA,
    CONTROLLER_PROFILE_MODE,CONTROLLER_SKIPPABLE_CHECKS,_readiness_failed_codes,sha,match_tool,idle,archive)
from .force_commissioning import read_context,read_sample
from .force_wiping import WipingSettings,make_draft,planned_parameter
from .force_contact import ContactTracker,failure_message,validate_execution_limits
from .force_limits import DEFAULT_EXECUTION_LIMITS, wrench_stop_message, wrench_violations
from .force_debug import debug_fields

def _diagnostic_override(record):
    skipped=record.get('skipped_failed_checks')
    return (record.get('diagnostic_thresholds_skipped_by_operator') is True and
        isinstance(skipped,list) and bool(skipped) and all(isinstance(code,str) for code in skipped) and
        len(skipped)==len(set(skipped)) and set(skipped)<=CONTROLLER_SKIPPABLE_CHECKS and
        record.get('blocking_failed_checks')==[])


def load_profile_file(path):
    """Explain the selected evidence type before reading any controller state."""
    path=Path(path)
    if path.suffix.lower()=='.jsonl':raise RobotError('选中的是六维力采集记录，不是执行配置。请在⑦保存配置后选择 *_profile.json。')
    try:profile=json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError) as error:raise RobotError('无法读取力控执行配置：'+str(path)+'；'+str(error)) from error
    if not isinstance(profile,dict):raise RobotError('所选JSON不是力控执行配置对象：'+str(path))
    if profile.get('schema')!=SCHEMA:
        kind={READBACK_SCHEMA:'控制器工具回读报告',EXTERNAL_CALIBRATION_SCHEMA:'示教器标定声明',
            READINESS_SCHEMA:'单姿态只读检查报告','cleanbot.force_compensation_validation.v1':'多姿态残余验证报告',
            'cleanbot.tool_commissioning_config.v1':'工具编辑配置'}.get(profile.get('schema'),'其他类型文件')
        raise RobotError(f'选中的是{kind}，不是⑧的执行配置：{path}。这不表示真实标定失败。'
            '已在示教器标定的工具：在⑦点击“只读检查并生成执行配置 → ⑧”，成功后自动填入 *_profile.json。')
    missing=[]
    if profile.get('calibration_result_confirmed_by_operator') is not True:missing.append('当前工具的示教器标定完成确认')
    if profile.get('sign_verified_by_operator') is not True:missing.append('实测工具Z力方向确认')
    quick=profile.get('validation_mode')==CONTROLLER_PROFILE_MODE
    if quick:
        if profile.get('single_pose_readiness_passed') is not True and not (
            profile.get('single_pose_readiness_passed') is False and _diagnostic_override(profile)):
            missing.append('单姿态只读检查结果，或操作员明确选择跳过噪声/空载残余阈值的配置')
        if profile.get('software_residual_validation_passed') is not False:missing.append('单姿态检查必须如实标为未做多姿态残余验证')
    elif profile.get('software_residual_validation_passed') is not True:missing.append('多姿态残余验证结果，或⑦简化入口的单姿态只读检查')
    for key in ('context','tool'):
        if not isinstance(profile.get(key),dict):missing.append(key)
    for key in ('tool_report','calibration_report','compensation_report'):
        if not isinstance(profile.get(key),str) or not profile[key]:missing.append(key)
        if not isinstance(profile.get(key+'_sha256'),str) or not profile[key+'_sha256']:missing.append(key+'_sha256')
    if missing:raise RobotError('力控执行配置尚未完整：'+'；'.join(missing)+'。请回⑦生成配置。文件：'+str(path))
    return profile


def match_force_directions(profile,settings):
    """Compare command and feedback conventions without rewriting old profiles."""
    defaults=profile.get('force_settings_defaults',{})
    command=defaults.get('tool_z_sign')
    measured=defaults.get('measured_force_z_sign')
    measured=command if measured is None else measured
    if (type(command) is not int or command not in (-1,1) or
        type(measured) is not int or measured not in (-1,1)):
        raise RobotError('⑦配置缺少有效的SDK施压力或实测反力方向，请重新确认并保存')
    if command!=settings.tool_z_sign or measured!=settings.effective_measured_force_z_sign:
        raise RobotError('SDK下发施压力方向或实测接触反力方向与⑦已确认配置不一致，请重新确认并保存；'
            f'配置命令/反力={command:+d}/{measured:+d}，当前='
            f'{settings.tool_z_sign:+d}/{settings.effective_measured_force_z_sign:+d}')


def validate_profile(client,path):
    profile=load_profile_file(path)
    context=read_context(client)
    if profile['context']!=context:raise RobotError('当前机械臂/工具/工作坐标系与⑦力传感配置不一致')
    match_tool(profile['tool'],context['tool_frame'])
    for key in ('tool_report','calibration_report','compensation_report'):
        if sha(profile[key])!=profile[key+'_sha256']:raise RobotError('力传感配置引用报告已变化：'+key)
    if profile.get('validation_mode')==CONTROLLER_PROFILE_MODE:
        ready=json.loads(Path(profile['compensation_report']).read_text(encoding='utf-8'))
        if (ready.get('schema')!=READINESS_SCHEMA or
            ready.get('context')!=context or ready.get('multi_orientation_validation_performed') is not False):
            raise RobotError('单姿态只读检查报告不完整或与当前工具不一致，请回⑦重新只读检查')
        if profile.get('single_pose_readiness_passed') is not ready.get('observed_readiness_passed'):
            raise RobotError('配置与报告的只读检查结果不一致，不能将超限结果标为通过')
        for key in ('tool_report','calibration_report'):
            if ready.get(key)!=profile[key] or ready.get(key+'_sha256')!=profile[key+'_sha256']:
                raise RobotError('单姿态只读检查与工具/标定来源不一致：'+key)
        for key in ('capture','quality_report'):
            report_key='capture_path' if key=='capture' else key
            digest_key='capture_sha256' if key=='capture' else key+'_sha256'
            if not ready.get(report_key) or sha(ready[report_key])!=ready.get(digest_key):
                raise RobotError('单姿态只读检查原始数据已变化：'+key)
        if ready.get('observed_readiness_passed') is not True:
            if not (_diagnostic_override(profile) and _diagnostic_override(ready)):
                raise RobotError('只读检查未通过，且缺少操作员明确跳过诊断阈值的记录')
            if (profile['skipped_failed_checks']!=ready['skipped_failed_checks'] or
                ready.get('failed_check_codes')!=ready['skipped_failed_checks'] or ready.get('capture_completed') is not True):
                raise RobotError('跳过诊断阈值的配置与报告不一致，或存在不可跳过的采集问题')
            from .force_commissioning import Thresholds
            observed=json.loads(Path(ready['quality_report']).read_text(encoding='utf-8'))
            try:
                thresholds=Thresholds(**ready['thresholds']);thresholds.validate()
                actual_codes=_readiness_failed_codes(observed,thresholds,
                    context_unchanged=observed['header']['context']==context)
            except (KeyError,TypeError,ValueError) as error:
                raise RobotError('跳过阈值所引用的诊断记录不完整：'+str(error)) from error
            if actual_codes!=ready['skipped_failed_checks']:
                raise RobotError('采集记录与跳过诊断阈值的项目不一致；不能跳过数据或设备状态问题')
    for pattern in ('*zero_before_write.json','*calibration_before_start.json','*tool_before_write.json'):
        for record in Path(profile['tool_report']).parent.glob(pattern):
            if record.stat().st_mtime>Path(profile['compensation_report']).stat().st_mtime:
                raise RobotError('保存补偿验证后进行了清零/标定/工具写入，请重新采集验证')
    if getattr(client,'force_zero_generation',0)!=profile.get('zero_generation',0):raise RobotError('已清零，必须重新采集验证并保存配置')
    work=context['work_frame'].get('pose',[])
    if len(work)!=6 or any(abs(v)>1e-6 for v in work):raise RobotError('力控路径在当前Base下，请先在示教器选择全零Base工作坐标系')
    return profile

def resolve_wiping_speed(client,speed_percent):
    speed=client.config.speed_percent if speed_percent is None else speed_percent
    if type(speed) is not int or not 1<=speed<=100:
        raise RobotError('擦拭执行速度须为 1～100% 的整数')
    return speed


def execute(client,root,program_path,profile_path,settings,phase_index,limits,*,cancel,on_sample=None,param_type=None,
            poll_s=.05,confirmed=False,speed_percent=None):
    if confirmed is not True:raise RobotError('真实力控需要本次明确的运动授权')
    client.last_force_summary=None
    speed=resolve_wiping_speed(client,speed_percent)
    settings.validate()
    limits=validate_execution_limits(limits,DEFAULT_EXECUTION_LIMITS,settings.target_force_n)
    profile=validate_profile(client,profile_path);idle(client)
    match_force_directions(profile,settings)
    program,digest=load_program(program_path);draft=make_draft(program,program_path,settings,[phase_index])
    from .restriction_points import RestrictionModel,active_config
    restrictions=program.get('restriction_config') or {}
    checker=None
    if restrictions and active_config(restrictions):
        checker=RestrictionModel(Path(program_path).parent/'models',restrictions,program['tool_geometry_mm'])
    tcp=np.asarray(draft['tool_tcp_mm_deg']);tool_pose=[*(tcp[:3]/1000),*np.deg2rad(tcp[3:])]
    if max(abs(a-b) for a,b in zip(tool_pose,profile['tool']['pose']))>1e-5:raise RobotError('⑥轨迹TCP与⑦已标定工具不一致')
    phase=draft['phases'][phase_index];points=phase['points']
    if len(points)<2:raise RobotError('接触擦拭段至少需要2点')
    state=client.verified_feedback()['state']
    # Active tool is the brush TCP; no second flange→TCP conversion at dispatch.
    first=np.asarray(points[0]['brush_pose_m_rad'])
    if param_type is None:
        from Robotic_Arm.rm_robot_interface import rm_force_position_t as param_type
    param=planned_parameter(settings,param_type)
    tracker=ContactTracker(settings,limits)
    log=Path(root)/'force_runs'/(time.strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8]);log.mkdir(parents=True,exist_ok=False)
    summary=dict(program_path=str(program_path),program_sha256=digest,profile_path=str(profile_path),
        diagnostic_thresholds_skipped_by_operator=profile.get('diagnostic_thresholds_skipped_by_operator',False),
        skipped_failed_checks=profile.get('skipped_failed_checks',[]),
        profile_sha256=sha(profile_path),phase_index=phase_index,settings=settings.__dict__,limits=limits,
        execution_api='rm_set_force_position_new + rm_movel + rm_stop_force_position',completed=False,
        speed_percent=speed,speed_application='movel_api_v',
        sdk_command_force_z_n=settings.tool_z_sign*settings.target_force_n,
        effective_sdk_parameters=settings.sdk_parameters(),
        contact_acceptance_policy=tracker.policy,
        contact_min_force_n=limits['contact_min_force_n'],contact_max_force_n=limits['contact_max_force_n'],
        contact_force_in_range=None,target_force_verified=False,target_force_stable_for_s=0.,
        expected_measured_force_z_n=settings.expected_measured_force_z(),
        measured_force_z_sign=settings.effective_measured_force_z_sign,
        contact_ever_detected=False,contact_verified=False,force_samples=0,source_joint_program_modified=False,
        force_corrected_pose_may_change=True,contact_surface_physically_commissioned=False,
        report_path=str(log/'result.json'))
    client.last_force_summary=summary
    started=False;start_attempted=False;origin=None;last_seq=0;primary=None;pending_feedback=[None]
    last_debug_context=dict(state=state,joint_reference=points[0].get('joint_reference_deg'),
        reference_pose=first.tolist(),contact={},trajectory_index=0)
    stream=(log/'force_feedback.jsonl').open('x',encoding='utf-8')
    def monitor(a,b,index=0):
        nonlocal last_seq
        if cancel():raise RobotError('力控已请求停止')
        pending_feedback[0]=None
        row=read_sample(client);last_seq+=1;row['sequence']=last_seq
        pending_feedback[0]=row
        # Preserve the just-received observation even if the following health,
        # latency or force-bound check raises before a regular sample is logged.
        observed_state=dict(row.get('state') or {},force=row.get('force'))
        observed_state['_feedback_monotonic']=row.get('response_monotonic_s')
        last_debug_context.update(state=observed_state,joint_reference=points[index].get('joint_reference_deg'),
            reference_pose=a.tolist(),trajectory_index=index,contact={})
        if row['read_latency_s']>limits['max_read_latency_s'] or row['state_response_monotonic_s']-row['request_monotonic_s']>limits['max_read_latency_s']:
            raise RobotError('力/位姿反馈读取超时，终止力控')
        client.healthy_powered()
        if checker is not None:checker.check_state(row['state']['joint'])
        force=np.asarray(row['force']['tool_zero_force_data']);actual=np.asarray(row['state']['pose'])
        violations = wrench_violations(force, limits)
        if violations:
            summary['failure_code'] = 'force_or_torque_limit'
            row['wrench_limit_violations'] = violations
            raise RobotError(wrench_stop_message(violations))
        # Signed physical tool-Z reaction must be established on site.
        measured=float(force[2]*settings.effective_measured_force_z_sign)
        now=time.monotonic();snapshot=tracker.update(now,measured,started=started,origin=origin)
        ab=b[:3]-a[:3];t=float(np.clip(np.dot(actual[:3]-a[:3],ab)/max(1e-12,np.dot(ab,ab)),0,1))
        expected=a[:3]+t*ab
        failure=None
        position_mm=float(np.linalg.norm(actual[:3]-expected)*1000)
        if position_mm>limits['max_offset_mm']:failure='力补偿位移超过轨迹附近允许范围'
        ra=Rotation.from_euler('xyz',a[3:]);rb=Rotation.from_euler('xyz',b[3:])
        nominal=ra*Rotation.from_rotvec((ra.inv()*rb).as_rotvec()*t)
        angle=(nominal.inv()*Rotation.from_euler('xyz',actual[3:])).magnitude()
        if angle>np.deg2rad(limits['max_tilt_deg']):failure=failure or '姿态自适应倾角超过配置范围'
        if failure and not started:
            failure=f'控制器TCP回读与擦拭首点相差 {position_mm:.3f} mm / {np.rad2deg(angle):.3f}°，超出轨迹偏离设置'
        if snapshot['failure_code']:failure=failure or failure_message(snapshot,limits)
        diagnostic_state=dict(row['state'],force=row['force'])
        # TCP reads are sequential; use the already recorded force receipt time
        # for force feedback age, without another state/sensor getter.
        diagnostic_state['_feedback_monotonic']=row.get('response_monotonic_s')
        last_debug_context.update(state=diagnostic_state,joint_reference=points[index].get('joint_reference_deg'),
            reference_pose=[*expected.tolist(),*nominal.as_euler('xyz').tolist()],
            contact=snapshot,trajectory_index=index)
        fields=debug_fields(**last_debug_context,target_force_z=settings.expected_measured_force_z(),
            force_control_enabled=started,now=now,stop_reason=failure)
        row.update(fields);row['debug']=fields
        row['execution']=dict(reference_xyz_m=expected.tolist(),desired_tool_z_force_n=settings.target_force_n*settings.tool_z_sign,
            effective_sdk_parameters=summary['effective_sdk_parameters'],
            expected_measured_force_z_n=settings.expected_measured_force_z(),
            contact_detected=snapshot['contact_present'],
            phase=phase['name'],**snapshot)
        summary['last_feedback']=dict(tool_z_force_n=measured,target_force_n=settings.target_force_n,
            effective_sdk_parameters=summary['effective_sdk_parameters'],
            normalized_contact_pressure_n=measured,
            controller_tool_z_force_n=float(force[2]),tool_wrench_n_nm=force.tolist(),
            actual_brush_pose_m_rad=actual.tolist(),reference_xyz_m=expected.tolist(),
            tcp_error_mm=float(np.linalg.norm(actual[:3]-expected)*1000),
            orientation_error_deg=float(np.rad2deg(angle)),**snapshot)
        summary['contact_ever_detected']=snapshot['contact_ever_detected']
        summary['contact_verified']=snapshot['contact_verified']
        for key in ('contact_acceptance_policy','contact_min_force_n','contact_max_force_n',
                'contact_force_in_range','target_force_verified','target_force_stable_for_s'):
            summary[key]=snapshot[key]
        summary['last_debug_fields']=fields
        if snapshot['failure_code']:
            summary['failure_code']=snapshot['failure_code'];summary['trigger_feedback']=row
        elif failure:summary['trigger_feedback']=row
        stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
        summary['force_samples']+=1
        pending_feedback[0]=None
        if on_sample:on_sample(row)
        if failure:raise RobotError(failure)
        return actual
    try:
        monitor(first,first)
        with client.lock:
            start_attempted=True
            check(client.require().rm_set_force_position_new(param),'开启真实力位混合（模式8需固件支持）')
            origin=time.monotonic();started=True
        # Establish contact before any tangential move.
        while not tracker.verified:
            monitor(first,first);time.sleep(poll_s)
        for index,(left,right) in enumerate(zip(points[:-1],points[1:]),start=1):
            a=np.asarray(left['brush_pose_m_rad']);b=np.asarray(right['brush_pose_m_rad'])
            if cancel():raise RobotError('力控已取消')
            with client.lock:check(client.require().rm_movel(b.tolist(),speed,0,0,0),'力控擦拭 MoveL')
            deadline=time.monotonic()+limits['segment_timeout_s'];stable=None
            while True:
                actual=monitor(a,b,index)
                with client.lock:active=client.require().rm_get_arm_current_trajectory()
                check(active.get('return_code'),'力控运动规划反馈')
                delta=b[:3]-a[:3];direction=delta/max(1e-12,np.linalg.norm(delta))
                # Force correction may change the normal position; endpoint
                # completion is controller idle plus tangential progress.
                tangent_error=abs(float(np.dot(actual[:3]-b[:3],direction)))
                contact_ok=(not tracker.range_enabled or summary['last_feedback']['contact_force_in_range'])
                if active.get('trajectory_type')==0 and tangent_error<.003 and contact_ok:
                    if stable is None:stable=time.monotonic()
                    if time.monotonic()-stable>=2.:break # Official API requires 2s after arrival.
                else:stable=None
                if time.monotonic()>deadline:raise RobotError('力控擦拭段反馈超时')
                time.sleep(poll_s)
        summary['completed']=True
    except BaseException as error:
        primary=error;summary['error']=str(error)
        # A just-received frame can fail a health/latency/force bound before
        # contact classification. Preserve it with unknown contact rather than
        # combining this new wrench with the previous frame's contact state.
        if pending_feedback[0] is not None:
            trigger=pending_feedback[0]
            try:
                phase_name='prestart' if not started else 'streaming' if tracker.verified else 'establishing_contact'
                fields=debug_fields(**last_debug_context,target_force_z=settings.expected_measured_force_z(),
                    force_control_enabled=started,now=time.monotonic(),stop_reason=str(error),execution_phase=phase_name)
                trigger.update(fields);trigger['debug']=fields
                trigger['execution']=dict(phase=phase['name'],stage=phase_name,
                    contact_present=None,contact_detected=None,failure_reason=str(error))
                summary['trigger_feedback']=trigger;summary['last_debug_fields']=fields
                stream.write(json.dumps(trigger,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
                summary['force_samples']+=1
            except Exception as diagnostic_error:
                summary['trigger_logging_error']=str(diagnostic_error)
        if isinstance(error,Exception):
            raise RobotError(str(error)+'；真实力控报告：'+summary['report_path']) from error
        raise
    finally:
        errors=[];force_enabled_after_stop=False if not start_attempted else None
        if start_attempted:
            for name in ('rm_stop_force_position','rm_set_arm_stop'):
                try:
                    with client.lock:check(getattr(client.require(),name)(),name)
                    if name=='rm_stop_force_position':force_enabled_after_stop=False
                except Exception as error:errors.append(name+': '+str(error))
        reason=str(primary) if primary is not None else ('completed' if summary['completed'] else 'not_started')
        if errors:reason+='；退出错误：'+'; '.join(errors)
        stopped_debug=debug_fields(**last_debug_context,target_force_z=settings.expected_measured_force_z(),
            force_control_enabled=force_enabled_after_stop,now=time.monotonic(),stop_reason=reason,
            execution_phase='stopped')
        summary['debug']=stopped_debug
        summary['stop_errors']=errors
        log_errors=[]
        try:
            stream.write(json.dumps(dict(event='force_control_stopped',debug=stopped_debug,**stopped_debug),
                ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
        except Exception as error:log_errors.append('结束事件写入失败：'+str(error))
        try:stream.close()
        except Exception as error:log_errors.append('反馈日志关闭失败：'+str(error))
        if log_errors:summary['log_errors']=log_errors
        from .force_calibration import write
        try:write(log/'result.json',summary)
        except Exception as error:log_errors.append('结果报告写入失败：'+str(error))
        if errors or log_errors:raise RobotError((str(primary)+'；' if primary else '')+
            '力控退出/日志失败：'+'; '.join(errors+log_errors)+'；真实力控报告：'+summary['report_path']) from primary
    return summary
