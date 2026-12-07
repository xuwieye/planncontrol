"""Audited real controller calibration/configuration and offline load identification.

No API is invoked on import. Calibration point four starts controller motion.
An accepted command is never recorded as a completed sensor calibration.
"""
import hashlib,json,math,re,time,uuid
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .client import RobotError,check,vector
from .force_commissioning import read_context,read_sample

SCHEMA='cleanbot.force_sensor_profile.v1'
READBACK_SCHEMA='cleanbot.controller_tool_readback.v1'
EXTERNAL_CALIBRATION_SCHEMA='cleanbot.external_force_calibration_declaration.v1'
READINESS_SCHEMA='cleanbot.controller_force_readiness.v1'
CONTROLLER_PROFILE_MODE='controller_calibration_single_pose_check'
CONTROLLER_SKIPPABLE_CHECKS=frozenset(('raw_force_noise_within_threshold','raw_torque_noise_within_threshold',
    'residual_force_within_threshold','residual_torque_within_threshold'))
CONTROLLER_REQUIRED_QUALITY_CHECKS=frozenset(('enough_samples','host_timestamps_monotonic','frames_unchanged',
    'no_read_errors','stationary_within_0_2deg','read_latency_within_threshold','force_pose_skew_within_threshold',
    'gaps_within_threshold','raw_force_noise_within_threshold','raw_torque_noise_within_threshold',
    'raw_force_jump_within_threshold','raw_torque_jump_within_threshold'))
TOOL_COM_FIELDS=('x','y','z')
SDK_TOOL_UNITS=dict(tcp_position='m',tcp_rotation='rad',payload='kg',center_of_mass='mm')
TOOL_UNIT_CONTRACT='api2_native_1_1_6_endpoint_units.v1'
TOOL_ENDPOINT_COM_UNITS={'rm_get_current_tool_frame':'mm','rm_get_given_tool_frame':'m',
    'rm_update_tool_frame':'m','rm_set_manual_tool_frame':'m','canonical_mm':'mm'}


def tool_units(method):
    if method not in TOOL_ENDPOINT_COM_UNITS:raise RobotError('未知工具接口单位来源：'+str(method))
    return dict(SDK_TOOL_UNITS,center_of_mass=TOOL_ENDPOINT_COM_UNITS[method])


def tool_unit_metadata(method):
    return dict(contract=TOOL_UNIT_CONTRACT,source_method=method,source_units=tool_units(method),
        canonical_units=SDK_TOOL_UNITS,readback_is_canonical=True,
        com_scale_to_mm=1000 if tool_units(method)['center_of_mass']=='m' else 1,
        sdk_com_resolution_mm=1. if method=='rm_get_given_tool_frame' else .001)


def verify_tool_sdk_units(arm):
    # A future native library may fix these inconsistent endpoints. Never guess
    # units from coordinate magnitude or silently keep an obsolete conversion.
    if type(arm).__module__.startswith('Robotic_Arm.'):
        from Robotic_Arm.rm_robot_interface import rm_api_version
        version=rm_api_version()
        if isinstance(version,bytes):version=version.decode('ascii')
        else:version=str(version)
        if version!='1.1.6':raise RobotError('工具单位适配已验证原生SDK 1.1.6，当前为'+str(version)+'；请核对接口单位后更新适配')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write(path,value):
    from trajectory_editor.core import atomic_write
    atomic_write(path,json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2))

def archive(root,action,value):
    folder=Path(root)/'force_configuration';folder.mkdir(parents=True,exist_ok=True)
    path=folder/(time.strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8]+'_'+action+'.json')
    write(path,dict(action=action,host_utc=datetime.now(timezone.utc).isoformat(),**value))
    return str(path)

def idle(client):
    state=client.verified_feedback()['state']
    with client.lock:
        arm=client.require();active=arm.rm_get_arm_current_trajectory()
        check(active.get('return_code'),'标定/力控前检查控制器规划状态')
        if active.get('trajectory_type')!=0:raise RobotError('控制器有未结束的运动，不能标定或写入工具')
        ret,mode=arm.rm_get_arm_run_mode();check(ret,'读取控制器运行模式')
        if mode!=1:raise RobotError('需在示教器选择真机模式；软件不自动切换')
    return state

def configure_tool(client,root,*,name,tcp_mm_deg,mass_kg,com_mm,overwrite=False,frame_type=None):
    if not re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,9}',name):raise ValueError('工具名称为1～10位英文字母/数字/下划线')
    tcp=vector(tcp_mm_deg,6,'刷头TCP mm/°');com=vector(com_mm,3,'重心 mm')
    if isinstance(mass_kg,bool) or not math.isfinite(mass_kg) or mass_kg<=0:raise ValueError('请填写实测/辨识的正工具重量，不能假定为0')
    idle(client);before=read_context(client)
    pose=[*(np.array(tcp[:3])/1000).tolist(),*np.deg2rad(tcp[3:]).tolist()]
    requested=dict(name=name,pose=pose,payload=float(mass_kg),**dict(zip(TOOL_COM_FIELDS,com)))
    # Native SDK 1.1.6 setters consume COM in metres, despite constructor docs
    # saying mm. The current-tool getter returns mm; the named getter returns m.
    sdk_frame=dict(requested,**{key:value/1000 for key,value in zip(TOOL_COM_FIELDS,com)})
    actual=raw_actual=None;backup=None
    status=dict(write_attempted=False,write_return_code=None,activation_attempted=False,
        activation_return_code=None,readback_return_code=None)
    with client.lock:
        arm=client.require();verify_tool_sdk_units(arm);ret,previous=arm.rm_get_given_tool_frame(name)
        if ret not in (0,1):check(ret,'读取待写工具备份')
        if ret==0 and not overwrite:raise RobotError('同名工具已存在；确认覆盖后再写入。原配置将先备份。')
        method='rm_update_tool_frame' if ret==0 else 'rm_set_manual_tool_frame'
        backup=archive(root,'tool_before_write',dict(context=before,previous=previous if ret==0 else None,
            previous_normalized=(normalize_controller_tool(previous,source='rm_get_given_tool_frame') if ret==0 else None),
            previous_sdk_field_units=tool_units('rm_get_given_tool_frame'),requested=requested,
            sdk_write_frame=sdk_frame,sdk_field_units=tool_units(method),canonical_field_units=SDK_TOOL_UNITS,
            tool_unit_normalization=tool_unit_metadata(method)))
        if frame_type is None:
            from Robotic_Arm.rm_robot_interface import rm_frame_t as frame_type
        frame=frame_type(name,tuple(pose),float(mass_kg),*(sdk_frame[k] for k in TOOL_COM_FIELDS))
        try:
            status['write_attempted']=True;status['write_return_code']=getattr(arm,method)(frame)
            check(status['write_return_code'],'写入刷头TCP/质量/重心')
            status['activation_attempted']=True;status['activation_return_code']=arm.rm_change_tool_frame(name)
            check(status['activation_return_code'],'选择刷头活动工具')
            code,raw_actual=arm.rm_get_current_tool_frame();status['readback_return_code']=code;check(code,'工具写入后回读')
            actual=normalize_controller_tool(raw_actual);match_tool(requested,actual)
            after=read_context(client)
        except Exception as error:
            failure=dict(requested=requested,readback=actual,raw_sdk_readback=raw_actual,backup=backup,
                sdk_write_frame=sdk_frame,sdk_field_units=tool_units(method),canonical_field_units=SDK_TOOL_UNITS,
                tool_unit_normalization=tool_unit_metadata(method),status=status,error=str(error),
                controller_configuration_may_have_changed=status['write_attempted'],automatic_retry_or_rollback=False,
                tool_write_verified=False,motion_commands_sent=0)
            failure_path=archive(root,'tool_write_failed',failure)
            raise RobotError(str(error)+'。已尝试写入，控制器配置可能已改变；请先只读回读。详细报告：'+failure_path) from error
    report=dict(requested=requested,readback=actual,raw_sdk_readback=raw_actual,context=after,backup=backup,
        sdk_write_frame=sdk_frame,sdk_field_units=tool_units(method),canonical_field_units=SDK_TOOL_UNITS,
        tool_unit_normalization=tool_unit_metadata(method),readback_sdk_field_units=tool_units('rm_get_current_tool_frame'),
        status=status,tool_write_verified=True,force_sensor_calibrated=False,motion_commands_sent=0)
    report['report_path']=archive(root,'tool_write_verified',report);return report

def match_tool(expected,actual):
    if expected.get('name')!=actual.get('name'):raise RobotError('活动工具名称与力控配置不一致')
    if max(abs(a-b) for a,b in zip(vector(expected.get('pose'),6,'配置TCP'),vector(actual.get('pose'),6,'回读TCP')))>.0011:
        raise RobotError('活动工具TCP与已保存配置不一致')
    # The Python getter rounds payload and COM to three places in their SDK units.
    for key in ('payload',*TOOL_COM_FIELDS):
        v=actual.get(key)
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or abs(v-expected[key])>.0011:
            unit='kg' if key=='payload' else 'mm'
            delta=(v-expected[key]) if not isinstance(v,bool) and isinstance(v,(int,float)) and math.isfinite(v) else None
            raise RobotError(f'工具重量/重心回读不一致：{key}；期望 {expected[key]} {unit}，回读 {v} {unit}，差值 {delta} {unit}')


def normalize_controller_tool(data,*,source='rm_get_current_tool_frame'):
    """Normalize a specified SDK endpoint to TCP m/rad, mass kg, COM mm."""
    units=tool_units(source)
    if not isinstance(data,dict) or not isinstance(data.get('name'),str) or not data['name'].strip():
        raise RobotError('控制器工具回读缺少有效名称')
    result=dict(name=data['name'],pose=vector(data.get('pose'),6,'控制器工具TCP m/rad'))
    for key in ('payload',*TOOL_COM_FIELDS):
        value=data.get(key)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            raise RobotError('控制器工具回读缺少有效字段：'+key)
        result[key]=float(value)
        if key in TOOL_COM_FIELDS and units['center_of_mass']=='m':result[key]*=1000
    if result['payload']<0:raise RobotError('控制器工具重量不能为负')
    return result


def tool_from_readback_report(report):
    """Recover legacy named reports without editing historical evidence/hashes."""
    if report.get('schema')!=READBACK_SCHEMA:raise ValueError('不是控制器工具回读报告')
    marker=report.get('tool_unit_normalization')
    if marker is not None:
        if (marker.get('contract')!=TOOL_UNIT_CONTRACT or marker.get('readback_is_canonical') is not True or
            marker.get('canonical_units')!=SDK_TOOL_UNITS):raise RobotError('工具报告单位标记无效，请重新只读回读')
        source='canonical_mm'
    else:
        # Legacy active snapshots were verified against the mm current getter.
        # A non-active snapshot necessarily used the named getter (metres).
        source='rm_get_given_tool_frame' if report.get('selected_tool_is_active') is False else 'rm_get_current_tool_frame'
    return normalize_controller_tool(report['readback'],source=source)


def check_tool_selection(tool,*,expected_tool_name=None,expected_tcp_mm_deg=None):
    """Reject a different active tool before creating a new execution profile."""
    pose=vector(tool.get('pose'),6,'活动工具TCP m/rad')
    actual=[*(v*1000 for v in pose[:3]),*np.rad2deg(pose[3:]).tolist()]
    name=tool.get('name')
    if expected_tool_name is not None:
        if not isinstance(expected_tool_name,str) or not expected_tool_name.strip():
            raise ValueError('指定工具名称不能为空')
        if name!=expected_tool_name.strip():
            raise RobotError(f'当前活动工具为 {name}，指定读取的是 {expected_tool_name.strip()}；'
                '请先点击“将读取的工具设为活动工具”，回读成功后再生成执行配置')
    if expected_tcp_mm_deg is not None:
        expected=vector(expected_tcp_mm_deg,6,'⑥轨迹TCP mm/°')
        reference=[*(v/1000 for v in expected[:3]),*np.deg2rad(expected[3:]).tolist()]
        if not np.allclose(reference,pose,atol=1e-5,rtol=0):
            raise RobotError(f'⑥轨迹TCP与⑦标定工具不一致；⑥={expected} mm/°；'
                f'⑦活动工具 {name}={actual} mm/°；请先切换到对应活动工具，再生成新的执行配置')
    return dict(active_tool_name=name,active_tcp_mm_deg=actual,
        expected_tool_name=expected_tool_name,expected_tcp_mm_deg=expected_tcp_mm_deg,passed=True)


def activate_controller_tool(client,root,readback_path,*,expected_tcp_mm_deg,confirmed=False,cancel=None):
    """Select one already-read existing tool on the borrowed handle; no setters."""
    if confirmed is not True:raise ValueError('切换活动工具需要本次明确确认')
    path=Path(readback_path);source_hash=sha(path)
    report=json.loads(path.read_text(encoding='utf-8'))
    if report.get('schema')!=READBACK_SCHEMA or report.get('tool_readback_verified') is not True:
        raise RobotError('请先从控制器读取要切换的工具')
    selected=tool_from_readback_report(report)
    check_tool_selection(selected,expected_tcp_mm_deg=expected_tcp_mm_deg)
    name=selected['name']
    def stopped():
        if cancel is not None and cancel():raise RobotError('活动工具切换已取消')
    def same_saved_tool(expected,actual):
        if expected['name']!=actual['name'] or not np.allclose(expected['pose'],actual['pose'],atol=1e-5,rtol=0):
            raise RobotError('待切换工具的名称/TCP已变化，请重新读取后再切换')
        if abs(expected['payload']-actual['payload'])>.0011 or any(
                abs(expected[key]-actual[key])>1.001 for key in TOOL_COM_FIELDS):
            raise RobotError('待切换工具的负载/重心已变化，请重新读取；指定工具接口重心分辨率为1mm')
    stopped()
    if not client.motion_lock.acquire(blocking=False):raise RobotError('其他运动任务持有连接，不能切换活动工具')
    backup=None;status=dict(activation_attempted=False,activation_return_code=None)
    try:
        with client.lock:
            stopped();idle(client);before=read_context(client)
            if any(report.get('context',{}).get(key)!=before.get(key) for key in ('robot_info','ip','port')):
                raise RobotError('工具回读报告来自不同机械臂/连接，请重新读取后再切换')
            arm=client.require();verify_tool_sdk_units(arm)
            already=before['tool_frame'].get('name')==name
            if already:fresh=normalize_controller_tool(before['tool_frame'])
            else:
                code,raw=arm.rm_get_given_tool_frame(name);check(code,'切换前读取已有工具')
                fresh=normalize_controller_tool(raw,source='rm_get_given_tool_frame')
            same_saved_tool(selected,fresh)
            check_tool_selection(fresh,expected_tcp_mm_deg=expected_tcp_mm_deg)
            if sha(path)!=source_hash:raise RobotError('切换准备期间工具回读报告变化，请重新读取')
            stopped();idle(client)
            if read_context(client)!=before:raise RobotError('切换准备期间活动工具或工作坐标系变化，请重新读取')
            backup=archive(root,'tool_selection_before_activation',dict(before=before,requested=fresh,
                source_readback_report=str(path.resolve()),source_readback_sha256=source_hash,
                controller_tool_parameters_written=False,motion_commands_sent=0))
            stopped()
            if not already:
                status['activation_attempted']=True
                status['activation_return_code']=arm.rm_change_tool_frame(name)
                check(status['activation_return_code'],'切换已有活动工具')
            readback=read_controller_tool(client,root,name=name)
            if readback.get('selected_tool_is_active') is not True:
                raise RobotError('控制器未回读到目标活动工具，切换未确认；请核对示教器')
            same_saved_tool(fresh,readback['requested'])
            check_tool_selection(readback['requested'],expected_tool_name=name,expected_tcp_mm_deg=expected_tcp_mm_deg)
        result=dict(schema='cleanbot.controller_tool_selection.v1',before=before,
            context=readback['context'],tool=readback['requested'],tool_readback=readback,
            backup=backup,already_active=already,activation_verified=True,status=status,
            controller_tool_parameters_written=False,requires_new_execution_profile=True,
            force_sensor_calibration_performed=False,motion_commands_sent=0)
        result['report_path']=archive(root,'tool_selection_verified',result);return result
    except Exception as error:
        failed=archive(root,'tool_selection_failed',dict(requested=selected,backup=backup,status=status,
            error=str(error),activation_verified=False,automatic_retry_or_rollback=False,
            controller_tool_parameters_written=False,motion_commands_sent=0))
        raise RobotError(str(error)+'；活动工具切换报告：'+failed) from error
    finally:client.motion_lock.release()


def read_controller_tool(client,root,*,name=None):
    """Read/record active or named controller tool and real wrench, no setters.

    There is no public API2 getter for the internal force calibration bias/COM
    coefficients or its completion flag. Wrench data is an observation only.
    A named non-active frame is imported for editing but never activated here.
    """
    if name is not None and (not isinstance(name,str) or not name.strip()):raise ValueError('指定工具名称不能为空')
    before=read_context(client)
    with client.lock:
        arm=client.require();verify_tool_sdk_units(arm)
        # Prefer the current getter for an explicitly named active tool too:
        # the SDK named getter rounds metres to 3 decimals, losing sub-mm COM.
        method=('rm_get_current_tool_frame' if name is None or name.strip()==before['tool_frame'].get('name')
            else 'rm_get_given_tool_frame')
        code,raw=(arm.rm_get_current_tool_frame() if method=='rm_get_current_tool_frame'
            else arm.rm_get_given_tool_frame(name.strip()))
        check(code,'只读获取控制器工具坐标系')
        tool=normalize_controller_tool(raw,source=method)
        if name is not None and tool['name']!=name.strip():raise RobotError('指定工具回读名称不一致')
    sample=read_sample(client);after=read_context(client)
    if before!=after:raise RobotError('读取期间控制器活动工具/工作坐标系变化，请重新读取')
    active=tool['name']==after['tool_frame'].get('name')
    if active:match_tool(tool,normalize_controller_tool(after['tool_frame']))
    pose=tool['pose']
    report=dict(schema=READBACK_SCHEMA,source='controller_api2_read_only',requested=tool,readback=tool,context=after,
        raw_sdk_readback=raw,sdk_field_units=tool_units(method),canonical_field_units=SDK_TOOL_UNITS,
        tool_unit_normalization=tool_unit_metadata(method),requested_tool_name=name,
        selected_tool_is_active=active,tool_readback_verified=True,tool_write_verified=False,
        tool_tcp_mm_deg=[*(np.asarray(pose[:3])*1000).tolist(),*np.rad2deg(pose[3:]).tolist()],
        mass_kg=tool['payload'],com_mm=[tool[k] for k in TOOL_COM_FIELDS],force_observation=sample,
        sensor_calibration=dict(internal_parameters_readable=False,completion_flag_readable=False,
            calibration_verified=False,compensation_verified=False,
            note='公开API可读取原始及补偿后六轴数据；不能导出内部零偏/重心系数或标定完成标记。'),
        controller_parameters_written=False,motion_commands_sent=0)
    report['report_path']=archive(root,'controller_tool_readback',report);return report


def record_external_calibration(client,root,readback_path,*,confirmed=False):
    """Record the operator's pendant calibration declaration, never fake motion."""
    if confirmed is not True:raise ValueError('请先在示教器确认当前实物工具已完成末端力传感器标定')
    path=Path(readback_path);snapshot=json.loads(path.read_text(encoding='utf-8'))
    if snapshot.get('schema')!=READBACK_SCHEMA or snapshot.get('tool_readback_verified') is not True:
        raise ValueError('先只读获取当前控制器工具配置')
    context=read_context(client)
    if snapshot['context']!=context or snapshot.get('selected_tool_is_active') is not True:
        raise RobotError('请在示教器选中对应实物工具后重新读取；软件不会自动切换工具')
    match_tool(tool_from_readback_report(snapshot),normalize_controller_tool(context['tool_frame']))
    report=dict(schema=EXTERNAL_CALIBRATION_SCHEMA,source='operator_declaration_of_pendant_calibration',
        before=context,context=context,operator_confirmed=True,controller_completion_signal=False,
        calibration_verified=False,motion_observed_finished=False,software_calibration_motion_performed=False,
        readback_report=str(path.resolve()),readback_report_sha256=sha(path),motion_commands_sent=0,
        note='记录操作员对示教器标定结果的声明，不是API读取的完成标志；可做单姿态只读检查后保存执行配置，多姿态残余诊断另行记录。')
    report['report_path']=archive(root,'external_calibration_declaration',report);return report

def calibrate_four(client,root,points,*,cancel,on_sample=None,timeout_s=240.,poll_s=.1):
    points=[vector(q,7,'四点标定关节角') for q in points]
    if len(points)!=4:raise ValueError('需要4个已现场检查的空载标定姿态')
    limits=client.limits()
    for q in points:client.validate_joints(q,limits)
    if any(max(abs(a-b) for a,b in zip(points[i],points[j]))<5 for i in range(4) for j in range(i)):
        raise ValueError('四个标定姿态过于接近，请使用不同倾斜姿态')
    initial=idle(client);before=read_context(client)
    report=dict(points_deg=points,before=before,commands_accepted=0,controller_completion_signal=False,
        calibration_verified=False,compensation_validation_required=True)
    report['report_path']=archive(root,'calibration_before_start',report)
    moved=False;motion_seen=False
    try:
        for i,q in enumerate(points):
            if cancel():raise RobotError('四点标定已取消')
            with client.lock:
                # point4 can begin movement even when a subsequent reply is lost.
                if i==3:moved=True
                check(client.require().rm_manual_set_force(i+1,q,False),'rm_manual_set_force 点'+str(i+1))
            report['commands_accepted']+=1
        deadline=time.monotonic()+timeout_s;start=time.monotonic();stable_since=None;sequence=0
        while time.monotonic()<deadline:
            if cancel():raise RobotError('四点标定已停止')
            row=read_sample(client);sequence+=1;row['sequence']=sequence
            if on_sample:on_sample(row)
            client.healthy_powered()
            with client.lock:active=client.require().rm_get_arm_current_trajectory()
            check(active.get('return_code'),'标定运动反馈')
            if active.get('trajectory_type')!=0 or max(abs(a-b) for a,b in zip(row['state']['joint'],initial['joint']))>.3:motion_seen=True
            arrived=max(abs(a-b) for a,b in zip(row['state']['joint'],points[-1]))<=.3
            if arrived and active.get('trajectory_type')==0:
                if stable_since is None:stable_since=time.monotonic()
                if motion_seen and time.monotonic()-stable_since>=2 and time.monotonic()-start>=3:break
            else:stable_since=None
            time.sleep(poll_s)
        else:raise RobotError('四点标定反馈超时；不能据此认定传感器标定成功')
        report.update(motion_observed_finished=True,after=read_context(client),
            note='四点命令已接受、末点停稳；接口未返回标定完成标记。请核对示教器结果，并采集新空载姿态验证补偿。')
        report['report_path']=archive(root,'calibration_motion_finished',report);return report
    except BaseException as error:
        stop_errors=[]
        if moved:
            for method in ('rm_stop_set_force_sensor','rm_set_arm_stop'):
                try:
                    with client.lock:check(getattr(client.require(),method)(),method)
                except Exception as e:stop_errors.append(str(e))
        archive(root,'calibration_failed',dict(report,error=str(error),stop_errors=stop_errors))
        if stop_errors:raise RobotError(str(error)+'；停止失败：'+'; '.join(stop_errors)) from error
        raise

def zero(client,root):
    idle(client);before=read_sample(client)
    backup=archive(root,'zero_before_write',dict(context=read_context(client),sample=before))
    with client.lock:check(client.require().rm_clear_force_data(),'真实六维力清零')
    report=dict(backup=backup,after=read_sample(client),zero_command_accepted=True,
        calibration_verified=False,note='当前状态清零不能替代重力/重心标定；旧补偿验证已失效。')
    report['report_path']=archive(root,'zero_written',report);return report

def identify_load(paths,root,sensor_pose_mm_deg):
    """Least squares F=b+m*g, tau=b_tau+r×m*g; no controller writes."""
    from .offline_kinematics import Arm
    from .force_commissioning import validate_sample
    sensor=vector(sensor_pose_mm_deg,6,'法兰→传感器 mm/°')
    R=Rotation.from_euler('xyz',sensor[3:],degrees=True).as_matrix();arm=Arm(Path(root)/'physical_model.urdf')
    A=[];Y=[];B=[];Z=[];records=[];contexts=[]
    for path in paths:
        path=Path(path);packets=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        header=packets[0];end=packets[-1];samples=[p for p in packets if p.get('event')=='sample']
        if (header.get('schema')!='cleanbot.real_force_capture.v1' or header.get('no_contact_confirmed') is not True or
            end.get('event')!='completed' or end.get('cancelled') is not False or end.get('frames_unchanged') is not True or len(samples)<30 or
            header.get('model_sha256')!=sha(Path(root)/'physical_model.urdf')):
            raise ValueError('重量/重心辨识需要新采集的完整、静止、无接触真实记录：'+str(path))
        for sample in samples:validate_sample(sample)
        if samples[-1]['response_monotonic_s']-samples[0]['response_monotonic_s']<3:raise ValueError('每姿态需至少3秒记录')
        qs=np.asarray([s['state']['joint'] for s in samples])
        if np.max(np.ptp(qs,axis=0))>.2:raise ValueError('采集时机械臂未停稳')
        raw=np.asarray([s['force']['force_data'] for s in samples]);wrench=raw.mean(axis=0)
        if np.max(raw[:,:3].std(axis=0))>.5:raise ValueError('原始力噪声过大，暂不能辨识')
        install=vector(header['settings']['base_installation_pose_mm_deg'],6,'安装姿态')
        gravity=Rotation.from_euler('xyz',install[3:],degrees=True).inv().apply([0,0,-9.80665])
        g=R.T@arm.fk(np.deg2rad(qs.mean(axis=0)))[:3,:3].T@gravity
        skew=np.array([[0,-g[2],g[1]],[g[2],0,-g[0]],[-g[1],g[0],0]])
        A.append(np.column_stack([g,np.eye(3)]));Y.extend(wrench[:3])
        B.append(np.column_stack([-skew,np.eye(3)]));Z.extend(wrench[3:])
        records.append(dict(path=str(path.resolve()),sha256=sha(path)))
        contexts.append(dict(context=header['context'],settings=header['settings']))
    if len(records)<4 or len({r['sha256'] for r in records})!=len(records):raise ValueError('至少4个不同完整空载姿态')
    if any(c!=contexts[0] for c in contexts):raise ValueError('不能混合不同工具/控制器/安装参数的记录')
    A=np.vstack(A);B=np.vstack(B)
    if np.linalg.matrix_rank(A)!=4 or np.linalg.matrix_rank(B)!=6 or np.linalg.cond(B)>100:
        raise ValueError('姿态覆盖不足，重量/重心不能可靠辨识')
    x=np.linalg.lstsq(A,Y,rcond=None)[0];z=np.linalg.lstsq(B,Z,rcond=None)[0];mass=float(x[0])
    if mass<=.001:raise ValueError('辨识质量非正或过小；请核对传感器轴、安装姿态和力方向')
    force_error=float(np.sqrt(np.mean((A@x-Y)**2)));torque_error=float(np.sqrt(np.mean((B@z-Z)**2)))
    if force_error>.5 or torque_error>.05:raise ValueError(f'重力模型残差过大：{force_error:.3f}N / {torque_error:.3f}Nm')
    com=(R@(z[:3]/mass))*1000+sensor[:3]
    result=dict(mass_kg=mass,com_flange_mm=com.tolist(),sensor_pose_mm_deg=sensor,
        force_bias_sensor_n=x[1:].tolist(),torque_bias_sensor_nm=z[3:].tolist(),records=records,
        residual_rms_n=force_error,residual_rms_nm=torque_error,controller_written=False,
        note='依据真实原始力的静态最小二乘辨识；零偏仅作诊断，不写入固件，不替代官方六维力标定。')
    result['report_path']=archive(root,'load_identification',result);return result

def build_profile(client,root,tool_report,calibration_report,validation_path,*,calibration_confirmed,sign_confirmed,force_settings=None):
    if not calibration_confirmed or not sign_confirmed:raise ValueError('需确认示教器标定成功，并实测SDK施压力方向和接触反力方向')
    tool=json.loads(Path(tool_report).read_text(encoding='utf-8'));cal=json.loads(Path(calibration_report).read_text(encoding='utf-8'))
    tool_read=(tool.get('schema')==READBACK_SCHEMA and tool.get('tool_readback_verified') is True
        and tool.get('selected_tool_is_active') is True)
    external=(cal.get('schema')==EXTERNAL_CALIBRATION_SCHEMA and cal.get('operator_confirmed') is True)
    if tool.get('tool_write_verified') is not True and not tool_read:raise ValueError('缺少真实工具写入回读或活动工具只读记录')
    if cal.get('motion_observed_finished') is not True and not external:raise ValueError('缺少本软件四点运行记录或示教器已标定声明')
    if external:
        if sha(cal['readback_report'])!=cal['readback_report_sha256'] or Path(cal['readback_report']).resolve()!=Path(tool_report).resolve():
            raise ValueError('示教器标定声明绑定的工具读取报告不一致或已变化')
    validation_path=Path(validation_path);v=json.loads(validation_path.read_text(encoding='utf-8'))
    if v.get('schema')!='cleanbot.force_compensation_validation.v1' or v.get('observed_validation_passed') is not True:
        raise ValueError('请先完成不同空载姿态的补偿验证；当前报告未通过')
    context=read_context(client);match_tool(tool['requested'],context['tool_frame'])
    if tool['context']['robot_info']!=context['robot_info'] or cal['before']['robot_info']!=context['robot_info']:
        raise ValueError('标定/工具记录与当前机械臂不一致')
    for p in v['poses']:
        path=Path(p['path'])
        if sha(path)!=p['sha256']:raise ValueError('补偿验证原始记录已变')
        packets=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        if packets[0]['context']!=context:raise ValueError('补偿验证的设备/工具/工作坐标系与当前不一致')
        # New records must follow the software readback/declaration (or writes).
        if path.stat().st_mtime<max(Path(tool_report).stat().st_mtime,Path(calibration_report).stat().st_mtime):
            raise ValueError('补偿记录早于此次工具回读/标定声明或写入，请重新采集')
    for pattern in ('*zero_before_write.json','*calibration_before_start.json','*tool_before_write.json'):
        for p in Path(root).joinpath('force_configuration').glob(pattern):
            if p.stat().st_mtime>validation_path.stat().st_mtime:raise ValueError('补偿验证后进行了清零/标定/工具写入，请重新采集验证')
    profile=dict(schema=SCHEMA,context=context,tool=tool['requested'],force_settings_defaults=force_settings,
        tool_report=str(tool_report),tool_report_sha256=sha(tool_report),
        calibration_report=str(calibration_report),calibration_report_sha256=sha(calibration_report),
        compensation_report=str(validation_path.resolve()),compensation_report_sha256=sha(validation_path),
        sign_verified_by_operator=True,calibration_result_confirmed_by_operator=True,
        software_residual_validation_passed=True,contact_motion_commissioned=False,
        calibration_evidence_source=('operator_declaration_of_pendant_calibration' if external else 'software_four_point_motion_record'),
        tool_evidence_source=('controller_api2_read_only' if tool_read else 'software_write_and_readback'),
        internal_sensor_parameters_exported=False,
        zero_generation=getattr(client,'force_zero_generation',0))
    profile['report_path']=archive(root,'profile',profile);return profile


def _readiness_quality_reasons(quality,thresholds):
    """Explain measured failures without confusing data quality with completion."""
    raw=quality.get('channels',{}).get('force_data',{})
    metrics={
        'raw_force_noise_within_threshold':('std',0,'原始{}轴力噪声标准差','N',thresholds.noise_force_n),
        'raw_torque_noise_within_threshold':('std',3,'原始{}轴力矩噪声标准差','Nm',thresholds.noise_torque_nm),
        'raw_force_jump_within_threshold':('max_axis_jump',0,'原始{}轴力最大跳变','N',thresholds.jump_force_n),
        'raw_torque_jump_within_threshold':('max_axis_jump',3,'原始{}轴力矩最大跳变','Nm',thresholds.jump_torque_nm)}
    labels=dict(enough_samples='采样数量或时长不足（需要至少30点且覆盖3秒）',
        host_timestamps_monotonic='主机接收时间戳未严格递增',frames_unchanged='采集前后活动工具/工作坐标系变化',
        no_read_errors='采集存在读取错误',stationary_within_0_2deg='采集期间关节变化超过0.2°，未停稳',
        read_latency_within_threshold='力读取延迟超限',force_pose_skew_within_threshold='力与位姿读取时间差超限',
        gaps_within_threshold='相邻接收间隔超限')
    reasons=[]
    checks=quality.get('checks',{})
    for key,passed in (checks.items() if isinstance(checks,dict) else ()):
        if passed:continue
        if key in metrics:
            field,start,label,unit,limit=metrics[key];values=raw.get(field,[])[start:start+3]
            if len(values)==3:
                axis=max(range(3),key=lambda i:values[i])
                text=label.format('XYZ'[axis])+f' {values[axis]:.3f} {unit} > {limit:g} {unit}'
            else:text='缺少原始力统计，无法判定'+key
        else:text=labels.get(key,key)
        reasons.append(text+' ['+key+']')
    return reasons


def _readiness_failed_codes(observed,thresholds,*,context_unchanged=True):
    """Keep optional measurement thresholds distinct from invalid acquisition."""
    quality=observed.get('quality',{});channel=quality.get('channels',{}).get('tool_zero_force_data',{})
    checks=quality.get('checks');valid=isinstance(checks,dict)
    checks=checks if valid else {}
    codes=[key for key,passed in checks.items() if not passed]
    if (not valid or not CONTROLLER_REQUIRED_QUALITY_CHECKS<=checks.keys() or
        any(type(value) is not bool for value in checks.values())):codes.append('invalid_quality_checks')
    if observed.get('cancelled'):codes.append('capture_cancelled')
    if quality.get('errors'):codes.append('capture_read_errors')
    if quality.get('observed_thresholds_passed') is not True and not codes:codes.append('quality_not_passed')
    for name,key,limit in (('residual_force_within_threshold','maximum_force_norm_n',thresholds.residual_force_n),
                          ('residual_torque_within_threshold','maximum_torque_norm_nm',thresholds.residual_torque_nm)):
        value=channel.get(key)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):codes.append('invalid_'+key)
        elif value>limit:codes.append(name)
    if not context_unchanged:codes.append('context_changed')
    return codes


def build_controller_profile(client,root,*,calibration_confirmed,sign_confirmed,no_contact_confirmed,
                             force_settings,cancel=None,on_sample=None,thresholds=None,skip_diagnostic_thresholds=False,
                             expected_tool_name=None,expected_tcp_mm_deg=None):
    """Reuse pendant calibration; observe external force, never add compensation.

    The four-second stationary check is deliberately recorded as single-pose
    readiness, not as multi-orientation sensor calibration or validation.
    """
    from dataclasses import asdict
    from .force_commissioning import capture,Thresholds
    from .force_wiping import WipingSettings
    if calibration_confirmed is not True:raise ValueError('请确认当前实物工具已在示教器完成六维力传感器标定')
    if sign_confirmed is not True:raise ValueError('请先实测并确认SDK施压力方向和实测接触反力方向')
    if no_contact_confirmed is not True:raise ValueError('只读检查时，工具必须悬空、无接触且机械臂停稳')
    if type(skip_diagnostic_thresholds) is not bool:raise ValueError('跳过诊断阈值需要明确的布尔选择')
    WipingSettings(**force_settings).validate()
    thresholds_source='software_diagnostic_defaults' if thresholds is None else 'caller_diagnostic_values'
    thresholds=Thresholds() if thresholds is None else thresholds
    if not isinstance(thresholds,Thresholds):raise ValueError('只读检查阈值需要Thresholds诊断配置')
    thresholds.validate()
    def cancelled():
        if cancel and cancel():raise RobotError('已取消只读检查；未生成执行配置')
    cancelled();idle(client)
    tool=read_controller_tool(client,root)
    check_tool_selection(tool['requested'],expected_tool_name=expected_tool_name,expected_tcp_mm_deg=expected_tcp_mm_deg)
    declaration=record_external_calibration(client,root,tool['report_path'],confirmed=True)
    cancelled()
    observed=capture(client,root,duration_s=4.,frequency_hz=10,
        pose_label='官方标定后单姿态只读检查',no_contact_confirmed=True,
        thresholds=thresholds,cancel=cancel,on_sample=on_sample,
        settings={'force_profile_mode':CONTROLLER_PROFILE_MODE})
    cancelled();quality=observed['quality'];channel=quality.get('channels',{}).get('tool_zero_force_data',{})
    force=channel.get('maximum_force_norm_n',float('inf'))
    torque=channel.get('maximum_torque_norm_nm',float('inf'))
    reasons=_readiness_quality_reasons(quality,thresholds)
    if observed.get('cancelled'):reasons.append('采集已取消，记录不完整')
    if quality.get('errors'):reasons.append('采集读取错误：'+'；'.join(quality['errors']))
    if quality.get('observed_thresholds_passed') is not True and not reasons:
        reasons.append('采集质量未通过；请查看质量报告')
    if force>thresholds.residual_force_n:reasons.append(f'悬空剩余合力 {force:.3f} N > {thresholds.residual_force_n:g} N')
    if torque>thresholds.residual_torque_nm:reasons.append(f'悬空剩余合力矩 {torque:.3f} Nm > {thresholds.residual_torque_nm:g} Nm')
    context=read_context(client)
    unchanged=context==tool['context'] and observed['header']['context']==context
    if not unchanged:reasons.append('检查期间设备/活动工具/工作坐标系变化')
    failed_codes=_readiness_failed_codes(observed,thresholds,context_unchanged=unchanged)
    if 'invalid_quality_checks' in failed_codes:reasons.append('必要采集质量检查缺失或结果格式无效')
    skipped=[code for code in failed_codes if skip_diagnostic_thresholds and code in CONTROLLER_SKIPPABLE_CHECKS]
    blocking=[code for code in failed_codes if code not in skipped]
    idle(client);cancelled()
    readiness=dict(schema=READINESS_SCHEMA,mode=CONTROLLER_PROFILE_MODE,context=context,
        observed_readiness_passed=not reasons,failed_checks=reasons,
        failed_check_codes=failed_codes,diagnostic_thresholds_skipped_by_operator=skip_diagnostic_thresholds,
        skipped_failed_checks=skipped,blocking_failed_checks=blocking,
        failed_quality_checks=[key for key,passed in quality.get('checks',{}).items() if not passed],
        capture_completed=not observed.get('cancelled',False) and not quality.get('errors',[]),
        thresholds=asdict(thresholds),thresholds_source=thresholds_source,
        capture_path=observed['capture_path'],capture_sha256=sha(observed['capture_path']),
        quality_report=observed['report_path'],quality_report_sha256=sha(observed['report_path']),
        sample_count=quality.get('sample_count',0),duration_s=quality.get('duration_s',0),
        maximum_force_norm_n=force,maximum_torque_norm_nm=torque,
        tool_wrench_mean_n_nm=channel.get('mean'),tool_wrench_std_n_nm=channel.get('std'),
        mean_force_norm_n=(float(np.linalg.norm(channel['mean'][:3])) if channel.get('mean') else None),
        residual_force_limit_n=thresholds.residual_force_n,residual_torque_limit_nm=thresholds.residual_torque_nm,
        tool_report=tool['report_path'],tool_report_sha256=sha(tool['report_path']),
        calibration_report=declaration['report_path'],calibration_report_sha256=sha(declaration['report_path']),
        multi_orientation_validation_performed=False,controller_parameters_written=False,
        software_wrench_compensation_applied=False,motion_commands_sent=0,
        note='仅核对当前悬空静止姿态的真实外力。标定依据操作员的示教器完成声明；不代表全姿态补偿或接触擦拭已经验收。')
    # Failed captures still have their original quality report; do not save nonfinite placeholders.
    if not math.isfinite(force):readiness['maximum_force_norm_n']=None
    if not math.isfinite(torque):readiness['maximum_torque_norm_nm']=None
    readiness_path=archive(root,'controller_readiness',readiness)
    if blocking:
        summary=f'本次采集{readiness["sample_count"]}点 / {readiness["duration_s"]:.2f}秒'
        if readiness['capture_completed']:summary+='，采集已完成'
        raise RobotError('只读检查未通过：'+'；'.join(reasons)+'。'+summary+
            '；阈值为软件诊断设置，结果不等于官方标定失败。未写入、清零或重新标定控制器。报告：'+readiness_path)
    profile=dict(schema=SCHEMA,validation_mode=CONTROLLER_PROFILE_MODE,
        context=context,tool=tool['requested'],force_settings_defaults=force_settings,
        tool_report=tool['report_path'],tool_report_sha256=sha(tool['report_path']),
        calibration_report=declaration['report_path'],calibration_report_sha256=sha(declaration['report_path']),
        compensation_report=readiness_path,compensation_report_sha256=sha(readiness_path),
        sign_verified_by_operator=True,calibration_result_confirmed_by_operator=True,
        software_residual_validation_passed=False,single_pose_readiness_passed=not reasons,
        diagnostic_thresholds_skipped_by_operator=skip_diagnostic_thresholds,
        skipped_failed_checks=skipped,blocking_failed_checks=blocking,
        contact_motion_commissioned=False,calibration_evidence_source='operator_declaration_of_pendant_calibration',
        tool_evidence_source='controller_api2_read_only',internal_sensor_parameters_exported=False,
        software_wrench_compensation_applied=False,zero_generation=getattr(client,'force_zero_generation',0))
    profile['report_path']=archive(root,'profile',profile);return profile
