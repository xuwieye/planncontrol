"""Stages1/2: shared-handle read-only six-axis capture and residual validation.

No sensor zeroing, calibration setter, force-mode setter or movement is used.
All force timestamps below are host receipt times, NOT sensor sample times.
"""
from dataclasses import asdict,dataclass
from datetime import datetime,timezone
import ctypes as C
import hashlib,json,math,time,uuid
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .client import RobotError,check,vector

FIELDS=('force_data','zero_force_data','work_zero_force_data','tool_zero_force_data')
ROADMAP=(
    ('传感器通信','六轴读取、主机时间、延迟/噪声/跳变统计','数据稳定、时间戳可用、无异常跳变'),
    ('标定与补偿','多姿态空载采集、补偿残余力验证','不同空载姿态下残余力满足指定精度'),
    ('接触检测','低速寻面与接触/失接触状态机','可靠区分未接触与已接触'),
    ('单点恒力','法向压力闭环，无切向刷洗','力收敛且不持续振荡'),
    ('平面刷洗','恒力与短距离切向路径','力偏差、轨迹偏差受控'),
    ('简单曲面刷洗','D405法向、姿态自适应与力位混合','小曲率跟随、不失接触'),
    ('完整马桶轨迹','连续C2、力位混合、覆盖与避碰验收','覆盖、接触力、碰撞及完成率验收'))


@dataclass(frozen=True)
class Thresholds:
    noise_force_n:float=.2
    noise_torque_nm:float=.02
    jump_force_n:float=2.
    jump_torque_nm:float=.2
    residual_force_n:float=1.
    residual_torque_nm:float=.1
    max_read_latency_s:float=.2
    max_gap_s:float=.3

    def validate(self):
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0 for v in asdict(self).values()):
            raise ValueError('诊断阈值必须为正有限数；不是传感器额定精度')


def normalize_force_data(data):
    """API2 to_dict may retain c_float_Array_6 instead of Python lists.

    Normalize only this SDK boundary. Do not relax saved-record validation,
    scale physical units, or substitute zero for missing/malformed channels.
    """
    if not isinstance(data,dict):raise RobotError('rm_get_force_data: expected a dictionary, received '+type(data).__name__)
    result={}
    for name in FIELDS:
        value=data.get(name);received_type=type(value).__name__
        if isinstance(value,C.Array) and value._type_ in (C.c_float,C.c_double):value=list(value)
        try:result[name]=vector(value,6,name+' [N,N,N,Nm,Nm,Nm]')
        except RobotError as error:
            raise RobotError(str(error)+'；SDK字段类型='+received_type) from error
    return result


def read_sample(client):
    """Only two read-only getters under the application's shared SDK lock."""
    with client.lock:
        arm=client.require();started=time.monotonic()
        ret,force=arm.rm_get_force_data();received=time.monotonic();check(ret,'rm_get_force_data 真实六维力读取')
        values=normalize_force_data(force)
        state_started=time.monotonic();ret,state=arm.rm_get_current_arm_state();state_received=time.monotonic()
        check(ret,'真实六维力采集时读取关节状态')
        state=dict(state,joint=vector(state.get('joint'),7,'实际关节'),
            pose=vector(state.get('pose'),6,'控制器活动坐标系位姿'),_feedback_monotonic=state_received)
    return dict(source='sdk_rm_get_force_data',force=values,state=state,
        request_monotonic_s=started,response_monotonic_s=received,
        host_utc=datetime.now(timezone.utc).isoformat(),read_latency_s=received-started,
        state_request_monotonic_s=state_started,state_response_monotonic_s=state_received,
        force_state_skew_s=state_received-received,
        timestamp_origin='host_response_monotonic_not_sensor_sample',device_sample_timestamp=None,
        sensor_and_pose_hardware_synchronized=False)


def read_context(client):
    with client.lock:
        arm=client.require()
        for name in ('rm_get_force_data','rm_get_current_arm_state','rm_get_current_tool_frame','rm_get_current_work_frame'):
            if not callable(getattr(arm,name,None)):raise RobotError('SDK缺少真实只读接口 '+name)
        info=client.info or {}
        if info.get('force_type') not in ('6F','6FB','6FB-V'):
            raise RobotError('当前共享连接未确认六维力型号：'+str(info.get('force_type')))
        ret,tool=arm.rm_get_current_tool_frame();check(ret,'采集前后读取活动工具')
        ret,work=arm.rm_get_current_work_frame();check(ret,'采集前后读取活动工作坐标系')
        return dict(robot_info=info,ip=client.config.ip,port=client.config.port,tool_frame=tool,work_frame=work)


def validate_sample(row):
    if (row.get('source')!='sdk_rm_get_force_data' or
        row.get('timestamp_origin')!='host_response_monotonic_not_sensor_sample' or
        row.get('device_sample_timestamp') is not None or
        row.get('sensor_and_pose_hardware_synchronized') is not False):
        raise ValueError('记录的数据来源或时间标记不符合只读采集格式')
    for name in FIELDS:vector(row.get('force',{}).get(name),6,name)
    vector(row.get('state',{}).get('joint'),7,'实际关节')
    vector(row.get('state',{}).get('pose'),6,'控制器位姿')
    keys=('request_monotonic_s','response_monotonic_s','state_request_monotonic_s',
          'state_response_monotonic_s','read_latency_s','force_state_skew_s')
    for key in keys:
        value=row.get(key)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            raise ValueError('无效采集时间字段：'+key)
    t0,t1,t2,t3=(row[k] for k in keys[:4])
    if not t0<=t1<=t2<=t3 or abs(t1-t0-row['read_latency_s'])>1e-6 or abs(t3-t1-row['force_state_skew_s'])>1e-6:
        raise ValueError('采集时间顺序或延迟不一致')


def summarize(samples,thresholds,*,frames_unchanged,errors=None):
    thresholds.validate();errors=list(errors or [])
    if not samples:return dict(sample_count=0,observed_thresholds_passed=False,errors=errors,
        stage_1_accepted=False,stage_2_accepted=False,reason='没有真实六维力样本')
    for row in samples:validate_sample(row)
    stamps=np.array([r['response_monotonic_s'] for r in samples]);gaps=np.diff(stamps)
    latency=np.array([r['read_latency_s'] for r in samples]);rows={}
    for field in FIELDS:
        a=np.array([r['force'][field] for r in samples]);delta=np.abs(np.diff(a,axis=0))
        rows[field]=dict(mean=a.mean(axis=0).tolist(),std=a.std(axis=0).tolist(),
            max_abs=np.abs(a).max(axis=0).tolist(),maximum_force_norm_n=float(np.linalg.norm(a[:,:3],axis=1).max()),
            maximum_torque_norm_nm=float(np.linalg.norm(a[:,3:],axis=1).max()),
            max_axis_jump=(delta.max(axis=0) if len(delta) else np.zeros(6)).tolist())
    raw=rows['force_data'];joint=np.array([r['state']['joint'] for r in samples]);span=np.ptp(joint,axis=0)
    enough=bool(len(samples)>=30 and stamps[-1]-stamps[0]>=3.)
    checks=dict(enough_samples=enough,host_timestamps_monotonic=bool(np.all(gaps>0)),
        frames_unchanged=bool(frames_unchanged),no_read_errors=not errors,
        stationary_within_0_2deg=bool(span.max()<=.2),
        read_latency_within_threshold=bool(latency.max()<=thresholds.max_read_latency_s),
        force_pose_skew_within_threshold=bool(max(s['force_state_skew_s'] for s in samples)<=thresholds.max_read_latency_s),
        gaps_within_threshold=bool(not len(gaps) or gaps.max()<=thresholds.max_gap_s),
        raw_force_noise_within_threshold=max(raw['std'][:3])<=thresholds.noise_force_n,
        raw_torque_noise_within_threshold=max(raw['std'][3:])<=thresholds.noise_torque_nm,
        raw_force_jump_within_threshold=max(raw['max_axis_jump'][:3])<=thresholds.jump_force_n,
        raw_torque_jump_within_threshold=max(raw['max_axis_jump'][3:])<=thresholds.jump_torque_nm)
    return dict(sample_count=len(samples),duration_s=float(stamps[-1]-stamps[0]),channels=rows,
        mean_receive_frequency_hz=float((len(stamps)-1)/(stamps[-1]-stamps[0])) if len(stamps)>1 else None,
        maximum_gap_s=float(gaps.max()) if len(gaps) else None,maximum_read_latency_s=float(latency.max()),
        maximum_force_pose_skew_s=max(s['force_state_skew_s'] for s in samples),
        joint_span_deg=span.tolist(),stationary_within_0_2deg=bool(span.max()<=.2),
        checks=checks,observed_thresholds_passed=bool(all(checks.values())),errors=errors,
        timestamp_origin='host_response_monotonic_not_sensor_sample',device_sample_timestamp_available=False,
        threshold_status='operator_diagnostic_values_not_manufacturer_accuracy',thresholds=asdict(thresholds),
        stage_1_accepted=False,stage_2_accepted=False,force_control_enabled=False,
        acceptance_note='统计满足本次数值阈值不等于阶段验收；无设备采样时间戳、无标定或接触证据')


def capture(client,root,*,duration_s=10.,frequency_hz=10,pose_label='',no_contact_confirmed=False,
            thresholds=None,cancel=None,on_sample=None,settings=None):
    if not client.motion_lock.acquire(blocking=False):raise RobotError('运动任务占用句柄，不能插入TCP六维力轮询')
    try:
        return _capture(client,root,duration_s=duration_s,frequency_hz=frequency_hz,pose_label=pose_label,
            no_contact_confirmed=no_contact_confirmed,thresholds=thresholds,cancel=cancel,on_sample=on_sample,settings=settings)
    finally:client.motion_lock.release()


def _capture(client,root,*,duration_s,frequency_hz,pose_label,no_contact_confirmed,thresholds,cancel,on_sample,settings):
    thresholds=thresholds or Thresholds();thresholds.validate()
    if (isinstance(duration_s,bool) or not math.isfinite(duration_s) or not .1<=duration_s<=600 or
        type(frequency_hz) is not int or not 1<=frequency_hz<=20):raise ValueError('诊断采集时长0.1～600秒，TCP轮询1～20Hz')
    context=read_context(client)
    model=Path(root)/'physical_model.urdf'
    model_sha=hashlib.sha256(model.read_bytes()).hexdigest() if model.is_file() else None
    run=Path(root)/'force_commissioning'/(time.strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8]);run.mkdir(parents=True)
    path=run/'force_capture.jsonl';report_path=run/'quality_report.json'
    header=dict(schema='cleanbot.real_force_capture.v1',source='sdk_rm_get_force_data',context=context,
        requested_frequency_hz=frequency_hz,duration_s=duration_s,pose_label=pose_label,
        no_contact_confirmed=bool(no_contact_confirmed),settings=settings,
        model_sha256=model_sha,
        timestamp_origin='host_response_monotonic_not_sensor_sample',device_sample_timestamp=None,
        calibration_verified=False,motion_commands_sent=0,force_control_enabled=False)
    samples=[];errors=[];unchanged=False;cancelled=False;period=1/frequency_hz;skipped=0
    begun=time.monotonic();next_read=begun
    with path.open('x',encoding='utf-8') as stream:
        def write(row):stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
        write(dict(event='header',**header))
        try:
            while time.monotonic()-begun<duration_s:
                if cancel and cancel():cancelled=True;break
                remaining=next_read-time.monotonic()
                if remaining>0:time.sleep(min(remaining,.02));continue
                sample=read_sample(client);sample['sequence']=len(samples)+1
                samples.append(sample);write(dict(event='sample',**sample))
                if on_sample:on_sample(sample)
                next_read+=period
                now=time.monotonic()
                if next_read<now:
                    skipped+=max(1,math.ceil((now-next_read)/period));next_read=now+period
            final_context=read_context(client);unchanged=final_context==context
        except Exception as error:
            errors.append(type(error).__name__+': '+str(error));write(dict(event='read_error',error=errors[-1]))
        quality=summarize(samples,thresholds,frames_unchanged=unchanged,errors=errors)
        if cancelled:quality['observed_thresholds_passed']=False;quality['acceptance_note']='采集已取消，保留数据但不作为完整补偿验证记录'
        result=dict(schema='cleanbot.real_force_quality.v1',capture_path=str(path),report_path=str(report_path),
            header=header,quality=quality,cancelled=cancelled,skipped_requested_slots=skipped,
            motion_commands_sent=0,force_control_enabled=False)
        report_path.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
        write(dict(event='completed' if not errors else 'failed',report_path=str(report_path),cancelled=cancelled,
            frames_unchanged=unchanged))
    if errors:raise RobotError(errors[-1]+'；真实采集记录：'+str(path)+'；质量报告：'+str(report_path))
    return result


def verify_compensation(paths,thresholds,model_root):
    """No setter: validate recorded controller external-force residuals across poses."""
    from .offline_kinematics import Arm
    thresholds.validate();paths=[Path(p).resolve() for p in paths]
    if len(set(paths))!=len(paths) or len(paths)<3:raise ValueError('至少导入3份不同姿态的真实采集JSONL，不能重复文件')
    model=Path(model_root)/'physical_model.urdf';model_sha=hashlib.sha256(model.read_bytes()).hexdigest()
    arm=Arm(model);rows=[];identities=[];directions=[];content_hashes=set()
    for path in paths:
        packets=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        if not packets or any(not isinstance(p,dict) for p in packets):raise ValueError('空记录或无效采集记录：'+str(path))
        header=packets[0];samples=[r for r in packets if r.get('event')=='sample']
        terminal=packets[-1]
        complete=(terminal.get('event')=='completed' and terminal.get('frames_unchanged') is True
            and terminal.get('cancelled') is False)
        incomplete=terminal.get('event')=='sample' and terminal.get('source')=='sdk_rm_get_force_data'
        if (header.get('schema')!='cleanbot.real_force_capture.v1' or header.get('source')!='sdk_rm_get_force_data'
            or header.get('no_contact_confirmed') is not True or not (complete or incomplete)
            or header.get('model_sha256')!=model_sha):
            raise ValueError('不是完整的、已声明无接触的真实采集：'+str(path))
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in content_hashes:raise ValueError('重复内容不能充当不同姿态')
        content_hashes.add(digest)
        if any(r.get('event')=='read_error' for r in packets):raise ValueError('采集包含通信错误：'+str(path))
        quality=summarize(samples,thresholds,frames_unchanged=complete,
            errors=['缺少采集结束确认；原始样本仅作只读分析'] if incomplete else None)
        if not samples:raise ValueError('没有真实样本：'+str(path))
        settings=header.get('settings') or {};install=settings.get('base_installation_pose_mm_deg')
        install=vector(install,6,'采集时Base安装姿态')
        gravity=Rotation.from_euler('xyz',install[3:],degrees=True).inv().apply([0,0,-1.])
        q=np.mean([s['state']['joint'] for s in samples],axis=0)
        direction=arm.fk(np.deg2rad(q))[:3,:3].T@gravity;directions.append(direction)
        identities.append(dict(context=header['context'],settings={key:settings.get(key) for key in
            ('base_installation_pose_mm_deg','tool_tcp_mm_deg','tool_geometry_mm')}))
        comp=quality['channels']['tool_zero_force_data']
        rows.append(dict(path=str(path),sha256=digest,pose_label=header['pose_label'],
            completion_evidence_available=complete,sample_count=len(samples),quality=quality,
            residual_force_max_n=comp['maximum_force_norm_n'],residual_torque_max_nm=comp['maximum_torque_norm_nm'],
            mean_wrench=comp['mean'],std_wrench=comp['std'],gravity_direction_flange=direction.tolist()))
    if any(row!=identities[0] for row in identities):raise ValueError('控制器、工具/工作坐标系或几何配置不一致，不能混合做补偿验证')
    # Check every triple; a greedy selection would depend on file order.
    import itertools
    angles=np.rad2deg(np.arccos(np.clip(np.asarray(directions)@np.asarray(directions).T,-1,1)))
    covered=any(all(angles[i,j]>=20. for i,j in itertools.combinations(triple,2))
        for triple in itertools.combinations(range(len(directions)),3))
    residual_pass=all(r['residual_force_max_n']<=thresholds.residual_force_n and
        r['residual_torque_max_nm']<=thresholds.residual_torque_nm for r in rows)
    quality_pass=all(r['quality']['observed_thresholds_passed'] for r in rows)
    return dict(schema='cleanbot.force_compensation_validation.v1',poses=rows,
        sufficiently_distinct_gravity_orientations=covered,gravity_direction_pairwise_angles_deg=angles.tolist(),
        model_sha256=model_sha,residual_thresholds_passed=residual_pass,all_record_quality_passed=quality_pass,
        incomplete_record_count=sum(not r['completion_evidence_available'] for r in rows),
        observed_validation_passed=bool(covered and residual_pass and quality_pass),
        thresholds=asdict(thresholds),stage_2_accepted=False,calibration_written=False,
        note='只验证已记录的控制器补偿结果；不求解/写入零偏、工具质量或重心，不将诊断阈值当作额定精度',
        motion_commands_sent=0,force_control_enabled=False)
