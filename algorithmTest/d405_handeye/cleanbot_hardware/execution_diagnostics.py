"""Cached, read-only execution diagnostics. Does not connect/query/control hardware."""
from datetime import datetime,timezone,timedelta
import copy
import json
import os
from pathlib import Path
import threading
import uuid

TZ=timezone(timedelta(hours=8))
_LOCK=threading.RLock()
_FORCE_ENTRY_FIELDS=('stage_timings_s','full_program_validation_count','selected_start_fk_count',
    'validation_policy','preparation_before_move_s','report_path')

def value(w,name,default=None):
    obj=getattr(w,name,None)
    if obj is None:return default
    try:return obj.value()
    except AttributeError:return default

def checked(w,name):
    obj=getattr(w,name,None)
    return bool(obj is not None and obj.isChecked())

def context(w):
    service=w.service;program=service.program
    speed=value(w,'speed',getattr(service.config,'speed_percent',None))
    compact=getattr(w,'compact',None)
    request=compact.requested_speed.value() if compact is not None else speed
    declared=program.get('max_speed_percent') if program is not None else None
    source=('historical_file_field_not_enforced' if program is not None and 'max_speed_percent' in program else
            'no_file_speed_field_no_default_cap' if program is not None else 'no_program_loaded')
    total=value(w,'speed_cap',service.settings.get('speed_limit_percent'))
    execution_cap=100 if program is not None else None
    extra={}
    provider=getattr(w,'diagnostics_context_provider',None)
    if provider is not None:
        try:extra=provider() or {}
        except Exception as error:extra={'cached_context_error':str(error)}
    force_summary=getattr(service.client,'last_force_summary',None)
    force_summary=force_summary if isinstance(force_summary,dict) else {}
    force_debug=force_summary.get('debug')
    if not isinstance(force_debug,dict):force_debug=force_summary.get('last_debug_fields')
    return {'program_path':str(service.path) if service.path is not None else None,
        'displayed_path':w.path.text() if hasattr(w,'path') else None,
        'imported_sha256':service.digest,'program_schema':program.get('schema') if program else None,
        'requested_percent':request,'legacy_widget_percent':speed,
        'client_configured_percent':getattr(service.config,'speed_percent',None),
        'program_cap_percent':declared,'program_cap_source':source,'user_total_cap_percent':total,
        'effective_execution_cap_percent':execution_cap,
        'legacy_default_percent':None,'legacy_speed_fields_enforced':False,
        'speed_source':'operator_selected_api_v_1_100',
        'execution_mode':getattr(service.config,'execution_mode','stop_at_points'),
        'canfd_frequency_hz':getattr(service.config,'canfd_frequency_hz',200),
        'canfd_interpolate_points':getattr(service.config,'canfd_interpolate_points',True),
        'canfd_low_follow':getattr(service.config,'canfd_low_follow',False),
        'canfd_sample_startup_geometry':getattr(service.config,'canfd_sample_startup_geometry',True),
        'canfd_plan_jerk_enabled':getattr(service.config,'canfd_plan_jerk_enabled',True),
        'requested_blend_percent':getattr(service.config,'blend_percent',0),
        'lookahead_requested_s':getattr(service.config,'lookahead_s',0.),
        'effective_blend_percent':(getattr(service.config,'blend_percent',0)
            if getattr(service.config,'execution_mode','stop_at_points') in ('connected_exact','controller_program') else 0),
        'last_connected_summary':getattr(service.client,'last_connected_summary',None),
        'duplicate_base_config_enforced':False,
        'file_generation_station_mm_deg':program.get('base_xyyaw_mm_deg') if program else None,
        'execution_transform':'none; imported joint targets used directly; no second Base/TCP compensation',
        'auto_precheck_before_motion':bool(compact is not None and getattr(compact,'direct_mode',False)),
        'return_speed_percent':value(w,'return_speed'),
        'connected_in_client':service.client is not None,'ui_busy':bool(w.normal_busy),
        'service_busy':bool(service.busy),'prechecked':bool(service.prechecked),
        'has_start_return_plan':service.start_return is not None,
        'acknowledgements':{name:checked(w,name) for name in
                            ('station_confirm','air_confirm','identity_confirm','confirm')},
        'controller':{'ip':service.config.ip,'port':service.config.port,
                      'expected_model':service.config.expected_model},
        'operator_settings':service.settings,
        'last_motion_point':getattr(w,'_last_motion_point',None),
        'last_motion_feedback':getattr(w,'_last_motion_feedback',None),
        'last_entry_audit':getattr(w,'_last_entry_audit',None),
        'last_restriction_audit':getattr(service.client,'last_restriction_audit',None),
        'last_restriction_feedback':getattr(service.client,'last_restriction_feedback',None),
        'force_control_debug':copy.deepcopy(force_debug) if isinstance(force_debug,dict) else None,
        'force_report_path':force_summary.get('report_path'),
        'force_run_speed_percent':force_summary.get('speed_percent'),
        'force_run_speed_application':force_summary.get('speed_application'),
        'force_stage_timings_s':copy.deepcopy(force_summary.get('stage_timings_s')),
        'force_start_comparisons':copy.deepcopy(force_summary.get('start_comparisons')),
        'force_prestart_state_check':copy.deepcopy(force_summary.get('prestart_state_check')),
        'force_effective_sdk_parameters':copy.deepcopy(force_summary.get('effective_sdk_parameters')),
        'force_contact_acceptance_policy':copy.deepcopy(force_summary.get('contact_acceptance_policy')),
        'force_contact_window_n':copy.deepcopy({key:force_summary.get('limits',{}).get(key)
            for key in ('contact_min_force_n','contact_max_force_n')}),
        'force_target_verified':force_summary.get('target_force_verified'),
        # Entry summaries are attached only after a dispatched positioning
        # attempt finishes; generic snapshots must not inherit the last entry.
        'force_entry_summary':None,
        'cached_only':True,'cached_context':extra}

def blockers(w,action='执行'):
    data=context(w);service=w.service;program=service.program;items=[]
    def add(code,reason,**details):items.append({'code':code,'reason':reason,**details})
    if data['ui_busy'] or data['service_busy']:add('TASK_BUSY','另一项任务未结束')
    if not data['connected_in_client']:add('NO_SHARED_CONNECTION','①尚未连接机械臂，或共享连接已失效')
    if program is None:
        add('NO_EXECUTABLE_PROGRAM','尚未加载有效的关节执行程序；几何法兰文件不是已准备好的执行程序')
    elif action!='回起点' and data['requested_percent'] is not None and data['requested_percent']>data['effective_execution_cap_percent']:
        add('SPEED_OUTSIDE_API_RANGE','请求速度超出官方API的1～100范围',actual=data['requested_percent'],
            expected_max=data['effective_execution_cap_percent'],source=data['program_cap_source'],
            program_field=data['program_cap_percent'],user_total=data['user_total_cap_percent'])
    if data['requested_percent']!=data['legacy_widget_percent']:
        add('SPEED_REQUEST_NOT_APPLIED','输入速度申请尚未应用到执行配置；不会静默改成较低速度运行',
            requested=data['requested_percent'],applied_widget=data['legacy_widget_percent'])
    methods=[('_geometry_matches','GEOMETRY_OR_STATION_MISMATCH')]
    if action!='回起点':methods.append(('_trajectory_speed_matches','SPEED_POLICY_NOT_MET'))
    for method,code in methods:
        try:getattr(service,method)()
        except Exception as error:add(code,str(error),exception_type=type(error).__name__)
    ack=data['acknowledgements']
    if not ack['station_confirm']:add('STATION_NOT_CONFIRMED','未确认现场站位、TCP及完整路径')
    if program and program.get('schema')=='cleanbot.hardware_air_run.v1' and not ack['air_confirm']:
        add('EMPTY_SPACE_NOT_CONFIRMED','空载程序要求确认现场无马桶且完整路径净空')
    if action in ('执行','回起点'):
        if not ack['identity_confirm']:add('IDENTITY_NOT_CONFIRMED','未核对现场设备/关节角与反馈一致')
        if not ack['confirm']:add('ONE_RUN_NOT_AUTHORIZED','本次运动尚未授权，或授权已消耗/失效')
        if action=='执行' and not data['prechecked'] and not data['auto_precheck_before_motion']:
            add('PRECHECK_NOT_PASSED','尚无本次有效执行预检')
        if action=='回起点' and not data['has_start_return_plan']:add('NO_START_RETURN_PLAN','尚无有效回起点计划')
    if action=='预检' and data['has_start_return_plan']:
        add('RETURN_PLAN_PENDING','已有回起点计划，应先单独回起点，再预检完整轨迹')
    guard=getattr(w,'operation_guard',None)
    if guard is not None:
        try:
            reason=guard()
            if reason:add('SHARED_CONTROLLER_UNAVAILABLE',reason)
        except Exception as error:add('SHARED_CONTROLLER_CONTEXT_UNAVAILABLE',str(error))
    return items,data

def build_record(w,event,action,*,reason=None,exception=None,dispatch='not_dispatched',trigger=None):
    if action in ('执行','回起点','预检','规划回起点'):
        conditions,data=blockers(w,action)
    else:conditions,data=[],context(w)
    if action=='真实力控擦拭':
        controls=getattr(getattr(w,'compact',None),'force_controls',None)
        data['force_requested_speed_percent']=value(controls,'wiping_speed')
    record={'timestamp':datetime.now(TZ).isoformat(timespec='milliseconds'),
        'event_id':uuid.uuid4().hex,'event':event,'action':action,'trigger':trigger,
        'attempt_id':getattr(w,'_diagnostic_attempt_ids',{}).get(action),
        'reason':reason,'exception':exception,'blockers':conditions,'context':data,
        'dispatch_state':dispatch,
        'motion_sent_by_this_record':False if dispatch=='not_dispatched' else 'unknown_check_motion_journal'}
    debug=data.get('force_control_debug')
    if action=='真实力控擦拭' and event in ('OPERATION_FAILED','OPERATION_COMPLETED'):
        # Preparation can fail before a run summary exists. A not-dispatched
        # attempt must also never inherit the previous run's cached values.
        if dispatch=='not_dispatched' or not isinstance(debug,dict):
            from .force_debug import debug_fields
            stop_reason=reason
            if stop_reason is None and isinstance(exception,dict):stop_reason=exception.get('message')
            if stop_reason is None and event=='OPERATION_COMPLETED':stop_reason='completed'
            debug=debug_fields(state=None,joint_reference=None,reference_pose=None,target_force_z=None,
                contact=None,trajectory_index=None,force_control_enabled=None,now=None,
                stop_reason=stop_reason,execution_phase='stopped')
            data.update(force_control_debug=debug,force_report_path=None,
                force_run_speed_percent=None,force_run_speed_application=None,
                force_stage_timings_s=None,force_start_comparisons=None,force_prestart_state_check=None,
                force_effective_sdk_parameters=None,force_contact_acceptance_policy=None,
                force_contact_window_n=None,force_target_verified=None)
        record['force_control_debug']=debug
        for name,item in debug.items():
            if name!='timestamp':record[name]=item
    if action=='接触段首点定位' and event in ('OPERATION_FAILED','OPERATION_COMPLETED'):
        entry=getattr(w.service.client,'last_force_entry_summary',None) if dispatch!='not_dispatched' else None
        entry=entry if isinstance(entry,dict) else {}
        detail={name:copy.deepcopy(entry.get(name)) for name in _FORCE_ENTRY_FIELDS}
        detail['cached_only']=True
        data['force_entry_summary']=detail
        record['force_entry_summary']=detail
    return record

def format_record(record):
    d=record['context'];lines=[f'[{record["event"]}] {record["action"]} · {record["timestamp"]}',
        '文件：'+str(d['program_path'] or d['displayed_path'] or '未导入'),
        'SHA256：'+str(d['imported_sha256'] or '无有效导入哈希'),
        f'普通轨迹速度：申请={d["requested_percent"]}% · 客户端配置={d["client_configured_percent"]}% · '
        f'文件历史字段={d["program_cap_percent"]} · 来源={d["program_cap_source"]}（不参与限速） · '
        f'API范围=1..100%；无额外速度上限',
        f'状态：连接={d["connected_in_client"]} · 界面忙={d["ui_busy"]} · '
        f'服务忙={d["service_busy"]} · 预检={d["prechecked"]} · 回起点计划={d["has_start_return_plan"]}']
    if record['reason']:lines.append('直接原因：'+str(record['reason']))
    if record['action']=='真实力控擦拭':
        speed=d.get('force_requested_speed_percent')
        if speed is not None:lines.append(f'擦拭执行速度：本次设置 {speed}%')
        effective=d.get('force_run_speed_percent')
        if effective is not None and isinstance(record.get('force_control_debug'),dict):
            application={'movel_api_v':'MoveL 指令速度', 'joint_time_plan':'CANFD 参考轨迹规划比例'}
            mode=application.get(d.get('force_run_speed_application'),'力控擦拭速度')
            lines.append(f'{mode}：{effective}%')
    direct_canfd=d['execution_mode']=='canfd_stream' and d.get('canfd_interpolate_points') is False
    startup_geometry=d.get('canfd_sample_startup_geometry',True)
    if d['execution_mode']=='canfd_stream':
        reference_hz=d['canfd_frequency_hz']
        hz=reference_hz if direct_canfd or d.get('canfd_low_follow') else 200
        ms=1000//hz;follow_name='高跟随' if hz==200 else '低跟随'
        targets=('点间插值关闭；进场后每周期一个原目标；速度百分比用于动态上限。' if direct_canfd else
                 '保留原目标和顺序，五次C2曲线；速度百分比用于时间规划。')
        lines.append(f'执行方式：CANFD 规划{reference_hz}Hz、实际发送{hz}Hz{follow_name}；{targets}'
            f'原生绝对定时{ms}ms发送，trajectory_mode=0/radio=0。'
            '使用独立UDP实际反馈；发送迟到、间隔异常、反馈超时停止，不追赶补发、不自动重试。')
        lines.append('启动几何采样：'+('开启。' if startup_geometry else '关闭，进场仅查端点，保留奇异位检查。'))
        if not direct_canfd:
            lines.append('轨迹 jerk 限制：'+('开启。' if d.get('canfd_plan_jerk_enabled',True)
                else '关闭；实际进场仍限制 jerk。'))
    elif d['execution_mode']=='teach_replay':
        lines.append('执行方式：示教式连续；保留原关节目标，五次C2曲线和共享切向；重新检查新曲线；5ms整段预载。'
            '所选速度只用于时间规划，复现倍率100%；不使用交融r、64点批次或逐点等待。')
    else:lines.append('执行方式：'+d['execution_mode']+
        f'；交融r申请={d["requested_blend_percent"]}%，中间点生效={d["effective_blend_percent"]}%；'+
        ('进场首点/整条末点r=0，无64点停车边界。' if d['execution_mode']=='controller_program' else '首点/每批末点r=0。')+
        'r>0允许略过中间点；接收成功不等于实测到位，原逐点路径检查不验证交融过渡。')
    if d.get('last_connected_summary') is not None:
        lines.append('连续连接汇总：'+json.dumps(d['last_connected_summary'],ensure_ascii=False,default=str))
    lines.append(('预规划：每次核对原始点直发动态上限、进场和原目标间路径。全部通过后才准备发点。'
        if startup_geometry else '预规划：核对原始点直发动态上限和进场端点。原目标间连线不做几何采样。')
        if direct_canfd else
        ('预规划：每次重新生成插值时间规划，不逐样本检查内部曲线。'
        +('单独采样检查进场。' if startup_geometry else '进场几何仅查两端。')
        +'原目标关节范围和实时反馈监视保留。全部样本准备到主机内存后透传。')
        if d['execution_mode']=='canfd_stream' else
        '预规划：连续曲线规划、模型采样检查和整段上传完成后才启动；不是点击后立即运动。'
        if d['execution_mode']=='teach_replay' else
        '预规划：整条完整预载，不使用主机时间窗口；程序节点速度100%，所选轨迹速度作为程序运行倍率，不叠加第二份API v。'
        if d['execution_mode']=='controller_program' else
        f'预规划窗口：{d["lookahead_requested_s"]:g}s（0为每批最多64点）；主机按估算时长预缓存，'
        '不是控制器内部前瞻设置或点间等待；每批最多64点、批末停稳，估算不保证实际时长。')
    if d['auto_precheck_before_motion']:
        lines.append('执行方式：明确点击才运动；CANFD仅核对原文件/原目标限位、实际起点进场和反馈条件，内部曲线几何扫描已取消。'
            if d['execution_mode']=='canfd_stream' and not direct_canfd else
            '执行方式：明确点击执行后，后台自动预检；通过才下发运动，不省略检查。')
    for item in record['blockers']:
        label='阻止条件 ' if record['dispatch_state']=='not_dispatched' else '当前界面条件（授权可能已消耗；不等同于失败根因） '
        lines.append(label+json.dumps(item,ensure_ascii=False,default=str))
    if record['exception']:lines.append('异常详情：'+json.dumps(record['exception'],ensure_ascii=False,indent=2,default=str))
    if isinstance(record.get('force_control_debug'),dict):
        lines.append('力控调试：'+json.dumps({
            'force_control_debug':record['force_control_debug'],'force_report_path':d.get('force_report_path'),
            'force_stage_timings_s':d.get('force_stage_timings_s'),
            'force_start_comparisons':d.get('force_start_comparisons'),
            'force_prestart_state_check':d.get('force_prestart_state_check'),
            'force_effective_sdk_parameters':d.get('force_effective_sdk_parameters'),
            'force_contact_acceptance_policy':d.get('force_contact_acceptance_policy'),
            'force_contact_window_n':d.get('force_contact_window_n'),
            'force_target_verified':d.get('force_target_verified')},ensure_ascii=False,default=str))
    if (record.get('action')=='接触段首点定位' and
            record.get('event') in ('OPERATION_FAILED','OPERATION_COMPLETED') and
            isinstance(record.get('force_entry_summary'),dict)):
        lines.append('接触段首点定位耗时与次数（仅缓存，不额外读取设备）：'+
            json.dumps(record['force_entry_summary'],ensure_ascii=False,default=str))
    lines.append('设备与确认：'+json.dumps({'controller':d['controller'],'acknowledgements':d['acknowledgements']},ensure_ascii=False,default=str))
    lines.append('执行坐标：文件生成站位='+str(d['file_generation_station_mm_deg'])+
        '；第⑧不比较或应用另一份ΔBase配置；关节目标直接来自文件，实际场地仍需确认。')
    if d.get('last_entry_audit') is not None:
        lines.append('当前姿态→首点进场检查（不改关节目标，不回旧种子）：'+json.dumps(d['last_entry_audit'],ensure_ascii=False,default=str))
    if d.get('last_restriction_audit') is not None:
        lines.append('包内限制点整条路径检查（非整片点云）：'+json.dumps(d['last_restriction_audit'],ensure_ascii=False,default=str))
    if d.get('last_restriction_feedback') is not None:
        lines.append('限制点反馈采样软停止诊断（非安全连续避碰）：'+json.dumps(d['last_restriction_feedback'],ensure_ascii=False,default=str))
    lines.append('最后已缓存反馈（不为日志额外读设备）：'+json.dumps({
        'last_motion_point':d['last_motion_point'],'last_motion_feedback':d['last_motion_feedback'],
        'cached_context':d['cached_context']},ensure_ascii=False,default=str))
    lines.append('派发状态：'+record['dispatch_state']+'；本条日志本身不连接或控制机械臂。')
    return '\n'.join(lines)

def persist(root,record):
    directory=Path(os.environ.get('CLEANBOT_DIAGNOSTICS_ROOT',str(Path(root)/'logs')))
    directory.mkdir(parents=True,exist_ok=True)
    day=record['timestamp'][:10].replace('-','')
    plain=directory/('execution_'+day+'.log');structured=directory/('execution_'+day+'.jsonl')
    with _LOCK:
        with plain.open('a',encoding='utf-8') as stream:stream.write(format_record(record)+'\n\n')
        with structured.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False,default=str)+'\n')
    return plain,structured
