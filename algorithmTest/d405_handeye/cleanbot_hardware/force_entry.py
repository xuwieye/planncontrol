"""Explicit MoveJ positioning for one contact phase; never enables force control.

The GUI owns service.busy and the shared client's motion_lock. The original
bundle remains immutable. An approved split approach adds one stop before its
selected first joint target.
"""
import json,math,time,traceback,uuid
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .client import RobotError,check,vector
from .force_calibration import sha,write,check_tool_selection
from .force_execution import validate_profile
from .program_snapshot import ValidatedEditorBundle
from utils.transforms import pose_to_matrix


def pose_error(reference,actual):
    a=np.asarray(vector(reference,6,'接触段首点刷头TCP'))
    b=np.asarray(vector(actual,6,'实际刷头TCP'))
    return (float(np.linalg.norm(a[:3]-b[:3])*1000),
        float(np.rad2deg((Rotation.from_euler('xyz',b[3:]).inv()*Rotation.from_euler('xyz',a[3:])).magnitude())))


def selected_start_pose(bundle, phase_index, waypoint_index=0):
    """Compute the reference for the original first joint target of this phase."""
    from .offline_kinematics import Arm

    values=np.asarray(vector(bundle.report['settings']['tool_tcp_mm_deg'],6,'已验证轨迹TCP'))
    tool_pose = [*(values[:3]/1000).tolist(), *np.deg2rad(values[3:]).tolist()]
    q=bundle.program['phases'][phase_index]['waypoints_deg'][waypoint_index]
    arm = Arm(bundle.path.parent/'models/physical_model.urdf')
    brush = arm.fk(np.deg2rad(q)) @ pose_to_matrix(tool_pose)
    angles = Rotation.from_matrix(brush[:3, :3]).as_euler('xyz')
    brush_pose = [*brush[:3, 3].tolist(), *angles.tolist()]
    bundle.verify()
    return tool_pose, brush_pose


def position(client,root,program_path,profile_path,phase_index,*,speed_percent,cancel,
             on_feedback=None,confirmed=False,poll_s=.05,allow_split_entry=False,
             waypoint_index=0,validated_bundle=None):
    if confirmed is not True or not client.config.allow_motion:
        raise RobotError('首点定位需要本次明确的运动授权')
    if type(speed_percent) is not int or not 1<=speed_percent<=100:
        raise RobotError('首点定位速度须为1～100%的整数')
    if type(phase_index) is not int or phase_index<0:raise RobotError('请明确选择接触段后定位')
    if type(allow_split_entry) is not bool:raise RobotError('分步进场需要明确选择')
    if not math.isfinite(poll_s) or poll_s<=0:raise ValueError('定位反馈间隔须为正数')
    def stopped():
        if cancel():raise RobotError('首点定位已取消；不自动续发')
    preparation_started=time.monotonic();timings={}
    def timed(name,operation):
        stopped();begin=time.monotonic()
        try:return operation()
        finally:timings[name]=round(time.monotonic()-begin,6)
    stopped()
    folder=Path(root)/'force_entry_runs'/(time.strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8])
    folder.mkdir(parents=True,exist_ok=False);report_path=folder/'summary.json'
    summary=dict(schema='cleanbot.contact_entry_position.v1',program_path=str(program_path),
        profile_path=str(profile_path),phase_index=phase_index,speed_percent=speed_percent,
        completed=False,at_contact_start=False,dispatch_attempted=False,motion_commands_sent=0,
        force_control_started=False,wiping_started=False,source_program_modified=False,
        execution_api='rm_movej',blend_r=0,allow_split_entry=allow_split_entry,entry_legs_completed=0,
        stop_errors=[],report_path=str(report_path),
        stage_timings_s=timings,full_program_validation_count=0,selected_start_fk_count=0,
        validation_policy='once_per_request_then_bound_file_hash_checks',
        persistent_cache_used=False,full_trajectory_draft_generated=False)
    client.last_force_entry_summary=summary
    write(report_path,summary)
    checker=None;client._feedback_restriction_model=None
    try:
        bundle=validated_bundle
        if bundle is None:
            bundle=timed('full_program_validation',lambda:ValidatedEditorBundle.load(program_path,cancel=cancel))
            summary['full_program_validation_count']=1
        else:
            if not isinstance(bundle,ValidatedEditorBundle):raise RobotError('定位缺少有效程序快照')
            bundle.verify(path=program_path)
        program,digest=bundle.program,bundle.digest
        if phase_index>=len(program['phases']):raise RobotError('所选接触段不存在，请重新选择')
        phase=program['phases'][phase_index]
        targets=phase['waypoints_deg']
        if type(waypoint_index) is not int or not 0<=waypoint_index<len(targets):
            raise RobotError('所选衔接点不存在')
        target=vector(targets[waypoint_index],7,'所选轨迹点关节')
        summary['waypoint_index']=waypoint_index
        profile_digest=sha(profile_path)
        profile=timed('initial_tool_profile_validation',lambda:validate_profile(client,profile_path))
        if sha(profile_path)!=profile_digest:raise RobotError('首点定位准备期间力控配置变化')
        point_options={'waypoint_index':waypoint_index} if waypoint_index else {}
        tool_pose,first=timed('selected_start_fk',lambda:selected_start_pose(bundle,phase_index,**point_options))
        summary['selected_start_fk_count']=1
        summary['trajectory_tcp_mm_deg']=bundle.program['tool_tcp_mm_deg']
        summary['profile_tool']=profile['tool']
        # Use the returned checked TCP so only the selected-start FK is needed.
        tcp_mm_deg=[*(v*1000 for v in tool_pose[:3]),*np.rad2deg(tool_pose[3:]).tolist()]
        summary['tool_tcp_comparison']=check_tool_selection(profile['tool'],expected_tcp_mm_deg=tcp_mm_deg)
        first=vector(first,6,'首点刷头位姿')
        summary.update(program_sha256=digest,profile_sha256=profile_digest,phase_name=phase['name'],
            target_joint_deg=target,target_brush_pose_m_rad=first)
        if getattr(client,'_connection_queue_pending',False):raise RobotError('上次连续队列未清除，请先停止并确认队列已清除')
        initial=timed('initial_controller_state',lambda:client.planning_state(program,digest))
        current=vector(initial['joint'],7,'定位前实际关节');limits=client.limits()
        client.validate_joints(target,limits)
        stopped()
        notice=getattr(client,'entry_audit_feedback',None)
        if notice:notice(dict(status='checking',current_joint_deg=current,first_target_joint_deg=target,
            phase_index=phase_index,phase_name=phase['name']))
        from .runtime_entry import audit_validated_entry
        try:
            audited=timed('actual_to_first_edge_audit',lambda:audit_validated_entry(
                bundle,current,cancel=cancel,phase_index=phase_index,allow_split_entry=allow_split_entry,
                **point_options))
        except RobotError as error:
            detail=getattr(error,'check_detail',None)
            if detail:summary['entry_check_detail']=detail
            if not allow_split_entry and detail and detail.get('kind')=='singularity_shoulder':
                raise RobotError(str(error)+'；可勾选「允许分步进场（每步停稳）」并重新确认') from error
            raise
        planned=[vector(q,7,'已检查的进场关节目标') for q in audited['entry_waypoints_joint_deg']]
        split=audited['entry_strategy']=='split_movej'
        if (audited.get('passed') is not True or len(planned)!=(2 if split else 1) or planned[-1]!=target
                or (split and not allow_split_entry) or audited['entry_strategy'] not in ('split_movej','direct_movej')):
            raise RobotError('进场检查结果与本次授权或原首点不一致，未发送')
        if split:client.validate_joints(planned[0],limits)
        summary.update(entry_strategy=audited['entry_strategy'],entry_waypoints_joint_deg=planned,
            entry_audit=audited);client.last_entry_audit=audited
        if notice:notice(dict(audited,status='passed'))
        timed('source_hash_after_edge_audit',bundle.verify)
        if sha(profile_path)!=profile_digest or timed('final_tool_profile_validation',lambda:validate_profile(client,profile_path))!=profile:
            raise RobotError('首点定位检查期间工具或力控配置变化，未发送')
        # Bind only the currently selected program's configured restriction model.
        from .force_stream import bound_restriction_model
        checker=timed('restriction_model_binding',lambda:bound_restriction_model(program,program_path))
        client._feedback_restriction_model=checker
        if checker is not None:checker.check_state(current)
        speeds,accelerations=timed('controller_joint_dynamics',client.keypoint_dynamics);scale=speed_percent/100
        from . import rxr75_singularity as singular
        legs=[]
        for anchor,goal in zip([current,*planned],planned):
            durations=[]
            for a,b,v,acc in zip(anchor,goal,speeds,accelerations):
                d=abs(a-b);v*=scale;acc*=scale
                if v<=0 or acc<=0:raise RobotError('控制器关节速度/加速度参数无效')
                durations.append(2*math.sqrt(d/acc) if d<=v*v/acc else d/v+v/acc)
            legs.append((anchor,goal,max(client.config.point_timeout_s,2.5*max(durations)+10)))
        summary['timeout_s']=sum(leg[2] for leg in legs)
        joint_tolerance=min(.05,client.config.target_tolerance_deg)
        already=False
        stopped();write(report_path,summary)
        with (folder/'feedback.jsonl').open('x',encoding='utf-8') as feedback_log:
            for index,(anchor,goal,timeout) in enumerate(legs,1):
                suffix='' if index==1 else f'_leg_{index}'
                if index>1 and timed('final_tool_profile_validation'+suffix,lambda:validate_profile(client,profile_path))!=profile:
                    raise RobotError('分步进场期间工具或力控配置变化；未发送下一步')
                timed('final_source_hash_check'+suffix,bundle.verify)
                if sha(profile_path)!=profile_digest:
                    raise RobotError('首点定位派发前轨迹或力控配置变化；未发送本步')
                latest=timed('fresh_controller_feedback'+suffix,lambda:client.verified_feedback()['state'])
                latest_joint=vector(latest['joint'],7,'定位前复核关节')
                if max(abs(a-b) for a,b in zip(anchor,latest_joint))>(.15 if index==1 else joint_tolerance):
                    raise RobotError('进场检查期间实际关节发生变化，请停稳后重新定位；未发送本步')
                if split:
                    elbow,shoulder=singular.check_edge(np.asarray(latest_joint),np.asarray(goal))
                    summary.setdefault('live_entry_leg_clearances_deg',[]).append(dict(elbow_deg=elbow,shoulder_deg=shoulder))
                at_goal=max(abs(a-b) for a,b in zip(latest_joint,goal))<=joint_tolerance
                if not split:already=at_goal
                label=f'分步进场 {index}/{len(legs)}' if split else '首点定位'
                if not at_goal:
                    with client.lock:
                        stopped()
                        active=timed('final_controller_idle_check'+suffix,client.require().rm_get_arm_current_trajectory)
                        check(active.get('return_code'),'首点定位前控制器规划状态')
                        if active.get('trajectory_type')!=0:raise RobotError('控制器存在其他运动，未发送本步')
                        stopped()
                        summary['dispatch_attempted']=True
                        if 'preparation_before_move_s' not in summary:
                            summary['preparation_before_move_s']=round(time.monotonic()-preparation_started,6)
                        check(timed('movej_ack'+suffix,lambda:client.require().rm_movej(goal,speed_percent,0,0,0)),
                            label+' MoveJ')
                        summary['motion_commands_sent']+=1
                started=time.monotonic();deadline=started+timeout;stable=0;last_emit=-1.
                last_progress=started;progress_q=latest_joint
                while True:
                    stopped();state=client.healthy_powered();now=time.monotonic()
                    q=vector(state['joint'],7,'首点定位实际关节')
                    if checker is not None:checker.check_state(q)
                    if split:singular.check_edge(np.asarray(q),np.asarray(q))
                    error=max(abs(a-b) for a,b in zip(q,goal))
                    with client.lock:active=client.require().rm_get_arm_current_trajectory()
                    check(active.get('return_code'),'首点定位到位状态')
                    idle=active.get('trajectory_type')==0
                    tcp_error={}
                    if index==len(legs):
                        position_mm,angle_deg=pose_error(first,state['pose'])
                        tcp_error=dict(tcp_position_error_mm=position_mm,tcp_angle_error_deg=angle_deg)
                    summary['last_feedback']=dict(joint=q,pose=state['pose'],joint_error_deg=error,
                        controller_idle=idle,entry_leg=index,**tcp_error)
                    if now-last_emit>=.1:
                        feedback=dict(state,motion_progress=dict(phase=phase['name']+' · '+label,index=waypoint_index,
                            api_speed_percent=speed_percent,elapsed_s=now-started,maximum_target_error_deg=error,
                            entry_leg=index,entry_leg_count=len(legs),**tcp_error))
                        feedback_log.write(json.dumps(feedback,ensure_ascii=False,allow_nan=False)+'\n');feedback_log.flush()
                        if on_feedback:on_feedback(feedback)
                        last_emit=now
                    stable=stable+1 if error<=joint_tolerance and idle else 0
                    if stable>=3:break
                    if max(abs(a-b) for a,b in zip(q,progress_q))>.05:progress_q=q;last_progress=now
                    elif now-last_progress>5 and error>joint_tolerance:raise RobotError(label+'5秒无运动进展，已请求停止')
                    if now>=deadline:raise RobotError(f'{label}反馈超时，关节差{error:.3f}°，已请求停止')
                    time.sleep(poll_s)
                summary['entry_legs_completed']=index
                stopped();write(report_path,summary)
        summary.update(completed=True,at_contact_start=None,already_at_start=already,
            full_trajectory_started=False,force_control_started=False,
            total_elapsed_s=round(time.monotonic()-preparation_started,6))
        write(report_path,summary);return summary
    except BaseException as error:
        if summary['dispatch_attempted']:
            try:client.stop()
            except Exception as stop_error:summary['stop_errors'].append(str(stop_error))
        summary.update(error=str(error),traceback=traceback.format_exc())
        try:write(report_path,summary)
        except Exception as log_error:summary['log_error']=str(log_error)
        message=str(error)+'；首点定位报告：'+str(report_path)
        if summary['stop_errors']:message+='；软件停止失败：'+'；'.join(summary['stop_errors'])
        raise RobotError(message) from error
    finally:client._feedback_restriction_model=None
