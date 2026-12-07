"""API2 connected MoveJ with explicit configurable blend.

All joint commands are retained. Nonzero r permits controller corner cutting;
it does not preserve exact intermediate passage or certify the blended path.
First/batch-final commands remain r=0 and feedback-verified.
"""
import math
import time
from .client import RobotError,check

MODE='connected_exact'
# Bound each queue submission independently of the source phase length. This
# is a host batching choice, NOT a claim about the controller's rated capacity.
BATCH_TARGETS=64


def validate(program,arm):
    if (program.get('schema')!='cleanbot.editor_joint_program.v1' or
            program.get('execution_profile')!='editor_checked_movej_stop.v1'):
        raise RobotError('连续连接只接受⑥完整检查的关节包；旧预览/回起点/45点旧格式请用逐点模式')
    for method in ('rm_movej','rm_get_arm_current_trajectory','rm_set_arm_delete_trajectory'):
        if not callable(getattr(arm,method,None)):
            raise RobotError('连续连接需要官方SDK接口 '+method+'；不能忽略队列清理或空闲反馈')


def edge_duration_estimate(client,first,last):
    """Unblended trapezoidal estimate; NOT measured vendor motion duration."""
    speeds,accelerations=client._keypoint_dynamics;scale=client.config.speed_percent/100
    durations=[]
    for a,b,v,acc in zip(first,last,speeds,accelerations):
        d=abs(b-a);v*=scale;acc*=scale
        durations.append(2*math.sqrt(d/acc) if d<=v*v/acc else d/v+v/acc)
    return max(durations)


def plan_batches(client,targets):
    """Prepare all batch boundaries before motion. No I/O, delay or target edits.

    Start after the separately verified first target. Positive window is an
    estimated duration goal, with at least two targets where available and a
    hard host limit of 64; it is not a live rolling controller buffer.
    """
    result=[];first=1;window=client.config.lookahead_s
    while first<len(targets):
        end=first;estimate=0.;previous=targets[first-1]
        while end<len(targets) and end-first<BATCH_TARGETS:
            estimate+=edge_duration_estimate(client,previous,targets[end]);previous=targets[end];end+=1
            if window>0 and estimate>=window and end-first>=2:break
        reason=('phase_end' if end==len(targets) else
            'target_limit_64' if end-first==BATCH_TARGETS else 'estimated_window_reached')
        result.append({'first_index':first,'end_index_exclusive':end,
            'estimated_motion_s':estimate,'boundary_reason':reason})
        first=end
    return result


def phase_timeout(client,first,targets):
    total=0.;previous=first
    for target in targets:
        total+=edge_duration_estimate(client,previous,target);previous=target
    # Conservative timeout only, not a speed/acceleration or jerk certification.
    return max(client.config.point_timeout_s,2.5*total+10+len(targets)*client.config.poll_s)


def execute(client,program,checked,cancelled,on_point,mark_started):
    validate(program,client.require());cfg=client.config
    previous=list(checked['start_joint_deg']);client.last_connected_summary=None
    summary={'mode':MODE,'blend_r':cfg.blend_percent,'blend_unit':'percent_coefficient',
        'intermediate_corner_cutting_requested':cfg.blend_percent>0,
        'blended_path_geometry_verified':False,
        'all_original_targets_sent':False,
        'all_intermediate_arrivals_individually_verified':False,'sent_targets':0,
        'feedback_verified_endpoints':0,'phases_completed':0,
        'batch_target_limit':BATCH_TARGETS,'batches_completed':0,
        'lookahead_requested_s':cfg.lookahead_s,'lookahead_kind':'host_estimated_batch_duration',
        'controller_lookahead_time_configured':False,'rolling_queue_refill':False,
        'blend_commands_accepted_by_r_percent':{},
        'limitations':('Nonzero r permits corner cutting; original edge audits do not verify the blended path. '
            if cfg.blend_percent else 'No corner cutting requested. ')+'Real tracking accuracy, queue capacity and '
            'no-stop passage are not certified. Only first/batch-final poses are independently '
            'feedback-verified. Never label command acceptance as arrival.'}
    client.last_connected_summary=summary

    def stopped():
        if cancelled():raise RobotError('连续连接收到停止；不再下发或自动续发')

    def trajectory():
        with client.lock:result=client.require().rm_get_arm_current_trajectory()
        check(result.get('return_code'),'connected trajectory state')
        value=result.get('trajectory_type')
        if type(value) is not int or value<0:raise RobotError('连续连接规划状态无效；不能当作已空闲')
        return value

    def error(q,target):return max(abs(a-b) for a,b in zip(q,target))

    def feedback(state,phase,index,target,start,timeout,stage,accepted,**details):
        callback=getattr(client,'motion_feedback',None)
        if callback:
            callback(dict(state,motion_progress={'phase':phase,'index':index,
                'api_speed_percent':cfg.speed_percent,'elapsed_s':round(time.monotonic()-start,3),
                'timeout_s':round(timeout,3),'target_joint_deg':target,
                'maximum_target_error_deg':error(state['joint'],target),
                'controller_joint_max_speed_acc':client._keypoint_dynamics,
                'execution_mode':MODE,'blend_r':cfg.blend_percent,
                'last_command_blend_r':summary.get('last_command_blend_r'),
                'blend_unit':'percent_coefficient','stage':stage,
                'lookahead_requested_s':cfg.lookahead_s,
                'batch_estimated_motion_s':summary.get('batch_estimated_motion_s'),
                'batch_boundary_reason':summary.get('batch_boundary_reason'),
                'commands_accepted':accepted,'command_acceptance_is_not_arrival':True,
                'batch_first_point_one_based':summary.get('batch_first_point_one_based'),
                'batch_last_point_one_based':summary.get('batch_last_point_one_based'),**details}))

    def send(q,connect,phase,index):
        stopped()
        blend=cfg.blend_percent if connect else 0
        with client.lock:
            stopped()
            # Set BEFORE the call: a timeout is an unknown dispatch outcome.
            client._connection_queue_pending=True;mark_started()
            summary.update(current_phase=phase,current_index_zero_based=index,attempted_connect=connect,
                last_command_blend_r=blend)
            check(client.require().rm_movej(q,cfg.speed_percent,blend,connect,0),
                f'connected movej 阶段={phase} 点={index+1} r={blend}% connect={connect}')
        summary['sent_targets']+=1
        counts=summary['blend_commands_accepted_by_r_percent'];counts[str(blend)]=counts.get(str(blend),0)+1

    def wait_end(phase,index,target,start,timeout,before,accepted,nontrivial):
        stable=0;active_seen=False;movement_seen=False;progress_q=list(before['joint'])
        last_progress=time.monotonic()
        while True:
            stopped();state=client.healthy_powered();kind=trajectory()
            active_seen|=kind!=0
            if error(state['joint'],before['joint'])>cfg.target_tolerance_deg:movement_seen=True
            now=time.monotonic();distance=error(state['joint'],target)
            if error(state['joint'],progress_q)>.05:
                last_progress=now;progress_q=list(state['joint'])
            candidates=next(p['waypoints_deg'] for p in program['phases'] if p['name']==phase)
            nearest=min(range(len(candidates)),key=lambda i:error(state['joint'],candidates[i]))
            distance_to_nearest=error(state['joint'],candidates[nearest])
            feedback(state,phase,index,target,start,timeout,'executing',accepted,
                controller_trajectory_type=kind,last_progress_age_s=round(now-last_progress,3),
                nearest_original_point_one_based=nearest+1,
                nearest_original_joint_error_deg=distance_to_nearest)
            if now-last_progress>5 and (distance>cfg.target_tolerance_deg or kind!=0):
                raise RobotError('连续连接超过5s未观察到关节进展；停止并清空待执行轨迹。'
                    f'阶段={phase}；本批={summary.get("batch_first_point_one_based")}～'
                    f'{summary.get("batch_last_point_one_based")}；已接受{accepted}条；'
                    f'规划类型={kind}；最近原目标≈第{nearest+1}点（关节差{distance_to_nearest:.4f}°）；'
                    f'本批末点关节差={distance:.4f}°；实际={state["joint"]}；目标={target}；'
                    '指令接收不等于执行完成；需检查队列处理、控制器规划及外部控制，不自动重发')
            # Idle plus target feedback, never just the final command ACK. For
            # a loop returning to its initial pose, demand observed activity.
            eligible=(not nontrivial or active_seen or movement_seen)
            stable=stable+1 if kind==0 and distance<=cfg.target_tolerance_deg and eligible else 0
            if stable>=3:
                with client.lock:
                    stopped();client._connection_queue_pending=False
                summary['feedback_verified_endpoints']+=1
                if on_point:on_point(phase,index,state)
                return state
            if now-start>=timeout:
                raise RobotError('连续连接结束验证超时：'+phase+f' 点{index+1}；关节差={distance:.6f}°，'
                    f'规划类型={kind}，观测活动={active_seen or movement_seen}；不将接收成功冒充到位')
            time.sleep(cfg.poll_s)

    # Only reached on an explicit, preflighted execution request. Remove stale
    # queued commands while idle; never clear alarms, set power or change mode.
    stopped()
    with client.lock:
        stopped();check(client.require().rm_set_arm_delete_trajectory(),'clear previous connected queue')
    for phase in program['phases']:
        stopped();name=phase['name'];targets=phase['waypoints_deg']
        batches=plan_batches(client,targets);stopped()
        before=client.healthy_powered()
        if error(before['joint'],previous)>cfg.start_tolerance_deg:
            raise RobotError('连续连接起点偏离上一已验证末点；未自动跳过或改写目标')
        # Keep the approach to each phase's first original point unblended and
        # feedback-verified. That is not a move to an old IK seed.
        summary.update(batch_first_point_one_based=1,batch_last_point_one_based=1,
            batch_estimated_motion_s=edge_duration_estimate(client,previous,targets[0]),
            batch_boundary_reason='separate_first_target',prepared_batches_in_phase=len(batches))
        start=time.monotonic();send(targets[0],0,name,0)
        wait_end(name,0,targets[0],start,client.keypoint_timeout(previous,targets[0]),before,1,False)
        previous=list(targets[0])
        if len(targets)>1:
            for plan in batches:
                stopped();first_index=plan['first_index'];end_index=plan['end_index_exclusive']
                batch=targets[first_index:end_index];before=client.healthy_powered()
                if error(before['joint'],previous)>cfg.start_tolerance_deg:
                    raise RobotError('连续连接批次起点偏离上一已验证末点；未续发')
                summary.update(batch_first_point_one_based=first_index+1,batch_last_point_one_based=end_index,
                    batch_estimated_motion_s=plan['estimated_motion_s'],batch_boundary_reason=plan['boundary_reason'])
                start=time.monotonic();timeout=phase_timeout(client,previous,batch);last_feedback=start
                for index in range(first_index,end_index):
                    stopped();connect=0 if index==end_index-1 else 1
                    send(targets[index],connect,name,index)
                    if time.monotonic()-last_feedback>=cfg.poll_s or connect==0:
                        state=client.healthy_powered();stopped()
                        feedback(state,name,end_index-1,targets[end_index-1],start,timeout,'queueing',index+1)
                        last_feedback=time.monotonic()
                nontrivial=any(error(q,before['joint'])>cfg.target_tolerance_deg for q in batch)
                wait_end(name,end_index-1,targets[end_index-1],start,timeout,before,end_index,nontrivial)
                previous=list(targets[end_index-1]);summary['batches_completed']+=1
        summary['phases_completed']+=1
    summary['all_original_targets_sent']=summary['sent_targets']==sum(len(p['waypoints_deg']) for p in program['phases'])
    return summary
