"""Prepared-curve CANFD stream. All movement requires the explicit normal run."""
import bisect
import json
import queue
from pathlib import Path
import socket
import threading
import time
import uuid
import numpy as np
from .client import RobotError,check,program_for_execution
from .canfd_native import NativeRunner
from .canfd_feedback import UDPFeedback

MODE='canfd_stream'
START_TOLERANCE_DEG=.010001


def tracking_observation(samples,sent,state,period,now):
    reference=samples[min(sent-1,len(samples)-1)].astype(float).tolist()
    actual=[float(x) for x in state['joint']]
    errors=[a-b for a,b in zip(reference,actual)]
    joint=max(range(7),key=lambda k:abs(errors[k]))
    return dict(sent_samples=sent,reference_time_s=(min(sent,len(samples))-1)*period,
        worst_joint=joint+1,maximum_error_deg=abs(errors[joint]),
        reference_deg=reference,actual_deg=actual,reference_minus_feedback_deg=errors,
        feedback_age_ms=max(0.,now-state['_feedback_monotonic'])*1000,
        observation_monotonic_s=now,exact_native_fault_packet=False)


def tracking_failure_text(error,summary):
    text=str(error)
    if '跟踪偏差' not in text:return text
    row=summary.get('last_tracking_observation')
    if row:
        j=row['worst_joint']-1
        text+=(f"；最后观测 J{j+1}：指令{row['reference_deg'][j]:.3f}°，"
            f"反馈{row['actual_deg'][j]:.3f}°，偏差{row['maximum_error_deg']:.3f}°，"
            f"参考时间{row['reference_time_s']:.3f}s，反馈年龄{row['feedback_age_ms']:.1f}ms"
            '（非原生触发瞬间数据）')
    if summary['frequency_hz'] in (10,50):
        text+=f"；当前{summary['frequency_hz']}Hz低跟随，可能存在跟随延迟；可选200Hz高跟随验证"
    return text


def validate(program,arm):
    if (program.get('schema')!='cleanbot.editor_joint_program.v1' or
        program.get('execution_profile')!='editor_checked_movej_stop.v1'):
        raise RobotError('CANFD连续只接受⑥已检查的关节程序')
    for name in ('rm_movej_canfd','rm_get_realtime_push','rm_set_realtime_push'):
        if not callable(getattr(arm,name,None)):raise RobotError('CANFD需要官方SDK接口 '+name)


def samples_for(plan,cancel):
    from .continuous_joint_plan import sample_chunks
    samples=np.ascontiguousarray(np.concatenate(list(sample_chunks(plan,cancel))),dtype=np.float32)
    if len(samples)!=plan['sample_count'] or not np.isfinite(samples).all():
        raise RobotError('CANFD样本数量/数值无效')
    # No millidegree rounding here: send the planned floating curve through the
    # official float32 C ABI. Verify only float conversion, never unwrap targets.
    for knot in plan['knots']:
        if max(abs(float(a)-b) for a,b in zip(samples[knot['tick']],knot['joint_deg']))>2e-5:
            raise RobotError('CANFD样本未保留原关节目标')
    return samples


def execute(client,program,checked,program_path,cancelled,on_point,mark_started,
            *,runner_factory=NativeRunner,feedback_factory=UDPFeedback,validated_bundle=None,visual_servo=None):
    from .continuous_execution_plan import prepare
    from .program_snapshot import ValidatedEditorBundle
    validate(program,client.require());cfg=client.config
    observer=None
    if visual_servo is not None:
        from .canfd_observe import CanfdObserver,observe_options
        visual_servo=observe_options(cfg.execution_mode,visual_servo)
    phase_index=checked.get('phase_index')
    motion_program=program_for_execution(program,phase_index)
    phase_scope={} if phase_index is None else {'phase_index':phase_index}
    from .canfd_profile import profile, transport_profile
    from .canfd_transport import high_follow_sample_plan
    reference=profile(cfg.canfd_frequency_hz)
    timing=transport_profile(cfg);period=timing['period_s']
    jerk_limit=(None if cfg.canfd_interpolate_points and not cfg.canfd_plan_jerk_enabled else cfg.plan_jerk_deg_s3)
    runner=runner_factory();feedback=feedback_factory(client);monitor=None;publisher=None
    end_monitor=threading.Event();ready=threading.Event();failures=[]
    fresh_feedback=threading.Condition();telemetry=queue.Queue(maxsize=1)
    summary={'mode':MODE,'sample_period_s':period,'frequency_hz':timing['frequency_hz'],'follow':timing['follow'],
        'reference_frequency_hz':reference['frequency_hz'],'reference_period_s':reference['period_s'],
        'interpolate_points':cfg.canfd_interpolate_points,
        'trajectory_jerk_limit_enabled':jerk_limit is not None,
        'sample_startup_geometry':cfg.canfd_sample_startup_geometry,
        'trajectory_mode':0,'radio':0,'blend_r':None,'original_targets_preserved':True,
        'all_original_targets_sent':False,'all_intermediate_arrivals_individually_verified':False,
        'feedback_verified_endpoints':0,'completed':False,'sent_samples':0,
        'whole_program_preloaded':False,'controller_file_upload_used':False,
        'hard_realtime_guaranteed':False,'physical_tracking_validated':False,'stage_timings_s':{}}
    client.last_connected_summary=summary
    plan=None;dispatch=False;primary=None;latest=[None];run_origin=[None]
    def timed(label,operation):
        started=time.monotonic()
        try:return operation()
        finally:summary['stage_timings_s'][label]=round(time.monotonic()-started,6)
    def stopped():
        if cancelled():raise RobotError('CANFD收到停止；不续发、不自动重发')
    def emit(state,stage,**detail):
        callback=getattr(client,'motion_feedback',None)
        if callback:
            k=plan['knots'][-1] if plan else {'phase':motion_program['phases'][0]['name'],'index':0}
            callback(dict(state,motion_progress={'phase':k['phase'],'index':k['index'],
                'execution_mode':MODE,'stage':stage,'api_speed_percent':cfg.speed_percent,
                'elapsed_s':(time.monotonic()-run_origin[0]) if run_origin[0] else 0,
                'maximum_target_error_deg':0,'sample_period_s':period,
                'frequency_hz':timing['frequency_hz'],'follow':timing['follow'],
                'command_acceptance_is_not_arrival':True,
                'reference_frequency_hz':reference['frequency_hz'],
                'controller_joint_max_speed_acc':client._keypoint_dynamics,**detail}))
    try:
        if hasattr(runner,'configure_frequency'):runner.configure_frequency(timing['frequency_hz'])
        elif timing['frequency_hz']!=200:raise RobotError('当前发送内核不支持切换CANFD频率')
        stopped();runner.bind_sdk(client.require()) # Check ABI before configuration or motion.
        bundle=validated_bundle if validated_bundle is not None else ValidatedEditorBundle.load(program_path,cancel=cancelled)
        if not isinstance(bundle,ValidatedEditorBundle):raise RobotError('CANFD缺少本次有效程序快照')
        bundle.verify(program=program,path=program_path,digest=cfg.approved_program_sha256)
        if hasattr(runner,'prepare_realtime'):
            summary['realtime_setup']=runner.prepare_realtime()
        initial=client.verified_feedback()['state'];emit(initial,'planning_continuous_curve')
        velocity,acceleration=client._keypoint_dynamics
        plan=timed('time_planning_and_entry_audit',lambda:prepare(program,program_path,velocity,acceleration,speed_percent=cfg.speed_percent,
            jerk_deg_s3=jerk_limit,entry_jerk_deg_s3=cfg.plan_jerk_deg_s3,entry_joint_deg=initial['joint'],cancel=cancelled,
            sample_period_s=reference['period_s'],
            interpolate_points=cfg.canfd_interpolate_points,
            sample_startup_geometry=cfg.canfd_sample_startup_geometry,
            validated_bundle=bundle,
            progress=lambda d:emit(initial,d['stage'],checked_edge=d['edge'],
                curve_edges=d['edges'],checked_curve_samples=d['checked_curve_samples'],
                reused_curve_edges=d.get('reused_edges',0),persistent_cached_edges=d.get('persistent_cached_edges',0),
                newly_checked_curve_edges=d.get('newly_checked_curve_edges',0),cache_error=d.get('cache_error')),**phase_scope))
        if plan.get('period_s')!=reference['period_s']:
            raise RobotError('CANFD规划周期与设置不一致；未下发运动')
        if reference['period_s']!=period:
            plan=high_follow_sample_plan(plan)
        if plan.get('period_s')!=period:
            raise RobotError('CANFD样本周期与发送周期不一致；未下发运动')
        plan.update(reference_frequency_hz=reference['frequency_hz'],transport_frequency_hz=timing['frequency_hz'])
        if (plan.get('curve_geometry_checked') is not False or
            plan.get('curve_audit',{}).get('internal_geometry_checked') is not False):
            raise RobotError('CANFD内部插值检查状态标记不一致；未下发')
        entry_audit=plan.get('entry_curve_audit') or {}
        if entry_audit.get('passed') is not True:
            raise RobotError('CANFD未取得实际姿态→首点进场检查结果；未下发')
        if cfg.canfd_sample_startup_geometry:
            entry_ok=entry_audit.get('sampled_geometry_checked') is True
        else:
            entry_ok=(entry_audit.get('sampled_geometry_checked') is False
                and entry_audit.get('status')=='endpoints_only_operator_disabled' and entry_audit.get('checked_endpoints')==2)
        if not entry_ok:raise RobotError('CANFD进场检查范围和本次选择不一致；未下发')
        direct_audit=plan.get('direct_path_audit')
        if plan.get('interpolate_points') is not cfg.canfd_interpolate_points:
            raise RobotError('CANFD规划与所选点间插值设置不一致；未下发')
        if not cfg.canfd_interpolate_points:
            if (plan.get('direct_dynamics') or {}).get('passed') is not True:
                raise RobotError('CANFD原始点直发未通过命令间动态约束；未下发')
            direct_audit=direct_audit or {}
            if cfg.canfd_sample_startup_geometry:
                direct_ok=direct_audit.get('passed') is True and direct_audit.get('sampled_geometry_checked') is True
            else:
                direct_ok=(direct_audit.get('passed') is False and direct_audit.get('sampled_geometry_checked') is False
                    and direct_audit.get('status')=='operator_disabled')
            if not direct_ok:raise RobotError('CANFD原始点直发路径检查范围和本次选择不一致；未下发')
        if client._feedback_restriction_model is not None:
            if plan.get('restrictions_configured') is not True:
                raise RobotError('CANFD最终曲线未绑定已启用限制点；未下发')
            direct_checked=(direct_audit or {}).get('passed') is True
            client.last_restriction_audit=dict(status=('direct_joint_chords_checked' if direct_checked else
                'runtime_feedback_only_internal_curve_not_scanned'),
                passed=direct_checked,checked=direct_checked,internal_curve_checked=False,
                runtime_feedback_monitor_enabled=True,entry_curve_audit=plan['entry_curve_audit'],
                source_program_sha256=plan['source_program_sha256'],physical_motion_sent=False)
        samples=timed('prepare_samples',lambda:samples_for(plan,cancelled));stopped()
        from .canfd_tcp_speed import summarize
        from .offline_kinematics import Arm
        model=Arm(bundle.path.parent/'models/physical_model.urdf')
        tcp_speed=timed('prepare_tcp_speed_preview',lambda:summarize(plan,
            model,bundle.program['tool_tcp_mm_deg'],
            cancelled,samples=samples))
        plan['planned_tcp_speed']=tcp_speed
        summary['planned_tcp_speed']=tcp_speed
        preview=dict(planned_tcp_speed=tcp_speed,source_program_sha256=bundle.digest,
            reference_frequency_hz=reference['frequency_hz'],plan_jerk_deg_s3=jerk_limit,**phase_scope)
        stopped()
        folder=Path(program_path).parent/'canfd_runs'/(time.strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8])
        folder.mkdir(parents=True,exist_ok=False)
        (folder/'continuous_joint_plan.json').write_text(json.dumps(plan,ensure_ascii=False,allow_nan=False),encoding='utf-8')
        summary.update(plan_summary=plan['summary'],curve_audit=plan['curve_audit'],
            curve_geometry_checked=False,entry_curve_audit=plan['entry_curve_audit'],
            computation_policy=plan['computation_policy'],
            plan_path=str(folder/'continuous_joint_plan.json'),
            first_sample_joint_deg=plan['knots'][0]['joint_deg'],
            first_sample_source='fresh_independently_compared_actual_feedback',
            selected_speed_applied_in_time_plan_once=True)
        if direct_audit:
            summary.update(direct_path_audit=direct_audit,direct_dynamics=plan['direct_dynamics'],
                           selected_speed_applied_in_time_plan_once=False,
                           selected_speed_applied_as_direct_command_limits=True)
        if visual_servo is not None:
            stopped()
            observer=timed('prepare_visual_observation',lambda:CanfdObserver(
                visual_servo,bundle,model,samples,cancelled,folder))
            summary['visual_servo']=observer.report
            summary.update(program_sha256=bundle.digest,phase_index=phase_index)
            if len(plan['knots']) > 1 and plan['knots'][0]['phase']=='actual_entry':
                observer.inspection_entry_end = plan['knots'][1]['tick']
            stopped()
            timed('open_visual_depth',observer.open)
            stopped()
        timed('final_file_validation',lambda:bundle.verify(digest=plan['source_program_sha256']))
        if hasattr(runner,'activate_timing'):
            timed('activate_temporary_cpu_latency_request',runner.activate_timing)
            summary['temporary_cpu_idle_latency_us']=0
        timed('configure_udp_feedback',feedback.open)
        if hasattr(runner,'attach_feedback'):
            runner.attach_feedback(feedback,samples,cfg.target_tolerance_deg)
            summary['feedback_watchdog_source']='native_udp_receiver'
        native_feedback=bool(getattr(runner,'native_feedback_active',False))
        summary['feedback_timestamp_probe_attempts']=getattr(feedback,'timestamp_probe_attempts',None)
        emit(initial,'waiting_stream_feedback',tcp_speed_preview=preview)
        final=samples[-1];stable=0;last_emit=0.;tracking_bad_since=None;active_seen=False
        knot_times=[k['time_s'] for k in plan['knots']]
        def publish():
            try:
                while not end_monitor.is_set():
                    try:message=telemetry.get(timeout=.02)
                    except queue.Empty:continue
                    state,detail=message
                    if observer is not None:observer.publish(detail)
                    emit(state,detail.pop('stage'),**detail)
            except BaseException as error:
                failures.append(error);runner.cancel();ready.set()
                with fresh_feedback:fresh_feedback.notify_all()
        def publish_latest(state,detail):
            # Disk flushes and Qt logging must never block the feedback reader.
            # Visualization uses the latest state; no unbounded backlog grows.
            try:telemetry.put_nowait((state,detail))
            except queue.Full:
                try:telemetry.get_nowait()
                except queue.Empty:pass
                try:telemetry.put_nowait((state,detail))
                except queue.Full:pass
        def watch():
            nonlocal stable,last_emit,tracking_bad_since,active_seen
            first_sent_at=None
            try:
                while not end_monitor.is_set():
                    if cancelled():runner.cancel();return
                    try:state=runner.read_feedback() if native_feedback else feedback.read()
                    except socket.timeout:continue
                    if state is None:continue
                    now=time.monotonic()
                    stats=runner.stats();sent=stats['sent_samples']
                    status=state.get('arm_current_status')
                    if not native_feedback and run_origin[0] is not None:
                        # Native feedback rejects stop itself using the first
                        # scheduled send as origin. With the Python receiver,
                        # start the grace only once the sender accepts a sample.
                        if sent and first_sent_at is None:first_sent_at=now
                        if status=='move_through_joint':active_seen=True
                        if status in ('stop','slow_stop') and (
                                active_seen or (first_sent_at is not None and now-first_sent_at>.1)):
                            raise RobotError('CANFD运行反馈停止：'+status)
                    # Final target is held at the selected rate until distinct fresh UDP
                    # packets confirm it; callbacks never certify middle knots.
                    target_error=float(max(abs(a-b) for a,b in zip(state['joint'],final)))
                    stable=stable+1 if (status not in ('stop','slow_stop') and
                        sent>=len(samples) and target_error<=cfg.target_tolerance_deg
                        and max(abs(x) for x in state['joint_speed_deg_s'])<=.5) else 0
                    if sent:
                        observation=tracking_observation(samples,sent,state,period,now)
                        summary['last_tracking_observation']=observation
                        tracking_error=observation['maximum_error_deg']
                        tracking_bad_since=(tracking_bad_since or now) if tracking_error>5 else None
                        if tracking_bad_since is not None and now-tracking_bad_since>.25:
                            raise RobotError(f'CANFD持续跟踪偏差超过5°/250ms：{tracking_error:.3f}°')
                        checker=client._feedback_restriction_model
                        if checker is not None and now-last_emit>=.05:checker.check_state(state['joint'])
                    runner.feedback(int(state['_feedback_monotonic']*1e9),stable>=3)
                    if observer is not None:observer.push(state,sent)
                    with fresh_feedback:
                        latest[0]=state;fresh_feedback.notify_all()
                    ready.set()
                    if now-last_emit>=.05:
                        elapsed=max(0,(sent-1)*period)
                        ki=max(0,bisect.bisect_right(knot_times,elapsed)-1)
                        knot=plan['knots'][ki]
                        publish_latest(state,dict(stage=('confirming_endpoint' if sent>=len(samples) else
                            'streaming' if run_origin[0] is not None else 'waiting_stream_feedback'),
                            **stats,planned_sample_count=len(samples),planned_duration_s=plan['duration_s'],
                            original_target_one_based=max(0,ki),phase=knot['phase'],index=knot['index'],
                            final_target_error_deg=target_error,feedback_source='controller_udp'))
                        last_emit=now
            except BaseException as error:
                failures.append(RobotError(tracking_failure_text(error,summary)));runner.cancel();ready.set()
                with fresh_feedback:fresh_feedback.notify_all()
        publisher=threading.Thread(target=publish,name='canfd-visualization',daemon=True);publisher.start()
        monitor=threading.Thread(target=watch,name='canfd-feedback',daemon=True);monitor.start()
        deadline=time.monotonic()+2
        while not ready.wait(.02):
            stopped()
            if time.monotonic()>deadline:raise RobotError('2s内未收到有效UDP反馈；未透传')
        if failures:raise RobotError('CANFD反馈准备失败：'+str(failures[0]))
        stopped()
        if observer is not None:
            observer.start_observing()
            timed('prestart_visual_observation',lambda:observer.wait_ready(lambda:cancelled() or bool(failures)))
            stopped()
        # Hold the same SDK lock across native execution: no TCP getters or
        # other commands may interrupt the timed sender. stop() cancels native
        # BEFORE waiting for this lock, so software stop is not deadlocked.
        with client.lock:
            current=timed('final_verified_tcp_feedback',lambda:client.verified_feedback()['state'])
            error=max(abs(a-b) for a,b in zip(current['joint'],samples[0]))
            if error>START_TOLERANCE_DEG:raise RobotError(f'CANFD首样本与实际反馈不一致：{error:.6f}°；未透传')
            active=timed('final_trajectory_status',lambda:client.require().rm_get_arm_current_trajectory());check(active.get('return_code'),'CANFD启动前轨迹状态')
            if active.get('trajectory_type')!=0:raise RobotError('CANFD启动前有其他运动；未透传')
            # A once-set ready flag is insufficient: startup validation/getters
            # may have left its packet stale. Require a NEW packet after the
            # final TCP query, preserving its kernel timestamp and start pose.
            barrier=time.monotonic();deadline=barrier+2
            with fresh_feedback:
                while True:
                    stopped()
                    if failures:raise RobotError('CANFD启动反馈失败：'+str(failures[0]))
                    row=latest[0];now=time.monotonic()
                    if row and row['_feedback_monotonic']>=barrier and now-row['_feedback_monotonic']<=.02:
                        start_error=max(abs(a-b) for a,b in zip(row['joint'],samples[0]))
                        if start_error>START_TOLERANCE_DEG:
                            raise RobotError(f'CANFD启动UDP首样本与实际反馈不一致：{start_error:.6f}°；未透传')
                        summary['startup_feedback_age_ms']=round((now-row['_feedback_monotonic'])*1000,6)
                        summary['stage_timings_s']['wait_fresh_udp_after_tcp']=round(now-barrier,6)
                        break
                    if now>=deadline:raise RobotError('CANFD启动前2s未获得新鲜UDP反馈；未透传')
                    fresh_feedback.wait(.01)
            if observer is not None and not observer.ready():
                raise RobotError('普通轨迹视觉观测启动时缺少新鲜深度与关节反馈，未透传')
            stopped();client._canfd_native=runner
            # Latch a stop racing with runner registration.
            if cancelled():runner.cancel();stopped()
            mark_started();dispatch=True;run_origin[0]=time.monotonic()
            code=runner.run(samples,cfg.point_timeout_s)
            if code==0:
                # Native receiver verifies the final fresh packet independently
                # of Python UI scheduling. Do not require the GUI to observe
                # the same three consecutive packets a second time.
                if native_feedback:
                    final_state=runner.read_feedback(force=True)
                    if final_state:latest[0]=final_state
                    stable=3 if runner.stats()['native_endpoint_verified'] else 0
                end_monitor.set();monitor.join(timeout=.2)
                publisher.join(timeout=1)
                if monitor.is_alive():raise RobotError('CANFD末点反馈线程未结束')
                if publisher.is_alive():raise RobotError('CANFD界面日志线程未结束')
                if failures:raise RobotError('CANFD末点反馈异常：'+str(failures[0]))
                # All references sent and final UDP position/speed confirmed.
                # Explicitly exit passthrough only after the native loop ended;
                # no CANFD command can race behind this final controlled stop.
                check(client.require().rm_set_arm_stop(),'CANFD末点停稳后结束透传')
                summary['endpoint_controlled_stop_sent']=True
        summary.update(runner.stats(),native_return_code=code)
        if failures:raise RobotError('CANFD反馈异常：'+str(failures[0]))
        reasons={1:'收到取消',2:'发送超出绝对时限',3:'发送间隔异常（禁止追赶补发）',
            4:'SDK发送失败',5:'有效UDP反馈超过100ms未更新',6:'末点反馈确认超时',7:'原生参数无效',
            8:'实时调度申请失败（未发送）',9:'已验证的CPU3不可用或绑定失败（未发送）',
            10:'原生UDP报警/跟踪状态异常'}
        if code:raise RobotError('CANFD停止：'+reasons.get(code,str(code))+'；'+str(summary))
        stopped()
        if not latest[0] or stable<3:raise RobotError('CANFD缺少末点实际反馈；不标记完成')
        summary.update(completed=True,all_original_targets_sent=True,feedback_verified_endpoints=1)
        if on_point:on_point(plan['knots'][-1]['phase'],plan['knots'][-1]['index'],latest[0])
        return summary
    except BaseException as error:
        primary=error;summary['failure_reason']=str(error);runner.cancel()
        if dispatch:
            try:client.stop()
            except Exception as stop_error:
                summary['stop_error']=str(stop_error)
                raise RobotError(str(error)+'；软件停止失败：'+str(stop_error)) from error
        raise
    finally:
        end_monitor.set();runner.cancel()
        if monitor:monitor.join(timeout=1)
        if publisher:publisher.join(timeout=1)
        if hasattr(runner,'stop_feedback'):runner.stop_feedback()
        if hasattr(runner,'release_timing'):runner.release_timing()
        summary.update(runner.stats());client._canfd_native=None
        try:feedback.close()
        except Exception as error:
            summary['udp_restore_error']=str(error)
            if primary is None:raise
        finally:
            if monitor is None or not monitor.is_alive():runner.close()
            if observer is not None:
                try:observer.close()
                except Exception as error:
                    summary['visual_cleanup_error']=str(error)
                    if primary is None:raise
                if 'visual_cleanup_error' not in summary:
                    observer.finish_inspection(folder,summary)
            if plan is not None and 'folder' in locals():
                try:(folder/'execution_summary.json').write_text(json.dumps(summary,ensure_ascii=False,allow_nan=False),encoding='utf-8')
                except Exception as error:
                    if primary is None:raise
                    summary['summary_write_error']=str(error)
