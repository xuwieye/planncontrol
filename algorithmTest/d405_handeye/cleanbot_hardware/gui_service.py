"""GUI-independent state machine; no connection until the operator requests it."""
from dataclasses import replace
import threading
from pathlib import Path

from .client import HardwareConfig, RealManClient, RobotError, load_program, program_for_execution
from .start_return import delta, plan_return, validate_return


class GuiService:
    def __init__(self, config: HardwareConfig, client_factory=RealManClient, start_planner=plan_return):
        self.config = replace(config, allow_motion=False)
        self.client_factory = client_factory
        self.client = None
        self.path = None
        self.digest = None
        self.program = None
        self.execution_phase_index = None
        self._execution_selection_revision = 0
        self.prechecked = False
        self.busy = False
        self.guard = threading.Lock()
        self.run_cancel = threading.Event()
        self.stop_epoch = 0
        self.start_planner = start_planner
        self.start_return = None
        self.force_capture_cancel=threading.Event()
        self.capturing_force=False

    def invalidate(self):
        self.prechecked = False
        self.start_return = None

    def _idle(self):
        if self.busy:
            raise RobotError('正在执行轨迹；只允许读取状态或停止')

    @property
    def execution_selection(self):
        return self.path,self.digest,self.execution_phase_index,self._execution_selection_revision

    def set_execution_phase(self, phase_index):
        with self.guard:
            self._idle()
            program_for_execution(self.program,phase_index)
            if phase_index!=self.execution_phase_index:
                self.execution_phase_index=phase_index
                self._execution_selection_revision+=1
                self.invalidate()

    def _check_execution_selection(self, expected_selection):
        if expected_selection is not None and expected_selection!=self.execution_selection:
            raise RobotError('普通执行范围或文件已改变，请重新确认；未下发运动')

    def _clear_program(self):
        self.path = self.digest = self.program = None
        self.execution_phase_index = None
        self._execution_selection_revision+=1
        self.invalidate()
        self.config=replace(self.config,approved_program_sha256='',allow_motion=False)
        if self.client is not None:
            self.client.config=self.config
            if hasattr(self.client,'last_entry_audit'):self.client.last_entry_audit=None

    def clear_program(self):
        """Revoke a previous import before parsing a new one; no SDK I/O."""
        with self.guard:
            self._idle();self._clear_program()

    def import_program(self, path):
        with self.guard:
            self._idle()
            self._clear_program()
            # Preview, failed-collision and unsigned raw point files are refused
            # before a controller connection is opened or an approval is stored.
            program, digest = load_program(path)
            self.path = Path(path).resolve()
            self.program, self.digest = program, digest
            return {'path': str(self.path), 'sha256': digest,
                    'points': sum(len(p['waypoints_deg']) for p in program['phases']),
                    'phases': [p['name'] for p in program['phases']],
                    'review': program['review'],
                    'scope':program.get('scope','Full reviewed joint program'),
                    'display_name':program.get('display_name','执行已导入轨迹'),
                    'max_speed_percent':program.get('max_speed_percent'),
                    'speed_source':'operator_selected_api_v_1_100',
                    'legacy_speed_field_enforced':False,
                    'air_run_only':program.get('schema')=='cleanbot.hardware_air_run.v1',
                    'start_joint_deg': program['expected_start_joint_deg'],
                    'base_xyyaw_mm_deg': program['base_xyyaw_mm_deg']}

    def configure(self, *, ip, port, speed_percent, base_xyyaw_mm_deg,air_run_confirmed=False):
        with self.guard:
            self._idle()
            if self.client is not None and (ip != self.config.ip or port != self.config.port):
                raise RobotError('更改控制器地址前请先断开连接')
            cfg = replace(self.config, ip=ip, port=port, speed_percent=speed_percent,
                          measured_base_xyyaw_mm_deg=base_xyyaw_mm_deg,
                          air_run_confirmed=air_run_confirmed,
                          approved_program_sha256=self.digest or '', allow_motion=False)
            cfg.validate()
            changed=cfg!=self.config
            self.config = cfg
            if self.client is not None:
                self.client.config = cfg
            if changed:self.invalidate()

    def set_execution_mode(self,mode):
        """Software preference only; no device I/O and no implicit run permission."""
        with self.guard:
            self._idle()
            cfg=replace(self.config,execution_mode=mode,allow_motion=False);cfg.validate()
            self.config=cfg;self.invalidate()
            if self.client is not None:self.client.config=cfg

    def set_blend_percent(self,value):
        """API r preference only. No device call; invalidate prior run approval."""
        with self.guard:
            self._idle()
            cfg=replace(self.config,blend_percent=value,allow_motion=False);cfg.validate()
            if cfg==self.config:return
            self.config=cfg;self.invalidate()
            if self.client is not None:self.client.config=cfg

    def set_canfd_frequency(self,value):
        with self.guard:
            self._idle()
            cfg=replace(self.config,canfd_frequency_hz=value,allow_motion=False);cfg.validate()
            if cfg==self.config:return
            self.config=cfg;self.invalidate()
            if self.client is not None:self.client.config=cfg

    def set_canfd_interpolation(self, enabled):
        with self.guard:
            self._idle()
            cfg=replace(self.config,canfd_interpolate_points=enabled,allow_motion=False);cfg.validate()
            if cfg==self.config:return
            self.config=cfg;self.invalidate()
            if self.client is not None:self.client.config=cfg

    def set_canfd_low_follow(self, enabled):
        with self.guard:
            self._idle()
            cfg=replace(self.config,canfd_low_follow=enabled,allow_motion=False);cfg.validate()
            if cfg==self.config:return
            self.config=cfg;self.invalidate()
            if self.client is not None:self.client.config=cfg

    def set_lookahead_s(self,value):
        """Host batching preference, not a vendor timing or servo setting."""
        with self.guard:
            self._idle()
            cfg=replace(self.config,lookahead_s=value,allow_motion=False);cfg.validate()
            if cfg==self.config:return
            self.config=cfg;self.invalidate()
            if self.client is not None:self.client.config=cfg

    def set_plan_jerk(self,value):
        with self.guard:
            self._idle()
            cfg=replace(self.config,plan_jerk_deg_s3=value,allow_motion=False);cfg.validate()
            self.config=cfg;self.invalidate()
            if self.client is not None:self.client.config=cfg

    def set_canfd_planning_options(self,*,jerk_enabled,sample_startup_geometry):
        with self.guard:
            self._idle()
            cfg=replace(self.config,canfd_plan_jerk_enabled=jerk_enabled,
                canfd_sample_startup_geometry=sample_startup_geometry,allow_motion=False)
            cfg.validate()
            if cfg==self.config:return
            self.config=cfg;self.invalidate()
            if self.client is not None:self.client.config=cfg

    def prepare_time_plan(self,*,jerk_deg_s3=6000.,continuous=False,expected_selection=None):
        """Explicit offline retiming. Optional read-only dynamics getters; no motion."""
        import json,time,uuid
        from .timed_joint_plan import export
        with self.guard:
            self._idle();self._check_execution_selection(expected_selection)
            program,digest=self._fresh();path=Path(self.path)
            phase_index=self.execution_phase_index
            scope={} if phase_index is None else {'phase_index':phase_index}
            cfg=self.config;speed=cfg.speed_percent;client=self.client;epoch=self.stop_epoch
            self.run_cancel=threading.Event();self.busy=True;self.invalidate()
        try:
            if client is not None:
                velocity,acceleration=client.keypoint_dynamics()
                dynamics_source={'kind':'controller_read_only_getters','ip':self.config.ip,'port':self.config.port,
                    'read_unix_time':time.time(),'not_a_dynamic_tracking_or_load_validation':True}
            else:
                # Historical observations are labelled, never presented as a fresh read.
                root=getattr(self,'data_root',None);observation=None
                logs=sorted((Path(root)/'logs').glob('execution_*.jsonl'),key=lambda p:p.stat().st_mtime,reverse=True) if root else []
                for log in logs:
                    with log.open('rb') as stream:
                        stream.seek(0,2);start=max(0,stream.tell()-3000000);stream.seek(start)
                        if start:stream.readline()
                        lines=stream.read().decode('utf-8',errors='replace').splitlines()
                    for line in reversed(lines):
                        try:row=json.loads(line)
                        except ValueError:continue
                        context=row.get('context',{});feedback=context.get('last_motion_feedback') or {}
                        values=feedback.get('motion_progress',{}).get('controller_joint_max_speed_acc')
                        if values and context.get('program_path')==str(path):
                            observation=(values,log,row.get('timestamp'));break
                    if observation:break
                if observation is None:
                    raise RobotError('没有本轨迹的历史速度/加速度反馈；请先在①连接后点击时间规划，仅只读参数，不运动')
                (velocity,acceleration),log,when=observation
                dynamics_source={'kind':'historical_controller_feedback','log':str(log),'timestamp':when,
                    'current_controller_parameters_verified':False}
            if self.stop_epoch!=epoch or self.run_cancel.is_set():raise RobotError('时间规划已取消；未运动')
            root=Path(getattr(self,'data_root',path.parent))/'time_plans'
            output=root/(time.strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8])
            cancel=lambda:self.run_cancel.is_set() or self.stop_epoch!=epoch
            if continuous:
                canfd=cfg.execution_mode=='canfd_stream'
                if canfd:
                    from .continuous_execution_plan import prepare
                    from .program_snapshot import ValidatedEditorBundle
                    bundle=ValidatedEditorBundle.load(path,cancel=cancel)
                    scope.update(interpolate_points=cfg.canfd_interpolate_points,validated_bundle=bundle)
                else:
                    from .continuous_curve_audit import prepare
                from .continuous_joint_plan import save
                period=1/cfg.canfd_frequency_hz if canfd else .005
                effective_jerk=(None if canfd and cfg.canfd_interpolate_points and not cfg.canfd_plan_jerk_enabled
                                else jerk_deg_s3)
                if canfd:scope['entry_jerk_deg_s3']=jerk_deg_s3
                plan=prepare(program,path,velocity,acceleration,speed_percent=speed,
                    jerk_deg_s3=effective_jerk,cancel=cancel,sample_period_s=period,**scope)
                plan['dynamics_source']=dynamics_source
                if canfd:
                    from .canfd_tcp_speed import summarize
                    from .offline_kinematics import Arm
                    from .canfd_profile import transport_profile
                    from .canfd_transport import high_follow_sample_plan
                    transport=transport_profile(cfg)
                    if transport['period_s']!=period:
                        plan=high_follow_sample_plan(plan)
                    plan.update(reference_frequency_hz=cfg.canfd_frequency_hz,
                                transport_frequency_hz=transport['frequency_hz'])
                    model=Arm(bundle.path.parent/'models/physical_model.urdf')
                    plan['planned_tcp_speed']=summarize(plan,model,bundle.program['tool_tcp_mm_deg'],cancel)
                    bundle.verify()
                result=save(plan,output,cancel)
                result.update(curve_audit=plan['curve_audit'],source_program_sha256=digest,
                    hardware_executable=False,controller_sample_period_s=plan['period_s'],
                    curve_geometry_checked=plan['curve_geometry_checked'],
                    computation_policy=plan.get('computation_policy'))
                if canfd:
                    result.update(planned_tcp_speed=plan['planned_tcp_speed'],plan_jerk_deg_s3=effective_jerk,
                                  reference_frequency_hz=cfg.canfd_frequency_hz)
                if plan.get('interpolate_points') is False:
                    result.update(interpolate_points=False,direct_dynamics=plan['direct_dynamics'])
            else:
                result=export(path,output,velocity,acceleration,speed_percent=speed,jerk_deg_s3=jerk_deg_s3,
                    dynamics_source=dynamics_source,cancel=cancel,**scope)
            if self.digest!=digest:raise RobotError('规划期间导入轨迹改变，结果作废')
            result['dynamics_source']=dynamics_source
            if phase_index is not None:
                result.update(phase_index=phase_index,phase_name=program['phases'][phase_index]['name'])
            return result
        finally:
            with self.guard:self.busy=False

    def prepare_force_wiping(self,settings,contact_phase_indices):
        """Offline draft/export bound to⑤⑥. Never invokes a robot method."""
        import time,uuid
        from .force_wiping import make_draft,export_draft
        with self.guard:
            self._idle();self._fresh()
            path=Path(self.path);program=self.program;epoch=self.stop_epoch
            self.busy=True;self.invalidate()
            self.config=replace(self.config,allow_motion=False)
            if self.client is not None:self.client.config=self.config
        try:
            draft=make_draft(program,path,settings,contact_phase_indices)
            if self.stop_epoch!=epoch:raise RobotError('擦拭准备已取消；未运动')
            root=Path(getattr(self,'data_root',path.parent))/'force_wiping_plans'
            output=root/(time.strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8])/'force_wiping_draft.json'
            result=export_draft(draft,output)
            from .force_wiping_visual import draft_view
            result['visualization']=draft_view(draft)
            return result
        finally:
            with self.guard:self.busy=False

    def capture_real_force(self,*,duration_s,frequency_hz,pose_label,no_contact_confirmed,thresholds,on_sample=None):
        from .force_commissioning import capture
        with self.guard:
            self._idle();client=self.require();self.force_capture_cancel.clear()
            self.busy=True;self.capturing_force=True;self.invalidate()
            self.config=replace(self.config,allow_motion=False);client.config=self.config
            settings=dict(getattr(self,'settings',{}))
        try:
            return capture(client,self.data_root,duration_s=duration_s,frequency_hz=frequency_hz,
                pose_label=pose_label,no_contact_confirmed=no_contact_confirmed,thresholds=thresholds,
                cancel=self.force_capture_cancel.is_set,on_sample=on_sample,settings=settings)
        finally:
            with self.guard:self.capturing_force=False;self.busy=False

    def cancel_force_capture(self):
        self.force_capture_cancel.set()

    def verify_force_compensation(self,paths,thresholds):
        import json,time,uuid
        from .force_commissioning import verify_compensation
        with self.guard:self._idle();self.busy=True
        try:
            result=verify_compensation(paths,thresholds,self.data_root)
            root=Path(self.data_root)/'force_commissioning';root.mkdir(parents=True,exist_ok=True)
            path=root/('compensation_'+time.strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8]+'.json')
            path.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
            return dict(result,report_path=str(path))
        finally:
            with self.guard:self.busy=False

    def connect(self):
        with self.guard:
            self._idle()
            if self.client is not None:
                raise RobotError('已经连接')
            client = self.client_factory(self.config)
            client.connect()
            try:
                snapshot = client.snapshot()
            except BaseException:
                client.disconnect()
                raise
            self.client = client
            return snapshot

    def require(self):
        if self.client is None:
            raise RobotError('请先点击连接（只读）')
        return self.client

    def snapshot(self):
        return self.require().snapshot()

    def _fresh(self):
        if self.path is None:
            raise RobotError('请先导入独立审核通过的真机关节程序')
        program, digest = load_program(self.path)
        if digest != self.digest:
            self.prechecked = False
            raise RobotError('文件导入后已变化，请重新导入并核对 SHA256')
        return program, digest

    def precheck(self):
        with self.guard:
            self._idle()
            self.prechecked = False
            epoch = self.stop_epoch
            program, digest = self._fresh()
            phase_index=self.execution_phase_index
            scope={} if phase_index is None else {'phase_index':phase_index}
            details=self.require().preflight(program,digest,program_path=self.path,cancel_event=self.run_cancel,**scope)
            self.prechecked = self.stop_epoch == epoch
            if not self.prechecked:raise RobotError('预检期间收到停止，请重新预检')
            return {'precheck_ok': True, 'moved': False, 'sha256': digest,'entry_audit':details.get('entry_audit'),
                'restriction_audit':details.get('restriction_audit'),**scope}

    def execute(self, *, operator_confirmed=False, controller_identity_confirmed=False, on_point=None,
                auto_preflight=False, request_epoch=None, expected_selection=None, visual_servo=None):
        epoch=self.stop_epoch if request_epoch is None else request_epoch
        with self.guard:
            self._idle();self._check_execution_selection(expected_selection)
            if not operator_confirmed or (not self.prechecked and not auto_preflight):
                raise RobotError('必须完成只读预检并勾选本次真机运动确认')
            if not controller_identity_confirmed:
                raise RobotError('请先将现场示教器关节角与当前只读反馈逐轴核对一致')
            # CANFD validates the frozen bundle once inside the client lock.
            program=self.program if self.config.execution_mode=='canfd_stream' else self._fresh()[0]
            if program is None or self.path is None:raise RobotError('请先导入已审核的关节程序')
            path=self.path;phase_index=self.execution_phase_index
            scope={} if phase_index is None else {'phase_index':phase_index}
            if visual_servo is not None:
                from .canfd_observe import observe_options
                scope['visual_servo']=observe_options(self.config.execution_mode,visual_servo)
            client = self.require()
            self.run_cancel = threading.Event()
            if self.stop_epoch!=epoch:
                self.run_cancel.set();self.invalidate();raise RobotError('动作准备期间收到停止，请重新预检')
            self.busy = True
            self.prechecked = False  # Never reuse a previous run's start approval.
            client.config = replace(self.config, allow_motion=True)
        try:
            # Client independently reopens, rehashes and preflights the file.
            client.execute_program(path, confirm_hardware=True, on_point=on_point,
                                   cancel_event=self.run_cancel,**scope)
            result={'completed': True,'execution_mode':client.config.execution_mode,
                'connected_summary':getattr(client,'last_connected_summary',None)}
            if phase_index is not None:
                result.update(phase_index=phase_index,phase_name=program['phases'][phase_index]['name'])
            return result
        finally:
            with self.guard:
                client.config = replace(self.config, allow_motion=False)
                self.busy = False

    def execute_checked(self, *, operator_confirmed=False,controller_identity_confirmed=False,on_point=None,
                        expected_selection=None,expected_stop_epoch=None,visual_servo=None):
        """One click, one full audit inside the guarded client before dispatch.

        No cached check result is accepted. The client reopens the source bundle,
        reads actual joints, audits entry/restrictions and rereads actual joints.
        A second identical GUI audit used to duplicate the startup wait.
        """
        if not operator_confirmed or not controller_identity_confirmed:
            raise RobotError('请先确认本次现场设备/路径与运动授权；未检查、未下发运动')
        with self.guard:
            self._idle();self._check_execution_selection(expected_selection)
            if expected_stop_epoch is not None and self.stop_epoch!=expected_stop_epoch:
                raise RobotError('收到停止请求，请重新确认执行')
            selection=self.execution_selection
            epoch=self.stop_epoch;self.run_cancel=threading.Event()
        return self.execute(operator_confirmed=operator_confirmed,
            controller_identity_confirmed=controller_identity_confirmed,on_point=on_point,
            auto_preflight=True,request_epoch=epoch,expected_selection=selection,visual_servo=visual_servo)

    def _return_config(self, digest, allow_motion=False):
        return replace(self.config,approved_program_sha256=digest,allow_motion=allow_motion,
                       execution_mode='stop_at_points',
                       speed_percent=1,max_joint_step_deg=min(.5,self.config.max_joint_step_deg),
                       start_tolerance_deg=min(.15,self.config.start_tolerance_deg),
                       target_tolerance_deg=min(.05,self.config.target_tolerance_deg))

    def _validate_start_return(self,path,source,digest,captured):
        return validate_return(path,source,digest,captured)

    def plan_start_return(self):
        epoch=self.stop_epoch
        with self.guard:
            self._idle();self.invalidate()
            source,digest=self._fresh()
            if source.get('schema')!='cleanbot.hardware_air_run.v1' or source.get('movement_kind'):
                raise RobotError('此回起点功能仅适用于原45点空地回放，不支持其他环境或回起点文件')
            client=self.require();client.planning_state(source,digest)
            captured=client.verified_feedback()['state']['joint']
            self.run_cancel=threading.Event()
            if self.stop_epoch!=epoch:
                self.run_cancel.set();raise RobotError('读取规划起点期间收到停止，请重新规划')
            self.busy=True
        try:
            path=self.start_planner(self.path,captured,self.run_cancel)
            program,return_digest=self._validate_start_return(path,source,digest,captured)
            with self.guard:
                self._fresh()
                if self.stop_epoch!=epoch or self.run_cancel.is_set():raise RobotError('规划期间收到停止，请重新规划')
                client.config=self._return_config(return_digest)
                try:
                    client.verified_feedback();client.preflight(program,return_digest)
                finally:client.config=self.config
                self.start_return={'path':Path(path),'digest':return_digest,'source_digest':digest,
                                   'captured':captured}
                if self.stop_epoch!=epoch or self.run_cancel.is_set():
                    self.invalidate();raise RobotError('规划结束时收到停止，请重新规划')
            return {'planned':True,'moved':False,'path':str(path),'speed_percent':self._return_config(return_digest).speed_percent,
                    'current_joint_deg':captured,'target_joint_deg':source['expected_start_joint_deg'],
                    'snapshot':client.snapshot(),
                    'audit':program['start_return_audit']}
        finally:
            with self.guard:self.busy=False

    def execute_start_return(self, *, operator_confirmed=False, controller_identity_confirmed=False,on_point=None):
        epoch=self.stop_epoch
        with self.guard:
            self._idle()
            if not operator_confirmed or not controller_identity_confirmed or not self.start_return:
                raise RobotError('必须先规划回起点、核对现场示教器反馈，并授权本次运动')
            source,digest=self._fresh();planned=self.start_return
            program,return_digest=self._validate_start_return(planned['path'],source,digest,planned['captured'])
            if return_digest!=planned['digest'] or digest!=planned['source_digest']:
                self.invalidate();raise RobotError('回起点文件或原程序已变化，请重新规划')
            client=self.require();client.verified_feedback()
            self.run_cancel=threading.Event();self.invalidate()
            if self.stop_epoch!=epoch:
                self.run_cancel.set();raise RobotError('回起点准备期间收到停止，请重新规划')
            self.busy=True
            client.config=self._return_config(return_digest,allow_motion=True)
        try:
            client.execute_program(planned['path'],confirm_hardware=True,on_point=on_point,
                                   cancel_event=self.run_cancel)
            client.verified_feedback()
            if delta(client.state()['joint'],source['expected_start_joint_deg'])>self.config.start_tolerance_deg:
                raise RobotError('回起点结束后角度不符；完整轨迹仍禁止执行')
            return {'at_reviewed_start':True,'full_trajectory_started':False}
        finally:
            with self.guard:
                client.config=replace(self.config,allow_motion=False)
                self.busy=False;self.invalidate()

    def stop(self):
        # Deliberately independent of the lifecycle guard: never queue behind
        # precheck/motion work. Client.stop raises cancellation before SDK I/O.
        self.prechecked = False
        self.start_return = None
        self.stop_epoch += 1
        self.run_cancel.set()
        self.require().stop()
        return {'controlled_stop_sent': True, 'power_changed': False}

    def disconnect(self):
        with self.guard:
            self._idle()
            if self.client is not None:
                self.client.disconnect()
                self.client = None
            self.prechecked = False
            self.start_return = None
