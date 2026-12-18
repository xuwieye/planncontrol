"""RealMan API2 adapter. Joint angles: degrees; flange pose: meters/radians.

This adapter is not a safety controller. Interlocks prevent common operator errors,
but collision/force/fixture checks and the physical emergency stop remain necessary.
"""
from __future__ import annotations
from dataclasses import dataclass,field
import hashlib
import importlib
import json
import math
from pathlib import Path
import socket
import threading
import time
from typing import Callable

class RobotError(RuntimeError):pass

def vector(values,n,label):
    if not isinstance(values,(list,tuple)) or len(values)!=n:raise RobotError(f'{label}: expected {n} numbers')
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in values):
        raise RobotError(f'{label}: only finite numbers are permitted')
    return [float(v) for v in values]

def check(code,label):
    if code!=0:raise RobotError(f'{label}: SDK error {code}')


def _active_restriction_config(program):
    """Only a strictly normalized, explicitly enabled frozen sphere set is active."""
    if 'restriction_config' not in program:return None
    from .restriction_points import normalize_config,active_config
    try:config=normalize_config(program['restriction_config'])
    except (ValueError,TypeError,KeyError) as error:
        raise RobotError('程序限制点配置无效：'+str(error)) from error
    return config if active_config(config) else None

@dataclass
class HardwareConfig:
    ip:str='192.168.200.1'
    port:int=8080
    expected_model:str='RXR75II'
    expected_force_type:str='6FB'
    dof:int=7
    allow_motion:bool=False
    operator_airrun_speed_enabled:bool=False
    approved_program_sha256:str=''
    measured_base_xyyaw_mm_deg:list|None=None
    expected_tcp_mm_deg:list=field(default_factory=lambda:[0,0,373,0,0,0])
    expected_tool_geometry_mm:dict=field(default_factory=lambda:{'shaft_diameter':20.,'head_diameter':50.,'total_length':373.})
    environment_profile:str='scanned_environment'
    air_run_confirmed:bool=False
    speed_percent:int=5
    max_joint_step_deg:float=2.
    joint_limit_margin_deg:float=2.
    start_tolerance_deg:float=1.
    target_tolerance_deg:float=.1
    point_timeout_s:float=45.
    poll_s:float=.1
    connect_timeout_s:float=2.
    sdk_timeout_ms:int=1000
    execution_mode:str='stop_at_points'
    canfd_frequency_hz:int=200
    canfd_interpolate_points:bool=True
    canfd_low_follow:bool=False
    plan_jerk_deg_s3:float=6000.
    canfd_plan_jerk_enabled:bool=True
    canfd_sample_startup_geometry:bool=True
    blend_percent:int=0
    lookahead_s:float=0.

    @classmethod
    def load(cls,path):return cls(**json.loads(Path(path).read_text(encoding='utf-8-sig')))

    def validate(self):
        if self.dof!=7 or not 1<=self.port<=65535:raise RobotError('Expected 7-DOF arm and a valid TCP port')
        if type(self.allow_motion) is not bool:raise RobotError('allow_motion must be a boolean')
        if self.execution_mode not in ('stop_at_points','connected_exact','controller_program','teach_replay','canfd_stream'):raise RobotError('Unknown execution mode')
        from .canfd_profile import profile
        try:profile(self.canfd_frequency_hz)
        except ValueError as error:raise RobotError(str(error)) from error
        if type(self.canfd_interpolate_points) is not bool:raise RobotError('CANFD点间插值设置须为布尔值')
        if type(self.canfd_low_follow) is not bool:raise RobotError('CANFD实际低频发送设置须为布尔值')
        if type(self.canfd_plan_jerk_enabled) is not bool:raise RobotError('CANFD轨迹jerk限制设置须为布尔值')
        if type(self.canfd_sample_startup_geometry) is not bool:raise RobotError('CANFD启动碰撞采样设置须为布尔值')
        if type(self.plan_jerk_deg_s3) not in (int,float) or not math.isfinite(self.plan_jerk_deg_s3) or not .1<=self.plan_jerk_deg_s3<=1e6:raise RobotError('Invalid planning jerk')
        if type(self.blend_percent) is not int or not 0<=self.blend_percent<=100:
            raise RobotError('官方交融参数 r 必须为0～100的整数百分比系数（不是毫米）')
        if (isinstance(self.lookahead_s,bool) or not isinstance(self.lookahead_s,(int,float))
                or not math.isfinite(self.lookahead_s) or not 0<=self.lookahead_s<=600):
            raise RobotError('预规划窗口须为0～600秒；0表示按原每批最多64点')
        if type(self.operator_airrun_speed_enabled) is not bool:raise RobotError('operator_airrun_speed_enabled must be boolean')
        if self.environment_profile not in ['scanned_environment','empty_floor_air_run','operator_verified_site']:
            raise RobotError('Unknown environment profile')
        if type(self.air_run_confirmed) is not bool:raise RobotError('air_run_confirmed must be boolean')
        if type(self.speed_percent) is not int or not 1<=self.speed_percent<=100:raise RobotError('API v must be an integer in 1..100 percent')
        for key in ['max_joint_step_deg','joint_limit_margin_deg','start_tolerance_deg','target_tolerance_deg','point_timeout_s','poll_s','connect_timeout_s']:
            v=getattr(self,key)
            if isinstance(v,bool) or not math.isfinite(v) or v<=0:raise RobotError(f'Invalid positive setting {key}')
        if self.poll_s>1 or self.target_tolerance_deg>1 or self.max_joint_step_deg>5:
            raise RobotError('Commissioning bounds: poll<=1s, tolerance<=1deg, step<=5deg')
        vector(self.expected_tcp_mm_deg,6,'expected_tcp_mm_deg')
        for name in ['shaft_diameter','head_diameter','total_length']:
            value=self.expected_tool_geometry_mm.get(name)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
                raise RobotError('Missing/invalid measured tool geometry: '+name)

def speed_review_binding(program):
    """Bind a higher-speed review to motion, tool, station and installation."""
    keys=['model','tool_tcp_mm_deg','tool_geometry_mm','base_xyyaw_mm_deg',
          'base_installation_pose_mm_deg','expected_start_joint_deg','phases','environment_profile','movement_kind',
          'execution_profile','original_targets']
    payload={key:program.get(key) for key in keys}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest()


def validate_speed_review(program,cap):
    """Validate the file's historical review claims, not the selected runtime v."""
    if 'operator_speed_policy' in program:
        from .operator_speed import declaration
        declaration(program)
        return  # Operator-requested range; explicitly NOT a passed speed review.
    if cap<=10:return
    review=program.get('speed_review',{})
    required=['collision_results_resolved','controller_speed_acceleration_limits_checked',
              'tool_load_and_mounting_checked','full_program_timing_and_stop_checked']
    maximum=review.get('maximum_speed_percent')
    if (review.get('schema')!='cleanbot.hardware_speed_review.v1' or review.get('passed') is not True
            or type(maximum) is not int or not cap<=maximum<=100
            or not all(review.get(key) is True for key in required)
            or not review.get('reviewed_by') or not review.get('reviewed_at')
            or not review.get('evidence_reference')
            or review.get('motion_geometry_sha256')!=speed_review_binding(program)):
        raise RobotError('文件声称的历史速度复核缺失或与轨迹/几何不一致；不能伪造验收记录。该历史字段不作为当前API v限速')


def load_program(path):
    """Offline validation happens before even opening a TCP connection."""
    path=Path(path);raw=path.read_bytes();program=json.loads(raw)
    if program.get('schema')=='cleanbot.force_wiping_draft.v1':
        raise RobotError('这是力控擦拭准备方案，尚未完成力传感器/接触联调，不能作为普通关节程序执行')
    if program.get('schema')=='cleanbot.timed_joint_plan.v1':
        raise RobotError('这是时间规划文件，不是已联调的真机执行程序；请导入原joint_program.json。时间规划不自动改变执行方式')
    if 'preview' in path.name.lower() or program.get('simulation_only') is True or program.get('environment_collision_free') is False:
        raise RobotError('Preview/colliding simulation trajectories cannot be sent to hardware')
    if program.get('schema')=='cleanbot.editor_joint_program.v1':
        from .editor_program import validate
        try:validate(program,path)
        except (ValueError,KeyError,TypeError,OSError) as error:raise RobotError('⑥关节程序校验失败：'+str(error)) from error
        return program,hashlib.sha256(raw).hexdigest()
    if program.get('schema') not in ['cleanbot.hardware_joint_program.v1','cleanbot.hardware_air_run.v1'] or program.get('purpose')!='hardware_motion':
        raise RobotError('Not an approved hardware joint program; raw flange/dense simulation files are refused')
    if program.get('schema')=='cleanbot.hardware_air_run.v1':
        if program.get('environment_profile')!='empty_floor_air_run' or program.get('not_for_contact_cleaning') is not True:
            raise RobotError('Air-run files require an explicit empty-space-only profile and no-contact declaration')
    if program.get('environment_collision_free') is not True:
        raise RobotError('A positive environmental collision-check result is required; missing is not passed')
    review=program.get('review',{})
    required=['collision_checked','tool_geometry_verified','frames_and_station_verified','complete_approach_transitions_retreat_checked']
    if not all(review.get(k) is True for k in required) or not review.get('reviewed_by') or not review.get('reviewed_at'):
        raise RobotError('Missing real-hardware safety review; configuration flags are not a collision proof')
    vector(program.get('expected_start_joint_deg'),7,'expected_start_joint_deg')
    vector(program.get('tool_tcp_mm_deg'),6,'tool_tcp_mm_deg')
    vector(program.get('base_xyyaw_mm_deg'),3,'base_xyyaw_mm_deg')
    if 'max_speed_percent' in program:
        cap=program['max_speed_percent']
        if type(cap) is not int or not 1<=cap<=100:raise RobotError('Invalid historical program speed field')
        validate_speed_review(program,cap)
    phases=program.get('phases')
    if not isinstance(phases,list) or not phases:raise RobotError('A complete reviewed motion program is required')
    for phase in phases:
        if not isinstance(phase,dict) or not phase.get('name') or not isinstance(phase.get('waypoints_deg'),list) or not phase['waypoints_deg']:
            raise RobotError('Each phase needs a name and nonempty waypoints_deg')
        for q in phase['waypoints_deg']:vector(q,7,'waypoint')
    profile=program.get('execution_profile')
    if profile is not None:
        from .keypoint_review import validate
        validate(program,path)
    if 'operator_speed_policy' in program:
        from .operator_speed import verify_source
        verify_source(program,path)
    return program,hashlib.sha256(raw).hexdigest()

def program_for_execution(program, phase_index=None):
    """Return an in-memory target view; the original bundle remains the evidence."""
    if phase_index is None:
        return program
    if program is None or program.get('schema')!='cleanbot.editor_joint_program.v1':
        raise RobotError('按段执行仅支持⑥已完整检查的关节程序')
    phases=program['phases']
    if type(phase_index) is not int or not 0<=phase_index<len(phases):
        raise RobotError('所选普通执行段不存在，请重新选择')
    return dict(program,phases=[phases[phase_index]])


def sdk_factory():
    """Lazy import; network is still not opened here."""
    sdk=importlib.import_module('Robotic_Arm.rm_robot_interface')
    return sdk.RoboticArm(sdk.rm_thread_mode_e.RM_TRIPLE_MODE_E),sdk.rm_inverse_kinematics_params_t

class RealManClient:
    def __init__(self,config:HardwareConfig,factory:Callable|None=None,probe:Callable|None=None):
        config.validate();self.config=config;self.factory=factory or sdk_factory
        self.probe=probe or self._probe;self.arm=None;self.info=None;self.params_type=None
        self.lock=threading.RLock();self.motion_lock=threading.Lock();self.cancelled=threading.Event()
        self.last_entry_audit=None;self.last_restriction_audit=None
        self._feedback_restriction_model=None;self.last_restriction_feedback=None
        self._connection_queue_pending=False;self.last_connected_summary=None
        self._canfd_native=None

    def _probe(self):
        with socket.create_connection((self.config.ip,self.config.port),timeout=self.config.connect_timeout_s):pass

    def connect(self):
        if self.arm is not None:raise RobotError('Already connected')
        self.probe()  # Existing SDK can abort the process on an unreachable controller.
        arm,params_type=self.factory()
        try:
            arm.rm_set_timeout(self.config.sdk_timeout_ms)
            handle=arm.rm_create_robot_arm(self.config.ip,self.config.port)
            if handle is None or handle.id<0:raise RobotError('SDK failed to connect')
            ret,info=arm.rm_get_robot_info();check(ret,'robot info')
            if info.get('arm_dof')!=self.config.dof or info.get('arm_model')!=self.config.expected_model:
                raise RobotError(f'Unexpected robot model/DOF: {info}')
            if self.config.expected_force_type and info.get('force_type')!=self.config.expected_force_type:
                raise RobotError(f'Unexpected force/tool variant: {info}')
            self.arm=arm;self.info=info;self.params_type=params_type
        except BaseException:
            arm.rm_delete_robot_arm();raise
        return info

    def disconnect(self):
        if not self.motion_lock.acquire(blocking=False):raise RobotError('Stop and finish the motion worker before disconnecting')
        try:
            with self.lock:
                if self.arm is not None:
                    arm=self.arm;self.arm=None;arm.rm_delete_robot_arm()
        finally:self.motion_lock.release()

    def __enter__(self):self.connect();return self
    def __exit__(self,*_):self.disconnect()

    def require(self):
        if self.arm is None:raise RobotError('Not connected')
        return self.arm

    def state(self):
        with self.lock:
            ret,state=self.require().rm_get_current_arm_state();check(ret,'arm state')
            vector(state.get('joint'),self.config.dof,'controller joints')
            return dict(state,_feedback_monotonic=time.monotonic())

    def snapshot(self):
        with self.lock:
            arm=self.require();ret,power=arm.rm_get_arm_power_state();check(ret,'power state')
            ret,tool=arm.rm_get_current_tool_frame();check(ret,'tool frame')
            ret,work=arm.rm_get_current_work_frame();check(ret,'work frame')
            ret,mode=arm.rm_get_arm_run_mode();check(ret,'run mode')
            return {'info':self.info,'state':self.state(),'power':power,'run_mode':mode,'tool_frame':tool,'work_frame':work,
                    'units':{'joint':'deg','pose':'m,rad'},'motion_enabled_in_client':self.config.allow_motion}

    def zero_frames(self):
        with self.lock:
            arm=self.require()
            for label,method in [('tool',arm.rm_get_current_tool_frame),('work',arm.rm_get_current_work_frame)]:
                ret,frame=method();check(ret,f'{label} frame')
                p=vector(frame.get('pose'),6,label+' frame pose')
                if any(abs(v)>1e-6 for v in p):raise RobotError('Select Base and a zero-tool flange frame in the pendant; this adapter never changes frames automatically')

    def limits(self):
        with self.lock:
            arm=self.require();ret,low=arm.rm_get_joint_min_pos();check(ret,'joint minimum limits')
            ret,high=arm.rm_get_joint_max_pos();check(ret,'joint maximum limits')
            low=vector(low,7,'lower limits');high=vector(high,7,'upper limits')
            if any(a>=b for a,b in zip(low,high)):raise RobotError('Invalid controller limits')
            return low,high

    def validate_joints(self,q,limits=None):
        q=vector(q,7,'target joints');low,high=self.limits() if limits is None else limits;m=self.config.joint_limit_margin_deg
        bad=[i+1 for i,(v,a,b) in enumerate(zip(q,low,high)) if not a+m<=v<=b-m]
        if bad:raise RobotError(f'Target lacks {m} deg joint-limit margin: joints {bad}')
        return q

    def inverse_kinematics(self,flange_pose_m_rad,reference_deg=None):
        pose=vector(flange_pose_m_rad,6,'flange pose m/rad');self.zero_frames()
        seed=vector(reference_deg if reference_deg is not None else self.state()['joint'],7,'IK seed deg')
        with self.lock:
            params=self.params_type(q_in=seed,q_pose=pose,flag=1)
            ret,q=self.require().rm_algo_inverse_kinematics(params);check(ret,'inverse kinematics')
        return self.validate_joints(q)

    def stop(self):
        """Software controlled stop, not a replacement for the hardware emergency stop."""
        self.cancelled.set()
        runner=self._canfd_native
        if runner is not None:runner.cancel() # Release native execution before taking shared SDK lock.
        with self.lock:
            errors=[]
            try:check(self.require().rm_set_arm_stop(),'controlled stop')
            except Exception as error:errors.append(str(error))
            if self._connection_queue_pending:
                try:
                    check(self.require().rm_set_arm_delete_trajectory(),'delete connected trajectories')
                    self._connection_queue_pending=False
                except Exception as error:errors.append('连续队列清除失败，禁止续发：'+str(error))
            if errors:raise RobotError('; '.join(errors))

    def healthy_powered(self):
        state=self.state();errors=state.get('err')
        if not isinstance(errors,dict) or not isinstance(errors.get('err'),list):
            raise RobotError('Cannot validate controller alarm state')
        if any(v not in [0,'0',None,''] for v in errors['err']):
            from .alarms import alarm_text,describe_controller_alarms
            error=RobotError(f'Controller alarm: {errors}；'+alarm_text(errors['err']))
            decoded=describe_controller_alarms(errors['err']);error.code=decoded[0]['code'] if len(decoded)==1 else None
            raise error
        with self.lock:
            ret,power=self.require().rm_get_arm_power_state();check(ret,'power state')
        if power!=1:raise RobotError('Arm is not powered. Enable manually at the pendant; no automatic power-on.')
        checker=self._feedback_restriction_model
        if checker is not None:
            # Feedback-sampled SOFTWARE stop detection, not a safety-rated or
            # continuous collision guard. No extra SDK read or target rewrite.
            try:
                result=checker.check_state(state['joint'])
                if not isinstance(result,dict) or result.get('checked') is not True:
                    raise ValueError('启用限制点但反馈检查器未确认已检查')
                self.last_restriction_feedback={'passed':True,'feedback_monotonic':state['_feedback_monotonic'],
                    'minimum_clearance_mm':result.get('minimum_clearance_mm')}
            except Exception as error:
                detail=getattr(error,'detail',None)
                self.last_restriction_feedback={'passed':False,'reason':str(error),'detail':detail,
                    'actual_joint_deg':list(state['joint']),
                    'feedback_monotonic':state.get('_feedback_monotonic')}
                failure=RobotError('实际反馈触及限制点/检查失败：'+str(error)+
                    '；将触发已有软件停止流程。此功能仅反馈采样软停止，不是安全连续避碰保证；请以现场物理急停为准。')
                failure.detail=detail
                raise failure from error
        return state

    def planning_state(self,program,digest):
        """Read-only interlocks for planning; does NOT approve a new motion path."""
        cfg=self.config
        cfg.validate()
        validate_speed_review(program,program.get('max_speed_percent',10))
        # Historical speed declarations are validated as file provenance, not
        # applied as runtime caps. The explicit API v is independent of them.
        air=program.get('schema')=='cleanbot.hardware_air_run.v1'
        if air and (cfg.environment_profile!='empty_floor_air_run' or not cfg.air_run_confirmed):
            raise RobotError('Air run requires the empty-space GUI checkbox; never run this file with a real toilet present')
        if not air and cfg.environment_profile=='empty_floor_air_run':
            raise RobotError('Air-run configuration cannot be used to approve an ordinary scanned-environment program')
        if program.get('model')!=cfg.expected_model:raise RobotError('Program model mismatch')
        if len(cfg.approved_program_sha256)!=64 or digest.lower()!=cfg.approved_program_sha256.lower():
            raise RobotError('Program SHA256 has not been explicitly approved in config.json')
        # Joint targets already incorporate the generation-time Base transform.
        # Do not compare against/apply a second GUI displacement. The file
        # station remains visible for the operator's actual-site confirmation.
        if any(abs(a-b)>1e-6 for a,b in zip(cfg.expected_tcp_mm_deg,program['tool_tcp_mm_deg'])):raise RobotError('Tool TCP does not match the reviewed program')
        if program.get('tool_geometry_mm')!=cfg.expected_tool_geometry_mm:
            raise RobotError('Measured shaft/head/length geometry does not match reviewed program')
        with self.lock:
            ret,mode=self.require().rm_get_arm_run_mode();check(ret,'run mode')
        if mode!=1:raise RobotError('Controller must already be in real mode=1; no automatic mode change')
        # These new programs are joint targets, independent of pendant work/tool frames.
        # Their TCP was already applied exactly once on ⑤⑥. Never reset a controller frame.
        if program.get('schema')!='cleanbot.editor_joint_program.v1':self.zero_frames()
        state=self.healthy_powered()
        if program.get('schema')=='cleanbot.editor_joint_program.v1':state=self.verified_feedback()['state']
        with self.lock:active=self.require().rm_get_arm_current_trajectory()
        check(active.get('return_code'),'trajectory status')
        if active.get('trajectory_type')!=0:raise RobotError('Controller has another active trajectory; stop it manually first')
        self.validate_joints(state['joint'])
        return state

    def verified_feedback(self):
        """Compare two independent SDK reads, not a physical identity guarantee."""
        state=self.healthy_powered()
        with self.lock:
            ret,joints=self.require().rm_get_joint_degree();check(ret,'independent joint feedback')
        joints=vector(joints,7,'independent joint feedback')
        if max(abs(a-b) for a,b in zip(joints,state['joint']))>.1:
            raise RobotError('Independent joint feedback disagrees; no motion permitted')
        return {'state':state,'independent_joint_deg':joints}

    def preflight(self,program,digest,*,program_path=None,cancel_event=None,phase_index=None):
        motion_program=program_for_execution(program,phase_index)
        phase_scope={} if phase_index is None else {'phase_index':phase_index}
        cfg=self.config
        cfg.validate()
        if self._connection_queue_pending:raise RobotError('上次连续队列结果未确认；请先停止并成功清除队列')
        if cfg.execution_mode=='connected_exact':
            from .connected_exact import validate
            validate(program,self.require())
        if cfg.execution_mode in ('controller_program','teach_replay'):
            from .controller_program import validate
            validate(program,self.require())
        if cfg.execution_mode=='canfd_stream':
            from .canfd_stream import validate
            validate(program,self.require())
        self.last_entry_audit=None;self.last_restriction_audit=None
        state=self.planning_state(program,digest)
        restrictions=_active_restriction_config(program)
        def cancelled():
            return ((cancel_event is not None and cancel_event.is_set()) or
                (self.motion_lock.locked() and self.cancelled.is_set()))
        if restrictions is not None and cfg.execution_mode=='canfd_stream':
            if program_path is None:raise RobotError('CANFD限制点核验需要绑定程序文件；未下发')
            # Internal interpolation scanning was removed by operator request.
            # Keep actual-entry checking and live restriction feedback; neither
            # is presented as a full internal-curve geometry check.
            self.last_restriction_audit={'status':'pending_runtime_restrictions',
                'passed':False,'checked':False,'internal_curve_checked':False,
                'physical_motion_sent':False}
        elif restrictions is not None:
            if program_path is None:
                raise RobotError('启用限制点的程序必须通过已导入文件复核完整绑定与当前→全部目标路径；未下发')
            from .restriction_runtime import audit_restrictions
            try:
                result=audit_restrictions(program,program_path,digest,state['joint'],cancel=cancelled,**phase_scope)
                if result.get('passed') is not True or result.get('checked') is not True:
                    raise RobotError('启用限制点的完整路径检查未确认通过；未下发')
                latest=self.verified_feedback()['state']['joint']
                if max(abs(a-b) for a,b in zip(latest,state['joint']))>cfg.start_tolerance_deg:
                    raise RobotError('限制点完整路径检查期间实际关节发生变化；请停止其他运动后重新执行，未下发')
                if cancelled():raise RobotError('限制点完整路径检查期间收到停止；未下发运动')
                self.last_restriction_audit=result
            except Exception as error:
                self.last_restriction_audit={'status':'failed','passed':False,'reason':str(error),
                    'current_joint_deg':state['joint'],'physical_motion_sent':False}
                raise
        previous=vector(program['expected_start_joint_deg'],7,'expected start')
        guarded='kinematic_validation' in program
        if cfg.execution_mode!='canfd_stream' and (phase_index is not None or guarded or
                max(abs(a-b) for a,b in zip(previous,state['joint']))>cfg.start_tolerance_deg):
            if program.get('schema')=='cleanbot.editor_joint_program.v1':
                if program_path is None:
                    raise RobotError('当前关节不在原种子起点；请通过⑧执行已导入文件，自动验证当前→首点进场段；未下发')
                from .runtime_entry import audit_entry
                notice=getattr(self,'entry_audit_feedback',None)
                if notice:notice({'status':'checking','current_joint_deg':state['joint'],
                    'original_seed_joint_deg':previous,'first_target_joint_deg':motion_program['phases'][0]['waypoints_deg'][0],
                    **phase_scope})
                try:
                    result=audit_entry(program,program_path,digest,state['joint'],
                        cancel=cancelled,**phase_scope)
                except Exception as error:
                    self.last_entry_audit={'status':'failed','passed':False,'reason':str(error),
                        'current_joint_deg':state['joint'],'physical_motion_sent':False}
                    if notice:notice(self.last_entry_audit)
                    raise
                latest=self.verified_feedback()['state']['joint']
                if max(abs(a-b) for a,b in zip(latest,state['joint']))>cfg.start_tolerance_deg:
                    raise RobotError('进场检查期间实际关节发生变化；请停止其他运动后重新点击执行，未下发')
                previous=vector(state['joint'],7,'checked actual entry start')
                self.last_entry_audit=result
                if notice:notice(dict(result,status='passed'))
            else:raise RobotError('当前关节不在审核起点；请先“规划回起点”，检查通过后单独低速回起点')
        # A fixed-period replay starts at its FIRST SAMPLE, not an implicit
        # MoveJ approach to a nearby old IK seed. Preserve actual feedback even
        # when it is within the legacy 1deg MoveJ start tolerance. The new
        # continuous-curve audit covers actual->first before any dispatch.
        if cfg.execution_mode in ('teach_replay','canfd_stream'):
            previous=vector(state['joint'],7,'actual fixed-period replay entry')
        entry_start=previous.copy()
        limits=self.limits();self.validate_joints(previous,limits)
        sparse=program.get('execution_profile') in ('keypoint_movej_stop.v1','editor_checked_movej_stop.v1')
        if sparse:
            self._keypoint_dynamics=self.keypoint_dynamics()
        for phase in motion_program['phases']:
            for q in phase['waypoints_deg']:
                self.validate_joints(q,limits)
                if not sparse and max(abs(a-b) for a,b in zip(q,previous))>cfg.max_joint_step_deg:
                    raise RobotError('Joint jump or missing approach/transition samples')
                # The interpolation of two values in a valid joint interval
                # stays inside it. Collision and singularity use separate checks.
                previous=q
        if cancel_event is not None and cancel_event.is_set():raise RobotError('检查期间收到停止；未下发运动')
        return {'start_joint_deg':entry_start,'entry_audit':self.last_entry_audit,
            'restriction_audit':self.last_restriction_audit,**phase_scope}

    def keypoint_dynamics(self):
        result=[]
        with self.lock:
            for method,label in [('rm_get_joint_max_speed','joint speed deg/s'),('rm_get_joint_max_acc','joint acceleration deg/s^2')]:
                getter=getattr(self.require(),method,None)
                if getter is None:raise RobotError('Keypoint mode requires '+method)
                ret,values=getter();check(ret,label);values=vector(values,7,label)
                if min(values)<=0:raise RobotError('Invalid controller '+label)
                result.append(values)
        return result

    def keypoint_timeout(self,first,last):
        speeds,accelerations=self._keypoint_dynamics;scale=self.config.speed_percent/100
        durations=[]
        for a,b,v,acc in zip(first,last,speeds,accelerations):
            d=abs(b-a);v*=scale;acc*=scale
            durations.append(2*math.sqrt(d/acc) if d<=v*v/acc else d/v+v/acc)
        # Conservative timeout, not a claim to predict the vendor's jerk profile.
        return max(self.config.point_timeout_s,2.5*max(durations)+10)

    def execute_program(self,path,*,confirm_hardware=False,on_point=None,cancel_event=None,phase_index=None,
                        visual_servo=None):
        phase_scope={} if phase_index is None else {'phase_index':phase_index}
        if not confirm_hardware or not self.config.allow_motion:raise RobotError('Hardware motion is disabled; explicit config and call authorization are both required')
        observation={}
        if visual_servo is not None:
            from .canfd_observe import observe_options
            observation['visual_servo']=observe_options(self.config.execution_mode,visual_servo)
        if not self.motion_lock.acquire(blocking=False):raise RobotError('Another motion is already running')
        self.cancelled.clear()
        def cancelled():return self.cancelled.is_set() or (cancel_event is not None and cancel_event.is_set())
        started=False
        self._feedback_restriction_model=None;self.last_restriction_feedback=None;self.last_connected_summary=None
        try:
            if cancelled():raise RobotError('Motion cancelled before preflight')
            bundle=None
            if self.config.execution_mode=='canfd_stream':
                from .program_snapshot import ValidatedEditorBundle
                bundle=ValidatedEditorBundle.load(path,cancel=cancelled)
                program,digest=bundle.program,bundle.digest
            else:
                program,digest=load_program(path)
            motion_program=program_for_execution(program,phase_index)
            checked=self.preflight(program,digest,program_path=path,cancel_event=cancel_event,**phase_scope)
            if cancelled():raise RobotError('预检期间收到停止；未下发运动')
            restrictions=_active_restriction_config(program)
            if restrictions is not None:
                audit=checked.get('restriction_audit') or {}
                pending_curve=(self.config.execution_mode=='canfd_stream' and
                    audit.get('status')=='pending_runtime_restrictions')
                if not pending_curve and (audit.get('passed') is not True or audit.get('checked') is not True):
                    raise RobotError('本次限制点完整路径预检未通过，不启用反馈检查或下发运动')
                from .restriction_points import RestrictionModel
                self._feedback_restriction_model=RestrictionModel(Path(path).resolve().parent/'models',
                    restrictions,program['tool_geometry_mm'])
                if cancelled():raise RobotError('Motion cancelled after restriction preflight')
            sparse=program.get('execution_profile') in ('keypoint_movej_stop.v1','editor_checked_movej_stop.v1')
            previous=checked['start_joint_deg']
            if self.config.execution_mode in ('connected_exact','controller_program','teach_replay','canfd_stream'):
                def mark_started():
                    nonlocal started
                    started=True
                if self.config.execution_mode=='canfd_stream':
                    from .canfd_stream import execute
                    execute(self,program,checked,path,cancelled,on_point,mark_started,validated_bundle=bundle,**observation)
                elif self.config.execution_mode in ('controller_program','teach_replay'):
                    from .controller_program import execute
                    execute(self,program,checked,path,cancelled,on_point,mark_started)
                else:
                    from .connected_exact import execute
                    execute(self,motion_program,checked,cancelled,on_point,mark_started)
                return
            for phase in motion_program['phases']:
                for index,q in enumerate(phase['waypoints_deg']):
                    if cancelled():raise RobotError('Motion cancelled')
                    before=self.healthy_powered()
                    if sparse and max(abs(a-b) for a,b in zip(before['joint'],previous))>self.config.start_tolerance_deg:
                        raise RobotError('Keypoint start drifted from previous reviewed target')
                    if not sparse and max(abs(a-b) for a,b in zip(before['joint'],q))>self.config.max_joint_step_deg+self.config.target_tolerance_deg:
                        raise RobotError('Unexpected movement since preflight')
                    with self.lock:
                        if cancelled():raise RobotError('Motion cancelled before SDK movement')
                        started=True
                        check(self.require().rm_movej(q,self.config.speed_percent,0,0,0),'movej')
                    timeout=self.keypoint_timeout(previous,q) if sparse else self.config.point_timeout_s
                    segment_started=time.monotonic();deadline=segment_started+timeout;stable=0
                    last_progress=time.monotonic();progress_q=before['joint'];last_feedback=0.
                    while True:
                        if cancelled():raise RobotError('Motion cancelled')
                        current=self.healthy_powered()
                        feedback=getattr(self,'motion_feedback',None)
                        if sparse and feedback and time.monotonic()-last_feedback>=.1:
                            current=dict(current,motion_progress={'phase':phase['name'],'index':index,
                                'api_speed_percent':self.config.speed_percent,
                                'elapsed_s':round(time.monotonic()-segment_started,3),'timeout_s':round(timeout,3),
                                'target_joint_deg':q,'maximum_target_error_deg':max(abs(a-b) for a,b in zip(current['joint'],q)),
                                'controller_joint_max_speed_acc':self._keypoint_dynamics})
                            feedback(current);last_feedback=time.monotonic()
                        if sparse:
                            if max(abs(a-b) for a,b in zip(current['joint'],progress_q))>.05:
                                progress_q=current['joint'];last_progress=time.monotonic()
                            elif time.monotonic()-last_progress>5 and max(abs(a-b) for a,b in zip(current['joint'],q))>self.config.target_tolerance_deg:
                                raise RobotError('No keypoint motion progress for5s; stopping')
                        stable=stable+1 if max(abs(a-b) for a,b in zip(current['joint'],q))<=self.config.target_tolerance_deg else 0
                        if stable>=3:break
                        if time.monotonic()>=deadline:
                            raise RobotError('Move timeout; stopping instead of continuing. '+phase['name']+
                                f' index={index} api_speed={self.config.speed_percent}% elapsed={time.monotonic()-segment_started:.1f}s '+
                                'target_joint_deg='+str(q)+' feedback_joint_deg='+str(current['joint']))
                        time.sleep(self.config.poll_s)
                    if on_point:on_point(phase['name'],index,current)
                    previous=q
        except BaseException:
            if started:
                try:self.stop()
                except Exception as stop_error:raise RobotError('Motion failed AND software stop failed: '+str(stop_error))
            raise
        finally:
            # Never leak a task-specific restriction model into read-only state
            # queries, another program, or a later motion request.
            self._feedback_restriction_model=None
            self.motion_lock.release()
