"""ctypes bridge to a Linux native scheduler. Importing never builds or connects."""
import ctypes as C
from pathlib import Path
import sys
import threading
import time
import numpy as np
from .client import RobotError
from .force_limits import (TOOL_FORCE_LIMIT_KEYS, positive_limit, tool_z_force_limit,
    wrench_stop_message, wrench_thresholds, wrench_violations)


class NativeRunner:
    def __init__(self, library=None):
        if not sys.platform.startswith('linux'):
            raise RobotError('CANFD发送内核需要Linux/Orin；Windows可编辑和导出轨迹')
        path=Path(library) if library else Path(__file__).parent/'native/libcanfd_stream.so'
        if not path.is_file():raise RobotError('缺少原生CANFD内核，请安装完整更新：'+str(path))
        self.lib=C.CDLL(str(path));self.guard=threading.Lock()
        if not hasattr(self.lib,'cb_api_version') or self.lib.cb_api_version()!=4:
            raise RobotError('CANFD原生内核与Python版本不一致，请安装完整更新')
        self.lib.cb_create.restype=C.c_void_p
        for name in ('cb_destroy','cb_cancel'):
            getattr(self.lib,name).argtypes=[C.c_void_p]
        self.lib.cb_feedback.argtypes=[C.c_void_p,C.c_int64,C.c_int]
        self.lib.cb_stats.argtypes=[C.c_void_p,C.POINTER(C.c_int64)]
        self.lib.cb_mode_size.restype=C.c_size_t
        self.lib.cb_mode_offset.argtypes=[C.c_int];self.lib.cb_mode_offset.restype=C.c_size_t
        self.lib.cb_run.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p,C.POINTER(C.c_float)]+[C.c_int64]*7
        self.lib.cb_run.restype=C.c_int
        self.lib.cb_udp_start.argtypes=[C.c_void_p,C.c_int,C.c_char_p,C.POINTER(C.c_float),C.c_int64,C.c_double]
        self.lib.cb_udp_stop.argtypes=[C.c_void_p]
        self.lib.cb_udp_read.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.POINTER(C.c_int64)]
        self.native_feedback_active=False;self._last_sequence=0;self._samples=None
        self._latency_request=None
        self.configure_frequency(200)
        self.context=self.lib.cb_create()
        if not self.context:raise RobotError('CANFD内核分配失败')

    def configure_frequency(self,frequency_hz):
        from .canfd_profile import profile
        timing=profile(frequency_hz)
        if frequency_hz==10:
            supports=getattr(self.lib,'cb_canfd_period_supported',None)
            if supports is None:
                raise RobotError('原生CANFD内核不支持10 Hz，请安装完整更新')
            supports.argtypes=[C.c_int64]
            supports.restype=C.c_int
            if supports(timing['period_ns'])!=1:
                raise RobotError('原生CANFD内核不支持10 Hz，请安装完整更新')
        self.timing=timing

    def bind_sdk(self, arm):
        from Robotic_Arm import rm_robot_interface as sdk
        cls=sdk.rm_movej_canfd_mode_t
        if (self.lib.cb_mode_size()!=C.sizeof(cls) or
            any(self.lib.cb_mode_offset(i)!=getattr(cls,name).offset for i,(name,_) in enumerate(cls._fields_))):
            raise RobotError('本机SDK的CANFD结构ABI不匹配，未发送')
        function=sdk.rm_movej_canfd
        if function.argtypes!=[C.POINTER(sdk.rm_robot_handle),cls] or function.restype is not C.c_int:
            raise RobotError('本机SDK的CANFD函数签名不匹配')
        self.function=C.cast(function,C.c_void_p);self.handle=C.cast(arm.handle,C.c_void_p)
        if not self.handle.value:raise RobotError('无效SDK句柄')

    def prepare_realtime(self):
        from .realtime_setup import prepare
        return prepare()

    def activate_timing(self):
        from .realtime_setup import CpuLatencyRequest
        if self._latency_request is None:self._latency_request=CpuLatencyRequest()

    def release_timing(self):
        with self.guard:
            if self._latency_request is not None:
                self._latency_request.close();self._latency_request=None

    def attach_feedback(self, feedback, samples, tolerance):
        self._samples=samples
        code=self.lib.cb_udp_start(self.context,feedback.socket.fileno(),feedback.client.config.ip.encode('ascii'),
            samples.ctypes.data_as(C.POINTER(C.c_float)),len(samples),tolerance)
        if code:raise RobotError('CANFD原生UDP接收启动失败：'+str(code))
        self.native_feedback_active=True

    def read_feedback(self, force=False):
        out=(C.c_double*20)();meta=(C.c_int64*3)()
        code=self.lib.cb_udp_read(self.context,out,meta)
        if code<0:
            reasons={1:'系统报警',2:'关节报警',3:'关节掉使能',4:'运行状态不兼容',
                5:'运行中停止/暂停',6:'持续关节跟踪偏差超过5°/250ms',7:'原生UDP解析异常'}
            raise RobotError('CANFD原生UDP反馈：'+reasons.get(-code,str(code)))
        if code==0 or (not force and meta[0]==self._last_sequence):
            if not force:time.sleep(.002)
            return None
        self._last_sequence=meta[0]
        return dict(joint=list(out[:7]),joint_speed_deg_s=list(out[7:14]),pose=list(out[14:20]),
            arm_current_status=('idle','move_through_joint','stop','slow_stop')[meta[2]],
            _feedback_monotonic=meta[1]/1e9,feedback_source='controller_udp_native',err={'err':[0]})

    def stop_feedback(self):
        with self.guard:
            if self.context:self.lib.cb_udp_stop(self.context)

    def cancel(self):
        with self.guard:
            if self.context:self.lib.cb_cancel(self.context)

    def feedback(self, receipt_ns, settled=False):
        if self.native_feedback_active:return # Native receiver owns liveness/endpoint.
        with self.guard:
            if self.context:self.lib.cb_feedback(self.context,receipt_ns,int(settled))

    def stats(self):
        values=(C.c_int64*17)()
        with self.guard:
            if self.context:self.lib.cb_stats(self.context,values)
        count,holds,late,gap,minimum,send,sdk,rt,age,max_age,tick,fail_late,fail_gap,cpu,lock_error,udp_error,settled=values
        return dict(sent_samples=count,final_hold_samples=holds,maximum_lateness_ms=late/1e6,
            maximum_interval_ms=gap/1e6,minimum_interval_ms=minimum/1e6 if minimum<2**62 else None,
            maximum_sdk_send_ms=send/1e6,last_sdk_code=sdk,
            realtime_priority_enabled=rt==0,realtime_priority_errno=rt,
            last_feedback_age_ms=age/1e6,maximum_feedback_age_ms=max_age/1e6,
            failure_sample_tick=tick,failure_lateness_ms=fail_late/1e6,failure_interval_ms=fail_gap/1e6,
            sender_cpu=cpu,sample_memory_lock_errno=lock_error,native_feedback_error=udp_error,
            native_endpoint_verified=bool(settled),frequency_hz=self.timing['frequency_hz'],
            sample_period_s=self.timing['period_s'],follow=self.timing['follow'])

    def run(self, samples, timeout_s):
        if (not isinstance(samples,np.ndarray) or samples.dtype!=np.float32 or
            samples.ndim!=2 or samples.shape[1]!=7 or not samples.flags.c_contiguous):
            raise RobotError('CANFD内核要求连续float32[N,7]样本')
        # CDLL releases the GIL. All deadlines, watchdogs and sends are native.
        self.activate_timing()
        p=self.timing
        return self.lib.cb_run(self.context,self.function,self.handle,
            samples.ctypes.data_as(C.POINTER(C.c_float)),len(samples),
            p['period_ns'],p['late_ns'],p['min_gap_ns'],p['max_gap_ns'],100_000_000,int(timeout_s*1e9))

    def close(self):
        with self.guard:
            if self.context:self.lib.cb_destroy(self.context);self.context=None
        self.release_timing()


class ForceNativeRunner(NativeRunner):
    """Native UDP guards and scheduler with official force-position BY-VALUE frames."""
    def __init__(self,library=None):
        super().__init__(library)
        required=('cb_force_mode_size','cb_force_mode_offset','cb_run_force','cb_udp_start_force','cb_udp_read_force',
            'cb_force_release_contact','cb_force_contact_released','cb_force_set_contact_timeout','cb_force_set_monitor_watchdog')
        if not all(hasattr(self.lib,name) for name in required):
            self.close();raise RobotError('原生内核缺少力位透传扩展，请安装完整更新')
        self.lib.cb_force_mode_size.restype=C.c_size_t
        self.lib.cb_force_mode_offset.argtypes=[C.c_int];self.lib.cb_force_mode_offset.restype=C.c_size_t
        self.lib.cb_run_force.argtypes=self.lib.cb_run.argtypes+[C.c_void_p];self.lib.cb_run_force.restype=C.c_int
        self.lib.cb_udp_start_force.argtypes=[C.c_void_p,C.c_int,C.c_char_p,C.POINTER(C.c_float),C.c_int64,
            C.POINTER(C.c_float),C.c_double,C.c_double,C.c_double,C.c_double]
        if hasattr(self.lib,'cb_udp_start_force_axes'):
            self.lib.cb_udp_start_force_axes.argtypes=self.lib.cb_udp_start_force.argtypes[:6]+[
                C.POINTER(C.c_double),C.c_double,C.c_double,C.c_double]
            self.lib.cb_udp_start_force_axes.restype=C.c_int
        self.lib.cb_udp_read_force.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.POINTER(C.c_int64)]
        self._force_read_frame=getattr(self.lib,'cb_udp_read_force_frame',None)
        if self._force_read_frame is not None:
            self._force_read_frame.argtypes=self.lib.cb_udp_read_force.argtypes
            self._force_read_frame.restype=C.c_int
        self._force_read_rejected_frame=getattr(self.lib,'cb_udp_read_rejected_force_frame',None)
        if self._force_read_rejected_frame is not None:
            self._force_read_rejected_frame.argtypes=self.lib.cb_udp_read_force.argtypes
            self._force_read_rejected_frame.restype=C.c_int
        self.lib.cb_force_release_contact.argtypes=[C.c_void_p];self.lib.cb_force_contact_released.argtypes=[C.c_void_p]
        self.lib.cb_force_set_contact_timeout.argtypes=[C.c_void_p,C.c_int64]
        self.lib.cb_force_set_contact_timeout.restype=C.c_int
        self.lib.cb_force_set_monitor_watchdog.argtypes=[C.c_void_p,C.c_int64]
        self.lib.cb_force_set_monitor_watchdog.restype=C.c_int
        # Optional ABI4 extension. Old binaries remain usable without a Z range.
        if hasattr(self.lib,'cb_force_set_z_limit'):
            self.lib.cb_force_set_z_limit.argtypes=[C.c_void_p,C.c_double,C.c_int]
            self.lib.cb_force_set_z_limit.restype=C.c_int
        self._force_frame=None;self._reference_poses=None;self._force_limits=None
        self.native_contact_active=False
        self._visual_enabled=False

    def configure_frequency(self,frequency_hz):
        from .canfd_profile import force_profile
        self.timing=force_profile(frequency_hz)

    def configure_visual_servo(self,maps,prefix,joint_bounds,velocity,acceleration,jerk):
        """Freeze the Base-metre to joint-degree maps before UDP subscription."""
        if not all(hasattr(self.lib,name) for name in ('cb_visual_configure','cb_visual_update','cb_visual_read')):
            raise RobotError('原生内核缺少视觉伺服扩展，未开启纠偏')
        if (not self.native_contact_active or self.native_feedback_active or self._visual_enabled or
            self._force_frame is None or tuple(self._force_frame.control_mode)!=(3,3,4,3,3,3)):
            raise RobotError('视觉纠偏仅支持已配置原生接触保护的工具 Z 恒力、其余轴运动模式，须在 UDP 启动前配置')
        if type(prefix) is not int or not 0<=prefix<=len(self._reference_poses)-2:
            raise RobotError('视觉纠偏进场样本数无效')
        rows=len(self._reference_poses)-prefix
        def array(value,shape):
            raw=np.asarray(value)
            if raw.shape!=shape or raw.dtype.kind not in 'fiu':
                raise RobotError('视觉伺服映射矩阵或关节边界维度无效')
            data=np.ascontiguousarray(raw,dtype=np.float64)
            if not np.isfinite(data).all():raise RobotError('视觉伺服参数必须为有限数')
            return data
        coeff=array(maps,(rows,7,3))
        bounds=array(joint_bounds,(7,2))
        dynamics=[array(value,(7,)) for value in (velocity,acceleration,jerk)]
        if np.any(bounds[:,0]>=bounds[:,1]) or any(np.any(d<=0) for d in dynamics):
            raise RobotError('视觉纠偏关节范围或速度、加速度、jerk 限制无效')
        ptr=C.POINTER(C.c_double)
        configure=self.lib.cb_visual_configure
        configure.argtypes=[C.c_void_p,ptr,C.c_int64,C.c_int64,ptr,ptr,ptr,ptr]
        self.lib.cb_visual_update.argtypes=[C.c_void_p,C.c_int64,ptr]
        self.lib.cb_visual_read.argtypes=[C.c_void_p,ptr,C.POINTER(C.c_int64)]
        with self.guard:
            if not self.context or configure(self.context,coeff.ctypes.data_as(ptr),rows,prefix,
                    bounds.ctypes.data_as(ptr),*(d.ctypes.data_as(ptr) for d in dynamics)):
                raise RobotError('原生视觉纠偏初始化失败，未发送')
            self._visual_enabled=True

    def update_visual_servo(self,stamp_s,offset_base_m):
        """Submit an absolute Base offset at capture time, None freezes it."""
        if not self._visual_enabled:raise RobotError('视觉纠偏未配置')
        try:
            if not positive_limit(stamp_s) or stamp_s>=2**63/1e9:raise ValueError
            stamp=round(stamp_s*1e9)
            offset=None
            if offset_base_m is not None:
                vector=np.asarray(offset_base_m)
                if vector.shape!=(3,) or vector.dtype.kind not in 'fiu':raise ValueError
                offset=(C.c_double*3)(*vector)
        except (TypeError,ValueError,OverflowError):
            # Latch a native input fault. Losing a worker exception must not
            # leave the timer chasing the previous optical target.
            stamp=0;offset=None
        with self.guard:
            if not self.context or self.lib.cb_visual_update(self.context,stamp,offset):
                raise RobotError('视觉采集时间戳或纠偏量无效，Base 绝对偏移上限 1 mm')

    def visual_servo_stats(self):
        """Last successfully sent reference, including entry in its index."""
        out=(C.c_double*10)();index=C.c_int64()
        with self.guard:
            if not self.context or not self._visual_enabled or self.lib.cb_visual_read(self.context,out,C.byref(index)):
                raise RobotError('无法读取原生视觉伺服状态')
        return dict(applied_base_m=list(out[:3]),applied_joint_deg=list(out[3:]),sample_index=index.value)

    def bind_sdk(self,arm):
        from Robotic_Arm import rm_robot_interface as sdk
        cls=sdk.rm_force_position_move_t
        if (self.lib.cb_force_mode_size()!=C.sizeof(cls) or
            any(self.lib.cb_force_mode_offset(i)!=getattr(cls,name).offset for i,(name,_) in enumerate(cls._fields_))):
            raise RobotError('本机SDK力位透传结构ABI不匹配，未发送')
        function=sdk.rm_force_position_move
        if function.argtypes!=[C.POINTER(sdk.rm_robot_handle),cls] or function.restype is not C.c_int:
            raise RobotError('本机SDK力位透传函数签名不匹配')
        self.function=C.cast(function,C.c_void_p);self.handle=C.cast(arm.handle,C.c_void_p)
        if not self.handle.value:raise RobotError('无效SDK句柄')

    def configure_force(self,settings,limits,reference_pose):
        from Robotic_Arm.rm_robot_interface import rm_force_position_move_t
        self._force_frame=None;self._reference_poses=None;self._force_limits=None
        parameters=settings.sdk_parameters() if hasattr(settings,'sdk_parameters') else dict(settings)
        # A raw SDK-parameter dict may explicitly provide this monitor-only
        # convention. Never pass it to the official struct or reverse its force.
        measured_sign=parameters.pop('measured_force_z_sign',None)
        if hasattr(settings,'effective_measured_force_z_sign'):
            measured_sign=settings.effective_measured_force_z_sign
        if parameters.get('sensor')!=1 or parameters.get('mode')!=1:raise RobotError('原生力控要求六维力、工具坐标系')
        for name in ('control_mode','desired_force','limit_vel'):
            values=parameters.get(name)
            if not isinstance(values,(list,tuple)) or len(values)!=6:raise RobotError('力位透传参数缺少六维'+name)
            if not np.isfinite(values).all():raise RobotError('力位透传参数包含非有限数')
            if max(abs(v) for v in values)>np.finfo(np.float32).max:raise RobotError('力位透传参数超出SDK float范围')
        modes=parameters['control_mode']
        if any(type(v) is not int or v not in (0,1,2,3,4,8) for v in modes):raise RobotError('力控模式编号未获公开协议支持')
        if any(v==8 and i!=2 for i,v in enumerate(modes)):raise RobotError('姿态自适应模式8只适用于工具Z')
        if modes[2]!=8 and 3 in modes[3:] and tuple(modes[3:])!=(3,3,3):
            raise RobotError('旋转轴采用运动模式时Rx/Ry/Rz必须全部设为3')
        if min(parameters['limit_vel'])<=0:raise RobotError('力控速度界限必须为正')
        references=np.ascontiguousarray(reference_pose,dtype=np.float32)
        if references.ndim!=2 or references.shape[1]!=6 or len(references)<2 or not np.isfinite(references).all():
            raise RobotError('力控需要有限float32[N,6] TCP参考位姿')
        minimum=limits.get('contact_min_force_n');maximum=limits.get('contact_max_force_n')
        try:
            limits={**wrench_thresholds(limits), **{k:limits[k] for k in ('max_offset_mm','max_tilt_deg')},
                'contact_timeout_s':limits.get('contact_timeout_s',5.)}
        except (ValueError, KeyError) as error:
            raise RobotError('原生力控边界无效：'+str(error)) from error
        if not all(positive_limit(value) for value in limits.values()):
            raise RobotError('原生力控边界必须为正有限数')
        if 'max_force_n' not in limits and not hasattr(self.lib,'cb_udp_start_force_axes'):
            raise RobotError('原生内核缺少工具力分轴保护，请安装完整更新')
        has_range=minimum is not None or maximum is not None
        if has_range:
            if (not all(positive_limit(v) for v in (minimum,maximum))
                    or not minimum<abs(parameters['desired_force'][2])<maximum<=tool_z_force_limit(limits)):
                raise RobotError('工具Z接触力范围必须满足0<下限<目标力大小<上限≤工具Z力保护上限')
            if measured_sign is None:measured_sign=1 if parameters['desired_force'][2]>0 else -1
            if type(measured_sign) is not int or measured_sign not in (-1,1):
                raise RobotError('原生工具Z力范围需要有效的实测反力方向±1')
            if not hasattr(self.lib,'cb_force_set_z_limit'):
                raise RobotError('原生内核缺少工具Z力范围保护扩展，请安装完整更新；未发送')
        frame=rm_force_position_move_t(flag=0,joint=[0.]*7,follow=self.timing['follow'],trajectory_mode=0,radio=0,**parameters)
        if hasattr(self.lib,'cb_force_set_z_limit'):
            if self.lib.cb_force_set_z_limit(self.context,float(maximum) if has_range else 0.,measured_sign if has_range else 1):
                raise RobotError('原生工具Z力范围保护配置无效；未发送')
        if self.lib.cb_force_set_contact_timeout(self.context,int(limits['contact_timeout_s']*1e9)):
            raise RobotError('力位透传接触时限配置无效')
        limits.update(contact_min_force_n=minimum,contact_max_force_n=maximum)
        self._force_frame=frame;self._reference_poses=references;self._force_limits=limits

    def attach_feedback(self,feedback,samples,tolerance=None):
        if (self._force_frame is None or not isinstance(samples,np.ndarray) or samples.dtype!=np.float32 or
            samples.ndim!=2 or samples.shape[1]!=7 or not samples.flags.c_contiguous or
            len(samples)!=len(self._reference_poses)):
            raise RobotError('力控要求连续float32[N,7]样本与匹配TCP参考')
        self._samples=samples;limits=self._force_limits
        args=(self.context,feedback.socket.fileno(),feedback.client.config.ip.encode('ascii'),
            samples.ctypes.data_as(C.POINTER(C.c_float)),len(samples),self._reference_poses.ctypes.data_as(C.POINTER(C.c_float)))
        bounds=(limits['max_torque_nm'],limits['max_offset_mm']/1000.,np.deg2rad(limits['max_tilt_deg']))
        if 'max_force_n' in limits:
            code=self.lib.cb_udp_start_force(*args,limits['max_force_n'],*bounds)
        else:
            axis_limits=(C.c_double*3)(*(limits[key] for key in TOOL_FORCE_LIMIT_KEYS))
            code=self.lib.cb_udp_start_force_axes(*args,axis_limits,*bounds)
        if code:raise RobotError('力位透传原生UDP接收启动失败：'+str(code))
        self.native_feedback_active=True

    def feedback(self,receipt_ns,settled=False):
        # UDP owns timestamp liveness; caller supplies only endpoint force and
        # Cartesian acceptance. Native additionally requires slow fresh joints.
        with self.guard:
            if self.context:self.lib.cb_feedback(self.context,receipt_ns,int(settled))

    def configure_pose_feedback(self,transform):
        """Freeze the verified rigid conversion before starting the native receiver."""
        matrix=np.asarray(transform,dtype=float)
        if matrix.shape!=(4,4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3],[0,0,0,1]):
            raise RobotError('力位透传回读坐标变换无效')
        values=np.ascontiguousarray(matrix[:3,:4],dtype=np.float64)
        configure=getattr(self.lib,'cb_force_set_feedback_transform',None)
        if configure is None:
            raise RobotError('原生内核缺少TCP回读坐标转换，请安装完整更新')
        configure.argtypes=[C.c_void_p,C.POINTER(C.c_double)]
        configure.restype=C.c_int
        with self.guard:
            if not self.context or configure(self.context,values.ctypes.data_as(C.POINTER(C.c_double))):
                raise RobotError('无法配置原生力位透传回读坐标')

    def configure_contact_guard(self, settings, limits, model, tool, verify_endpoint_position):
        """Give the UDP thread the complete contact policy and encoder geometry."""
        from .force_reference import _steps

        configure=getattr(self.lib,'cb_force_set_contact_policy',None)
        if configure is None or self._force_read_frame is None:
            raise RobotError('原生内核缺少实时接触保护，请安装完整更新')
        steps=_steps(model)
        if steps is None:raise RobotError('力位透传缺少关节正解模型')
        coefficients=[]
        for origin,axis,_ in steps[:-1]:
            coefficients.extend(origin[:3,:].ravel())
            coefficients.extend(axis)
        coefficients.extend((steps[-1][0]@tool)[:3,:].ravel())
        encoder=(C.c_double*117)(*coefficients)
        minimum=limits['contact_min_force_n']
        if minimum is None:minimum=limits['contact_threshold_n']
        endpoint_xy=limits['endpoint_tangential_mm']/1000. if verify_endpoint_position else 0.
        timings=[round(limits[name]*1e9) for name in ('contact_settle_s','lost_contact_s','force_error_timeout_s')]
        configure.argtypes=[C.c_void_p,C.c_double,C.c_double,C.c_double,C.c_int,
            C.c_int64,C.c_int64,C.c_int64,C.c_double,C.POINTER(C.c_double)]
        configure.restype=C.c_int
        with self.guard:
            if not self.context or configure(self.context,settings.target_force_n,minimum,limits['contact_tolerance_n'],
                    settings.effective_measured_force_z_sign,*timings,endpoint_xy,encoder):
                raise RobotError('无法配置原生实时接触与关节正解保护')
        self.native_contact_active=True

    def configure_restriction_guard(self, model, restrictions):
        """Freeze the same Base-frame geometry used by the offline checker."""
        configure=getattr(self.lib,'cb_force_set_restrictions',None)
        if configure is None:
            raise RobotError('原生内核缺少实时环境与包络避碰，请安装完整更新')

        def pose(matrix):
            return [*matrix[:3,3], *matrix[:3,:3].T.ravel()]

        coefficients=[restrictions.clearance]
        for origin,axis,_ in model.steps[:-1]:
            coefficients.extend([*pose(origin),*axis])
        coefficients.extend(pose(model.steps[-1][0]))
        for i,(slot,origin,center,half) in enumerate(zip(
                restrictions.slots,restrictions.origins,restrictions.box_centers,restrictions.box_halves)):
            centered=origin.copy()
            centered[:3,3]+=origin[:3,:3]@center
            exempt=restrictions.names[i] in restrictions.camera_mount_exempt_links
            coefficients.extend([slot,int(exempt),*pose(centered),*half])
        for _,start,end,radius in restrictions.tool_capsules:
            coefficients.extend([start,end,radius])
        for center,radius in zip(restrictions.centers,restrictions.radii):
            coefficients.extend([*center,radius])
        for _,matrix,half in restrictions.environment_boxes:
            coefficients.extend([*pose(matrix), *half])
        for _,matrix,radius,half in restrictions.environment_cylinders:
            coefficients.extend([*pose(matrix), radius, half])
        if restrictions.camera_enabled:
            coefficients.extend([*pose(restrictions.camera_origin), *restrictions.camera_half])
        values=(C.c_double*len(coefficients))(*coefficients)
        configure.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_int64]+[C.c_int]*4
        configure.restype=C.c_int
        with self.guard:
            if not self.context or configure(self.context,values,len(values),len(restrictions.points),
                    len(restrictions.boxes),len(restrictions.cylinders),int(restrictions.camera_enabled)):
                raise RobotError('无法配置原生环境与包络避碰')

    def release_contact(self):
        with self.guard:
            if self.context:self.lib.cb_force_release_contact(self.context)

    def enable_monitor_watchdog(self,timeout_s=.1):
        """Require the force/Cartesian monitor, independently of UDP receiver."""
        if isinstance(timeout_s,bool) or not isinstance(timeout_s,(int,float)) or not np.isfinite(timeout_s) or timeout_s<=0:
            raise RobotError('力控监视线程时限必须为正有限数')
        with self.guard:
            if not self.context or self.lib.cb_force_set_monitor_watchdog(self.context,int(timeout_s*1e9)):
                raise RobotError('力控监视线程时限配置失败')

    def stats(self):
        result=super().stats()
        result['contact_released']=bool(self.lib.cb_force_contact_released(self.context)) if self.context else False
        return result

    @staticmethod
    def _force_feedback_state(out, stamp, status):
        return dict(joint=list(out[:7]),joint_speed_deg_s=list(out[7:14]),pose=list(out[14:20]),
            force={'tool_zero_force_data':list(out[20:26])},
            arm_current_status=('idle','move_through_joint','stop','slow_stop','move_through_force_pose')[status],
            _feedback_monotonic=stamp/1e9,feedback_source='controller_udp_native_force',err={'err':[0]})

    def read_rejected_feedback(self):
        read=self._force_read_rejected_frame
        if read is None:return None
        out=(C.c_double*26)();meta=(C.c_int64*5)()
        with self.guard:
            if not self.context or not read(self.context,out,meta):return None
        state=self._force_feedback_state(out,meta[1],meta[2])
        return dict(error=meta[0],sent_samples=meta[3],contact_released=bool(meta[4]),state=state)

    def read_feedback(self,force=False):
        out=(C.c_double*26)();meta=(C.c_int64*12)()
        read=self._force_read_frame or self.lib.cb_udp_read_force
        code=read(self.context,out,meta)
        if code<0:
            if code==-8:
                trigger=self.read_rejected_feedback()
                if trigger is not None and self._force_limits is not None:
                    violations=wrench_violations(trigger['state']['force']['tool_zero_force_data'],self._force_limits)
                    if violations:
                        raise RobotError('力位透传原生UDP反馈。'+wrench_stop_message(violations))
            reasons={1:'系统报警',2:'关节报警',3:'关节掉使能',4:'运行状态不兼容',5:'运行中停止/暂停',
                7:'原生UDP解析异常',8:'工具补偿力或力矩超限',9:'力补偿位移超限',10:'力补偿姿态偏离超限',
                11:'工具Z归一接触压力超过配置上限（Z分量，不是合力）',
                12:'实测接触力持续低于接触下限',13:'实测力持续超出目标力带',
                14:'控制器回读TCP与实测关节正解不一致',15:'环境禁区或工具/相机包络碰撞'}
            raise RobotError('力位透传原生UDP反馈：'+reasons.get(-code,str(code)))
        if code==0 or (not force and meta[0]==self._last_sequence):
            if not force:time.sleep(.002)
            return None
        self._last_sequence=meta[0]
        state=self._force_feedback_state(out,meta[1],meta[2])
        if self._force_read_frame is not None:state['_force_sent_samples']=meta[3]
        if self.native_contact_active:
            state['_force_contact']=dict(origin=meta[4]/1e9 if meta[4] else None,
                verified=bool(meta[5]),ever=bool(meta[6]),
                stable_since=meta[7]/1e9 if meta[7] else None,target_since=meta[8]/1e9 if meta[8] else None,
                lost_since=meta[9]/1e9 if meta[9] else None,error_since=meta[10]/1e9 if meta[10] else None)
        return state

    def run(self,samples,timeout_s):
        if (not isinstance(samples,np.ndarray) or samples.dtype!=np.float32 or samples.ndim!=2 or
            samples.shape[1]!=7 or not samples.flags.c_contiguous or self._force_frame is None or
            len(samples)!=len(self._reference_poses)):
            raise RobotError('力位透传内核要求连续float32[N,7]与匹配TCP参考')
        self.activate_timing();p=self.timing
        return self.lib.cb_run_force(self.context,self.function,self.handle,samples.ctypes.data_as(C.POINTER(C.c_float)),
            len(samples),p['period_ns'],p['late_ns'],p['min_gap_ns'],p['max_gap_ns'],100_000_000,int(timeout_s*1e9),C.byref(self._force_frame))
