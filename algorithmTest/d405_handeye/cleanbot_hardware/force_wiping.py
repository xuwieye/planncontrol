"""Offline force-wiping preparation. Never imports SDK or sends device commands."""
from dataclasses import asdict,dataclass
import copy
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .client import RobotError,load_program

SCHEMA='cleanbot.force_wiping_draft.v1'
TOOL_Z_FORCE_MOTION=(3,3,4,3,3,3)
SOURCES={
    'stream':'https://develop.realman-robotics.com/robot/apipython/classes/forcePositionControl/',
    'stream_parameters':'https://develop.realman-robotics.com/robot/apipython/struct/forcePositionMove/',
    'parameters':'https://develop.realman-robotics.com/robot/apipython/struct/forcePosition/',
    'case':'https://develop.realman-robotics.com/symbiosis/demo/selfServicePolishing/'}


@dataclass(frozen=True)
class WipingSettings:
    target_force_n:float=5.
    adaptive_posture:bool=True
    tool_z_sign:int=1
    normal_velocity_mm_s:float=5.
    angular_velocity_deg_s:float=5.
    axis_profile:str='legacy'
    measured_force_z_sign:int|None=None

    @property
    def effective_measured_force_z_sign(self):
        """Legacy ``None`` explicitly keeps the previous same-sign contract."""
        return self.tool_z_sign if self.measured_force_z_sign is None else self.measured_force_z_sign

    def expected_measured_force_z(self):
        """Expected signed sensor tool-Z reaction in N, independent of SDK force."""
        self.validate()
        return self.target_force_n*self.effective_measured_force_z_sign

    def validate(self):
        # These are draft parameters, not a hardware-validated operating envelope.
        for name in ('target_force_n','normal_velocity_mm_s','angular_velocity_deg_s'):
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
                raise ValueError(name+'必须为正有限数')
        if type(self.tool_z_sign) is not int or self.tool_z_sign not in (-1,1):
            raise ValueError('SDK下发施压力方向必须为+1或-1')
        if self.measured_force_z_sign is not None and (
                type(self.measured_force_z_sign) is not int or self.measured_force_z_sign not in (-1,1)):
            raise ValueError('实测接触反力方向必须为+1、-1或None（沿用旧行为）')
        if type(self.adaptive_posture) is not bool:raise ValueError('姿态自适应必须为布尔值')
        if self.axis_profile not in ('legacy','z_force_other_spring','xy_motion_z_force_rotation_spring',
                'z_force_other_motion'):
            raise ValueError('未知六轴力控模式组合')

    def sdk_parameters(self):
        self.validate()
        modes=[3,3,8,0,0,0] if self.adaptive_posture else list(TOOL_Z_FORCE_MOTION)
        if self.axis_profile=='z_force_other_spring':modes=[2,2,4,2,2,2]
        elif self.axis_profile=='xy_motion_z_force_rotation_spring':modes=[3,3,4,2,2,2]
        elif self.axis_profile=='z_force_other_motion':modes=list(TOOL_Z_FORCE_MOTION)
        return dict(sensor=1,mode=1,control_mode=modes,
            desired_force=[0.,0.,self.tool_z_sign*self.target_force_n,0.,0.,0.],
            # Physical units per official API2 documentation; no x10/x1000 scaling.
            limit_vel=[self.normal_velocity_mm_s/1000.]*3+[self.angular_velocity_deg_s]*3)


def stream_parameter(settings,joint,frequency_hz,param_type):
    """Construct the official struct only. Caller supplies the SDK type, no handle."""
    from .client import vector
    from .canfd_profile import force_profile
    timing=force_profile(frequency_hz)
    return param_type(flag=0,joint=vector(joint,7,'关节参考'),follow=timing['follow'],
        trajectory_mode=0,radio=0,**settings.sdk_parameters())


def planned_parameter(settings,param_type):
    """Construct the planned MoveL force struct; its start/stop API pair differs."""
    p=settings.sdk_parameters()
    return param_type(p['sensor'],p['mode'],tuple(p['control_mode']),
        tuple(p['desired_force']),tuple(p['limit_vel']))


def make_draft(program,path,settings,contact_phase_indices):
    """Bind original joints and FK brush TCP in current Base. Never authorize motion."""
    from .editor_program import validate
    from .offline_kinematics import Arm
    settings.validate();path=Path(path).resolve();parameters=settings.sdk_parameters()
    adaptive=parameters['control_mode'][2]==8
    original,digest=load_program(path)
    if program!=original:raise RobotError('擦拭准备期间源关节程序变化')
    if original.get('schema')!='cleanbot.editor_joint_program.v1':
        raise RobotError('擦拭准备只接受⑥送入的关节程序；空载/仿真文件不能当接触轨迹')
    indices=list(contact_phase_indices)
    if (not indices or any(type(i) is not int or not 0<=i<len(original['phases']) for i in indices)
            or len(indices)!=len(set(indices))):
        raise ValueError('请明确选择至少一个擦拭接触段；不得把进退场默认当接触段')
    report=validate(original,path)
    tcp_values=np.asarray(report['settings']['tool_tcp_mm_deg'],float)
    tcp=np.eye(4);tcp[:3,3]=tcp_values[:3]/1000.
    tcp[:3,:3]=Rotation.from_euler('xyz',tcp_values[3:],degrees=True).as_matrix()
    arm=Arm(path.parent/'models/physical_model.urdf');phases=[];offset=0
    for sid,phase in enumerate(original['phases']):
        points=[]
        for index,joint in enumerate(phase['waypoints_deg']):
            flange=arm.fk(np.deg2rad(joint));brush=flange@tcp
            points.append(dict(index=index,source_row=offset,joint_reference_deg=copy.deepcopy(joint),
                T_base_from_flange=flange.tolist(),T_base_from_brush_tcp=brush.tolist(),
                brush_pose_m_rad=[*brush[:3,3].tolist(),
                    *Rotation.from_matrix(brush[:3,:3]).as_euler('xyz').tolist()],
                force_axis_base=brush[:3,2].tolist(),
                desired_force_vector_base_n=(brush[:3,2]*settings.target_force_n*settings.tool_z_sign).tolist(),
                expected_measured_force_vector_base_n=(brush[:3,2]*settings.expected_measured_force_z()).tolist()))
            offset+=1
        phases.append(dict(source_phase_index=sid,name=phase['name'],contact=sid in indices,points=points))
    if load_program(path)!=(original,digest):raise RobotError('擦拭准备期间源文件或绑定内容变化')
    return dict(schema=SCHEMA,purpose='offline_force_wiping_preparation',hardware_executable=False,
        hardware_authorized=False,motion_commands_sent=0,
        source_program=str(path),source_program_sha256=digest,model_sha256=report['model_sha256'],
        tool_tcp_mm_deg=tcp_values.tolist(),tool_geometry_mm=copy.deepcopy(report['settings']['tool_geometry_mm']),
        frame='current_robot_base',transform='T_Base_TCP = FK_URDF(q_original) @ T_Flange_TCP',
        extra_base_compensation_applied=False,settings=asdict(settings),
        parameter_status='draft_not_physical_operating_limits',
        sdk_parameters=parameters,phases=phases,original_joint_targets_preserved=True,
        force_control_contract=dict(reference='seven_axis_joint_reference_degrees',
            compensation='controller_internal_force_position',custom_admittance_mbk_implemented=False,
            mode8_requested=adaptive,
            command_tool_z_sign=settings.tool_z_sign,
            measured_force_z_sign=settings.measured_force_z_sign,
            effective_measured_force_z_sign=settings.effective_measured_force_z_sign,
            expected_measured_force_z_n=settings.expected_measured_force_z(),
            spring_equilibrium_tracks_reference=('not_applicable' if settings.axis_profile=='z_force_other_motion'
                else 'not_documented_requires_firmware_test'),
            sdk_units=dict(joint='degree',force='N/Nm',linear_velocity='m/s',angular_velocity='degree/s')),
        force_corrected_joint_targets_precomputed=False,actual_posture_may_change=True,
        proposed_execution_paths={
            'planned_surface':dict(start='rm_set_force_position_new',move='rm_movel',stop='rm_stop_force_position',
                runtime_status='implemented_explicit_single_phase_profile_required_not_commissioned'),
            'force_stream':dict(start='rm_start_force_position_move',move='rm_force_position_move',
                stop='rm_stop_force_position_move',flag=0,
                runtime_status='implemented_force_native_stream_requires_verified_profile_and_explicit_run')},
        readiness=dict(force_sensor_calibration_verified=False,tool_gravity_compensation_verified=False,
            tool_frame_controller_readback_verified=False,force_sign_verified=False,
            mode8_firmware_verified=False,contact_phase_geometry_verified=False,
            max_force_and_displacement_bounds_configured=False,
            approach_contact_retreat_commissioned=False,force_feedback_watchdog_verified=False),
        required_next_steps=['带现用刷头完成六维力传感器标定、工具重量及重心补偿',
            '核对控制器工具TCP与⑤⑥一致，实测工具Z力方向和零点',
            '为接触建立、法向位移、倾角、最大力、接触丢失及退出设定实测边界',
            ('确认固件支持模式8；接入力反馈监视和独立退出逻辑' if adaptive else
                '核实运动轴跟随轨迹参考；接入力反馈监视和独立退出逻辑' if settings.axis_profile=='z_force_other_motion' else
                '核实所选弹簧轴对移动参考的响应；接入力反馈监视和独立退出逻辑'),
            '进场/接触/擦拭/退出逐段联调，不能把原关节几何检查当作力补偿后的路径证明'],
        sources=SOURCES)


def export_draft(draft,path):
    if draft.get('schema')!=SCHEMA or draft.get('hardware_executable') is not False:
        raise ValueError('只允许导出不可执行的擦拭准备方案')
    from trajectory_editor.core import atomic_write
    atomic_write(path,json.dumps(draft,ensure_ascii=False,allow_nan=False,indent=2))
    return dict(path=str(Path(path).resolve()),hardware_executable=False,
        points=sum(len(p['points']) for p in draft['phases']),
        contact_phases=[p['name'] for p in draft['phases'] if p['contact']],motion_commands_sent=0)
