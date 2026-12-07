"""Offline official IK with explicit target bounds; never grants hardware approval."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.spatial.transform import Rotation
from calib.trajectory_document import load_geometry_document,flange_payload
from trajectory_editor.core import atomic_write
from calib.ik_constraints import solve_points,spec_for
from calib.joint_preference import refine_seed


class OfficialBackend:
    def __init__(self,root,settings,cancel=None,*,check_ground=True,restriction_config=None,point_cloud_scene=None):
        from Robotic_Arm.rm_robot_interface import (Algo,rm_robot_arm_model_e,rm_force_type_e,
            rm_inverse_kinematics_params_t,rm_tool_sphere_t)
        from cleanbot_hardware.offline_kinematics import Arm
        self.params_type=rm_inverse_kinematics_params_t
        self.arm=Arm(root/'physical_model.urdf')
        self.low,self.high=np.rad2deg(self.arm.limits).T
        self.algo=Algo(rm_robot_arm_model_e.RM_MODEL_RXR75II_E,rm_force_type_e.RM_MODEL_RM_ISF_E)
        self.cancel=cancel;self.checked=0
        self.ground=self.point_cloud=None
        from cleanbot_hardware.board_plan import GroundModel
        if check_ground:
            self.ground=GroundModel(root/'model_bounds.json',settings['base_installation_pose_mm_deg'],
                                    settings['tool_geometry_mm'])
        from cleanbot_hardware.restriction_points import RestrictionModel,empty_config
        self.restrictions=RestrictionModel(root,restriction_config if restriction_config is not None else empty_config(),settings['tool_geometry_mm'])
        from cleanbot_hardware.tool_model import install_tool_envelope
        self.tool_envelope=install_tool_envelope(self.algo,rm_tool_sphere_t,settings['tool_geometry_mm'])
        if point_cloud_scene is not None:
            from cleanbot_hardware.point_cloud_collision import PointCloudCollision
            self.point_cloud = PointCloudCollision(self.restrictions,point_cloud_scene)

    def solve(self,seed,matrix):
        pose=[*matrix[:3,3].tolist(),*Rotation.from_matrix(matrix[:3,:3]).as_euler('xyz').tolist()]
        return self.algo.rm_algo_inverse_kinematics(self.params_type(q_in=seed.tolist(),q_pose=pose,flag=1))

    def fk(self,q):
        from utils.transforms import pose_to_matrix
        return pose_to_matrix(list(self.algo.rm_algo_forward_kinematics(q.tolist())))

    def preferred_seed(self,q,target,previous,initial,policy,stop):
        return refine_seed(self.arm,q,target,previous,initial,policy,self.low,self.high,stop)

    def check_state(self,q):
        self.checked+=1
        margins=np.minimum(q-self.low,self.high-q)
        if margins.min()<3.2:
            i=int(np.argmin(margins));side='下' if q[i]-self.low[i]<self.high[i]-q[i] else '上'
            error=ValueError(f'J{i+1}={q[i]:.3f}°，距{side}限位仅{margins[i]:.3f}°，不足3.2°；范围[{self.low[i]:.3f}, {self.high[i]:.3f}]°')
            error.check_detail={'kind':'joint_limit_margin','joint':i+1,'value_deg':float(q[i]),
                'low_deg':float(self.low[i]),'high_deg':float(self.high[i]),'margin_deg':float(margins[i]),'required_deg':3.2}
            raise error
        code=self.algo.rm_algo_safety_robot_self_collision_detection(q.tolist())
        if code!=0:raise ValueError('官方算法报告自碰撞/工具碰撞/限位，返回码 '+str(code))
        if self.ground is not None:self.ground.check(q)
        self.restrictions.check_state(q)
        if getattr(self,'point_cloud',None) is not None:self.point_cloud.check_state(q)

    def point_cloud_sample_count(self,derivative_bound_deg):
        return self.point_cloud.sample_count(derivative_bound_deg) if getattr(self,'point_cloud',None) is not None else 1

    def check_edge(self,a,b,*,check_singularity=False):
        from cleanbot_hardware.board_plan import densify
        if check_singularity:
            from cleanbot_hardware import rxr75_singularity
        samples=densify([a,b],.15)
        count=self.point_cloud_sample_count(np.asarray(b)-np.asarray(a))
        if count+1>len(samples):samples=np.linspace(a,b,count+1)
        for index,sample in enumerate(samples):
            if self.cancel and self.cancel():raise ValueError('离线逆解已取消，未运动')
            try:
                if check_singularity:rxr75_singularity.check_state(self.algo,sample)
                self.check_state(sample)
            except ValueError as error:
                detail=getattr(error,'check_detail',{}).copy()
                detail.update(edge_sample=index,edge_samples=len(samples),edge_fraction=index/max(1,len(samples)-1))
                error.check_detail=detail
                location='起点' if index==0 else '终点' if index==len(samples)-1 else f'中间{100*detail["edge_fraction"]:.1f}%'
                error.args=(f'相邻连线{location}未通过：'+str(error),)
                raise


def audit_scope(options):
    check_ground=options.get('check_ground',True)
    if type(check_ground) is not bool:raise ValueError('check_ground必须为布尔值，不接受隐式跳过检查')
    return {'ground_checked':check_ground,'environment_checked':False,
        'restriction_points_checked':False,'point_cloud_collision_checked':False,
        'kinematics_only':not check_ground,'joint_limits_checked':True,
        'self_tool_collision_checked':True,'adjacent_joint_segments_checked':True}


def audit_geometry(path,data_root,settings,seed,output,progress=None,cancel=None,options=None,*,
                   reuse_rows=None,verify_rows=None,registration_seed_report=None,candidate_rows=None):
    """No controller handle or network operations. All output remains unapproved."""
    started=perf_counter()
    from calib.reference_registration import validate_rigid_matrix
    path=Path(path);options=dict(options or {});scope=audit_scope(options)
    point_only=options.get('point_only',False)
    if type(point_only) is not bool:raise ValueError('逐点求解模式必须是布尔值')
    if registration_seed_report is not None and (not point_only or reuse_rows is not None or verify_rows is not None):
        raise ValueError('配准复用用于当前轨迹的逐点逆解')
    if point_only:
        scope.update(adjacent_joint_segments_checked=False,point_only=True)
    source_digest=hashlib.sha256(path.read_bytes()).hexdigest()
    doc=load_geometry_document(path);payload=flange_payload(doc)
    if payload['base_frame']!='current_robot_base':
        raise ValueError('轨迹仍在采图Base；先在⑥转换到当前Base，不可直接套当前关节种子')
    actual_tcp=[v*1000 for v in payload['settings']['tcp_pose'][:3]]+np.rad2deg(payload['settings']['tcp_pose'][3:]).tolist()
    if not np.allclose(actual_tcp,settings['tool_tcp_mm_deg'],atol=1e-6):
        raise ValueError('几何轨迹TCP与工具参数不同；请核对⑥轨迹和实际工具，不自动改写')
    from cleanbot_hardware.tool_model import normalize_tool
    if normalize_tool(settings['tool_geometry_mm'])!=payload['settings']['tool_geometry_mm']:
        raise ValueError('几何轨迹的工具实体尺寸与IK参数不同；请在⑥应用尺寸后重新保存/逆解')
    values=payload.get('base_position_compensation',{}).get('T_capture_base_from_current_base')
    if values is None:raise ValueError('几何文件缺少采图Base←当前Base溯源，不能猜测')
    validate_rigid_matrix(values)
    # ⑥ already applied the transform; no second hidden ⑧ displacement comparison.
    constraints,_=spec_for(doc)
    from cleanbot_hardware.editor_program import CONTINUOUS_IK_MODE, geometry_max_segment_step_deg, model_hashes
    solve=solve_points
    solver_options={}
    if options.get('solve_mode')==CONTINUOUS_IK_MODE:
        from calib.continuous_ik import solve_continuous
        from cleanbot_hardware.rxr75_singularity import MAX_SEGMENT_STEP_DEG, validate_max_segment_step_deg
        solve=solve_continuous
        saved_limit=geometry_max_segment_step_deg(payload)
        step_limit=validate_max_segment_step_deg(options.get(
            'max_segment_step_deg',MAX_SEGMENT_STEP_DEG if saved_limit is None else saved_limit))
        if saved_limit is not None and saved_limit!=step_limit:
            raise ValueError('轨迹保存的段内关节步差上限与本次连续重解设置不同')
        options['max_segment_step_deg']=step_limit
        solver_options={'max_segment_step_deg':step_limit,'retry_target':options.get('retry_target'),
            'reuse_rows':reuse_rows,'point_only':point_only,'verify_rows':verify_rows,
            'candidate_rows':candidate_rows,'optimize_path':options.get('optimize_path',False)}
    elif point_only or reuse_rows is not None or verify_rows is not None or candidate_rows is not None:
        raise ValueError('逐点求解、局部重逆解和现有解路径测试使用连续逆解模式')
    checked_models=model_hashes(data_root)
    from cleanbot_hardware.restriction_points import normalize_config,empty_config,config_digest
    restrictions=normalize_config(payload.get('restriction_config',empty_config()))
    from cleanbot_hardware.point_cloud_collision import (
        ASSET,file_sha256,geometry_reference,record_cloud_check,snapshot_reference,
    )
    cloud_mode=options.get('point_cloud_mode','automatic')
    if cloud_mode not in ('automatic','manual','disabled'):
        raise ValueError('未知配准点云检查方式')
    cloud_path=Path(output).parent/ASSET
    cloud_pending=False
    if cloud_mode in ('manual','disabled'):
        cloud_pending=not point_only and cloud_mode=='manual' and geometry_reference(payload) is not None
        cloud_points=cloud_record=None
    else:
        if progress and payload.get('reference_cloud'):progress(0,'读取配准参考云，转换到当前Base并建立碰撞索引')
        cloud_points,cloud_record=snapshot_reference(payload,path,cloud_path,cancel)
    if registration_seed_report is not None:
        from calib.registration_ik import prepare
        solver_options['registered_seed']=prepare(registration_seed_report,path,payload,constraints,
                                                  checked_models,cloud_record,cancel)
    backend=OfficialBackend(Path(data_root),settings,cancel,check_ground=scope['ground_checked'],
        restriction_config=restrictions,point_cloud_scene=cloud_points)
    solve_started=perf_counter()
    report=solve(payload,seed,backend,constraints,budget=options.get('budget',64),
        multiple_seeds=options.get('multiple_seeds',False),progress=progress,cancel=cancel,
        joint_preference=options.get('joint_preference'),**solver_options)
    solve_finished=perf_counter()
    if hashlib.sha256(path.read_bytes()).hexdigest()!=source_digest:raise ValueError('检查期间源文件变化，结果作废')
    if model_hashes(data_root)!=checked_models:raise ValueError('检查期间模型变化，结果作废')
    restriction_check=backend.restrictions.summary()
    scope.update(restriction_points_checked=restriction_check['enabled'])
    if cloud_record is not None:
        if file_sha256(cloud_path)!=cloud_record['asset_sha256']:raise ValueError('检查期间点云快照变化，结果作废')
    if 'camera_enabled' in restriction_check:
        scope.update(camera_collision_checked=restriction_check['camera_enabled'],environment_boxes_checked=restriction_check['enabled_box_count']>0)
    if 'enabled_cylinder_count' in restriction_check:
        scope['environment_cylinders_checked']=restriction_check['enabled_cylinder_count']>0
    if report.get('search_mode')==CONTINUOUS_IK_MODE:
        continuous=report['continuous_validation']
        scope.update(singularity_checked=continuous['passed'],
                     continuous_interpolation_checked=(continuous['interpolation'] or {}).get('passed',False),
                     seed_to_first_checked=False)
    report.update(schema='cleanbot.authored_geometry_ik_audit.v2',source=str(path),source_sha256=source_digest,
        restriction_config=restrictions,restriction_config_sha256=config_digest(restrictions),restriction_check=restriction_check,
        controller_connected=False,checked_states=backend.checked,audit_step_deg=None if point_only else .15,settings=settings,
        model_sha256=checked_models,tool_envelope=backend.tool_envelope,
        seed_source=options.get('seed_source','caller_supplied_joint_reference'),
        search_options=options,check_scope=scope,execution_ready=False,
        limitations=['未被参考云和模型覆盖的障碍（如底盘/支架/线缆）不参与检查；相机仅按已启用包络检查','未验证负载、动力学、速度与停止',
            '相邻关节点用关节直线采样检查；连续重解还检查一条参考曲线。不自动绕障，也不等于实机碰撞保护',
            '手动/缓存种子不是独立实机起点证明；缺少经现场核对的完整进退场/返回路径'],
        next=('本次仅解空间分析：未检查地面，结果只用于编辑与诊断，不作为真机交接许可。' if scope['kinematics_only'] else
            '整条IK/FK与模型路径检查通过后，可在⑥送⑧；⑧复用关节解及来源参数，实际起点/反馈/现场确认仍必需，不自动运动'))
    if point_only:
        report['limitations']=['检查各候选的单点姿态。相邻连线、奇异路径和插值由路径测试复核；送⑧须使用通过路径测试的结果。']
        report['next']=('处理未通过的点，再执行路径测试。' if report['failures'] else
                        '逐点求解与单点检查通过。可应用候选到编辑器预览，或点击“用当前解做路径测试”。')
    elif scope['kinematics_only']:
        report['limitations'].insert(0,'按用户选择跳过地面检查；不构成完整执行路径检查，不授予真机交接许可')
    if not point_only and report.get('search_mode')==CONTINUOUS_IK_MODE:
        report['limitations'][-1]='输入种子仅供求解；首个通过检查的关节点是程序起点，实际进退场需另行检查'
        report['limitations'].append('奇异检查覆盖名义关节目标、邻点范围及离线参考插值；不验证实机力控补偿后的位形')
    if cloud_record is not None:
        record_cloud_check(report,cloud_record,backend.point_cloud.checked_states)
    if cloud_mode=='disabled':
        report['point_cloud_review']={'status':'disabled'}
        report['limitations'].append('操作员关闭了配准参考点云检查；不代表工作环境无碰撞。')
    elif cloud_pending:
        report['point_cloud_review']={'status':'pending'}
        report['next']='本次未检查配准点云；得到完整关节路径后，请手动点击“检查配准点云”，通过后才可交接⑧。'
    finished=perf_counter()
    report.setdefault('timing',{}).update(preparation_seconds=solve_started-started,
        finalization_seconds=finished-solve_finished,audit_wall_seconds=finished-started)
    atomic_write(output,json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return report
