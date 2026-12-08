"""⑥ -> ⑧ joint-only handoff. No connection, authorization or coordinate conversion.

The bundle records the actual offline check scope, NOT an invented FCL/site review.
Actual-device preflight and the operator's site/identity/motion confirmations remain.
"""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import time
import uuid
import numpy as np

SCHEMA='cleanbot.editor_joint_program.v1'
PROFILE='editor_checked_movej_stop.v1'
ASSETS=('physical_model.urdf','model_bounds.json')
REPORT_SCHEMA='cleanbot.authored_geometry_ik_audit.v2'
CONTINUOUS_IK_MODE='continuous_local_guarded'
SAMPLED_PATH_SKIPPED='operator_disabled'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_hashes(root):return {name:digest(Path(root)/name) for name in ASSETS}


def station(payload):
    from calib.reference_registration import validate_rigid_matrix
    d=np.asarray(payload['base_position_compensation']['T_capture_base_from_current_base'],float)
    validate_rigid_matrix(d)
    return [float(d[0,3]*1000),float(d[1,3]*1000),float(np.rad2deg(np.arctan2(d[1,0],d[0,0])))]


def max_segment_step_deg(report):
    """Read the checked path limit. Reports predating the setting used 15 degrees."""
    from . import rxr75_singularity as singular
    options=report.get('search_options',{})
    if not isinstance(options,dict):
        raise ValueError('⑥报告的搜索配置无效')
    return singular.validate_max_segment_step_deg(options.get('max_segment_step_deg',singular.MAX_SEGMENT_STEP_DEG))


def geometry_max_segment_step_deg(payload):
    seed_settings=payload.get('ik_seed_settings')
    if isinstance(seed_settings,dict) and 'max_segment_step_deg' in seed_settings:
        from . import rxr75_singularity as singular
        return singular.validate_max_segment_step_deg(seed_settings['max_segment_step_deg'])
    return None


def require_handoff_scope(report,*,skip_sampled_path=False):
    if type(skip_sampled_path) is not bool:
        raise ValueError('路径采样检查开关必须是布尔值')
    point_only=report.get('verification_mode')=='point_only'
    if point_only and not skip_sampled_path:
        raise ValueError('请先在⑥使用当前关节解完成路径测试，再送⑧')
    if skip_sampled_path and not point_only:
        raise ValueError('关闭路径采样仅适用于⑥逐点检查报告')
    scope=report.get('check_scope',{})
    from .point_cloud_collision import cloud_check_disabled
    cloud_review=report.get('point_cloud_review')
    if not cloud_check_disabled(report) and cloud_review is not None and (not isinstance(cloud_review,dict)
            or cloud_review.get('status')!='passed'
            or scope.get('point_cloud_collision_checked') is not True
            or not report.get('point_cloud_check')):
        raise ValueError('配准点云避碰尚未通过；请回⑥完成检查，未送⑧')
    required=('ground_checked','joint_limits_checked','self_tool_collision_checked')
    if scope.get('kinematics_only') is not False or not all(scope.get(k) is True for k in required):
        raise ValueError('本次为解空间分析或报告未记录完整模型检查范围；跳过地面/环境检查的结果不能直接作为真机交接许可。请用真实底座/地面模型完成路径检查')
    if skip_sampled_path:
        from . import rxr75_singularity as singular
        result=report.get('continuous_validation')
        points=report.get('points')
        if (report.get('search_mode')!=CONTINUOUS_IK_MODE or scope.get('point_only') is not True
                or scope.get('adjacent_joint_segments_checked') is not False
                or scope.get('singularity_checked') is not False
                or scope.get('continuous_interpolation_checked') is not False
                or not isinstance(result,dict) or result.get('policy')!=singular.POLICY
                or result.get('angle_margin_deg')!=singular.ANGLE_MARGIN_DEG
                or result.get('sdk_min_singular_value')!=singular.SDK_MIN_SINGULAR_VALUE
                or result.get('max_segment_step_deg')!=max_segment_step_deg(report)
                or result.get('passed') is not False or result.get('interpolation') is not None
                or result.get('checked_adjacent_edges')!=0 or result.get('ik_missing_points')!=0
                or type(points) is not int or points<=0 or report.get('point_checked_points')!=points
                or report.get('audit_step_deg') is not None
                or not isinstance(report.get('restriction_config'),dict)):
            raise ValueError('关闭路径采样仍需要完整且通过的⑥逐点检查报告')
        return
    if scope.get('adjacent_joint_segments_checked') is not True:
        raise ValueError('⑥尚未完成相邻关节连线检查')
    if report.get('search_mode')==CONTINUOUS_IK_MODE or 'continuous_validation' in report:
        from . import rxr75_singularity as singular
        result=report.get('continuous_validation')
        curve=result.get('interpolation') if isinstance(result,dict) else None
        points=report.get('points',0)
        if (not isinstance(result,dict) or not isinstance(curve,dict) or type(points) is not int or points<=0 or
                scope.get('singularity_checked') is not True or scope.get('continuous_interpolation_checked') is not True or
                result.get('policy')!=singular.POLICY or result.get('passed') is not True or
                result.get('angle_margin_deg')!=singular.ANGLE_MARGIN_DEG or
                result.get('sdk_min_singular_value')!=singular.SDK_MIN_SINGULAR_VALUE or
                result.get('ik_missing_points')!=0 or result.get('checked_adjacent_edges')!=points-1 or
                type(result.get('max_segment_step_deg')) not in (int,float) or
                result['max_segment_step_deg']!=max_segment_step_deg(report) or
                curve.get('passed') is not True or curve.get('total_curve_edges')!=points-1 or
                (points>1 and (type(curve.get('checked_curve_samples')) is not int or curve['checked_curve_samples']<points))):
            raise ValueError('⑥连续重解尚有无解/奇异或插值检查未通过；请查看报告中的段号、点号和原因')
    elif report.get('constraints',{}).get('max_segment_step_deg_by_point'):
        raise ValueError('轨迹已设置逐点步差上限；请先在⑥完成连续重解和路径检查，再送⑧')


def _phases(rows):
    phases=[]
    for row in rows:
        name='segment_'+str(row['segment']+1)
        if not phases or phases[-1]['name']!=name:phases.append({'name':name,'waypoints_deg':[]})
        phases[-1]['waypoints_deg'].append(copy.deepcopy(row['joint_deg']))
    return phases


def _require_report_points(report,skip_sampled_path):
    count=report.get('points');rows=report.get('rows')
    if (report.get('geometric_checks_passed') is not (not skip_sampled_path) or report.get('failures')!=[]
            or type(count) is not int or count<=0 or report.get('ik_points')!=count
            or not isinstance(rows,list) or len(rows)!=count
            or any(not isinstance(row,dict) or row.get('ik_ok') is not True
                or row.get('point_checked') is not True or row.get('edge_checked') is not (not skip_sampled_path)
                for row in rows)):
        raise ValueError(f'⑥检查未通过或报告不完整：IK {report.get("ik_points")}/{count}；'
            +'失败详情='+json.dumps(report.get('failures'),ensure_ascii=False)
            +'；请先在⑥修正，未导出执行程序')


def _handoff_report(path,*,skip_sampled_path=False):
    report=json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(report,dict) or report.get('schema')!=REPORT_SCHEMA:
        raise ValueError('不是⑥生成的IK检查报告；请导入 joint_program.json 或⑥的 ik_report.json')
    require_handoff_scope(report,skip_sampled_path=skip_sampled_path)
    if report.get('controller_connected') is not False or report.get('physical_motion_sent') is not False:
        raise ValueError('不是离线检查报告')
    _require_report_points(report,skip_sampled_path)
    return report


def resolve_report_program(report_path,data_root):
    """Offline import adapter, not an executor or an authorization shortcut.

    Resolve only bundles bound to these exact report bytes, never a "latest"
    program from another run. A packaged report remains portable with its bundle.
    With no bundle, use the normal exporter and its unchanged full validation.
    """
    report_path=Path(report_path).resolve();report=_handoff_report(report_path)
    report_sha=digest(report_path)
    if report.get('model_sha256')!=model_hashes(data_root):
        raise ValueError('检查模型变化或旧报告缺少绑定，请在⑥重新逆解；未加载旧程序')
    root=report_path.parent
    candidates=[root/'joint_program.json',*sorted(root.glob('execution_*/joint_program.json'))]
    matched_errors=[]
    from .client import load_program
    for candidate in candidates:
        if not candidate.is_file():continue
        if not candidate.resolve().is_relative_to(root):
            raise ValueError('报告关联程序越过当前检查目录；拒绝解析')
        try:program=json.loads(candidate.read_text(encoding='utf-8'))
        except (OSError,ValueError):continue
        if not isinstance(program,dict):continue
        evidence=program.get('evidence')
        if not isinstance(evidence,dict) or evidence.get('report_sha256')!=report_sha:continue
        try:
            # Includes bound report/source/model hashes, full rows, independent
            # FK and exact target/start order, plus low-level program restrictions.
            program,_=load_program(candidate)
            if digest(report_path)!=report_sha:raise ValueError('解析期间IK报告已改变，请重新导入')
        except (OSError,ValueError,TypeError,KeyError,RuntimeError) as error:
            matched_errors.append(str(candidate)+': '+str(error));continue
        return candidate.resolve(),{'report':str(report_path),'report_sha256':report_sha,
            'joint_program':str(candidate.resolve()),'points':report['points'],
            'resolution':'existing_bound_program','physical_motion_sent':False}
    if matched_errors:
        raise ValueError('本报告关联的关节程序校验失败；不会改用其他历史程序或覆盖检查包：\n'+'\n'.join(matched_errors))
    path=export(report_path,data_root)
    if digest(report_path)!=report_sha:
        raise ValueError('导出期间IK报告已改变，请重新检查并导入；未加载程序')
    return path.resolve(),{'report':str(report_path),'report_sha256':report_sha,
        'joint_program':str(path.resolve()),'points':report['points'],
        'resolution':'exported_checked_report','physical_motion_sent':False}


def _asset(root,name,expected):
    name=Path(name)
    if name.is_absolute() or '..' in name.parts:raise ValueError('检查包不允许绝对/上级引用')
    path=(root/name).resolve()
    if not path.is_relative_to(root.resolve()) or digest(path)!=expected:
        raise ValueError('检查包内容变化或缺失：'+str(name))
    return path


def _source_restrictions(path):
    """Inspect original bytes, not flange_payload's backwards-compatible defaults."""
    data=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    metadata=data.get('metadata',{}) if isinstance(data,dict) else {}
    template=metadata.get('geometry_template',{}) if isinstance(metadata,dict) else {}
    containers=[item for item in (data,metadata,template) if isinstance(item,dict)]
    found=[item['restriction_config'] for item in containers if 'restriction_config' in item]
    from .restriction_points import normalize_config,config_digest,empty_config
    if not found:return False,empty_config()
    normalized=[normalize_config(item) for item in found]
    if any(item!=normalized[0] for item in normalized[1:]):
        raise ValueError('几何源内存在不一致的限制点配置；请在⑥重新保存')
    for item in containers:
        if 'restriction_config_sha256' in item and item['restriction_config_sha256']!=config_digest(normalized[0]):
            raise ValueError('几何源限制点配置摘要不一致')
    return True,normalized[0]


def restriction_binding(source,report,model_root,program=None):
    """Validate frozen source/report/program obstacle configuration, offline only.

    Old bundles without restriction fields keep their old meaning (no configured
    spheres, not automatic point-cloud avoidance). A new audit of such an old
    source may explicitly bind only the *empty* configuration; it cannot invent
    or silently discard a nonempty configuration.
    """
    from .restriction_points import normalize_config,config_digest,empty_config,RestrictionModel
    source_has,source_config=_source_restrictions(source)
    keys=('restriction_config','restriction_config_sha256','restriction_check')
    report_has=any(key in report for key in keys)
    program_has=program is not None and any(key in program for key in keys)
    if not source_has and not report_has and not program_has:return None
    if 'restriction_config' not in report or 'restriction_config_sha256' not in report:
        raise ValueError('源文件已有限制点，但IK报告未完整绑定限制点配置；请重新逆解检查')
    config=normalize_config(report['restriction_config']);sha=config_digest(config)
    if report['restriction_config_sha256']!=sha:
        raise ValueError('IK报告限制点配置摘要不一致')
    if source_has:
        if config!=source_config:raise ValueError('源文件与IK报告限制点配置不一致；旧报告不能交接新限制点')
    elif config!=empty_config():
        raise ValueError('IK报告含非空限制点，但几何源未绑定限制点配置')
    if program is not None:
        if 'restriction_config' not in program or 'restriction_config_sha256' not in program:
            raise ValueError('⑧关节程序丢失限制点配置或摘要，拒绝静默丢弃禁入区')
        if normalize_config(program['restriction_config'])!=config or program['restriction_config_sha256']!=sha:
            raise ValueError('⑧关节程序与⑥报告限制点配置不一致')
    expected=RestrictionModel(model_root,config,report['settings']['tool_geometry_mm']).summary()
    summary=report.get('restriction_check')
    if not isinstance(summary,dict) or any(summary.get(key)!=value for key,value in expected.items()):
        raise ValueError('IK报告限制点检查摘要缺失/不一致：模型、工具、坐标系、配置或检查范围不匹配')
    scope=report.get('check_scope',{})
    if (type(scope.get('restriction_points_checked')) is not bool
            or scope['restriction_points_checked'] is not expected['enabled']
            or type(scope.get('point_cloud_collision_checked')) is not bool):
        raise ValueError('IK报告限制点检查范围缺失或不一致；限制点和点云分别绑定')
    if ('enabled_cylinder_count' in expected
            and scope.get('environment_cylinders_checked') is not (expected['enabled_cylinder_count']>0)):
        raise ValueError('IK报告圆柱禁区检查范围缺失或不一致')
    active_count=(expected['enabled_point_count']+expected.get('enabled_box_count',0)
        +expected.get('enabled_cylinder_count',0)+int(expected.get('camera_enabled',False)))
    if expected['enabled'] and active_count<=0:
        raise ValueError('已启用的限制区域没有经过检查')
    if program is not None and 'restriction_check' in program:
        if not isinstance(program['restriction_check'],dict) or any(program['restriction_check'].get(key)!=value for key,value in expected.items()):
            raise ValueError('⑧关节程序限制点检查摘要与⑥不一致')
    return {'restriction_config':copy.deepcopy(config),'restriction_config_sha256':sha,
        'restriction_check':copy.deepcopy(summary)}


def validate(program,path):
    """Recheck every source/row/edge/model binding on import and again before dispatch."""
    if program.get('schema')!=SCHEMA or program.get('execution_profile')!=PROFILE:
        raise ValueError('未知⑥关节程序格式')
    if program.get('purpose')!='hardware_motion' or program.get('model')!='RXR75II':
        raise ValueError('⑥程序用途/机械臂型号错误')
    if program.get('environment_profile')!='operator_verified_site' or program.get('hardware_authorized') is not False:
        raise ValueError('⑥导出不能自动授予运动/现场授权')
    skip_sampled_path='sampled_path_policy' in program
    if skip_sampled_path and program['sampled_path_policy']!=SAMPLED_PATH_SKIPPED:
        raise ValueError('关节程序的路径采样设置无效')
    root=Path(path).resolve().parent;b=program['evidence']
    report_path=_asset(root,b['report'],b['report_sha256'])
    source=_asset(root,b['geometry'],b['geometry_sha256'])
    report=json.loads(report_path.read_text(encoding='utf-8'))
    require_handoff_scope(report,skip_sampled_path=skip_sampled_path)
    if report.get('schema')!='cleanbot.authored_geometry_ik_audit.v2' or report.get('source_sha256')!=digest(source):
        raise ValueError('IK报告与几何源文件不绑定')
    if report.get('controller_connected') is not False or report.get('physical_motion_sent') is not False:
        raise ValueError('不是离线检查报告')
    if skip_sampled_path:
        _require_report_points(report,skip_sampled_path)
    elif report.get('geometric_checks_passed') is not True or report.get('failures'):
        raise ValueError('⑥尚有逆解/端点/关节连线检查失败，不得生成执行程序')
    if (not skip_sampled_path and report.get('audit_step_deg',1)>.15) or not report.get('model_sha256'):
        raise ValueError('报告缺少检查步长或模型绑定；请在更新后的⑥重新逆解')
    if set(report['model_sha256'])!=set(ASSETS):raise ValueError('模型绑定不完整')
    for name,expected in report['model_sha256'].items():_asset(root,'models/'+name,expected)
    from calib.trajectory_document import load_geometry_document,flange_payload
    from calib.ik_constraints import candidate_matrix,validate_spec,validate_step_overrides,vector
    from scipy.spatial.transform import Rotation
    payload=flange_payload(load_geometry_document(source))
    if payload['base_frame']!='current_robot_base':raise ValueError('⑥轨迹必须已经转换至当前Base')
    if not np.allclose(program.get('base_xyyaw_mm_deg'),station(payload),atol=1e-7):raise ValueError('程序站位溯源不等于⑥几何源')
    items=[(sid,index,item) for sid,s in enumerate(payload['segments']) for index,item in enumerate(s['poses'])]
    rows=report.get('rows',[])
    if not items or len(rows)!=len(items) or report.get('points')!=len(items) or report.get('ik_points')!=len(items):raise ValueError('报告点数不完整')
    counts=[len(s['poses']) for s in payload['segments']]
    spec=validate_spec(report['constraints'],counts)
    override_key='max_segment_step_deg_by_point'
    step_overrides=spec.get(override_key,{})
    if step_overrides!=payload['ik_constraints'].get(override_key,{}):
        raise ValueError('几何源的逐点步差上限与⑥检查报告不一致')
    tcp=np.eye(4);values=payload['settings']['tcp_pose']
    tcp[:3,:3]=Rotation.from_euler('xyz',values[3:]).as_matrix();tcp[:3,3]=values[:3]
    settings=report['settings'];actual_tcp=[*(np.array(values[:3])*1000),*np.rad2deg(values[3:])]
    if not np.allclose(actual_tcp,settings['tool_tcp_mm_deg'],atol=1e-6):raise ValueError('源轨迹与检查TCP不同')
    from .tool_model import normalize_tool,tool_envelope
    if payload['settings']['tool_geometry_mm']!=normalize_tool(settings['tool_geometry_mm']):
        raise ValueError('源轨迹与IK报告的工具实体尺寸不同；请重新逆解')
    if 'tool_envelope' in report and report['tool_envelope']!=tool_envelope(settings['tool_geometry_mm']):
        raise ValueError('IK报告的工具包络与实体尺寸不匹配')
    if program.get('tool_tcp_mm_deg')!=settings['tool_tcp_mm_deg'] or program.get('tool_geometry_mm')!=settings['tool_geometry_mm'] or program.get('base_installation_pose_mm_deg')!=settings['base_installation_pose_mm_deg']:
        raise ValueError('程序模型参数不是⑥检查时的唯一参数')
    restriction_binding(source,report,root/'models',program)
    from .point_cloud_collision import check_binding
    scene=check_binding(payload,report,b)
    if scene is not None:_asset(root,scene['path'],scene['sha256'])
    from cleanbot_hardware.offline_kinematics import Arm
    arm=Arm(root/'models/physical_model.urdf');previous=vector(report['seed_joint_deg'],7,'种子')
    if np.min(np.minimum(np.deg2rad(previous)-arm.limits[:,0],arm.limits[:,1]-np.deg2rad(previous)))<np.deg2rad(3.19):
        raise ValueError('种子起点超出模型裕量')
    expected=[]
    continuous=report.get('continuous_validation')
    if ('kinematic_validation' in program) != (continuous is not None):
        raise ValueError('程序奇异位检查标记与绑定报告不一致')
    if continuous is None and ('max_segment_step_deg' in program or override_key in program or step_overrides):
        raise ValueError('程序段内步差上限缺少绑定的连续检查报告')
    if continuous is not None:
        from . import rxr75_singularity as singular
        if program['kinematic_validation']!=singular.POLICY:
            raise ValueError('程序奇异位检查版本与绑定报告不一致')
        step_limit=max_segment_step_deg(report)
        geometry_limit=geometry_max_segment_step_deg(payload)
        if geometry_limit is not None and geometry_limit!=step_limit:
            raise ValueError('几何源的段内步差上限与⑥检查报告不一致')
        if ('max_segment_step_deg' in program or 'max_segment_step_deg' in report.get('search_options',{})):
            checked_limit=singular.validate_max_segment_step_deg(program.get('max_segment_step_deg'))
            if checked_limit!=step_limit:
                raise ValueError('⑧关节程序段内步差上限与⑥检查报告不一致')
        if (validate_step_overrides(continuous.get(override_key,{}),counts)!=step_overrides or
                validate_step_overrides(program.get(override_key,{}),counts)!=step_overrides):
            raise ValueError('⑧关节程序逐点步差上限与⑥连续检查不一致')
    for row,(sid,index,item) in zip(rows,items):
        if (row.get('segment')!=sid or row.get('index')!=index
                or not all(row.get(k) is True for k in ('ik_ok','point_checked'))
                or row.get('edge_checked') is not (not skip_sampled_path)):
            raise ValueError('存在漏点/失败端点/未检查连线')
        nominal=np.asarray(item['T_base_from_flange']);delta=vector(row['offset_xyz_mm_rpy_deg'],6,'偏差')
        tol=spec['points'].get(f'{sid}:{index}',spec['default'])
        low=np.r_[tol['xyz_min_mm'],tol['rpy_min_deg']];high=np.r_[tol['xyz_max_mm'],tol['rpy_max_deg']]
        if np.any(delta<low-1e-7) or np.any(delta>high+1e-7):raise ValueError('候选偏差超过所设容差')
        target=candidate_matrix(nominal,tcp,delta,spec['position_reference'])
        if not np.allclose(target,row['selected_T_base_from_flange'],atol=1e-8):raise ValueError('候选坐标不是约定变换结果')
        q=vector(row['joint_deg'],7,'关节解');fk=arm.fk(np.deg2rad(q))
        if np.linalg.norm(fk[:3,3]-target[:3,3])>.001 or Rotation.from_matrix(fk[:3,:3].T@target[:3,:3]).magnitude()>np.deg2rad(.2):
            raise ValueError('关节解未通过独立URDF正解复核')
        if np.min(np.minimum(np.deg2rad(q)-arm.limits[:,0],arm.limits[:,1]-np.deg2rad(q)))<np.deg2rad(3.19):
            raise ValueError('关节解超出模型裕量')
        if continuous is not None:
            singular.check_edge(previous,q)
            singular.check_step(previous,q,index>0,max_segment_step_deg=step_overrides.get(f'{sid}:{index}',step_limit))
            if not expected and q.tolist()!=report['seed_joint_deg']:
                raise ValueError('⑥连续重解的检查起点必须是第一个通过的关节目标')
        expected.append(q.tolist());previous=q
    phases=program.get('phases',[])
    if not phases or any(not isinstance(p.get('name'),str) or not p['name'] or not p.get('waypoints_deg') for p in phases):
        raise ValueError('关节程序分段不完整')
    actual=[q for phase in phases for q in phase.get('waypoints_deg',[])]
    if actual!=expected or program.get('expected_start_joint_deg')!=report['seed_joint_deg']:
        raise ValueError('⑧关节目标或起点不是⑥检查的原始顺序')
    if continuous is not None and phases!=_phases(rows):
        raise ValueError('⑧分段不是⑥连续重解所检查的原分段')
    # Deliberately no second ΔBase/TCP application, no claim of full scene/dynamics proof.
    return report


def export(report_path,data_root,*,skip_sampled_path=False):
    """Create a portable immutable bundle; never overwrites a previous program."""
    report_path=Path(report_path);report=_handoff_report(report_path,skip_sampled_path=skip_sampled_path)
    if report.get('model_sha256')!=model_hashes(data_root):raise ValueError('检查模型变化或旧报告缺少绑定，请重新逆解')
    source=Path(report['source'])
    if digest(source)!=report['source_sha256']:raise ValueError('检查后几何源文件已改变')
    restriction=restriction_binding(source,report,data_root)
    from calib.trajectory_document import load_geometry_document,flange_payload
    from .point_cloud_collision import POLICY,check_binding,cloud_check_disabled
    payload=flange_payload(load_geometry_document(source))
    cloud=check_binding(payload,report)
    cloud_disabled=cloud_check_disabled(report)
    cloud_path=_asset(report_path.parent,cloud['path'],cloud['sha256']) if cloud is not None else None
    root=report_path.parent/('execution_'+time.strftime('%H%M%S')+'_'+uuid.uuid4().hex[:8]);root.mkdir()
    shutil.copy2(report_path,root/'ik_report.json');shutil.copy2(source,root/'nominal_geometry.json')
    (root/'models').mkdir()
    for name in ASSETS:shutil.copy2(Path(data_root)/name,root/'models'/name)
    settings=report['settings'];phases=_phases(report['rows'])
    program={'schema':SCHEMA,'purpose':'hardware_motion','execution_profile':PROFILE,'model':'RXR75II',
        'hardware_authorized':False,'environment_profile':'operator_verified_site',
        'expected_start_joint_deg':report['seed_joint_deg'],'phases':phases,
        'tool_tcp_mm_deg':settings['tool_tcp_mm_deg'],'tool_geometry_mm':settings['tool_geometry_mm'],
        'base_installation_pose_mm_deg':settings['base_installation_pose_mm_deg'],
        'base_xyyaw_mm_deg':station(payload),
        'display_name':f'执行⑥检查轨迹（{report["points"]}点，末点停止）',
        'scope':'IK/FK + SDK自碰撞/工具包络 + 关节裕量 + 地面；含种子→首点和各段连接。现场障碍/负载/动态停止由现场另行核对；无自动返回。',
        'review':{'kind':'offline_model_checks_not_site_or_motion_authorization','limitations':report.get('limitations',[])},
        'evidence':{'report':'ik_report.json','report_sha256':digest(root/'ik_report.json'),
            'geometry':'nominal_geometry.json','geometry_sha256':digest(root/'nominal_geometry.json')}}
    if restriction is not None:
        program.update(restriction)
        if restriction['restriction_check']['enabled']:
            program['scope']+=' 已按当前Base系配置的禁区检查URDF保守包络。'
    if 'continuous_validation' in report:
        program['kinematic_validation']=report['continuous_validation']['policy']
        if 'max_segment_step_deg' in report.get('search_options',{}):
            program['max_segment_step_deg']=max_segment_step_deg(report)
        step_overrides=report['constraints'].get('max_segment_step_deg_by_point')
        if step_overrides:
            program['max_segment_step_deg_by_point']=copy.deepcopy(step_overrides)
        program['scope']='⑥连续重解：所有点、相邻连线及参考插值已检查；实际首点进场须另行复核。'
    if skip_sampled_path:
        program['sampled_path_policy']=SAMPLED_PATH_SKIPPED
        program['display_name']=f'执行⑥逐点检查轨迹（{report["points"]}点，末点停止）'
        program['scope']='⑥逐点检查通过，已关闭相邻连线及参考插值碰撞采样；实际首点进场另行复核。'
    if cloud is not None:
        shutil.copy2(cloud_path,root/cloud['path'])
        program['evidence']['point_cloud']=cloud
        if report['point_cloud_check']['policy']==POLICY:
            coverage='各关节目标的' if skip_sampled_path else ''
            program['scope']+=' 已用⑤配准参考点云检查'+coverage+'机械臂连杆和已启用的法兰相机。'
        else:
            program['scope']+=' 已用⑤配准参考点云检查名义关节路径，检查范围见原逆解报告。'
    elif cloud_disabled:
        program['evidence']['point_cloud_disabled']=True
        program['scope']+=' 配准点云避碰已关闭；未按配准点云检查路径。'
    elif payload.get('reference_cloud'):
        program['scope']+=' 旧报告未核验配准点云；需要点云避碰时须在⑥重新逆解。'
    path=root/'joint_program.json'
    validate(program,path)
    from trajectory_editor.core import atomic_write
    atomic_write(path,json.dumps(program,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return path
