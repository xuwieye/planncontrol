"""Audit a fresh joint approach to a trajectory start without moving the arm."""
from pathlib import Path
import numpy as np
from .client import RobotError,load_program,vector


def audit_entry(program,path,digest,current_joint_deg,*,cancel=None,backend_factory=None,phase_index=0):
    """Use the bound ⑥ model/settings. No network arm, IK, setters or motion calls.

    This is sampled model checking, not full scene/dynamic/continuous safety proof.
    The original joint file and its original seed/evidence remain immutable.
    """
    from .program_snapshot import ValidatedEditorBundle
    if cancel is not None and cancel():raise RobotError('进场检查收到停止；未下发运动')
    bundle=ValidatedEditorBundle.load(path,cancel=cancel)
    if bundle.digest!=digest or bundle.program!=program:
        raise RobotError('进场检查的程序已变化，请重新导入')
    bundle.verify(program=program,path=path,digest=digest)
    return audit_validated_entry(bundle,current_joint_deg,cancel=cancel,
        backend_factory=backend_factory,phase_index=phase_index)


def _guarded_waypoints(start,target,allow_split_entry):
    from . import rxr75_singularity as singular
    try:
        return [target],[singular.check_edge(start,target)]
    except ValueError as error:
        if not allow_split_entry or getattr(error,'check_detail',{}).get('kind')!='singularity_shoulder':
            raise
        # Split the same reference line. Each stopped MoveJ has a smaller joint
        # range even if individual axes do not advance at the same ratio.
        for fraction in (.5,.4,.6,.3,.7,.2,.8,.1,.9):
            middle=start+fraction*(target-start)
            try:
                ranges=[singular.check_edge(start,middle),singular.check_edge(middle,target)]
            except ValueError:
                continue
            return [middle,target],ranges
        raise


def audit_validated_entry(bundle,current_joint_deg,*,cancel=None,backend_factory=None,phase_index=0,
                          allow_split_entry=False,waypoint_index=0):
    """Check the entry edge against this request's fully validated snapshot.

    An arbitrary report cannot skip full validation. This object is made afresh
    per request and rehashes every bound dependency around the edge check.
    """
    from .program_snapshot import ValidatedEditorBundle
    if not isinstance(bundle,ValidatedEditorBundle):raise RobotError('进场检查缺少本次有效程序快照')
    def cancelled():
        if cancel is not None and cancel():raise RobotError('进场检查收到停止；未下发运动')
    cancelled();bundle.verify()
    path=bundle.path;program=bundle.program;digest=bundle.digest
    if program.get('schema')!='cleanbot.editor_joint_program.v1':
        raise RobotError('当前姿态进场只支持⑥完整检查的关节程序；不修改旧回放文件规则')
    report=bundle.report;settings=report['settings']
    from .tool_model import normalize_tool
    normalize_tool(settings['tool_geometry_mm'])
    current=vector(current_joint_deg,7,'actual entry joints')
    if type(phase_index) is not int or not 0<=phase_index<len(program['phases']):
        raise RobotError('进场检查需要有效的所选轨迹段')
    targets=program['phases'][phase_index]['waypoints_deg']
    if type(waypoint_index) is not int or not 0<=waypoint_index<len(targets):
        raise RobotError('进场检查需要有效的轨迹点')
    first=vector(targets[waypoint_index],7,'selected phase target')
    if backend_factory is None:
        from calib.geometry_ik_audit import OfficialBackend
        backend_factory=OfficialBackend
    cancelled()
    try:
        options={'check_ground':True}
        if 'restriction_config' in program:
            from .restriction_points import normalize_config,active_config
            restrictions=normalize_config(program['restriction_config'])
            if active_config(restrictions):
                options['restriction_config']=restrictions
        if program.get('evidence',{}).get('point_cloud'):
            from .point_cloud_collision import bound_scene
            options['point_cloud_scene']=bound_scene(program,report,path.parent)
        backend=backend_factory(path.parent/'models',settings,cancel,**options)
        a,b=np.asarray(current),np.asarray(first)
        guarded='continuous_validation' in report
        points,ranges=_guarded_waypoints(a,b,allow_split_entry) if guarded else ([b],[])
        for index,(start,goal) in enumerate(zip([a,*points],points),1):
            cancelled()
            try:
                if guarded:backend.check_edge(start,goal,check_singularity=True)
                else:backend.check_edge(start,goal)
            except Exception as error:
                if len(points)==1:raise
                raise RobotError(f'分步进场第 {index} 步离线检查失败：{error}') from error
    except Exception as error:
        failure=RobotError('当前姿态→轨迹首点的进场检查失败：'+str(error)+
            '；当前='+str(current)+'；首点='+str(first)+'；原关节目标未修改、未下发运动')
        failure.check_detail=getattr(error,'check_detail',None)
        raise failure from error
    cancelled()
    bundle.verify()
    return {'schema':'cleanbot.runtime_entry_audit.v1','passed':True,
        'source_program_sha256':digest,'current_joint_deg':current,
        'phase_index':phase_index,'phase_name':program['phases'][phase_index]['name'],
        'original_seed_joint_deg':program['expected_start_joint_deg'],
        'first_target_joint_deg':first,'audit_step_deg':.15,'checked_states':backend.checked,
        'entry_strategy':'split_movej' if len(points)>1 else 'direct_movej',
        'entry_waypoints_joint_deg':[point.tolist() for point in points],
        'entry_leg_clearances_deg':[dict(elbow_deg=elbow,shoulder_deg=shoulder) for elbow,shoulder in ranges],
        'maximum_seed_difference_deg':max(abs(a-b) for a,b in zip(current,program['expected_start_joint_deg'])),
        'checks':['joint_limits','official_self_tool_collision','bound_ground_model','current_to_first_joint_samples']+
            (['bound_restriction_spheres'] if 'restriction_config' in options else [])+
            (['bound_registered_reference_cloud'] if 'point_cloud_scene' in options else [])+
            (['rxr75_singularity_clearance_and_sdk_samples'] if guarded else []),
        'original_joint_targets_unchanged':True,'move_to_old_seed':False,
        'validation_policy':'request_local_snapshot_with_dependency_hash_barriers',
        'opens_controller_connection':False,'physical_motion_sent':False,
        'limitations':report.get('limitations',[])}
