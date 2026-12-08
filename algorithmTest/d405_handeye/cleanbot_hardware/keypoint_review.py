"""File-bound review for sparse, stop-at-target MoveJ. No I/O to hardware."""
import hashlib
import json
import math
from pathlib import Path

PROFILE='keypoint_movej_stop.v1'


def validate(program,path):
    from .client import RobotError,vector,speed_review_binding
    if program.get('execution_profile')!=PROFILE:raise RobotError('Unknown execution profile')
    from .operator_speed import declaration
    operator_mode=declaration(program)
    if (program.get('schema')!='cleanbot.hardware_air_run.v1' or program.get('movement_kind')
            or (not operator_mode and program.get('max_speed_percent',99)>5)):
        raise RobotError('This keypoint review permits only empty-floor commissioning at1..5%')
    root=Path(path).resolve().parent
    def artifact(spec):
        if not isinstance(spec,dict):raise RobotError('Missing keypoint review artifact')
        name=spec.get('file');expected=spec.get('sha256')
        if not isinstance(name,str) or not isinstance(expected,str) or len(expected)!=64:
            raise RobotError('Invalid keypoint artifact reference')
        target=(root/name).resolve()
        if not target.is_relative_to(root) or not target.is_file():raise RobotError('Keypoint artifact missing or outside program directory')
        raw=target.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=expected:raise RobotError('Keypoint artifact hash mismatch: '+name)
        return json.loads(raw)
    audit=artifact(program.get('keypoint_review'))
    binding=speed_review_binding(program)
    rows=[q for phase in program['phases'] for q in phase['waypoints_deg']]
    minimum_samples=1;previous=program['expected_start_joint_deg']
    for q in rows:
        minimum_samples+=max(1,math.ceil(max(abs(a-b) for a,b in zip(q,previous))/.15))
        previous=q
    targets=program.get('original_targets')
    if (not 45<=len(rows)<=128 or program.get('original_point_count')!=45
            or not isinstance(targets,list) or len(targets)!=45):
        raise RobotError('Keypoint file must retain all45 original points and necessary transitions')
    for number,point in enumerate(targets,1):
        index=point.get('command_index')
        if point.get('point_id')!=number or type(index) is not int or not 0<=index<len(rows):
            raise RobotError('Invalid original keypoint mapping')
        vector(point.get('tcp_base_m'),3,'original TCP')
        q=vector(point.get('joint_deg'),7,'original keypoint joints')
        if max(abs(a-b) for a,b in zip(q,rows[index]))>1e-7:raise RobotError('Original point does not match command')
    if len({v['command_index'] for v in targets})!=45:raise RobotError('Duplicate original point command mapping')
    if max(abs(a-b) for a,b in zip(rows[-1],program['expected_start_joint_deg']))>1e-7:
        raise RobotError('Missing reviewed return to captured start')
    if (audit.get('schema')!='cleanbot.keypoint_motion_review.v1' or audit.get('passed') is not True
            or audit.get('physical_motion_sent') is not False or audit.get('motion_geometry_sha256')!=binding
            or audit.get('edges')!=len(rows) or audit.get('audit_step_deg')!=.15
            or audit.get('controller_interpolation_model')!='joint_linear_stop_at_each_target'
            or audit.get('max_speed_percent')!=(5 if operator_mode else program['max_speed_percent'])):
        raise RobotError('Keypoint path is missing a bound, matching full-edge review')
    for name in ['sdk','fcl']:
        report=artifact(audit.get(name))
        if (report.get('passed') is not True or report.get('physical_motion_sent') is not False
                or report.get('motion_geometry_sha256')!=binding or report.get('edges')!=len(rows)
                or report.get('audit_step_deg')!=.15):raise RobotError(name+' keypoint audit did not pass')
        checked=report.get('checked_states')
        if type(checked) is not int or checked<minimum_samples:raise RobotError(name+' audit lacks full interpolation samples')
        margin=report.get('minimum_joint_margin_deg')
        if isinstance(margin,bool) or not isinstance(margin,(int,float)) or not math.isfinite(margin) or margin<3.19:
            raise RobotError('Insufficient keypoint joint margin')
        minimum=report.get('minimum_ground_clearance_mm',report.get('minimum_tool_ground_clearance_mm'))
        if isinstance(minimum,bool) or not isinstance(minimum,(int,float)) or not math.isfinite(minimum) or minimum<50:
            raise RobotError('Insufficient keypoint floor clearance')
        if name=='sdk':
            if report.get('official_rejections') or report.get('keypoint_rejections') or report.get('limits_or_floor_errors'):
                raise RobotError('Official SDK keypoint audit contains rejected states')
            error=report.get('maximum_original_tcp_error_mm')
            if isinstance(error,bool) or not isinstance(error,(int,float)) or not 0<=error<=.1:
                raise RobotError('Original TCP points changed beyond tolerance')
    return audit
