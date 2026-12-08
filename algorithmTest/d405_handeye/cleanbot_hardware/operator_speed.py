"""Explicit operator commissioning range, NOT a dynamics/weight approval."""
import hashlib
import json
from pathlib import Path

MAX_PERCENT=20


def declaration(program):
    from .client import RobotError,speed_review_binding
    policy=program.get('operator_speed_policy')
    if 'operator_speed_policy' not in program:return False
    if (not isinstance(policy,dict) or policy.get('schema')!='cleanbot.operator_airrun_speed.v1'
            or program.get('execution_profile')!='keypoint_movej_stop.v1'
            or program.get('schema')!='cleanbot.hardware_air_run.v1'
            or program.get('environment_profile')!='empty_floor_air_run'
            or program.get('not_for_contact_cleaning') is not True or program.get('movement_kind')
            or type(program.get('max_speed_percent')) is not int
            or not 5<program['max_speed_percent']<=MAX_PERCENT
            or policy.get('maximum_command_percent')!=program['max_speed_percent']
            or policy.get('motion_geometry_sha256')!=speed_review_binding(program)
            or policy.get('payload_status')!='unknown_not_assumed_zero'
            or policy.get('dynamics_validated') is not False
            or policy.get('controller_payload_write_allowed') is not False
            or policy.get('separate_session_opt_in_required') is not True):
        raise RobotError('Invalid operator commissioning-speed declaration; no dynamics approval is implied')
    return True


def verify_source(program,path):
    from .client import RobotError,speed_review_binding,load_program
    if not declaration(program):return
    source=program['operator_speed_policy'].get('source_program',{})
    root=Path(path).resolve().parent;name=source.get('file')
    if not isinstance(name,str):raise RobotError('Missing original5% source reference')
    target=(root/name).resolve()
    if not target.is_relative_to(root) or target==Path(path).resolve():raise RobotError('Invalid commissioning source path')
    raw=target.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=source.get('sha256'):raise RobotError('Original5% source changed')
    original=json.loads(raw)
    if original.get('operator_speed_policy') or original.get('max_speed_percent')!=5:
        raise RobotError('Commissioning source must be the unchanged5% keypoint profile')
    original,_=load_program(target)
    if speed_review_binding(original)!=speed_review_binding(program):
        raise RobotError('Operator speed mode cannot change the geometrically checked trajectory')
