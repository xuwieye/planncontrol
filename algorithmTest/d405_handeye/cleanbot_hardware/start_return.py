"""Isolated model planning only; this module never sends robot motion commands."""
import hashlib
import json
import os
from pathlib import Path
import signal
import shlex
import subprocess
import sys
import tempfile
import time

from .client import RobotError, load_program, vector


def delta(first,last):
    return max(abs(a-b) for a,b in zip(first,last))


def validate_return(path,source,digest,captured,expected_speed_percent=1):
    program,sha=load_program(path)
    if program.get('movement_kind')!='move_to_reviewed_start':
        raise RobotError('Not a separately audited return-to-start program')
    if program.get('source_program_sha256')!=digest:
        raise RobotError('Return path is bound to a different source program')
    for key in ['schema','model','tool_tcp_mm_deg','tool_geometry_mm','base_xyyaw_mm_deg','base_installation_pose_mm_deg','environment_profile']:
        if program.get(key)!=source.get(key):raise RobotError('Return path changed '+key)
    if type(expected_speed_percent) is not int or not 1<=expected_speed_percent<=100:
        raise RobotError('Return API v must be an integer in 1..100 percent')
    if program.get('api_command_speed_percent',program.get('max_speed_percent'))!=expected_speed_percent:
        raise RobotError('Return program speed does not match the separately selected/audited speed')
    if delta(program['expected_start_joint_deg'],captured)>1e-7:
        raise RobotError('Planner did not start at the captured actual joints')
    previous=captured
    for phase in program['phases']:
        for row in phase['waypoints_deg']:
            if delta(previous,row)>.500001:raise RobotError('Return path has an unaudited joint jump')
            previous=row
    if delta(previous,source['expected_start_joint_deg'])>1e-7:
        raise RobotError('Return path does not end at the original reviewed start')
    report=program.get('start_return_audit',{})
    if ('base_installation_pose_mm_deg' in source
            and report.get('base_installation_pose_mm_deg')!=source['base_installation_pose_mm_deg']):
        raise RobotError('Return audit installation does not match source program')
    if (report.get('passed') is not True or report.get('physical_motion_sent') is not False
            or report.get('self_collision_checks') is not True or report.get('floor_checks') is not True
            or report.get('source_program_sha256')!=digest):
        raise RobotError('Missing start-return model audit')
    for key,maximum in [('audit_step_deg',.15)]:
        value=report.get(key)
        if isinstance(value,bool) or not isinstance(value,(float,int)) or not 0<value<=maximum:
            raise RobotError('Invalid start-return audit '+key)
    # vector also rejects NaN, infinity and boolean-valued audit fields.
    minimums=vector([report.get('minimum_joint_margin_deg'),report.get('minimum_tool_ground_clearance_mm')],2,'audit margins')
    if minimums[0]<3.19 or minimums[1]<50:
        raise RobotError('Return path lacks the required joint/ground margins')
    return program,sha


def plan_return(source_path,captured,cancel_event):
    """Run the bundled ROS planner, save its audit; never fall back to raw MoveJ."""
    source_path=Path(source_path).resolve()
    if os.name!='posix':raise RobotError('回起点规划需在服务器 ROS2 sim 容器运行；无直接MoveJ降级通道')
    bundle=source_path.parent/'start_return_planner'
    manifest=json.loads((bundle/'SHA256SUMS.json').read_text(encoding='utf-8'))
    for name,expected in manifest.items():
        path=(bundle/name).resolve()
        if not path.is_relative_to(bundle.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise RobotError('Return planner/model integrity check failed: '+name)
    source,digest=load_program(source_path)
    runs=source_path.parent/'start_return_runs';runs.mkdir(exist_ok=True)
    output=Path(tempfile.mkdtemp(prefix='plan_',dir=runs))
    request={'source_path':str(source_path),'source_sha256':digest,
             'current_joint_deg':vector(captured,7,'captured joints')}
    (output/'request.json').write_text(json.dumps(request,indent=2),encoding='utf-8')
    log=output/'planner.log'
    # docker compose exec does not necessarily source a ROS environment. Keep
    # this private to the planning child; the GUI itself stays SDK/Qt-only.
    command=('source /opt/ros/humble/setup.bash && source /workspace/install/setup.bash && exec '+
             shlex.join([sys.executable,str(bundle/'plan.py'),'--request',str(output/'request.json')]))
    with log.open('w',encoding='utf-8') as stream:
        proc=subprocess.Popen(['bash','-lc',command],
                              stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        deadline=time.monotonic()+240
        try:
            while proc.poll() is None:
                if cancel_event.wait(.1):raise RobotError('Return planning cancelled; no motion sent')
                if time.monotonic()>deadline:raise RobotError('Return planning timed out; no motion sent')
            if proc.returncode:
                detail=log.read_text(encoding='utf-8',errors='replace')[-1800:]
                raise RobotError('回起点规划未通过；未运动。日志 '+str(log)+'\n'+detail)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGINT)
                try:proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=5)
    path=output/'return_to_start.json'
    validate_return(path,source,digest,captured)
    return path
