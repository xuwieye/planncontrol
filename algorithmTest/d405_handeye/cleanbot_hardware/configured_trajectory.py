"""Configuration-driven pose authoring. All targets derive from immutable capture Base."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .board_settings import validate
from .client import RobotError

GEOMETRY_KEYS=['tool_tcp_mm_deg','tool_geometry_mm','base_installation_pose_mm_deg','measured_base_xyyaw_mm_deg']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config_key(values):
    checked=validate(values)
    # Numeric normalization makes 0 and0.0 equivalent; speed is not geometry.
    data={key:checked[key] for key in GEOMETRY_KEYS}
    data['tool_geometry_mm']={key:float(value) for key,value in data['tool_geometry_mm'].items()}
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def matrix(pose):
    result=np.eye(4);result[:3,3]=np.array(pose[:3],float)/1000
    result[:3,:3]=Rotation.from_euler('xyz',pose[3:],degrees=True).as_matrix()
    return result


def rigid(raw):
    value=np.asarray(raw,float)
    if (value.shape!=(4,4) or not np.isfinite(value).all()
            or not np.allclose(value[3],[0,0,0,1],atol=1e-10)
            or not np.allclose(value[:3,:3].T@value[:3,:3],np.eye(3),atol=1e-7)
            or not np.isclose(np.linalg.det(value[:3,:3]),1,atol=1e-7)):
        raise RobotError('Invalid capture-frame target transform')
    return value


def source(root):
    root=Path(root).resolve();manifest=json.loads((root/'authoring_manifest.json').read_text(encoding='utf-8'))
    spec=manifest['capture_targets'];path=(root/spec['file']).resolve()
    if not path.is_relative_to(root) or sha(path)!=spec['sha256']:raise RobotError('采图原始目标文件校验失败')
    data=json.loads(path.read_text(encoding='utf-8'))
    if data.get('schema')!='cleanbot.capture_targets.v1' or len(data.get('targets',[]))!=45:
        raise RobotError('Expected45 immutable capture-frame targets')
    return data,spec['sha256']


def compensate(data,values):
    values=validate(values)
    dx,dy,yaw=values['measured_base_xyyaw_mm_deg']
    capture_from_current=matrix([dx,dy,0,0,0,yaw])
    current_from_capture=np.linalg.inv(capture_from_current)
    flange_from_tool=matrix(values['tool_tcp_mm_deg'])
    output=[]
    for number,item in enumerate(data['targets'],1):
        if item['point_id']!=number:raise RobotError('Capture target numbering changed')
        tool=current_from_capture@rigid(item['T_capture_base_from_tool'])
        flange=tool@np.linalg.inv(flange_from_tool)
        pose=[*(flange[:3,3]*1000),*Rotation.from_matrix(flange[:3,:3]).as_euler('xyz',degrees=True)]
        output.append({'point_id':number,'segment':item['segment'],
            'pose_mm_deg':[float(v) for v in pose],
            'T_base_from_flange':flange.tolist(),'T_base_from_tool':tool.tolist(),
            'tcp_base_m':tool[:3,3].tolist()})
    return {'schema':'cleanbot.configured_pose_preview.v1','simulation_only':True,
        'purpose':'geometry_preview_not_hardware_motion','source_frame':'capture_robot_base',
        'base_frame':'current_robot_base','target_frame':'zero_tool_flange',
        'tcp_compensation_applied':True,'base_position_compensation_applied':True,
        'configuration_key':config_key(values),'settings':values,
        'T_current_base_from_capture_base':current_from_capture.tolist(),
        'T_world_from_base':matrix(values['base_installation_pose_mm_deg']).tolist(),
        'targets':output,'warning':'Desired poses only; IK may choose axial rotation/tilt<=30deg, maintaining contact points. No hardware authorization.'}


def preview(root,values):
    data,digest=source(root);result=compensate(data,values)
    result['capture_targets_sha256']=digest
    return result


def matching_program(root,values,operator=False):
    root=Path(root).resolve();path=root/'configured_programs.json'
    if not path.is_file():return None
    registry=json.loads(path.read_text(encoding='utf-8'));_,digest=source(root)
    matches=[item for item in registry.get('programs',[]) if item.get('configuration_key')==config_key(values)
        and item.get('capture_targets_sha256')==digest and item.get('operator_mode') is bool(operator)]
    if len(matches)>1:raise RobotError('Ambiguous configured program registry')
    if not matches:return None
    item=matches[0];target=(root/item['file']).resolve()
    if not target.is_relative_to(root) or not target.is_file() or sha(target)!=item['sha256']:
        raise RobotError('配置对应程序摘要不匹配，请重新导入并检查')
    return target


def export(directory,result):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    path=directory/'configured_flange_poses.json'
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    with (directory/'configured_flange_poses.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.writer(stream);writer.writerow(['point','segment','X_mm','Y_mm','Z_mm','RX_deg','RY_deg','RZ_deg'])
        writer.writerows([[p['point_id'],p['segment'],*p['pose_mm_deg']] for p in result['targets']])
    return path


def export_ik(directory,program,physical_urdf,digest):
    from .offline_kinematics import Arm
    arm=Arm(physical_urdf);records=[];by_command={p['command_index']:p['point_id'] for p in program['original_targets']}
    for phase in program['phases']:
        for q in phase['waypoints_deg']:
            flange=arm.fk(np.deg2rad(q));index=len(records)
            pose=[*map(float,flange[:3,3]*1000),*map(float,Rotation.from_matrix(flange[:3,:3]).as_euler('xyz',degrees=True))]
            records.append({'command_index':index,'point_id':by_command.get(index),'phase':phase['name'],
                'flange_pose_mm_deg':pose,'joint_deg':q,'T_base_from_flange':flange.tolist()})
    directory=Path(directory);path=directory/'actual_ik_flange_poses.json'
    path.write_text(json.dumps({'schema':'cleanbot.actual_ik_poses.v1','simulation_only':True,
        'source_joint_program_sha256':digest,'base_frame':'current_robot_base','commands':records},ensure_ascii=False,indent=2),encoding='utf-8')
    with (directory/'actual_ik_flange_poses.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.writer(stream);writer.writerow(['command','point','phase','X_mm','Y_mm','Z_mm','RX_deg','RY_deg','RZ_deg',*[f'J{i}_deg' for i in range(1,8)]])
        writer.writerows([[r['command_index'],r['point_id'],r['phase'],*r['flange_pose_mm_deg'],*r['joint_deg']] for r in records])
    return path
