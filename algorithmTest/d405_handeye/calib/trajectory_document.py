"""Explicit, lossless geometry interchange; never an execution approval."""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from calib.reference_registration import validate_rigid_matrix
from trajectory_editor.core import Document, Segment, atomic_write


def classify(data):
    if not isinstance(data, dict):
        return 'unknown'
    if data.get('schema') in ('cleanbot.hardware_air_run.v1', 'cleanbot.hardware_joint_program.v1','cleanbot.editor_joint_program.v1'):
        return 'joint_program'
    if data.get('schema') == 'cleanbot.surface_trajectory.v1':
        return 'flange_project' if data.get('pose_role') == 'zero_tool_flange' else 'tcp_project'
    if data.get('target_frame') == 'zero_tool_flange' and isinstance(data.get('segments'), list):
        return 'flange_geometry'
    if ('T_base_from_reference' in data and isinstance(data.get('settings'),dict)
        and isinstance(data.get('segments'),list) and data['segments']
        and all(isinstance(s,dict) and isinstance(s.get('poses'),list)
                and all(isinstance(p,dict) and 'T_base_from_flange' in p for p in s['poses']) for s in data['segments'])):
        return 'legacy_flange_geometry'
    return 'unknown'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def from_flange_payload(data):
    if classify(data) != 'flange_geometry':
        raise ValueError('不是 Base 下的法兰几何轨迹；请在⑥导入 TCP 工程或 POLY 后生成')
    if data.get('base_frame') not in ('current_robot_base', 'capture_robot_base'):
        raise ValueError('轨迹缺少明确的 Base 坐标系，拒绝猜测')
    if data.get('tcp_compensation_applied') is not True:
        raise ValueError('轨迹未明确完成TCP反算，拒绝重复或遗漏补偿')
    segments=[]
    for i, segment in enumerate(data['segments']):
        matrices=[]
        for row in segment.get('poses', []):
            matrix=validate_rigid_matrix(row['T_base_from_flange'], 'T_base_from_flange')
            if 'pose_m_rad' in row:
                p=np.asarray(row['pose_m_rad'], float)
                if p.shape != (6,) or not np.isfinite(p).all():
                    raise ValueError('法兰pose_m_rad必须是6个有限数字')
                if (np.linalg.norm(p[:3]-matrix[:3,3]) > 1e-7 or
                    (Rotation.from_euler('xyz',p[3:]).inv()*Rotation.from_matrix(matrix[:3,:3])).magnitude()>1e-6):
                    raise ValueError('位姿和矩阵不一致，拒绝隐式修复')
            matrices.append(matrix)
        name=segment.get('name') or f'段{i+1}'
        if matrices:
            a=np.asarray(matrices)
            segments.append(Segment(a[:,:3,3], Rotation.from_matrix(a[:,:3,:3]).as_quat(), name))
        else:segments.append(Segment(name=name))
    if not any(len(s.xyz) for s in segments):
        raise ValueError('没有可编辑的法兰位姿')
    metadata={'geometry_template':copy.deepcopy(data)}
    for name in ('ik_constraints','ik_seed_settings','restriction_config'):
        if name in data:metadata[name]=copy.deepcopy(data[name])
    if 'restriction_config' in metadata:
        from cleanbot_hardware.restriction_points import normalize_config
        metadata['restriction_config']=normalize_config(metadata['restriction_config'])
        if any(metadata['restriction_config'].get(kind) for kind in ('points','boxes','cylinders')) and data['base_frame']!='current_robot_base':
            raise ValueError('环境限制区域使用当前Base坐标；先转换采图Base轨迹，再重新设置/导入环境限制区域')
    return Document(segments, frame=data['base_frame'], pose_role='zero_tool_flange',metadata=metadata)


def load_geometry_document(path):
    data=read_json(path)
    if classify(data)=='flange_project':
        return Document.load(path)
    doc=from_flange_payload(data)
    doc.metadata['source_file']=str(Path(path).resolve())
    doc.metadata['source_sha256']=hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return doc


def import_legacy(data,frame):
    """The operator must explicitly identify the old Base convention; never infer current station."""
    if classify(data)!='legacy_flange_geometry' or frame not in ('capture_robot_base','current_robot_base'):
        raise ValueError('旧文件需要明确选择采图Base或当前Base，不能猜测')
    updated=copy.deepcopy(data)
    updated.update(base_frame=frame,target_frame='zero_tool_flange',tcp_compensation_applied=True)
    doc=from_flange_payload(updated)
    doc.metadata['legacy_import']=True
    doc.metadata['coordinate_frame_operator_confirmed']=frame
    return doc


def capture_to_current(doc,settings):
    if doc.frame!='capture_robot_base' or doc.pose_role!='zero_tool_flange':
        raise ValueError('仅对“采图Base”法兰工程应用一次；当前Base文件禁止再次补偿')
    from calib.reference_registration import base_position_matrices
    template=doc.metadata.get('geometry_template',{})
    original=template.get('T_capture_base_from_reference',template.get('T_base_from_reference'))
    compensation=base_position_matrices(settings,original)
    transform=compensation['T_current_base_from_capture_base']
    new=Document.from_payload(doc.payload())
    for segment in new.segments:
        segment.xyz=segment.xyz@transform[:3,:3].T+transform[:3,3]
        segment.quat=Rotation.from_matrix(transform[:3,:3]@Rotation.from_quat(segment.quat).as_matrix()).as_quat()
    from calib.reference_registration import _jsonable
    new.frame='current_robot_base'
    new.metadata['geometry_template']['base_position_compensation']=_jsonable(compensation)
    new.metadata['geometry_template']['T_base_from_reference']=compensation['T_current_base_from_reference'].tolist()
    new.metadata['geometry_template']['T_capture_base_from_reference']=compensation['T_capture_base_from_reference'].tolist()
    new.dirty=True
    return new


def tool_geometry(doc):
    """Physical flange-mounted body, independent of the trajectory's TCP frame."""
    from cleanbot_hardware.tool_model import DEFAULT_TOOL_GEOMETRY,normalize_tool
    source=doc.metadata.get('geometry_template',{}).get('settings',{})
    return normalize_tool(source.get('tool_geometry_mm',DEFAULT_TOOL_GEOMETRY))


def flange_parameters(doc):
    """Read geometry-owned settings without rebuilding every point/trace for a UI query."""
    if doc.pose_role!='zero_tool_flange' or doc.frame not in ('current_robot_base','capture_robot_base'):
        raise ValueError('只有明确Base系的法兰工程才能输出法兰文件；TCP不能改名字冒充法兰')
    template=doc.metadata.get('geometry_template',{})
    tcp=template.get('settings',{}).get('tcp_pose')
    if not isinstance(tcp,(list,tuple)) or len(tcp)!=6 or not np.isfinite(tcp).all():
        raise ValueError('缺少原轨迹的法兰→TCP定义；请从生成后的法兰轨迹开始编辑')
    if not any(len(s.xyz) for s in doc.segments):raise ValueError('轨迹为空')
    # Preserve the same rigid-frame/chain consistency checks as a full export.
    # Only the diagnostic per-point trace is omitted here; saved snapshots still
    # use flange_payload and contain the complete unchanged trace.
    from calib.coordinate_trace import geometry_trace
    geometry_trace(dict(template,base_frame=doc.frame,segments=[]))
    compensation=template.get('base_position_compensation',{})
    d=validate_rigid_matrix(compensation.get('T_capture_base_from_current_base',np.eye(4)))
    return {'tcp_pose':list(tcp),'T_capture_base_from_current_base':d.tolist(),
        'tool_geometry_mm':tool_geometry(doc)}


def rebase_registration(doc, registration, *, reference_path):
    """Carry authored TCP poses with the reference cloud into a new registration.

    Left-multiplying flange poses is equivalent for a fixed flange->TCP. The
    old/current Base displacement belongs to the document and is retained.
    """
    payload = flange_payload(doc)
    saved = payload.get('reference_cloud')
    if not saved or Path(saved).resolve() != Path(reference_path).resolve():
        raise ValueError('轨迹与⑤必须绑定同一数采基准云，不能猜测重映射来源')
    old = payload.get('T_capture_base_from_reference')
    comp = payload.get('base_position_compensation') or {}
    old = validate_rigid_matrix(comp.get('T_capture_base_from_reference', old))
    new = validate_rigid_matrix(registration['T_base_from_reference'])
    displacement = validate_rigid_matrix(comp['T_capture_base_from_current_base'])
    capture = doc.frame == 'capture_robot_base'
    old_combined = old if capture else np.linalg.inv(displacement) @ old
    new_combined = new if capture else np.linalg.inv(displacement) @ new
    delta = new_combined @ np.linalg.inv(old_combined)
    if np.allclose(delta, np.eye(4), atol=1e-10):
        return Document.from_payload(doc.payload())
    for segment in payload['segments']:
        for row in segment['poses']:
            matrix = delta @ validate_rigid_matrix(row['T_base_from_flange'])
            row.clear()
            row['T_base_from_flange'] = matrix.tolist()
    payload.update(T_capture_base_from_reference=new.tolist(),
                   T_base_from_reference=new_combined.tolist(),
                   source_cloud=registration.get('source_path', payload.get('source_cloud', '')))
    comp.update(T_capture_base_from_reference=new.tolist(),
                T_current_base_from_reference=(np.linalg.inv(displacement) @ new).tolist())
    payload['registration_rebase'] = {'T_capture_base_from_reference_before': old.tolist(),
        'T_capture_base_from_reference_after': new.tolist(), 'T_newBase_from_oldBase': delta.tolist(),
        'method': 'T_new_reference @ inverse(T_old_reference) @ T_old_flange',
        'preserved': 'reference-frame TCP positions and orientations; document Base displacement and TCP'}
    for key in ('coordinate_trace', 'ik_constraints'):
        payload.pop(key, None)
    output = from_flange_payload(payload)
    output.metadata['registration_rebase'] = copy.deepcopy(payload['registration_rebase'])
    output.dirty = True
    return output


def flange_payload(doc):
    parameters=flange_parameters(doc)
    payload=copy.deepcopy(doc.metadata.get('geometry_template',{}))
    payload.setdefault('settings',{})['tool_geometry_mm']=parameters['tool_geometry_mm']
    tcp=parameters['tcp_pose']
    tcp_m=np.eye(4);tcp_m[:3,:3]=Rotation.from_euler('xyz',tcp[3:]).as_matrix();tcp_m[:3,3]=tcp[:3]
    records=[]
    for sid,s in enumerate(doc.segments):
        if not len(s.xyz):
            # Preserve segment numbering: per-point IK bounds must never shift to another segment.
            records.append({'segment':sid,'name':s.name,'poses':[]})
            continue
        rotations=Rotation.from_quat(s.quat)
        rows=[]
        for index,(point,rotation) in enumerate(zip(s.xyz,rotations)):
            matrix=np.eye(4);matrix[:3,:3]=rotation.as_matrix();matrix[:3,3]=point
            angles=rotation.as_euler('xyz')
            rows.append({'index':index,'pose_m_rad':[*point,*angles],
                'pose_mm_deg':[*point*1000,*np.rad2deg(angles)],
                'T_base_from_flange':matrix.tolist(),'T_base_from_tool':(matrix@tcp_m).tolist()})
        records.append({'segment':sid,'name':s.name,'poses':rows})
    if not any(s['poses'] for s in records):
        raise ValueError('轨迹为空')
    payload.update(schema='cleanbot.cartesian_flange.v1',purpose='geometric_trajectory_not_motion_program',
        execution_ready=False,base_frame=doc.frame,target_frame='zero_tool_flange',
        tcp_compensation_applied=True,units={'translation':'m','rotation':'rad','display':'mm,deg'},
        segments=records,edited=True,
        warning='仅几何轨迹，编辑会使旧关节程序/审核失效；需要重新IK和完整路径检查')
    from calib.ik_constraints import spec_for
    constraints,_=spec_for(doc)
    payload['ik_constraints']=constraints
    if 'ik_seed_settings' in doc.metadata:payload['ik_seed_settings']=copy.deepcopy(doc.metadata['ik_seed_settings'])
    if 'restriction_config' in doc.metadata or 'restriction_config' in payload:
        from cleanbot_hardware.restriction_points import normalize_config
        payload['restriction_config']=normalize_config(doc.metadata.get('restriction_config',payload.get('restriction_config')))
        if any(payload['restriction_config'].get(kind) for kind in ('points','boxes','cylinders')) and doc.frame!='current_robot_base':
            raise ValueError('限制点必须绑定当前Base轨迹，不能猜测坐标变换')
    for sid,segment in enumerate(payload['segments']):
        for index,row in enumerate(segment['poses']):
            row['ik_tolerance']=constraints['points'].get(f'{sid}:{index}',constraints['default'])
    from calib.coordinate_trace import geometry_trace
    payload.pop('coordinate_trace',None)
    payload['coordinate_trace']=geometry_trace(payload,baseline=doc.metadata.get('geometry_template',{}))
    return payload


def save_geometry(doc,path):
    payload=flange_payload(doc)
    atomic_write(path,json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    from calib.coordinate_trace import save_trace
    save_trace(path,payload['coordinate_trace'])
    return Path(path).resolve()


def from_result(result, registration, *, reference_path='', source_path=''):
    from calib.reference_registration import _jsonable
    compensation=_jsonable(result['base_position_compensation'])
    payload={'target_frame':'zero_tool_flange','base_frame':'current_robot_base',
        'tcp_compensation_applied':True,'settings':_jsonable(result['settings']),
        'base_position_compensation':compensation,
        'T_base_from_reference':compensation['T_current_base_from_reference'],
        'T_capture_base_from_reference':_jsonable(registration['T_base_from_reference']),
        'source_cloud':source_path,'reference_cloud':reference_path,'segments':[]}
    for s in result['segments']:
        payload['segments'].append({'segment':int(s['segment']),'poses':[
            {'T_base_from_flange':np.asarray(m).tolist(),
             'reference_contact_input_m':np.asarray(s['reference_points'][i]).tolist()}
             for i,m in enumerate(s['flange_matrices_base'])]})
    doc=from_flange_payload(payload)
    doc.metadata['geometry_template']['settings']=payload['settings']
    return doc
