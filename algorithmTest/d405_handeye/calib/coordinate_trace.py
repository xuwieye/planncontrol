"""Offline, explicit coordinate provenance. Never an IK/motion/safety approval."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from calib.reference_registration import validate_rigid_matrix,pose_mm_deg_to_matrix
from trajectory_editor.core import atomic_write


CONVENTION='T_A_from_B maps B column vectors to A; p_A = T_A_from_B @ p_B'
UNITS={'matrix_translation':'m','pose_display':'mm,deg','euler':'extrinsic xyz; Rz(rz) @ Ry(ry) @ Rx(rx)'}

def rigid(value):return validate_rigid_matrix(value)

def pose(matrix):
    return [*(matrix[:3,3]*1000).tolist(),*Rotation.from_matrix(matrix[:3,:3]).as_euler('xyz',degrees=True).tolist()]

def base_position_note(frame,comp):
    if frame=='capture_robot_base':
        return '本轨迹仍在采图机械臂 Base 下。'
    value=comp.get('T_capture_base_from_current_base')
    if value is None:
        return '本轨迹未记录采图 Base 与当前 Base 的变换。'
    dx,dy,_,_,_,yaw=pose(rigid(value))
    effective=f'X {dx:+g} mm，Y {dy:+g} mm，Yaw {yaw:+g}°'
    if comp.get('enabled') is False:
        return f'本轨迹生成时 Base 补偿关闭，按两次 Base 重合处理。生效值 {effective}。'
    return f'本轨迹记录的当前 Base 在采图 Base 中为 {effective}。'

def input_summary(data):
    summary = {name:{key:(data.get(name) or {}).get(key) for key in ('path','unit','scale')}
        for name in ('source','reference','trajectory') if data.get(name) is not None}
    if 'reference' in summary and data['reference'].get('sha256'):
        summary['reference']['sha256'] = data['reference']['sha256']
    binding = (data.get('trajectory') or {}).get('reference_binding')
    if binding:
        summary['trajectory']['reference_binding'] = binding
    pose_path = (data.get('trajectory') or {}).get('pose_path')
    if pose_path:
        summary['trajectory']['pose_path'] = pose_path
    return summary

def registration_trace(result,inputs=None):
    m=rigid(result['T_base_from_reference']);inverse=np.linalg.inv(m)
    matrices={'T_captureBase_from_reference':m.tolist(),'T_reference_from_captureBase':inverse.tolist()}
    manual=result.get('T_reference_from_base_manual');correction=result.get('T_reference_correction')
    steps=['④各帧先经 T_captureBase_from_flange(k) @ T_flange_from_cameraOptical 拼接到采图Base；这里不再套手眼矩阵。']
    if manual is not None and correction is not None:
        a=rigid(manual);c=rigid(correction)
        matrices.update(T_reference_from_captureBase_manual=a.tolist(),T_reference_correction=c.tolist())
        if not np.allclose(c@a,inverse,atol=1e-7):raise ValueError('配准最终矩阵与 ICP修正 @ 手动初值 不一致')
        steps+=['⑤手动粗对齐：p_reference_initial = A @ p_captureBase',
                '⑤在数采系ICP：p_reference_final = C @ A @ p_captureBase',
                '⑤轨迹正向使用 M = inv(C @ A)，即 T_captureBase_from_reference']
    else:steps+=['⑤配准得到 M = T_captureBase_from_reference；中间粗配准/ICP矩阵未完整提供，不猜测。']
    steps+=['⑤只输出采图Base配准；不应用TCP、采图后Base位移或world安装高度。']
    return {'schema':'cleanbot.coordinate_trace.v1','kind':'registration','convention':CONVENTION,
        'units':UNITS,'steps':steps,'matrices':matrices,'physical_motion_sent':False,
        'input_unit_normalization':input_summary(inputs or {}),
        'upstream_handeye_matrices_in_this_report':False,
        'upstream_note':'每帧手眼X/采图法兰Fk属于④输入来源；本报告未取得其数值，不凭空填入。'}


def geometry_trace(payload,baseline=None):
    frame=payload['base_frame'];comp=payload.get('base_position_compensation') or {}
    tcp_values=payload.get('settings',{}).get('tcp_pose')
    if tcp_values is None:raise ValueError('缺少TCP，无法输出真实法兰转换链')
    k=np.eye(4);k[:3,:3]=Rotation.from_euler('xyz',tcp_values[3:]).as_matrix();k[:3,3]=tcp_values[:3]
    k=rigid(k)
    m_value=comp.get('T_capture_base_from_reference',payload.get('T_capture_base_from_reference'))
    d_value=comp.get('T_capture_base_from_current_base')
    combined_value=comp.get('T_current_base_from_reference',payload.get('T_base_from_reference'))
    m=rigid(m_value) if m_value is not None else None
    d=rigid(d_value) if d_value is not None else None
    combined=rigid(combined_value) if combined_value is not None else None
    if m is not None and d is not None and combined is not None and not np.allclose(np.linalg.inv(d)@m,combined,atol=1e-7):
        raise ValueError('当前Base←数采矩阵不等于 inv(采图Base←当前Base) @ 配准矩阵')
    matrices={'T_flange_from_TCP':k.tolist(),'T_TCP_from_flange':np.linalg.inv(k).tolist()}
    for name,matrix in [('T_captureBase_from_reference',m),('T_captureBase_from_currentBase',d),
                        ('T_currentBase_from_captureBase',np.linalg.inv(d) if d is not None else None),
                        ('T_currentBase_from_reference',combined)]:
        if matrix is not None:matrices[name]=matrix.tolist()
    steps=['输入数采轨迹XYZ（单位先归一到米），按选定模式生成/保留TCP姿态，并应用退让量。',
        '配准 M：T_captureBase_from_TCP = M @ T_reference_from_TCP',
        '实际Base补偿 D（仅在⑥）：T_currentBase_from_TCP = inv(D) @ T_captureBase_from_TCP',
        'TCP反算法兰 K：T_currentBase_from_flange = T_currentBase_from_TCP @ inv(K)',
        '最终链：T_currentBase_from_flange = inv(D) @ M @ T_reference_from_TCP @ inv(K)',
        '机械臂 Base 在世界坐标中的安装高度和角度只用于场景显示和地面检查。',
        '⑥法兰编辑属于上述生成之后的修改；保存时逐点输出最终值，⑦不再施加Base/TCP补偿。']
    settings=payload.get('settings',{})
    steps.insert(1,'生成参数：姿态模式='+str(settings.get('orientation_mode','未记录'))+
        '；退让量='+str(settings.get('standoff_m','未记录'))+' m；重采样间距='+str(settings.get('resample_m','未记录'))+' m。')
    if frame=='capture_robot_base':
        steps.insert(0,'本文件仍在采图Base：当前输出不应用D逆变换；实际链为 M @ T_reference_from_TCP @ inv(K)。')
    else:
        steps.insert(0,base_position_note(frame,comp))
    unavailable=[]
    if m is None:unavailable.append('缺少单独的采图Base←数采配准矩阵，不能还原该步数值')
    if d is None:unavailable.append('缺少采图Base←当前Base矩阵，不能猜测位移或默认填零')
    origin=baseline or {};origin_segments=origin.get('segments',[])
    same_frame=origin.get('base_frame',frame)==frame
    rows=[]
    for sid,segment in enumerate(payload['segments']):
        old=origin_segments[sid].get('poses',[]) if sid<len(origin_segments) else []
        count_matches=len(old)==len(segment['poses'])
        for index,item in enumerate(segment['poses']):
            final=rigid(item['T_base_from_flange']);tool=final@k
            capture_tool=d@tool if frame=='current_robot_base' and d is not None else tool if frame=='capture_robot_base' else None
            reference_tool=np.linalg.inv(m)@capture_tool if m is not None and capture_tool is not None else None
            original=rigid(old[index]['T_base_from_flange']) if same_frame and count_matches else None
            equal=original is not None and np.allclose(original,final,atol=1e-9)
            baseline_source=('generation_result' if original is not None and 'reference_contact_input_m' in old[index]
                else 'loaded_geometry_baseline_not_proven_original_generation')
            row={'segment':sid,'index':index,'final_frame':frame,
                'T_finalBase_from_flange':final.tolist(),'final_flange_pose_mm_deg':pose(final),
                'T_finalBase_from_TCP':tool.tolist(),'final_TCP_pose_mm_deg':pose(tool),
                'T_captureBase_from_TCP_reconstructed':capture_tool.tolist() if capture_tool is not None else None,
                'T_reference_from_TCP_reconstructed':reference_tool.tolist() if reference_tool is not None else None,
                'reconstruction_note':'由最终法兰逆推，包含姿态规则/退让/编辑的结果；不是独立测量或原始输入姿态。',
                'baseline_comparison':'unchanged' if equal else 'edited_or_reordered_same_index_only' if original is not None else 'no_reliable_same_index_baseline',
                'baseline_source':baseline_source,
                'baseline_note':'unchanged只表示与所列基线相同；载入文件本身可能已被编辑，不声明原始生成结果未改。',
                'T_finalBase_from_flange_baseline_same_index':original.tolist() if original is not None else None}
            if original is not None:
                row['flange_translation_change_same_index_mm']=((final[:3,3]-original[:3,3])*1000).tolist()
                row['reference_contact_input_same_index_m']=old[index].get('reference_contact_input_m')
            if reference_tool is not None and d is not None and frame=='current_robot_base':
                recomputed=np.linalg.inv(d)@m@reference_tool@np.linalg.inv(k)
                row['algebraic_roundtrip_max_abs_error']=float(np.max(np.abs(recomputed-final)))
                row['roundtrip_note']='代数正逆链一致性，不代表手眼精度、可达性或碰撞验证通过。'
            rows.append(row)
    return {'schema':'cleanbot.coordinate_trace.v1','kind':'flange_geometry','convention':CONVENTION,'units':UNITS,
        'base_frame':frame,'steps':steps,'matrices':matrices,'unavailable_steps':unavailable,
        'settings':payload.get('settings',{}),'source_cloud':payload.get('source_cloud'),
        'input_unit_normalization':payload.get('input_unit_normalization',{}),
        'reference_cloud':payload.get('reference_cloud'),'points':rows,'point_count':len(rows),
        'physical_motion_sent':False,'world_height_applied_to_base_trajectory':False,
        'handeye_applied_again':False,'TCP_inversions_applied_at_generation':1,
        'warning':'只报告坐标运算；不自动IK、不授权真机、不构成碰撞或速度/动力学验收。'}


def format_trace(report,include_points=False):
    lines=['坐标转换详细报告 · '+report['kind'],CONVENTION,'矩阵平移单位：m；位姿显示：mm/°；旋转 Rz(rz)Ry(ry)Rx(rx)。']
    lines.extend(f'{i+1}. {step}' for i,step in enumerate(report['steps']))
    lines.append('输入文件/单位归一（未记录项不猜测）：'+json.dumps(report.get('input_unit_normalization',{}),ensure_ascii=False))
    for name,matrix in report['matrices'].items():
        lines.append(name+' =\n'+'\n'.join('  '+' '.join(f'{v:+.9f}' for v in row) for row in matrix))
    lines.extend('未提供：'+x for x in report.get('unavailable_steps',[]))
    points=report.get('points',[])
    if points:
        lines.append(f'总点数={len(points)}；以下'+('全部点' if include_points else '首点样例')+'，完整逐点数据见JSON。')
        for p in points if include_points else points[:1]:
            lines.append(json.dumps(p,ensure_ascii=False,indent=2))
    return '\n'.join(lines)


def save_trace(base_path,report):
    base=Path(base_path)
    json_path=base.with_name(base.stem+'_coordinate_trace.json')
    text_path=base.with_name(base.stem+'_coordinate_trace.txt')
    atomic_write(json_path,json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    atomic_write(text_path,format_trace(report,include_points=True)+'\n')
    return {'coordinate_trace_json':str(json_path),'coordinate_trace_text':str(text_path)}
