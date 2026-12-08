"""Role-aware editor projections; the canonical document remains zero-tool flange.

These helpers only change coordinates in memory. They do not read a controller,
change a TCP, run IK, or write an execution program.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from .core import Segment


def tool_matrix(document):
    if document.pose_role != 'zero_tool_flange':
        raise ValueError('⑥角色显示只接受零工具法兰工程，不猜测或重复补偿TCP')
    values = document.metadata.get('geometry_template', {}).get('settings', {}).get('tcp_pose')
    try:
        values = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        raise ValueError('当前法兰工程缺少有效的法兰→刷头TCP定义；请重新生成或导入完整工程') from None
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError('当前法兰工程缺少有效的法兰→刷头TCP定义；请重新生成或导入完整工程')
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler('xyz', values[3:]).as_matrix()
    matrix[:3, 3] = values[:3]
    return matrix


def transform_segment(segment, right_transform):
    """Apply a local rigid transform to every pose, never mutate the input."""
    if not len(segment.xyz):
        return Segment(name=segment.name)
    right_transform = np.asarray(right_transform, dtype=float)
    if right_transform.shape != (4, 4) or not np.isfinite(right_transform).all():
        raise ValueError('显示角色需要有效的4×4刚体变换')
    rotations = Rotation.from_quat(segment.quat).as_matrix()
    xyz = segment.xyz + np.einsum('nij,j->ni', rotations, right_transform[:3, 3])
    quat = Rotation.from_matrix(rotations @ right_transform[:3, :3]).as_quat()
    return Segment(xyz, quat, segment.name)


def display_segment(document, segment, role):
    if role == 'flange':
        return Segment(segment.xyz, segment.quat, segment.name)
    if role != 'tcp':
        raise ValueError('显示角色必须为 tcp 或 flange')
    if not len(segment.xyz):
        return Segment(name=segment.name)
    return transform_segment(segment, tool_matrix(document))


def canonical_segment(document, segment, role):
    if role == 'flange':
        return Segment(segment.xyz, segment.quat, segment.name)
    if role != 'tcp':
        raise ValueError('显示角色必须为 tcp 或 flange')
    if not len(segment.xyz):
        return Segment(name=segment.name)
    return transform_segment(segment, np.linalg.inv(tool_matrix(document)))
