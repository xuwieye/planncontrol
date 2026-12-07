"""Explicit POLY/cloud association. No coordinate fitting, SDK or device I/O."""
import hashlib
import json
import os
from pathlib import Path

SCHEMA = 'cleanbot.poly_reference.v1'


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def sidecar_path(path):
    return Path(str(Path(path)) + '.meta.json')


def read_binding(path):
    """Return verified metadata or None for an explicitly unbound legacy POLY."""
    path = Path(path).expanduser().resolve()
    sidecar = sidecar_path(path)
    if not sidecar.is_file():
        return None
    if sidecar.stat().st_size > 128 * 1024:
        raise ValueError('POLY坐标说明文件过大：' + str(sidecar))
    data = json.loads(sidecar.read_text(encoding='utf-8-sig'))
    if data.get('schema') != SCHEMA:
        raise ValueError('POLY坐标说明格式不支持：' + str(sidecar))
    if data.get('trajectory_sha256') != digest(path):
        raise ValueError('POLY已修改，配套坐标说明不再匹配；请从原编辑器重新导出，不能套用旧关联')
    if data.get('position_unit') not in ('m', 'mm') or data.get('reference_unit') not in ('m', 'mm'):
        raise ValueError('POLY与配套点云必须分别声明m/mm单位')
    cloud = data.get('reference_cloud')
    if not cloud:
        raise ValueError('POLY坐标说明缺少配套参考云，请从原编辑器带点云重新导出')
    cloud = Path(cloud).expanduser()
    cloud = cloud.resolve() if cloud.is_absolute() else (sidecar.parent / cloud).resolve()
    if not cloud.is_file():
        raise ValueError('POLY配套点云不存在：' + str(cloud))
    expected = data.get('reference_sha256')
    if not expected or digest(cloud) != expected:
        raise ValueError('POLY配套参考云内容已改变，不能按旧坐标说明导入：' + str(cloud))
    return dict(data, reference_cloud=str(cloud), sidecar=str(sidecar))


def same_reference(binding, path):
    path = Path(path).expanduser().resolve()
    return (path == Path(binding['reference_cloud']).resolve() or
            (path.is_file() and digest(path) == binding['reference_sha256']))


def require_reference_tcp(binding):
    if binding.get('pose_role') != 'tool_tcp' or binding.get('coordinate_frame') not in ('reference', 'ply_file'):
        raise ValueError('该POLY不是参考云坐标的TCP接触轨迹；Base/法兰轨迹请导入带完整坐标标签的JSON，避免重复配准或TCP补偿')


def load_bound_pose_project(poly, binding):
    """No sibling guessing: only a pose file explicitly bound to these POLY bytes."""
    if 'tcp_pose_project' not in binding:
        return None
    from .core import Document
    asset = binding['tcp_pose_project']
    parent = Path(poly).expanduser().resolve().parent
    if not isinstance(asset, dict) or asset.get('file') != 'tcp_poses.json':
        raise ValueError('POLY配套TCP姿态文件绑定无效')
    path = (parent / asset['file']).resolve()
    if path.parent != parent or not path.is_file():
        raise ValueError('POLY缺少同目录配套的 tcp_poses.json；请一并复制，或导入独立的TCP工程')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != asset.get('sha256'):
        raise ValueError('POLY配套TCP姿态文件已改变；请从同一工程重新导出')
    doc = Document.from_payload(json.loads(raw.decode('utf-8-sig')))
    cloud = doc.cloud_path
    if (doc.frame != binding['coordinate_frame'] or doc.pose_role != binding['pose_role'] or
            doc.cloud_unit != binding['reference_unit'] or not cloud or
            not same_reference(binding, path.parent / Path(cloud).expanduser())):
        raise ValueError('POLY与配套TCP工程的参考云、坐标系、位姿角色或单位不一致')
    return path, doc


def write_binding(path, *, cloud_path, cloud_unit, frame, pose_role, pose_project=None):
    """Export is metres. The original cloud keeps its own independent unit."""
    from .core import atomic_write
    path = Path(path).resolve()
    cloud = Path(cloud_path).expanduser().resolve() if cloud_path else None
    name = str(cloud) if cloud else ''
    if cloud:
        try:
            name = Path(os.path.relpath(cloud, path.parent)).as_posix()
        except ValueError:
            pass
    payload = dict(schema=SCHEMA, trajectory_sha256=digest(path), position_unit='m',
                   reference_cloud=name, reference_unit=cloud_unit,
                   reference_sha256=digest(cloud) if cloud and cloud.is_file() else None,
                   coordinate_frame=frame, pose_role=pose_role,
                   note='POLY只有XYZ；如有绑定的TCP JSON，逐点姿态随该JSON提供。')
    if pose_project is not None:
        project = Path(pose_project).resolve()
        if project.parent != path.parent or project.name != 'tcp_poses.json' or pose_role != 'tool_tcp':
            raise ValueError('配套位姿必须是同目录导出的 tcp_poses.json')
        payload['tcp_pose_project'] = dict(file=project.name, sha256=digest(project))
    atomic_write(sidecar_path(path), json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    return payload
