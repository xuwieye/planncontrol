"""Read the camera evidence tied to a ④ sample or a saved ④ merge."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from calib import cloud
from camera import OPENCV_DISTORTION, same_wrist_camera
from trajectory_editor.poly_binding import digest
from utils import transforms


class ObservationError(RuntimeError):
    pass


@dataclass(frozen=True)
class DepthView:
    name: str
    base_from_depth: np.ndarray
    intrinsics: dict
    depth_m: np.ndarray
    near_far_m: tuple

    def rays(self, pixels):
        pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        if self.intrinsics.get('model') == OPENCV_DISTORTION:
            return cloud.deproject_opencv(pixels, np.ones(len(pixels)), self.intrinsics)
        center = np.array([self.intrinsics['ppx'], self.intrinsics['ppy']])
        focal = np.array([self.intrinsics['fx'], self.intrinsics['fy']])
        return np.column_stack(((pixels - center) / focal, np.ones(len(pixels))))

    def project(self, points):
        pixels, valid, _ = cloud.project_to_color(points, self.intrinsics, prefer_sdk=False)
        return pixels, valid

    def measured(self):
        rows, cols = np.nonzero(self.depth_m)
        z = self.depth_m[rows, cols]
        points = self.rays(np.column_stack((cols, rows))) * z[:, None]
        return cloud.transform(points, self.base_from_depth)


def _read(path, files):
    raw = path.read_bytes()
    files[str(path)] = sha256(raw).hexdigest()
    return json.loads(raw.decode('utf-8-sig'))


def optical_sample(path):
    """Recognize the exact source named by a ④ scan.json sidecar."""
    path = Path(path)
    sidecar = path.parent / 'scan.json'
    if not sidecar.is_file():
        return None
    try:
        record = json.loads(sidecar.read_text(encoding='utf-8-sig'))
        raw = record.get('cloud') or {}
        optimized = record.get('lingbot') or {}
        names = {raw.get('file'), raw.get('ply_file'), optimized.get('cloud_file'), optimized.get('ply_file')}
        if path != sidecar and path.name not in names:
            return None
        if raw.get('frame', record.get('frame')) != 'rgb_optical':
            raise ObservationError('④单帧缺少明确的 RGB 光轴坐标标记')
        cloud_path = path if path != sidecar else sidecar.parent / str(raw.get('file') or 'cloud_00.npz')
        if cloud_path.parent != sidecar.parent:
            raise ObservationError('④单帧点云路径超出采样目录')
        return sidecar, cloud_path
    except (OSError, ValueError, AttributeError, TypeError) as exc:
        raise ObservationError(f'无法读取④采样记录 {sidecar.name}：{exc}') from exc


def _pose(value, label):
    try:
        matrix = np.asarray(value, dtype=np.float64).reshape(4, 4)
        if (not np.isfinite(matrix).all() or not transforms.is_rotation(matrix)
                or not np.allclose(matrix[3], (0., 0., 0., 1.), atol=1e-8)):
            raise ValueError('需要合法的刚体矩阵')
    except (ValueError, TypeError) as exc:
        raise ObservationError(f'{label}：{exc}') from exc
    return matrix


def _snapshot_handeye(session, files):
    meta_path = session / 'meta.json'
    meta = _read(meta_path, files) if meta_path.is_file() else {}
    return meta.get('handeye') or {}, meta.get('camera') or {}


def _handeye(path, camera, files):
    path = Path(path).expanduser().resolve()
    path = path / 'result.json' if path.is_dir() else path
    record = _read(path, files)
    declared = record.get('camera') or {}
    if (not same_wrist_camera(camera, declared) or
            (camera.get('serial') and declared.get('serial') and camera['serial'] != declared['serial'])):
        raise ObservationError('当前手眼标定与该采样的相机不一致，请在④选择同一台相机的标定结果')
    return _pose(record.get('X'), '手眼 X')


def _view(path, record, session_camera, base_from_camera, files):
    camera = {**session_camera, **(record.get('camera') or {})}
    intr = (camera.get('streams') or {}).get('depth') or {}
    if not all(intr.get(k) is not None for k in ('fx', 'fy', 'ppx', 'ppy')):
        return None
    valid_intrinsics = np.asarray([intr[k] for k in ('fx', 'fy', 'ppx', 'ppy')], dtype=float)
    if not np.isfinite(valid_intrinsics).all() or np.any(valid_intrinsics[:2] <= 0):
        return None
    if intr.get('model') != OPENCV_DISTORTION and np.any(np.abs(intr.get('coeffs') or [0.]) > 1e-8):
        return None
    color_from_depth = cloud.depth_to_color_matrix(camera.get('extrinsics'))
    scale = float(camera.get('depth_scale_m') or 0.)
    paths = sorted(path.parent.glob('depth_[0-9]*.png'))
    if color_from_depth is None or not np.isfinite(scale) or scale <= 0 or not paths:
        return None
    hashes = {str(p): digest(p) for p in paths}
    raw = cloud.median_depth(paths)
    if (int(intr.get('h') or raw.shape[0]), int(intr.get('w') or raw.shape[1])) != raw.shape:
        return None
    if any(digest(p) != hashes[str(p)] for p in paths):
        raise ObservationError(f'{path.parent.name} 原始深度在读取期间变化，请重新加载')
    files.update(hashes)
    limits = (record.get('cloud') or {}).get('depth_range_m') or (0.15, 1.50)
    near, far = (float(v) for v in limits)
    if not 0 < near < far < np.inf:
        return None
    depth = raw.astype(np.float32) * scale
    depth[(depth < near) | (depth > far)] = 0.
    if not np.any(depth):
        return None
    return DepthView(path.parent.name, base_from_camera @ color_from_depth, intr, depth, (near, far))


def source_context(path, *, selected_handeye=None):
    """Load the effective camera poses. Missing legacy evidence stays explicit."""
    sample = optical_sample(path)
    files = {}
    if sample is not None:
        record_path, cloud_path = sample
        record = _read(record_path, files)
        session = record_path.parent.parent.parent
        saved, session_camera = _snapshot_handeye(session, files)
        camera = {**session_camera, **(record.get('camera') or {})}
        if saved.get('X') is not None and session_camera and same_wrist_camera(camera, session_camera):
            X = _pose(saved['X'], '会话手眼 X')
        elif selected_handeye:
            X = _handeye(selected_handeye, camera, files)
        else:
            raise ObservationError('④单帧需要手眼标定。请选择④里的结果，或加载已绑定手眼的会话')
        base_from_camera = _pose(record.get('flange_matrix'), '④单帧法兰位姿') @ X
        view = _view(record_path, record, session_camera, base_from_camera, files)
        return {'cloud_path': cloud_path, 'base_from_camera': base_from_camera,
                'views': (view,) if view is not None else (), 'expected_views': 1,
                'observation_files': files}

    if path.name != 'merged.npz' or path.parent.name != 'stitched':
        return {}
    merge_path = path.parent / 'meta.json'
    if not merge_path.is_file():
        return {}
    merge = _read(merge_path, files)
    if merge.get('frame') != 'base(robot)' or (merge.get('files') or {}).get('merged_npz') != path.name:
        return {}
    names = (merge.get('samples') or {}).get('names') or []
    names = [name for name in names if isinstance(name, str)
             and name.startswith('scan_') and name[5:].isdigit()]
    session = path.parent.parent
    saved, session_camera = _snapshot_handeye(session, files)
    binding = merge.get('handeye') or {}
    active_poses = {row.get('name'): row for row in merge.get('per_sample') or []}
    X = None
    if (saved.get('X') is not None and binding.get('session') and saved.get('session') == binding['session']
            and saved.get('created') == binding.get('created')):
        X = _pose(saved['X'], '拼接手眼 X')
    elif binding.get('path') and Path(binding['path']).is_file():
        X = _handeye(binding['path'], session_camera, files)
    views = []
    for name in dict.fromkeys(names):
        record_path = session / 'samples' / name / 'scan.json'
        if not record_path.is_file():
            continue
        record = _read(record_path, files)
        row = active_poses.get(name, {})
        camera_pose = row.get('T_base_from_camera')
        if camera_pose is not None:
            base_from_camera = _pose(camera_pose, f'{name} 拼接相机位姿')
        elif X is not None and record.get('flange_matrix') is not None and row.get('camera_origin_m') is not None:
            base_from_camera = _pose(record['flange_matrix'], f'{name} 法兰位姿') @ X
            if not np.allclose(base_from_camera[:3, 3], row['camera_origin_m'], atol=2e-6, rtol=0.):
                continue
        else:
            continue
        view = _view(record_path, record, session_camera, base_from_camera, files)
        if view is not None:
            views.append(view)
    return {'views': tuple(views), 'expected_views': len(names), 'observation_files': files}
