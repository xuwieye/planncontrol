"""Metre/xyzw trajectory model; geometry only, deliberately independent of Qt/SDKs."""
from __future__ import annotations

import copy
import csv
import io
import json
import os
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp


def xyz_array(value):
    a = np.asarray(value, dtype=float)
    if a.size == 0:
        return np.empty((0, 3))
    if a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all():
        raise ValueError('XYZ 必须是 N×3 有限数字，内部单位为米')
    return a.copy()


def quaternions(value, count):
    a = np.asarray(value, dtype=float)
    if count == 0 and a.size == 0:
        return np.empty((0, 4))
    if a.shape != (count, 4) or not np.isfinite(a).all():
        raise ValueError('姿态必须是与点位一一对应的 N×4 四元数 [qx,qy,qz,qw]')
    n = np.linalg.norm(a, axis=1)
    if np.any(n < 1e-10):
        raise ValueError('零四元数不能表示姿态')
    a = a / n[:, None]
    for i in range(1, count):
        if np.dot(a[i - 1], a[i]) < 0:
            a[i] *= -1
    return a


def rpy_degrees(q):
    # Extrinsic xyz => Rz(rz) @ Ry(ry) @ Rx(rx), same as existing transforms.py.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        return Rotation.from_quat(q).as_euler('xyz', degrees=True)


def default_quaternions(count):
    return np.tile(Rotation.from_euler('x', 180, degrees=True).as_quat(), (count, 1))


DEFAULT_RADIUS_M = .025
COVERAGE_MODEL = 'tcp_xy_disk_geometric_preview'


def coverage_radii(value, count):
    """Validate a pointwise coverage array or broadcast one radius in metres."""
    radii = np.asarray(value, dtype=float)
    if radii.ndim == 0:
        if not np.isfinite(radii) or radii < 0:
            raise ValueError('覆盖半径必须为非负有限数')
        radii = np.full(count, float(radii))
    if radii.shape != (count,) or not np.isfinite(radii).all() or np.any(radii < 0):
        raise ValueError('覆盖半径必须是与点位对应的非负有限数，内部单位为米')
    return radii.copy()


@dataclass
class Segment:
    xyz: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    quat: np.ndarray | None = None
    name: str = '轨迹段'
    radius_m: np.ndarray | None = None

    def __post_init__(self):
        self.xyz = xyz_array(self.xyz)
        self.quat = quaternions(default_quaternions(len(self.xyz)) if self.quat is None
                                else self.quat, len(self.xyz))
        if self.radius_m is not None:
            self.radius_m = coverage_radii(self.radius_m, len(self.xyz))

    def to_dict(self):
        data = {'name': self.name, 'xyz_m': self.xyz.tolist(), 'quaternion_xyzw': self.quat.tolist()}
        if self.radius_m is not None:
            data['coverage_radius_m'] = self.radius_m.tolist()
        return data

    @classmethod
    def from_dict(cls, data):
        return cls(data['xyz_m'], data['quaternion_xyzw'], str(data.get('name', '轨迹段')),
                   data.get('coverage_radius_m'))


class Surface:
    """Local PCA projection on raw points, not a watertight/collision surface."""
    def __init__(self, points):
        self.points = xyz_array(points)
        if len(self.points) < 3:
            raise ValueError('表面拟合至少需要三个点')
        self.tree = cKDTree(self.points)

    def project(self, points, max_distance_m=.02, k=20):
        query = xyz_array(points)
        if max_distance_m <= 0 or not np.isfinite(max_distance_m):
            raise ValueError('贴面最大距离必须大于零')
        distances, indices = self.tree.query(query, k=min(max(3, k), len(self.points)))
        if np.any(distances[:, 0] > max_distance_m):
            raise ValueError('部分轨迹离点云过远，超出贴面距离；已取消本次操作')
        patches = self.points[indices]
        centres = patches.mean(axis=1)
        offsets = patches - centres[:, None, :]
        _, values, vh = np.linalg.svd(offsets, full_matrices=False)
        if np.any(values[:, 1] < 1e-10):
            raise ValueError('局部点云退化为直线，不能确定表面法向')
        normals = vh[:, -1, :]
        projected = query - np.einsum('ij,ij->i', query - centres, normals)[:, None] * normals
        nearest_distance, _ = self.tree.query(projected)
        movement = np.linalg.norm(projected - query, axis=1)
        if np.any(movement > max_distance_m) or np.any(nearest_distance > max_distance_m):
            raise ValueError('局部贴面结果越界；请缩小 ROI 或调整距离')
        return projected, normals


def frames_from_z(points, z_axes):
    points = xyz_array(points)
    z_axes = xyz_array(z_axes)
    if len(z_axes) != len(points) or np.any(np.linalg.norm(z_axes, axis=1) < 1e-9):
        raise ValueError('每个点必须有非零 Z 方向')
    if len(points) < 2:
        tangents = np.tile([1., 0, 0], (len(points), 1))
    else:
        tangents = np.gradient(points, axis=0)
    matrices = []
    previous_x = None
    for tangent, z in zip(tangents, z_axes):
        z = z / np.linalg.norm(z)
        x = tangent - z * np.dot(tangent, z)
        if np.linalg.norm(x) < 1e-8 and previous_x is not None:
            x = previous_x - z * np.dot(previous_x, z)
        if np.linalg.norm(x) < 1e-8:
            helper = np.eye(3)[np.argmin(np.abs(z))]
            x = helper - z * np.dot(helper, z)
        x /= np.linalg.norm(x)
        if previous_x is not None and np.dot(x, previous_x) < 0:
            x = -x
        y = np.cross(z, x)
        matrices.append(np.column_stack((x, y, z)))
        previous_x = x
    return quaternions(Rotation.from_matrix(np.asarray(matrices)).as_quat(), len(points))


def resample(segment, step_m=.005, smooth=0., surface=None, max_projection_m=.02):
    """Arc-length knots; spline XYZ, shortest-arc quaternion interpolation, no segment joining."""
    if not np.isfinite([step_m, smooth]).all() or step_m <= 0 or not 0 <= smooth <= 1:
        raise ValueError('采样间距必须大于零；圆滑强度必须为 0～1')
    points = segment.xyz
    if len(points) < 2:
        raise ValueError('至少两个轨迹点才能重采样')
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-10]
    # Do not silently delete in-place rotations.
    removed = np.flatnonzero(~keep)
    for i in removed:
        angle = (Rotation.from_quat(segment.quat[i - 1]).inv()
                 * Rotation.from_quat(segment.quat[i])).magnitude()
        if angle > 1e-5:
            raise ValueError('包含同位置不同姿态的原地旋转；请分段处理，不能按距离采样')
        if segment.radius_m is not None and abs(segment.radius_m[i - 1] - segment.radius_m[i]) > 1e-10:
            raise ValueError('同位置的覆盖半径不同；请分段处理，不能按距离采样')
    points, qs = points[keep], segment.quat[keep]
    if len(points) < 2:
        raise ValueError('轨迹点全部重复，无法生成曲线')
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    count = int(np.ceil(s[-1] / step_m)) + 1
    if count > 50000:
        raise ValueError('采样后超过 50000 点，请增大采样间距')
    u = np.linspace(0, s[-1], max(2, count))
    if smooth > 0:
        control = points.copy()
        if len(points) > 2:
            average = (points[:-2] + 2 * points[1:-1] + points[2:]) / 4
            control[1:-1] = points[1:-1] * (1 - smooth) + average * smooth
        dense_u = np.linspace(0, s[-1], max(500, count * 8))
        dense_xyz = make_interp_spline(s, control, k=min(3, len(points) - 1))(dense_u)
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(dense_xyz, axis=0), axis=1))]
        count = max(2, int(np.ceil(arc[-1] / step_m)) + 1)
        if count > 50000:
            raise ValueError('圆滑后超过 50000 点，请增大采样间距')
        output_arc = np.linspace(0, arc[-1], count)
        u = np.interp(output_arc, arc, dense_u)
        result = make_interp_spline(s, control, k=min(3, len(points) - 1))(u)
    else:
        result = np.column_stack([np.interp(u, s, points[:, axis]) for axis in range(3)])
    before_projection = result.copy()
    if surface is not None:
        result, _ = surface.project(result, max_projection_m)
    result[0], result[-1] = points[0], points[-1]
    rotations = Slerp(s, Rotation.from_quat(qs))(u).as_quat()
    radii = None if segment.radius_m is None else np.interp(u, s, segment.radius_m[keep])
    outcome = Segment(result, rotations, segment.name, radii)
    # Compare against original piecewise-linear path, not the input point set.
    nearest = np.full(len(result), np.inf)
    for a, b in zip(points[:-1], points[1:]):
        d = b - a
        t = np.clip((result - a) @ d / np.dot(d, d), 0, 1)
        nearest = np.minimum(nearest, np.linalg.norm(result - (a + t[:, None] * d), axis=1))
    return outcome, {'points_before': len(segment.xyz), 'points_after': len(result),
                     'max_path_deviation_mm': float(nearest.max() * 1000),
                     'max_projection_mm': float(np.linalg.norm(result - before_projection, axis=1).max() * 1000)}


def smooth_orientations(segment, strength=.5, iterations=2):
    if not 0 <= strength <= 1 or not 1 <= iterations <= 100:
        raise ValueError('姿态平滑参数越界')
    qs = segment.quat.copy()
    for _ in range(iterations):
        updated = qs.copy()
        for i in range(1, len(qs) - 1):
            mean = Slerp([0, 1], Rotation.from_quat(qs[[i - 1, i + 1]]))([.5]).as_quat()[0]
            updated[i] = Slerp([0, 1], Rotation.from_quat([qs[i], mean]))([strength]).as_quat()[0]
        qs = updated
    return Segment(segment.xyz, qs, segment.name, segment.radius_m)


def atomic_write(path, content):
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        suffix = time.strftime('%Y%m%d_%H%M%S') + '_' + str(time.time_ns() % 1000000000)
        backup = path.with_name(path.name + '.' + suffix + '.bak')
        backup.write_bytes(path.read_bytes())
    tmp = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', newline='', dir=path.parent,
                                         prefix=path.name + '.', suffix='.tmp', delete=False) as stream:
            tmp = stream.name
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None and os.path.exists(tmp):
            os.unlink(tmp)
    return path


class Document:
    def __init__(self, segments=None, *, frame='reference', cloud_path='', cloud_unit='m',
                 pose_role='tool_tcp', metadata=None, default_radius_m=DEFAULT_RADIUS_M):
        self.segments = segments or [Segment()]
        self.frame = str(frame)
        self.cloud_path = str(cloud_path)
        self.cloud_unit = cloud_unit
        if pose_role not in ('tool_tcp','zero_tool_flange'):
            raise ValueError('未知位姿角色')
        self.pose_role = pose_role
        self.default_radius_m = float(coverage_radii(default_radius_m, 1)[0])
        if self.pose_role == 'tool_tcp':
            self.segments = [s if s.radius_m is not None else Segment(s.xyz, s.quat, s.name, self.default_radius_m)
                             for s in self.segments]
        else:
            self.segments = [s if s.radius_m is None else Segment(s.xyz, s.quat, s.name)
                             for s in self.segments]
        self.metadata = copy.deepcopy(metadata or {})
        self._undo, self._redo = [], []
        self.dirty = False

    def payload(self):
        data = {'schema': 'cleanbot.surface_trajectory.v1', 'coordinate_frame': self.frame,
                'position_unit': 'm', 'orientation': 'quaternion_xyzw', 'pose_role': self.pose_role,
                'metadata': copy.deepcopy(self.metadata),
                'cloud_path': self.cloud_path, 'cloud_unit': self.cloud_unit,
                'execution_ready': False, 'segments': [s.to_dict() for s in self.segments]}
        if self.pose_role == 'tool_tcp':
            data.update(default_coverage_radius_m=self.default_radius_m, coverage_model=COVERAGE_MODEL)
        return data

    @classmethod
    def from_payload(cls, data):
        if data.get('schema') != 'cleanbot.surface_trajectory.v1':
            raise ValueError('不是本编辑器的工程文件')
        if (data.get('position_unit') != 'm' or data.get('orientation') != 'quaternion_xyzw'
                or data.get('pose_role') not in ('tool_tcp','zero_tool_flange')):
            raise ValueError('工程单位/姿态/TCP 约定不匹配，拒绝隐式转换')
        if not str(data.get('coordinate_frame', '')).strip():
            raise ValueError('缺少坐标系名称')
        if data.get('cloud_unit') not in ('m', 'mm'):
            raise ValueError('工程点云单位必须是 m 或 mm')
        if data['pose_role'] == 'tool_tcp' and data.get('coverage_model', COVERAGE_MODEL) != COVERAGE_MODEL:
            raise ValueError('不支持该工程的覆盖模型，拒绝隐式转换')
        return cls([Segment.from_dict(s) for s in data['segments']], frame=data['coordinate_frame'],
                   cloud_path=data.get('cloud_path', ''), cloud_unit=data['cloud_unit'],
                   pose_role=data['pose_role'], metadata=data.get('metadata'),
                   default_radius_m=data.get('default_coverage_radius_m', DEFAULT_RADIUS_M))

    def checkpoint(self):
        self._undo.append(copy.deepcopy(self.payload()))
        self._undo = self._undo[-60:]
        self._redo.clear()
        self.dirty = True

    def _restore(self, payload):
        doc = self.from_payload(payload)
        self.segments, self.frame = doc.segments, doc.frame
        self.cloud_path, self.cloud_unit = doc.cloud_path, doc.cloud_unit
        self.pose_role, self.metadata = doc.pose_role, doc.metadata
        self.default_radius_m = doc.default_radius_m
        self.dirty = True

    def undo(self):
        if self._undo:
            self._redo.append(self.payload())
            self._restore(self._undo.pop())

    def redo(self):
        if self._redo:
            self._undo.append(self.payload())
            self._restore(self._redo.pop())

    def _portable_payload(self, directory):
        payload = self.payload()
        if self.cloud_path:
            from .poly_binding import digest
            cloud = Path(self.cloud_path).expanduser().resolve()
            try:
                payload['cloud_path'] = Path(os.path.relpath(cloud, directory)).as_posix()
            except ValueError:  # Windows paths on different drives.
                payload['cloud_path'] = str(cloud)
            if self.pose_role == 'tool_tcp' and cloud.is_file():
                payload['reference_cloud_sha256'] = digest(cloud)
        return payload

    def save(self, path):
        path = Path(path).resolve()
        payload = self._portable_payload(path.parent)
        atomic_write(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        self.dirty = False

    @classmethod
    def load(cls, path):
        path = Path(path).resolve()
        doc = cls.from_payload(json.loads(path.read_text(encoding='utf-8-sig')))
        if doc.cloud_path and not Path(doc.cloud_path).is_absolute():
            doc.cloud_path = str((path.parent / doc.cloud_path).resolve())
        return doc

    def export(self, directory):
        if not any(len(s.xyz) for s in self.segments):
            raise ValueError('没有轨迹可以导出')
        directory = Path(directory)
        text = io.StringIO(newline='')
        writer = csv.writer(text)
        is_tcp = self.pose_role == 'tool_tcp'
        header = ['segment', 'point', 'x_mm', 'y_mm', 'z_mm', 'rx_deg', 'ry_deg', 'rz_deg',
                  'qx', 'qy', 'qz', 'qw', 'coordinate_frame', 'pose_role']
        if is_tcp:
            header.append('coverage_radius_mm')
        writer.writerow(header)
        poly = []
        for sid, segment in enumerate(self.segments):
            for i, (p, q) in enumerate(zip(segment.xyz, segment.quat)):
                row = [sid + 1, i + 1, *(p * 1000), *rpy_degrees(q), *q, self.frame, self.pose_role]
                if is_tcp:
                    row.append(segment.radius_m[i] * 1000)
                writer.writerow(row)
                poly.append(' '.join(f'{x:.12g}' for x in p))
            poly.append('')
        stem='flange_poses' if self.pose_role=='zero_tool_flange' else 'tcp_poses'
        atomic_write(directory / (stem+'.csv'), text.getvalue())
        atomic_write(directory / 'trajectory.poly', '\n'.join(poly) + '\n')
        # Preserve the full TCP pose separately; POLY remains interoperable XYZ.
        project = directory / (stem+'.json')
        payload = self._portable_payload(directory.resolve())
        atomic_write(project, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        from .poly_binding import write_binding
        write_binding(directory / 'trajectory.poly', cloud_path=self.cloud_path,
                      cloud_unit=self.cloud_unit, frame=self.frame, pose_role=self.pose_role,
                      pose_project=project if self.pose_role == 'tool_tcp' else None)
        atomic_write(directory / 'README.txt',
                     '离线几何轨迹，非已审核运动程序。位姿角色='+self.pose_role+'；坐标系='+self.frame+'。\n'
                     'JSON: m + quaternion xyzw；CSV: mm + xyz外旋角deg。\n'
                     'R=Rz(rz)@Ry(ry)@Rx(rx)。按pose_role判断TCP或法兰；POLY仅XYZ、米、空行分段，不含姿态。\n'
                     'trajectory.poly.meta.json记录坐标、单位及校验；TCP导出还绑定tcp_poses.json。迁移请一起复制，并保留相对点云路径。\n'
                     + ('本文件已是法兰轨迹，勿再次补偿TCP。仍需IK、完整路径/碰撞与速度检查。\n'
                        if self.pose_role=='zero_tool_flange' else
                        'TCP覆盖半径仅用于几何预览；JSON记录米，CSV记录毫米，POLY不包含半径。\n'
                        '必须明确配准/当前Base，再做一次TCP反算、IK、完整路径/碰撞与速度检查。\n'))
        return directory
