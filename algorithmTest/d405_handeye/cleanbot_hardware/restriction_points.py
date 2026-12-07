"""Offline forbidden spheres, boxes and cylinders in the current robot Base.

URDF collisions use conservative local AABBs transformed as oriented boxes.
The measured straight +flange-Z brush uses conservative capsules.  This is not
mesh/FCL collision checking, point-cloud avoidance, a swept-volume proof, or a
substitute for controller/site checks.  There is no SDK import or device I/O.
"""
import copy
from functools import lru_cache
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .offline_kinematics import Arm
from .tool_model import normalize_tool,tool_cylinders

SCHEMA = 'cleanbot.restriction_points.v1'
FRAME = 'current_robot_base'
UNITS = 'mm'
CHECKER = 'base_frame_urdf_obb_and_straight_brush_capsules.v1'
WORKSPACE_CHECKER = 'base_frame_urdf_obb_brush_capsules_attached_camera_and_environment_obbs.v2'
CYLINDER_CHECKER = 'base_frame_urdf_obb_brush_capsules_and_finite_environment_solids.v3'


def empty_config():
    return {'schema': SCHEMA, 'frame': FRAME, 'units': UNITS, 'enabled': False,
        'clearance_mm': 0., 'points': []}


def camera_template():
    """Measured flange-relative centre, never silently enabled in old documents."""
    return {'enabled': False, 'frame': 'flange', 'center_mm': [73.48, 0., 24.5],
        'size_mm': [85., 42., 104.], 'rpy_deg': [0., 0., 0.]}


def active_config(data):
    """Camera self-collision remains active even without environment obstacles."""
    config = normalize_config(data)
    environment = config['points'] + config.get('boxes', []) + config.get('cylinders', [])
    return (bool(config.get('camera', {}).get('enabled')) or
        (config['enabled'] and any(row['enabled'] for row in environment)))


def _finite(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(name + '必须为有限数值（不能是布尔值）')
    return float(value)


def _vector(value, length, name):
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != length:
        raise ValueError(f'{name}必须有{length}个有限数值')
    return [_finite(v, name) for v in value]


def normalize_config(data):
    """Return an owned canonical snapshot; reject wrong frames/ambiguous values."""
    if not isinstance(data, dict) or data.get('schema') != SCHEMA:
        raise ValueError('限制点配置schema错误，必须是' + SCHEMA)
    if data.get('frame') != FRAME or data.get('units') != UNITS:
        raise ValueError('限制点必须使用当前机械臂Base坐标current_robot_base、单位mm；不能使用world/相机坐标')
    allowed = {'schema', 'frame', 'units', 'enabled', 'clearance_mm', 'points', 'boxes', 'cylinders', 'camera'}
    if set(data) - allowed:
        raise ValueError('未知限制点配置字段：' + ', '.join(sorted(set(data) - allowed)))
    enabled = data.get('enabled', True)
    if type(enabled) is not bool:
        raise ValueError('限制点总开关enabled必须是布尔值')
    clearance = _finite(data.get('clearance_mm', 0.), '限制点安全余量')
    if clearance < 0:
        raise ValueError('限制点安全余量clearance_mm不能为负')
    if not isinstance(data.get('points'), list):
        raise ValueError('限制点points必须是列表')
    points, seen = [], set()
    for row in data['points']:
        if not isinstance(row, dict) or set(row) - {'id', 'label', 'center_mm', 'radius_mm', 'enabled'}:
            raise ValueError('限制点记录必须是id/label/center_mm/radius_mm/enabled对象')
        identity = row.get('id')
        if not isinstance(identity, str) or not identity.strip() or identity != identity.strip():
            raise ValueError('限制点id必须为非空字符串且首尾无空白')
        if identity in seen:
            raise ValueError('限制点id重复：' + identity)
        seen.add(identity)
        label = row.get('label', identity)
        if not isinstance(label, str):
            raise ValueError('限制点label必须为文本：' + identity)
        state = row.get('enabled', True)
        if type(state) is not bool:
            raise ValueError('限制点enabled必须是布尔值：' + identity)
        radius = _finite(row.get('radius_mm'), '限制点半径 ' + identity)
        if radius <= 0:
            raise ValueError('限制点半径radius_mm必须大于0：' + identity)
        points.append({'id': identity, 'label': label,
            'center_mm': _vector(row.get('center_mm'), 3, '限制点坐标 ' + identity),
            'radius_mm': radius, 'enabled': state})
    result = {'schema': SCHEMA, 'frame': FRAME, 'units': UNITS, 'enabled': enabled,
        'clearance_mm': clearance, 'points': points}
    # Omitted extension fields stay omitted, preserving old canonical hashes.
    if 'boxes' in data:
        if not isinstance(data['boxes'], list):raise ValueError('限制区域boxes必须为列表')
        boxes=[]
        for row in data['boxes']:
            if not isinstance(row,dict) or set(row)-{'id','label','center_mm','size_mm','rpy_deg','enabled'}:
                raise ValueError('限制箱字段错误')
            identity=row.get('id')
            if not isinstance(identity,str) or not identity or identity!=identity.strip() or identity in seen:
                raise ValueError('限制箱id为空/重复/含首尾空格')
            seen.add(identity)
            label=row.get('label',identity);state=row.get('enabled',True)
            if not isinstance(label,str) or type(state) is not bool:raise ValueError('限制箱名称/启用状态错误')
            size=_vector(row.get('size_mm'),3,'限制箱XYZ边长')
            if min(size)<=0:raise ValueError('限制箱各边长必须大于0')
            boxes.append(dict(id=identity,label=label,enabled=state,size_mm=size,
                center_mm=_vector(row.get('center_mm'),3,'限制箱中心'),
                rpy_deg=_vector(row.get('rpy_deg',[0,0,0]),3,'限制箱RPY角度')))
        result['boxes']=boxes
    if 'cylinders' in data:
        if not isinstance(data['cylinders'], list):
            raise ValueError('限制区域cylinders必须为列表')
        cylinders = []
        for row in data['cylinders']:
            if not isinstance(row, dict) or set(row) - {'id','label','center_mm','rpy_deg','radius_mm','height_mm','enabled'}:
                raise ValueError('限制圆柱字段错误')
            identity = row.get('id')
            if not isinstance(identity, str) or not identity or identity != identity.strip() or identity in seen:
                raise ValueError('限制圆柱id为空/重复/含首尾空格')
            seen.add(identity)
            label = row.get('label', identity)
            state = row.get('enabled', True)
            if not isinstance(label, str) or type(state) is not bool:
                raise ValueError('限制圆柱名称/启用状态错误')
            radius = _finite(row.get('radius_mm'), '限制圆柱半径')
            height = _finite(row.get('height_mm'), '限制圆柱高度')
            if radius <= 0 or height <= 0:
                raise ValueError('限制圆柱半径和高度必须大于0')
            cylinders.append(dict(id=identity,label=label,enabled=state,radius_mm=radius,height_mm=height,
                center_mm=_vector(row.get('center_mm'),3,'限制圆柱中心'),
                rpy_deg=_vector(row.get('rpy_deg',[0,0,0]),3,'限制圆柱RPY角度')))
        result['cylinders'] = cylinders
    if 'camera' in data:
        camera=data['camera']
        if not isinstance(camera,dict) or set(camera)-{'enabled','frame','center_mm','size_mm','rpy_deg'}:
            raise ValueError('相机长方体配置字段错误')
        if camera.get('frame')!='flange' or type(camera.get('enabled')) is not bool:
            raise ValueError('相机必须以法兰flange为父坐标系，enabled为布尔值')
        size=_vector(camera.get('size_mm'),3,'相机XYZ边长')
        if min(size)<=0:raise ValueError('相机各边长必须大于0')
        result['camera']=dict(enabled=camera['enabled'],frame='flange',size_mm=size,
            center_mm=_vector(camera.get('center_mm'),3,'法兰下相机中心'),
            rpy_deg=_vector(camera.get('rpy_deg',[0,0,0]),3,'相机法兰下RPY角度'))
    return result


def _canonical_digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
        allow_nan=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def config_digest(data):
    return _canonical_digest(normalize_config(data))


def _matrix(raw, name):
    if not isinstance(raw, list) or len(raw) != 4:
        raise ValueError(name + '必须是4x4刚体矩阵')
    values = np.asarray([_vector(row, 4, name) for row in raw])
    rotation = values[:3, :3]
    if (not np.allclose(values[3], [0, 0, 0, 1], atol=1e-9, rtol=0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7, rtol=0)
            or abs(np.linalg.det(rotation) - 1) > 1e-7):
        raise ValueError(name + '不是刚体矩阵')
    return values


def _urdf_origin(element):
    matrix = np.eye(4)
    if element is not None:
        xyz = np.fromstring(element.get('xyz', '0 0 0'), sep=' ')
        rpy = np.fromstring(element.get('rpy', '0 0 0'), sep=' ')
        if xyz.shape != (3,) or rpy.shape != (3,) or not np.isfinite(np.r_[xyz, rpy]).all():
            raise ValueError('URDF collision origin无效')
        matrix[:3, 3] = xyz
        matrix[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
    return matrix


@lru_cache(maxsize=8)
def _skeleton(urdf_path, bounds_path, urdf_hash, bounds_hash):
    """Cached immutable model data; hashes ensure edits cannot reuse old geometry."""
    urdf_bytes = Path(urdf_path).read_bytes()
    bound_bytes = Path(bounds_path).read_bytes()
    if hashlib.sha256(urdf_bytes).hexdigest() != urdf_hash or hashlib.sha256(bound_bytes).hexdigest() != bounds_hash:
        raise ValueError('限制点检查加载时模型文件发生变化')
    root = ET.fromstring(urdf_bytes)
    arm = Arm(urdf_path)
    joints = {j.get('name'): j for j in root.findall('joint')}
    base = joints['J1'].find('parent').get('link')
    children = [joints[f'J{i}'].find('child').get('link') for i in range(1, 9)]
    if base != 'base_link' or children != [f'Link{i}' for i in range(1, 9)]:
        raise ValueError('限制点检查只支持当前官方base_link/Link1..8物理模型，不能静默映射其他URDF')
    data = json.loads(bound_bytes)
    rows = data.get('collision_bounds')
    if not isinstance(rows, list):
        raise ValueError('模型缺少collision_bounds')
    bounds = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('link'), str):
            raise ValueError('collision_bounds记录无效')
        if row['link'] in bounds:
            raise ValueError('collision_bounds的link重复：' + row['link'])
        bounds[row['link']] = row
    mapping = {base: 'right_base_link', **{f'Link{i}': f'right_Link{i}' for i in range(1, 8)},
        'Link8': 'right_tool0'}
    # Verify the renamed bounds skeleton is the same physical chain.  Its world
    # mount and old brush bounds are deliberately NOT used in this Base checker.
    model_joints = data.get('joints')
    if not isinstance(model_joints, list):
        raise ValueError('模型缺少joints，不能验证碰撞包围盒与物理URDF对应')
    parent = base
    for i, child in enumerate(children):
        physical_joint = joints[f'J{i + 1}']
        if (physical_joint.find('parent').get('link') != parent
                or physical_joint.get('type') != ('revolute' if i < 7 else 'fixed')):
            raise ValueError('物理URDF不是预期的单链J1..J8模型')
        candidates = [j for j in model_joints if j.get('parent') == mapping[parent]
            and j.get('child') == mapping[child]]
        if len(candidates) != 1:
            raise ValueError('碰撞模型未唯一覆盖URDF关节：J' + str(i + 1))
        joint = candidates[0]
        origin, axis, active = arm.steps[i]
        if (joint.get('type') != ('revolute' if active else 'fixed')
                or not np.allclose(_matrix(joint.get('origin'), '模型关节origin'), origin, atol=1e-7, rtol=0)):
            raise ValueError('碰撞模型关节与物理URDF不一致：J' + str(i + 1))
        if active and (type(joint.get('index')) is not int or joint['index'] != i
                or not np.allclose(_vector(joint.get('axis'), 3, '模型关节轴'), axis, atol=1e-8, rtol=0)):
            raise ValueError('碰撞模型关节轴/索引不一致：J' + str(i + 1))
        parent = child
    if hashlib.sha256(Path(urdf_path).read_bytes()).hexdigest() != urdf_hash:
        raise ValueError('限制点检查构造FK时物理URDF发生变化')
    names, slots, origins, lows, highs = [], [], [], [], []
    for link in root.findall('link'):
        collisions = link.findall('collision')
        if not collisions:
            continue
        name = link.get('name')
        if name not in mapping or len(collisions) != 1:
            raise ValueError('碰撞模型未完整覆盖物理URDF collision link：' + str(name))
        mapped = mapping[name]
        if mapped not in bounds:
            raise ValueError('碰撞模型缺少物理URDF collision link：' + name)
        row = bounds[mapped]
        origin = _matrix(row.get('origin'), 'collision origin ' + name)
        if not np.allclose(origin, _urdf_origin(collisions[0].find('origin')), atol=1e-7, rtol=0):
            raise ValueError('碰撞包围盒origin与物理URDF不一致：' + name)
        low = np.asarray(_vector(row.get('low'), 3, 'collision low ' + name))
        high = np.asarray(_vector(row.get('high'), 3, 'collision high ' + name))
        if np.any(high <= low):
            raise ValueError('碰撞包围盒范围无效：' + name)
        mesh = collisions[0].find('geometry/mesh')
        if mesh is None:
            raise ValueError('物理URDF collision不是已绑定的mesh：' + name)
        scale = np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
        if scale.shape != (3,) or not np.allclose(scale, [1, 1, 1], atol=0, rtol=0):
            raise ValueError('物理URDF碰撞mesh缩放未绑定：' + name)
        names.append(name)
        slots.append(0 if name == base else children.index(name) + 1)
        origins.append(origin)
        lows.append(low)
        highs.append(high)
    if set(names) != set(mapping):
        raise ValueError('物理URDF未包含完整9个碰撞link')
    steps = []
    for origin, axis, active in arm.steps:
        if active:
            norm = np.linalg.norm(axis)
            if not np.isfinite(norm) or abs(norm - 1) > 1e-8:
                raise ValueError('物理URDF关节轴必须是单位向量')
            x, y, z = axis
            skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            steps.append((origin.copy(), skew, skew @ skew, active))
        else:
            steps.append((origin.copy(), None, None, active))
    arrays = [np.asarray(slots), np.asarray(origins), np.asarray(lows), np.asarray(highs)]
    for array in arrays:
        array.setflags(write=False)
    for origin, skew, skew_sq, _ in steps:
        origin.setflags(write=False)
        if skew is not None:
            skew.setflags(write=False)
            skew_sq.setflags(write=False)
    return tuple(names), tuple(steps), tuple(arrays)


class RestrictionCollisionError(ValueError):
    def __init__(self, detail):
        self.detail = detail
        if detail.get('kind')=='environment_cylinder':
            super().__init__(f'限制圆柱碰撞：{detail["point_id"]}（{detail["label"]}）与{detail["link"]}；'
                f'半径={detail["radius_mm"]:g} mm，高度={detail["height_mm"]:g} mm，'
                f'安全余量={detail["clearance_mm"]:g} mm，保守间隙={detail["gap_mm"]:.3f} mm')
            return
        super().__init__(f'限制点碰撞：{detail["point_id"]}（{detail["label"]}）与{detail["link"]}；'
            f'包络表面距离={detail["distance_mm"]:.3f}mm，限制半径={detail["radius_mm"]:.3f}mm，'
            f'安全余量={detail["clearance_mm"]:.3f}mm，剩余间隙={detail["gap_mm"]:.3f}mm；'
            '坐标=current_robot_base；采用保守包围盒/工具胶囊，不是精确网格')


def box_transform(row):
    """Parent-from-box-centre transform. JSON positions mm, extrinsic XYZ deg."""
    transform=np.eye(4)
    transform[:3,3]=np.asarray(row['center_mm'],float)/1000
    transform[:3,:3]=Rotation.from_euler('xyz',row['rpy_deg'],degrees=True).as_matrix()
    return transform


def obb_gap(first, half_first, second, half_second):
    """SAT signed projection separation (m), conservative Euclidean clearance.

    All 15 axes are tested. A positive value is a lower bound on separation;
    negative means overlap. Comparing it to clearance can reject conservatively
    near diagonal corners; this is not a mesh distance or penetration depth.
    """
    a, b = first[:3, :3], second[:3, :3]
    delta = second[:3, 3] - first[:3, 3]
    cross = np.cross(a.T[:, None, :], b.T[None, :, :]).reshape(9, 3)
    axes = np.concatenate((a.T, b.T, cross))
    norms = np.sqrt(np.einsum('ij,ij->i', axes, axes))
    keep = norms >= 1e-10
    unit = axes[keep] / norms[keep, None]
    first_support = np.abs(unit @ a) @ half_first
    second_support = np.abs(unit @ b) @ half_second
    return float(np.max(np.abs(unit @ delta) - first_support - second_support))


def segment_box_distance(first,last,box,half):
    """Exact line-segment to OBB distance, using piecewise quadratic minima."""
    first=box[:3,:3].T@(first-box[:3,3]);last=box[:3,:3].T@(last-box[:3,3])
    direction=last-first;knots=[0.,1.]
    for i in range(3):
        if abs(direction[i])>1e-15:
            knots.extend(t for face in (-half[i],half[i]) if 0.<(t:=(face-first[i])/direction[i])<1.)
    knots=sorted(set(knots));best=math.inf
    for lo,hi in zip(knots[:-1],knots[1:]):
        middle=first+direction*((lo+hi)/2)
        sign=np.where(middle>half,1.,np.where(middle<-half,-1.,0.))
        intercept=np.where(sign!=0,first-sign*half,0.)
        slope=np.where(sign!=0,direction,0.);denominator=float(slope@slope)
        candidate=np.clip(-float(intercept@slope)/denominator,lo,hi) if denominator>0 else lo
        for t in (lo,hi,candidate):
            point=first+direction*t
            best=min(best,float(np.linalg.norm(np.maximum(np.abs(point)-half,0.))))
    return best


_SIDE_ANGLES = np.arange(8) * math.pi / 8
_CYLINDER_SIDE_TEST_AXES = np.c_[np.cos(_SIDE_ANGLES), np.sin(_SIDE_ANGLES), np.zeros(8)]
_CYLINDER_Z = np.array([0., 0., 1.])
_CYLINDER_TEST_AXES = np.vstack((_CYLINDER_Z, _CYLINDER_SIDE_TEST_AXES))


def _cylinder_support(unit_axes, radius, half_height):
    """Exact support of the finite solid cylinder along local unit axes."""
    return radius * np.hypot(unit_axes[..., 0], unit_axes[..., 1]) + half_height * np.abs(unit_axes[..., 2])


def _cylinder_projection_local(point, radius, half_height):
    nearest = point.copy()
    rad = math.hypot(point[0], point[1])
    if rad > radius:
        nearest[:2] *= radius / rad
    nearest[2] = min(half_height, max(-half_height, point[2]))
    return nearest


def obb_cylinder_gap(box, half_box, cylinder, radius, half_height, *, clearance_m=None):
    """Conservative signed clearance via separating projections in cylinder axes.

    A positive projection proves separation. Testing a finite set of directions
    can reject borderline clear states, but cannot miss a true contact.
    """
    delta = box[:3, 3] - cylinder[:3, 3]
    if clearance_m is not None:
        # Enclosing spheres prove separation without projecting dozens of axes.
        broad_gap = math.hypot(*delta) - math.hypot(*half_box) - math.hypot(radius, half_height)
        if broad_gap > clearance_m + 1e-10:
            return broad_gap
    local_rotation = cylinder[:3, :3].T
    center = local_rotation @ delta
    box_axes = box[:3, :3].T @ cylinder[:3, :3]
    nearest = _cylinder_projection_local(center, radius, half_height)
    cross = np.cross(_CYLINDER_TEST_AXES[:, None, :], box_axes[None, :, :]).reshape(-1, 3)
    axes = np.vstack([box_axes, _CYLINDER_TEST_AXES, cross, center - nearest])
    norm = np.hypot.reduce(axes, axis=1)
    keep = norm > 1e-12
    axes = axes[keep] / norm[keep, None]
    separation = np.abs(axes @ center) - np.abs(axes @ box_axes.T) @ half_box
    return float(np.max(separation - _cylinder_support(axes, radius, half_height)))


def segment_cylinder_distance(first, last, cylinder, radius, half_height, *, clearance_m=None):
    """Conservative distance from a segment to a circular solid with flat caps."""
    local_rotation = cylinder[:3, :3].T
    direction = local_rotation @ (last - first)
    first = local_rotation @ (first - cylinder[:3, 3])
    if clearance_m is not None:
        length_squared = float(direction @ direction)
        t = min(1., max(0., -float(first @ direction) / length_squared)) if length_squared else 0.
        broad_gap = math.hypot(*(first + t * direction)) - math.hypot(radius, half_height)
        if broad_gap > clearance_m + 1e-10:
            return broad_gap

    x, y, z = first
    dx, dy, dz = direction

    def delta(t):
        px, py, pz = x + t * dx, y + t * dy, z + t * dz
        radial = math.hypot(px, py)
        outside = (1. - radius / radial) if radial > radius else 0.
        return px * outside, py * outside, pz - min(half_height, max(-half_height, pz))

    def derivative(offset):
        return offset[0] * dx + offset[1] * dy + offset[2] * dz

    # Squared distance to a closed convex solid has a monotone directional
    # derivative. Bracketing estimates its minimizer, then the final support
    # projection yields a lower bound even with a finite iteration limit.
    last_delta = delta(1.)
    first_delta = delta(0.)
    if derivative(first_delta) >= 0.:
        normal = first_delta
    elif derivative(last_delta) <= 0.:
        normal = last_delta
    else:
        lo, hi = 0., 1.
        for _ in range(32):
            t = (lo + hi) / 2
            if derivative(delta(t)) < 0.:
                lo = t
            else:
                hi = t
        normal = delta((lo + hi) / 2)
    length = math.hypot(*normal)
    if length == 0.:
        return 0.
    axis = np.asarray(normal) / length
    separation = min(float(first @ axis), float((first + direction) @ axis))
    return max(0., separation - float(_cylinder_support(axis, radius, half_height)))


class RestrictionModel:
    def __init__(self, model_root, restriction_config, tool_geometry_mm):
        self.config = normalize_config(restriction_config)
        self.tool = normalize_tool(tool_geometry_mm)
        self.config_sha256 = _canonical_digest(self.config)
        self.tool_sha256 = _canonical_digest(self.tool)
        self.root = Path(model_root)
        urdf = self.root / 'physical_model.urdf'
        bounds = self.root / 'model_bounds.json'
        self.model_sha256 = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (urdf, bounds)}
        self.names, self.steps, arrays = _skeleton(str(urdf.resolve()), str(bounds.resolve()),
            self.model_sha256[urdf.name], self.model_sha256[bounds.name])
        self.slots, self.origins, self.lows, self.highs = arrays
        self.box_centers = (self.lows + self.highs) * .5
        self.box_halves = (self.highs - self.lows) * .5
        self.points = [p for p in self.config['points'] if self.config['enabled'] and p['enabled']]
        self.boxes = [p for p in self.config.get('boxes', []) if self.config['enabled'] and p['enabled']]
        self.cylinders = [p for p in self.config.get('cylinders', []) if self.config['enabled'] and p['enabled']]
        self.camera = self.config.get('camera')
        self.camera_enabled = bool(self.camera and self.camera['enabled'])
        self.enabled = bool(self.points or self.boxes or self.cylinders or self.camera_enabled)
        self.has_cylinders = 'cylinders' in self.config
        self.extended = self.has_cylinders or 'camera' in self.config or 'boxes' in self.config
        self.checker = CYLINDER_CHECKER if self.has_cylinders else WORKSPACE_CHECKER if self.extended else CHECKER
        self.environment_boxes = [(p,box_transform(p),np.asarray(p['size_mm'])/2000) for p in self.boxes]
        self.environment_cylinders = [(p,box_transform(p),p['radius_mm']/1000,p['height_mm']/2000) for p in self.cylinders]
        self.camera_origin = box_transform(self.camera) if self.camera_enabled else None
        self.camera_half = np.asarray(self.camera['size_mm'])/2000 if self.camera_enabled else None
        # Only the fixed flange link and its immediate mounting wrist link are
        # exempt. Link6 and all earlier links remain camera self-collision pairs.
        self.camera_mount_exempt_links = ('Link7','Link8')
        self.centers = np.asarray([p['center_mm'] for p in self.points], float).reshape(-1, 3) / 1000
        self.radii = np.asarray([p['radius_mm'] for p in self.points]) / 1000
        self.clearance = self.config['clearance_mm'] / 1000
        self.expanded_radii = self.radii + self.clearance
        # Capsules contain the displayed straight shaft/cylindrical head, including
        # their flat caps. They intentionally overestimate ends by their radii.
        self.tool_capsules = tool_cylinders(self.tool)

    def summary(self):
        result = {'checker': self.checker, 'frame': FRAME, 'units': UNITS, 'enabled': self.enabled,
            'configured_point_count': len(self.config['points']), 'enabled_point_count': len(self.points),
            'config_sha256': self.config_sha256, 'model_sha256': copy.deepcopy(self.model_sha256),
            'tool_sha256': self.tool_sha256, 'tool_geometry_mm': copy.deepcopy(self.tool),
            'collision_links': list(self.names), 'config': copy.deepcopy(self.config),
            'approximation': 'conservative_URDF_collision_local_AABBs_as_OBBs_and_straight_flange_positive_Z_tool_capsules',
            'tool_axis': 'flange +Z, head axial extent=head_diameter at distal total_length; no second TCP compensation',
            'world_mount_applied': False, 'point_cloud_checked': False,
            'limitations': 'Only configured enabled spheres; conservative false positives possible; no obstacle detour, continuous swept-volume proof, arbitrary bent tool, unsampled environment or point-cloud avoidance.'}
        if self.extended:
            result.update(configured_box_count=len(self.config.get('boxes',[])),enabled_box_count=len(self.boxes),
                camera_enabled=self.camera_enabled,camera=copy.deepcopy(self.camera),
                camera_mount_exempt_links=list(self.camera_mount_exempt_links),
                configured_environment_count=len(self.config['points'])+len(self.config.get('boxes',[])),
                enabled_environment_count=len(self.points)+len(self.boxes),
                camera_self_collision_checked=self.camera_enabled,
                approximation='conservative_URDF_OBBs_and_tool_capsules_against_spheres_and_OBBs_camera_OBB_against_environment_and_nonmount_robot_links',
                limitations='Only configured enabled spheres/boxes and attached camera; camera omits only fixed flange Link8 and immediate mounting Link7; conservative bounds may reject noncolliding meshes. No point-cloud or continuous swept-volume proof.')
        if self.has_cylinders:
            result.update(configured_cylinder_count=len(self.config['cylinders']),enabled_cylinder_count=len(self.cylinders),
                configured_environment_count=result['configured_environment_count']+len(self.config['cylinders']),
                enabled_environment_count=result['enabled_environment_count']+len(self.cylinders),
                approximation='conservative_URDF_OBBs_brush_capsules_and_attached_camera_against_spheres_OBBs_and_finite_cylinders',
                limitations='Only configured enabled spheres/boxes/finite cylinders and attached camera; camera omits only fixed flange Link8 and immediate mounting Link7; conservative bounds may reject noncolliding meshes. No point-cloud or continuous swept-volume proof.')
        return result

    def transforms(self, q_deg):
        """Physical Base -> [base, Link1..8] matrices, without world mounting."""
        q = np.deg2rad(_vector(q_deg, 7, '限制点检查关节角'))
        result = np.empty((9, 4, 4))
        result[0] = np.eye(4)
        transform = np.eye(4)
        for i, (origin, skew, skew_sq, active) in enumerate(self.steps):
            transform = transform @ origin
            if active:
                rotation = np.eye(4)
                rotation[:3, :3] = np.eye(3) + math.sin(q[i]) * skew + (1 - math.cos(q[i])) * skew_sq
                transform = transform @ rotation
            result[i + 1] = transform
        return result

    def _detail(self, point_index, link, distance):
        point = self.points[point_index]
        return {'point_id': point['id'], 'label': point['label'], 'link': link,
            'center_mm': list(point['center_mm']), 'distance_mm': float(distance * 1000),
            'radius_mm': point['radius_mm'], 'clearance_mm': self.config['clearance_mm'],
            'gap_mm': float((distance - self.expanded_radii[point_index]) * 1000),
            'frame': FRAME, 'checker': self.checker}

    def _box_detail(self,row,link,gap,kind='environment_box',camera_world=None):
        detail=dict(point_id=row.get('id','camera'),label=row.get('label','法兰相机'),link=link,
            center_mm=(camera_world[:3,3]*1000).tolist() if camera_world is not None else list(row['center_mm']),
            distance_mm=float(gap*1000),radius_mm=0.,
            clearance_mm=self.config['clearance_mm'],gap_mm=float((gap-self.clearance)*1000),
            frame=FRAME,checker=self.checker,kind=kind,size_mm=list(row['size_mm']))
        if camera_world is not None:
            detail.update(attachment_frame='flange',attachment_center_flange_mm=list(row['center_mm']),
                attachment_rpy_flange_deg=list(row['rpy_deg']))
        return detail

    def _cylinder_detail(self,row,link,gap):
        return dict(point_id=row['id'],label=row['label'],link=link,
            center_mm=list(row['center_mm']),rpy_deg=list(row['rpy_deg']),distance_mm=float(gap*1000),
            radius_mm=row['radius_mm'],height_mm=row['height_mm'],clearance_mm=self.config['clearance_mm'],
            gap_mm=float((gap-self.clearance)*1000),frame=FRAME,checker=self.checker,kind='environment_cylinder')

    def check(self, q_deg):
        """Check one finite q state. Contact also rejects; no device calls."""
        if not self.enabled:
            _vector(q_deg, 7, '限制点检查关节角')
            return {'checked': False, 'enabled_point_count': 0, 'minimum_clearance_mm': None,
                'nearest': None, 'reason': '没有已启用的限制点；未进行限制点碰撞检查'}
        transforms = self.transforms(q_deg)
        world_from_box = transforms[self.slots] @ self.origins
        nearest = None
        if len(self.points):
            delta = self.centers[None, :, :] - world_from_box[:, None, :3, 3]
            local = np.einsum('bji,bpj->bpi', world_from_box[:, :3, :3], delta)
            outside = np.maximum(np.maximum(self.lows[:, None, :] - local, local - self.highs[:, None, :]), 0.)
            # hypot avoids overflow from squaring large but finite JSON coordinates.
            distances = np.hypot.reduce(outside, axis=2)
            gaps = distances - self.expanded_radii
            body_index, point_index = np.unravel_index(int(np.argmin(gaps)), gaps.shape)
            nearest = self._detail(point_index, self.names[body_index], distances[body_index, point_index])
        def consider(candidate):
            nonlocal nearest
            if nearest is None or candidate['gap_mm'] < nearest['gap_mm']:nearest=candidate
        flange = transforms[-1]
        local_tool = (self.centers - flange[:3, 3]) @ flange[:3, :3]
        for name, z0, z1, radius in self.tool_capsules:
            if len(self.points):
                closest = np.clip(local_tool[:, 2], z0, z1)
                delta = local_tool.copy();delta[:, 2] -= closest
                distances_tool = np.hypot.reduce(delta, axis=1) - radius
                point_index = int(np.argmin(distances_tool-self.expanded_radii))
                consider(self._detail(point_index, name, distances_tool[point_index]))
            start=flange[:3,3]+flange[:3,2]*z0;end=flange[:3,3]+flange[:3,2]*z1
            for row,box,half in self.environment_boxes:
                consider(self._box_detail(row,name,segment_box_distance(start,end,box,half)-radius))
            for row,cylinder,environment_radius,half_height in self.environment_cylinders:
                distance=segment_cylinder_distance(start,end,cylinder,environment_radius,half_height,
                                                   clearance_m=self.clearance+radius)
                consider(self._cylinder_detail(row,name,distance-radius))
        body_boxes=world_from_box.copy()
        body_boxes[:,:3,3]+=np.einsum('bij,bj->bi',world_from_box[:,:3,:3],self.box_centers)
        for name,centered,half in zip(self.names,body_boxes,self.box_halves):
            for row,box,environment_half in self.environment_boxes:
                consider(self._box_detail(row,name,obb_gap(centered,half,box,environment_half)))
            for row,cylinder,radius,half_height in self.environment_cylinders:
                gap=obb_cylinder_gap(centered,half,cylinder,radius,half_height,clearance_m=self.clearance)
                consider(self._cylinder_detail(row,name,gap))
        if self.camera_enabled:
            camera_box=flange@self.camera_origin
            for i,point in enumerate(self.points):
                local=camera_box[:3,:3].T@(self.centers[i]-camera_box[:3,3])
                distance=float(np.linalg.norm(np.maximum(np.abs(local)-self.camera_half,0.)))
                consider(self._detail(i,'flange_camera',distance))
            for row,box,half in self.environment_boxes:
                consider(self._box_detail(row,'flange_camera',obb_gap(camera_box,self.camera_half,box,half)))
            for row,cylinder,radius,half_height in self.environment_cylinders:
                gap=obb_cylinder_gap(camera_box,self.camera_half,cylinder,radius,half_height,clearance_m=self.clearance)
                consider(self._cylinder_detail(row,'flange_camera',gap))
            for name,box,half in zip(self.names,body_boxes,self.box_halves):
                if name in self.camera_mount_exempt_links:continue
                consider(self._box_detail(self.camera,'flange_camera ↔ '+name,
                    obb_gap(camera_box,self.camera_half,box,half),'camera_robot_self_collision',camera_box))
            for name,z0,z1,radius in self.tool_capsules:
                start=flange[:3,3]+flange[:3,2]*z0;end=flange[:3,3]+flange[:3,2]*z1
                consider(self._box_detail(self.camera,'flange_camera ↔ '+name,
                    segment_box_distance(start,end,camera_box,self.camera_half)-radius,'camera_tool_collision',camera_box))
        if nearest is None:raise ValueError('已启用限制区域但未构造有效碰撞对')
        if nearest['gap_mm'] <= 1e-7:
            raise RestrictionCollisionError(nearest)
        result = {'checked': True, 'enabled_point_count': len(self.points),
            'enabled_box_count':len(self.boxes),'camera_checked':self.camera_enabled,
            'minimum_clearance_mm': nearest['gap_mm'], 'nearest': nearest}
        if self.has_cylinders:result['enabled_cylinder_count']=len(self.cylinders)
        return result

    check_state = check

    def check_edge(self, first, last, step_deg=.15, cancel=None):
        """Joint-linear samples, including both ends; NOT continuous CCD."""
        first = np.asarray(_vector(first, 7, '限制点路径起点关节角'))
        last = np.asarray(_vector(last, 7, '限制点路径终点关节角'))
        step = _finite(step_deg, '限制点路径采样步长')
        if step <= 0 or step > .15:
            raise ValueError('限制点路径采样步长必须大于0且不超过0.15度')
        count = max(1, math.ceil(float(np.max(np.abs(last - first))) / step))
        minimum, nearest = math.inf, None
        for i in range(count + 1):
            if cancel is not None and cancel():
                raise ValueError('限制点路径检查已取消')
            try:
                result = self.check(first + (last - first) * (i / count))
            except RestrictionCollisionError as error:
                error.detail['edge_sample_index'] = i
                error.detail['edge_sample_count'] = count + 1
                raise
            value = result['minimum_clearance_mm']
            if value is not None and value < minimum:
                minimum, nearest = value, result['nearest']
        return {'checked': self.enabled, 'sampled_states': count + 1, 'audit_step_deg': step,
            'minimum_clearance_mm': minimum if self.enabled else None, 'nearest': nearest}
