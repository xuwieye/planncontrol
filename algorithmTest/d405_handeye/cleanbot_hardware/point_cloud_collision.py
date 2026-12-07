"""Offline collision checks against the registered workpiece points in current Base."""
import hashlib
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.spatial import cKDTree

POLICY = 'registered_reference_points_arm_camera_v2'
LEGACY_POLICY = 'registered_reference_points_arm_brush_v1'
ASSET = 'point_cloud_current_base.npy'
CLEARANCE_MM = 5.
MAX_BETWEEN_SAMPLES_MM = 4.


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def geometry_reference(payload):
    """Read the declared input; don't take display points or guess a Base transform."""
    name = payload.get('reference_cloud')
    if name is None or name == '':
        return None
    if not isinstance(name, str) or not name.strip():
        raise ValueError('⑥配准参考云路径无效')
    if payload.get('base_frame') != 'current_robot_base':
        raise ValueError('点云避碰要求轨迹在当前机器人Base系')
    from calib.reference_registration import validate_rigid_matrix
    base = payload.get('base_position_compensation') or {}
    transform = validate_rigid_matrix(base.get('T_current_base_from_reference', payload.get('T_base_from_reference')))
    if 'T_base_from_reference' in payload and not np.allclose(
            transform, validate_rigid_matrix(payload['T_base_from_reference']), atol=1e-8, rtol=0):
        raise ValueError('⑥轨迹与点云的当前Base配准矩阵不一致')
    if 'T_current_base_from_capture_base' in base and 'T_capture_base_from_reference' in base:
        expected = (validate_rigid_matrix(base['T_current_base_from_capture_base']) @
                    validate_rigid_matrix(base['T_capture_base_from_reference']))
        if not np.allclose(transform, expected, atol=1e-8, rtol=0):
            raise ValueError('⑥点云配准与底盘补偿结果不一致')
    normal = payload.get('input_unit_normalization', {}).get('original_loaded_files', {}).get('reference', {})
    if normal.get('path'):
        saved, declared = Path(normal['path']).expanduser(), Path(name).expanduser()
        if saved != declared:
            if declared.is_absolute() or not saved.is_absolute() or saved.parts[-len(declared.parts):] != declared.parts:
                raise ValueError('⑥点云单位记录属于另一份参考云；请在⑤重新加载并配准')
            name = str(saved)
    scale = normal.get('scale')
    if scale is not None and (type(scale) not in (float, int) or scale not in (.001, 1.)):
        raise ValueError('⑥参考云原始单位记录无效')
    result = dict(reference_cloud=name, input_unit={.001: 'mm', 1.: 'm', None: 'auto'}[scale],
                  T_current_base_from_reference=transform.tolist())
    if normal.get('sha256') is not None:
        result['expected_input_sha256'] = normal['sha256']
    return result


def snapshot_reference(payload, geometry_path, destination, cancel=None):
    binding = geometry_reference(payload)
    if binding is None:
        return None, None
    from calib.reference_registration import load_cloud, transform_points
    name = Path(binding['reference_cloud']).expanduser()
    if not name.is_absolute():
        name = Path(geometry_path).resolve().parent / name
    _cancel(cancel)
    try:
        before = file_sha256(name)
        if binding.get('expected_input_sha256', before) != before:
            raise ValueError('参考云文件自⑤加载/配准后已变化')
        cloud = load_cloud(name, unit=binding['input_unit'])
        if file_sha256(name) != before:
            raise ValueError('检查期间参考云文件发生变化')
    except (OSError, ValueError, RuntimeError) as error:
        raise ValueError(f'无法准备⑥点云避碰：{error}；请在⑤核对参考云并重新生成轨迹') from error
    _cancel(cancel)
    xyz = _points(transform_points(cloud['xyz'], binding['T_current_base_from_reference']))
    destination = Path(destination)
    with NamedTemporaryFile(dir=destination.parent, prefix='.cloud-', suffix='.npy', delete=False) as f:
        temporary = Path(f.name)
        try:
            np.save(f, xyz, allow_pickle=False)
            f.close()
            _cancel(cancel)
            os.replace(temporary, destination)
        finally:
            f.close()
            temporary.unlink(missing_ok=True)
    return xyz, dict(binding, policy=POLICY, frame='current_robot_base', units='m',
        raw_input_sha256=before, raw_input_scale=cloud['scale'], points=len(xyz),
        asset=destination.name, asset_sha256=file_sha256(destination),
        clearance_mm=CLEARANCE_MM, max_between_samples_mm=MAX_BETWEEN_SAMPLES_MM)


def _cancel(cancel):
    if cancel and cancel():
        raise ValueError('点云避碰检查已取消')


def _points(xyz):
    xyz = np.asarray(xyz, dtype=np.float64, order='C')
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 3 or not np.isfinite(xyz).all():
        raise ValueError('点云避碰需要至少三个有效的米制XYZ点')
    return xyz


def load_snapshot(path, record):
    # Hash the same bytes NumPy parses, even if the path changes during a read.
    from io import BytesIO
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != record.get('asset_sha256'):
        raise ValueError('点云碰撞检查快照内容变化，请回⑥重新逆解')
    points = _points(np.load(BytesIO(raw), allow_pickle=False))
    if len(points) != record.get('points'):
        raise ValueError('点云碰撞快照点数与⑥报告不一致')
    return points


def record_cloud_check(report, snapshot, checked_states):
    """Attach the scope of a fresh audit without changing its source report."""
    record = dict(snapshot, policy=POLICY, checked_states=checked_states)
    record.pop('brush_face_depth_mm', None)
    record.pop('brush_contact_path_mm', None)
    report['point_cloud_check'] = record
    report['check_scope']['point_cloud_collision_checked'] = checked_states > 0
    coverage = '逐点逆解候选' if report.get('verification_mode') == 'point_only' else '名义路径'
    note = f'配准点云检查按采样点、机械臂连杆包围盒及已启用的法兰相机包围盒覆盖{coverage}。'
    legacy_note = '点云检查限于⑤配准参考云采样点、URDF包围盒及工具圆柱；不覆盖未扫描障碍或实机力控偏移。'
    report['limitations'] = [item for item in report.get('limitations', []) if item not in (note, legacy_note)]
    report['limitations'].append(note)


def cloud_check_disabled(report):
    """An intentional opt-out must never look like a check that passed."""
    review = report.get('point_cloud_review')
    selected = report.get('search_options', {}).get('point_cloud_mode') == 'disabled'
    recorded = isinstance(review, dict) and review.get('status') == 'disabled'
    if not selected and not recorded:
        return False
    if (not selected or not recorded or 'point_cloud_check' in report or
            report.get('check_scope', {}).get('point_cloud_collision_checked') is not False):
        raise ValueError('配准点云关闭状态与报告检查记录不一致；请重新逆解')
    return True


def check_binding(payload, report, evidence=None):
    """Cross-check the geometry, report and (if supplied) portable program evidence."""
    scope = report.get('check_scope', {})
    record = report.get('point_cloud_check')
    evidence_has_cloud = evidence is not None and 'point_cloud' in evidence
    disabled = cloud_check_disabled(report)
    if evidence is not None and (('point_cloud_disabled' in evidence) != disabled or
            (disabled and (evidence_has_cloud or evidence['point_cloud_disabled'] is not True))):
        raise ValueError('轨迹程序的配准点云关闭状态与逆解报告不一致')
    if disabled:
        return None
    if record is None and scope.get('point_cloud_collision_checked') is not True and not evidence_has_cloud:
        reference = (payload.get('input_unit_normalization', {}).get('original_loaded_files', {})
                     .get('reference', {}))
        if payload.get('reference_cloud') and (reference.get('sha256') or
                report.get('search_options',{}).get('point_cloud_mode')=='manual'):
            raise ValueError('⑥几何绑定了参考云，但缺少点云检查报告；请完成点云避碰')
        return None  # Old programs explicitly remain unchecked against a cloud.
    reference = geometry_reference(payload)
    if (not isinstance(record, dict) or reference is None or
            scope.get('point_cloud_collision_checked') is not True or
            any(record.get(k) != value for k, value in reference.items())):
        raise ValueError('⑥点云避碰报告与几何源不绑定；请重新逆解')
    static = dict(policy=POLICY, frame='current_robot_base', units='m', asset=ASSET,
        clearance_mm=CLEARANCE_MM, max_between_samples_mm=MAX_BETWEEN_SAMPLES_MM)
    if record.get('policy') == LEGACY_POLICY:
        # Existing successful reports also checked arm links and the enabled camera.
        static.update(policy=LEGACY_POLICY, brush_face_depth_mm=2., brush_contact_path_mm=6.)
    if (any(record.get(k) != value for k, value in static.items()) or
            type(record.get('points')) is not int or record['points'] < 3 or
            type(record.get('checked_states')) is not int or record['checked_states'] <= 0 or
            record.get('raw_input_scale') not in (.001, 1.)):
        raise ValueError('⑥点云避碰范围或检查配置不完整；请重新逆解')
    for k in ('raw_input_sha256', 'asset_sha256'):
        value = record.get(k)
        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('⑥点云文件摘要无效')
    if ((record['input_unit'] in ('mm', 'm') and record['raw_input_scale'] != (.001 if record['input_unit']=='mm' else 1.)) or
            record['raw_input_sha256'] != record.get('expected_input_sha256', record['raw_input_sha256'])):
        raise ValueError('⑥点云输入与⑤载入的文件不一致')
    asset = dict(path=ASSET, sha256=record['asset_sha256'])
    if evidence is not None and evidence.get('point_cloud') != asset:
        raise ValueError('⑧程序丢失了⑥核验的点云快照绑定')
    return asset


def bound_scene(program, report, root, payload=None):
    """Use the exact Base-frame XYZ snapshot without touching the scan device."""
    if 'point_cloud' not in program['evidence']:
        return None
    from .editor_program import _asset
    root = Path(root)
    if payload is None:
        from calib.trajectory_document import load_geometry_document, flange_payload
        evidence = program['evidence']
        source = _asset(root, evidence['geometry'], evidence['geometry_sha256'])
        payload = flange_payload(load_geometry_document(source))
    asset = check_binding(payload, report, program['evidence'])
    return load_snapshot(_asset(root, asset['path'], asset['sha256']), report['point_cloud_check'])


class PointCloudCollisionError(ValueError):
    def __init__(self, detail):
        self.check_detail = self.detail = detail
        label = {'base_link':'机械臂基座', 'flange_camera':'法兰相机'}.get(detail['link'], detail['link'])
        super().__init__(f'配准点云碰撞：{label}，包络距离 {detail["signed_distance_mm"]:.2f} mm'
                         f'，要求间隙 > {CLEARANCE_MM:g} mm；Base点 {detail["point_base_mm"]} mm')


class PointCloudCollision:
    """Check arm link boxes and the enabled flange camera against registered points."""
    def __init__(self, restrictions, points):
        self.geometry = restrictions
        self.index = cKDTree(_points(points), copy_data=True)
        self.points = self.index.data
        self.points.setflags(write=False)
        self.local_centers = restrictions.box_centers
        self.halves = restrictions.box_halves
        self.names = list(restrictions.names)
        # Bound the displacement of a box by each upstream joint's angular
        # variation times a conservative distance from that joint to the box.
        local_extent = np.max(np.linalg.norm(restrictions.origins[:, :3, 3], axis=1) +
                              np.linalg.norm(np.abs(self.local_centers) + self.halves, axis=1))
        if restrictions.camera_enabled:
            self.names.append('flange_camera')
            self.halves = np.concatenate([self.halves, [restrictions.camera_half]])
            local_extent = max(local_extent, np.linalg.norm(restrictions.camera_origin[:3, 3]) +
                               np.linalg.norm(restrictions.camera_half))
        self.radii = np.linalg.norm(self.halves, axis=1) + CLEARANCE_MM/1000 + 1e-10
        lengths = np.asarray([np.linalg.norm(step[0][:3, 3]) for step in restrictions.steps])
        self.lever_m = np.cumsum(lengths[:0:-1])[::-1] + local_extent
        self.checked_states = 0

    def sample_count(self, derivative_bound_deg):
        movement = float(np.deg2rad(np.abs(derivative_bound_deg)) @ self.lever_m)
        return max(1, math.ceil(movement * 1000 / MAX_BETWEEN_SAMPLES_MM))

    def check_state(self, q_deg):
        self.checked_states += 1
        geometry = self.geometry
        frames = geometry.transforms(q_deg)
        boxes = frames[geometry.slots] @ geometry.origins
        centers = np.einsum('nij,nj->ni', boxes[:, :3, :3], self.local_centers) + boxes[:, :3, 3]
        if geometry.camera_enabled:
            camera = frames[-1] @ geometry.camera_origin
            boxes = np.concatenate([boxes, [camera]])
            centers = np.concatenate([centers, [camera[:3, 3]]])
        candidate_ids = self.index.query_ball_point(centers, self.radii, return_sorted=False)
        hit = None
        for i, ids in enumerate(candidate_ids):
            if not ids:
                continue
            local = (self.points[ids]-centers[i]) @ boxes[i, :3, :3]
            gap = np.abs(local)-self.halves[i]
            distance = np.linalg.norm(np.maximum(gap, 0.), axis=1) + np.minimum(np.max(gap, axis=1), 0.)
            j = int(np.argmin(distance))
            if distance[j] <= CLEARANCE_MM/1000 + 1e-10 and (hit is None or distance[j] < hit[0]):
                hit = float(distance[j]), i, int(ids[j])
        if hit is not None:
            distance, i, point = hit
            raise PointCloudCollisionError(dict(kind='point_cloud_collision', link=self.names[i],
                frame='current_robot_base', point_index=point,
                point_base_mm=np.round(self.points[point]*1000, 4).tolist(),
                joint_deg=np.asarray(q_deg, float).tolist(), signed_distance_mm=distance*1000,
                clearance_mm=CLEARANCE_MM, policy=POLICY))
