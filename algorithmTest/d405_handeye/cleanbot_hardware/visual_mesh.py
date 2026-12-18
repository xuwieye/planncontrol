"""Post-run comparison of wrist depth and the registered workpiece in current Base.

No controller access, no edits to the trajectory, calibration or registration.
The first evaluation always uses the pose declared by the trajectory.
"""
from copy import copy
from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from calib import reference_registration as rr
from calib.reference_mesh import MeshFitError, MeshMatcher, _distances, _limited
from calib.reference_observations import DepthView


ROI_M = .035
MAX_SHIFT_M = .008
MAX_ANGLE_DEG = 1.5
MIN_MATCHES = 100


class _ReviewView(DepthView):
    def rays(self, pixels):
        # OpenCV undistortPoints rejects empty arrays. Keep these views so an
        # empty frame still contributes to the missing-depth classification.
        return super().rays(pixels) if len(pixels) else np.empty((0, 3))


def _delta(initial, trial, path):
    delta = trial @ np.linalg.inv(initial)
    angle = np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude())
    movement = np.linalg.norm(trial[:3, 3] - initial[:3, 3])
    path_shift = (np.linalg.norm(rr.transform_points(path, delta) - path, axis=1).max()
                  if len(path) else 0.)
    return float(movement), float(angle), float(path_shift)


class _ReviewMatcher(MeshMatcher):
    """Use ⑤'s visible triangle objective with a fixed trust region for the full run."""
    def _update(self, matrix, delta, pivot):
        trial = super()._update(matrix, delta, pivot)
        shift, angle, path_shift = _delta(self.initial, np.linalg.inv(trial), self.path)
        if max(shift, path_shift) > MAX_SHIFT_M or angle > MAX_ANGLE_DEG:
            self.rejected_steps += 1
            # Returning the same pose fails the strict loss decrease in refine().
            # The solver then tries its smaller step sizes.
            return matrix
        return trial


def _local(matcher, base_from_reference, path):
    """Use one BVH, including occluders outside the cleaning region."""
    if not len(path):
        return None
    tree = cKDTree(path)

    def inside(points):
        return tree.query(points, workers=1)[0] <= ROI_M

    mask = inside(rr.transform_points(matcher.surface, base_from_reference))
    if not mask.any():
        return None
    local = copy(matcher)
    local.surface = matcher.surface[mask]
    local.probes = []
    for pose, directions, depth in matcher.probes:
        keep = inside(rr.transform_points(directions * depth[:, None], pose))
        local.probes.append((pose, directions[keep], depth[keep]))
    return local


def _evaluate(matcher, ref_from_base, stages=()):
    try:
        values, _ = matcher.evaluate(ref_from_base, stages, min_matches=MIN_MATCHES)
    except MeshFitError as error:
        # Ray support can be entirely absent in a region hidden by the brush.
        # Still account for its area, but never turn missing depth into zero error.
        surface = matcher.surface
        visible, observed, present = matcher._visibility(ref_from_base, surface)
        points = rr.transform_points(matcher.eval_points, ref_from_base)
        distances = cKDTree(points).query(surface[observed], workers=1)[0] if len(points) else np.empty(0)
        reverse = _distances(distances)
        reverse.update(surface_samples=len(surface), visibility_method='depth_raycast',
                       camera_views=len(matcher.views), expected_camera_views=matcher.expected_views,
                       theoretical_visible_area_fraction=float(visible.mean()),
                       outside_view_or_self_occluded_area_fraction=float((~visible).mean()),
                       visible_missing_depth_area_fraction=float((visible & ~present).mean()),
                       visible_depth_disagreement_area_fraction=float((present & ~observed).mean()),
                       observed_area_fraction=float(observed.mean()),
                       unknown_area_fraction=float((~observed).mean()),
                       visible_within_10mm=(float((distances <= .010).sum()/visible.sum())
                                            if visible.any() and len(points) else None))
        values = dict(_distances([]), kind='visible_point_to_mesh', reverse_coverage=reverse,
                      geometry_rank=0, minimum_matches=MIN_MATCHES, unavailable_reason=str(error))
    values['pose_source'] = 'offline_refinement' if stages else 'registered_pose'
    values['rank_evaluated'] = bool(stages)
    reverse = values['reverse_coverage']
    if not reverse.get('theoretical_visible_area_fraction'):
        reverse['visible_within_10mm'] = None
    return values


def evaluate_mesh(reference, base_from_reference, views, trajectory):
    """Compare fixed and locally refined mesh poses. Inputs are all in metres."""
    initial = rr.validate_rigid_matrix(base_from_reference, 'T_current_base_from_reference')
    path = np.asarray(trajectory, dtype=float)
    if not path.size:
        path = np.empty((0, 3))
    if path.ndim != 2 or path.shape[1] != 3 or not np.isfinite(path).all():
        raise ValueError('请提供当前 Base 下的米制 TCP 轨迹')
    vertices = np.asarray(reference['xyz'], dtype=float)
    if (not len(reference.get('triangles', ())) or not len(vertices)
            or not np.isfinite(vertices).all()):
        raise ValueError('缺少有效的模板三角面')
    views = tuple(_ReviewView(v.name, v.base_from_depth, v.intrinsics, v.depth_m, v.near_far_m)
                  for v in views)
    if not views:
        raise ValueError('缺少与实测位姿配对的深度帧')
    for view in views:
        rr.validate_rigid_matrix(view.base_from_depth, 'T_base_from_depth')
        if (view.depth_m.ndim != 2 or not view.depth_m.size
                or not np.isfinite(view.depth_m).all() or (view.depth_m < 0).any()):
            raise ValueError('深度帧应为米制二维数组，无效像素置零')
    # Bound scene work by the original mesh extent. Keep the entire mesh for
    # visibility and reverse coverage, including areas outside all camera views.
    xyz = rr.transform_points(vertices, initial)
    bounds = (xyz.min(axis=0) - .045, xyz.max(axis=0) + .045)
    o3d, _ = rr.require_open3d()
    matcher = _ReviewMatcher(o3d, reference, None, views, bounds, expected_views=len(views))
    matcher.initial, matcher.path, matcher.rejected_steps = initial, _limited(path, 2000), 0
    matcher.surface = _limited(matcher.surface, 20000)
    ref_from_base = np.linalg.inv(initial)
    metrics = _evaluate(matcher, ref_from_base)
    local = _local(matcher, initial, path)
    roi = _evaluate(local, ref_from_base) if local is not None else None
    result = dict(metrics=metrics, roi_metrics=roi, roi_radius_mm=ROI_M*1000,
                  T_base_from_reference=initial.tolist(), refined_metrics=None, icp=[],
                  refinement_status='可见重叠不足，保留原始评价',
                  max_shift_mm=MAX_SHIFT_M*1000, max_angle_deg=MAX_ANGLE_DEG,
                  applied_to_motion=False)
    if metrics['count'] < MIN_MATCHES or metrics['reverse_coverage']['count'] < MIN_MATCHES:
        return result
    stages = tuple(replace(stage, max_iter=min(stage.max_iter, 5))
                   for stage in rr.RegistrationSettings().fine_stages())
    # Limit fit cost only. Both evaluations use the same independent samples.
    matcher.points = _limited(matcher.eval_points, 10000)
    try:
        candidate, report = matcher.refine(ref_from_base, stages, min_matches=MIN_MATCHES,
                                           on_step=lambda i, row: result['icp'].append(row))
        candidate_base = rr.validate_rigid_matrix(np.linalg.inv(candidate))
        shift, angle, path_shift = _delta(initial, candidate_base, path)
        result.update(rejected_steps=matcher.rejected_steps)
        if max(shift, path_shift) > MAX_SHIFT_M or angle > MAX_ANGLE_DEG:
            result['refinement_status'] = '精修量超出限制，保留原始评价'
            return result
        if not any(row['matches'] >= MIN_MATCHES for row in report):
            result['refinement_status'] = '精修对应点不足，保留原始评价'
            return result
        refined = _evaluate(matcher, candidate, report)
        if not refined['count']:
            result['refinement_status'] = '精修后无可靠重叠，保留原始评价'
            return result
        result.update(refined_metrics=refined,
                      T_base_from_reference_refined=candidate_base.tolist(),
                      refinement_translation_mm=shift*1000, refinement_rotation_deg=angle,
                      max_trajectory_shift_mm=path_shift*1000,
                      refinement_status=('几何约束不足，精修残差仅供参考' if refined['geometry_rank'] < 6
                                         else '已完成离线精修，仅供对比，未写回'))
    except (MeshFitError, np.linalg.LinAlgError, rr.ReferenceRegistrationError) as error:
        result['refinement_status'] = f'精修失败，保留原始评价。{error}'
    return result
