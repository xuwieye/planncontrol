"""Point-to-triangle registration driven by measured points in capture Base."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from calib.cloud import transform


class MeshFitError(RuntimeError):
    pass


@dataclass
class _Patch:
    anchors: np.ndarray
    surface_neighbors: cKDTree
    measured_ref: np.ndarray
    source_count: int
    tolerance: float


def _limited(points, count):
    if len(points) <= count:
        return points
    return points[np.linspace(0, len(points) - 1, count, dtype=int)]


def _in_box(points, bounds):
    if bounds is None:
        return np.ones(len(points), dtype=bool)
    return np.all((bounds[0] <= points) & (points <= bounds[1]), axis=1)


def _distances(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {'count': 0, 'median_mm': None, 'p90_mm': None, 'p95_mm': None,
                'max_mm': None, 'within_5mm': 0., 'within_10mm': 0., 'within_20mm': 0.}
    median, p90, p95 = np.percentile(values, (50, 90, 95)) * 1000
    return {'count': len(values), 'median_mm': float(median), 'p90_mm': float(p90),
            'p95_mm': float(p95), 'max_mm': float(values.max() * 1000),
            'within_5mm': float(np.mean(values <= .005)),
            'within_10mm': float(np.mean(values <= .010)),
            'within_20mm': float(np.mean(values <= .020))}


class MeshMatcher:
    """Treat Base-frame observations as fixed and solve the rigid template pose.

    Each iteration queries closest points on the continuous, observation-backed mesh
    triangles. The inverse pose maps scene points into the mesh BVH frame.
    """

    def __init__(self, o3d, reference, source_points, views, roi, *, expected_views):
        self.o3d = o3d
        self.vertices = np.asarray(reference['xyz'], dtype=np.float64)
        triangles = np.asarray(reference['triangles'], dtype=np.int64)
        a, b, c = (self.vertices[triangles[:, i]] for i in range(3))
        areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) * .5
        keep = np.isfinite(areas) & (areas > 1e-12)
        self.triangles = triangles[keep]
        self.areas = areas[keep]
        if not len(self.triangles):
            raise MeshFitError('参考 Mesh 无有效三角面')
        self.mesh = self._scene(self.triangles)
        self.bounds = np.stack((self.vertices.min(axis=0), self.vertices.max(axis=0)))
        self.roi = None if roi is None else np.sort(np.asarray(roi, dtype=np.float64), axis=0)
        self.views = views
        self.expected_views = expected_views
        # Generate a common set of surface evaluation points independently of the fit.
        rng = np.random.default_rng(37)
        count = int(np.clip(self.areas.sum() / .000025, 12000, 45000))
        cdf = np.cumsum(self.areas)
        faces = np.searchsorted(cdf, (np.arange(count) + .5) / count * cdf[-1])
        corners = self.vertices[self.triangles[faces]]
        uv = rng.random((count, 2))
        sqrt_u = np.sqrt(uv[:, 0])
        weights = np.column_stack((1 - sqrt_u, sqrt_u * (1 - uv[:, 1]), sqrt_u * uv[:, 1]))
        self.surface = np.einsum('ij,ijk->ik', weights, corners)

        self.probes = []
        for view in views:
            # Render measured pixels in the native depth optics. A unit optical Z
            # component makes the returned ray parameter directly comparable to raw Z.
            rows, cols = np.nonzero(view.depth_m[::3, ::3])
            rows, cols = rows * 3, cols * 3
            rays = view.rays(np.column_stack((cols, rows)))
            depth = view.depth_m[rows, cols]
            valid = _in_box(transform(rays * depth[:, None], view.base_from_depth), self.roi)
            self.probes.append((view.base_from_depth, rays[valid], depth[valid]))

        if views and len(views) == expected_views:
            measured = np.concatenate([view.measured() for view in views])
            self.points = measured[_in_box(measured, self.roi)]
        else:
            self.points = source_points
        self.search_points = _limited(self.points, 20000)
        self.eval_points, _ = self._downsample(self.points, .002, None)
        self.eval_points = _limited(self.eval_points, 45000)

    def _tensor(self, array):
        return self.o3d.core.Tensor(np.ascontiguousarray(array, dtype=np.float32))

    def _scene(self, triangles):
        scene = self.o3d.t.geometry.RaycastingScene(nthreads=2)
        scene.add_triangles(self._tensor(self.vertices),
                            self.o3d.core.Tensor(np.ascontiguousarray(triangles, dtype=np.uint32)))
        return scene

    def _closest(self, scene, points):
        if not len(points):
            return np.empty((0, 3)), np.empty((0, 3)), np.empty(0, dtype=np.uint32)
        result = scene.compute_closest_points(self._tensor(points), nthreads=2)
        closest = result['points'].numpy().astype(np.float64)
        return closest, result['primitive_normals'].numpy().astype(np.float64), result['primitive_ids'].numpy()

    def _cast(self, origins, directions):
        rays = np.column_stack((np.broadcast_to(origins, directions.shape), directions))
        result = self.mesh.cast_rays(self._tensor(rays), nthreads=2)
        return result['t_hit'].numpy(), result['primitive_ids'].numpy()

    def _downsample(self, points, voxel, normal_radius):
        common = self.o3d.geometry.PointCloud(self.o3d.utility.Vector3dVector(points))
        down = common.voxel_down_sample(voxel)
        normals = None
        if normal_radius is not None:
            down.estimate_normals(self.o3d.geometry.KDTreeSearchParamHybrid(normal_radius, 60))
            normals = np.asarray(down.normals).copy()
        return np.asarray(down.points).copy(), normals

    def patch(self, ref_from_base, tolerance):
        hits, paired = [], []
        source_count = 0
        for pose, directions, measured in self.probes:
            if not len(measured):
                continue
            source_count += len(measured)
            ref_from_depth = ref_from_base @ pose
            origin = ref_from_depth[:3, 3]
            directions_ref = directions @ ref_from_depth[:3, :3].T
            z, _ = self._cast(origin, directions_ref)
            near = np.isfinite(z) & (np.abs(z - measured) <= tolerance)
            if near.any():
                hits.append(origin + directions_ref[near] * z[near, None])
                paired.append(origin + directions_ref[near] * measured[near, None])
        if not self.views and len(self.search_points):
            moved = transform(self.search_points, ref_from_base)
            source_count = len(moved)
            plausible = _in_box(moved, self.bounds + np.array([[-tolerance], [tolerance]]))
            moved = moved[plausible]
            closest, _, _ = self._closest(self.mesh, moved)
            near = np.linalg.norm(closest - moved, axis=1) <= tolerance
            hits, paired = [closest[near]], [moved[near]]
        if not hits or sum(len(p) for p in hits) < 3:
            raise MeshFitError('初值下现场点云与模板缺少可见重叠。请检查粗对齐或源云裁剪盒')
        anchors = np.concatenate(hits)
        return _Patch(anchors, cKDTree(anchors), np.concatenate(paired), source_count, tolerance)

    def _match(self, points, patch, support_radius, ref_from_base):
        # Query the entire triangle BVH for a continuous nearest surface, then
        # accept it only when the actual views confirm that surface is observable.
        # The ray sampling therefore limits support without quantizing the target.
        near = patch.surface_neighbors.query(points, workers=2)[0] <= support_radius + patch.tolerance
        closest = points.copy()
        normals = np.zeros_like(points)
        supported = np.zeros(len(points), dtype=bool)
        closest[near], normals[near], _ = self._closest(self.mesh, points[near])
        supported[near] = patch.surface_neighbors.query(closest[near], workers=2)[0] <= support_radius
        if self.views and supported.any():
            _, observed, _ = self._visibility(ref_from_base, closest[supported], patch.tolerance)
            supported[supported] = observed
        return closest, normals, supported

    def candidate_score(self, ref_from_base, tolerance):
        patch = self.patch(ref_from_base, tolerance * 1.8)
        points = _limited(patch.measured_ref, 4500)
        closest, _, backed = self._match(points, patch, .018, ref_from_base)
        distance = np.linalg.norm(points - closest, axis=1)
        inliers = backed & (distance <= tolerance)
        support_count = int(round(inliers.mean() * len(patch.measured_ref)))
        return support_count, float(np.median(distance[inliers])) if inliers.any() else math.inf

    @staticmethod
    def _step(moved, closest, normals, distance, threshold):
        pivot = moved.mean(axis=0)
        centered = moved - pivot
        lever = max(float(np.sqrt(np.mean(np.sum(centered**2, axis=1)))), .01)
        # The derivative of the true nearest-surface distance is along q-c. At
        # zero distance the triangle normal still supplies a constraint direction.
        direction = np.divide(moved - closest, distance[:, None], out=normals.copy(),
                              where=distance[:, None] > 1e-8)
        jacobian = np.column_stack((np.cross(centered, direction) / lever, direction))
        weights = np.sqrt(np.minimum(1., threshold / np.maximum(distance, 1e-8)))
        delta, _, rank, _ = np.linalg.lstsq(jacobian * weights[:, None], -distance * weights, rcond=.003)
        delta[:3] /= lever
        return delta, int(rank), pivot

    @staticmethod
    def _update(matrix, delta, pivot):
        R = Rotation.from_rotvec(delta[:3]).as_matrix()
        updated = np.eye(4)
        updated[:3, :3] = R @ matrix[:3, :3]
        updated[:3, 3] = R @ (matrix[:3, 3] - pivot) + pivot + delta[3:]
        return updated

    @staticmethod
    def _loss(distances, threshold):
        # Huber loss using a fixed correspondence population within each step.
        return float(np.mean(np.where(distances <= threshold, .5 * distances**2,
                                     threshold * (distances - .5 * threshold))))

    def refine(self, ref_from_base, stages, *, min_matches, on_step):
        matrix = ref_from_base.copy()
        reports = []
        for index, stage in enumerate(stages):
            support_radius = max(.010, stage.normal_radius_m)
            row = {'method': 'point_to_mesh', 'distance_m': stage.distance_m, 'voxel_m': stage.voxel_m,
                   'normal_radius_m': stage.normal_radius_m, 'max_iter': stage.max_iter,
                   'iterations': 0, 'matches': 0, 'rank': 0, 'fitness': 0., 'rmse_m': None}
            try:
                patch = self.patch(matrix, max(.020, stage.distance_m * 3.))
            except MeshFitError:
                row['status'] = 'no_visible_overlap'
                reports.append(row)
                on_step(index, row)
                continue
            points, normals = self._downsample(self.points, stage.voxel_m, stage.normal_radius_m)
            # The coarse pose bounds the work. Effort is spent on the observed object,
            # not on the floor or background surrounding the template.
            moved = transform(points, matrix)
            inside = _in_box(moved, self.bounds + np.array([[-1.], [1.]]) * max(.045, 3 * stage.distance_m))
            rows = _limited(np.flatnonzero(inside), 15000)
            points, normals = points[rows], normals[rows]
            threshold = stage.distance_m * .45
            row['status'] = 'insufficient_matches'
            for iteration in range(stage.max_iter):
                if len(points) < min_matches:
                    break
                moved = transform(points, matrix)
                close, target_normals, backed = self._match(moved, patch, support_radius, matrix)
                dist = np.linalg.norm(moved - close, axis=1)
                aligned_normals = normals @ matrix[:3, :3].T
                facing = np.abs(np.sum(aligned_normals * target_normals, axis=1)) >= .35
                use = backed & facing & (dist <= stage.distance_m)
                count = int(use.sum())
                if count < min_matches:
                    break
                q, c, n, r = moved[use], close[use], target_normals[use], dist[use]
                delta, rank, pivot = self._step(q, c, n, r, threshold)
                row.update(iterations=iteration + 1, matches=count, rank=rank, fitness=count / len(points),
                           rmse_m=float(np.sqrt(np.mean(r**2))), status='converged')
                fraction = min(1., .12 / max(np.linalg.norm(delta[:3]), 1e-9),
                               stage.distance_m / max(np.linalg.norm(delta[3:]), 1e-9))
                baseline = self._loss(r, threshold)
                updated = False
                for backtrack in (1., .5, .25):
                    trial = self._update(matrix, delta * fraction * backtrack, pivot)
                    test = transform(points[use], trial)
                    target, _, still_backed = self._match(test, patch, support_radius, trial)
                    next_dist = np.linalg.norm(test - target, axis=1)
                    # Loss from disappeared correspondences cannot make a step look better.
                    next_dist[~still_backed] = np.maximum(next_dist[~still_backed], r[~still_backed] + threshold)
                    next_loss = self._loss(next_dist, threshold)
                    if next_loss < baseline:
                        matrix = trial
                        updated = baseline - next_loss > 2e-10
                        break
                if not updated:
                    break
            reports.append(row)
            on_step(index, row)
        return matrix, reports

    def _visibility(self, ref_from_base, surface, evidence_tolerance=.025):
        visible = np.zeros(len(surface), dtype=bool)
        observed = np.zeros(len(surface), dtype=bool)
        depth_present = np.zeros(len(surface), dtype=bool)
        for view in self.views:
            ref_from_depth = ref_from_base @ view.base_from_depth
            in_depth = transform(surface, np.linalg.inv(ref_from_depth))
            z = in_depth[:, 2]
            near, far = view.near_far_m
            rows = np.flatnonzero((near <= z) & (z <= far))
            if not len(rows):
                continue
            uv, ok = view.project(in_depth[rows])
            safe = np.flatnonzero(ok & np.isfinite(uv).all(axis=1))
            u, v = np.rint(uv[safe]).astype(np.int64).T
            h, w = view.depth_m.shape
            inside = (0 <= u) & (u < w) & (0 <= v) & (v < h)
            selected = rows[safe[inside]]
            if not len(selected):
                continue
            origin = ref_from_depth[:3, 3]
            direction = (surface[selected] - origin) / z[selected, None]
            earliest, _ = self._cast(origin, direction)
            front = np.isfinite(earliest) & (np.abs(earliest - z[selected]) <= .0015)
            selected = selected[front]
            measured = view.depth_m[v[inside][front], u[inside][front]]
            exists = measured > 0.
            visible[selected] = True
            depth_present[selected[exists]] = True
            backed = exists & (np.abs(measured - z[selected]) <= evidence_tolerance)
            observed[selected[backed]] = True
        return visible, observed, depth_present

    def evaluate(self, ref_from_base, stages, *, min_matches):
        patch = self.patch(ref_from_base, .035)
        moved = transform(self.eval_points, ref_from_base)
        queries = _limited(patch.measured_ref, 45000)
        closest, _, backed = self._match(queries, patch, .015, ref_from_base)
        distance = np.linalg.norm(queries[backed] - closest[backed], axis=1)
        forward = _distances(distance)
        forward.update(kind='visible_point_to_mesh', source_points=patch.source_count,
                       source_points_outside_support=patch.source_count - len(patch.measured_ref),
                       evaluation_sampled_points=len(queries), evaluation_association_m=patch.tolerance)

        in_roi = _in_box(transform(self.surface, np.linalg.inv(ref_from_base)), self.roi)
        surface = self.surface[in_roi]
        if not len(surface):
            raise MeshFitError('源云裁剪盒与当前模板位置没有表面交集')
        scene_neighbors = cKDTree(moved)
        nearest = scene_neighbors.query(surface, workers=2)[0]
        if self.views:
            visible, observed, depth_present = self._visibility(ref_from_base, surface)
        else:
            observed = nearest <= .025
            visible, depth_present = observed, observed
        denominator = max(1, len(surface))
        reverse = _distances(nearest[observed])
        reverse.update(observed_area_fraction=float(observed.sum() / denominator),
                       unknown_area_fraction=float((len(surface) - observed.sum()) / denominator),
                       visibility_method='depth_raycast' if self.views else 'point_cloud_support',
                       camera_views=len(self.views), expected_camera_views=self.expected_views,
                       surface_samples=len(surface),
                       theoretical_visible_area_fraction=float(visible.sum() / denominator) if self.views else None,
                       outside_view_or_self_occluded_area_fraction=float((~visible).sum() / denominator) if self.views else None,
                       visible_missing_depth_area_fraction=float((visible & ~depth_present).sum() / denominator) if self.views else None,
                       visible_depth_disagreement_area_fraction=float((depth_present & ~observed).sum() / denominator) if self.views else None,
                       visible_within_10mm=float((observed & (nearest <= .010)).sum() / max(1, visible.sum())) if self.views else None)
        effective = next((stage for stage in reversed(stages) if stage['matches'] >= min_matches), None)
        forward['geometry_rank'] = effective['rank'] if effective else 0
        forward['minimum_matches'] = min_matches
        forward['reverse_coverage'] = reverse
        preview = surface[observed]
        return forward, _limited(preview, 7000)
