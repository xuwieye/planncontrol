"""Local workpiece translation from a wrist depth image, expressed in current Base.

Only the reference is cached. A rejected frame never returns an earlier offset.
Input and output translations are metres. No control or device I/O here.
"""
import numpy as np
from scipy.spatial import cKDTree


def _voxel_indices(points, size):
    # Select a real measurement per voxel, not a centroid across a depth edge.
    cells = np.floor(points / size).astype(np.int64)
    cells -= cells.min(axis=0)
    _, ny, nz = cells.max(axis=0) + 1
    keys = (cells[:, 0] * ny + cells[:, 1]) * nz + cells[:, 2]
    return np.unique(keys, return_index=True)[1]


def _reference_normals(points):
    """Bound the memory used by PCA and reject edges and sparse neighbours."""
    tree = cKDTree(points)
    normals = np.zeros_like(points)
    for begin in range(0, len(points), 4096):
        batch = points[begin:begin + 4096]
        distances, indices = tree.query(batch, k=20, workers=1)
        patches = points[indices]
        patches -= patches.mean(axis=1, keepdims=True)
        values, vectors = np.linalg.eigh(patches.transpose(0, 2, 1) @ patches)
        good = ((distances[:, -1] < .012) & (values[:, 1] > .10 * values[:, 2])
                & (values[:, 0] < .05 * values[:, 1]))
        normals[begin:begin + len(batch)] = vectors[:, :, 0] * good[:, None]
    return normals


class VisualSurface:
    """Estimate small translations only where both tool-plane axes are observable."""
    def __init__(self, reference_xyz_m):
        points = np.asarray(reference_xyz_m, dtype=float)
        if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 100
                or not np.isfinite(points).all() or np.abs(points).max() > 10.):
            raise ValueError('视觉伺服需要当前 Base 下有效的米制参考点云')
        points = points[_voxel_indices(points, .0025)]
        if len(points) < 100:
            raise ValueError('视觉伺服参考点云独立采样不足')
        normals = _reference_normals(points)
        good = np.any(normals, axis=1)
        if good.sum() < 100:
            raise ValueError('视觉伺服参考点云缺少可靠的局部法向')
        self._tree = cKDTree(points[good])
        self._normals = normals[good]

    def estimate(self, live_xyz_m, base_from_tcp):
        report = dict(valid=False, offset_base_m=[0., 0., 0.], inliers=0)

        def reject(reason):
            return dict(report, reason=reason)

        pose = np.asarray(base_from_tcp, dtype=float)
        if (pose.shape != (4, 4) or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0., 0., 0., 1.], atol=1e-7, rtol=0)
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5, rtol=0)
                or np.linalg.det(pose[:3, :3]) < .99999):
            return reject('视觉伺服参考 TCP 位姿无效')
        rotation, origin = pose[:3, :3], pose[:3, 3]
        if self._tree.query(origin)[0] > .020:
            return reject('参考 TCP 附近缺少模板表面')
        live = np.asarray(live_xyz_m, dtype=float)
        if live.ndim != 2 or live.shape[1] != 3 or len(live) < 100:
            return reject('现场深度点不足')
        # Avoid the brush centre and distant background. Work in a local annulus.
        local = live[np.all(np.abs(live - origin) < .13, axis=1)]
        axes = np.einsum('ij,jk->ik', local - origin, rotation)
        radius_sq = axes[:, 0]**2 + axes[:, 1]**2
        local = local[(radius_sq >= .030**2) & (radius_sq <= .105**2) & (np.abs(axes[:, 2]) <= .060)]
        if len(local) < 100:
            return reject('刷头周围的有效深度点不足')
        sample = _voxel_indices(local, .004)
        if len(sample) > 800:
            sample = sample[np.linspace(0, len(sample)-1, 800, dtype=int)]
        points = local[sample]
        report['roi_points'] = len(points)
        if len(points) < 100:
            return reject('局部独立深度样本不足')

        # For live = reference + shift, query live - shift. The sign of each
        # normal is arbitrary because it multiplies BOTH sides of the system.
        shift = np.zeros(3)
        for iteration in range(5):
            distances, ids = self._tree.query(points - rotation @ shift, distance_upper_bound=.008,
                                               workers=1)
            matched = np.isfinite(distances)
            if matched.sum() < max(100, .60 * len(points)):
                return reject('深度与参考表面重叠不足')
            ids = ids[matched]
            normal = self._normals[ids] @ rotation
            error = (points[matched] - self._tree.data[ids]) @ rotation - shift
            residual = np.einsum('ij,ij->i', normal, error)
            # Cauchy weights. Use a wider kernel before refining correspondences.
            weights = 1. / (1. + (residual / (.003 if iteration == 0 else .001))**2)
            weighted = normal.T * weights
            matrix = weighted @ normal / weights.sum()
            # Eliminate the unknown Z displacement before checking XY. A tilted
            # plane cannot be allowed to masquerade as an observable XY shift.
            if matrix[2, 2] < .05:
                return reject('参考工具法向约束不足')
            info = matrix[:2, :2] - np.outer(matrix[:2, 2], matrix[2, :2]) / matrix[2, 2]
            report['xy_min_information'] = float(np.linalg.eigvalsh(info)[0])
            if report['xy_min_information'] < .015:
                return reject('曲面退化，无法同时辨识两个切向偏移')
            if iteration < 4:
                shift += np.linalg.solve(matrix, weighted @ residual / weights.sum())
                if not np.isfinite(shift).all() or np.linalg.norm(shift) > .006:
                    return reject('局部位移超出视觉伺服捕获范围')

        absolute = np.abs(residual)
        inliers = absolute <= .002
        report.update(inliers=int(inliers.sum()), inlier_fraction=float(inliers.sum()/len(points)),
                      residual_p90_mm=float(np.percentile(absolute, 90)*1000),
                      normal_offset_mm=float(shift[2]*1000))
        if np.linalg.norm(shift) > .004:
            return reject('估计的三维位移超过 4 mm')
        if report['inliers'] < 100 or report['inlier_fraction'] < .65 or report['residual_p90_mm'] > 1.8:
            return reject('内点不足或点到面残差过大')
        if len(np.unique(ids[inliers])) < 80:
            return reject('参考曲面有效支撑点不足')
        spread = (points[matched][inliers] - origin) @ rotation[:, :2]
        if np.linalg.eigvalsh(np.cov(spread.T))[0] < .012**2:
            return reject('视觉支撑区域过窄')
        # Never send the fitted nuisance Z component into position control.
        offset = rotation[:, :2] @ shift[:2]
        return dict(report, valid=True, reason='局部曲面匹配有效', offset_base_m=offset.tolist())
