"""TCP XY disks and sampled swept footprints, not surface contact simulation."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .core import DEFAULT_RADIUS_M, Segment, coverage_radii


def disk_rings(xyz, quat, radii, vertices=48):
    """Return N x vertices x 3 world points; radius follows the TCP XY plane."""
    if vertices < 8:
        raise ValueError('圆周采样至少为 8 点')
    if not len(xyz):
        return np.empty((0, vertices, 3))
    rotations = Rotation.from_quat(quat).as_matrix()
    theta = np.linspace(0, 2 * np.pi, vertices, endpoint=False)
    xy = np.column_stack([np.cos(theta), np.sin(theta)])
    offsets = np.einsum('nij,kj->nki', rotations[:, :, :2], xy)
    return np.asarray(xyz)[:, None, :] + np.asarray(radii)[:, None, None] * offsets


def preview_disks(segment: Segment, continuous=True, max_disks=4000):
    """Linear XYZ/radius + short-arc orientation; a capped *visual* approximation.

    No cross-segment joins. No geometry or pose edits. Long/dense previews expose
    their cap, rather than presenting sampled footprints as certified coverage.
    """
    if max_disks < 2:
        raise ValueError('覆盖预览预算至少为 2')
    n = len(segment.xyz)
    point_radii = segment.radius_m if segment.radius_m is not None else coverage_radii(DEFAULT_RADIUS_M,n)
    if not n:
        return segment.xyz.copy(), segment.quat.copy(), point_radii.copy(), False
    if not continuous or n == 1:
        ids = np.unique(np.linspace(0, n - 1, min(n, max_disks)).round().astype(int))
        return segment.xyz[ids], segment.quat[ids], point_radii[ids], n > max_disks
    distance = np.linalg.norm(np.diff(segment.xyz, axis=0), axis=1)
    radius = np.minimum(point_radii[:-1], point_radii[1:])
    spacing = np.maximum(radius * .5, .0005)
    rotation = Rotation.from_quat(segment.quat)
    angles = (rotation[:-1].inv() * rotation[1:]).magnitude()
    desired = np.maximum(distance / spacing, angles / np.radians(10))
    desired = np.maximum(desired, np.abs(np.diff(point_radii)) / spacing)
    # Avoid integer overflow for extreme imported coordinates/radii.
    steps = np.maximum(1., np.minimum(np.ceil(desired), 1e9))
    knots = np.r_[0., np.cumsum(steps)]
    capped = knots[-1] + 1 > max_disks
    sample = np.linspace(0, knots[-1], max_disks) if capped else np.arange(int(knots[-1]) + 1)
    u = np.interp(sample, knots, np.arange(n, dtype=float))
    index = np.minimum(u.astype(int), n - 2)
    t = u - index
    xyz = segment.xyz[index] * (1 - t[:, None]) + segment.xyz[index + 1] * t[:, None]
    radii = point_radii[index] * (1 - t) + point_radii[index + 1] * t
    qs = Slerp(np.arange(n, dtype=float), rotation)(u).as_quat()
    return xyz, qs, radii, capped
