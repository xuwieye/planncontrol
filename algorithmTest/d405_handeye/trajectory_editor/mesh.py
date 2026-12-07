"""Triangle ray-picking and closest-point projection, without optional 3D SDKs."""
import numpy as np
from scipy.spatial import cKDTree
from .core import xyz_array


def closest_on_triangles(p, triangles):
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    norm2 = np.einsum('ij,ij->i', normal, normal)
    plane = p - (np.einsum('ij,ij->i', p - a, normal) / np.maximum(norm2, 1e-30))[:, None] * normal
    v = plane - a
    d00 = np.einsum('ij,ij->i', ab, ab)
    d01 = np.einsum('ij,ij->i', ab, ac)
    d11 = np.einsum('ij,ij->i', ac, ac)
    d20 = np.einsum('ij,ij->i', v, ab)
    d21 = np.einsum('ij,ij->i', v, ac)
    denom = d00 * d11 - d01 ** 2
    safe = np.where(np.abs(denom) > 1e-30, denom, 1)
    u = (d11 * d20 - d01 * d21) / safe
    w = (d00 * d21 - d01 * d20) / safe
    inside = (norm2 > 1e-25) & (u >= 0) & (w >= 0) & (u + w <= 1)
    candidates = [plane]
    distances = [np.where(inside, np.linalg.norm(plane - p, axis=1), np.inf)]
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        t = np.clip(np.einsum('ij,ij->i', p - start, edge) /
                    np.maximum(np.einsum('ij,ij->i', edge, edge), 1e-30), 0, 1)
        hit = start + t[:, None] * edge
        candidates.append(hit)
        distances.append(np.linalg.norm(hit - p, axis=1))
    distances = np.asarray(distances)
    which = distances.argmin(axis=0)
    result = np.asarray(candidates)[which, np.arange(len(triangles))]
    return result, distances.min(axis=0)


class MeshSurface:
    def __init__(self, points, faces):
        self.points = xyz_array(points)
        self.faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        triangles = self.points[self.faces]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        keep = lengths > 1e-12
        if not keep.any():
            raise ValueError('网格没有有效三角面')
        self.triangles = triangles[keep]
        self.normals = normals[keep] / lengths[keep, None]
        self.centres = self.triangles.mean(axis=1)
        self.tree = cKDTree(self.centres)
        self.max_radius = float(np.linalg.norm(self.triangles - self.centres[:, None], axis=2).max())

    def ray(self, origin, direction):
        a = self.triangles[:, 0]
        e1, e2 = self.triangles[:, 1] - a, self.triangles[:, 2] - a
        h = np.cross(np.broadcast_to(direction, e2.shape), e2)
        determinant = np.einsum('ij,ij->i', e1, h)
        inv = np.divide(1., determinant, out=np.zeros_like(determinant), where=np.abs(determinant) > 1e-12)
        s = origin - a
        u = inv * np.einsum('ij,ij->i', s, h)
        q = np.cross(s, e1)
        v = inv * (q @ direction)
        t = inv * np.einsum('ij,ij->i', e2, q)
        good = (np.abs(determinant) > 1e-12) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-8)
        if not good.any():
            return None
        t = np.where(good, t, np.inf)
        return origin + direction * t.min()

    def project(self, points, max_distance_m=.02, k=20):
        points = xyz_array(points)
        output, normals = [], []
        for p in points:
            _, first = self.tree.query(p)
            initial, distance = closest_on_triangles(p, self.triangles[[first]])
            # Any closer triangle's centroid is within best-distance + global vertex radius.
            indices = self.tree.query_ball_point(p, float(distance[0]) + self.max_radius + 1e-12)
            closest, distances = closest_on_triangles(p, self.triangles[indices])
            best = int(distances.argmin())
            if distances[best] > max_distance_m:
                raise ValueError('轨迹离网格超过贴面距离上限；已取消本次操作')
            output.append(closest[best])
            normals.append(self.normals[indices[best]])
        return np.asarray(output), np.asarray(normals)
