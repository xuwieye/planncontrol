"""Physical-arm FK, analytic Jacobians, and constrained TCP IK (no robot driver)."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class Arm:
    def __init__(self, urdf):
        root = ET.parse(urdf).getroot()
        joints = {j.get("name"): j for j in root.findall("joint")}
        self.steps = []
        self.limits = []
        for index in range(1, 9):
            joint = joints[f"J{index}"]
            o = joint.find("origin")
            T = np.eye(4)
            T[:3, 3] = np.fromstring(o.get("xyz", "0 0 0"), sep=" ")
            T[:3, :3] = Rotation.from_euler("xyz", np.fromstring(o.get("rpy", "0 0 0"), sep=" ")).as_matrix()
            axis = np.fromstring(joint.find("axis").get("xyz", "0 0 1"), sep=" ")
            self.steps.append((T, axis, index <= 7))
            if index <= 7:
                lim = joint.find("limit")
                self.limits.append([float(lim.get("lower")), float(lim.get("upper"))])
        self.limits = np.asarray(self.limits)

    def fk(self, q, jacobian=False, *, tool=None):
        T = np.eye(4)
        origins, axes = [], []
        for index, (origin, axis, active) in enumerate(self.steps):
            T = T @ origin
            if active:
                origins.append(T[:3, 3].copy())
                axes.append(T[:3, :3] @ axis)
                R = np.eye(4)
                R[:3, :3] = Rotation.from_rotvec(axis * q[index]).as_matrix()
                T = T @ R
        if not jacobian:
            return T
        if tool is None:
            p = T[:3, 3] + T[:3, 2] * 0.373
            z = T[:3, 2]
        else:
            tcp = T @ tool
            p, z = tcp[:3, 3], tcp[:3, 2]
        Jp = np.array([np.cross(a, p - o) for a, o in zip(axes, origins)]).T
        Jz = np.array([np.cross(a, z) for a in axes]).T
        return T, p, z, Jp, Jz

    def ik(self, point, seed, max_nfev=120, regularization=1e-5, target_z=None):
        seed = np.clip(seed, self.limits[:, 0] + 1e-7, self.limits[:, 1] - 1e-7)
        target_z = np.array([0., 0., -1.]) if target_z is None else np.asarray(target_z)
        def fun(q):
            T = self.fk(q)
            p = T[:3, 3] + T[:3, 2] * 0.373
            return np.r_[p - point, .2 * (T[:3, 2] - target_z), regularization * (q - seed)]
        def jac(q):
            _, _, _, Jp, Jz = self.fk(q, True)
            return np.vstack([Jp, .2 * Jz, regularization * np.eye(7)])
        result = least_squares(fun, seed, jac=jac, bounds=(self.limits[:, 0] + 1e-7,
                                 self.limits[:, 1] - 1e-7), max_nfev=max_nfev,
                               ftol=1e-10, xtol=1e-10, gtol=1e-10)
        T = self.fk(result.x)
        error = np.linalg.norm(T[:3, 3] + .373 * T[:3, 2] - point)
        angle = np.arccos(np.clip(T[:3,2] @ target_z, -1, 1))
        return {"q": result.x, "matrix": T, "position_error_m": float(error),
                "z_error_deg": float(np.rad2deg(angle)), "ok": error < 2e-5 and angle < np.deg2rad(.05),
                "nfev": result.nfev}


def densify(points, spacing=.004):
    output = [np.asarray(points[0])]
    original_indices = [0]
    for a, b in zip(points[:-1], points[1:]):
        count = max(1, int(np.ceil(np.linalg.norm(np.asarray(b) - a) / spacing)))
        output.extend(np.linspace(a, b, count + 1)[1:])
        original_indices.append(len(output) - 1)
    return np.asarray(output), original_indices
