# -*- coding: utf-8 -*-
"""SE(3) 位姿工具：位姿数组 ↔ 4×4 齐次矩阵、逆、旋转角。

约定（**实测锁定，不要凭文档猜**）：

* SDK 位姿 = ``[x, y, z(米), rx, ry, rz(弧度)]``
* 欧拉角顺序 **XYZ**（先绕 X、再 Y、再 Z，即 :math:`R = R_z R_y R_x`）——
  用历史 ``calib_data/.../pose.json`` 里的 ``pose_matrix`` 反推验证过，误差 5e-18
* 标定链路里位置一律用 **米**（PnP / 三角化 / BA 都是米），只有界面才换 mm

单位换算在 ``utils.units``，本模块只管几何。
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

#: 旋转矩阵判据：与单位阵的最大偏差（防止把转置/列主序的错误矩阵喂下去）
_ORTHONORMAL_TOL = 1e-4


def rotation_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    """欧拉角（弧度，XYZ 顺序）→ 3×3 旋转矩阵。"""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return rot_z @ rot_y @ rot_x


def euler_from_matrix(matrix: np.ndarray) -> Tuple[float, float, float]:
    """3×3 旋转矩阵 → 欧拉角（弧度，XYZ 顺序）。

    .. note::
       俯仰角接近 ±90° 时进入万向锁，此时把 Rz 取 0，解不唯一但依然有效。
       机械臂正常工作区域不会到这里（关节限位挡着）。
    """
    rot = np.asarray(matrix, dtype=np.float64)[:3, :3]
    sin_pitch = float(np.clip(-rot[2, 0], -1.0, 1.0))
    pitch = math.asin(sin_pitch)

    if abs(rot[2, 0]) < 1.0 - 1e-9:
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        roll = math.atan2(rot[2, 1], rot[2, 2])
    else:  # 万向锁
        yaw = 0.0
        roll = math.atan2(-rot[1, 2], rot[1, 1])
    return roll, pitch, yaw


def pose_to_matrix(pose: List[float]) -> np.ndarray:
    """SDK 位姿 ``[x,y,z(m), rx,ry,rz(rad)]`` → 4×4 齐次矩阵。"""
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation_matrix(float(pose[3]), float(pose[4]), float(pose[5]))
    matrix[:3, 3] = [float(pose[0]), float(pose[1]), float(pose[2])]
    return matrix


def matrix_to_pose(matrix: np.ndarray) -> List[float]:
    """4×4 齐次矩阵 → SDK 位姿（米 + 弧度）。"""
    matrix = np.asarray(matrix, dtype=np.float64)
    rx, ry, rz = euler_from_matrix(matrix)
    return [float(matrix[0, 3]), float(matrix[1, 3]), float(matrix[2, 3]), rx, ry, rz]


def transform(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    """OpenCV 的 ``(rvec, tvec)`` → 4×4。"""
    rotation, _ = _rodrigues(rvec)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = np.asarray(tvec, dtype=np.float64).reshape(3)
    return matrix


def to_rvec_tvec(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """4×4 → OpenCV 的 ``(rvec, tvec)``。"""
    matrix = np.asarray(matrix, dtype=np.float64)
    rvec, _ = _rodrigues(matrix[:3, :3], inverse=True)
    return rvec, matrix[:3, 3].copy()


def _rodrigues(vector_or_matrix, inverse: bool = False):
    """本模块自带的 Rodrigues，避免为一个函数引入 cv2（干跑测试时也能用）。"""
    # solvePnP 返回的 rvec 形状是 (3,1)，矩阵是 (3,3)：两个方向都先规整成扁平/方阵
    value = np.asarray(vector_or_matrix, dtype=np.float64)
    if not inverse:
        vector = value.reshape(-1)
        angle = float(np.linalg.norm(vector))
        if angle < 1e-12:
            return np.eye(3), np.zeros(3)
        axis = vector / angle
        skew = np.array([[0, -axis[2], axis[1]],
                         [axis[2], 0, -axis[0]],
                         [-axis[1], axis[0], 0]])
        rotation = (np.eye(3) + math.sin(angle) * skew
                    + (1 - math.cos(angle)) * (skew @ skew))
        return rotation, axis
    # 矩阵 → 轴角
    rotation = value.reshape(3, 3)
    cos_angle = (float(np.trace(rotation)) - 1.0) / 2.0
    angle = math.acos(max(-1.0, min(1.0, cos_angle)))
    if angle < 1e-9:
        return np.zeros(3), None
    if abs(math.pi - angle) < 1e-6:  # 接近 180°：从对称部分取轴
        axis = np.sqrt(np.maximum((np.diag(rotation) + 1.0) / 2.0, 0.0))
        return axis * angle, None
    axis = np.array([rotation[2, 1] - rotation[1, 2],
                     rotation[0, 2] - rotation[2, 0],
                     rotation[1, 0] - rotation[0, 1]]) / (2 * math.sin(angle))
    return axis * angle, axis


def invert(matrix: np.ndarray) -> np.ndarray:
    """刚体变换求逆（用转置，比 np.linalg.inv 稳）。"""
    matrix = np.asarray(matrix, dtype=np.float64)
    rotation = matrix[:3, :3]
    translation = matrix[:3, 3]
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = rotation.T
    result[:3, 3] = -rotation.T @ translation
    return result


def translation_of(matrix: np.ndarray) -> np.ndarray:
    """取平移部分（米）。"""
    return np.asarray(matrix, dtype=np.float64)[:3, 3].copy()


def rotation_of(matrix: np.ndarray) -> np.ndarray:
    """取旋转部分。"""
    return np.asarray(matrix, dtype=np.float64)[:3, :3].copy()


def rotation_angle_deg(rotation) -> float:
    """两个旋转之间的夹角（输入 3×3 的话是它相对单位阵的转角），单位 °。"""
    rotation = np.asarray(rotation, dtype=np.float64)
    if rotation.shape == (4, 4):
        rotation = rotation[:3, :3]
    cos_angle = (float(np.trace(rotation)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_angle))))


def difference(left: np.ndarray, right: np.ndarray) -> Tuple[float, float]:
    """两个位姿之差：``(平移 mm, 旋转 °)`` —— 计划书里的主指标就是这两项。"""
    delta = invert(left) @ right
    translation_mm = float(np.linalg.norm(delta[:3, 3])) * 1000.0
    return translation_mm, rotation_angle_deg(delta)


def is_rotation(matrix: np.ndarray, tol: float = _ORTHONORMAL_TOL) -> bool:
    """校验是不是合法旋转矩阵（正交且行列式 +1）。"""
    rotation = np.asarray(matrix, dtype=np.float64)
    if rotation.shape == (4, 4):
        rotation = rotation[:3, :3]
    if rotation.shape != (3, 3):
        return False
    identity = rotation.T @ rotation - np.eye(3)
    return np.abs(identity).max() < tol and abs(np.linalg.det(rotation) - 1.0) < tol


def format_matrix(matrix: np.ndarray, decimals: int = 6, indent: str = "  ") -> str:
    """4×4 矩阵排版成多行文本（写 result.json / 界面显示都是它）。"""
    lines = []
    for row in np.asarray(matrix, dtype=np.float64):
        lines.append(indent + " ".join(f"{value:>{decimals + 4}.{decimals}f}"
                                       for value in row))
    return "\n".join(lines)
