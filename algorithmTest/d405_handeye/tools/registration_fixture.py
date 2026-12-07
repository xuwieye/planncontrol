# -*- coding: utf-8 -*-
"""配准测试场景：**有 3D 结构**的合成场景 + 多个视角的样本（含故意做差的 X）。

为什么不能用 selftest_stitch 里那面解析平面：**平面在 ICP 里是退化的** —— 沿平面滑动
代价为零，配准会滑到任意位置（而且"点到平面的距离"这个指标对平面内的滑移完全看不见）。
所以配准这条链要另造一个场景：**桌面（大平面）+ 桌上的方块**，方块提供三个正交面把 6 自由度
全部约束住。桌面同时扮演 merge.py 里的"远处墙面"：落在裁剪盒外面，用来验证「必须裁 ROI」。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import transforms  # noqa: E402


def scene_points(*, table_half: float = 0.45, box_size: float = 0.09,
                 table_step: float = 0.006, seed: int = 11) -> Tuple[np.ndarray, np.ndarray]:
    """基座系里的合成场景：桌面（z=0 大平面）+ 桌上的方块。

    :returns: ``(object_points, table_points)`` —— 两片分开返回，方便「ROI 内/外」分别处理
    """
    rng = np.random.default_rng(seed)

    # 方块：5 个面（底面贴在桌上，不用）——三个正交面把位姿完全约束住
    half = box_size / 2.0
    grid = np.linspace(-half, half, 24)
    faces: List[np.ndarray] = []
    for axis in range(3):
        for sign in (1, -1):
            if axis == 2 and sign < 0:
                continue                       # 底面
            u, v = np.meshgrid(grid, grid)
            face = np.zeros((u.size, 3))
            other = [index for index in range(3) if index != axis]
            face[:, other[0]] = u.ravel()
            face[:, other[1]] = v.ravel()
            face[:, axis] = sign * half
            faces.append(face)
    box = np.concatenate(faces, axis=0)
    box[:, 2] += half                          # 坐到桌面上
    box += rng.normal(0.0, 0.0002, box.shape)  # 一点点噪声（真点云都有）

    # 桌面：大平面（远处部分会在裁剪盒外面，用来验证"必须裁 ROI"）
    side = np.linspace(-table_half, table_half, 190)
    gx, gy = np.meshgrid(side, side)
    table = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1)
    table[:, 2] += rng.normal(0.0, table_step, table.shape[0])
    return box, table


def look_at(center: Sequence[float], distance: float, yaw_deg: float,
            pitch_deg: float) -> np.ndarray:
    """生成一个「站在 ``center`` 外 ``distance`` 处、朝着它看」的相机位姿（base←cam）。"""
    yaw = np.radians(yaw_deg)
    pitch = np.radians(pitch_deg)
    direction = np.array([np.cos(pitch) * np.cos(yaw),
                          np.cos(pitch) * np.sin(yaw),
                          np.sin(pitch)])
    eye = np.asarray(center, dtype=np.float64) + direction * distance
    forward = np.asarray(center, dtype=np.float64) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(right) < 1e-9:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    matrix = np.eye(4)
    matrix[:3, 0], matrix[:3, 1], matrix[:3, 2] = right, down, forward
    matrix[:3, 3] = eye
    return matrix


def make_samples(*, views: int = 3, bias_mm=(6.0, 0.0, 0.0), bias_deg=(0.0, 0.0, 0.2),
                 distance: float = 0.40, seed: int = 11,
                 interference: bool = False, noise_points: int = 60_000,
                 noise_spread: float = 0.015) -> Dict:
    """造一份配准测试用的样本集。

    * 场景 = 桌面 + 方块（见 :func:`scene_points`）；
    * 相机位姿 = 围着方块转的几个视角（``base_from_cam_true``）；
    * 样本点云 = 场景点变换到**各视角的相机系**（= ④页 ``cloud_00.npz`` 里的那种数据）；
    * 法兰位姿 = ``base_from_cam_true @ inv(X_true)``（**真值**链路，正着推回来）；
    * 返回里同时给出 ``X_true`` / ``X_bias``（故意做差的手眼结果）与 ROI（只包住方块）。

    :param interference: 在**裁剪盒外面**塞一大团噪声点（数量远多于工件本身）—— 复现 merge.py 说的
        “远处墙面噪声极大且数量占优，会把 ICP 带偏”。注意必须是**每个视角各自独立**的一团：
        刚性跟着场景转的噪声不构成干扰（对齐它对大家都一致），真实远墙/反光面的实测形状是逐帧不同的，
        所以这里也逐帧重新采。
    :returns: ``{samples, poses_true, X_true, X_bias, roi, wide_roi, object_points, table_points}``
    """
    box, table = scene_points(seed=seed)
    # 场景 = 方块 + 桌子近处那一圈（远处留给"ROI 外面"，用来做负例）
    near = np.abs(table[:, :2]).max(axis=1) < 0.30
    scene = np.concatenate([box, table[near]], axis=0)

    poses_true: List[np.ndarray] = []
    for index in range(int(views)):
        yaw = -40.0 + 70.0 * index / max(1, views - 1)
        pitch = 22.0 + 6.0 * (index % 2)
        poses_true.append(look_at([0.0, 0.0, 0.045], distance, yaw, pitch))

    X_true = transforms.pose_to_matrix([0.0082, -0.0039, 0.0208, 0.0076, 0.0188, 3.0175])
    delta = np.eye(4)
    delta[:3, 3] = np.asarray(bias_mm, dtype=np.float64) / 1000.0
    delta[:3, :3] = transforms.rotation_matrix(*np.radians(np.asarray(bias_deg, dtype=np.float64)))
    X_bias = X_true @ delta                    # 故意做差的手眼结果

    samples: List[Dict] = []
    for index, base_from_cam in enumerate(poses_true):
        in_cam = (scene - base_from_cam[:3, 3]) @ base_from_cam[:3, :3]
        visible = in_cam[:, 2] > 0.05           # 相机后面/贴脸的不要
        points = in_cam[visible].astype(np.float64)
        if interference:
            rng = np.random.default_rng(seed + 101 * (index + 1))
            blob = rng.normal(0.0, noise_spread, (int(noise_points), 3))
            blob += np.array([0.55, 0.0, 0.06])          # 挪到裁剪盒外面（盒子只到 ±75mm）
            blob_cam = (blob - base_from_cam[:3, 3]) @ base_from_cam[:3, :3]
            points = np.concatenate([points, blob_cam[blob_cam[:, 2] > 0.05]], axis=0)
        flange = base_from_cam @ transforms.invert(X_true)
        samples.append({
            "name": f"scan_{index + 1:03d}",
            "index": index + 1,
            "xyz": points,
            "rgb": None,
            "flange_matrix": flange.tolist(),
            "flange_pose": transforms.matrix_to_pose(flange),
        })

    low = np.array([-0.075, -0.075, -0.02])
    high = np.array([0.075, 0.075, 0.115])      # 只包住方块（桌子/噪声在盒外 → 会被裁掉）
    wide = (low - 5.0, high + 5.0)              # “不裁”的对照：把整片场景都喂进去
    return {"samples": samples, "poses_true": poses_true, "X_true": X_true, "X_bias": X_bias,
            "roi": (low, high), "wide_roi": wide,
            "object_points": box, "table_points": table}


def relative_pose_error(poses_a: Sequence[np.ndarray], poses_b: Sequence[np.ndarray],
                        i: int, j: int) -> Tuple[float, float]:
    """两组位姿里 (i,j) 的**相对位姿**差多少（mm / °）—— 配准的硬指标。

    绝对位姿会被"第 0 个节点固定在机械臂位姿上"这条约定整体搬走，所以只能比相对关系：
    ``T_i→j = inv(pose[j]) @ pose[i]``，两组各算一遍，再取两者之差的平移/旋转。
    """
    from calib.register import pose_delta

    def relative(poses: Sequence[np.ndarray]) -> np.ndarray:
        return transforms.invert(np.asarray(poses[j], dtype=np.float64)) @ np.asarray(
            poses[i], dtype=np.float64)

    return pose_delta(relative(poses_b), relative(poses_a))
