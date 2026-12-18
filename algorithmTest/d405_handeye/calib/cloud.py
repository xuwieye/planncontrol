# -*- coding: utf-8 -*-
"""点云内核（Qt-free）：``result.json`` → X、深度 → **RGB 光轴系**点云、取色、体素、拼接、npz/PLY。

坐标链（**每一环都不能省**）::

    depth_XX.png (Z16 原值)
      └─ depth 内参 + depth_scale_m            → 深度系点（= 左红外光心系）
           └─ extrinsics.depth_to_color (R, t)  → **RGB 光轴系点**（与③页 PnP 同一坐标系）
                └─ X（result.json）             → 法兰系
                     └─ F_i（flange_pose）      → 基座系

为什么第 2 步是硬要求（用户 2026-09-23 特别强调）：③页解 X 用的是**彩色图**做 PnP
（``color_intrinsics`` + ``undistortPoints``），所以 X 只对"彩色光轴系"成立。
D405 的深度原点在**左红外光心**（与彩色差 0.017mm / 0.371°，0.4m 处约 2~3mm），
拿深度系的点直接乘 X 会系统性偏 —— 而且看起来完全正常，很晚才发现。

本模块不 import Qt、不 import cv2/pyrealsense2 也能加载（用到时才延迟导入），
所以 ``tools/selftest_stitch.py`` 可以在没有相机、没有界面的环境里干跑。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import config
from camera import OPENCV_DISTORTION
from utils import transforms, units

#: meta 里没有深度尺度时的兜底（D405 实测 1e-4 m/单位）——用到会打 WARN
DEFAULT_DEPTH_SCALE_M = 0.0001

#: 深度/彩色图读不出来时的报错前缀
IMAGE_ERROR = "读不出图像"


class CloudError(RuntimeError):
    """点云链路错误（读图/读结果/存盘/几何不合法）。"""


# ====================================================================== 标定结果
@dataclass
class Handeye:
    """③页 ``result.json`` 里的手眼关系（X = T_flange←camera_optical，米）。"""

    X: np.ndarray
    session: str = ""
    created: str = ""
    main_label: str = ""
    path: Optional[Path] = None
    metrics: Dict = field(default_factory=dict)
    camera: Dict = field(default_factory=dict)

    def pose_mm_deg(self) -> List[float]:
        """``[x, y, z(mm), rx, ry, rz(°)]``（界面显示用）。"""
        return units.pose_to_display(transforms.matrix_to_pose(self.X))

    def summary(self) -> str:
        """一行摘要（界面 + 日志 + 存盘）。"""
        pose = self.pose_mm_deg()
        translation = "  ".join(f"{value:+.1f}" for value in pose[:3])
        rotation = "  ".join(f"{value:+.2f}" for value in pose[3:])
        bits = [f"X 平移 {translation} mm", f"旋转 {rotation} °"]
        if self.main_label:
            bits.append(self.main_label)
        if self.session:
            bits.append(self.session)
        if self.created:
            bits.append(f"求解于 {self.created}")
        return " · ".join(bits)

    def text(self) -> str:
        """多行文本（写入扫描会话的 meta，方便日后回溯用了哪份标定）。"""
        return (f"# 手眼结果：{self.session}（{self.created}）\n"
                f"# 方法：{self.main_label}\n"
                f"# {self.summary()}\n" + transforms.format_matrix(self.X))


def load_handeye(target) -> Handeye:
    """读 ``result.json``（或它所在的会话目录），取出并校验 X。

    :raises CloudError: 文件不存在 / 不是 JSON / 没有 ``X`` / X 不是合法刚体变换
    """
    path = Path(target)
    if path.is_dir():
        path = path / "result.json"
    if not path.exists():
        raise CloudError(f"没有标定结果文件：{path}（先去③页求解并保存 result.json）")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - 坏文件要给能照着修的提示
        raise CloudError(f"读 {path.name} 失败：{exc}") from exc

    matrix = payload.get("X")
    if matrix is None:
        raise CloudError(f"{path.name} 里没有 X 字段（不是本工具的求解结果？）")
    try:
        X = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
    except Exception as exc:  # noqa: BLE001
        raise CloudError(f"{path.name} 的 X 不是 4×4：{exc}") from exc
    if not transforms.is_rotation(X):
        raise CloudError(f"{path.name} 的 X 不是合法刚体变换（旋转部分不正交）——"
                         "文件被手改过？重解一次更稳妥")

    return Handeye(X=X, session=str(payload.get("session") or path.parent.name),
                   created=str(payload.get("created") or ""),
                   main_label=str(payload.get("main_label") or ""),
                   path=path, metrics=dict(payload.get("metrics") or {}),
                   camera=dict(payload.get("camera") or {}))


# ====================================================================== 内参工具
def _intrinsics_ready(intrinsics: Optional[Dict]) -> bool:
    if not intrinsics:
        return False
    try:
        return (float(intrinsics.get("fx") or 0) > 0
                and float(intrinsics.get("fy") or 0) > 0
                and float(intrinsics.get("ppx") or 0) > 0
                and float(intrinsics.get("ppy") or 0) > 0)
    except Exception:  # noqa: BLE001
        return False


def _model_attr(name: str):
    """meta 里存的是 ``str(intrinsics.model)``（形如 ``distortion.brown_conrady``）。"""
    try:
        import pyrealsense2 as rs
    except ImportError:
        return None
    key = str(name or "").split(".")[-1]
    return getattr(rs.distortion, key, None)


def rs_intrinsics(intrinsics: Dict, size: Optional[Sequence[int]] = None):
    """把 meta 里的内参字典还原成 SDK 的 ``rs.intrinsics``（失败返回 ``None``）。

    为什么要还原：**彩色**流的畸变模型是 ``inverse_brown_conrady``（角落里差 ~18px），
    自己实现容易错；SDK 的 ``rs2_project_point_to_pixel`` 才认得它。实测逐点调用约
    1µs/点（23 万点 ≈0.25s），完全负担得起。
    """
    if intrinsics.get("model") == OPENCV_DISTORTION:
        return None
    try:
        import pyrealsense2 as rs
    except ImportError:
        return None
    if not _intrinsics_ready(intrinsics):
        return None
    width = int(intrinsics.get("w") or (size[0] if size else 0) or 0)
    height = int(intrinsics.get("h") or (size[1] if size else 0) or 0)
    if width <= 0 or height <= 0:
        return None
    try:
        restored = rs.intrinsics()
        restored.width = width
        restored.height = height
        restored.ppx = float(intrinsics.get("ppx") or 0.0)
        restored.ppy = float(intrinsics.get("ppy") or 0.0)
        restored.fx = float(intrinsics.get("fx") or 0.0)
        restored.fy = float(intrinsics.get("fy") or 0.0)
        model = _model_attr(str(intrinsics.get("model") or ""))
        restored.model = model if model is not None else rs.distortion.brown_conrady
        coeffs = [float(value) for value in (intrinsics.get("coeffs") or [])]
        restored.coeffs = (coeffs + [0.0] * 5)[:5]
        return restored
    except Exception:  # noqa: BLE001 - 个别字段 SDK 不认就退回自算
        return None


def _opencv_camera(intrinsics: Dict) -> Tuple[np.ndarray, np.ndarray]:
    matrix = np.array([[intrinsics["fx"], 0.0, intrinsics["ppx"]],
                       [0.0, intrinsics["fy"], intrinsics["ppy"]],
                       [0.0, 0.0, 1.0]], dtype=np.float64)
    return matrix, np.asarray(intrinsics["coeffs"], dtype=np.float64)


def deproject_opencv(uv: np.ndarray, z: np.ndarray, intrinsics: Dict) -> np.ndarray:
    """Brown–Conrady 像素与轴向深度（米）转相机光轴系坐标。"""
    import cv2

    matrix, coeffs = _opencv_camera(intrinsics)
    rays = cv2.undistortPoints(uv.reshape(-1, 1, 2), matrix, coeffs).reshape(-1, 2)
    return np.column_stack((rays * z[:, None], z))


def depth_to_color_matrix(extrinsics: Optional[Dict]) -> Optional[np.ndarray]:
    """``meta.extrinsics.depth_to_color`` → 4×4（米）；缺字段/不合法返回 ``None``。

    方向是**点**的变换：``p_color = R @ p_depth + t``（librealsense 的
    ``get_extrinsics_to`` 就是这个语义）。

    .. warning::
       ``rotation`` 那 9 个数是**列主序**存的（见 :func:`rotation_from_device`）——
       按行主序读会差一个转置，2026-09-23 真机对账实测中位 21mm。
    """
    if not extrinsics:
        return None
    payload = extrinsics.get("depth_to_color") if "depth_to_color" in extrinsics else extrinsics
    if not payload:
        return None
    rotation = payload.get("rotation")
    translation = payload.get("translation_m")
    if rotation is None or translation is None:
        return None
    matrix = np.eye(4, dtype=np.float64)
    try:
        matrix[:3, :3] = rotation_from_device(rotation)
        matrix[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    except Exception:  # noqa: BLE001 - 形状不对就当没有
        return None
    if not transforms.is_rotation(matrix):
        return None
    return matrix


def rotation_from_device(values) -> np.ndarray:
    """设备给的 9 个数 → 3×3 旋转矩阵（**列主序**）。

    librealsense 的 ``rs2_extrinsics.rotation`` 是 column-major 存放的，
    pyrealsense2 把原始 9 个数直接暴露出来；所以要先 ``reshape(3, 3)`` 再转置。

    为什么要写这么长一段：按行主序读会差**一个转置**（= 反向旋转 0.363°），
    在 1.4m 处就是 20mm、5m 处 90mm，而且**看起来完全正常**。
    2026-09-23 用真机数据对账确认（``tools/check_color_chain.py``）：
    列主序与 SDK 误差 0.0001mm，行主序 21.3mm。
    """
    return np.asarray(values, dtype=np.float64).reshape(3, 3).T.copy()


def rotation_to_device(rotation) -> List[float]:
    """3×3 旋转矩阵 → 设备格式的 9 个数（列主序）。

    给 ``rs.extrinsics.rotation`` 赋值时必须用这个（否则 SDK 那边会再转置一次 ——
    对账就会报一个假的 20mm）。
    """
    return np.asarray(rotation, dtype=np.float64).reshape(3, 3).T.reshape(-1).tolist()


# ====================================================================== 深度 → 点
def read_depth(source) -> Optional[np.ndarray]:
    """读深度图（路径或现成数组）。返回 ``uint16/float`` 的 2D 数组；读不出返回 ``None``。"""
    if isinstance(source, np.ndarray):
        return source if source.ndim == 2 else None
    import cv2

    image = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 2:
        return None
    return image


def median_depth(paths: Sequence) -> np.ndarray:
    """多帧深度逐像素取中位（相机不动，无需配准；中位比均值抗飞点）。

    约定与采集链**完全一致**：0（无效）照常参与中位（照 ``StitchRunner`` 建云时的做法，
    这样「LingBot 优化云」的输入与原始云同源、逐像素可比）；尺寸不一致时退回第一帧；
    全部读不出 / 没有帧 → :class:`CloudError`。元素可以是路径，也可以是现成的 2D 数组。
    """
    import cv2

    stack = []
    for path in paths:
        image = path if isinstance(path, np.ndarray) else \
            cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is not None and image.ndim == 2:
            stack.append(image)
    if not stack:
        raise CloudError("深度帧一张都读不出来")
    if len(stack) == 1:
        return stack[0]
    shapes = {item.shape for item in stack}
    if len(shapes) > 1:  # 理论上不会：同一个会话内不换分辨率
        return stack[0]
    return np.median(np.stack(stack).astype(np.float32), axis=0).astype(np.uint16)


def depth_points(source, intrinsics: Dict, depth_scale_m: Optional[float], *,
                 stride: int = 1, depth_range_m: Optional[Sequence[float]] = None,
                 on_log: Optional[Callable[[str, str], None]] = None
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """深度图 → **深度系**点（= 左红外光心系）与对应的像素坐标。

    :returns: ``(xyz(N,3) 米, uv(N,2) 像素)``；深度为 0 的像素直接丢。
    """
    if not _intrinsics_ready(intrinsics):
        raise CloudError("深度内参不完整（meta 里 streams.depth 缺 fx/fy/ppx/ppy）")
    depth = read_depth(source)
    if depth is None:
        raise CloudError(f"{IMAGE_ERROR}：{source}")

    scale = float(depth_scale_m or 0.0)
    if not np.isfinite(scale) or scale <= 0:
        if intrinsics.get("model") == OPENCV_DISTORTION:
            raise CloudError("Gemini 336L 样本缺少有效的深度尺度")
        scale = DEFAULT_DEPTH_SCALE_M
        if on_log is not None:
            on_log("WARN", f"meta 里没有深度尺度，按 D405 常见值 {scale} m/单位算"
                           "（数值可能差 10 倍，请核对）")

    step = max(1, int(stride))
    sampled = np.asarray(depth[::step, ::step], dtype=np.float64)
    rows, columns = np.mgrid[0:sampled.shape[0], 0:sampled.shape[1]]
    u = columns.astype(np.float64) * step
    v = rows.astype(np.float64) * step
    z = sampled * scale

    valid = sampled > 0
    if depth_range_m:
        low, high = float(depth_range_m[0]), float(depth_range_m[1])
        valid &= (z >= low) & (z <= high)
    if not valid.any():
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)

    uv = np.column_stack((u[valid], v[valid]))
    if intrinsics.get("model") == OPENCV_DISTORTION:
        return deproject_opencv(uv, z[valid], intrinsics), uv

    coefficients = [float(value) for value in (intrinsics.get("coeffs") or [])]
    if any(abs(value) > 1e-9 for value in coefficients) and on_log is not None:
        on_log("WARN", "深度流带非零畸变系数，而本模块按小孔模型反投影（D405 实测全 0）——"
                       "换过机型的话结论要重算")

    fx, fy = float(intrinsics["fx"]), float(intrinsics["fy"])
    ppx, ppy = float(intrinsics["ppx"]), float(intrinsics["ppy"])
    x = (u - ppx) / fx * z
    y = (v - ppy) / fy * z
    xyz = np.stack([x[valid], y[valid], z[valid]], axis=1)
    return xyz, uv


def transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """刚体变换点：``p' = R @ p + t``。"""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    matrix = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
    if points.shape[0] == 0:
        return points.copy()
    return points @ matrix[:3, :3].T + matrix[:3, 3]


# ====================================================================== 取色
def project_to_color(points: np.ndarray, intrinsics: Dict, *, hint_uv: Optional[np.ndarray] = None,
                     hint_size: Optional[Sequence[int]] = None,
                     prefer_sdk: bool = True) -> Tuple[np.ndarray, np.ndarray, str]:
    """RGB 光轴系点 → 彩色像素坐标。

    * 首选 SDK 的 ``rs2_project_point_to_pixel``（认得 ``inverse_brown_conrady``）；
    * 退化路径：拿深度像素坐标当彩色像素坐标（D405 彩色与左红外几乎共光心，
      偏差 ~5px，只影响观感；两种分辨率不同时按比例缩放到彩色网格）。

    :returns: ``(uv(N,2) 浮点像素, valid(N), method)``；``method`` 取 ``sdk`` / ``same_pixel``
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    count = points.shape[0]
    if count == 0:
        return np.zeros((0, 2)), np.zeros(0, dtype=bool), "none"

    if intrinsics.get("model") == OPENCV_DISTORTION:
        import cv2

        matrix, coeffs = _opencv_camera(intrinsics)
        valid = np.isfinite(points).all(axis=1) & (points[:, 2] > 1e-6)
        uv = np.zeros((count, 2), dtype=np.float64)
        if valid.any():
            zero = np.zeros(3, dtype=np.float64)
            projected, _ = cv2.projectPoints(points[valid], zero, zero, matrix, coeffs)
            uv[valid] = projected.reshape(-1, 2)
        return uv, valid, "opencv"

    if prefer_sdk:
        restored = rs_intrinsics(intrinsics)
        if restored is not None:
            import pyrealsense2 as rs

            uv = np.zeros((count, 2), dtype=np.float64)
            valid = np.zeros(count, dtype=bool)
            for index, point in enumerate(points.tolist()):
                if point[2] <= 1e-6:  # 相机背后：SDK 会返回主点，得自己挡掉
                    continue
                pixel = rs.rs2_project_point_to_pixel(restored, point)
                if pixel is None:
                    continue
                u, v = float(pixel[0]), float(pixel[1])
                if not (np.isfinite(u) and np.isfinite(v)):
                    continue
                uv[index] = (u, v)
                valid[index] = True
            return uv, valid, "sdk"

    if hint_uv is not None and np.asarray(hint_uv).size:
        uv = np.asarray(hint_uv, dtype=np.float64).reshape(-1, 2)
        if uv.shape[0] == count:
            width = float(intrinsics.get("w") or 0)
            height = float(intrinsics.get("h") or 0)
            if hint_size and hint_size[0] and hint_size[1] and width > 0 and height > 0:
                scale_x = width / float(hint_size[0])
                scale_y = height / float(hint_size[1])
                uv = uv * np.array([scale_x, scale_y], dtype=np.float64)
            return uv, np.ones(count, dtype=bool), "same_pixel"

    width = float(intrinsics.get("w") or 0)
    height = float(intrinsics.get("h") or 0)
    fx, fy = float(intrinsics.get("fx") or 0), float(intrinsics.get("fy") or 0)
    ppx, ppy = float(intrinsics.get("ppx") or 0), float(intrinsics.get("ppy") or 0)
    if fx <= 0 or fy <= 0:
        return np.zeros((count, 2)), np.zeros(count, dtype=bool), "none"
    z = np.where(points[:, 2] > 1e-6, points[:, 2], 1.0)
    uv = np.stack([ppx + fx * points[:, 0] / z, ppy + fy * points[:, 1] / z], axis=1)
    return uv, points[:, 2] > 1e-6, "pinhole"


def sample_colors(uv: np.ndarray, valid: np.ndarray, image: np.ndarray,
                  *, fallback_uv: Optional[np.ndarray] = None,
                  fallback_color: Tuple[int, int, int] = (150, 150, 150)
                  ) -> np.ndarray:
    """按像素坐标在彩色图上取色（最近邻），返回 ``(N,3) RGB uint8``。"""
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] < 3:
        raise CloudError("彩色图不是三通道（读错了？）")
    height, width = image.shape[:2]
    count = uv.shape[0]
    colors = np.empty((count, 3), dtype=np.uint8)
    colors[:, :] = np.asarray(fallback_color, dtype=np.uint8)
    if count == 0:
        return colors

    def lookup(coords: np.ndarray, mask: np.ndarray) -> np.ndarray:
        columns = np.rint(coords[:, 0]).astype(np.int64)
        rows = np.rint(coords[:, 1]).astype(np.int64)
        inside = mask & (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)
        picked = np.zeros((count, 3), dtype=np.uint8)
        if inside.any():
            bgr = image[rows[inside], columns[inside]][:, ::-1]  # BGR → RGB
            picked[inside] = bgr
        picked[~inside] = np.asarray(fallback_color, dtype=np.uint8)
        return picked

    colors = lookup(np.asarray(uv, dtype=np.float64).reshape(-1, 2), np.asarray(valid, dtype=bool))
    if fallback_uv is not None and not np.all(valid):
        backup = lookup(np.asarray(fallback_uv, dtype=np.float64).reshape(-1, 2),
                        np.ones(count, dtype=bool))
        colors[~np.asarray(valid, dtype=bool)] = backup[~np.asarray(valid, dtype=bool)]
    return colors


# ====================================================================== 建云
def build_cloud(depth_source, color_source, *, depth_intrinsics: Dict, color_intrinsics: Dict,
                depth_scale_m: Optional[float], extrinsics: Optional[Dict],
                color_size: Optional[Sequence[int]] = None,
                stride: Optional[int] = None, depth_range_m: Optional[Sequence[float]] = None,
                prefer_sdk: bool = True,
                on_log: Optional[Callable[[str, str], None]] = None) -> Dict:
    """一个点位：深度图 → **RGB 光轴系**点云 + 彩色。

    :returns: ``{xyz, rgb, points, frame, extrinsics_source, color_lookup, depth_stats}``
        ``xyz`` 是**彩色光轴系**（经过 depth→color 外参），可直接乘 X 用。
    """
    stride = int(stride or config.STITCH_PIXEL_STRIDE)
    depth_range_m = depth_range_m or config.STITCH_DEPTH_RANGE_M

    xyz_depth, uv_hint = depth_points(depth_source, depth_intrinsics, depth_scale_m,
                                      stride=stride, depth_range_m=depth_range_m,
                                      on_log=on_log)
    if xyz_depth.shape[0] == 0:
        raise CloudError("深度图里没有有效点（全 0 或被深度范围裁光了）")

    matrix = depth_to_color_matrix(extrinsics)
    source = "meta"
    if matrix is None:
        if depth_intrinsics.get("model") == OPENCV_DISTORTION:
            raise CloudError("Gemini 336L 样本缺少有效的深度到彩色外参")
        source = "missing"
        matrix = np.eye(4, dtype=np.float64)
        if on_log is not None:
            on_log("WARN", "meta 里没有 depth→color 外参：按两个系重合处理（D405 实测只差 "
                           "0.017mm / 0.371°，0.4m 处约 2~3mm）——本次点云会带这个量级的偏差")
    xyz_rgb = transform(xyz_depth, matrix)

    rgb = None
    method = "none"
    color = None
    if color_source is not None:
        import cv2

        color = cv2.imread(str(color_source), cv2.IMREAD_COLOR)
    if color is not None:
        uv, valid, method = project_to_color(xyz_rgb, color_intrinsics, hint_uv=uv_hint,
                                            hint_size=color_size, prefer_sdk=prefer_sdk)
        rgb = sample_colors(uv, valid, color, fallback_uv=None if method == "opencv" else uv_hint)
    else:
        if on_log is not None:
            on_log("WARN", f"{IMAGE_ERROR}（彩色）：{color_source} —— 这次点云只有几何、没有颜色")

    distances = np.linalg.norm(xyz_rgb, axis=1)
    return {
        "xyz": xyz_rgb,
        "rgb": rgb,
        "points": int(xyz_rgb.shape[0]),
        "frame": "rgb_optical",
        "extrinsics_source": source,
        "color_lookup": method,
        "depth_stats": {
            "min_m": float(distances.min()),
            "median_m": float(np.median(distances)),
            "max_m": float(distances.max()),
        },
    }


# ====================================================================== 抽稀 / 拼接
def voxel_downsample(xyz: np.ndarray, rgb: Optional[np.ndarray] = None,
                     sample_ids: Optional[np.ndarray] = None,
                     voxel_m: float = 0.0) -> Tuple[np.ndarray, Optional[np.ndarray],
                                                    Optional[np.ndarray]]:
    """按体素抽稀（每格留一个点）。``voxel_m<=0`` 原样返回。"""
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    if voxel_m is None or float(voxel_m) <= 0 or xyz.shape[0] == 0:
        return xyz, rgb, sample_ids
    keys = np.floor(xyz / float(voxel_m)).astype(np.int64)
    _, index = np.unique(keys, axis=0, return_index=True)
    index = np.sort(index)
    return (xyz[index],
            None if rgb is None else np.asarray(rgb)[index],
            None if sample_ids is None else np.asarray(sample_ids)[index])


def bounds(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """包围盒 ``(min(3), max(3))``（米）；空点云返回全 0。"""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if points.shape[0] == 0:
        zero = np.zeros(3, dtype=np.float64)
        return zero, zero.copy()
    return points.min(axis=0), points.max(axis=0)


# ====================================================================== 裁剪盒（ROI）
def box_mask(xyz: np.ndarray, low, high) -> np.ndarray:
    """轴对齐盒内的点（``(N,) bool``，边界算**在内**）。

    ④页「裁剪盒」的判定核：只决定**显示**哪些点，不改动任何点云数据。
    盒给反了（某轴 ``lo > hi``）或空点云 → 全 ``False``（宁可什么都不显示，
    也不要把"参数填错"变成"看起来正常"）。
    """
    points = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    if points.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    low = np.asarray(low, dtype=np.float64).reshape(3)
    high = np.asarray(high, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(low)) or not np.all(np.isfinite(high)):
        return np.zeros(points.shape[0], dtype=bool)
    if np.any(high < low):
        return np.zeros(points.shape[0], dtype=bool)
    # 逐轴比较（不要一次性开 (N,3) 的临时数组）：40 万点从 ~15ms 降到 ~2ms，
    # 拖动盒面时是每帧都要算的，这个量级差异直接决定跟不跟手。
    inside = np.ones(points.shape[0], dtype=bool)
    for axis in range(3):
        column = points[:, axis]
        inside &= (column >= low[axis] - 1e-12) & (column <= high[axis] + 1e-12)
        if not inside.any():
            break
    return inside


def box_bounds_from_points(points: np.ndarray, *, shrink: float = 0.02,
                           min_size_m: float = 1e-3) -> Optional[Tuple[np.ndarray,
                                                                      np.ndarray]]:
    """点云包围盒缩出来的初始裁剪盒（米）；空点云返回 ``None``。

    :param shrink: 每边往里缩的比例（0.02 = 各边收 2%，留出手感余量）
    :param min_size_m: 最小边长 —— 共面/单点这类退化点云也不会得到零厚度的盒
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if points.shape[0] == 0:
        return None
    low, high = points.min(axis=0), points.max(axis=0)
    span = high - low
    center = 0.5 * (low + high)
    half = np.maximum(0.5 * span * (1.0 - 2.0 * float(shrink)), 0.5 * float(min_size_m))
    return center - half, center + half


def stitch(samples: Sequence[Dict], X, *, poses: Optional[Sequence[np.ndarray]] = None,
           voxel_m: float = 0.0,
           on_progress: Optional[Callable[[int, str], None]] = None,
           on_log: Optional[Callable[[str, str], None]] = None) -> Dict:
    """把各点云按 ``T_base←cam = F_i · X`` 并到**基座系**。

    :param samples: ``[{"name", "xyz"(RGB 光轴系), "rgb", "flange_matrix"(4×4), "flange_pose"}]``
    :param X: ③页 result.json 的 X（flange←camera_optical）
    :param poses: 可选的**逐样本位姿**（``T_base←cam``，4×4）——④页「配准拼接」把 ICP 精修后的
        位姿从这里传进来；给了它就不再算 ``F_i·X``（``X`` 仍会记进 summary 做溯源）
    :returns: ``{xyz, rgb, sample_ids, per_sample, points_before_voxel, bbox_*, overlap,
        X, poses_source, voxel_m, elapsed_s}``
    """
    if poses is not None:
        poses = [np.asarray(item, dtype=np.float64).reshape(4, 4) for item in poses]
        if len(poses) != len(samples):
            raise CloudError(f"poses 个数（{len(poses)}）与样本数（{len(samples)}）对不上")
        for item in poses:
            if not transforms.is_rotation(item):
                raise CloudError("poses 里有非刚体变换（旋转部分不正交）")
        X = np.zeros((4, 4)) if X is None else np.asarray(X, dtype=np.float64).reshape(4, 4)
        poses_source = "icp"
    else:
        X = np.asarray(X, dtype=np.float64).reshape(4, 4)
        if not transforms.is_rotation(X):
            raise CloudError("X 不是合法刚体变换（旋转部分不正交）")
        poses_source = "arm"
    started = time.monotonic()
    merged: List[np.ndarray] = []
    merged_rgb: List[np.ndarray] = []
    merged_ids: List[np.ndarray] = []
    per_sample: List[Dict] = []
    total = len(samples)

    for index, sample in enumerate(samples):
        if on_progress is not None:
            on_progress(int(index / max(1, total) * 80), f"拼接 {sample.get('name', '')}")
        xyz = np.asarray(sample["xyz"], dtype=np.float64).reshape(-1, 3)
        rgb = sample.get("rgb")
        rgb = None if rgb is None else np.asarray(rgb, dtype=np.uint8).reshape(-1, 3)
        if poses is not None:
            base_from_cam = poses[index]           # 配准拼接：用精修后的位姿
        else:
            pose = np.asarray(sample.get("flange_matrix"), dtype=np.float64).reshape(4, 4)
            base_from_cam = pose @ X
        moved = transform(xyz, base_from_cam)
        merged.append(moved)
        merged_rgb.append(np.full((moved.shape[0], 3), 200, dtype=np.uint8)
                          if rgb is None else rgb)
        merged_ids.append(np.full(moved.shape[0], index, dtype=np.int32))
        # ``pose_display`` 一直是**机械臂读到的法兰位姿**（描述用）；
        # 真正拿来拼的位姿在 ``camera_origin_m`` 里能看出来（配准拼接时它跟法兰位姿不是一回事）
        pose_arm = np.asarray(sample.get("flange_matrix"), dtype=np.float64).reshape(4, 4)
        pose_mm_deg = transforms.matrix_to_pose(pose_arm)
        per_sample.append({
            "name": str(sample.get("name") or f"#{index + 1}"),
            "points": int(moved.shape[0]),
            "pose_display": [round(float(value), 3) for value in
                             ([value * 1000.0 for value in pose_mm_deg[:3]]
                              + [np.degrees(value) for value in pose_mm_deg[3:]])],
            "camera_origin_m": [round(float(value), 6) for value in base_from_cam[:3, 3]],
            "T_base_from_camera": base_from_cam.tolist(),
            "source": poses_source,
        })

    xyz_all = np.concatenate(merged, axis=0) if merged else np.zeros((0, 3))
    rgb_all = np.concatenate(merged_rgb, axis=0) if merged_rgb else np.zeros((0, 3), np.uint8)
    ids_all = np.concatenate(merged_ids, axis=0) if merged_ids else np.zeros(0, np.int32)
    before = int(xyz_all.shape[0])

    overlap = None
    if config.STITCH_OVERLAP_PROBE and before:
        if on_progress is not None:
            on_progress(85, "抽查重叠贴合度")
        overlap = overlap_spread(xyz_all, ids_all)

    xyz_out, rgb_out, ids_out = voxel_downsample(xyz_all, rgb_all, ids_all, voxel_m)
    low, high = bounds(xyz_out)
    if on_progress is not None:
        on_progress(100, "拼接完成")

    summary = {
        "xyz": xyz_out,
        "rgb": rgb_out if rgb_out is not None else rgb_all,
        "sample_ids": ids_out if ids_out is not None else ids_all,
        "per_sample": per_sample,
        "points_before_voxel": before,
        "points": int(xyz_out.shape[0]),
        "voxel_m": float(voxel_m or 0.0),
        "bbox_min": low,
        "bbox_max": high,
        "size_m": high - low,
        "overlap": overlap,
        "X": X.tolist(),
        "poses_source": poses_source,
        "elapsed_s": round(time.monotonic() - started, 3),
    }
    if on_log is not None:
        size = summary["size_m"] * 1000.0
        on_log("INFO", f"拼接完成：{total} 个样本 · {before:,} 点"
                       + (f" → 体素 {voxel_m * 1000:g}mm 后 {summary['points']:,} 点"
                          if voxel_m else "")
                       + f" · 包围盒 {size[0]:.0f}×{size[1]:.0f}×{size[2]:.0f} mm"
                       + f" · {summary['elapsed_s']:.1f}s")
        if overlap:
            on_log("INFO", f"重叠贴合度抽查：各样本到其它样本的最近邻中位 "
                           f"{overlap['median_mm']:.2f} mm（下界是采样间距，不是误差）")
    return summary


def overlap_spread(xyz: np.ndarray, sample_ids: np.ndarray, *, limit: int = 20_000,
                   seed: int = 0) -> Optional[Dict]:
    """各样本的点到「其它样本」的最近邻距离（中位，mm）—— 拼接错位会明显变大。

    只做抽查：点云本身有采样间距（步长/体素），所以这个数的**下界**是间距而不是 0。
    """
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    sample_ids = np.asarray(sample_ids).reshape(-1)
    if xyz.shape[0] == 0:
        return None
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return None
    rng = np.random.default_rng(seed)
    per_sample: List[Dict] = []
    for index in np.unique(sample_ids):
        others = xyz[sample_ids != index]
        own = xyz[sample_ids == index]
        if others.shape[0] == 0 or own.shape[0] == 0:
            continue  # 只有一个样本：没有"重叠"可言
        picks = own if own.shape[0] <= limit else own[rng.choice(own.shape[0], limit, replace=False)]
        tree = cKDTree(others)
        distances, _ = tree.query(picks, k=1)
        per_sample.append({"sample": int(index),
                           "median_mm": round(float(np.median(distances)) * 1000.0, 3),
                           "p90_mm": round(float(np.percentile(distances, 90)) * 1000.0, 3)})
    if not per_sample:
        return None
    median = float(np.median([item["median_mm"] for item in per_sample]))
    return {"median_mm": round(median, 3), "per_sample": per_sample}


# ====================================================================== 存盘
def save_npz(path, xyz: np.ndarray, rgb: Optional[np.ndarray] = None,
             sample_ids: Optional[np.ndarray] = None) -> Path:
    """点云落盘（``.npz``：xyz float32 米 + rgb uint8）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"xyz": np.asarray(xyz, dtype=np.float32).reshape(-1, 3)}
    if rgb is not None:
        payload["rgb"] = np.asarray(rgb, dtype=np.uint8).reshape(-1, 3)
    if sample_ids is not None:
        payload["sample_ids"] = np.asarray(sample_ids, dtype=np.int32).reshape(-1)
    tmp = path.with_name(path.name + ".tmp.npz")  # np.savez 会自己补 .npz
    np.savez(tmp, **payload)
    tmp.replace(path)
    return path


def load_npz(path) -> Dict:
    """读回 ``save_npz`` 写的点云（键：xyz / rgb / sample_ids）。"""
    path = Path(path)
    if not path.exists():
        raise CloudError(f"点云文件不存在：{path}")
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def save_ply(path, xyz: np.ndarray, rgb: Optional[np.ndarray] = None, *,
             comment: str = "d405_handeye stitch cloud (robot base frame, meters)") -> Path:
    """写 binary little-endian PLY（给 MeshLab / CloudCompare 看）。

    :param comment: 头部注释行 —— **只能 ASCII**（PLY 头部没有编码声明，写中文会让部分阅读器
        直接罢工；非 ASCII 会在编码时报错）。拼接结果用默认值（基座系），
        样本副本传 ``rgb_optical`` 口径的说明。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    colors = (np.full((xyz.shape[0], 3), 200, dtype=np.uint8) if rgb is None
              else np.asarray(rgb, dtype=np.uint8).reshape(-1, 3))
    if colors.shape[0] != xyz.shape[0]:
        colors = np.full((xyz.shape[0], 3), 200, dtype=np.uint8)

    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                      ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    records = np.empty(xyz.shape[0], dtype=dtype)
    records["x"], records["y"], records["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    records["red"], records["green"], records["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]

    header = ("ply\n"
              "format binary_little_endian 1.0\n"
              f"comment {comment}\n"
              f"element vertex {xyz.shape[0]}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              "end_header\n")
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        handle.write(header.encode("ascii"))
        handle.write(records.tobytes())
    tmp.replace(path)
    return path


def read_ply_vertex_count(path) -> int:
    """读 PLY 头部里的顶点数（自检用：确认文件能被解析回来）。"""
    with open(Path(path), "rb") as handle:
        for _ in range(64):
            line = handle.readline().decode("ascii", errors="replace").strip()
            if line.startswith("element vertex"):
                return int(line.split()[-1])
            if line == "end_header" or not line:
                break
    return -1


# ====================================================================== SDK 对账
def spot_check_sdk(depth_source, depth_intrinsics: Dict, depth_scale_m: Optional[float],
                   extrinsics: Optional[Dict], *, spot: int = 20,
                   depth_range_m: Optional[Sequence[float]] = None, seed: int = 0
                   ) -> Optional[Dict]:
    """拿 SDK 单点函数抽查我们自己的反投影 + 外参链（真机上的"对账"）。

    做法：随机挑若干**有效**深度像素，分别用
    ``rs2_deproject_pixel_to_point`` + ``rs2_transform_point_to_point``（SDK）
    与 ``depth_points`` + 外参矩阵（我们）算彩色系点，比差。

    :returns: ``{count, median_mm, max_mm}``；没装 pyrealsense2 / 缺内参外参时返回 ``None``
    """
    try:
        import pyrealsense2 as rs
    except ImportError:
        return None
    matrix = depth_to_color_matrix(extrinsics)
    depth_restored = rs_intrinsics(depth_intrinsics)
    depth = read_depth(depth_source)
    if matrix is None or depth_restored is None or depth is None:
        return None

    scale = float(depth_scale_m or DEFAULT_DEPTH_SCALE_M)
    low, high = (float(depth_range_m[0]), float(depth_range_m[1])) \
        if depth_range_m else (0.0, float("inf"))
    rows, columns = np.nonzero(depth > 0)
    if rows.size == 0:
        return None
    depths = depth[rows, columns].astype(np.float64) * scale
    inside = (depths >= low) & (depths <= high)
    rows, columns, depths = rows[inside], columns[inside], depths[inside]
    if rows.size == 0:
        return None
    rng = np.random.default_rng(seed)
    picks = rng.choice(rows.size, size=min(int(spot), rows.size), replace=False)

    extrinsic = rs.extrinsics()
    extrinsic.rotation = rotation_to_device(matrix[:3, :3])  # 设备约定：列主序
    extrinsic.translation = matrix[:3, 3].tolist()

    fx, fy = float(depth_intrinsics["fx"]), float(depth_intrinsics["fy"])
    ppx, ppy = float(depth_intrinsics["ppx"]), float(depth_intrinsics["ppy"])
    errors = []
    for pick in picks:
        u, v, z = float(columns[pick]), float(rows[pick]), float(depths[pick])
        sdk_depth = np.asarray(rs.rs2_deproject_pixel_to_point(depth_restored, [u, v], z),
                               dtype=np.float64)
        sdk_color = np.asarray(rs.rs2_transform_point_to_point(extrinsic, sdk_depth),
                               dtype=np.float64)
        ours_depth = np.array([(u - ppx) / fx * z, (v - ppy) / fy * z, z])
        ours_color = matrix[:3, :3] @ ours_depth + matrix[:3, 3]
        errors.append(float(np.linalg.norm(sdk_color - ours_color)))
    if not errors:
        return None
    errors = np.asarray(errors) * 1000.0  # mm
    return {"count": int(errors.size),
            "median_mm": round(float(np.median(errors)), 4),
            "max_mm": round(float(errors.max()), 4)}
