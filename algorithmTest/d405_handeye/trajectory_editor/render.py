# -*- coding: utf-8 -*-
"""点云软件渲染核（Qt-free）：轨道相机 → 视图矩阵 → 透视投影 → 深度排序点绘制。

**为什么自写**（2026-09-23 决定）：本机环境里没有 open3d / pyqtgraph / matplotlib /
PyOpenGL（site-packages 逐个查过），而 3D 显示框真正需要的只有「点 + 遮挡 + 颜色」。
用 numpy 直接在内存缓冲上画：零新依赖、无界面环境也能干跑、还能被 ``tools/selftest_stitch.py``
把数学锁死（这个工程吃过「纯函数不干跑」的亏）。

约定（与工程其它模块一致）：

* 点坐标一律**米**；世界系 = 机械臂**基座系**（右手，**Z 朝上**）；
* 变换用列向量右乘：``p_cam = R @ p_world + t``；
* 相机轴沿用 OpenCV 光学系：**x 右、y 下、z 前**（与 D405 点云同款）；
* 屏幕像素 u 向右、v 向下：``u = w/2 + f·x/z``、``v = h/2 + f·y/z``，
  ``f = 0.5·min(w, h)/tan(fov/2)``（方形像素，短边定视场，窗口拉宽不会变形）。

遮挡用**画家算法**：可见点先按深度**从远到近**排序，再依次写进缓冲 —— 后写的近点
天然盖住先写的远点（同一像素被重复写时 numpy 取最后一次赋值）。比维护 z-buffer
简单，几十万点量级的速度也够（一次 argsort + 一次花式赋值）。
"""

from __future__ import annotations

import colorsys
import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

#: 世界系「上」方向（基座系 +Z）——轨道相机的 up 用它，俯仰角才不会翻
WORLD_UP = np.array([0.0, 0.0, 1.0], dtype=np.float64)

#: 左键拖动：一个像素转多少度
ORBIT_DEG_PER_PX = 0.35
#: 滚轮：每一档把距离乘/除的系数
ZOOM_PER_STEP = 1.12
#: 俯仰限位（±90° 会让「上方向」退化，留 1° 余量）
PITCH_LIMIT_DEG = 89.0
#: 近平面（米）：比它近的点不画（顺带避免 z≈0 的除零）
NEAR_PLANE = 1e-3
#: 默认背景色（与 ImageView 的画布同色系）
BACKGROUND = (30, 34, 40)
#: 基座系三轴配色（X 红 / Y 绿 / Z 蓝）
AXIS_COLORS = {"X": (232, 92, 92), "Y": (122, 212, 128), "Z": (110, 162, 240)}
#: 网格线颜色
GRID_COLOR = (66, 74, 86)
#: 高度着色的锚点 ``(0~1 归一化高度, RGB)``：蓝 → 青 → 绿 → 黄 → 红
HEIGHT_ANCHORS = (
    (0.00, (70, 96, 205)),
    (0.25, (58, 190, 220)),
    (0.50, (96, 214, 124)),
    (0.75, (240, 206, 84)),
    (1.00, (232, 92, 70)),
)


def _normalize(vector: np.ndarray) -> np.ndarray:
    """单位化；长度近 0 时返回全 0（调用方自己兜底）。"""
    vector = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-12:
        return np.zeros(3, dtype=np.float64)
    return vector / norm


def focal_px(view_size: Tuple[int, int], fov_deg: float) -> float:
    """由竖直视场角算焦距（像素）：短边定视场，长边自然更宽。"""
    width, height = int(view_size[0]), int(view_size[1])
    return 0.5 * max(1, min(width, height)) / math.tan(math.radians(float(fov_deg)) / 2.0)


# ====================================================================== 相机
@dataclass
class OrbitCamera:
    """绕 ``target`` 转的轨道相机（球坐标 + 透视投影）。

    :param target: 看向的点（世界系，米）
    :param distance: 相机到 ``target`` 的距离（米）
    :param yaw_deg: 绕世界 +Z 的方位角（°）
    :param pitch_deg: 仰角（°，限制在 ±89，避免 up 退化）
    :param fov_deg: 竖直视场角（°）
    """

    target: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    distance: float = 1.0
    yaw_deg: float = 45.0
    pitch_deg: float = 25.0
    fov_deg: float = 45.0

    def __post_init__(self) -> None:
        self.target = np.asarray(self.target, dtype=np.float64).reshape(3).copy()
        self.distance = max(float(self.distance), 1e-4)
        self.pitch_deg = float(np.clip(self.pitch_deg, -PITCH_LIMIT_DEG, PITCH_LIMIT_DEG))

    # ------------------------------------------------------------ 几何
    def copy(self) -> "OrbitCamera":
        return OrbitCamera(self.target.copy(), self.distance, self.yaw_deg,
                           self.pitch_deg, self.fov_deg)

    def direction(self) -> np.ndarray:
        """``target → 相机`` 的单位方向（相机在球面上的方位）。"""
        yaw = math.radians(self.yaw_deg)
        pitch = math.radians(self.pitch_deg)
        return np.array([math.cos(pitch) * math.cos(yaw),
                         math.cos(pitch) * math.sin(yaw),
                         math.sin(pitch)], dtype=np.float64)

    def eye(self) -> np.ndarray:
        """相机在世界系里的位置。"""
        return self.target + self.direction() * self.distance

    def view(self) -> np.ndarray:
        """4×4 ``world → camera``（OpenCV 轴：x 右、y 下、z 前）。"""
        eye = self.eye()
        forward = _normalize(self.target - eye)
        right = _normalize(np.cross(forward, WORLD_UP))
        if float(np.linalg.norm(right)) < 1e-9:  # 直视天顶：随便挑一个正交方向
            right = _normalize(np.cross(forward, np.array([0.0, 1.0, 0.0])))
        down = np.cross(forward, right)
        rotation = np.stack([right, down, forward], axis=0)
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = rotation
        matrix[:3, 3] = -rotation @ eye
        return matrix

    # ------------------------------------------------------------ 交互
    def orbit(self, dx_px: float, dy_px: float) -> None:
        """按屏幕位移旋转（左键拖动）。"""
        self.yaw_deg = (self.yaw_deg - float(dx_px) * ORBIT_DEG_PER_PX) % 360.0
        self.pitch_deg = float(np.clip(self.pitch_deg + float(dy_px) * ORBIT_DEG_PER_PX,
                                       -PITCH_LIMIT_DEG, PITCH_LIMIT_DEG))

    def zoom(self, steps: float) -> None:
        """按滚轮档数缩放（正数 = 拉近）。"""
        self.distance = float(np.clip(self.distance * (ZOOM_PER_STEP ** (-float(steps))),
                                      1e-3, 1e4))

    def pan(self, dx_px: float, dy_px: float, view_size: Tuple[int, int]) -> None:
        """平移 ``target``（右键拖动）：比例按当前距离/视场算，拖起来才「跟手」。"""
        span = 2.0 * self.distance * math.tan(math.radians(self.fov_deg) / 2.0)
        scale = span / max(1.0, float(min(int(view_size[0]), int(view_size[1]))))
        view = self.view()
        right = view[:3, 0]
        down = view[:3, 1]
        self.target = self.target - right * float(dx_px) * scale - down * float(dy_px) * scale


def fit_camera(points: np.ndarray, *, fov_deg: float = 45.0, margin: float = 1.15,
               percentiles: Sequence[float] = (1.0, 99.0)) -> OrbitCamera:
    """让相机刚好框住这团点（用分位数而不是 min/max，免得被野点带跑）。"""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if points.shape[0] == 0:
        return OrbitCamera(fov_deg=fov_deg)
    lo, hi = np.percentile(points, list(percentiles), axis=0)
    center = 0.5 * (lo + hi)
    radius = 0.5 * float(np.linalg.norm(hi - lo)) + 1e-6
    distance = radius / math.tan(math.radians(fov_deg) / 2.0) * float(margin)
    return OrbitCamera(target=center, distance=max(distance, 1e-3), fov_deg=fov_deg)


# ====================================================================== 投影
def project_points(points: np.ndarray, camera: OrbitCamera,
                   view_size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """世界系点 → 屏幕像素。

    :returns: ``(uv(N,2) 浮点像素, depth(N) 相机系 z, valid(N) 布尔)``
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if points.shape[0] == 0:
        empty = np.zeros(0, dtype=np.float64)
        return np.zeros((0, 2), dtype=np.float64), empty, np.zeros(0, dtype=bool)

    view = camera.view()
    camera_points = points @ view[:3, :3].T + view[:3, 3]
    depth = camera_points[:, 2]
    valid = depth > NEAR_PLANE

    focal = focal_px(view_size, camera.fov_deg)
    width, height = int(view_size[0]), int(view_size[1])
    safe_depth = np.where(valid, depth, 1.0)
    u = width * 0.5 + focal * camera_points[:, 0] / safe_depth
    v = height * 0.5 + focal * camera_points[:, 1] / safe_depth
    return np.stack([u, v], axis=1), depth, valid


def display_indices(count: int, limit: int) -> np.ndarray:
    """等间距抽稀用的下标（确定性、不抖动：同一批点每帧抽到的是同一批）。"""
    count = int(count)
    if count <= 0:
        return np.zeros(0, dtype=np.int64)
    limit = int(limit)
    if limit <= 0 or limit >= count:
        return np.arange(count, dtype=np.int64)
    return np.linspace(0, count - 1, limit).round().astype(np.int64)


def render_points(points: np.ndarray, colors: np.ndarray, camera: OrbitCamera,
                  view_size: Tuple[int, int], *, point_size: int = 1,
                  background: Tuple[int, int, int] = BACKGROUND) -> np.ndarray:
    """把点云画进内存缓冲，返回 ``(H, W, 3) uint8``（屏幕坐标 u→列、v→行）。

    :param colors: ``(N, 3) uint8``；``None`` 时统一用浅灰
    :param point_size: 点直径（像素，1~4）；1 最快
    """
    width, height = max(1, int(view_size[0])), max(1, int(view_size[1]))
    buffer = np.empty((height, width, 3), dtype=np.uint8)
    buffer[:, :] = np.asarray(background, dtype=np.uint8)

    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if points.shape[0] == 0:
        return buffer

    if colors is None:
        palette = np.full((points.shape[0], 3), 210, dtype=np.uint8)
    else:
        palette = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
        if palette.shape[0] != points.shape[0]:
            palette = np.full((points.shape[0], 3), 210, dtype=np.uint8)

    uv, depth, valid = project_points(points, camera, (width, height))
    if not valid.any():
        return buffer

    size = int(max(1, min(4, point_size)))
    half = size // 2
    offset = np.arange(-half, -half + size)
    margin = half

    columns = np.round(uv[:, 0]).astype(np.int64)
    rows = np.round(uv[:, 1]).astype(np.int64)
    inside = (valid
              & (columns >= -margin) & (columns < width + margin)
              & (rows >= -margin) & (rows < height + margin))
    if not inside.any():
        return buffer

    order = np.argsort(-depth[inside], kind="stable")  # 远 → 近
    columns = columns[inside][order]
    rows = rows[inside][order]
    palette = palette[inside][order]

    for dy in offset:
        for dx in offset:
            xs = columns + int(dx)
            ys = rows + int(dy)
            keep = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
            # 同一像素被多次写时取最后一次赋值 = 最近的点（画家算法）
            buffer[ys[keep], xs[keep]] = palette[keep]
    return buffer


# ====================================================================== 上色
def sample_palette(count: int) -> np.ndarray:
    """给「按样本着色」生成一组区分度高、看着舒服的颜色（黄金比撒点取色相）。"""
    count = max(1, int(count))
    colors = np.zeros((count, 3), dtype=np.uint8)
    for index in range(count):
        hue = (index * 0.618033988749895) % 1.0
        red, green, blue = colorsys.hsv_to_rgb(hue, 0.62, 0.98)
        colors[index] = (int(red * 255), int(green * 255), int(blue * 255))
    return colors


def height_colors(values: np.ndarray, vmin: Optional[float] = None,
                  vmax: Optional[float] = None) -> np.ndarray:
    """按数值（通常是 Z）上色，返回 ``(N, 3) uint8``；分段线性插值。"""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    low = float(np.min(values)) if vmin is None else float(vmin)
    high = float(np.max(values)) if vmax is None else float(vmax)
    if high - low < 1e-9:
        high = low + 1e-9
    ratio = np.clip((values - low) / (high - low), 0.0, 1.0)

    anchors = np.array([anchor[0] for anchor in HEIGHT_ANCHORS], dtype=np.float64)
    channels = [np.interp(ratio, anchors,
                          [anchor[1][channel] for anchor in HEIGHT_ANCHORS])
                for channel in range(3)]
    return np.stack(channels, axis=1).round().astype(np.uint8)


def bounds_of(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """包围盒 ``(min(3), max(3))``；空点云返回全 0。"""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if points.shape[0] == 0:
        zero = np.zeros(3, dtype=np.float64)
        return zero, zero.copy()
    return points.min(axis=0), points.max(axis=0)


# ====================================================================== 辅助线
def nice_step(span: float, target_lines: int = 10) -> float:
    """把跨度切成「整」刻度（1/2/5 × 10^n），网格线用。"""
    span = abs(float(span))
    target_lines = max(1, int(target_lines))
    if span < 1e-9:
        return 0.1
    raw = span / target_lines
    power = 10.0 ** math.floor(math.log10(raw))
    for factor in (1.0, 2.0, 5.0, 10.0):
        if raw <= factor * power:
            return factor * power
    return 10.0 * power


def grid_segments(lo: np.ndarray, hi: np.ndarray, *, z: Optional[float] = None,
                  target_lines: int = 10) -> List[Tuple[np.ndarray, np.ndarray]]:
    """``z = const`` 平面上的方网格线段（世界系），给界面画「地面」参考。"""
    lo = np.asarray(lo, dtype=np.float64).reshape(3)
    hi = np.asarray(hi, dtype=np.float64).reshape(3)
    level = float(lo[2] if z is None else z)
    step = nice_step(max(float(hi[0] - lo[0]), float(hi[1] - lo[1])), target_lines)
    if step <= 0:
        return []

    segments: List[Tuple[np.ndarray, np.ndarray]] = []
    x_start = math.floor(lo[0] / step) * step
    y_start = math.floor(lo[1] / step) * step
    for index in range(target_lines * 2 + 2):  # 结束条件由覆盖范围决定
        x = x_start + index * step
        y = y_start + index * step
        if x > hi[0] and y > hi[1]:
            break
        if x <= hi[0]:
            segments.append((np.array([x, lo[1], level]), np.array([x, hi[1], level])))
        if y <= hi[1]:
            segments.append((np.array([lo[0], y, level]), np.array([hi[0], y, level])))
    return segments


def axis_segments(origin: np.ndarray, length: float
                  ) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """基座系三轴线段（X 红 / Y 绿 / Z 蓝），给界面画坐标三叉。"""
    origin = np.asarray(origin, dtype=np.float64).reshape(3)
    length = float(length)
    result = []
    for name, direction in (("X", np.array([1.0, 0.0, 0.0])),
                            ("Y", np.array([0.0, 1.0, 0.0])),
                            ("Z", np.array([0.0, 0.0, 1.0]))):
        result.append((name, origin.copy(), origin + direction * length))
    return result
