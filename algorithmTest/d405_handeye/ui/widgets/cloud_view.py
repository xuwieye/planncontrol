# -*- coding: utf-8 -*-
"""点云 3D 视图控件（纯展示 + 交互；数学全在 ``utils/cloud_render.py``）。

为什么要自己写一个：本机环境没有 open3d / pyqtgraph / matplotlib / PyOpenGL
（2026-09-23 逐个查过 site-packages），而这一页真正需要的只有「点 + 遮挡 + 颜色 +
拖动/缩放」。渲染核刻意放在 ``utils/``（Qt-free，可干跑、可 selftest），本控件只负责：

* 把点云/颜色/样本号装进来（``set_cloud``）；
* 鼠标交互：左键拖 = 旋转，滚轮 = 缩放，右键/中键拖 = 平移，双击 = 适应视图，R/F 键；
* 把渲染缓冲包成 ``QImage`` 画出来，再叠坐标三叉、地面网格、图例与统计文字；
* **裁剪盒（ROI）**：基座系轴对齐的盒子，只决定"显示哪些点"（原始点云一个字节都不改）。
  编辑模式下拖 6 个面收放、拖盒心平移；盒与"拼哪几个样本"完全解耦（换勾选重拼盒不变），
  也不落盘、不跨重启记忆。

**坐标约定**：世界系 = 机械臂基座系（Z 朝上，米）—— 拼接结果就活在这个系里；
点云数据本身在任何系下都能显示（采集后单帧显示时也是先乘到位姿再进来，便于对比）。
裁剪盒只在**基座系**点云上生效（``set_cloud(frame="camera")`` 时明确不套用）。
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
from PyQt5.QtCore import QPoint, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygon
from PyQt5.QtWidgets import QSizePolicy, QWidget

from calib import cloud
from utils import cloud_render
from utils.cloud_render import OrbitCamera

#: 显示模式：``(命令参数, 界面文字, tooltip)``
COLOR_MODES = (
    ("sample", "按样本着色", "每个采集点位一种颜色 —— 看拼接重合/错位最直观"),
    ("height", "按高度着色", "按基座系 Z 值渐变 —— 看平面度/台阶最直观"),
    ("rgb", "按原色（彩色）", "用彩色图取色（观感用；几何仍按 RGB 光轴系算）"),
)

#: 左上角图例最多列几个样本
LEGEND_MAX = 8

#: 空槽提示文字颜色 / 统计文字颜色
_TEXT_SUBTLE = QColor("#8b929c")
_TEXT_NORMAL = QColor("#c8cdd6")


def _point_in_quad(x: float, y: float, quad: np.ndarray) -> bool:
    """凸四边形内点判定（叉积同号）；``quad`` 是 4 个屏幕坐标。"""
    sign = 0
    for index in range(4):
        ax, ay = float(quad[index][0]), float(quad[index][1])
        bx, by = float(quad[(index + 1) % 4][0]), float(quad[(index + 1) % 4][1])
        cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
        if abs(cross) < 1e-9:
            continue
        current = 1 if cross > 0 else -1
        if sign == 0:
            sign = current
        elif sign != current:
            return False
    return True


class CloudView(QWidget):
    """点云显示框（自己实现的软件渲染，不依赖任何 3D 库）。"""

    #: 裁剪盒变了：``(low(3) 米, high(3) 米)``；清除时两个都是 ``None``
    box_changed = pyqtSignal(object, object)
    #: 进/出“编辑裁剪盒”模式
    edit_mode_changed = pyqtSignal(bool)
    #: 点选模式下左键命中的三维点（⑤页在基准云上编辑轨迹用）
    point_picked = pyqtSignal(object)

    #: 盒线框颜色 / 悬停高亮 / 编辑提示文字
    BOX_COLOR = (255, 214, 102)
    BOX_HINT_COLOR = (214, 190, 120)
    #: 盒心手柄的命中半径（像素）
    HANDLE_RADIUS_PX = 9
    #: 盒的最小边长（米）—— 拖面时不给收成零厚度
    MIN_BOX_M = 5e-4
    #: 8 个角按 x/y/z 三个 bit 编号（1 = 取 high），12 条棱
    BOX_EDGES = ((0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3),
                 (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7))
    #: 6 个面：``(名字, 轴, 取 high?, 四个角的环形顺序)``
    BOX_FACES = (
        ("x-", 0, False, (0, 2, 6, 4)),
        ("x+", 0, True, (1, 3, 7, 5)),
        ("y-", 1, False, (0, 1, 5, 4)),
        ("y+", 1, True, (2, 3, 7, 6)),
        ("z-", 2, False, (0, 1, 3, 2)),
        ("z+", 2, True, (4, 5, 7, 6)),
    )

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        self.setMinimumHeight(320)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAutoFillBackground(False)
        self.setMouseTracking(True)      # 没按键也要收 mouseMove（悬停高亮用）

        #: 点云本体（米）与逐点属性
        self._points = np.zeros((0, 3), dtype=np.float64)
        self._colors: Optional[np.ndarray] = None          # (N,3) uint8，相机原色
        self._sample_ids = np.zeros(0, dtype=np.int32)     # 每个点属于哪个采集样本
        self._palette = cloud_render.sample_palette(1)

        self._mode = "sample"
        self._camera = OrbitCamera()
        self._max_points = 400_000
        self._point_size = 1
        self._show_grid = True
        self._show_axes = True
        self._empty_text = "还没有点云 —— 采集几个点位，或点「演示数据」看看效果"
        self._note = ""
        self._drag: Optional[Tuple[QPoint, Qt.MouseButton]] = None

        #: 叠加折线 / 位姿坐标架（不改点云本体；⑤页轨迹预览用）
        self._paths: list = []
        self._path_colors: list[Tuple[int, int, int]] = []
        self._path_show_endpoints = False
        self._frames = np.zeros((0, 4, 4), dtype=np.float64)
        self._frame_axis_m = 0.03
        #: 点选轨迹模式：左键命中当前显示点并发 ``point_picked``，不旋转视角
        self._pick_enabled = False
        self._pick_radius_px = 12.0

        #: 裁剪盒（ROI）：``(low(3), high(3))`` 米、基座系轴对齐；``None`` = 不过滤。
        #: 只作用于**显示**：点云本体/落盘文件/导出 PLY 全都不动，随「清除」还原。
        self._box: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._box_edit = False
        self._hover: Optional[str] = None            # 悬停的面名 / "center" / None
        self._box_drag: Optional[dict] = None        # 拖动上下文（拖面 or 拖盒心）
        self._mask_cache: Optional[Tuple[int, int, np.ndarray]] = None
        self._cloud_version = 0
        self._box_version = 0
        #: 当前点云所在的坐标系：``"base"``（基座系，盒生效）/ ``"camera"``（彩色光轴系）
        self._frame = "base"

    # ============================================================ 数据
    def set_cloud(self, points, colors=None, sample_ids=None, *,
                  fit: bool = True, note: str = "", frame: str = "base") -> None:
        """装一批点。

        :param points: ``(N, 3)`` 米
        :param colors: ``(N, 3) uint8`` 原色（没有就只在「按样本/按高度」下好看）
        :param sample_ids: ``(N,)`` 每个点属于第几个采集样本（从 0 开始）
        :param fit: 是否顺便把视角调到刚好框住它
        :param note: 显示在统计行末尾的备注（例如「演示数据」）
        :param frame: 这批点所在的坐标系 —— ``"base"`` 才套用裁剪盒；
            彩色光轴系的单帧（没选到标定结果时）传 ``"camera"``
        """
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        self._points = points
        self._frame = str(frame or "base")
        self._cloud_version += 1
        self._mask_cache = None

        if colors is None:
            self._colors = None
        else:
            colors = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
            self._colors = colors if colors.shape[0] == points.shape[0] else None

        if sample_ids is None:
            self._sample_ids = np.zeros(points.shape[0], dtype=np.int32)
        else:
            ids = np.asarray(sample_ids, dtype=np.int32).reshape(-1)
            self._sample_ids = ids if ids.shape[0] == points.shape[0] \
                else np.zeros(points.shape[0], dtype=np.int32)
        self._palette = cloud_render.sample_palette(self.sample_count() or 1)

        self._note = str(note)
        if fit:
            if points.shape[0]:
                self.reset_view()
            else:
                self._camera = OrbitCamera()
        self.update()

    def clear(self) -> None:
        """清空点云（保留视角设置）。"""
        self.set_cloud(np.zeros((0, 3), dtype=np.float64), None, None, fit=False)

    def set_paths(self, paths, *, colors=None, show_endpoints: bool = False) -> None:
        """叠加一组折线；每项 ``(N,3)``，坐标系必须与当前点云一致。

        ``colors`` 可按段指定 RGB；``show_endpoints`` 会给每段标出 S/E，
        便于检查最终执行轨迹的方向和分段边界。
        """
        self._paths = [np.asarray(item, dtype=np.float64).reshape(-1, 3).copy()
                       for item in (paths or []) if np.asarray(item).size]
        self._path_colors = []
        if colors is not None:
            for color in colors:
                values = np.asarray(color, dtype=np.int32).reshape(-1)
                if values.size >= 3:
                    self._path_colors.append(tuple(
                        int(np.clip(value, 0, 255)) for value in values[:3]))
        self._path_show_endpoints = bool(show_endpoints)
        self.update()

    def clear_paths(self) -> None:
        self._paths = []
        self._path_colors = []
        self._path_show_endpoints = False
        self.update()

    def set_frames(self, matrices, *, axis_m: float = 0.03, stride: int = 1) -> None:
        """叠加若干 4×4 位姿坐标架；``stride`` 用于稀疏显示长轨迹。"""
        values = np.asarray(matrices if matrices is not None else [], dtype=np.float64)
        if values.size == 0:
            self._frames = np.zeros((0, 4, 4), dtype=np.float64)
        else:
            values = values.reshape(-1, 4, 4)
            self._frames = values[::max(1, int(stride))].copy()
        self._frame_axis_m = max(1e-4, float(axis_m))
        self.update()

    def set_pick_enabled(self, enabled: bool) -> None:
        """开关三维点选；开启后左键用于选点，右键仍可平移、滚轮仍可缩放。"""
        self._pick_enabled = bool(enabled)
        self.setCursor(Qt.CrossCursor if self._pick_enabled else Qt.ArrowCursor)
        self.update()

    def pick_enabled(self) -> bool:
        return bool(self._pick_enabled)

    def has_cloud(self) -> bool:
        return self._points.shape[0] > 0

    def point_count(self) -> int:
        return int(self._points.shape[0])

    def sample_count(self) -> int:
        """点云里出现过几个样本（没有样本号时返回 0）。"""
        if self._sample_ids.size == 0:
            return 0
        return int(self._sample_ids.max()) + 1

    # ============================================================ 显示设置
    def set_color_mode(self, mode: str) -> None:
        self._mode = str(mode)
        self.update()

    def color_mode(self) -> str:
        return self._mode

    def set_max_points(self, limit: int) -> None:
        """渲染点数上限（超了等间距抽稀，保证拖动跟手）。"""
        self._max_points = max(1000, int(limit))
        self.update()

    def set_point_size(self, size: int) -> None:
        self._point_size = int(max(1, min(4, size)))
        self.update()

    def set_show_grid(self, show: bool) -> None:
        self._show_grid = bool(show)
        self.update()

    def set_show_axes(self, show: bool) -> None:
        self._show_axes = bool(show)
        self.update()

    def set_empty_text(self, text: str) -> None:
        self._empty_text = str(text)
        self.update()

    def set_note(self, text: str) -> None:
        self._note = str(text)
        self.update()

    # ============================================================ 裁剪盒（只影响显示）
    def box(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """当前裁剪盒 ``(low(3), high(3))``（米，基座系）；``None`` = 不过滤。"""
        return self._box

    def box_active(self) -> bool:
        """裁剪盒此刻是否真的在起作用（彩色光轴系视图下不起作用）。"""
        return self._box is not None and self._frame == "base" and self.has_cloud()

    def edit_mode(self) -> bool:
        """是不是正在编辑裁剪盒（此时左键优先拖盒）。"""
        return self._box_edit

    def set_box(self, low, high) -> None:
        """设定裁剪盒（米，基座系轴对齐）；两端顺序随便给，内部会排序。"""
        low = np.asarray(low, dtype=np.float64).reshape(3)
        high = np.asarray(high, dtype=np.float64).reshape(3)
        self._box = (np.minimum(low, high).copy(), np.maximum(low, high).copy())
        self._touch_box()

    def clear_box(self) -> None:
        """取消过滤：回到显示全部点（点云数据一个字节都没被改过）。"""
        if self._box is None and not self._box_edit:
            return
        self._box = None
        self._box_drag = None
        if self._box_edit:
            self._box_edit = False
            self.edit_mode_changed.emit(False)
        self._touch_box()

    def fill_box_from_cloud(self, shrink: float = 0.0) -> bool:
        """把盒设成当前点云的包围盒（默认就是包围盒本身）；没有点云返回 ``False``。

        默认不缩：点「用点云填充」时盒内应该正好是**全部点**（盒内 k/N 显成 100%），
        接下来往里拖面才是"切"。真想要余量再传 ``shrink``。
        """
        found = cloud.box_bounds_from_points(self._points, shrink=shrink)
        if found is None:
            return False
        self.set_box(*found)
        return True

    def set_edit_mode(self, editing: bool) -> bool:
        """开/关「编辑裁剪盒」：开着时拖面=收放、拖盒心=平移，空白处仍转视角。

        还没盒时会先自动「用点云填充」（否则用户进了编辑模式却无从下手）。

        :returns: 是否处于想要的状态（没有点云可框时返回 ``False``）
        """
        editing = bool(editing)
        if editing and self._box is None and not self.fill_box_from_cloud():
            return False
        if editing == self._box_edit:
            return True
        self._box_edit = editing
        self._hover = None
        self._box_drag = None
        self.unsetCursor()
        self.edit_mode_changed.emit(editing)
        self.update()
        return True

    def box_stats(self) -> Tuple[int, int]:
        """``(盒内点数, 总点数)``：面板标签用；不过滤/非基座系时两个数相等。"""
        total = self.point_count()
        mask = self._mask()
        return (total if mask is None else int(mask.sum())), total

    # ============================================================ 视角
    def fit_view(self) -> None:
        """缩放/居中到刚好框住**当前显示的点**（保持当前朝向）；盒不受影响。"""
        if not self.has_cloud():
            return
        fitted = cloud_render.fit_camera(self._visible_points(),
                                         fov_deg=self._camera.fov_deg)
        fitted.yaw_deg = self._camera.yaw_deg
        fitted.pitch_deg = self._camera.pitch_deg
        self._camera = fitted
        self.update()

    def reset_view(self) -> None:
        """回到默认朝向（斜 45°/25°）并框住**当前显示的点**；盒不受影响。"""
        if not self.has_cloud():
            self._camera = OrbitCamera()
            self.update()
            return
        self._camera = cloud_render.fit_camera(self._visible_points())
        self.update()

    def stats_text(self) -> str:
        """一行统计（点数 / 盒内 / 显示点数 / 包围盒），给卡片或外部标签复用。"""
        if not self.has_cloud():
            return "无点云"
        lo, hi = cloud_render.bounds_of(self._visible_points())
        size = (hi - lo) * 1000.0  # mm
        parts = [f"点数 {self.point_count():,}"]
        inside, total = self.box_stats()
        if self._box is not None:
            ratio = (100.0 * inside / total) if total else 0.0
            parts.append(f"盒内 {inside:,}（{ratio:.0f}%）")
        shown = int(self._view_indices().size)
        if shown < self.point_count():
            parts.append(f"显示 {shown:,}")
        parts.append(f"包围盒 {size[0]:.0f}×{size[1]:.0f}×{size[2]:.0f} mm")
        if self.sample_count() > 1:
            parts.append(f"样本 {self.sample_count()}")
        if self._note:
            parts.append(self._note)
        if self._box is not None and self._frame != "base":
            parts.append("裁剪盒不适用（当前为彩色光轴系）")
        return " · ".join(parts)

    # ============================================================ 内部：掩码
    def _visible_points(self) -> np.ndarray:
        """当前实际显示的点（套过裁剪盒）；不过滤/全滤光时退回全部点。

        退回全部点是刻意的：盒被拖到点云外面时，网格/适应视图还得以点云为准，
        否则界面会因为\"什么都没了\"而变得没法操作。
        """
        mask = self._mask()
        if mask is None:
            return self._points
        subset = self._points[mask]
        return subset if subset.shape[0] else self._points

    def _mask(self) -> Optional[np.ndarray]:
        """裁剪盒掩膜 ``(N,) bool``；不过滤 / 非基座系视图时返回 ``None``（= 全显示）。"""
        if self._box is None or not self.has_cloud() or self._frame != "base":
            return None
        cache = self._mask_cache
        if cache is not None and cache[0] == self._cloud_version \
                and cache[1] == self._box_version:
            return cache[2]
        mask = cloud.box_mask(self._points, self._box[0], self._box[1])
        self._mask_cache = (self._cloud_version, self._box_version, mask)
        return mask

    def _touch_box(self) -> None:
        """盒变了：掩码缓存作废 + 重画 + 通知外面（面板数字框 / 统计标签）。"""
        self._box_version += 1
        self._mask_cache = None
        self.update()
        low, high = self._box if self._box is not None else (None, None)
        self.box_changed.emit(None if low is None else low.copy(),
                              None if high is None else high.copy())

    def _view_indices(self) -> np.ndarray:
        """要画的点序号：**先按裁剪盒过滤、再按渲染上限抽稀**（顺序不能反）。"""
        mask = self._mask()
        if mask is None:
            return cloud_render.display_indices(self.point_count(), self._max_points)
        keep = np.flatnonzero(mask)
        if keep.size == 0:
            return keep
        step = max(1, int(np.ceil(keep.size / float(max(1, self._max_points)))))
        return keep[::step]

    # ============================================================ 内部：盒的几何与拾取
    def _box_corners(self) -> np.ndarray:
        """8 个角（按 x/y/z 三个 bit 编号，1 = 取 high）。"""
        low, high = self._box
        return np.array([[high[0] if index & 1 else low[0],
                          high[1] if index & 2 else low[1],
                          high[2] if index & 4 else low[2]] for index in range(8)],
                        dtype=np.float64)

    def _box_center(self) -> np.ndarray:
        return 0.5 * (self._box[0] + self._box[1])

    def _face_center(self, axis: int, side: bool) -> np.ndarray:
        center = self._box_center()
        center[axis] = self._box[1 if side else 0][axis]
        return center

    def _project_many(self, points: np.ndarray):
        return cloud_render.project_points(points, self._camera,
                                           (max(1, self.width()), max(1, self.height())))

    def _hit_box(self, pos: QPoint) -> Optional[str]:
        """鼠标命中的东西：面名（``x-``…）、``"center"``（盒心手柄）或 ``None``。"""
        if self._box is None:
            return None
        corners = self._box_corners()
        uv, _depth, valid = self._project_many(corners)
        center_uv, _cdepth, center_valid = self._project_many(
            self._box_center().reshape(1, 3))
        if bool(center_valid[0]):
            dx = float(center_uv[0, 0]) - float(pos.x())
            dy = float(center_uv[0, 1]) - float(pos.y())
            if dx * dx + dy * dy <= float(self.HANDLE_RADIUS_PX) ** 2:
                return "center"

        eye = self._camera.eye()
        best: Optional[Tuple[float, str]] = None
        for name, axis, side, ring in self.BOX_FACES:
            if not all(bool(valid[index]) for index in ring):
                continue
            if not _point_in_quad(float(pos.x()), float(pos.y()),
                                  uv[list(ring)]):
                continue
            center = self._face_center(axis, side)
            normal = np.zeros(3, dtype=np.float64)
            normal[axis] = 1.0 if side else -1.0
            if float(np.dot(eye - center, normal)) <= 0.0:
                continue                       # 背对相机的面不拾取（否则会误拖到看不见的面）
            distance = float(np.linalg.norm(center - eye))
            if best is None or distance < best[0]:
                best = (distance, name)
        return None if best is None else best[1]

    def _begin_box_drag(self, kind: Optional[str], pos: QPoint) -> bool:
        """开始拖动（面名或 ``"center"``）；拖面时把轴方向在屏幕上线性化一次。"""
        if self._box is None or kind is None:
            return False
        low, high = self._box
        context: dict = {"kind": kind, "start": QPoint(pos),
                         "low": low.copy(), "high": high.copy()}
        if kind != "center":
            face = next((item for item in self.BOX_FACES if item[0] == kind), None)
            if face is None:
                return False
            _name, axis, side, _ring = face
            center = self._face_center(axis, side)
            normal = np.zeros(3, dtype=np.float64)
            normal[axis] = 1.0 if side else -1.0
            epsilon = 0.01                                    # 10mm 线性化步长
            uv, _depth, valid = self._project_many(
                np.stack([center, center + normal * epsilon]))
            if not (bool(valid[0]) and bool(valid[1])):
                return False
            context.update({"axis": axis, "side": side, "epsilon": epsilon,
                            "origin": uv[0], "direction": uv[1] - uv[0],
                            "depth": float(np.linalg.norm(center - self._camera.eye()))})
        else:
            context["depth"] = float(np.linalg.norm(self._box_center()
                                                    - self._camera.eye()))
        self._box_drag = context
        return True

    def _update_box_drag(self, pos: QPoint) -> bool:
        """拖动中：算出世界位移并改盒；返回是否真的改了（改了就已 ``_touch_box``）。"""
        context = self._box_drag
        if context is None or self._box is None:
            return False
        original_low, original_high = context["low"], context["high"]

        if context["kind"] == "center":
            delta = self._screen_to_world(pos - context["start"], context["depth"])
            self.set_box(original_low + delta, original_high + delta)
            return True

        direction = context["direction"]
        denominator = float(direction @ direction)
        if denominator < 1e-9:
            return False
        vector = np.array([pos.x() - context["origin"][0],
                           pos.y() - context["origin"][1]], dtype=np.float64)
        delta_m = context["epsilon"] * float(vector @ direction) / denominator

        axis, side = context["axis"], context["side"]
        low, high = original_low.copy(), original_high.copy()
        if side:
            high[axis] = max(original_high[axis] + delta_m,
                             original_low[axis] + self.MIN_BOX_M)
        else:
            low[axis] = min(original_low[axis] + delta_m,
                            original_high[axis] - self.MIN_BOX_M)
        self._box = (low, high)
        self._touch_box()
        return True

    def _screen_to_world(self, delta: QPoint, depth: float) -> np.ndarray:
        """屏幕位移 → 世界位移（在给定相机深度处；整盒平移用）。"""
        view = self._camera.view()
        right = view[0, :3]
        down = view[1, :3]
        focal = cloud_render.focal_px((self.width(), self.height()), self._camera.fov_deg)
        scale = float(depth) / max(focal, 1e-6)
        return right * (float(delta.x()) * scale) + down * (float(delta.y()) * scale)

    def _display_colors(self) -> np.ndarray:
        if not self.has_cloud():
            return np.zeros((0, 3), dtype=np.uint8)
        if self._mode == "rgb" and self._colors is not None:
            return self._colors
        if self._mode == "height":
            return cloud_render.height_colors(self._points[:, 2])
        if self._mode == "sample":
            return self._palette[self._sample_ids % self._palette.shape[0]]
        return np.full((self.point_count(), 3), 200, dtype=np.uint8)

    def _project(self, point: np.ndarray) -> Optional[Tuple[float, float]]:
        """世界点 → 屏幕像素；在相机背后或超远时返回 ``None``。"""
        uv, _depth, valid = cloud_render.project_points(
            point.reshape(1, 3), self._camera, (max(1, self.width()), max(1, self.height())))
        if not bool(valid[0]):
            return None
        return float(uv[0, 0]), float(uv[0, 1])

    def _draw_world_line(self, painter: QPainter, start: np.ndarray, end: np.ndarray,
                         color: QColor, width: int = 1) -> None:
        first = self._project(start)
        second = self._project(end)
        if first is None or second is None:
            return  # 有一端在相机背后：这半截就不画了（不引入裁剪数学）
        pen = QPen(color)
        pen.setWidth(int(width))
        painter.setPen(pen)
        painter.drawLine(QPoint(int(round(first[0])), int(round(first[1]))),
                         QPoint(int(round(second[0])), int(round(second[1]))))

    def _draw_grid(self, painter: QPainter) -> None:
        lo, hi = cloud_render.bounds_of(self._visible_points())
        color = QColor(*cloud_render.GRID_COLOR)
        for start, end in cloud_render.grid_segments(lo, hi, z=float(lo[2])):
            self._draw_world_line(painter, start, end, color, 1)

    def _draw_axes(self, painter: QPainter) -> None:
        lo, hi = cloud_render.bounds_of(self._visible_points())
        length = max(0.05, 0.18 * float(np.linalg.norm(hi - lo)))
        font = QFont()
        font.setPointSize(8)
        painter.setFont(font)
        for name, start, end in cloud_render.axis_segments(lo, length):
            color = QColor(*cloud_render.AXIS_COLORS[name])
            self._draw_world_line(painter, start, end, color, 2)
            tip = self._project(end)
            if tip is not None:
                painter.setPen(color)
                painter.drawText(QPoint(int(round(tip[0])) + 3, int(round(tip[1])) - 3), name)

    def _draw_box(self, painter: QPainter) -> None:
        """裁剪盒线框（悬停面高亮、盒心手柄、编辑提示）—— 画在点云之上。"""
        if self._box is None:
            return
        uv, _depth, valid = self._project_many(self._box_corners())

        if self._hover is not None and self._hover != "center":
            ring = next((item[3] for item in self.BOX_FACES if item[0] == self._hover), None)
            if ring is not None and all(bool(valid[index]) for index in ring):
                polygon = QPolygon([QPoint(int(round(uv[index][0])), int(round(uv[index][1])))
                                    for index in ring])
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(255, 214, 102, 70))
                painter.drawPolygon(polygon)
                painter.setBrush(Qt.NoBrush)

        pen = QPen(QColor(*self.BOX_COLOR))
        pen.setWidth(2 if self._box_edit else 1)
        painter.setPen(pen)
        for first, second in self.BOX_EDGES:
            if not (bool(valid[first]) and bool(valid[second])):
                continue
            painter.drawLine(QPoint(int(round(uv[first][0])), int(round(uv[first][1]))),
                             QPoint(int(round(uv[second][0])), int(round(uv[second][1]))))

        center_uv, _cdepth, center_valid = self._project_many(
            self._box_center().reshape(1, 3))
        if bool(center_valid[0]):
            center = QPoint(int(round(center_uv[0, 0])), int(round(center_uv[0, 1])))
            radius = 4 if self._hover == "center" else 3
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(*self.BOX_COLOR))
            painter.drawEllipse(center, radius, radius)
            painter.setBrush(Qt.NoBrush)

        if self._box_edit:
            font = QFont()
            font.setPointSize(8)
            painter.setFont(font)
            painter.setPen(QColor(*self.BOX_HINT_COLOR))
            painter.drawText(self.rect().adjusted(0, 26, 0, 0), Qt.AlignHCenter | Qt.AlignTop,
                             "裁剪盒编辑：拖面 = 收放 · 拖盒心 = 平移 · 空白处拖 = 转视角")

    def _draw_paths(self, painter: QPainter) -> None:
        """在点云上叠加轨迹折线与节点。"""
        if not self._paths:
            return
        colors = ((255, 92, 92), (255, 205, 80), (87, 211, 255),
                  (190, 120, 255), (120, 235, 150))
        for path_index, path in enumerate(self._paths):
            if len(path) == 0:
                continue
            rgb = (self._path_colors[path_index]
                   if path_index < len(self._path_colors)
                   else colors[path_index % len(colors)])
            color = QColor(*rgb)
            for first, second in zip(path[:-1], path[1:]):
                self._draw_world_line(painter, first, second, color, 3)
            painter.setPen(Qt.NoPen)
            painter.setBrush(color)
            for point in path:
                projected = self._project(point)
                if projected is not None:
                    painter.drawEllipse(QPoint(int(round(projected[0])), int(round(projected[1]))),
                                        3, 3)
            painter.setBrush(Qt.NoBrush)

            if self._path_show_endpoints:
                endpoints = (("S", path[0], QColor(80, 235, 130)),
                             ("E", path[-1], QColor(255, 120, 90)))
                font = QFont()
                font.setPointSize(8)
                font.setBold(True)
                painter.setFont(font)
                for prefix, point, marker_color in endpoints:
                    projected = self._project(point)
                    if projected is None:
                        continue
                    center = QPoint(int(round(projected[0])), int(round(projected[1])))
                    painter.setPen(QPen(QColor(25, 28, 34), 1))
                    painter.setBrush(marker_color)
                    painter.drawEllipse(center, 6, 6)
                    painter.setBrush(Qt.NoBrush)
                    painter.setPen(marker_color)
                    painter.drawText(center + QPoint(8, -7), f"{prefix}{path_index + 1}")

    def _draw_frames(self, painter: QPainter) -> None:
        """叠加轨迹位姿坐标架（X红/Y绿/Z蓝）。"""
        if self._frames.size == 0:
            return
        colors = (QColor(240, 80, 80), QColor(80, 220, 110), QColor(80, 140, 255))
        for matrix in self._frames:
            origin = matrix[:3, 3]
            for axis, color in enumerate(colors):
                tip = origin + matrix[:3, axis] * self._frame_axis_m
                self._draw_world_line(painter, origin, tip, color, 2)

    def _pick_point(self, pos: QPoint) -> Optional[np.ndarray]:
        """在当前显示点里找屏幕点击附近最近的一个点。"""
        if not self.has_cloud():
            return None
        indices = self._view_indices()
        if indices.size == 0:
            return None
        uv, depth, valid = self._project_many(self._points[indices])
        delta = uv - np.array([float(pos.x()), float(pos.y())], dtype=np.float64)
        distance2 = np.sum(delta * delta, axis=1)
        mask = valid & (distance2 <= self._pick_radius_px ** 2)
        if not np.any(mask):
            return None
        candidates = np.flatnonzero(mask)
        # 屏幕距离优先；距离几乎相同时选更靠前的点，避免点到背面。
        score = distance2[candidates] + np.maximum(depth[candidates], 0.0) * 1e-4
        picked = indices[candidates[int(np.argmin(score))]]
        return self._points[int(picked)].copy()

    def _draw_overlay(self, painter: QPainter) -> None:
        """图例 + 统计 + 模式说明（都是 QPainter 文字，不参与遮挡）。"""
        font = QFont()
        font.setPointSize(8)
        painter.setFont(font)

        # 左上：按样本着色时给个色块图例
        if self._mode == "sample" and self.sample_count() > 1:
            y = 10
            for index in range(min(LEGEND_MAX, self.sample_count())):
                color = QColor(*self._palette[index % self._palette.shape[0]].tolist())
                painter.fillRect(8, y, 10, 10, color)
                painter.setPen(_TEXT_NORMAL)
                painter.drawText(QPoint(22, y + 9), f"样本 {index + 1}")
                y += 14
            if self.sample_count() > LEGEND_MAX:
                painter.setPen(_TEXT_SUBTLE)
                painter.drawText(QPoint(22, y + 9), f"…共 {self.sample_count()} 个")

        # 右上：当前模式
        mode_label = next((label for key, label, _tip in COLOR_MODES if key == self._mode),
                          self._mode)
        painter.setPen(_TEXT_SUBTLE)
        painter.drawText(self.rect().adjusted(0, 8, -8, 0),
                         Qt.AlignRight | Qt.AlignTop, mode_label)

        # 左下：统计（点云为空时只画空槽提示）
        if not self.has_cloud():
            painter.setPen(_TEXT_SUBTLE)
            painter.drawText(self.rect(), Qt.AlignCenter, self._empty_text)
            return
        painter.setPen(_TEXT_NORMAL)
        painter.drawText(self.rect().adjusted(8, 0, -8, -6),
                         Qt.AlignLeft | Qt.AlignBottom,
                         self.stats_text()
                         + "   ·   左键拖=旋转 · 滚轮=缩放 · 右键拖=平移 · 双击=适应")

    # ============================================================ 事件
    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt 命名约定
        painter = QPainter(self)
        width = max(1, self.width())
        height = max(1, self.height())
        painter.fillRect(self.rect(), QColor(*cloud_render.BACKGROUND))

        if self.has_cloud():
            index = self._view_indices()
            colors = self._display_colors()[index]
            buffer = cloud_render.render_points(self._points[index], colors, self._camera,
                                                (width, height), point_size=self._point_size)
            # tobytes() 复制一份：QImage 不持有 numpy 内存，复制最省心（几百 KB，可忽略）
            image = QImage(buffer.tobytes(), width, height, width * 3,
                           QImage.Format_RGB888)
            painter.drawImage(0, 0, image)
            if self._show_grid:
                self._draw_grid(painter)
            if self._show_axes:
                self._draw_axes(painter)

        self._draw_paths(painter)
        self._draw_frames(painter)
        self._draw_box(painter)      # 盒没被设过时什么都没画
        self._draw_overlay(painter)
        painter.end()

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt 命名约定
        return QSize(520, 460)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._pick_enabled and event.button() == Qt.LeftButton:
            point = self._pick_point(event.pos())
            if point is not None:
                self.point_picked.emit(point)
            event.accept()
            return
        # 编辑模式：左键优先拖盒（命中面/盒心），没命中就照旧转视角
        if (self._box_edit and event.button() == Qt.LeftButton
                and self._begin_box_drag(self._hit_box(event.pos()), event.pos())):
            kind = self._box_drag["kind"]
            self.setCursor(Qt.SizeAllCursor if kind == "center" else Qt.SizeVerCursor)
            self.update()
            return
        self._drag = (QPoint(event.pos()), event.button())
        self.setCursor(Qt.ClosedHandCursor if event.button() == Qt.LeftButton
                       else Qt.SizeAllCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._box_drag is not None:                 # 正在拖盒
            if self._update_box_drag(event.pos()):
                self.update()
            return
        if self._box_edit and self._drag is None:      # 悬停高亮（没按键时也走这里）
            hover = self._hit_box(event.pos())
            if hover != self._hover:
                self._hover = hover
                self.update()
            self.setCursor(Qt.OpenHandCursor if hover is None else
                           (Qt.SizeAllCursor if hover == "center" else Qt.SizeVerCursor))
            return
        if self._drag is None:
            return
        last, button = self._drag
        delta = event.pos() - last
        self._drag = (QPoint(event.pos()), button)
        if button == Qt.LeftButton:
            self._camera.orbit(delta.x(), delta.y())
        else:  # 右键 / 中键：平移
            self._camera.pan(delta.x(), delta.y(), (self.width(), self.height()))
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._box_drag is not None:
            self._box_drag = None
            self.unsetCursor()
            self.update()
            return
        self._drag = None
        self.unsetCursor()
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt 命名约定
        """鼠标离开视图：清掉悬停高亮（免得下次进来还亮着旧面）。"""
        if self._hover is not None:
            self._hover = None
            self.update()
        super().leaveEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        self.fit_view()
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event) -> None:  # noqa: N802
        steps = float(event.angleDelta().y()) / 120.0
        if steps:
            self._camera.zoom(steps)
            self.update()
        event.accept()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key_R:
            self.reset_view()
            return
        if event.key() == Qt.Key_F:
            self.fit_view()
            return
        super().keyPressEvent(event)
