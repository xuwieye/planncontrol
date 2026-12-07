# -*- coding: utf-8 -*-
"""图像槽位控件：标题 + 画面 + 状态行，支持叠加标记。

**纯展示**：不碰相机、不碰 OpenCV。画面来自外部塞进来的 ``QPixmap``；
不塞就是深色空槽 + 「相机未打开」。

叠加标记（``set_overlay``）的坐标是**归一化坐标** (0~1)，相对于画面区域 ——
这样界面层不需要知道任何内参/像素尺寸，把换算留给实现层（P2/P5）。

配色约定（验证页图例会引用这几个常量）::

    预测点 = 青色十字     实测点 = 品红圆圈
    检测角点 = 黄色小点   误差连线 = 橙色细线
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

from PyQt5.QtCore import QPointF, QRectF, QSize, Qt
from PyQt5.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from ui.style import COLOR_ERR, COLOR_IDLE, COLOR_OK, COLOR_SUBTLE, COLOR_WARN

#: 叠加标记配色
OVERLAY_PREDICT = "#22b8cf"   # 预测（十字）
OVERLAY_MEASURE = "#e649a8"   # 实测（圆圈）
OVERLAY_CORNER = "#e8b100"    # 检测角点
OVERLAY_LINK = "#e8743b"      # 误差连线

_CANVAS_BG = "#20242a"
_CANVAS_EMPTY_TEXT = "#8b929c"

_LEVEL_COLORS = {
    "ok": COLOR_OK,
    "warn": COLOR_WARN,
    "err": COLOR_ERR,
    "idle": COLOR_IDLE,
}


class _Canvas(QWidget):
    """画面本体：等比居中绘制 + 叠加层。

    画面区按 4:3 保持宽高比（``heightForWidth``）—— 否则在纵向拉伸的页面里
    会变成一条很长的竖条，图像被缩得很大、可见区域只剩一小块。
    """

    def __init__(self, parent: Optional[QWidget] = None, aspect: float = 0.75) -> None:
        super().__init__(parent)
        self._aspect = aspect
        self.setMinimumSize(QSize(150, 90))
        policy = QSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

        self._pixmap: Optional[QPixmap] = None
        self._overlay: dict = {}
        self._watermark = ""
        self._empty_text = "相机未打开"
        self._image_rect = QRectF()

    # ------------------------------------------------------ 宽高比
    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt 命名约定
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt 命名约定
        return int(width * self._aspect)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt 命名约定
        return QSize(360, int(360 * self._aspect))

    # ------------------------------------------------------------ 内容
    def set_pixmap(self, pixmap: Optional[QPixmap]) -> None:
        self._pixmap = pixmap
        self.update()

    def set_empty_text(self, text: str) -> None:
        self._empty_text = text
        self.update()

    def set_watermark(self, text: str) -> None:
        self._watermark = text
        self.update()

    def set_overlay(self, overlay: Optional[dict]) -> None:
        self._overlay = overlay or {}
        self.update()

    # ------------------------------------------------------------ 绘制
    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt 命名约定
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(_CANVAS_BG))

        if self._pixmap is None or self._pixmap.isNull():
            self._image_rect = QRectF()
            painter.setPen(QColor(_CANVAS_EMPTY_TEXT))
            painter.drawText(self.rect(), Qt.AlignCenter, self._empty_text)
        else:
            self._image_rect = self._fit_rect(self._pixmap.size())
            painter.drawPixmap(self._image_rect, self._pixmap,
                               QRectF(self._pixmap.rect()))
            self._draw_overlay(painter)

        if self._watermark:
            self._draw_watermark(painter)

        painter.end()

    def _fit_rect(self, size: QSize) -> QRectF:
        """等比缩放并居中（letterbox）。"""
        if size.isEmpty():
            return QRectF()
        scale = min(self.width() / size.width(), self.height() / size.height())
        width = size.width() * scale
        height = size.height() * scale
        return QRectF((self.width() - width) / 2.0, (self.height() - height) / 2.0,
                      width, height)

    def _to_px(self, point: Tuple[float, float]) -> QPointF:
        """归一化坐标 -> 控件像素坐标。"""
        return QPointF(
            self._image_rect.left() + float(point[0]) * self._image_rect.width(),
            self._image_rect.top() + float(point[1]) * self._image_rect.height(),
        )

    def _draw_overlay(self, painter: QPainter) -> None:
        if not self._overlay or self._image_rect.isNull():
            return

        size = max(3.0, self._image_rect.width() * 0.012)  # 标记尺寸随画面缩放

        # 误差连线（先画，压在标记下面）
        pen = QPen(QColor(OVERLAY_LINK))
        pen.setWidthF(max(1.0, size * 0.35))
        painter.setPen(pen)
        for start, end in self._overlay.get("links", ()):
            painter.drawLine(self._to_px(start), self._to_px(end))

        # 检测角点
        pen = QPen(QColor(OVERLAY_CORNER))
        pen.setWidthF(max(1.0, size * 0.4))
        painter.setPen(pen)
        for point in self._overlay.get("corners", ()):  # 命名的角点
            center = self._to_px(point)
            painter.drawPoint(center)
        for point in self._overlay.get("points", ()):  # 普通小点
            painter.drawPoint(self._to_px(point))

        # 预测：青色十字
        pen = QPen(QColor(OVERLAY_PREDICT))
        pen.setWidthF(max(1.5, size * 0.5))
        painter.setPen(pen)
        for point in self._overlay.get("crosses", ()):
            center = self._to_px(point)
            painter.drawLine(center.x() - size, center.y(), center.x() + size, center.y())
            painter.drawLine(center.x(), center.y() - size, center.x(), center.y() + size)
            painter.drawEllipse(center, size * 0.35, size * 0.35)

        # 实测：品红圆圈
        pen = QPen(QColor(OVERLAY_MEASURE))
        pen.setWidthF(max(1.5, size * 0.5))
        painter.setPen(pen)
        for point in self._overlay.get("circles", ()):
            center = self._to_px(point)
            painter.drawEllipse(center, size * 0.9, size * 0.9)

        # 文字标注
        painter.setPen(QColor("#ffffff"))
        font = QFont()
        font.setPointSizeF(max(7.0, size * 0.62))
        painter.setFont(font)
        for point, text in self._overlay.get("labels", ()):
            painter.drawText(self._to_px(point) + QPointF(size, -size * 0.5), text)

    def _draw_watermark(self, painter: QPainter) -> None:
        """斜着画一串「示例」，明确这是界面占位图不是真实图像。"""
        painter.save()
        painter.translate(self.width() / 2.0, self.height() / 2.0)
        painter.rotate(-24.0)
        font = QFont()
        font.setPointSizeF(max(9.0, self.width() / 22.0))
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor(255, 255, 255, 46))
        painter.drawText(QRectF(-300, -30, 600, 60), Qt.AlignCenter, self._watermark)
        painter.restore()


class ImageView(QFrame):
    """图像槽位：标题行 + 画面 + 状态行。

    :param title: 左上角标题，如「左 IR」「深度」、验证页的「实时画面（左 IR）」
    :param spec: 右上角灰色规格文字，如「1280×800 · Y8 · 30 fps」
    """

    def __init__(
        self,
        title: str,
        spec: str = "",
        max_height: Optional[int] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("card")

        self.canvas = _Canvas(self)
        if max_height is not None:
            self.canvas.setMaximumHeight(max_height)
            # 卡片本身也跟着封顶：否则卡片会被拉高，画面卡在中间、上下留白
            self.setMaximumHeight(max_height + 58)

        self.lbl_title = QLabel(title, self)
        self.lbl_title.setStyleSheet("font-weight: bold;")

        self.lbl_spec = QLabel(spec, self)
        self.lbl_spec.setObjectName("lbl_hint")
        self.lbl_spec.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        # 规格文字不参与最小宽度：否则长文本会把图像卡撑宽，把整页挤出窗口
        self.lbl_spec.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.lbl_spec.setToolTip(spec)

        self.lbl_status = QLabel("相机未打开", self)
        self.lbl_status.setObjectName("lbl_hint")

        self.set_watermark("示例画面（界面占位图）")

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)
        header.addWidget(self.lbl_title, 0)
        header.addStretch(1)
        header.addWidget(self.lbl_spec, 0)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 8)
        layout.setSpacing(4)
        layout.addLayout(header)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.lbl_status)

    # ============================================================ 公开接口
    def set_title(self, text: str) -> None:
        self.lbl_title.setText(text)

    def set_spec(self, text: str) -> None:
        self.lbl_spec.setText(text)

    def set_pixmap(self, pixmap: Optional[QPixmap]) -> None:
        """塞入一帧画面；``None`` 表示回到空槽。"""
        self.canvas.set_pixmap(pixmap)

    def set_status(self, text: str, level: str = "idle") -> None:
        """状态行文字，``level`` 取 ``ok`` / ``warn`` / ``err`` / ``idle``。"""
        self.lbl_status.setText(text)
        color = _LEVEL_COLORS.get(level, COLOR_IDLE)
        self.lbl_status.setStyleSheet(f"color: {color};")

    def set_watermark(self, text: str) -> None:
        """斜角水印。真实画面接上以后应传空字符串关掉它。"""
        self.canvas.set_watermark(text)

    def set_empty_text(self, text: str) -> None:
        self.canvas.set_empty_text(text)

    def set_overlay(
        self,
        crosses: Optional[Sequence[Tuple[float, float]]] = None,
        circles: Optional[Sequence[Tuple[float, float]]] = None,
        corners: Optional[Sequence[Tuple[float, float]]] = None,
        links: Optional[Sequence[Tuple[Tuple[float, float], Tuple[float, float]]]] = None,
        labels: Optional[Sequence[Tuple[Tuple[float, float], str]]] = None,
    ) -> None:
        """设置叠加标记（坐标均为归一化 0~1，相对画面区域）。"""
        overlay = {}
        if crosses:
            overlay["crosses"] = list(crosses)
        if circles:
            overlay["circles"] = list(circles)
        if corners:
            overlay["corners"] = list(corners)
        if links:
            overlay["links"] = list(links)
        if labels:
            overlay["labels"] = list(labels)
        self.canvas.set_overlay(overlay)

    def clear_overlay(self) -> None:
        self.canvas.set_overlay(None)


# ------------------------------------------------------------------ 小工具
def rotate_point(x: float, y: float, angle_deg: float) -> Tuple[float, float]:
    """绕原点旋转（界面层画示意板用，和标定无关）。"""
    rad = math.radians(angle_deg)
    return (x * math.cos(rad) - y * math.sin(rad),
            x * math.sin(rad) + y * math.cos(rad))


def make_legend(parent: Optional[QWidget] = None) -> QWidget:
    """验证页的图例：预测 / 实测 / 角点 / 连线。

    文字保持最短（完整含义放 tooltip）——图例排在窄栏里会把整页撑宽。
    """
    holder = QWidget(parent)
    from PyQt5.QtWidgets import QHBoxLayout  # 局部 import，避免顶部过长

    layout = QHBoxLayout(holder)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(12)
    for color, text, tip in (
        (OVERLAY_PREDICT, "预测", "青色十字：F_now·Y 预测出来的板点投影位置"),
        (OVERLAY_MEASURE, "实测", "品红圆圈：当前帧实际检测到的角点"),
        (OVERLAY_CORNER, "角点", "黄色小点：检测到的全部角点"),
        (OVERLAY_LINK, "连线", "橙色细线：预测 ↔ 实测的偏差"),
    ):
        label = QLabel(f"● {text}", holder)
        label.setStyleSheet(f"color: {color};")
        label.setToolTip(tip)
        layout.addWidget(label)
    layout.addStretch(1)
    return holder


_ = COLOR_SUBTLE  # 保留引用：面板可能用同一套灰阶
