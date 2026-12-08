# -*- coding: utf-8 -*-
"""页面排版用的基础件：卡片、说明文字、占位框、等宽读数。

这些是**排版**控件，不理解任何业务概念，随便哪个页面都能用。
"""

from __future__ import annotations

from typing import Optional

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ui.style import COLOR_ERR, COLOR_OK, COLOR_SUBTLE, COLOR_WARN


# ====================================================================== 卡片
class Section(QGroupBox):
    """带标题的卡片（= 分组框），可选一行灰色说明文字。

    用法::

        sec = Section("采集设置", hint="随机范围相对基准位姿")
        sec.body.addWidget(...)          # 往内容区塞控件
        sec.form.addRow("样本数", spin)  # 或者用两列表单
    """
    def __init__(
        self,
        title: str,
        hint: str = "",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(title, parent)

        self.body = QVBoxLayout()
        self.body.setContentsMargins(2, 2, 2, 2)
        self.body.setSpacing(6)

        self._hint = QLabel(hint, self)
        self._hint.setObjectName("lbl_hint")
        self._hint.setWordWrap(True)
        self._hint.setVisible(bool(hint))

        #: 两列表单布局（把 ``body`` 换成 QFormLayout，标签右对齐更好看）
        self.form = QFormLayout()
        self.form.setContentsMargins(0, 0, 0, 0)
        self.form.setSpacing(6)
        self.form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 6, 10, 10)
        # 说明文字永远在卡片最上方，后面才是表单与自由内容
        outer.addWidget(self._hint)
        outer.addLayout(self.form)
        outer.addLayout(self.body)

    # ------------------------------------------------------------------
    def set_hint(self, text: str) -> None:
        self._hint.setText(text)
        self._hint.setVisible(bool(text))

    def add_row(self, label: str, widget: QWidget) -> None:
        """加一行「标签 : 控件」。"""
        self.form.addRow(label, widget)

    def add_row_widgets(self, label: str, *widgets: QWidget) -> None:
        """加一行「标签 : 控件 控件 控件 …」（横向排开）。"""
        row = QWidget(self)
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        for widget in widgets:
            layout.addWidget(widget)
        layout.addStretch(1)
        self.form.addRow(label, row)

    def add_stretch(self) -> None:
        self.body.addStretch(1)


class ScrollPage(QScrollArea):
    """把整页内容包成可滚动页。

    为什么需要它：小窗口（或日志栏被拖高）时，如果直接把一堆卡片塞进固定高度的
    布局，Qt 会把控件压到比 ``minimumSizeHint`` 还小 —— 表现是文字互相重叠、
    按钮被切掉。包一层滚动区以后，页面永远按内容该有的高度排版，窗口不够高时
    出现滚动条，**不会出现重叠**。
    """

    def __init__(self, content: QWidget, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setWidget(content)


# ================================================================= 小控件
def hint_label(text: str, wrap: bool = True) -> QLabel:
    """灰色小字说明。"""
    label = QLabel(text)
    label.setObjectName("lbl_hint")
    label.setWordWrap(wrap)
    return label


def pending_label(text: str, wrap: bool = True) -> QLabel:
    """「实现属 P?」这类灰色提示。"""
    label = QLabel(text)
    label.setObjectName("lbl_pending")
    label.setWordWrap(wrap)
    return label


def mono_label(text: str) -> QLabel:
    """等宽字体读数（矩阵、数值表）。"""
    label = QLabel(text)
    label.setObjectName("lbl_mono")
    label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return label


def verdict_label(text: str, level: str = "idle", parent: Optional[QWidget] = None) -> QLabel:
    """结论标签：``ok`` 绿 / ``warn`` 黄 / ``bad`` 红 / 其它灰。"""
    label = QLabel(text, parent)
    label.setObjectName(
        {
            "ok": "lbl_error_ok",
            "warn": "lbl_error_warn",
            "bad": "lbl_error_bad",
        }.get(level, "lbl_hint")
    )
    label.setWordWrap(True)
    return label


# ================================================================ 占位框
class Placeholder(QFrame):
    """虚线占位框：图表 / 尚未实现的可视化区域先占住位置。

    评审时一眼能看出「这里以后会有东西」，而不是以为界面缺点什么。
    """

    def __init__(
        self,
        title: str,
        subtitle: str = "",
        min_height: int = 150,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("placeholder")
        self.setMinimumHeight(min_height)

        self.lbl_title = QLabel(title, self)
        self.lbl_title.setAlignment(Qt.AlignCenter)
        self.lbl_title.setStyleSheet(f"color: {COLOR_SUBTLE}; font-weight: bold;")

        self.lbl_sub = QLabel(subtitle, self)
        self.lbl_sub.setAlignment(Qt.AlignCenter)
        self.lbl_sub.setWordWrap(True)
        self.lbl_sub.setObjectName("lbl_pending")
        self.lbl_sub.setVisible(bool(subtitle))

        layout = QVBoxLayout(self)
        layout.addStretch(1)
        layout.addWidget(self.lbl_title)
        layout.addWidget(self.lbl_sub)
        layout.addStretch(1)

    # ------------------------------------------------------------------
    def set_text(self, title: str, subtitle: str = "") -> None:
        self.lbl_title.setText(title)
        self.lbl_sub.setText(subtitle)
        self.lbl_sub.setVisible(bool(subtitle))


#: 供各面板引用的语义色（避免到处 import）
SEMANTIC = {
    "ok": COLOR_OK,
    "warn": COLOR_WARN,
    "err": COLOR_ERR,
    "idle": COLOR_SUBTLE,
}
