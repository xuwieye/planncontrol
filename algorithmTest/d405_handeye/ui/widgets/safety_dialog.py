# -*- coding: utf-8 -*-
"""危险动作的二次确认对话框（沿用 ``../realmanTest`` 版本，通用化）。

设计蓝本来自 ``rm75_basic_control.py`` 里的 ``MAX_JOINT_DELTA`` 安全门：
要让用户**先看到到底会发生什么**（各轴变化量、目标位姿、会影响什么），再决定是否执行。

界面上用到它的地方（都是「会动机械臂」的动作）：

* 上电 / 下电
* 开始自动采集（要连续走 N 个位姿）
* 切换到零工具系（会改变后续运动的参考系）
* 拖动示教：验证页里拖动时叠加预测点

.. note::
   默认焦点给「取消」，避免连按回车误触发。
"""

from __future__ import annotations

import time
from typing import List, Optional

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from ui.style import COLOR_ERR, COLOR_SUBTLE, COLOR_WARN

#: 弹窗后的「防误触」时间（秒）：
#: 用鼠标双击一个按钮时，第二下会落在刚好冒出来的对话框上（double-click-through），
#: 正好能把危险动作确认掉。所以刚弹出这么久的点击一律不算数。
_CLICK_GUARD_S = 0.4


class SafetyDialog(QDialog):
    """危险动作确认框。

    :param title: 对话框标题，如「关节运动确认」
    :param details: 详情文本，多行（等宽字体显示）
    :param max_delta: 最大单关节变化量（°），用于决定告警级别；``None`` 表示不适用
    :param threshold: 触发「大幅运动」告警的阈值（°）
    :param danger: ``True`` 时标题用红色（如「下电」「中止」）
    """

    def __init__(
        self,
        title: str,
        details: str,
        max_delta: Optional[float] = None,
        threshold: float = 60.0,
        danger: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)

        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(460)

        # ------------------------------------------------------ 告警提示
        severe = max_delta is not None and max_delta > threshold
        if severe:
            headline = f"⚠  大幅运动：最大单关节变化 {max_delta:.1f}°（阈值 {threshold:.0f}°）"
            color = COLOR_ERR
        elif danger:
            headline = title
            color = COLOR_ERR
        elif max_delta is not None:
            headline = f"运动确认：最大单关节变化 {max_delta:.1f}°"
            color = COLOR_WARN
        else:
            headline = title
            color = COLOR_SUBTLE

        lbl_headline = QLabel(headline, self)
        lbl_headline.setStyleSheet(f"color: {color}; font-weight: bold; font-size: 13px;")
        lbl_headline.setWordWrap(True)

        lbl_hint = QLabel(
            "请确认机械臂周围无人、轨迹上没有障碍物、线缆不会被拉扯。", self
        )
        lbl_hint.setObjectName("lbl_hint")
        lbl_hint.setWordWrap(True)

        # ---------------------------------------------------------- 详情
        self.txt_details = QPlainTextEdit(details, self)
        self.txt_details.setReadOnly(True)
        self.txt_details.setFixedHeight(170)
        self.txt_details.setObjectName("txt_mono")

        # ---------------------------------------------------------- 按钮
        buttons = QDialogButtonBox(self)
        self.btn_ok = buttons.addButton("确认执行", QDialogButtonBox.AcceptRole)
        self.btn_cancel = buttons.addButton("取消", QDialogButtonBox.RejectRole)

        # 回车 = 取消：
        # QPushButton 在对话框里默认 autoDefault=True，而按下回车时被激活的
        # 到底是哪个按钮取决于焦点，不一定是我们设的 default —— 实测过「回车差点
        # 把危险动作确认掉」。这里三重保险：
        #   ① 确认按钮关掉 autoDefault / default   ② 取消按钮设为默认并抢焦点
        #   ③ 在下面 keyPressEvent 里把 Enter/Return 直接接到 reject 上
        self.btn_ok.setAutoDefault(False)
        self.btn_ok.setDefault(False)
        self.btn_cancel.setAutoDefault(True)
        self.btn_cancel.setDefault(True)
        self.btn_cancel.setFocus()
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self._shown_at = time.monotonic()
        # ---------------------------------------------------------- 布局
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.addWidget(lbl_headline)
        layout.addWidget(lbl_hint)
        layout.addWidget(self.txt_details)
        layout.addWidget(buttons)

    # ============================================================ 便捷入口
    def showEvent(self, event) -> None:  # noqa: N802 - Qt 命名约定
        super().showEvent(event)
        self._shown_at = time.monotonic()

    def accept(self) -> None:
        """确认执行。带防误触：刚弹出那一要那的点击不放行。"""
        if time.monotonic() - self._shown_at < _CLICK_GUARD_S:
            return
        super().accept()

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt 命名约定
        """回车/小键盘回车一律当「取消」。

        危险动作只能用鼠标点「确认执行」，这样连按回车、误触键盘都不会把机械臂动起来。
        """
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.reject()
            return
        super().keyPressEvent(event)

    @staticmethod
    def confirm(
        title: str,
        details: str,
        danger: bool = False,
        parent: Optional[QWidget] = None,
    ) -> bool:
        """通用确认。返回 ``True`` 表示用户点了「确认执行」。"""
        dialog = SafetyDialog(title, details, danger=danger, parent=parent)
        return dialog.exec_() == QDialog.Accepted

    @staticmethod
    def confirm_joint_move(
        current: List[float],
        target: List[float],
        threshold: float = 60.0,
        parent: Optional[QWidget] = None,
    ) -> bool:
        """关节运动确认（7 行，显示每个关节转多少度）。"""
        deltas = [t - c for c, t in zip(current, target)]
        max_delta = max((abs(d) for d in deltas), default=0.0)

        lines = [f"{'关节':<6}{'当前(°)':>10}{'目标(°)':>11}{'变化(°)':>10}", "-" * 40]
        for i, (cur, tgt, d) in enumerate(zip(current, target, deltas), start=1):
            lines.append(f"J{i:<5}{cur:>10.2f}{tgt:>11.2f}{d:>+10.2f}")

        dialog = SafetyDialog(
            "关节运动确认", "\n".join(lines),
            max_delta=max_delta, threshold=threshold, parent=parent,
        )
        return dialog.exec_() == QDialog.Accepted

    @staticmethod
    def confirm_cartesian_move(
        current: List[float],
        target: List[float],
        parent: Optional[QWidget] = None,
    ) -> bool:
        """笛卡尔运动确认。入参为界面单位 ``[mm x3, deg x3]``。"""
        labels = ["X (mm)", "Y (mm)", "Z (mm)", "RX (°)", "RY (°)", "RZ (°)"]

        lines = [f"{'轴':<9}{'当前':>12}{'目标':>12}{'变化':>12}", "-" * 46]
        for name, cur, tgt in zip(labels, current, target):
            lines.append(f"{name:<9}{cur:>12.2f}{tgt:>12.2f}{tgt - cur:>+12.2f}")

        dialog = SafetyDialog("笛卡尔运动确认", "\n".join(lines), parent=parent)
        return dialog.exec_() == QDialog.Accepted
