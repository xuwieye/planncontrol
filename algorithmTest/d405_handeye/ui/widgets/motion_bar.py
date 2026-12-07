# -*- coding: utf-8 -*-
"""顶部常驻运动控制条：急停 / 缓停 / 暂停 / 继续 / 速度倍率。

这一条不随 Tab 切换，任何时候都能点到急停。**纯界面**，不含任何运动逻辑。

暴露的控件（接线时直接连信号即可）：

====================  ================================================
控件                  对应 SDK（实现属 P1）
====================  ================================================
``btn_emergency``     轨迹急停 ``rm_set_arm_stop()``
``btn_slow_stop``     轨迹缓停 ``rm_set_arm_slow_stop()``
``btn_pause``         暂停 ``rm_set_arm_pause()``
``btn_continue``      继续 ``rm_set_arm_continue()``
``btn_release``       预留：四代控制器的 ``rm_set_arm_emergency_stop(False)``
``slider_speed``      速度倍率 -> ``rm_set_plan_speed()``
====================  ================================================

.. note::
   急停 / 缓停 / 暂停 / 继续 四个都要在**主线程直接下发，不走命令队列**。
   运动期间工作线程卡在 ``movej(block=1)`` 上，排队的急停要等运动结束才执行，
   等于没有急停。

.. note::
   为什么不用 ``rm_set_arm_emergency_stop``：该接口**仅四代控制器支持**。
   硬件级急停请用示教器上的物理按钮。
"""

from __future__ import annotations

from typing import Optional

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QWidget,
)


class MotionBar(QFrame):
    """常驻运动控制条（纯界面）。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.StyledPanel)

        # ---------------------------------------------------------- 急停
        self.btn_emergency = QPushButton("急  停", self)
        self.btn_emergency.setObjectName("btn_emergency")
        self.btn_emergency.setToolTip(
            "轨迹急停 rm_set_arm_stop()：关节以最快速度停住，轨迹不可恢复。\n"
            "不排队，点了立即下发（实现属 P1）。\n"
            "硬件级急停请按示教器上的物理按钮。"
        )

        # 「解除急停」只对四代控制器有意义，默认隐藏，避免点了没反应
        self.btn_release = QPushButton("解除急停", self)
        self.btn_release.setObjectName("btn_release")
        self.btn_release.setVisible(False)

        # ------------------------------------------------------ 轨迹控制
        self.btn_slow_stop = QPushButton("缓停", self)
        self.btn_slow_stop.setToolTip(
            "轨迹缓停 rm_set_arm_slow_stop()：在当前轨迹上平滑停住，不排队。"
        )

        self.btn_pause = QPushButton("暂停", self)
        self.btn_pause.setToolTip(
            "轨迹暂停 rm_set_arm_pause()：暂停在规划轨迹上，可用「继续」恢复。不排队。"
        )

        self.btn_continue = QPushButton("继续", self)
        self.btn_continue.setToolTip(
            "轨迹继续 rm_set_arm_continue()。暂停期间工作线程仍卡在 movej 上，故不排队。"
        )

        # ------------------------------------------------------ 速度倍率
        lbl_speed = QLabel("速度倍率", self)

        self.slider_speed = QSlider(Qt.Horizontal, self)
        self.slider_speed.setRange(1, 100)
        # 标定自动采集默认走 20%：走位过程越慢，停稳判定越可靠（采集建议 ≤20%）
        self.slider_speed.setValue(20)
        self.slider_speed.setFixedWidth(180)
        self.slider_speed.setToolTip("运动过程中可实时调整：rm_set_plan_speed()")

        self.lbl_speed = QLabel("20 %", self)
        self.lbl_speed.setFixedWidth(46)
        self.lbl_speed.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        # 急停右侧的「告警 / 状态」占位文字，由主窗口更新
        self.lbl_alarm = QLabel("", self)
        self.lbl_alarm.setObjectName("lbl_hint")

        # ---------------------------------------------------------- 布局
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(10)

        layout.addWidget(self.btn_emergency)
        layout.addWidget(self.btn_release)
        layout.addWidget(self._separator())
        layout.addWidget(self.btn_slow_stop)
        layout.addWidget(self.btn_pause)
        layout.addWidget(self.btn_continue)
        layout.addWidget(self._separator())
        layout.addWidget(self.lbl_alarm)
        layout.addStretch(1)
        layout.addWidget(lbl_speed)
        layout.addWidget(self.slider_speed)
        layout.addWidget(self.lbl_speed)

        self.slider_speed.valueChanged.connect(lambda v: self.lbl_speed.setText(f"{v} %"))

    # ------------------------------------------------------------------
    def _separator(self) -> QWidget:
        line = QFrame(self)
        line.setFrameShape(QFrame.VLine)
        line.setFrameShadow(QFrame.Sunken)
        return line

    # ============================================================ 公开接口
    def speed_percent(self) -> int:
        """当前速度倍率（1~100）。"""
        return self.slider_speed.value()

    def set_alarm_text(self, text: str) -> None:
        """更新急停条上的告警文字（如「控制器报警 0x…」）。"""
        self.lbl_alarm.setText(text)

    def set_robot_ready(self, ready: bool) -> None:
        """机械臂是否已连接。未连接时除急停外的按钮全部置灰。"""
        for btn in (self.btn_slow_stop, self.btn_pause, self.btn_continue,
                    self.slider_speed):
            btn.setEnabled(ready)

    def set_moving(self, moving: bool) -> None:
        """运动状态：暂停 / 继续 互斥使能，速度倍率运动中也可调。"""
        ready = self.btn_slow_stop.isEnabled()
        self.btn_pause.setEnabled(ready and not moving)
        self.btn_continue.setEnabled(ready and moving)
