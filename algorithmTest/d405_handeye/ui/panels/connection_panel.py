# -*- coding: utf-8 -*-
"""① 连接与示教页（实现属阶段 B–C：机器人层 + 相机层接线后逐步启用）。

本页**只搭界面**：所有按钮都发 :attr:`ConnectionPanel.action_requested`
（命令 ID / 中文名 / 参数 dict），由主窗口统一分发。
页面本身不碰 SDK、不碰相机、不读硬件。

页面分左右两栏：

* **左**：机械臂连接（TCP 预检 → 建链 → 上下电/清报警）、拖动示教（灵敏度 /
  六维力复合）、回零（七关节一起回 0° 站立位）
* **右**：实时位姿 + 关节角、相机预览（本机直插的 D405：抓一帧 + 可选自动刷新）、
  基准位姿（② 采集的随机中心）

.. note::
   点动（关节 / 笛卡尔）面板已按需移除（2026-09-21）：细对位走「拖动示教」，
   达标后由 ② 采集页自动随机走位。``arm.jog`` 处理函数与 ``ArmClient`` 里的
   单步能力都还在 —— 需要时把面板接回来即可。

接线时的关键约束（已核实，实现照做）：

1. ``rm_create_robot_arm`` 目标不可达会**崩整个进程**（C 层）⇒ 先 ``socket``
   TCP 预检再建链；
2. 拖动示教需要**已使能**状态；拖动中禁止下发任何运动指令（本页负责置灰）；
3. 采集前必须切**零工具系**（``flange0``），否则记录的位姿不是法兰位姿；
4. 急停 / 缓停 / 暂停 / 继续走急停条（顶部常驻），主线程直发、不排队。
"""

from __future__ import annotations

from typing import Optional, Sequence

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import config
from ui.widgets.image_view import ImageView
from ui.widgets.pose_table import PoseReadout
from ui.widgets.section import Section, hint_label, pending_label
from ui.widgets.status_led import StatusLed
from .chassis_navigation_panel import ChassisNavigationPanel



class ConnectionPanel(QWidget):
    """连接 / 上电 / 拖动示教 / 点动 / 相机预览 / 基准位姿（纯界面）。"""

    #: 实现阶段（docs/PLAN.md 的 Phase B–C）
    PHASE = "B–C"

    #: (命令 ID, 中文名, 参数) —— 界面不含实现，接线时在主窗口分发
    action_requested = pyqtSignal(str, str, dict)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        # 真机状态：由主窗口喂进来（面板自己不碰 SDK，也不自己读硬件）
        self._connected = False
        self._power: Optional[bool] = None
        self._dragging = False
        self._busy = False
        #: 复合拖动（六维力）是否可用：连接后由主窗口按控制器代数 + 力版本置位
        self._multi_available = False

        self._build_left()
        self._build_right()
        self._wire()
        self._apply_enabled()

        outer = QHBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(12)
        outer.addWidget(self._left, 0)
        outer.addWidget(self._right, 1)

    # ============================================================ 左栏
    def _build_left(self) -> None:
        self._left = QWidget(self)
        self._left.setFixedWidth(372)

        column = QVBoxLayout(self._left)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(10)

        # ------------------------------------------------------ 机械臂连接
        conn = Section(
            "机械臂连接",
            hint="先 TCP 预检再建链：目标不可达时 rm_create_robot_arm 会直接崩进程（C 层）",
        )

        self.edit_ip = QLineEdit(config.ROBOT_IP, conn)
        self.edit_ip.setFixedWidth(124)
        self.edit_ip.setToolTip("RM75 控制器的 IP（默认值来自 config.py；改过会被 QSettings 记住）")

        self.spin_port = QSpinBox(conn)
        self.spin_port.setRange(1, 65535)
        self.spin_port.setValue(config.ROBOT_PORT)
        self.spin_port.setFixedWidth(86)

        conn.add_row_widgets("IP / 端口", self.edit_ip, self.spin_port)

        self.btn_connect = QPushButton("连接", conn)
        self.btn_connect.setObjectName("btn_primary")
        self.btn_disconnect = QPushButton("断开", conn)

        conn.add_row_widgets("链路", self.btn_connect, self.btn_disconnect)

        # 状态灯
        self.led_tcp = StatusLed("网络预检 —", conn)
        self.led_link = StatusLed("未连接", conn)
        self.led_power = StatusLed("未使能", conn)
        self.led_drag = StatusLed("未拖动", conn)
        self.led_alarm = StatusLed("无报警", conn)

        leds = QGridLayout()
        leds.setContentsMargins(0, 4, 0, 0)
        leds.setHorizontalSpacing(16)
        leds.setVerticalSpacing(2)
        leds.addWidget(self.led_tcp, 0, 0)
        leds.addWidget(self.led_link, 0, 1)
        leds.addWidget(self.led_power, 1, 0)
        leds.addWidget(self.led_drag, 1, 1)
        leds.addWidget(self.led_alarm, 2, 0, 1, 2)
        conn.body.addLayout(leds)

        # 连接后由 ``set_arm_info()`` 填入：型号 / 轴数 / 控制器代数 / 力传感器版本
        self.lbl_arm_info = QLabel("—", conn)
        self.lbl_arm_info.setObjectName("lbl_mono")
        conn.body.addWidget(self.lbl_arm_info)

        self.btn_power_on = QPushButton("上电", conn)
        self.btn_power_off = QPushButton("下电", conn)
        self.btn_power_off.setObjectName("btn_danger")
        self.btn_clear_err = QPushButton("清除报警", conn)
        conn.add_row_widgets("控制器", self.btn_power_on, self.btn_power_off, self.btn_clear_err)

        column.addWidget(conn)
        self.chassis_navigation = ChassisNavigationPanel(self._left)
        column.addWidget(self.chassis_navigation)

        # ------------------------------------------------------ 拖动示教
        drag = Section(
            "拖动示教",
            hint="用于摆位（找基准位姿）；需已使能。拖动中本页所有运动按钮会被置灰",
        )

        self.btn_drag_start = QPushButton("开始拖动示教", drag)
        self.btn_drag_start.setObjectName("btn_primary")
        self.btn_drag_stop = QPushButton("停止拖动示教", drag)
        drag.add_row_widgets("开关", self.btn_drag_start, self.btn_drag_stop)

        self.slider_drag = QSlider(Qt.Horizontal, drag)
        self.slider_drag.setRange(0, 100)
        self.slider_drag.setValue(50)
        self.slider_drag.setToolTip("电流环拖动灵敏度：数值越小越沉（0~100）")
        self.lbl_drag_sens = QLabel("50", drag)
        self.lbl_drag_sens.setFixedWidth(30)
        self.lbl_drag_sens.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.btn_drag_write = QPushButton("写入", drag)

        drag.add_row_widgets("灵敏度 0~100", self.slider_drag, self.lbl_drag_sens,
                             self.btn_drag_write)

        self.chk_multi_drag = QCheckBox("复合拖动模式（六维力，mode=3）", drag)
        self.chk_multi_drag.setToolTip(
            "rm_start_multi_drag_teach(mode=3)：位置 + 姿态都由六维力引导。\n"
            "仅三代控制器 + 六维力版本可用（连接后自动判别，不满足则置灰）；\n"
            "不勾则用电流环拖动（rm_start_drag_teach）"
        )
        drag.body.addWidget(self.chk_multi_drag)

        column.addWidget(drag)

        # ---------------------------------------------------------- 回零
        home = Section(
            "回零 Home",
            hint="七个关节一起回到 0°（站立位）。这是大范围运动：先确认工作空间无人、线缆不会被拉扯",
        )

        self.btn_home = QPushButton("回零（关节全 0°）", home)
        self.btn_home.setToolTip(
            "movej 到 [0,0,0,0,0,0,0]（RM75 站立位）；需已连接 + 已使能。\n"
            f"速度取顶部急停条倍率，但限速 ≤{config.HOME_SPEED_CAP}%；点后弹二次确认"
        )
        home.add_row("操作", self.btn_home)
        home.body.addWidget(hint_label(
            f"速度 = min(急停条倍率, {config.HOME_SPEED_CAP}%)；中途要停按 Esc 急停"
        ))
        column.addWidget(home)

        column.addWidget(pending_label(
            "本页已接线（阶段 B–C）：按钮会真的操作机械臂 —— 确认工作空间无人后再点；Esc = 急停"
        ))
        column.addStretch(1)

    # ============================================================ 右栏
    def _build_right(self) -> None:
        self._right = QWidget(self)
        column = QVBoxLayout(self._right)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(10)

        # ------------------------------------------------------ 实时位姿
        pose = Section("实时位姿（基座系）", hint="未连接时显示 —；连上后由状态轮询刷新（mm + °）")
        self.readout_pose = PoseReadout(columns=3, big=True, parent=pose)
        self.readout_pose.set_pose(None)
        pose.body.addWidget(self.readout_pose)
        pose.body.addWidget(hint_label(
            "SDK 原生是 m + rad（rm_get_current_arm_state().pose），界面一律显示 mm + °"
        ))
        column.addWidget(pose)

        # ------------------------------------------------------ 关节角
        joints = Section("关节角（°）", hint="未连接时显示 —")
        self.readout_joints = PoseReadout(
            names=[(f"J{index}", "") for index in range(1, 8)],
            columns=4,
            parent=joints,
        )
        self.readout_joints.set_pose(None)
        joints.body.addWidget(self.readout_joints)
        column.addWidget(joints)

        # ------------------------------------------------------ 相机预览
        camera = Section(
            "相机预览（本机 D405）",
            hint="抓图链路：GUI 进程内直接 import pyrealsense2（无子进程 / ssh / scp）；每次抓图开流 + 预热约 1 秒",
        )

        self.btn_cam_probe = QPushButton("检测相机", camera)
        self.btn_cam_grab = QPushButton("抓一帧", camera)
        self.btn_cam_grab.setObjectName("btn_primary")
        camera.add_row_widgets("操作", self.btn_cam_probe, self.btn_cam_grab)

        camera.body.addWidget(hint_label(
            f"首选 {config.CAMERA_COLOR_W}×{config.CAMERA_COLOR_H}@{config.CAMERA_FPS}，出不了帧自动回退"
        ))

        self.chk_auto_preview = QCheckBox("自动预览（约每 1.5 秒，默认关闭）", camera)
        self.chk_auto_preview.setToolTip("每次抓图要开流 + 预热（约 1 秒）；对位阶段可开（实时看板），正式采集前建议关掉")
        camera.body.addWidget(self.chk_auto_preview)

        self.view_preview = ImageView(
            "预览（color）",
            f"{config.CAMERA_COLOR_W}×{config.CAMERA_COLOR_H} · bgr8 · {config.CAMERA_FPS} fps",
            max_height=300,
            parent=camera,
        )
        self.view_preview.set_empty_text("相机未连接")
        self.view_preview.set_status("未连接", "idle")
        camera.body.addWidget(self.view_preview)

        self.lbl_detect = QLabel("板检出：—", camera)
        self.lbl_detect.setObjectName("lbl_mono")
        self.lbl_intrinsics = QLabel("内参：—", camera)
        self.lbl_intrinsics.setObjectName("lbl_hint")
        camera.body.addWidget(self.lbl_detect)
        camera.body.addWidget(self.lbl_intrinsics)
        column.addWidget(camera)

        # ------------------------------------------------------ 基准位姿
        base = Section(
            "基准位姿（② 采集的随机中心）",
            hint="先拖动/点动到「标定板清晰居中、距离 25–35cm」的位置，再点记录",
        )
        self.btn_mark_pose = QPushButton("记录当前位姿为基准", base)
        self.btn_mark_pose.setObjectName("btn_primary")
        base.add_row("操作", self.btn_mark_pose)

        self.lbl_baseline = QLabel("—", base)
        self.lbl_baseline.setObjectName("lbl_mono")
        self.lbl_baseline.setWordWrap(True)
        base.body.addWidget(self.lbl_baseline)
        base.body.addWidget(hint_label(
            "② 采集页默认用「开始采集那一刻」的位姿作基准（勾选框），与本卡片二选一"
        ))
        column.addWidget(base)

        column.addStretch(1)

    # ============================================================ 接线
    def _wire(self) -> None:
        self.btn_connect.clicked.connect(
            lambda: self._emit("arm.connect", "连接机械臂",
                               ip=self.edit_ip.text(), port=self.spin_port.value()))
        self.btn_disconnect.clicked.connect(
            lambda: self._emit("arm.disconnect", "断开机械臂"))
        self.btn_power_on.clicked.connect(lambda: self._emit("arm.power_on", "上电"))
        self.btn_power_off.clicked.connect(lambda: self._emit("arm.power_off", "下电"))
        self.btn_clear_err.clicked.connect(lambda: self._emit("arm.clear_error", "清除报警"))

        self.btn_drag_start.clicked.connect(
            lambda: self._emit("arm.drag_start", "开始拖动示教",
                               multi=self.chk_multi_drag.isChecked()))
        self.btn_drag_stop.clicked.connect(
            lambda: self._emit("arm.drag_stop", "停止拖动示教"))
        self.btn_drag_write.clicked.connect(
            lambda: self._emit("arm.drag_sensitivity_write", "写入拖动灵敏度",
                               value=self.slider_drag.value()))
        self.slider_drag.valueChanged.connect(
            lambda value: self.lbl_drag_sens.setText(str(value)))

        self.btn_home.clicked.connect(lambda: self._emit("arm.home", "回零"))

        self.btn_cam_probe.clicked.connect(lambda: self._emit("camera.probe", "检测相机"))
        self.btn_cam_grab.clicked.connect(lambda: self._emit("camera.grab", "抓一帧"))
        self.chk_auto_preview.toggled.connect(
            lambda checked: self._emit("camera.auto_preview", "自动预览",
                                       enabled=checked))

        self.btn_mark_pose.clicked.connect(
            lambda: self._emit("capture.mark_pose", "记录基准位姿"))

    def _emit(self, cmd: str, label: str, **params) -> None:
        self.action_requested.emit(cmd, label, params)

    def _apply_enabled(self) -> None:
        """按「已连接 / 已使能 / 拖动中 / 命令执行中」决定哪些控件可点。

        未连接时把大部分按钮置灰，而不是让它们抛一堆报错 ——
        「点了没反应」和「点了报错」都不如「本来就是灰的」清楚。
        """
        connected = self._connected
        powered = self._power is True
        idle = not self._busy
        dragging = self._dragging

        self.edit_ip.setEnabled(not connected and idle)
        self.spin_port.setEnabled(not connected and idle)
        self.btn_connect.setEnabled(not connected and idle)
        self.btn_disconnect.setEnabled(connected and idle)

        # 本来就是上电/断电状态时对应的按钮就没必要点
        self.btn_power_on.setEnabled(connected and idle and self._power is not True)
        self.btn_power_off.setEnabled(connected and idle and self._power is not False)
        self.btn_clear_err.setEnabled(connected and idle)

        drag_ready = connected and powered and idle
        self.btn_drag_start.setEnabled(drag_ready and not dragging)
        self.btn_drag_stop.setEnabled(connected and idle and dragging)
        self.slider_drag.setEnabled(drag_ready)
        self.btn_drag_write.setEnabled(drag_ready)
        self.chk_multi_drag.setEnabled(drag_ready and not dragging and self._multi_available)

        jog_ready = connected and powered and idle and not dragging
        # 回零是大范围运动：连接 + 已使能 + 空闲 + 不在拖动中，缺一不可
        self.btn_home.setEnabled(jog_ready)

        self.btn_cam_probe.setEnabled(idle)
        self.btn_cam_grab.setEnabled(idle)
        self.chk_auto_preview.setEnabled(idle)
        self.btn_mark_pose.setEnabled(connected and idle)

    # ============================================================ 状态更新
    # 全部由主窗口在收到命令结果 / 轮询数据后调用；面板只负责显示
    def set_busy(self, busy: bool) -> None:
        """命令执行中：置灰所有会下发指令的按钮（顶部的急停条不受影响）。"""
        self._busy = bool(busy)
        self._apply_enabled()

    def set_connected(self, connected: bool, address: str = "") -> None:
        self._connected = bool(connected)
        if not connected:
            self._power = None
            self._dragging = False
            self.led_tcp.set_state(None, "网络预检 —")
            self.led_link.set_state(None, "未连接")
            self.led_power.set_state(None, "未使能")
            self.led_drag.set_state(None, "未拖动")
            self.led_alarm.set_state(None, "无报警")
            self.lbl_arm_info.setText("—")
            self.readout_pose.set_pose(None)
            self.readout_joints.set_pose(None)
        else:
            self.led_tcp.set_state(True, "网络可达")
            self.led_link.set_state(True, f"已连接 {address}" if address else "已连接")
        self._apply_enabled()

    def set_link_failed(self, message: str) -> None:
        """连接失败/中断：把失败原因写在链路灯上。"""
        self.set_connected(False)
        self.led_link.set_state(False, message)  # set_connected 会重置，这里再盖一次

    def set_power(self, powered: Optional[bool]) -> None:
        self._power = powered
        if powered is None:
            self.led_power.set_state(None, "未使能")
        else:
            self.led_power.set_state(powered, "已使能" if powered else "未使能")
        self._apply_enabled()

    def set_dragging(self, dragging: bool) -> None:
        self._dragging = bool(dragging)
        self.led_drag.set_state("warn" if dragging else None,
                                "拖动中（可手推）" if dragging else "未拖动")
        self._apply_enabled()

    def set_alarm(self, alarm: Optional[str]) -> None:
        """``None`` 或空串 = 无报警。"""
        if alarm:
            self.led_alarm.set_state(False, f"报警 {alarm}")
        else:
            self.led_alarm.set_state(True, "无报警")

    def set_pose(self, pose: Optional[Sequence[float]]) -> None:
        """实时位姿（**界面单位** mm + °），``None`` 表示无数据。"""
        self.readout_pose.set_pose(pose)

    def set_joints(self, joints: Optional[Sequence[float]]) -> None:
        """7 个关节角（°）。"""
        self.readout_joints.set_pose(joints)

    def set_arm_info(self, text: str) -> None:
        """型号 / 轴数 / 控制器代数 / 力传感器版本（由主窗口拼好）。"""
        self.lbl_arm_info.setText(text)

    def set_baseline(self, text: str) -> None:
        self.lbl_baseline.setText(text)

    def set_drag_sensitivity(self, value: int) -> None:
        """把控制器里的灵敏度回填到滑条（避免界面与真机不一致）。"""
        self.slider_drag.setValue(int(value))
        self.lbl_drag_sens.setText(str(int(value)))

    def set_multi_drag_available(self, available: bool) -> None:
        """连接后按「三代控制器 + 六维力版本」决定复合拖动（mode=3）是否可用。"""
        self._multi_available = bool(available)
        if not available:
            self.chk_multi_drag.setChecked(False)
        self._apply_enabled()

    def set_precheck(self, state: Optional[bool], text: str) -> None:
        self.led_tcp.set_state(state, text)

    def set_preview(self, pixmap) -> None:
        """预览画面（QPixmap；由相机层转换后喂进来）。"""
        self.view_preview.set_pixmap(pixmap)

    def set_preview_status(self, text: str, level: str = "idle") -> None:
        self.view_preview.set_status(text, level)

    def set_detect_text(self, text: str) -> None:
        self.lbl_detect.setText(text)

    def set_intrinsics_text(self, text: str) -> None:
        self.lbl_intrinsics.setText(text)

    # ============================================================ 对外接口
    def info(self) -> dict:
        """把当前界面上的参数打包给实现层（接线时用）。"""
        return {
            "ip": self.edit_ip.text().strip(),
            "port": self.spin_port.value(),
            "drag_sensitivity": self.slider_drag.value(),
            "multi_drag": self.chk_multi_drag.isChecked(),
            "auto_preview": self.chk_auto_preview.isChecked(),
        }
