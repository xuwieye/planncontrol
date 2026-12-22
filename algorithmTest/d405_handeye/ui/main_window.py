# -*- coding: utf-8 -*-
"""主窗口：标题条 + 常驻急停条 + 五个页面 + 可停靠日志栏 + 状态栏。

**按钮统一落到** :meth:`MainWindow._on_action`：已接线的命令（阶段 B–C「连接与
示教」页：连接 / 上电 / 拖动示教 / 点动 / 相机预览 / 基准位姿）分发到 ``_do_*``
处理函数；尚未接线的命令在日志栏留下一条 ``[未实现] 阶段 ? · 功能名 · 参数``
记录，并在状态栏累计「未实现点击」计数 —— 评审时一眼看出界面覆盖率。

需要二次确认的危险动作（上电 / 下电 / 开始采集 / 中止采集）会先弹
``SafetyDialog``（回车 = 取消、弹出后 0.4s 内的点击不算数），确认后同样只写日志。

设计上刻意**不加菜单栏**：功能和按钮一一对应，菜单只会重复占位。
唯一需要的「全局」能力是急停快捷键（Esc），挂在主窗口上。

线程模型（照搬 ``../handeye`` 已在真机验证的做法）：

* 机械臂：``MotionWorker``（FIFO 队列跑阻塞调用）+ ``StatePoller``（100ms 轮询）；
  急停 / 缓停 / 暂停 / 继续 / 停止拖动**不走队列**，主线程直发 ——
  它们排在 ``block=1`` 的运动后面就等于失效；
* 相机：``FrameWorker``（开流 + 预热会阻塞约 1s，不能占 UI 线程）；
* 采集 / 求解（阶段 D–E）：一次任务一个 ``QThread``，算法本体保持 Qt-free、可干跑。
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Optional

import config

from PyQt5.QtCore import QSettings, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QImage, QKeySequence, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QDockWidget,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QShortcut,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ui.panels.capture_panel import CapturePanel
from ui.panels.connection_panel import ConnectionPanel
from ui.panels.log_panel import LogPanel
from ui.panels.solve_panel import SolvePanel
from ui.panels.stitch_panel import StitchPanel
from ui.panels.reference_panel import ReferencePanel
from ui.panels.trajectory_panel import TrajectoryPanel
from ui.panels.force_control_panel import ForceControlPanel
from ui.panels.authoring_panel import AuthoringPanel
from ui.panels.workflow_panel import WorkflowPanel
from ui.style import COLOR_SUBTLE, COLOR_WARN
from ui.widgets.motion_bar import MotionBar
from ui.widgets.safety_dialog import SafetyDialog
from ui.widgets.section import ScrollPage
from ui.widgets.status_led import StatusLed

from camera import same_wrist_camera
from camera.frame_worker import FrameWorker
from camera.local_d405 import LiveStream, LocalD405
from camera.local_gemini import LocalGemini
from robot.arm_client import (
    ArmClient,
    RobotError,
    controller_generation,
    is_six_axis_force,
    sdk_available,
    sdk_error,
)
from robot.motion_worker import MotionWorker
from robot.state_poller import StatePoller
from utils import transforms, units

WINDOW_TITLE = f"{config.CAMERA_NAME} 手眼标定工具 · eye-in-hand"
VERSION_TEXT = "v0.9 · ⑤配准 · ⑥轨迹编辑 · ⑦力控 · ⑧执行 · ⑨流程"

#: 期望的初始窗口尺寸（逻辑像素）。
#: ⚠ 这台机器的 Windows 缩放是 200%：实际可用逻辑区域会小很多，
#: 所以各页的固定列宽都按 ~1280 宽收敛；实际尺寸还会按屏幕可用区域收缩，
#: 见 :meth:`MainWindow._fit_to_screen`
WINDOW_SIZE = (1280, 800)

#: 初始尺寸最多占屏幕可用区域的比例
WINDOW_FIT_RATIO = 0.96

#: 命令 ID 前缀 -> 实现阶段（docs/PLAN.md 的 Phase A–F）
PHASE_BY_PREFIX: Dict[str, str] = {
    "arm": "B–C",
    "camera": "B–C",
    "capture": "D",
    "dataset": "E",
    "solve": "E",
    "stitch": "G",
    "reference": "H",
    "verify": "F",
    "tools": "A",
}

#: 需要二次确认的命令 ID -> (标题, 详情)
DANGEROUS = {
    "arm.power_on": (
        "上电确认",
        "给 RM75 上电后关节会锁死，请确认周围无人、线缆不会被拉扯。",
    ),
    "arm.power_off": (
        "下电确认",
        "下电后关节会失去抱闸（视负载可能下沉），请先托住或确认姿态安全。",
    ),
    "arm.home": (
        "回零确认",
        "七个关节会一起回到 0°（站立位）—— 这是一次大范围运动。\n"
        "请确认：机械臂周围无人、工作空间内无遮挡、线缆不会被拉扯。\n"
        f"速度上限 {config.HOME_SPEED_CAP}%（已限速）；中途要停按 Esc 急停。",
    ),
    "capture.start": (
        "自动采集确认",
        "接下来会连续走 N 个随机位姿（默认 20 个）。请确认工作空间内无遮挡、"
        "机械臂周围无人、相机线缆不会被拉扯。",
    ),
    "capture.abort": (
        "中止采集确认",
        "中止后当前位姿不会补采，需要手动单点采集或重跑。",
    ),
}

#: 命令 ID -> 主窗口里的处理函数名。**只列已经实现的（阶段 B–D）**：
#: 没列进来的命令一律走「[未实现] 阶段 ? · …」日志，这样界面覆盖率一目了然。
IMPLEMENTED = {
    "arm.connect": "_do_connect",
    "arm.disconnect": "_do_disconnect",
    "arm.power_on": "_do_power_on",
    "arm.power_off": "_do_power_off",
    "arm.clear_error": "_do_clear_error",
    "arm.drag_start": "_do_drag_start",
    "arm.drag_stop": "_do_drag_stop",
    "arm.drag_sensitivity_write": "_do_drag_sensitivity_write",
    # 点动面板已按需移除（2026-09-21）：命令不再从界面发出，
    # 处理函数与 ArmClient 的单步能力保留 —— 需要时把面板接回来即可
    "arm.jog": "_do_jog",
    "arm.home": "_do_home",
    "camera.probe": "_do_camera_probe",
    "camera.grab": "_do_camera_grab",
    "camera.auto_preview": "_do_auto_preview",
    "camera.live_preview": "_do_live_preview",
    "capture.mark_pose": "_do_capture_mark_pose",
    "capture.mark_base": "_do_capture_mark_pose",
    "capture.start": "_do_capture_start",
    "capture.pause": "_do_capture_pause",
    "capture.abort": "_do_capture_abort",
    "capture.mark_current": "_do_capture_mark_current",
    "dataset.refresh": "_do_dataset_refresh",
    "solve.run": "_do_solve_run",
    "solve.save_result": "_do_solve_save_result",
    "solve.export_yaml": "_do_solve_export_yaml",
    # ④ 拼接采图（阶段 G）：手动采点位（彩色+深度 → RGB 光轴系点云）→ 按位姿拼到基座系
    "stitch.capture": "_do_stitch_capture",
    "stitch.mark_position": "_do_stitch_mark_position",
    "stitch.auto_capture": "_do_stitch_auto_capture",
    "stitch.auto_stop": "_do_stitch_auto_stop",
    "stitch.stitch": "_do_stitch_stitch",
    "stitch.stitch_registered": "_do_stitch_registered",
    "stitch.export_ply": "_do_stitch_export_ply",
    "stitch.new_session": "_do_stitch_new_session",
    "stitch.read_session": "_do_stitch_read_session",
    "stitch.refresh_sessions": "_do_stitch_refresh_sessions",
    "stitch.roi_save": "_do_stitch_roi_save",
    "stitch.roi_load": "_do_stitch_roi_load",
    "stitch.lingbot": "_do_stitch_lingbot",
    # ⑤ 数采基准云 → D405/base 配准，以及基准折线 → 法兰几何轨迹（不下发运动）
    "reference.load": "_do_reference_load",
    "reference.register": "_do_reference_register",
    "reference.generate": "_do_reference_generate",
    "reference.export": "_do_reference_export",
    "reference.save_poly": "_do_reference_save_poly",
    "reference.manual_load": "_do_reference_manual_load",
    "reference.manual_save": "_do_reference_manual_save",
    "reference.roi_load": "_do_reference_roi_load",
    "reference.roi_save": "_do_reference_roi_save",
    "reference.tcp_load": "_do_reference_tcp_load",
    "reference.tcp_save": "_do_reference_tcp_save",
    "reference.base_load": "_do_reference_base_load",
    "reference.base_save": "_do_reference_base_save",
}

#: 执行期间需要把连接页按钮置灰的命令（会真的下发指令的那几条）
BUSY_COMMANDS = frozenset({
    "connect", "disconnect", "power_on", "power_off", "clear_error",
    "drag_start", "drag_sensitivity_write", "home", "workflow_connect",
})

#: 命令名 -> 中文（失败日志用）
COMMAND_LABELS = {
    "connect": "连接机械臂",
    "disconnect": "断开连接",
    "power_on": "上电",
    "power_off": "下电",
    "clear_error": "清除报警",
    "drag_start": "开始拖动示教",
    "drag_sensitivity_write": "写入拖动灵敏度",
    "jog": "点动",
    "home": "回零",
}

#: 状态轮询周期（毫秒）
POLL_INTERVAL_MS = 100

#: 相机自动预览周期（毫秒）—— 进程内抓图单帧约 1s，1.5s 一拍很跟手
AUTO_PREVIEW_MS = 1500


class MainWindow(QMainWindow):
    """主窗口（①②④ 真机；③⑤ 离线计算）。"""

    #: 工作线程 → GUI 线程的日志桥。
    #: 采集线程、相机线程、机械臂 SDK 回调都在**非 GUI 线程**里发日志，
    #: 直接去写日志面板控件是跨线程碰 Qt 对象（会崩进程或静默丢消息）。
    #: 统一走这条信号，Qt 自动排队到 GUI 线程执行。
    thread_log = pyqtSignal(str, str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        self.setWindowTitle(WINDOW_TITLE)
        self.setMinimumSize(1180, 720)
        self._fit_to_screen()

        #: GUI 线程标识：:meth:`log` 用它判断自己是不是被工作线程调用的
        self._gui_thread_id = threading.get_ident()
        self.thread_log.connect(self._append_log)

        #: 是否把日志同时打到 stdout（``main.py -v``）
        self._log_echo = False
        #: 已请求的未实现功能数（状态栏显示）
        self._pending_count = 0
        self._robot_pending = 0
        self._workflow_worker = None
        self._workflow_sequence = None
        self._workflow_pending = None
        self._workflow_busy = False

        #: 最近一次轮询到的机械臂状态（``ArmClient.get_state()`` 的返回）
        self._state: Dict[str, object] = {}
        #: 最近一次读到的使能状态（``None`` = 还没读到过）
        self._arm_powered: Optional[bool] = None
        #: 最近一次报警文本（100ms 周期不能每次都刷界面，去重用）
        self._alarm_text = ""
        #: 是否处于拖动示教状态（急停时要顺带退出拖动）
        self._dragging = False
        #: 采集基准位姿：界面单位（mm+°）与 SDK 单位各存一份（② 采集的随机中心）
        self._baseline_pose: Optional[list] = None
        self._baseline_pose_sdk: Optional[list] = None
        self._camera: Optional[LocalD405 | LocalGemini] = None
        self._preview_detector = None
        #: 自动预览抓图失败只刷屏一次
        self._auto_fail_logged = False
        #: ② 采集：当前采集线程（None = 没跑过；是否在跑一律看 isRunning()）、
        #: 当前会话落盘器、连接时读到的机械臂信息（写进会话 meta.json）
        self._capture_worker = None
        self._session = None
        self._robot_info: Dict[str, object] = {}
        #: ③ 求解：求解线程与最近一次结果（保存/导出用）
        self._solve_worker = None
        self._solve_result = None
        #: ④ 拼接采图：会话落盘器 / 执行体 / 线程 / 最近一次拼接结果 / 累计点数
        self._stitch_session = None
        self._stitch_runner = None
        self._stitch_worker = None
        self._scan_sequence = None
        self._stitch_result = None
        #: 最近一次拼接走的是哪条路（"direct" / "registered"）—— 导出 PLY 时决定文件名
        self._stitch_result_kind = "direct"
        self._stitch_points = 0
        #: 当前 3D 视图的记录（切换「LingBot 优化云」时原地重渲染）：
        #: ``{"kind": "sample"|"merged", …, "variants": {来源: 数据}}``；没东西可重渲染时 None
        self._stitch_last: Optional[dict] = None
        #: 「读取会话」读进来的旧会话路径：下次采集/拼接接着用它（resume，编号续排）
        self._stitch_resume_dir: Optional[str] = None
        #: 采集期间被暂停的实时预览（①/④页，采完自动恢复）
        self._preview_resume: Dict[str, bool] = {}
        #: 采集期间被暂停的拖动示教（④页手拖摆位用，采完自动恢复柔顺）
        self._drag_resume = False
        #: ④页实时预览：常驻开流对象 / 定时器 / 连续失败计数 / 最近几帧时间戳（算 fps）
        self._live_stream = None
        self._live_failures = 0
        self._live_stamps: list = []
        #: ⑤ 基准点云配准：后台线程、输入、最近配准结果、最近法兰轨迹。
        self._reference_worker = None
        self._reference_data = None
        self._reference_registration = None
        self._reference_trajectory = None

        self._build_header()
        self._build_central()
        self._build_log_dock()
        self._build_status_bar()
        self._build_backend()
        self._wire()
        self.stitch_panel.combo_lingbot_device.currentIndexChanged.connect(
            self._save_lingbot_device_setting)
        self._load_settings()
        from ui.widgets.wheel_guard import install_wheel_guard
        install_wheel_guard()

        # 急停快捷键：主线程直调，不走命令队列
        self._shortcut_estop = QShortcut(QKeySequence(Qt.Key_Escape), self)
        self._shortcut_estop.activated.connect(self._on_emergency)

        self.log("INFO", "界面已就绪 —— ⑤配准 · ⑥轨迹编辑 · ⑦力控 · ⑧执行 · ⑨流程；启动不自动连接或运动")
        if not sdk_available():
            self.log("ERROR", f"未找到睿尔曼机械臂 SDK（Robotic-Arm）：{sdk_error()}；连接功能不可用")
        # 扫一次会话列表（③ 求解页的下拉框）：失败不影响其它页面
        self._do_dataset_refresh({})
        # ⑤页手动对齐配置存在就回填；configured=false 的模板只显示、不自动启用。
        if Path(config.REFERENCE_MANUAL_ALIGNMENT).is_file():
            self._do_reference_manual_load(
                {"manual_config_path": str(config.REFERENCE_MANUAL_ALIGNMENT)}, quiet=True)
        compensation_params = self.reference_panel.params()
        for handler, key in ((self._do_reference_tcp_load, "tcp_config_path"),
                             (self._do_reference_base_load, "base_config_path")):
            if Path(compensation_params[key]).is_file():
                handler(compensation_params, quiet=True)

    # ============================================================ 尺寸
    def _fit_to_screen(self) -> None:
        """按屏幕可用区域决定初始尺寸并居中（小屏/高缩放下不会被切掉底边）。"""
        screen = QApplication.primaryScreen()
        if screen is None:
            self.resize(*WINDOW_SIZE)
            return

        avail = screen.availableGeometry()
        width = max(self.minimumWidth(), min(WINDOW_SIZE[0], int(avail.width() * WINDOW_FIT_RATIO)))
        height = max(self.minimumHeight(), min(WINDOW_SIZE[1], int(avail.height() * WINDOW_FIT_RATIO)))
        self.resize(width, height)
        self.move(avail.x() + max(0, (avail.width() - width) // 2),
                  avail.y() + max(0, (avail.height() - height) // 2))

    # ============================================================ 构建
    def _build_header(self) -> None:
        header = QFrame(self)
        header.setFrameShape(QFrame.StyledPanel)

        lbl_title = QLabel(WINDOW_TITLE, header)
        lbl_title.setObjectName("lbl_app_title")

        lbl_sub = QLabel(f"RM75 + {config.CAMERA_NAME} · eye-in-hand（相机装法兰 / 板固定）", header)
        lbl_sub.setObjectName("lbl_app_sub")

        title_box = QVBoxLayout()
        title_box.setSpacing(0)
        title_box.addWidget(lbl_title)
        title_box.addWidget(lbl_sub)

        self.lbl_banner = QLabel(
            "⑤配准 · ⑥编辑 · ⑦力控 · ⑧审核执行 · ⑨流程串联 · 全程共享连接", header
        )
        self.lbl_banner.setObjectName("lbl_banner")
        self.lbl_banner.setToolTip(
            "实现顺序见 docs/PLAN.md：Phase A 骨架+约定锁定 → B 机器人/相机层 →\n"
            "C 连接示教页 → D 采集页（随机 20 点位）→ E 求解页 → F 验证与导出。"
        )

        self.led_arm = StatusLed("机械臂 未连接", header)
        self.led_camera = StatusLed(f"{config.CAMERA_NAME} 相机 未检测", header)

        layout = QHBoxLayout(header)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(16)
        layout.addLayout(title_box)
        layout.addStretch(1)
        layout.addWidget(self.lbl_banner)
        layout.addSpacing(8)
        layout.addWidget(self.led_arm)
        layout.addWidget(self.led_camera)

        self._header = header

    def _build_central(self) -> None:
        # ------------------------------------------------- 常驻急停条
        self.motion_bar = MotionBar(self)

        # ------------------------------------------------------ 分页面板
        self.connection_panel = ConnectionPanel(self)
        self.capture_panel = CapturePanel(self)
        self.solve_panel = SolvePanel(self)
        self.stitch_panel = StitchPanel(self)
        self.reference_panel = ReferencePanel(self)
        self.authoring_panel = AuthoringPanel(self, self.reference_panel)
        self.reference_panel.registration_invalidated.connect(self._invalidate_reference_registration)
        self.trajectory_panel = TrajectoryPanel(self)
        self.force_panel = ForceControlPanel(self)
        self.workflow_panel = WorkflowPanel(self)

        self.tabs = QTabWidget(self)
        # 每页包一层滚动区：窗口不够高时出滚动条，而不是把控件挤到重叠
        self.tabs.addTab(ScrollPage(self.connection_panel), "① 连接与示教")
        self.tabs.addTab(ScrollPage(self.capture_panel), "② 采集")
        self.tabs.addTab(ScrollPage(self.solve_panel), "③ 求解")
        self.tabs.addTab(ScrollPage(self.stitch_panel), "④ 拼接采图")
        self.tabs.addTab(ScrollPage(self.reference_panel), "⑤ 基准配准")
        self.tabs.addTab(self.authoring_panel, "⑥ 轨迹编辑与保存")
        self.tabs.addTab(self.force_panel, "⑦ 力控与传感器标定")
        self.tabs.addTab(ScrollPage(self.trajectory_panel), "⑧ 真机执行")
        self.tabs.addTab(ScrollPage(self.workflow_panel), "⑨ 流程串联")

        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        layout.addWidget(self._header)
        layout.addWidget(self.motion_bar)
        layout.addWidget(self.tabs, 1)
        self.setCentralWidget(central)

    def _build_log_dock(self) -> None:
        self.log_panel = LogPanel(self)

        self.dock_log = QDockWidget("运行日志", self)
        self.dock_log.setObjectName("dock_log")
        self.dock_log.setWidget(self.log_panel)
        # 固定在窗口最左边：排障时看得最频繁，单独占一列、不跟页面抢垂直空间
        self.dock_log.setAllowedAreas(
            Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea | Qt.BottomDockWidgetArea
        )
        self.dock_log.setFeatures(
            QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable
            | QDockWidget.DockWidgetClosable
        )
        self.addDockWidget(Qt.LeftDockWidgetArea, self.dock_log)
        # 日志栏默认窄一点：窗口总共才 1280 逻辑像素宽，日志占多了页面就放不下
        self.resizeDocks([self.dock_log], [320], Qt.Horizontal)

    def _build_status_bar(self) -> None:
        status = QStatusBar(self)
        self.setStatusBar(status)

        self.lbl_status_left = QLabel("未连接", status)
        self.lbl_status_left.setStyleSheet(f"color: {COLOR_SUBTLE};")

        self.lbl_pending = QLabel("尚未点击任何功能", status)
        self.lbl_pending.setStyleSheet(f"color: {COLOR_WARN};")

        lbl_version = QLabel(VERSION_TEXT, status)
        lbl_version.setStyleSheet(f"color: {COLOR_SUBTLE};")

        status.addWidget(self.lbl_status_left, 1)
        status.addPermanentWidget(self.lbl_pending)
        status.addPermanentWidget(lbl_version)

    # ============================================================ 接线
    def _wire(self) -> None:
        for panel in (self.connection_panel, self.capture_panel, self.solve_panel,
                      self.stitch_panel, self.reference_panel):
            panel.action_requested.connect(self._on_action)
        self.reference_panel.trajectory_parameters_changed.connect(
            lambda: setattr(self, "_reference_trajectory", None))
        self.workflow_panel.run_requested.connect(self._start_workflow)
        self.workflow_panel.sync_requested.connect(self._sync_workflow_page_values)
        self.workflow_panel.capture_stop_requested.connect(self._stop_workflow_capture)

        # 急停条：这几个动作**主线程直发**，不走命令队列（排在 block=1 运动后面等于失效）
        self.motion_bar.btn_emergency.clicked.connect(self._on_emergency)
        self.motion_bar.btn_slow_stop.clicked.connect(self._do_slow_stop)
        self.motion_bar.btn_pause.clicked.connect(self._do_pause)
        self.motion_bar.btn_continue.clicked.connect(self._do_continue)

        # 速度倍率：拖滑条会连续发信号，去抖 200ms 再下发一次 rm_set_plan_speed
        self._speed_timer = QTimer(self)
        self._speed_timer.setSingleShot(True)
        self._speed_timer.timeout.connect(self._apply_plan_speed)
        self.motion_bar.slider_speed.valueChanged.connect(
            lambda _value: self._speed_timer.start(200))

        # ③ 求解：切换会话时刷新摘要（读该会话的 meta.json）
        self.solve_panel.combo_session.currentIndexChanged.connect(
            lambda _index: self._refresh_solve_summary())
        # ④ 拼接采图：切换标定结果时刷新 X 摘要（读该会话的 result.json）
        self.stitch_panel.combo_calib.currentIndexChanged.connect(
            lambda _index: self._refresh_stitch_calib())

    # ============================================================ 日志
    def set_log_echo(self, enabled: bool) -> None:
        """是否把日志同步打到 stdout（无头调试用）。"""
        self._log_echo = bool(enabled)

    def log(self, level: str, message: str) -> None:
        """统一日志出口（**线程安全**）。

        从工作线程（采集 / 相机 / SDK 回调）调用时，转成 :attr:`thread_log`
        信号排队到 GUI 线程 —— 在非 GUI 线程里直接改控件是未定义行为，
        轻则丢消息、重则崩进程。
        """
        if threading.get_ident() != self._gui_thread_id:
            self.thread_log.emit(str(level), str(message))
            return
        self._append_log(level, message)

    def _append_log(self, level: str, message: str) -> None:
        """真正写日志面板（只在 GUI 线程里执行）。"""
        try:
            self.log_panel.append_log(level, message)
        except Exception:  # noqa: BLE001 - 日志永远不能把界面带崩
            pass
        if self._log_echo:
            print(f"[{level}] {message}", file=sys.stdout, flush=True)

    # ============================================================ 后端（阶段 B–C）
    def _build_backend(self) -> None:
        """机械臂 + 相机两个后端（「连接与示教」页的全部功能）。

        线程分工（照搬 ``../handeye`` 的做法，已在真机验证）：

        * :class:`~robot.motion_worker.MotionWorker` —— 所有可能阻塞的 SDK 调用
          （连接 / 上下电 / 拖动开关 / 运动）排进 FIFO 队列，界面永不冻结；
        * :class:`~robot.state_poller.StatePoller` —— 100ms 周期读关节 / 位姿 / 报警，
          网络抖动只会拖慢刷新，不会卡界面；
        * :class:`~camera.frame_worker.FrameWorker` —— 本机抓图（开流 + 预热约 1 秒）在独立
          线程跑。

        急停 / 缓停 / 暂停 / 继续 / 停止拖动**不走队列**，主线程直发。
        """
        self.client = ArmClient()
        # 诊断日志统一进日志面板（[RM-DIAG] 前缀）：排障时按时间线对齐
        self.client.on_log = lambda level, message: self.log(level, message)

        self.motion_worker = MotionWorker(self)
        self.motion_worker.started.connect(self._on_command_started)
        self.motion_worker.succeeded.connect(self._on_command_succeeded)
        self.motion_worker.failed.connect(self._on_command_failed)
        self.motion_worker.start()

        self.state_poller = StatePoller(self.client, interval_ms=POLL_INTERVAL_MS, parent=self)
        self.state_poller.state_ready.connect(self._on_state)
        self.state_poller.read_failed.connect(self._on_state_failed)
        self.state_poller.read_recovered.connect(self._on_state_recovered)
        self.state_poller.start()

        self.camera_worker = FrameWorker(self)
        self.camera_worker.started.connect(lambda _name: None)
        self.camera_worker.succeeded.connect(self._on_camera_succeeded)
        self.camera_worker.failed.connect(self._on_camera_failed)
        self.camera_worker.start()

        self._preview_timer = QTimer(self)
        self._preview_timer.setInterval(AUTO_PREVIEW_MS)
        self._preview_timer.timeout.connect(self._tick_auto_preview)

        #: ④页实时预览定时器：间隔从界面读（可随时改），默认 300ms
        self._live_timer = QTimer(self)
        self._live_timer.setInterval(int(config.CAMERA_LIVE_INTERVAL_MS))
        self._live_timer.timeout.connect(self._tick_live_preview)

    # ------------------------------------------------------------ 命令执行
    def _submit(self, name: str, func, *args, **kwargs) -> None:
        """把可能阻塞的 SDK 调用丢进命令队列线程执行。"""
        if self._scan_sequence is not None:
            self.log("WARN", "自动采图中，已忽略其他机械臂命令")
            return
        if self.controller_owned:
            self.log("WARN", "⑦/⑧正在使用机械臂连接，拒绝①②④命令：" + name)
            return
        self._robot_pending += 1
        if name in BUSY_COMMANDS:
            self.connection_panel.set_busy(True)
        self.motion_worker.submit(name, func, *args, **kwargs)

    def _call_now(self, action: str, func, *args, **kwargs) -> bool:
        """**立即**在主线程执行一条 SDK 调用（急停类专用），失败只记日志不抛。"""
        if self.controller_owned:
            self.log("WARN", "⑦/⑧持有连接，请使用本页停止或顶部急停；未执行：" + action)
            return False
        try:
            func(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - 急停路径绝不能把界面带崩
            # 没连机械臂不算错，只是没东西可停
            level = "WARN" if "未连接" in str(exc) else "ERROR"
            self.log(level, f"{action}：{exc}")
            return False
        return True

    def _set_dragging(self, dragging: bool) -> None:
        self._dragging = bool(dragging)
        self.connection_panel.set_dragging(self._dragging)
        self.stitch_panel.set_dragging(self._dragging)  # ④页也有示教按钮，状态要一致
        self._refresh_status_left()

    def _refresh_status_left(self) -> None:
        """状态栏左侧的「连接 / 使能 / 拖动」一行。"""
        if self.controller_owned:
            self.lbl_status_left.setText("⑦/⑧任务进行中 · ①②④运动入口暂时锁定（共享连接）")
            return
        if not self.client.connected:
            self.lbl_status_left.setText("未连接")
            return
        if self._arm_powered is True:
            power = "已使能"
        elif self._arm_powered is False:
            power = "未使能"
        else:
            power = "使能状态未知"
        dragging = " · 拖动中" if self._dragging else ""
        self.lbl_status_left.setText(f"已连接 {self.client.address} · {power}{dragging}")

    def _sync_workflow_page_values(self) -> None:
        values = dict(self.workflow_panel.values)
        current_calibration = self.stitch_panel.current_calib()
        if current_calibration:
            calibration_path = Path(current_calibration)
            values["handeye_result"] = str(
                calibration_path if calibration_path.is_file() else calibration_path / "result.json")
        loaded_reference = self.reference_panel._loaded
        if loaded_reference is not None:
            loaded_path = str((loaded_reference.get("reference") or {}).get("path") or "")
            if loaded_path and Path(loaded_path).is_file():
                values["reference_mesh"] = loaded_path
        manual_path = self.reference_panel.edit_manual_config.text().strip()
        if self.reference_panel.chk_manual_alignment.isChecked() and Path(manual_path).is_file():
            values["manual_alignment"] = manual_path
        values["registration_output"] = self.reference_panel.edit_output.text().strip()
        values["registration_file"] = str(Path(values["registration_output"]) / "registration.json")
        values["model_root"] = str(self.trajectory_panel.data_root)
        values["capture"] = self.stitch_panel.settings()
        values["robot_ip"] = (self.client.address.rsplit(":", 1)[0]
                              if self.client.connected else self.workflow_panel.robot_ip.text().strip())
        values["robot_port"] = (int(self.client.address.rsplit(":", 1)[1])
                                if self.client.connected else self.workflow_panel.robot_port.value())
        values["speed_percent"] = int(self.trajectory_panel.window.speed.value())
        values["frequency_hz"] = int(self.trajectory_panel.service.config.canfd_frequency_hz)
        values["canfd_interpolate_points"] = bool(
            self.trajectory_panel.compact.canfd_interpolation.isChecked())
        values["tool_tcp_mm_deg"] = list(self.trajectory_panel.service.settings["tool_tcp_mm_deg"])
        values["tool_geometry_mm"] = dict(self.trajectory_panel.service.settings["tool_geometry_mm"])
        values["base_installation_pose_mm_deg"] = list(
            self.trajectory_panel.service.settings["base_installation_pose_mm_deg"])
        self.workflow_panel.set_values_from_pages(values)
        self.workflow_panel.save_config()

    def _start_workflow(self, stage: str, request: dict) -> None:
        if self._workflow_busy or self._workflow_pending is not None:
            self.workflow_panel.failed("⑨流程已经在运行")
            return
        if self.force_panel.owns_controller or self.trajectory_panel.owns_controller:
            self.workflow_panel.failed("⑦或⑧仍在执行任务")
            return
        if self._dragging or self._robot_pending:
            self.workflow_panel.failed("请先停止拖动示教，并等待①页操作结束")
            return
        for name in ("_capture_worker", "_stitch_worker", "_solve_worker", "_reference_worker"):
            worker = getattr(self, name, None)
            if worker is not None and worker.isRunning():
                self.workflow_panel.failed("当前有采集、配准或求解任务运行")
                return

        from workflow_pipeline import WorkflowConfig

        try:
            workflow_config = WorkflowConfig.load(request["config_path"])
            if stage in ("all", "capture-stitch"):
                workflow_config.values["capture"] = self.stitch_panel.settings()
            from trajectory_editor.core import atomic_write
            atomic_write(request["config_path"], json.dumps(
                workflow_config.values, ensure_ascii=False, indent=2) + "\n")
            required = {
                "all": ("positions_file", "handeye_result", "reference_mesh", "manual_alignment",
                        "first_ik_report", "restriction_points"),
                "capture-stitch": ("positions_file", "handeye_result"),
                "register": ("reference_mesh", "manual_alignment"),
                "solve": ("first_ik_report", "restriction_points", "registration_file", "reference_mesh"),
                "execute": (),
            }
            if stage not in required:
                raise ValueError(f"未知流程阶段：{stage}")
            for key in required[stage]:
                workflow_config.file(key)
            if stage in ("all", "solve"):
                workflow_config.directory("model_root")
            if stage in ("register", "solve"):
                from workflow_pipeline import _merged_cloud_from_config
                _merged_cloud_from_config(workflow_config)
            if stage == "execute":
                from workflow_pipeline import _program_from_config
                _program_from_config(workflow_config)
            if stage in ("all", "capture-stitch", "execute"):
                target_ip = str(workflow_config.get("robot_ip", "")).strip()
                target_port = int(workflow_config.get("robot_port", 8080))
                if not target_ip or not 1 <= target_port <= 65535:
                    raise ValueError("⑨配置中的机械臂 IP 或端口无效")
        except Exception as error:
            self.workflow_panel.failed(str(error))
            return

        request = dict(request, stage=stage)
        needs_controller = stage in ("all", "capture-stitch", "execute")
        if not needs_controller:
            self._workflow_pending = request
            self._begin_workflow_run()
            return

        if self.client.connected:
            target = f"{target_ip}:{target_port}"
            if self.client.address != target:
                self.workflow_panel.failed(
                    f"①当前连接是 {self.client.address}，流程配置为 {target}。请先断开或修正配置。")
                return
            self._workflow_pending = dict(request)
            self._begin_workflow_run()
            return

        self._workflow_pending = dict(request)
        self.workflow_panel.set_running(True)
        self.workflow_panel.set_stage("正在连接流程配置中的机械臂…")
        self._submit("workflow_connect", self._connect_job, target_ip, target_port)

    def _begin_workflow_run(self) -> None:
        request = self._workflow_pending
        if request is None:
            return
        self._workflow_pending = None
        from calib.workflow_worker import WorkflowWorker
        from workflow_pipeline import WorkflowConfig

        runner = None
        handeye = None
        sequence = None
        camera_released = None
        stage = request["stage"]
        try:
            workflow_config = WorkflowConfig.load(request["config_path"])
            if stage in ("all", "capture-stitch"):
                from calib.cloud import load_handeye
                from calib.stitch import StitchSettings
                from calib.stitch_positions import ScanSequence
                from ui.panels.stitch_positions import read_position_file

                positions, _names, speed = read_position_file(workflow_config.file("positions_file"))
                handeye = load_handeye(workflow_config.file("handeye_result"))
                settings = StitchSettings.from_params(workflow_config.get("capture", {}))
                self._do_stitch_new_session({})
                runner = self._stitch_runner_for(settings)
                sequence = ScanSequence(runner, positions, speed, True, start_index=1)
                self._pause_previews()
                from threading import Event
                camera_released = Event()
                self.camera_worker.submit("scan_release", camera_released.set)
            worker = WorkflowWorker(
                request["config_path"], stage=stage, runner=runner, handeye=handeye,
                sequence=sequence, service=self.trajectory_panel.service,
                camera_released=camera_released, live_stream=self._live_stream, parent=self)
        except Exception as error:
            self._workflow_pending = None
            self._resume_previews()
            self.workflow_panel.failed(str(error))
            return

        self._workflow_busy = True
        self._workflow_sequence = sequence
        self._workflow_worker = worker
        self.workflow_panel.set_running(True)
        stage_label = {"all": "④→⑤→⑥→⑧", "capture-stitch": "④ 自动采图拼接",
                       "register": "⑤ Mesh 可见区配准", "solve": "⑥ IK 与完整路径审核",
                       "execute": "⑧ CANFD 执行"}[stage]
        self.workflow_panel.set_stage(f"准备{stage_label}…", capture=stage in ("all", "capture-stitch"))
        self._sync_trajectory_ownership()
        worker.stage.connect(self._on_workflow_stage)
        worker.log.connect(self._on_workflow_log)
        worker.progress.connect(lambda percent, text: self.workflow_panel.append_output(
            f"④ {percent}% {text}"))
        worker.completed.connect(self._on_workflow_completed)
        worker.failed.connect(self._on_workflow_failed)
        worker.finished.connect(self._on_workflow_thread_finished)
        worker.start()

    def _stop_workflow_capture(self) -> None:
        sequence = self._workflow_sequence
        if sequence is None:
            return
        sequence.cancelled.set()
        self.workflow_panel.set_stage("正在停止当前采图并保存已完成点位…", capture=True)

    def _on_workflow_stage(self, text: str, capture: bool) -> None:
        self.workflow_panel.set_stage(text, capture=capture)
        self.log("INFO", f"⑨ {text}")
        self._sync_trajectory_ownership()

    def _on_workflow_log(self, level: str, message: str) -> None:
        self.workflow_panel.append_output(f"[{level}] {message}")
        self.log(level, f"⑨ {message}")

    def _on_workflow_completed(self, payload) -> None:
        stage = "all"
        result = payload
        if isinstance(payload, dict) and "stage" in payload and "result" in payload:
            stage = str(payload["stage"])
            result = payload["result"]
        self.workflow_panel.load_config()
        self.workflow_panel.finished(result, stage=stage)

    def _on_workflow_failed(self, message: str) -> None:
        self.workflow_panel.failed(message)
        self.log("ERROR", f"⑨流程失败：{message}")

    def _on_workflow_thread_finished(self) -> None:
        self._workflow_busy = False
        self._workflow_sequence = None
        self._workflow_worker = None
        self._sync_trajectory_ownership()
        self._resume_previews()

    # ------------------------------------------------------------ 连接 / 电源
    def _do_connect(self, params: dict) -> None:
        ip = str(params.get("ip", "")).strip()
        port = int(params.get("port", config.ROBOT_PORT))
        if not sdk_available():
            self.log("ERROR", f"未安装睿尔曼机械臂 SDK（Robotic-Arm）：{sdk_error()}；无法连接")
            return
        self._save_settings(ip, port)
        self.connection_panel.set_precheck(None, "预检中…")
        self.log("INFO", f"连接机械臂 {ip}:{port} …")
        self._submit("connect", self._connect_job, ip, port)

    def _connect_job(self, ip: str, port: int) -> dict:
        """工作线程里的连接：TCP 预检 → 建链 → 读信息（顺带读拖动灵敏度）。"""
        info = self.client.connect(ip, port)
        sensitivity = None
        sensitivity_error = ""
        try:
            sensitivity = self.client.drag_sensitivity()
        except RobotError as exc:
            sensitivity_error = str(exc)
        return {"ip": ip, "port": port, "info": info,
                "sensitivity": sensitivity, "sensitivity_error": sensitivity_error}

    def _do_disconnect(self, params: dict) -> None:
        if self._guard_capture("断开连接"):
            return
        if self._dragging:
            self._call_now("停止拖动示教", self.client.stop_drag_teach)
            self._set_dragging(False)
        self._submit("disconnect", self.client.disconnect)

    def _do_power_on(self, params: dict) -> None:
        if not self.client.connected:
            self.log("WARN", "上电：机械臂未连接")
            return
        self.log("INFO", "上电并等待使能生效 …")
        self._submit("power_on", self.client.power_on)

    def _do_power_off(self, params: dict) -> None:
        if self._guard_capture("下电"):
            return
        if not self.client.connected:
            self.log("WARN", "下电：机械臂未连接")
            return
        self._submit("power_off", self.client.power_off)

    def _do_clear_error(self, params: dict) -> None:
        if not self.client.connected:
            self.log("WARN", "清除报警：机械臂未连接")
            return
        self._submit("clear_error", self.client.clear_system_err)

    # ------------------------------------------------------------ 拖动示教
    def _do_drag_start(self, params: dict) -> None:
        if self._guard_capture("开始拖动示教"):
            return
        if not self.client.connected:
            self.log("WARN", "拖动示教：机械臂未连接")
            return
        if self._arm_powered is not True:
            self.log("WARN", "拖动示教需要先上电（控制器在未使能状态会拒绝）")
            return
        multi = bool(params.get("multi"))

        def job() -> None:
            if multi:
                self.client.start_multi_drag_teach(3, True)
            else:
                self.client.start_drag_teach(False)

        self.log("INFO", "开启复合拖动（六维力 mode=3）…" if multi else "开启电流环拖动示教 …")
        self._submit("drag_start", job)

    def _do_drag_stop(self, params: dict) -> None:
        if self._call_now("停止拖动示教", self.client.stop_drag_teach):
            self._set_dragging(False)
            self.log("INFO", "拖动示教已停止，机械臂恢复刚性")

    def _do_drag_sensitivity_write(self, params: dict) -> None:
        if not self.client.connected:
            self.log("WARN", "写入灵敏度：机械臂未连接")
            return
        value = int(params.get("value", 50))

        def job() -> int:
            self.client.set_drag_sensitivity(value)
            return self.client.drag_sensitivity()  # 回读确认

        self._submit("drag_sensitivity_write", job)

    # ------------------------------------------------------------ 回零
    def _do_home(self, params: dict) -> None:
        """回零：七个关节一起回到 0°（RM75 站立位）。

        走命令队列（``movej`` 阻塞到到位），与其它运动指令串行；
        速度取急停条倍率但**限速** ``config.HOME_SPEED_CAP`` —— 关节空间
        从任意位姿回 0° 是一次大范围运动，快了很吓人。
        到没到位以回读关节角为准（日志里会给）。
        """
        if self._guard_capture("回零"):
            return
        if not self.client.connected:
            self.log("WARN", "回零：机械臂未连接")
            return
        if self._arm_powered is not True:
            self.log("WARN", "回零：机械臂未使能 —— 先在①页上电")
            return
        if self._dragging:
            self.log("WARN", "回零：正在拖动示教 —— 先点「停止拖动示教」")
            return

        joints = [float(v) for v in ((self._state or {}).get("joint") or [])]
        count = len(joints) or int(self.client.dof or 0) or 7
        target = [0.0] * count
        bar_speed = int(self.motion_bar.speed_percent())
        speed = max(1, min(bar_speed, int(config.HOME_SPEED_CAP)))

        if joints:
            travel = max(abs(value) for value in joints)
            self.log("INFO", "回零：当前关节角 "
                             + "  ".join(f"{value:+.1f}" for value in joints)
                             + f"°；最大关节行程约 {travel:.1f}°")
        else:
            self.log("WARN", "回零：还没读到关节角（状态轮询没跑起来？）—— 仍然下发，注意看机械臂")
        self.log("INFO", f"回零：{count} 个关节 → 0°（速度 {speed}%"
                         + (f"，已按上限 {config.HOME_SPEED_CAP}% 限速" if speed < bar_speed else "")
                         + "）")

        def job() -> list:
            self.client.movej(target, speed)
            try:  # 回读确认：movej(block=1) 返回后基本已经到位
                return [float(v) for v in (self.client.get_state().get("joint") or [])]
            except Exception:  # noqa: BLE001 - 读不到不影响「已下发」这个事实
                return []

        self._submit("home", job)

    # ------------------------------------------------------------ 点动
    # 面板上的点动 UI 已按需移除（2026-09-21），本处理函数保留：
    # 需要恢复点动时，把①页的点动卡片接回 ``arm.jog`` 就能直接用。
    def _do_jog(self, params: dict) -> None:
        if self._guard_capture("点动"):
            return
        if self._dragging:
            self.log("WARN", "拖动中已忽略点动（避免与手上的力打架）")
            return
        if not self.client.connected:
            self.log("WARN", "点动：机械臂未连接")
            return
        if self._arm_powered is not True:
            self.log("WARN", "点动：机械臂未使能")
            return
        state = self._state
        if not state:
            self.log("WARN", "点动：还没读到机械臂状态，稍等再试")
            return

        speed = self.motion_bar.speed_percent()
        direction = int(params.get("direction", 1))

        if params.get("kind") == "joint":
            joints = state.get("joint")
            if not joints:
                self.log("WARN", "点动：状态里没有关节角")
                return
            index = int(params.get("joint", 1)) - 1
            step = float(params.get("step_deg", 5.0)) * direction
            target = [float(v) for v in joints]
            target[index] += step
            self._submit("jog", self.client.movej, target, speed)
            return

        axis = str(params.get("axis", "x"))
        step = float(params.get("step", 10.0)) * direction
        delta = [0.0] * 6
        if axis in ("x", "y", "z"):
            delta[{"x": 0, "y": 1, "z": 2}[axis]] = step / 1000.0  # mm → m
        else:
            delta[{"rx": 3, "ry": 4, "rz": 5}[axis]] = step        # delta 旋转单位是度
        frame_type = 0 if params.get("frame") == "work" else 1
        mode = str(params.get("mode", "movej_p"))

        def job() -> None:
            # 以控制器里的**当前真实位姿**为基准（界面显示有延迟，不影响这一步走多远）
            target = self.client.pose_offset(delta, frame_type)
            if mode == "movel":
                self.client.movel(target, speed)
            else:
                self.client.movej_p(target, speed)

        self._submit("jog", job)

    # ------------------------------------------------------------ 急停条
    def _do_slow_stop(self) -> None:
        if self._scan_sequence is not None:
            self._do_stitch_auto_stop({})
            return
        if self._call_now("缓停", self.client.slow_stop_now):
            self.log("WARN", "已下发轨迹缓停")

    def _do_pause(self) -> None:
        if self._scan_sequence is not None:
            self._do_stitch_auto_stop({})
            return
        if self._call_now("暂停轨迹", self.client.pause_now):
            self.log("WARN", "已下发轨迹暂停（点「继续」恢复）")

    def _do_continue(self) -> None:
        if self._scan_sequence is not None:
            return
        if self._call_now("继续轨迹", self.client.resume_now):
            self.log("INFO", "已下发轨迹继续")

    def _apply_plan_speed(self) -> None:
        """把急停条上的速度倍率下发给控制器（仅影响接下来的规划）。"""
        if not self.client.connected:
            return
        self._submit("plan_speed", self.client.set_plan_speed, self.motion_bar.speed_percent())

    @property
    def controller_owned(self):
        return (self._workflow_busy or self.trajectory_panel.owns_controller or
                (hasattr(self, 'force_panel') and self.force_panel.owns_controller))

    def _sync_trajectory_ownership(self) -> None:
        if hasattr(self,'force_panel'):
            self.force_panel.refresh()
            self.trajectory_panel.compact.setEnabled(not self.force_panel.owns_controller)
        owned = self.controller_owned
        # An offline ⑥ task reserves the shared busy gate too. Its own panel
        # must remain enabled so the worker's cancellation button can receive
        # clicks. The IK panel disables editable children for the task lifetime.
        local_ik = getattr(getattr(self.authoring_panel, 'ik_panel', None), 'worker', None) is not None
        self.authoring_panel.setEnabled(not owned or local_ik)
        if getattr(self, '_trajectory_lock_state', None) == owned:
            return
        self._trajectory_lock_state = owned
        for panel in (self.connection_panel, self.capture_panel, self.solve_panel,
                      self.stitch_panel, self.reference_panel, self.force_panel):
            panel.setEnabled(not owned)
        self.trajectory_panel.setEnabled(not self._workflow_busy)
        for control in (self.motion_bar.btn_slow_stop, self.motion_bar.btn_pause,
                        self.motion_bar.btn_continue, self.motion_bar.slider_speed):
            control.setEnabled(not owned)
        if self.client.connected:
            self.led_arm.set_state(True, "机械臂 已连接（共享）")
        else:
            self.led_arm.set_state(None, "机械臂 未连接")
        self._refresh_status_left()

    # ------------------------------------------------------------ 命令结果
    def _on_command_started(self, name: str) -> None:
        if name in BUSY_COMMANDS:
            self.connection_panel.set_busy(True)

    def _on_command_succeeded(self, name: str, result) -> None:
        workflow_connected = name == "workflow_connect"
        if workflow_connected:
            name = "connect"
        self._robot_pending = max(0, self._robot_pending - 1)
        if name in {"connect", "disconnect", "power_on", "power_off", "home", "jog"}:
            self.stitch_panel.position_editor.invalidate()
        if name in BUSY_COMMANDS:
            self.connection_panel.set_busy(False)

        if name == "connect":
            info = dict(result.get("info") or {})
            address = f"{result.get('ip')}:{result.get('port')}"
            self._robot_info = dict(info)  # ② 采集写会话 meta.json 时要用
            self.trajectory_panel.sync_connection()
            self.force_panel.sync_connection()
            self._trajectory_lock_state = None
            self._sync_trajectory_ownership()
            model = str(info.get("arm_model") or "?")
            dof = int(info.get("arm_dof") or 0)
            version = info.get("robot_controller_version")
            force = str(info.get("force_type") or "无")
            self.connection_panel.set_connected(True, address)
            self.connection_panel.set_arm_info(
                f"{model} · {dof} 轴 · 控制器 {controller_generation(version)}"
                f"（v{version}）· 力传感器 {force}"
            )
            self.connection_panel.set_multi_drag_available(
                is_six_axis_force(force) and version == 3)
            if result.get("sensitivity") is not None:
                self.connection_panel.set_drag_sensitivity(int(result["sensitivity"]))
            if result.get("sensitivity_error"):
                self.log("WARN", f"读取拖动灵敏度失败（不影响其它功能）：{result['sensitivity_error']}")
            self.state_poller.set_active(True)
            self.log("INFO", f"连接成功：{model} · {dof} 轴 · 控制器 {controller_generation(version)}"
                             f" · 力传感器 {force}")
            self._refresh_status_left()

        elif name == "disconnect":
            self.trajectory_panel.sync_connection()
            self.force_panel.sync_connection()
            self._trajectory_lock_state = None
            self._sync_trajectory_ownership()
            self.state_poller.set_active(False)
            self.connection_panel.set_connected(False)
            self.connection_panel.set_multi_drag_available(False)
            self._set_dragging(False)
            self._state = {}
            self._arm_powered = None
            self._alarm_text = ""
            self.log("INFO", "已断开连接")
            self._refresh_status_left()

        elif name == "power_on":
            self._arm_powered = True
            self.connection_panel.set_power(True)
            self.log("INFO", "机械臂已上电（已回读确认使能生效）" if result
                             else "机械臂本来就处于上电状态（未下发指令）")
            self._refresh_status_left()

        elif name == "power_off":
            self._arm_powered = False
            self.connection_panel.set_power(False)
            self.log("INFO", "机械臂已下电" if result
                             else "机械臂本来就处于断电状态（未下发指令）")
            self._refresh_status_left()

        elif name == "clear_error":
            self.log("INFO", "已下发清除报警（报警显示会在下一次轮询刷新）")

        elif name == "drag_start":
            self._set_dragging(True)
            self.log("WARN", "拖动示教已开启 —— 请扶稳末端、注意线缆；"
                             "停止请点「停止拖动示教」或按 Esc")

        elif name == "drag_sensitivity_write":
            self.connection_panel.set_drag_sensitivity(int(result))
            self.log("INFO", f"拖动灵敏度已写入并回读确认：{int(result)}")

        elif name == "scan_position":
            try:
                self.stitch_panel.add_position(result)
            except ValueError as exc:
                self.stitch_panel.set_step(str(exc), "error")
        elif name == "home":
            # 回零结果以回读的关节角为准（movej(block=1) 返回后基本已经到位）
            text = "  ".join(f"{float(v):+.1f}" for v in (result or []))
            self.log("INFO", f"回零完成：关节角 {text or '（回读不到，请看①页读数）'}°")

        if workflow_connected and self._workflow_pending is not None:
            self._begin_workflow_run()

    def _on_command_failed(self, name: str, message: str) -> None:
        workflow_connect_failed = name == "workflow_connect"
        self._robot_pending = max(0, self._robot_pending - 1)
        if name in BUSY_COMMANDS:
            self.connection_panel.set_busy(False)
        if name == "connect":
            self.connection_panel.set_link_failed("连接失败")
        if workflow_connect_failed:
            self._workflow_pending = None
            self.workflow_panel.failed(f"连接机械臂失败：{message}")
        if name == "drag_start":
            self._set_dragging(False)
        if name == "scan_position":
            self.stitch_panel.set_step("记录点位失败：" + message, "error")
        label = COMMAND_LABELS.get(name, name)
        self.log("ERROR", f"{label}失败：{message}")
        self._refresh_status_left()

    # ------------------------------------------------------------ 状态轮询
    def _on_state(self, state: dict) -> None:
        self._state = state
        self.trajectory_panel.update_feedback(state)
        joints = state.get("joint")
        if joints:
            self.connection_panel.set_joints(joints)
        pose = state.get("pose")
        if pose:
            self.connection_panel.set_pose(units.pose_to_display(pose))

        power = state.get("power")
        if power is not None:
            powered = bool(power)
            if powered != self._arm_powered:
                self._arm_powered = powered
                self.connection_panel.set_power(powered)
                self.log("INFO", "机械臂已使能" if powered else "机械臂已断开使能")
                self._refresh_status_left()

        alarms = state.get("alarm") or []
        text = "；".join(str(code) for code in alarms)
        if text != self._alarm_text:
            self._alarm_text = text
            self.connection_panel.set_alarm(text or None)
            if text:
                self.log("WARN", f"控制器报警：{text}（可尝试「清除报警」）")

    def _on_state_failed(self, message: str) -> None:
        self.trajectory_panel.feedback_failed(message)
        self.log("WARN", f"状态轮询失败：{message}")

    def _on_state_recovered(self, count: int) -> None:
        self.log("INFO", f"状态轮询恢复（此前连续失败 {count} 次）")

    # ------------------------------------------------------------ 相机预览
    def _camera_client(self) -> LocalD405 | LocalGemini:
        """按设置延迟建立本机末端相机客户端。"""
        if self._camera is None:
            camera_type = LocalGemini if config.CAMERA_BACKEND == config.GEMINI_BACKEND else LocalD405
            self._camera = camera_type(on_log=lambda level, message: self.log(level, message))
        return self._camera

    def _preview_annotate(self, captured: dict) -> dict:
        """在抓回来的图上做 ChArUco 检出（拿不到 cv2/板文件时降级成一句提示）。"""
        if self._preview_detector is None:
            from camera.preview import PreviewDetector

            self._preview_detector = PreviewDetector(on_log=lambda level, message: self.log(level, message))
        files = captured.get("files") or []
        if not files:
            return {"ok": False, "message": "没有抓到图"}
        return self._preview_detector.annotate(files[0], captured.get("meta"))

    def _grab_job(self, frames: int, detect: bool = True) -> dict:
        """工作线程里的抓图：进程内开流拍图 →（可选）检出。

        预览链路**只存彩色**（``save_extra=()``）：自动预览每 1.5 秒一张，
        没必要把深度/红外也写一遍。要留档全流请走②页采集（存进样本目录）。

        :param detect: 是否顺便跑 ChArUco 检出 —— ①页要看板叠加；④页只看画面，
            跳过检出能省几十毫秒（也少读一次板文件）
        """
        captured = self._camera_client().capture(frames, save_extra=())
        if not detect:
            return captured
        try:
            captured["detect"] = self._preview_annotate(captured)
        except Exception as exc:  # noqa: BLE001 - 检出失败不影响看图
            captured["detect"] = {"ok": False, "message": f"检出不可用：{exc}"}
        return captured

    def _do_camera_probe(self, params: dict) -> None:
        self.connection_panel.set_preview_status("检测相机 …", "warn")
        self.camera_worker.submit("probe", self._camera_client().probe)

    def _do_camera_grab(self, params: dict) -> None:
        if self._guard_capture("抓一帧"):
            return
        if self._live_stream_obj().opened:
            self.log("WARN", "抓一帧：④页实时预览正占着相机 —— 先取消勾选「实时预览」再抓")
            return
        self._auto_fail_logged = False
        self.connection_panel.set_preview_status("抓图中 …（开流 + 预热，约 1 秒）", "warn")
        self.camera_worker.submit("grab", self._grab_job, 1)

    def _do_auto_preview(self, params: dict) -> None:
        enabled = bool(params.get("enabled"))
        if enabled and (self._capture_running() or self._stitch_running()):
            # 同一个 D405：采集期间开自动预览会让两边都在 pipe.start() 上抢设备
            self.log("WARN", "采集进行中：自动预览会和采集抢相机，已自动关闭")
            self.connection_panel.chk_auto_preview.setChecked(False)
            return
        if enabled:
            if self.stitch_panel.live_preview():
                # ④页实时预览是**常驻开流**的；两边同时抓会抢同一个设备
                self.stitch_panel.set_live_preview(False)
                self.log("INFO", "已关闭④页实时预览：①页自动预览要独占相机开流（两者互斥）")
            self._auto_fail_logged = False
            self._preview_timer.start()
            self.log("INFO", f"自动预览开启：每 {AUTO_PREVIEW_MS / 1000:g} 秒抓一帧"
                             "（进程内直接抓图，单帧约 1 秒）")
            self._tick_auto_preview()
        else:
            self._preview_timer.stop()
            self.log("INFO", "自动预览已关闭")

    # ------------------------------------------------------------ ④页实时预览
    # 与①页自动预览的区别：自动预览是「每次开流抓一张」（约 1s，带 ChArUco 检出、会落盘），
    # 实时预览是**常驻开流**、按间隔取最新一帧（不写盘，实测 D405 给帧 33ms/帧）。
    # 两条路互斥（同一个 D405），采集前都要让路。
    def _live_stream_obj(self) -> LiveStream | LocalGemini:
        """取（懒建）常驻流对象 —— 它开着的时候就代表相机被预览占着。"""
        if self._live_stream is None:
            stream_type = LocalGemini if config.CAMERA_BACKEND == config.GEMINI_BACKEND else LiveStream
            self._live_stream = stream_type(
                on_log=lambda level, message: self.log(level, message))
        return self._live_stream

    def _live_open_job(self) -> dict:
        return self._live_stream_obj().open()

    def _live_close_job(self) -> None:
        self._live_stream_obj().close()

    def _live_grab_job(self) -> dict:
        """工作线程里取一帧：numpy → QImage（QPixmap 只能在 GUI 线程建）。"""
        import numpy as np

        data = self._live_stream_obj().grab()
        if not data:
            return {"ok": False}
        image = np.ascontiguousarray(data["image"])
        height, width = image.shape[:2]
        return {"ok": True, "stamp": float(data["stamp"]), "size": (width, height),
                "image": QImage(image.tobytes(), width, height, width * 3,
                                QImage.Format_BGR888)}

    def _do_live_preview(self, params: dict) -> None:
        """④页「最近一帧彩色」的实时预览开关。"""
        enabled = bool(params.get("enabled"))
        if enabled and (self._capture_running() or self._stitch_running()):
            self.log("WARN", "采集进行中：实时预览会和采集抢相机，先不开")
            self.stitch_panel.set_live_preview(False)
            return
        if enabled:
            if self.connection_panel.chk_auto_preview.isChecked():
                self.connection_panel.chk_auto_preview.setChecked(False)
                self.log("INFO", "已关闭①页自动预览：实时预览要常驻占用相机（两者互斥）")
            self._live_failures = 0
            self._live_stamps = []
            self.stitch_panel.set_preview_status("开流中 …", "warn")
            self.camera_worker.submit("preview_open", self._live_open_job)
            interval = int(self.stitch_panel.live_interval_ms())
            self._live_timer.setInterval(interval)
            self._live_timer.start()
            self.log("INFO", f"实时预览开启：每 {interval} ms 取一帧（常驻开流、不写盘；"
                             "②/④页采集与①页抓图期间自动暂停）")
        else:
            self._live_timer.stop()
            self.camera_worker.submit("preview_close", self._live_close_job)
            self.log("INFO", "实时预览已关闭")

    def _tick_live_preview(self) -> None:
        """定时器一拍：取一帧（上一帧还没回来就跳过，别把队列堆起来）。"""
        if not self.stitch_panel.live_preview():
            return
        if not self._live_stream_obj().opened:
            return  # 还在开流，或刚被采集暂停
        if self.camera_worker.pending() > 0:
            return
        interval = int(self.stitch_panel.live_interval_ms())
        if self._live_timer.interval() != interval:
            self._live_timer.setInterval(interval)  # 界面改了间隔：立刻生效
        self.camera_worker.submit("preview_grab", self._live_grab_job)

    def _on_live_frame(self, result) -> None:
        """一帧到手：转 QPixmap 刷到④页，并把实测 fps 写在状态行。"""
        if not isinstance(result, dict) or not result.get("ok"):
            self._live_failures += 1
            if self._live_failures >= 5:
                self.log("WARN", "实时预览连续取不到帧 —— 自动关闭（相机被占用/USB 抖动？）")
                self.stitch_panel.set_live_preview(False)
            return
        self._live_failures = 0
        image = result.get("image")
        pixmap = QPixmap.fromImage(image) if image is not None else QPixmap()
        if not pixmap.isNull():
            self.stitch_panel.set_preview(pixmap)
        self._live_stamps.append(float(result.get("stamp") or time.time()))
        del self._live_stamps[:-10]
        fps = 0.0
        if len(self._live_stamps) >= 2:
            span = self._live_stamps[-1] - self._live_stamps[0]
            fps = (len(self._live_stamps) - 1) / span if span > 1e-6 else 0.0
        size = result.get("size") or (0, 0)
        self.stitch_panel.set_preview_status(
            f"实时 {fps:.1f} fps · {int(size[0])}×{int(size[1])}", "ok")

    def _tick_auto_preview(self) -> None:
        if not self.connection_panel.chk_auto_preview.isChecked():
            return
        if self._live_stream_obj().opened:
            return  # 常驻流占着相机（两者本应互斥，这里兜个底）
        if self.camera_worker.pending() > 0:
            return  # 上一帧还没回来：跳过这一拍，别把队列堆起来
        self.camera_worker.submit("grab_auto", self._grab_job, 1, True)

    def _pause_previews(self) -> None:
        """采集期间暂停两页的实时预览（它们都要占相机），采完自动恢复。"""
        self._preview_resume = {
            "auto": self.connection_panel.chk_auto_preview.isChecked(),
            "live": self.stitch_panel.live_preview(),
        }
        if self._preview_resume["auto"]:
            self.connection_panel.chk_auto_preview.setChecked(False)
        if self._preview_resume["live"]:
            self._live_timer.stop()
            self.stitch_panel.set_live_preview(False)
            # 同步关流：采集马上要开相机，不能等相机线程的队列
            self._live_stream_obj().close()
        if any(self._preview_resume.values()):
            self.log("INFO", "采集期间已暂停实时预览（采完自动恢复）")

    def _resume_previews(self) -> None:
        """采集结束：把实时预览恢复回采集前的状态。"""
        state = dict(self._preview_resume or {})
        self._preview_resume = {}
        if state.get("live"):
            self.stitch_panel.set_live_preview(True)  # → 重新开流 + 起定时器
        if state.get("auto"):
            self.connection_panel.chk_auto_preview.setChecked(True)
        if any(state.values()):
            self.log("INFO", "实时预览已恢复")

    def _on_camera_succeeded(self, name: str, result) -> None:
        if name == "probe":
            result = result if isinstance(result, dict) else {}
            if result.get("ok"):
                self.led_camera.set_state(True, f"{config.CAMERA_NAME} 相机 可用")
                self.connection_panel.set_preview_status("相机正常", "ok")
                self.log("INFO", f"相机检测通过：{result.get('detail')}")
            else:
                self.led_camera.set_state(False, f"{config.CAMERA_NAME} 相机 检测失败")
                self.connection_panel.set_preview_status("相机检测失败", "err")
                self.log("ERROR", f"相机检测失败：{result.get('detail')}")
            return

        if name == "preview_open":
            info = result if isinstance(result, dict) else {}
            if info.get("ok"):
                self.stitch_panel.set_preview_status("开流完成，等第一帧 …", "ok")
            else:
                self.log("ERROR", f"实时预览开流失败：{info.get('detail')}")
                self.stitch_panel.set_preview_status("开流失败", "err")
                self.stitch_panel.set_live_preview(False)
            return

        if name == "preview_grab":
            self._on_live_frame(result)
            return

        if name in ("preview_close", "scan_release"):
            return

        # grab / grab_auto（①页：带板和检出叠加）
        result = result if isinstance(result, dict) else {}
        self._auto_fail_logged = False
        files = result.get("files") or []
        detect = result.get("detect") or {}
        if not (name == "grab" or self.connection_panel.chk_auto_preview.isChecked()):
            return

        shown = detect.get("overlay") or (files[0] if files else None)
        if shown:
            pixmap = QPixmap(str(shown))
            if not pixmap.isNull():
                self.connection_panel.set_preview(pixmap)

        meta = result.get("meta") or {}
        intr = meta.get("color_intrinsics") or {}
        size = meta.get("color") or {}
        if intr:
            self.connection_panel.set_intrinsics_text(
                f"内参：fx={float(intr.get('fx', 0)):.1f} fy={float(intr.get('fy', 0)):.1f} "
                f"cx={float(intr.get('ppx', 0)):.1f} cy={float(intr.get('ppy', 0)):.1f}"
                f"（{size.get('w', '?')}×{size.get('h', '?')}）"
            )
        if detect.get("ok"):
            self.connection_panel.set_detect_text(
                f"板检出：✔ {detect.get('corners')}/{detect.get('inner')} 角点"
                f"（ArUco 码 {detect.get('markers')}）")
        else:
            self.connection_panel.set_detect_text(
                f"板检出：✖ {detect.get('message', '未检出')}")

        self.connection_panel.set_preview_status(time.strftime("已抓图 %H:%M:%S"), "ok")
        if name == "grab" and files:
            self.log("INFO", f"已抓图：{Path(files[0]).name} · {detect.get('message', '')}")

    def _on_camera_failed(self, name: str, message: str) -> None:
        if name == "probe":
            self.connection_panel.set_preview_status("相机检测失败", "err")
            self.log("ERROR", f"相机检测失败：{message}")
        elif name == "grab":
            self.connection_panel.set_preview_status("抓图失败", "err")
            self.log("ERROR", f"抓图失败：{message}")
        else:  # grab_auto：失败只提示一次，避免每 3 秒刷屏
            if not self._auto_fail_logged:
                self._auto_fail_logged = True
                if self.connection_panel.chk_auto_preview.isChecked():
                    self.connection_panel.set_preview_status("自动预览失败", "err")
                if self.stitch_panel.live_preview():
                    self.stitch_panel.set_preview_status("预览失败", "err")
                self.log("WARN", f"预览抓图失败（后续失败将静默）：{message}")

    # ------------------------------------------------------------ 基准位姿
    def _do_capture_mark_pose(self, params: dict) -> None:
        pose = (self._state or {}).get("pose")
        joints = (self._state or {}).get("joint")
        if not pose:
            self.log("WARN", "还没有位姿数据 —— 先连接机械臂并等状态刷新")
            return
        self._baseline_pose_sdk = [float(v) for v in pose]
        self._baseline_pose = units.pose_to_display(self._baseline_pose_sdk)
        text = units.format_pose(self._baseline_pose_sdk)
        if joints:
            text += "\n关节(°)：" + "  ".join(f"{float(v):+7.1f}" for v in joints)
        self.connection_panel.set_baseline(text)
        self.log("INFO", f"已记录基准位姿：{units.format_pose(self._baseline_pose_sdk)}")

    # ============================================================ ② 采集（阶段 D）
    # 一轮采集 = 「走位 → 停稳 → 抓帧 → 检测 → 存盘」的长流程，跑在独立的
    # CaptureWorker 线程里；本节的函数只负责起停、转发热点信号、以及采集期间
    # 挡住会动机械臂的其它操作。
    def _capture_running(self) -> bool:
        """采集线程是否还在跑。

        不要用 ``self._capture_worker is None`` 判断：``finished`` 信号是在
        ``run()`` 末尾发出的，收到信号时线程可能还没真正退出。
        """
        return self._capture_worker is not None and self._capture_worker.isRunning()

    def _guard_capture(self, action: str) -> bool:
        """采集进行中挡住会动机械臂 / 断链路的操作。返回 ``True`` = 已挡住。"""
        if self._capture_running():
            self.log("WARN", f"采集进行中，已忽略：{action}（要手动操作请先「中止采集」）")
            return True
        if self._stitch_running():
            self.log("WARN", f"④页拼接采图进行中，已忽略：{action}（等它跑完再操作）")
            return True
        return False

    def _ensure_session(self, settings, *, fresh: bool):
        """取（或新建）采集会话目录。

        ``fresh=True``（自动采集）总是新建 —— 一轮标定一个会话，事后复盘不会
        把两次实验的数据混在一个目录里；手动单点采集则复用当前会话（补几个样本）。
        """
        from calib.dataset import SessionWriter

        if not fresh and self._session is not None:
            return self._session

        session = SessionWriter(
            meta={
                "robot": {"address": self.client.address, **self._robot_info},
                "settings": settings.to_dict(),
                "baseline_pose": self._baseline_pose_sdk,
                "baseline_pose_display": self._baseline_pose,
            },
            on_log=lambda level, message: self.log(level, message),
        )
        self._session = session
        self.capture_panel.set_session(str(session.directory))
        self.log("INFO", f"采集会话目录：{session.directory}")
        return session

    def _start_capture_job(self, params: dict, *, manual: bool, pose=None) -> None:
        """建 runner + worker 并启动（自动 N 点 / 手动单点共用）。"""
        from calib.capture import CaptureRunner, CaptureSettings
        from calib.capture_worker import CaptureWorker

        # 采集与实时预览不能同时开：同一个 D405，两边各自 pipe.start() 会互相抢设备
        self._pause_previews()  # 采完自动恢复

        settings = CaptureSettings.from_params(params)
        settings.speed = self.motion_bar.speed_percent()  # 走位速度取急停条上的倍率
        session = self._ensure_session(settings, fresh=not manual)
        if pose:
            session.update_meta(
                baseline_pose=[float(v) for v in pose],
                baseline_pose_display=units.pose_to_display([float(v) for v in pose]),
            )

        runner = CaptureRunner(
            settings=settings,
            camera=self._camera_client(),
            writer=session,
            robot=self.client if self.client.connected else None,
            on_event=None,  # 事件出口由 CaptureWorker 接管
        )
        if manual:
            def job() -> dict:  # noqa: D401 - 交给线程跑
                return runner.run_manual(pose=pose)
        else:
            def job() -> dict:
                return runner.run_auto(pose)

        worker = CaptureWorker(runner, job, parent=self)
        worker.log.connect(self.log)
        worker.state.connect(self._on_capture_state)
        worker.progress.connect(self._on_capture_progress)
        worker.sample.connect(self._on_capture_sample)
        worker.finished.connect(self._on_capture_finished)
        worker.failed.connect(self._on_capture_failed)
        self._capture_worker = worker

        self.capture_panel.set_busy(True)
        if manual:
            self.capture_panel.set_step("手动单点采集：抓帧 → 检测 → 存盘 …", "run")
            self.capture_panel.set_preview_status("手动采集中 …", "warn")
        else:
            self.capture_panel.reset_run()
            self.capture_panel.set_progress({"done": 0, "failed": 0, "retries": 0,
                                             "skipped": 0, "target": settings.target})
            self.log("INFO", f"开始自动采集：{settings.describe()}")
            self.log("INFO", "基准位姿（随机中心）：" + units.format_pose(list(pose)))
            self.log("INFO", "提示：中途要停就点「中止」（在点位之间生效）；"
                             "要立刻停住机械臂按 Esc 急停")
        worker.start()

    def _do_capture_start(self, params: dict) -> None:
        if self._capture_running():
            self.log("WARN", "采集已经在跑了（要重来请先「中止」）")
            return
        if self._stitch_running():
            self.log("WARN", "④页拼接采图正在用相机 —— 等它跑完再开始②页采集")
            return
        if not self.client.connected:
            self.log("WARN", "自动采集：机械臂未连接")
            return
        if self._arm_powered is not True:
            self.log("WARN", "自动采集：机械臂未使能 —— 先在①页上电")
            return
        if self._dragging:
            self.log("WARN", "自动采集：正在拖动示教 —— 先点「停止拖动示教」")
            return

        if params.get("use_current_as_base"):
            pose = (self._state or {}).get("pose")
            if not pose:
                self.log("WARN", "自动采集：还没读到当前位姿，稍等一秒再点")
                return
        else:
            pose = self._baseline_pose_sdk
            if not pose:
                self.log("WARN", "自动采集：还没有基准位姿 —— 先拖到理想位置点「记录基准位姿」，"
                                 "或勾选「用开始采集那一刻的位姿作基准」")
                return
        self._start_capture_job(params, manual=False, pose=[float(v) for v in pose])

    def _do_capture_mark_current(self, params: dict) -> None:
        """手动单点采集：不动机械臂，就地抓帧 + 检测 + 存盘。"""
        if self._capture_running():
            self.log("WARN", "采集进行中，等这一轮跑完再点手动采集")
            return
        if self._stitch_running():
            self.log("WARN", "④页拼接采图正在用相机 —— 等它跑完再点手动采集")
            return
        if self._dragging:
            self.log("WARN", "手动单点采集：正在拖动示教 —— 先停止拖动（手在动，抓出来是糊的）")
            return
        pose = (self._state or {}).get("pose")
        if not pose and self.client.connected:
            self.log("WARN", "手动单点采集：还没读到当前位姿，稍等一秒再点")
            return
        if not pose:
            self.log("WARN", "手动单点采集：机械臂未连接 —— 本次只验证「抓图+检测+存盘」链路，"
                             "样本没有位姿、不能参与标定")
        self._start_capture_job(params, manual=True,
                                pose=[float(v) for v in pose] if pose else None)

    def _do_capture_pause(self, params: dict) -> None:
        if not self._capture_running():
            self.log("WARN", "没有正在跑的采集")
            return
        runner = self._capture_worker.runner
        paused = not runner.paused
        self._capture_worker.request_pause(paused)
        self.capture_panel.set_paused(paused)
        self.log("WARN" if paused else "INFO",
                 "采集已暂停：当前点位跑完就停（抓帧/走位途中不会中断）" if paused
                 else "采集已继续")

    def _do_capture_abort(self, params: dict) -> None:
        if not self._capture_running():
            self.log("WARN", "没有正在跑的采集")
            return
        self._capture_worker.abort("用户中止")
        self.log("WARN", "已请求中止采集：当前点位跑完就停；"
                         "要**立刻**停住机械臂请按 Esc 或点急停")

    # ------------------------------------------------------------ 采集信号
    def _on_capture_state(self, text: str, level: str) -> None:
        self.capture_panel.set_step(text, level)

    def _on_capture_progress(self, data: dict) -> None:
        self.capture_panel.set_progress(data)

    def _on_capture_sample(self, data: dict) -> None:
        self.capture_panel.set_sample(data)
        overlay = data.get("overlay")
        if overlay:
            pixmap = QPixmap(str(overlay))
            if not pixmap.isNull():
                self.capture_panel.set_preview(pixmap)

        status = str(data.get("status") or "")
        message = str(data.get("message") or "")
        if status == "ok":
            self.capture_panel.set_preview_status("已存盘", "ok")
        elif status == "warn":
            self.capture_panel.set_preview_status("无位姿（仅验证链路）", "warn")
        elif status == "retry":
            self.capture_panel.set_preview_status(f"重试：{message}", "warn")
        elif status == "fail":
            self.capture_panel.set_preview_status(f"失败：{message}", "err")

    def _on_capture_finished(self, summary: dict) -> None:
        worker = self._capture_worker
        if worker is not None and worker.isRunning():
            # finished 是在 run() 末尾发出的：等线程真正退出，后面 isRunning() 才可信
            worker.wait(3000)
        self._resume_previews()

        done = int(summary.get("done") or 0)
        target = int(summary.get("target") or 0)
        status = str(summary.get("status") or "")
        reason = str(summary.get("reason") or "")
        manual = str(summary.get("mode") or "") == "manual"
        counts = (f"成功 {done} · 失败 {int(summary.get('failed') or 0)} · "
                  f"重试 {int(summary.get('retries') or 0)} · 跳过 {int(summary.get('skipped') or 0)}")

        self.capture_panel.set_busy(False)
        if status == "finished" and manual:
            self.capture_panel.set_step("手动单点采集完成（见样本列表）", "done")
            self.log("INFO", f"手动单点采集完成：pose_{int(summary.get('index') or 0):03d}")
        elif status == "finished":
            self.capture_panel.set_step(f"采集完成（目标 {target}）：{counts}", "done")
            self.capture_panel.set_preview_status("采集完成", "ok")
            self.log("INFO", f"自动采集完成：{counts}")
            if self._session is not None:
                self.log("INFO", f"样本目录：{self._session.directory / 'samples'}"
                                 "（可直接进③求解页）")
            self._do_dataset_refresh({})  # 新会话要出现在③页下拉框里
        elif status == "aborted":
            self.capture_panel.set_step(f"已中止（已采样本保留）：{counts}", "warn")
            self.capture_panel.set_preview_status("已中止", "warn")
            self.log("WARN", f"采集已中止：{reason or counts}")
        elif status == "failed":
            label = "手动单点采集失败" if manual else "采集失败"
            self.capture_panel.set_step(f"{label}：{reason}", "error")
            self.capture_panel.set_preview_status(label, "err")
            self.log("ERROR", f"{label}：{reason or counts}")
        else:  # 理论上到不了：兜底记一条，免得静默
            self.log("INFO", f"采集结束（{status or '未知状态'}）：{counts}")

    def _on_capture_failed(self, message: str) -> None:
        if self._capture_worker is not None and self._capture_worker.isRunning():
            self._capture_worker.wait(3000)
        self._resume_previews()
        self.capture_panel.set_busy(False)
        self.capture_panel.set_step(f"采集出错：{message}", "error")
        self.capture_panel.set_preview_status("采集出错", "err")
        self.log("ERROR", f"采集出错（线程异常）：{message}")

    # ============================================================ ③ 求解（阶段 E）
    # 求解完全离线：读 calib_data/ 里的会话，解 X = T_flange←camera_optical。
    # 纯计算跑在 SolveWorker 线程里（bootstrap 50 次也要几秒），界面只画结果。
    def _solve_running(self) -> bool:
        return self._solve_worker is not None and self._solve_worker.isRunning()

    def _do_dataset_refresh(self, params: dict) -> None:
        """重扫 ``calib_data/`` 填会话下拉框（开窗、点刷新、采集结束时都调）。"""
        from calib.solver import search_sessions

        try:
            sessions = search_sessions()
        except Exception as exc:  # noqa: BLE001 - 扫描失败不该影响别的页面
            self.log("ERROR", f"扫描会话目录失败：{exc}")
            return
        self.solve_panel.set_sessions(sessions)
        self.stitch_panel.set_sessions(sessions)
        self._refresh_stitch_sessions()
        self._refresh_solve_summary()
        self._refresh_stitch_calib()
        if sessions:
            self.log("INFO", f"扫描 {config.DATA_ROOT}：{len(sessions)} 个会话"
                             f"（最新 {sessions[0]['name']} · {sessions[0]['samples']} 样本）")
        else:
            self.log("INFO", f"扫描 {config.DATA_ROOT}：还没有采集会话 —— 先去②页采一轮")

    def _refresh_solve_summary(self) -> None:
        """下拉框里当前会话的摘要（样本数 / 板 / 随机范围 / 是否已有结果）。"""
        directory = self.solve_panel.current_session()
        if not directory:
            self.solve_panel.set_summary("（calib_data 下还没有会话）")
            return

        path = Path(directory)
        total = usable = 0
        samples_dir = path / "samples"
        if samples_dir.exists():
            for item in samples_dir.iterdir():
                if not item.is_dir():
                    continue
                total += 1
                try:
                    payload = json.loads((item / "pose.json").read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001 - 半截样本不算可用
                    continue
                if payload.get("flange_pose") and payload.get("T_cam_board"):
                    usable += 1
        try:
            meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - meta 读不到也能解（只是少点溯源信息）
            meta = {}

        bits = [f"可用样本 {usable}/{total}" if usable != total else f"样本 {usable} 个"]
        board = meta.get("board") or {}
        if board.get("describe"):
            bits.append(str(board["describe"]))
        settings = meta.get("settings") or {}
        ranges = settings.get("range_mm") or []
        if len(ranges) == 3:
            bits.append(f"范围 ±{ranges[0]:g}/{ranges[1]:g}/{ranges[2]:g}mm")
        if (path / "result.json").exists():
            bits.append("已有 result.json（重解会覆盖）")
        self.solve_panel.set_summary(" · ".join(bits))

    def _do_solve_run(self, params: dict) -> None:
        if self._solve_running():
            self.log("WARN", "求解已经在跑了（等它结束）")
            return

        from calib.solver import SolverSettings
        from calib.solve_worker import SolveWorker

        directory = str(params.get("session") or self.solve_panel.current_session() or "")
        if not directory:
            self.log("WARN", "求解：还没选会话 —— 先去②页采一轮，再点「刷新」")
            return
        if not Path(directory).exists():
            self.log("WARN", f"求解：会话目录不存在：{directory}（点「刷新」重扫）")
            return

        settings = SolverSettings.from_params(params)
        self.solve_panel.set_busy(True)
        self.solve_panel.set_progress(0, "开始求解 …")
        self.log("INFO", f"开始求解 {Path(directory).name} · 方法 "
                         f"{'、'.join(settings.methods)}"
                         + ("（BA 精化）" if settings.use_ba_as_main else "（仅闭式解）")
                         + ("· 重新检出" if settings.redetect else ""))

        worker = SolveWorker(directory, settings, parent=self)
        worker.log.connect(self.log)
        worker.progress.connect(self._on_solve_progress)
        worker.solved.connect(self._on_solve_done)
        worker.failed.connect(self._on_solve_failed)
        self._solve_worker = worker
        worker.start()

    def _on_solve_progress(self, percent: int, text: str) -> None:
        self.solve_panel.set_progress(percent, text)

    def _on_solve_done(self, result) -> None:
        from calib.solver import format_result_matrix, pose_mm_deg, quaternion_xyzw

        worker = self._solve_worker
        if worker is not None and worker.isRunning():
            worker.wait(3000)  # solved 在 run() 末尾发出：等线程真退出
        self._solve_result = result
        self.solve_panel.set_validation_result(result)
        self.solve_panel.set_busy(False)

        pose = pose_mm_deg(result.X)
        quaternion = "  ".join(f"{value:+.6f}" for value in quaternion_xyzw(result.X))
        self.solve_panel.set_main_result(
            result.session,
            f"会话 {result.session} · {len(result.names)} 样本 · 主结果 {result.main_label}"
            f" · {result.created}",
            format_result_matrix(result.X), pose, quaternion)
        self.solve_panel.set_method_rows(result.method_rows())
        self.solve_panel.set_sample_rows(result.sample_rows())

        condition, text, level = result.diagnose()
        bootstrap = ""
        if result.bootstrap:
            bootstrap = (f"平移 ±{result.bootstrap['translation_norm_std_mm']:.2f}mm · "
                         f"旋转 ±{result.bootstrap['rotation_std_deg']:.2f}°"
                         f"（{result.bootstrap['ok']}/{result.bootstrap['times']} 次）")
        self.solve_panel.set_diagnose(condition, text, level, bootstrap=bootstrap)
        self.solve_panel.set_progress(100, f"完成：{result.main_label}")

        median_mm, median_deg = result.median_error()
        self.log("INFO", f"求解完成：主结果 {result.main_label} · 逐样本一致性中位 "
                         f"{median_mm:.2f}mm / {median_deg:.3f}° · 条件数 {condition}")
        self.log("INFO", "X = T_flange←camera：平移 "
                         + "  ".join(f"{value:+.1f}" for value in pose[:3]) + " mm；旋转 "
                         + "  ".join(f"{value:+.2f}" for value in pose[3:]) + " °")
        for warning in result.warnings:
            self.log("WARN", f"求解提示：{warning}")
        self.log("INFO", "下一步：保存 result.json 留档；③下方可运行离线一致性/独立新样本验证，不运动")

    def _on_solve_failed(self, message: str) -> None:
        worker = self._solve_worker
        if worker is not None and worker.isRunning():
            worker.wait(3000)
        self.solve_panel.set_busy(False)
        self.solve_panel.set_progress(0, f"求解失败：{message}")
        self.log("ERROR", f"求解失败：{message}")

    def _do_solve_save_result(self, params: dict) -> None:
        from calib.solver import save_result

        if self._solve_result is None:
            self.log("WARN", "还没有求解结果可保存")
            return
        try:
            path = save_result(self._solve_result)
        except Exception as exc:  # noqa: BLE001 - 写盘失败要看见原因
            self.log("ERROR", f"保存 result.json 失败：{exc}")
            return
        self.log("INFO", f"已保存 {path}")
        self._do_dataset_refresh({})  # 下拉框也要标成「已有结果」

    def _do_solve_export_yaml(self, params: dict) -> None:
        from calib.solver import export_yaml

        if self._solve_result is None:
            self.log("WARN", "还没有求解结果可导出")
            return
        try:
            path = export_yaml(self._solve_result)
        except Exception as exc:  # noqa: BLE001
            self.log("ERROR", f"导出 YAML 失败：{exc}")
            return
        self.log("INFO", f"已导出 {path}")

    # ============================================================ ④ 拼接采图（阶段 G）
    # 本页做两件事：① 手动采点位（彩色 + 深度 → **RGB 光轴系**点云 + 法兰位姿，落 stitch_data/）；
    # ② 按 T_base←cam = F_i · X 把所有点云拼到基座系并 3D 显示。
    # 抓图、建云、拼接全在 StitchWorker 线程里跑（开流 ~1s、23 万点建云要几百毫秒），
    # 本节的函数只负责守卫、起停与把信号画到界面上。
    def _stitch_running(self) -> bool:
        """④页线程是否还在跑（同 ``_capture_running``：不能只看 ``is None``）。"""
        return self._scan_sequence is not None or (
            self._stitch_worker is not None and self._stitch_worker.isRunning())

    def _stitch_handeye(self):
        """读当前选中的手眼结果（读不到记一条日志并返回 ``None``）。"""
        from calib.cloud import CloudError, load_handeye

        path = self.stitch_panel.current_calib()
        if not path:
            return None
        try:
            return load_handeye(path)
        except CloudError as exc:
            self.log("WARN", f"标定结果读不出来：{exc}")
            return None

    def _refresh_stitch_calib(self) -> None:
        """把下拉里当前会话的 X 摘要显示出来（换选项 / 重扫 calib_data 后调用）。"""
        from calib.cloud import CloudError, load_handeye

        path = self.stitch_panel.current_calib()
        if not path:
            self.stitch_panel.set_calib_summary(
                "（还没有可用标定结果 —— 去③页求解并保存 result.json）", "warn")
            return
        try:
            handeye = load_handeye(path)
        except CloudError as exc:
            self.stitch_panel.set_calib_summary(f"读不出 result.json：{exc}", "bad")
            return
        pose = handeye.pose_mm_deg()
        translation = "  ".join(f"{value:+.1f}" for value in pose[:3])
        rotation = "  ".join(f"{value:+.2f}" for value in pose[3:])
        self.stitch_panel.set_calib_summary(
            f"X 平移 {translation} mm · 旋转 {rotation} °\n{handeye.main_label or '—'}",
            "ok",
            tooltip=f"{handeye.summary()}\n{path}",
        )

    def _ensure_stitch_session(self, settings):
        """取（或新建）拼接会话目录 —— 与②页一样：一轮实验一个目录。

        「读取会话」读进来的旧会话会**接着用**：``resume=True`` 先载入它的 meta.json
        再合并，免得本次落盘把旧会话的相机几何 / 手眼记录冲掉（编号也继续排）。
        """
        if self._stitch_session is not None:
            return self._stitch_session
        from calib.stitch import ScanWriter

        extra = {"root": None, "name": None, "resume": False}
        meta = {"robot": {"address": self.client.address, **self._robot_info},
                "settings": settings.to_dict()}
        if self._stitch_resume_dir:
            path = Path(self._stitch_resume_dir)
            # 续采旧会话：只带目录（设置/机器人信息保留它原来记的，不覆盖）
            extra = {"root": path.parent, "name": path.name, "resume": True}
            meta = {}
        session = ScanWriter(meta=meta, on_log=lambda level, message: self.log(level, message),
                             **extra)
        self._stitch_session = session
        self.stitch_panel.set_session(str(session.directory))
        self.log("INFO", f"拼接会话目录：{session.directory}"
                         + ("（接着旧会话采：编号续排、meta 不覆盖）"
                            if self._stitch_resume_dir else "")
                         + "（点云存彩色光轴系坐标，拼接时再乘 F_i·X）")
        return session

    def _stitch_runner_for(self, settings):
        """取（或新建）执行体，并把当前设置/机械臂接上。"""
        from calib.stitch import StitchRunner

        session = self._ensure_stitch_session(settings)
        runner = self._stitch_runner
        if runner is None or runner.writer is not session:
            runner = StitchRunner(settings=settings, camera=self._camera_client(),
                                  writer=session, robot=self.client)
            self._stitch_runner = runner
        runner.settings = settings
        runner.robot = self.client if self.client.connected else None
        return runner

    def _do_stitch_mark_position(self, params):
        from calib.stitch_positions import measured
        if self._guard_capture("记录点位") or self._robot_pending or not self.client.connected:
            self.stitch_panel.set_step("请先连接机械臂，并等前一项操作结束", "warn")
            return
        self._submit("scan_position", lambda: list(measured(self.client)[0]))

    def _do_stitch_auto_capture(self, params):
        from calib.stitch import StitchSettings
        from calib.stitch_positions import ScanSequence
        from calib.stitch_worker import StitchWorker
        panel = self.stitch_panel
        if self._guard_capture("自动采图") or self.controller_owned or self._robot_pending:
            panel.set_step("机械臂正在执行其他任务，请等待结束", "warn")
            return
        if self._dragging or self._drag_resume or not self.client.connected:
            panel.set_step("请先连接机械臂并退出拖动示教", "warn")
            return
        if not params.get("confirmed") or not params.get("positions"):
            panel.set_step("请核对点位和本次运动确认", "warn")
            return
        try:
            settings = StitchSettings.from_params(params)
            settings.settle_check = True
            if not settings.auto_zero_tool:
                raise ValueError("自动采图需要开启采集前自动切零工具系")
            if not 0 < settings.depth_range_m[0] < settings.depth_range_m[1]:
                raise ValueError("请核对深度范围")
            start_index = params.get("start_index", 1)
            if start_index != 1 and not self._stitch_session_dir():
                raise ValueError("请先在④读取存有前面点位的原采图会话，再续采")
            runner = self._stitch_runner_for(settings)
            sequence = ScanSequence(runner, params["positions"], params["speed"], params["confirmed"],
                                    start_index=start_index)
            self._pause_previews()
            # An empty camera queue does not imply the in-flight preview job
            # has finished. Wait for a FIFO barrier before moving the arm.
            from threading import Event
            released = Event()
            self.camera_worker.submit("scan_release", released.set)
            def job():
                import time
                deadline = time.monotonic() + 6.
                while not released.is_set():
                    sequence.gate()
                    if time.monotonic() >= deadline:
                        raise RuntimeError("相机预览尚未释放，未走位")
                    sequence.cancelled.wait(.03)
                if getattr(self._live_stream, "opened", False):
                    raise RuntimeError("相机预览流未关闭，未走位")
                return sequence.run()
            worker = StitchWorker(runner, job, parent=self)
            worker.log.connect(self.log)
            worker.state.connect(panel.set_step)
            worker.sample.connect(self._on_stitch_sample)
            worker.progress.connect(self._on_stitch_progress)
            worker.result.connect(self._on_stitch_captured)
            worker.failed.connect(self._on_stitch_failed)
            self._stitch_worker = worker
            self._scan_sequence = sequence
            panel.set_auto_running(True)
            panel.progress.setValue(round(100 * (start_index - 1) / len(sequence.targets)))
            panel.set_step("自动采图准备中", "run")
            worker.start()
        except Exception as exc:
            self._scan_sequence = None
            panel.set_auto_running(False)
            self._resume_previews()
            panel.set_step(str(exc), "error")
            self.log("ERROR", f"自动采图未启动：{exc}")

    def _do_stitch_auto_stop(self, params):
        sequence = self._scan_sequence
        if sequence is not None:
            sequence.cancelled.set()
            self.stitch_panel.set_step("已请求停止，等待收尾", "warn")
            if sequence.moving and not self._call_now("停止自动采图", self.client.stop_now):
                self.stitch_panel.set_step("停止指令失败，请立即检查并按实体急停", "error")

    def _finish_scan(self):
        if self._scan_sequence is not None:
            self._scan_sequence = None
            self.stitch_panel.set_auto_running(False)

    def _do_stitch_capture(self, params: dict) -> None:
        """④页：就地采一个点位（不动机械臂，采完自己换位姿再来）。"""
        if self._capture_running():
            self.log("WARN", "拼接采图：②页采集正在跑 —— 等它结束（或先中止）再来")
            return
        if self._stitch_running():
            self.log("WARN", "拼接采图：上一个任务还没结束（等它跑完）")
            return
        if not self.client.connected:
            self.log("WARN", "拼接采图：机械臂未连接 —— 点位必须带法兰位姿，先去①页连接")
            return
        if self._dragging:
            # ④页是「手拖摆位 → 采一点 → 再拖」的节奏：默认自动停拖，采完再恢复柔顺
            if not self.stitch_panel.drag_auto_pause():
                self.log("WARN", "拼接采图：正在拖动示教 —— 先点「停止拖动」，"
                                 "或勾上「采集时自动暂停拖动（采完恢复）」")
                return
            if self._call_now("暂停拖动示教", self.client.stop_drag_teach):
                self._set_dragging(False)
                self._drag_resume = True
                self.log("INFO", "采集前已暂停拖动示教（手臂变刚性，免得点云拖影）"
                                 "—— 采完自动恢复，请保持扶着末端")
        if self._arm_powered is not True:
            self.log("WARN", "拼接采图：机械臂未使能（自重下位置可能动）—— 建议先去①页上电，"
                             "本次继续")

        from calib.stitch import StitchSettings
        from calib.stitch_worker import StitchWorker

        self._pause_previews()  # 同一个 D405：预览与采集互斥，采完自动恢复
        settings = StitchSettings.from_params(params)
        runner = self._stitch_runner_for(settings)

        worker = StitchWorker(runner, runner.capture_once, parent=self)
        worker.log.connect(self.log)
        worker.state.connect(self.stitch_panel.set_step)
        worker.sample.connect(self._on_stitch_sample)
        worker.result.connect(self._on_stitch_captured)
        worker.failed.connect(self._on_stitch_failed)
        self._stitch_worker = worker
        self.stitch_panel.set_busy(True)
        self.stitch_panel.progress.setValue(0)
        self.stitch_panel.set_preview_status("采集中 …", "warn")
        self.log("INFO", f"开始采集点位：{settings.describe()}")
        worker.start()

    def _do_stitch_stitch(self, params: dict) -> None:
        """④页：把**勾选的**样本按 F_i·X 并到基座系（纯计算，不动机械臂）。"""
        if self._stitch_running():
            self.log("WARN", "拼接：上一次任务还没结束（等它跑完）")
            return
        if self._capture_running():
            self.log("WARN", "拼接：②页采集正在跑 —— 先让它结束，免得相机/机械臂两边抢")
            return
        handeye = self._stitch_handeye()
        if handeye is None:
            self.log("WARN", "拼接：还没有可用的标定结果 —— 先在③页求解并保存 result.json，"
                             "再在④页下拉里选中它")
            return
        if self._stitch_session is None and not self._stitch_resume_dir:
            self.log("WARN", "拼接：本页还没采过点位 —— 先「采集当前点位」，"
                             "或在「采集样本」卡片里「读取」一个已有会话")
            return

        from calib.stitch import StitchSettings
        from calib.stitch_worker import StitchWorker

        settings = StitchSettings.from_params(params)
        runner = self._stitch_runner_for(settings)

        # 参与样本：界面「参与」勾选列的样本序号（None = 没传，按全部）
        available = runner.available_indices()
        raw = params.get("indices")
        if raw is not None and not list(raw):
            self.log("WARN", "拼接：一个样本都没勾 —— 在样本表的「参与」列勾上要看的样本"
                             "（或点「全选」）")
            return
        if raw is None:
            indices = list(available)
        else:
            wanted = [int(value) for value in raw]
            missing = [value for value in wanted if value not in available]
            if missing:
                self.log("WARN", "拼接：这几号样本拼不了（无位姿 / 缺点云），已跳过："
                                 + "、".join(f"{value:03d}" for value in missing))
            indices = [value for value in wanted if value in available]
            if not indices:
                self.log("WARN", "拼接：勾选的样本都拼不了（位姿/点云缺一不可）")
                return
        if not available:
            self.log("WARN", "拼接：这个会话里没有能拼的样本（位姿/点云缺一不可）")
            return

        # 勾满 = 整批拼接（落盘）；只勾一部分 = 试拼（只在内存里算，免得盖掉整批结果）
        subset = len(indices) < len(available)
        source = "lingbot" if self.stitch_panel.lingbot_enabled() else "raw"
        worker = StitchWorker(runner, lambda: runner.stitch_all(handeye, indices=indices,
                                                               save=not subset,
                                                               source=source),
                              parent=self)
        worker.log.connect(self.log)
        worker.state.connect(self.stitch_panel.set_step)
        worker.progress.connect(self._on_stitch_progress)
        worker.result.connect(self._on_stitch_stitched)
        worker.failed.connect(self._on_stitch_failed)
        self._stitch_worker = worker
        self.stitch_panel.set_busy(True)
        self.stitch_panel.progress.setValue(0)
        self.log("INFO", f"开始拼接：{len(indices)}/{len(available)} 个样本"
                         + ("（子集试拼：只在内存里显示，不落盘）" if subset
                            else "（整批：会写 stitched/merged.npz）")
                         + (" · 点云用 LingBot 优化云（缺的先生成）" if source == "lingbot"
                            else "")
                         + f" · 参与 {'、'.join(f'{v:03d}' for v in indices)}"
                         + f" · X 来自 {handeye.session}（{handeye.main_label or '—'}）"
                         + f" · {settings.describe()}")
        worker.start()

    def _do_stitch_registered(self, params: dict) -> None:
        """④页：**配准拼接** —— 裁剪盒裁切 → 多尺度 ICP + 位姿图 → 拼合显示（不落盘）。"""
        if self._stitch_running():
            self.log("WARN", "配准拼接：上一次任务还没结束（等它跑完）")
            return
        if self._capture_running():
            self.log("WARN", "配准拼接：②页采集正在跑 —— 先让它结束，免得相机/机械臂两边抢")
            return
        handeye = self._stitch_handeye()
        if handeye is None:
            self.log("WARN", "配准拼接：还没有可用的标定结果 —— 先在③页求解并保存 result.json")
            return
        if self.stitch_panel.cloud.box() is None:
            self.log("WARN", "配准拼接：还没框裁剪盒 —— 先在 3D 卡片里「编辑裁剪盒」框住工件"
                             "（配准只看框里的点：桌面/背景参与进去会把 ICP 带偏）")
            return
        if self._stitch_session is None and not self._stitch_resume_dir:
            self.log("WARN", "配准拼接：本页还没采过点位 —— 先「采集当前点位」，"
                             "或在「采集样本」卡片里「读取」一个已有会话")
            return
        indices = [int(value) for value in (params.get("indices") or [])]
        if len(indices) < 2:
            self.log("WARN", f"配准拼接：至少勾 2 个样本（现在勾了 {len(indices)} 个）—— "
                             "配准需要样本之间**有重叠**")
            return

        from calib import register
        from calib.stitch import StitchSettings
        from calib.stitch_worker import StitchWorker

        settings = StitchSettings.from_params(params)
        reg_settings = register.RegisterSettings.from_params(params)
        runner = self._stitch_runner_for(settings)
        source = "lingbot" if self.stitch_panel.lingbot_enabled() else "raw"
        worker = StitchWorker(runner, lambda: runner.stitch_registered(
            handeye, indices=indices, roi_mm=params.get("roi_mm"), settings=reg_settings,
            source=source, on_pair=self._echo_pair_result),
            parent=self)
        worker.log.connect(self.log)
        worker.state.connect(self.stitch_panel.set_step)
        worker.progress.connect(self._on_stitch_progress)
        worker.result.connect(self._on_stitch_registered)
        worker.failed.connect(self._on_stitch_failed)
        self._stitch_worker = worker
        self.stitch_panel.set_busy(True)
        self.stitch_panel.progress.setValue(0)
        box = params.get("roi_mm") or [[0] * 3, [0] * 3]
        self.log("INFO", f"开始配准拼接：{len(indices)} 个样本"
                         + (" · 点云用 LingBot 优化云（缺的先生成）" if source == "lingbot"
                            else "")
                         + f" · 参与 {'、'.join(f'{value:03d}' for value in indices)}"
                         + " · 裁剪盒 " + "  ".join(
                             f"{name} {low:+.0f}~{high:+.0f}"
                             for name, low, high in zip("XYZ", box[0], box[1])) + " mm"
                         + f" · X 来自 {handeye.session}（{handeye.main_label or '—'}）")
        self.log("INFO", f"配准参数：{reg_settings.describe()}")
        self.log("INFO", "配准逐对结果（含被丢弃边的真实原因与配准前后贴合度）会同步打印到"
                         "启动本程序的终端（[配准] 前缀）")
        worker.start()

    def _on_stitch_registered(self, summary) -> None:
        """配准拼接完成：3D 显示 + 按样本着色自动存档对比 PLY + 把配准诊断写进日志。"""
        worker = self._stitch_worker
        if worker is not None and worker.isRunning():
            worker.wait(3000)
        self._stitch_result = summary
        self._stitch_result_kind = "registered"
        source = str(summary.get("cloud_source") or "raw")
        self._stitch_last = {
            "kind": "merged", "mode": "registered",
            "indices": [int(value) for value in (summary.get("indices") or [])],
            "poses": (summary.get("registration") or {}).get("poses_m"),
            "variants": {source: summary},
        }
        self.stitch_panel.set_busy(False)
        self.stitch_panel.progress.setValue(100)

        used = len(summary["per_sample"])
        total = int(summary.get("total_available") or used)
        info = dict(summary.get("registration") or {})
        median_mm = float(info.get("median_mm") or 0.0)
        median_deg = float(info.get("median_deg") or 0.0)
        names = list(summary.get("names") or [])
        fallback = not info.get("edges")
        tail = "（没有可信的边 → 沿用机械臂位姿 = 直接拼接）" if fallback else ""
        suffix = " · LingBot 优化云" if source == "lingbot" else ""
        self.stitch_panel.show_cloud(summary["xyz"], summary["rgb"], summary["sample_ids"],
                                     note=f"配准拼接 {used}/{total} 个样本"
                                          f"（中位修正 {median_mm:.2f}mm{tail}）{suffix}")
        self.stitch_panel.set_color_mode("sample")
        self.stitch_panel.set_counters(used, int(summary["points"]))
        saved_path = self._auto_save_registered_ply(summary)
        size = summary["size_m"] * 1000.0
        self.stitch_panel.set_step(
            f"配准拼接完成{tail}：{used}/{total} 个样本 · {int(summary['points']):,} 点 · "
            f"包围盒 {size[0]:.0f}×{size[1]:.0f}×{size[2]:.0f} mm · "
            f"中位修正 {median_mm:.2f}mm / {median_deg:.3f}° · "
            + ("已自动存档对比 PLY" if saved_path is not None
               else "自动存档失败（见日志）"), "done")

        # 终端同步一行总结（逐对结果在跑的时候已打过；没接终端时 print 是空操作）
        print(f"[配准] 完成：{used}/{total} 个样本 · 采纳 {len(info.get('edges') or [])} 条 / "
              f"丢弃 {len(info.get('dropped') or [])} 条 · "
              f"中位修正 {median_mm:.2f}mm/{median_deg:.3f}°", flush=True)

        def label(index: int) -> str:
            return names[index] if 0 <= index < len(names) else f"#{index + 1}"

        for record in info.get("edges", []):
            self.log("INFO", f"  边 {label(record['i'])}–{label(record['j'])}"
                             f"（{record['kind']}）：fit {record['fitness']:.3f} · "
                             f"rmse {record['rmse_mm']:.2f}mm · "
                             f"相对机械臂初值改 {record['fix_mm']:.2f}mm/"
                             f"{record['fix_deg']:.3f}°")
        from calib import register

        for record in info.get("dropped", []):
            # 真实原因 + 真实结果：修正量闸拦下的边也要带出 ICP 想改多少、改完贴不贴
            self.log("WARN", f"  丢弃的边 {label(record['i'])}–{label(record['j'])}："
                             f"{record.get('reason') or '原因未记录'}"
                             f" · fit {record['fitness']:.3f}"
                             f" · rmse {record['rmse_mm']:.2f}mm"
                             f" · ICP 修正 {record['fix_mm']:.2f}mm/{record['fix_deg']:.3f}°"
                             + register.plane_tail(record))
        for item in info.get("corrections", []):
            if item.get("touched"):
                self.log("INFO", f"  样本 {item['name']}：位姿修正 {item['mm']:.2f}mm / "
                                 f"{item['deg']:.3f}°（相对机械臂+手眼给出的位置）")
        if info.get("isolated"):
            self.log("WARN", "  这些样本没有一条达标的边，**继续用机械臂位姿**："
                             + "、".join(str(name) for name in info["isolated"]))
        if info.get("unusable"):
            for item in info["unusable"]:
                self.log("WARN", f"  {item['name']} 没参与配准：{item['reason']}"
                                 "（想让它参与就把裁剪盒挪到它拍到的地方）")
        pair = info.get("overlap") or {}
        if pair.get("arm_mm") is not None and pair.get("icp_mm") is not None:
            arm_mm, icp_mm = float(pair["arm_mm"]), float(pair["icp_mm"])
            if icp_mm < arm_mm - 0.5:
                self.log("INFO", f"  配对贴合度（相邻对中位·点到局部平面）：机械臂位姿 "
                                 f"{arm_mm:.2f}mm → 配准后 {icp_mm:.2f}mm（变好 "
                                 f"{arm_mm - icp_mm:.2f}mm）")
            else:
                self.log("WARN", f"  配对贴合度：机械臂位姿 {arm_mm:.2f}mm → 配准后 "
                                 f"{icp_mm:.2f}mm —— **没变好**：机械臂+手眼给出的位姿已经和 "
                                 "ICP 能到的水平一样，别把修正量当精度提升；想看配准真本事，"
                                 "把裁剪盒贴着有角/棱/孔的部位框紧再看")
        if (median_mm > config.STITCH_REG_WARN_FIX_MM
                or median_deg > config.STITCH_REG_WARN_FIX_DEG):
            self.log("WARN", f"  中位修正 {median_mm:.1f}mm / {median_deg:.2f}° 远大于手眼标定的"
                             "残差量级（通常只有几 mm）—— 按「ICP 可能滑了」处理："
                             "要修就先把裁剪盒贴着有角/棱/孔的部位框紧，或者直接用"
                             "「直接拼接」的机械臂位姿")
        overlap = summary.get("overlap")
        if overlap:
            self.log("INFO", f"  重叠贴合度抽查：样本间最近邻中位 {overlap['median_mm']:.2f}mm"
                             "（下界是采样间距）")
        self.log("INFO", "配准结果不写 stitched/merged.npz（整批落盘归「直接拼接」）；"
                         + ("上面那份对比 PLY 只保留裁剪盒内、一个样本一种颜色（与 3D 图例同款）、"
                            "文件名带算法与时间戳，多趟互不覆盖；" if saved_path is not None
                            else "")
                         + "想要相机原色就点「导出 PLY」→ stitched/registered.ply；"
                           "想和机械臂那套对比就再点一次「直接拼接」")

    def _echo_pair_result(self, record: dict) -> None:
        """把每条「做了配准」的边同步打印到启动终端的 stdout（与 ``-v`` 无关）。

        「配准拼接」在 worker 线程里跑，这里就在 worker 线程 print —— 只写 stdout、
        不碰控件，安全；flush 保证边跑边看。行文案与 GUI 报告共用
        :func:`calib.register.describe_edge`（含被丢弃边的真实原因与配准前后贴合度）。
        """
        from calib import register

        try:
            print(f"[配准] {register.describe_edge(record)}", flush=True)
        except Exception:  # noqa: BLE001 - 终端打印失败不能打断配准
            pass

    def _auto_save_registered_ply(self, summary) -> Optional[Path]:
        """「配准拼接」跑完自动存一份**按样本着色 · 只留裁剪盒（ROI）内**的对比 PLY。

        与「导出 PLY」的分工：这份用 3D 视图同款「按样本着色」调色板（一个样本一种颜色）、
        **盒外点不写入**（ROI 取本次配准的 ``registration.roi_m``，与配准 / 「盒内 k/N」同一口径），
        写 ``stitched/registered_<算法键>[_lingbot]_<时间戳>.ply``，换算法 / 换点云来源 /
        重跑都各存各的文件，直接就能并排比较；「导出 PLY」仍按相机原色写整云
        ``stitched/registered.ply``。

        :returns: 落盘路径；没有会话目录或写盘失败时返回 ``None``（原因写日志，不打断显示）。
        """
        directory = str(self._stitch_session.directory) if self._stitch_session is not None \
            else str(self._stitch_resume_dir or "")
        if not directory:
            self.log("WARN", "配准结果自动存档跳过：没有会话目录")
            return None
        info = dict(summary.get("registration") or {})
        algorithm = str(info.get("algorithm") or "").strip() or "unknown"
        source = str(summary.get("cloud_source") or "raw")
        name = (f"registered_{algorithm}"
                + ("_lingbot" if source == "lingbot" else "")
                + f"_{time.strftime('%Y%m%d_%H%M%S')}.ply")
        target = Path(directory) / "stitched" / name
        roi_note = ""
        try:
            import numpy as np

            from calib import cloud, register
            from utils import cloud_render

            xyz = np.asarray(summary["xyz"])
            ids = np.asarray(summary.get("sample_ids"), dtype=np.int32).reshape(-1)
            rgb = None
            if ids.size and ids.shape[0] == xyz.shape[0]:
                # 调色板按**裁剪前**的原始样本号算：裁完颜色不会串位（盒内没点的样本只是不出现）
                palette = cloud_render.sample_palette(int(ids.max()) + 1)
                rgb = palette[ids % palette.shape[0]]   # 与 3D 视图「按样本着色」同一套颜色
            total = int(xyz.shape[0])
            roi = info.get("roi_m")
            if roi and total:
                # 只留裁剪盒（ROI）内的点 —— 与配准/「盒内 k/N」同一口径（cloud.box_mask）
                low, high = [np.asarray(part, dtype=np.float64).reshape(3)
                             for part in roi[:2]]
                mask = cloud.box_mask(xyz, low, high)
                xyz = xyz[mask]
                rgb = None if rgb is None else rgb[mask]
                kept = int(xyz.shape[0])
                roi_note = f" · 裁剪盒内 {kept:,}/{total:,} 点"
                if kept == 0:
                    self.log("WARN", "配准结果自动存档：裁剪盒内 0 点（盒子挪走了？）—— 仍写空文件")
            else:
                roi_note = " · 没拿到裁剪盒，保留整云"
                self.log("WARN", "配准结果自动存档：结果里没有裁剪盒（roi_m）—— 本次保留整云")
            path = cloud.save_ply(target, xyz, rgb)
        except Exception as exc:  # noqa: BLE001 - 存档失败不能盖掉已经跑完的配准结果
            self.log("ERROR", f"配准结果自动存档失败：{exc}")
            return None
        size_mb = path.stat().st_size / 1024.0 / 1024.0
        label = register.ALGORITHM_LABELS.get(algorithm, algorithm)
        names = [str(value) for value in (summary.get("names") or [])]
        color_note = ""
        if names:
            legend = "、".join(f"{index + 1}→{value}"
                              for index, value in enumerate(names[:8]))
            color_note = f" · 颜色 = 参与顺序 {legend}" + (" …" if len(names) > 8 else "")
        self.log("INFO", f"配准结果已自动存档（按样本着色 · 只留裁剪盒内）：{path}"
                         f"（{size_mb:.1f} MB · {label}"
                         + (" · LingBot 优化云" if source == "lingbot" else "")
                         + roi_note + color_note + "）")
        return path

    def _do_stitch_export_ply(self, params: dict) -> None:
        """把最近一次拼接结果写成 PLY（给 MeshLab / CloudCompare 看）。

        文件名跟着结果来：配准拼接 - ``registered.ply``；整批直接拼接 - ``merged.ply``；
        子集试拼 - ``merged_subset_001-003.ply``（子集不落盘，导出文件更不能盖掉整批结果）。
        """
        if self._stitch_result is None:
            self.log("WARN", "还没有拼接结果可导出（先点「直接拼接」或「配准拼接」）")
            return
        directory = str(self._stitch_session.directory) if self._stitch_session is not None \
            else str(self._stitch_resume_dir or "")
        if not directory:
            self.log("WARN", "没有会话目录 —— 先采几个点位")
            return
        from calib import cloud

        indices = [int(value) for value in (self._stitch_result.get("indices") or [])]
        total = int(self._stitch_result.get("total_available") or len(indices))
        if self._stitch_result_kind == "registered":
            name = "registered.ply"
        elif not indices or len(indices) >= total:
            name = "merged.ply"
        else:
            name = "merged_subset_" + "-".join(f"{value:03d}" for value in indices) + ".ply"
        target = Path(directory) / "stitched" / name
        try:
            path = cloud.save_ply(target, self._stitch_result["xyz"], self._stitch_result["rgb"])
        except Exception as exc:  # noqa: BLE001 - 写盘失败要看见原因
            self.log("ERROR", f"导出 PLY 失败：{exc}")
            return
        size_mb = path.stat().st_size / 1024.0 / 1024.0
        kind = "配准拼接" if self._stitch_result_kind == "registered" else "直接拼接"
        source = str(self._stitch_result.get("cloud_source") or "raw")
        self.log("INFO", f"已导出 {path}（{size_mb:.1f} MB · binary PLY · 基座系 · 单位米 · "
                         f"{kind} · 本次 {len(indices)}/{total} 个样本"
                         + (" · LingBot 优化云" if source == "lingbot" else "") + "）")
        if self._stitch_result_kind == "direct" and len(indices) < total:
            self.log("INFO", "注意：这是**子集**试拼的结果（没写 merged.npz）；"
                             "要把整批存成 merged.* 就勾上全部能拼的样本再拼一次")

    def _do_stitch_new_session(self, params: dict) -> None:
        """换一个新目录（下一次采集从 scan_001 重新编号）。"""
        if self._stitch_running():
            self.log("WARN", "正在采集/拼接 —— 等它结束再新建会话")
            return
        self._stitch_session = None
        self._stitch_runner = None
        self._stitch_result = None
        self._stitch_last = None
        self._stitch_resume_dir = None
        self._stitch_points = 0
        self.stitch_panel.reset_samples()
        self.stitch_panel.clear_cloud()
        self.stitch_panel.set_counters(0, 0)
        self.stitch_panel.progress.setValue(0)
        self.stitch_panel.set_preview_status("空闲", "idle")
        self.stitch_panel.set_session("未创建（下一次采集时建 stitch_data/scan_<时间戳>）")
        self.stitch_panel.set_step("已新建：下一次「采集当前点位」会落到新目录", "idle")
        self.log("INFO", "拼接会话已重置：下一次采集会新建 stitch_data/scan_<时间戳>")

    def _do_stitch_read_session(self, params: dict) -> None:
        """④页：把磁盘上已有会话的样本读进表格（不重采就能勾子集试拼）。

        只读 ``scan.json``（不读点云），所以很快，直接在 GUI 线程里做。
        """
        if self._stitch_running() or self._capture_running():
            self.log("WARN", "读取会话：有任务在跑（采集/拼接）—— 等它结束再来")
            return
        from calib.stitch import StitchRunner, read_session_samples
        from ui.panels.stitch_panel import SAMPLE_COLUMNS

        directory = str(params.get("session")
                        or self.stitch_panel.current_stitch_session() or "")
        path = Path(directory)
        if not directory or not path.exists():
            self.log("WARN", f"读取会话：目录不存在（{directory or '未选'}）—— 点「刷新」重扫")
            return
        started = time.monotonic()
        rows = read_session_samples(path)
        if not rows:
            self.log("WARN", f"读取会话：{path.name} 里没有样本（samples/scan_* 一个都没）")
            return
        usable = [row for row in rows if row["status"] == "ok"]
        self.stitch_panel.load_session_rows([
            {"index": row["index"], "status": row["status"], "points": row["points"],
             "pose": row["pose"],
             "row": StitchRunner.row_for(row, len(SAMPLE_COLUMNS) - 1)}
            for row in rows])
        # 接着用这个会话：下一次采集写进它（编号续排、meta 不覆盖）
        self._stitch_session = None
        self._stitch_runner = None
        self._stitch_result = None
        self._stitch_last = None
        self._stitch_resume_dir = str(path)
        self._stitch_points = sum(int(row.get("points") or 0) for row in usable)
        self.stitch_panel.clear_cloud()
        self.stitch_panel.progress.setValue(0)
        self.stitch_panel.set_session(f"会话：{path}")
        self.stitch_panel.set_counters(len(usable), self._stitch_points)
        self.stitch_panel.set_step(
            f"已读取 {path.name}：样本 {len(rows)} 个（能拼 {len(usable)} 个）—— "
            "勾上要看的几个再点「拼接」（勾满才落盘）", "done")
        self.log("INFO", f"已读取会话 {path.name}：样本 {len(rows)} 个（能拼 {len(usable)}）"
                         f"· 累计点云 {self._stitch_points:,} 点"
                         f"· 耗时 {time.monotonic() - started:.2f}s")
        self.log("INFO", "子集试拼：在「参与」列勾上想看的样本 → 「拼接」→ 只在内存里显示、"
                         "不落盘；勾满全部能拼的样本才会写 stitched/merged.npz")
        if len(usable) < len(rows):
            self.log("WARN", f"有 {len(rows) - len(usable)} 个样本拼不了（无位姿 / 缺点云）—— "
                             "它们在表里勾不上，可以单独看但进不了结果")
        from calib.stitch import StitchError, load_roi

        try:
            archived = load_roi(path) is not None
        except StitchError:
            archived = False
        if archived:
            self.log("INFO", "本会话有一份 ROI 存档（roi.json）—— 想接着用那个框就点「载入 ROI」"
                             "（不会自动套）")

    def _do_stitch_refresh_sessions(self, params: dict) -> None:
        """重扫 ``stitch_data/`` 填④页的「会话」下拉框。"""
        sessions = self._refresh_stitch_sessions()
        if not sessions:
            self.log("INFO", f"扫描 {config.STITCH_ROOT}：还没有拼接会话 —— "
                             "先去④页「采集当前点位」")
            return
        newest = sessions[0]
        self.log("INFO", f"扫描 {config.STITCH_ROOT}：{len(sessions)} 个会话（最新 "
                         f"{newest['name']} · {newest['samples']} 样本 · "
                         f"能拼 {newest['usable']}）")

    def _stitch_session_dir(self):
        """当前会话目录（已采过 / 已读取的旧会话）；都没有返回 ``None``。

        ROI 存档跟着会话走，所以存/取都要先知道"现在是哪个会话"。
        """
        if self._stitch_session is not None:
            return Path(self._stitch_session.directory)
        if self._stitch_resume_dir:
            return Path(self._stitch_resume_dir)
        return None

    def _do_stitch_roi_save(self, params: dict) -> None:
        """④页：把当前裁剪盒存进本会话目录（只存 6 个数，不动点云）。"""
        from calib.stitch import save_roi

        bounds = self.stitch_panel.roi_bounds()
        if bounds is None:
            self.log("WARN", "保存 ROI：当前没有裁剪盒 —— 先「编辑裁剪盒」或「用点云填充」")
            return
        session = self._stitch_session_dir()
        if session is None:
            self.log("WARN", "保存 ROI：还没有会话目录（ROI 跟着会话存）—— "
                             "先「采集当前点位」，或在「采集样本」卡片里「读取」一个已有会话")
            return
        try:
            path = save_roi(session, bounds[0], bounds[1])
        except Exception as exc:  # noqa: BLE001 - 写盘失败要看见原因
            self.log("ERROR", f"保存 ROI 失败：{exc}")
            return
        low_mm = [float(value) * 1000.0 for value in bounds[0]]
        high_mm = [float(value) * 1000.0 for value in bounds[1]]
        size = [high_mm[index] - low_mm[index] for index in range(3)]
        self.log("INFO", f"ROI 已保存：{path}")
        self.log("INFO", "  盒（基座系 mm）"
                         + "  ".join(f"{name} {low:+.1f}~{high:+.1f}"
                                     for name, low, high in zip("XYZ", low_mm, high_mm))
                         + "  · 尺寸 " + "×".join(f"{value:.0f}" for value in size) + " mm")

    def _do_stitch_roi_load(self, params: dict) -> None:
        """④页：把本会话目录里的 ROI 存档读回来套上（**只手动**，开机/读取会话不自动套）。"""
        from calib.stitch import StitchError, load_roi, roi_path

        session = self._stitch_session_dir()
        if session is None:
            self.log("WARN", "载入 ROI：还没有会话目录（ROI 跟着会话存）—— "
                             "先「采集当前点位」，或在「采集样本」卡片里「读取」一个已有会话")
            return
        try:
            found = load_roi(session)
        except StitchError as exc:
            self.log("WARN", f"载入 ROI 失败：{exc}")
            return
        if found is None:
            self.log("WARN", f"载入 ROI：本会话还没有存档（{roi_path(session)}）—— "
                             "调好裁剪盒后点「保存 ROI」")
            return
        self.stitch_panel.apply_roi(found["low"], found["high"])
        inside, total = self.stitch_panel.cloud.box_stats()
        origin = f"（{found['created']} 存" + (f" · {found['session']}" if found["session"] else "") + "）"
        self.log("INFO", f"已载入 ROI：{found['path']}{origin}")
        if total == 0:
            self.log("INFO", "  盒先放着：现在还没有点云，拼出点云后立即生效")
        elif inside == 0:
            self.log("WARN", f"  盒内 0 / {total:,} 点 —— 这个框可能不是当前工作区的"
                             "（换过会话/机械臂动过就重新框一次吧）")
        else:
            self.log("INFO", f"  盒内 {inside:,} / {total:,} 点（裁掉了 {total - inside:,} 点）")

    def _refresh_stitch_sessions(self) -> list:
        """扫 ``stitch_data/`` 填④页会话下拉框（扫不动也不该影响别的页面）。"""
        from calib.stitch import search_sessions

        try:
            sessions = search_sessions()
        except Exception as exc:  # noqa: BLE001 - 扫描失败不该影响别的页面
            self.log("ERROR", f"扫描 {config.STITCH_ROOT} 失败：{exc}")
            return []
        self.stitch_panel.set_stitch_sessions(sessions)
        return sessions

    # ------------------------------------------------------------ ④ 采集信号
    def _on_stitch_sample(self, data: dict) -> None:
        """一个点位采完：样本表 + 计数 + 预览状态。"""
        from calib.stitch import StitchRunner
        from ui.panels.stitch_panel import SAMPLE_COLUMNS

        self.stitch_panel.set_sample({
            "index": int(data.get("index") or 0),
            "status": str(data.get("status") or "ok"),
            # 首列「参与」复选框不属数据列，所以只给 10 个数据列（面板会补首列）
            "row": StitchRunner.row_for(data, len(SAMPLE_COLUMNS) - 1),
        })
        if str(data.get("status") or "ok") == "ok":
            if self._scan_sequence is not None and data.get("color_path"):
                pixmap = QPixmap(data["color_path"])
                if not pixmap.isNull():
                    self.stitch_panel.set_preview(pixmap)
            self.stitch_panel.set_preview_status("已存盘", "ok")
        else:
            self.stitch_panel.set_preview_status("无位姿（只能单看）", "warn")
        self._stitch_points += int(data.get("points") or 0)
        self.stitch_panel.set_counters(
            self._stitch_session.count_samples() if self._stitch_session else 0,
            self._stitch_points)

    def _resume_drag_if_paused(self) -> None:
        """采完把之前暂停的拖动示教恢复 —— 用户正扶着末端，恢复后接着手推。"""
        if not self._drag_resume:
            return
        self._drag_resume = False
        if not self.client.connected or self._arm_powered is not True:
            self.log("WARN", "拖动示教未自动恢复：机械臂未连接/未使能（要接着拖请到①页开启）")
            return
        self._do_drag_start({"multi": False})
        self.log("INFO", "拖动示教已恢复（请扶稳末端再松手）")

    def _on_stitch_captured(self, result) -> None:
        """一个点位采完：显示彩色帧 + 把这一帧的点云画进 3D 框。

        勾了「LingBot 优化云」时：先立刻显示原始云（不等模型），再后台生成/加载优化云，
        完成后原地换成 LingBot 版（对应开关的「有就用、没有就生成一份」）。
        """
        worker = self._stitch_worker
        if worker is not None and worker.isRunning():
            worker.wait(3000)
        self._finish_scan()
        self.stitch_panel.set_busy(False)
        self._resume_previews()
        self._resume_drag_if_paused()

        result = result if isinstance(result, dict) else {}
        color = result.get("color")
        if color:
            pixmap = QPixmap(str(color))
            if not pixmap.isNull():
                self.stitch_panel.set_preview(pixmap)

        info = dict(result.get("cloud") or {})
        if info.get("xyz") is None:
            return
        self._stitch_last = {
            "kind": "sample",
            "result": result,
            "variants": {"raw": {"xyz": info.get("xyz"), "rgb": info.get("rgb")}},
        }
        self._render_sample(result, "raw")
        if result.get("auto_count"):
            self.stitch_panel.progress.setValue(100)
            self.stitch_panel.set_step(f"自动采图完成 · 已保存 {result['auto_count']} 个点位", "done")
        if self.stitch_panel.lingbot_enabled():
            self._start_lingbot_sample_job(result)

    def _render_sample(self, result: dict, source: str = "raw") -> None:
        """把某个已采集样本的点云画进 3D 框（``source`` 取 ``raw`` / ``lingbot`` 变体）。"""
        from calib import cloud

        info = dict(result.get("cloud") or {})
        xyz, rgb = info.get("xyz"), info.get("rgb")
        wanted = "lingbot" if str(source) == "lingbot" else "raw"
        if wanted == "lingbot":
            variant = ((self._stitch_last or {}).get("variants") or {}).get("lingbot")
            if not variant:
                self.log("WARN", "LingBot 优化云还没就绪 —— 先显示原始云")
                wanted = "raw"
            else:
                xyz, rgb = variant.get("xyz"), variant.get("rgb")
        if xyz is None:
            return
        prefix = "LingBot 优化 · " if wanted == "lingbot" else ""
        pose = result.get("pose")
        handeye = self._stitch_handeye()
        if handeye is not None and not same_wrist_camera(handeye.camera, result.get("camera")):
            mode, note = "height", prefix + "本帧（彩色光轴系：请选择这台相机的手眼结果）"
            frame = "camera"
        elif pose and handeye is not None:
            matrix = transforms.pose_to_matrix([float(value) for value in pose]) @ handeye.X
            xyz = cloud.transform(xyz, matrix)
            mode, note = "rgb", prefix + "本帧（已按 F·X 放到基座系）"
            frame = "base"                     # 基座系 —— 裁剪盒（ROI）在这一支才生效
        elif handeye is None:
            mode, note = "height", prefix + "本帧（彩色光轴系：还没选到标定结果）"
            frame = "camera"
        else:
            mode, note = "height", prefix + "本帧（彩色光轴系：这次没读到法兰位姿）"
            frame = "camera"
        self.stitch_panel.show_cloud(xyz, rgb, None, note=note, frame=frame)
        self.stitch_panel.set_color_mode(mode if rgb is not None else "height")
        self.stitch_panel.set_step(
            f"点位 {int(result.get('index') or 0):03d} 采完"
            + ("（LingBot 优化云）" if wanted == "lingbot" else "")
            + f"：{int(xyz.shape[0]):,} 点"
            "（换位姿再采，保证相邻位置有重叠）", "done")

    # ------------------------------------------------------------ LingBot 开关
    def _start_lingbot_sample_job(self, result: dict) -> None:
        """后台给刚采的样本生成/加载优化云，完成后原地换成 LingBot 版显示。"""
        if self._stitch_running():
            return
        from calib.stitch import StitchSettings
        from calib.stitch_worker import StitchWorker

        index = int(result.get("index") or 0)
        folder = Path(str(result.get("folder") or ""))
        if not folder:
            return
        settings = StitchSettings.from_params(self.stitch_panel.settings())
        lingbot_device = str(self.stitch_panel.settings().get("lingbot_device") or "auto")
        runner = self._stitch_runner_for(settings)

        def job():
            runner.ensure_lingbot([index], device=lingbot_device)
            from calib import lingbot

            data = lingbot.load_cloud(folder)
            return {"index": index, "folder": str(folder),
                    "xyz": data["xyz"], "rgb": data.get("rgb")}

        worker = StitchWorker(runner, job, parent=self)
        worker.log.connect(self.log)
        worker.state.connect(self.stitch_panel.set_step)
        worker.progress.connect(self._on_stitch_progress)
        worker.result.connect(self._on_lingbot_sample_ready)
        worker.failed.connect(self._on_lingbot_failed)
        self._stitch_worker = worker
        self.stitch_panel.set_busy(True)
        self.stitch_panel.progress.setValue(0)
        self.stitch_panel.set_preview_status("LingBot 生成中 …", "warn")
        worker.start()

    def _on_lingbot_sample_ready(self, data) -> None:
        """单个样本的优化云就绪：缓存变体 + 原地换成 LingBot 版显示。"""
        worker = self._stitch_worker
        if worker is not None and worker.isRunning():
            worker.wait(3000)
        self.stitch_panel.set_busy(False)
        self.stitch_panel.progress.setValue(100)
        self.stitch_panel.set_preview_status("LingBot 已就绪", "ok")
        info = dict(data or {})
        index = int(info.get("index") or 0)
        last = self._stitch_last or {}
        if (last.get("kind") == "sample"
                and int((last.get("result") or {}).get("index") or 0) == index):
            last.setdefault("variants", {})["lingbot"] = {
                "xyz": info.get("xyz"), "rgb": info.get("rgb")}
            self._render_sample(last.get("result") or {}, "lingbot")

    def _start_lingbot_merge_job(self, last: dict, enabled: bool) -> None:
        """合并视图切换来源：先生成缺的优化云（仅启用时），再用**上次的位姿**重拼显示。

        配准拼接复用上次 ICP 的精修位姿（``poses``）——不重跑 ICP（那要好几分钟）；
        直接拼接重算 ``F_i · X``。体素沿用上次的取值，保证两版可比。
        """
        from calib.stitch import StitchSettings
        from calib.stitch_worker import StitchWorker

        handeye = self._stitch_handeye()
        settings = StitchSettings.from_params(self.stitch_panel.settings())
        runner = self._stitch_runner_for(settings)
        indices = [int(value) for value in (last.get("indices") or [])]
        poses = last.get("poses") if last.get("mode") == "registered" else None
        source = "lingbot" if enabled else "raw"
        lingbot_device = str(self.stitch_panel.settings().get("lingbot_device") or "auto")
        anchor = next(iter((last.get("variants") or {}).values()), None)
        voxel = None if anchor is None else float(anchor.get("voxel_m") or 0.0)

        def job():
            if source == "lingbot":
                runner.ensure_lingbot(indices, device=lingbot_device)
            return runner.merge(handeye, indices, poses=poses, source=source, voxel_m=voxel)

        worker = StitchWorker(runner, job, parent=self)
        worker.log.connect(self.log)
        worker.state.connect(self.stitch_panel.set_step)
        worker.progress.connect(self._on_stitch_progress)
        worker.result.connect(self._on_lingbot_merged)
        worker.failed.connect(self._on_lingbot_failed)
        self._stitch_worker = worker
        self.stitch_panel.set_busy(True)
        self.stitch_panel.progress.setValue(0)
        worker.start()

    def _on_lingbot_merged(self, summary) -> None:
        """合并视图的来源切换完成：缓存变体 + 立刻显示。"""
        worker = self._stitch_worker
        if worker is not None and worker.isRunning():
            worker.wait(3000)
        self.stitch_panel.set_busy(False)
        self.stitch_panel.progress.setValue(100)
        last = self._stitch_last or {}
        source = str((summary or {}).get("cloud_source") or "raw")
        if last.get("kind") == "merged":
            last.setdefault("variants", {})[source] = summary
            self._show_stitch_variant(last, summary)

    def _show_stitch_variant(self, last: dict, summary: dict) -> None:
        """把某个来源的合并结果画到 3D 框（切换来源的秒切路径，同时更新导出用的结果）。"""
        self._stitch_result = summary
        self._stitch_result_kind = "registered" if last.get("mode") == "registered" else "direct"
        used = len(summary.get("per_sample") or [])
        total = int(summary.get("total_available") or used)
        source = str(summary.get("cloud_source") or "raw")
        suffix = " · LingBot 优化云" if source == "lingbot" else ""
        if last.get("mode") == "registered":
            info = dict(summary.get("registration") or {})
            note = (f"配准拼接 {used}/{total} 个样本（中位修正 "
                    f"{float(info.get('median_mm') or 0.0):.2f}mm）{suffix}")
        else:
            note = f"拼接 {used}/{total} 个样本{suffix}"
        self.stitch_panel.show_cloud(summary["xyz"], summary["rgb"], summary["sample_ids"],
                                     note=note)
        self.stitch_panel.set_color_mode("sample")
        self.stitch_panel.set_counters(used, int(summary["points"]))
        self.stitch_panel.set_step(
            f"已切换点云来源：{note}（用上次的位姿重拼显示，未落盘）", "done")
        self.log("INFO", f"点云来源已切换：{note}"
                         f"（用上次的位姿在内存里重拼，{int(summary['points']):,} 点；"
                         "「导出 PLY」导出的就是当前显示这版）")

    def _on_lingbot_failed(self, message: str) -> None:
        """LingBot 生成/重渲染失败：勾选回弹、恢复空闲，把原因写日志（不弹窗）。"""
        worker = self._stitch_worker
        if worker is not None and worker.isRunning():
            worker.wait(3000)
        self.stitch_panel.set_busy(False)
        self.stitch_panel.progress.setValue(0)
        self.stitch_panel.set_lingbot_enabled(False)
        self.stitch_panel.set_step(f"LingBot 优化云失败：{message}", "error")
        self.log("ERROR", f"LingBot 优化云失败（已切回原始云）：{message}")

    def _do_stitch_lingbot(self, params: dict) -> None:
        """④页：切换「LingBot 优化云」——重渲染当前 3D 视图（缺文件先现场生成）。

        单样本视图：秒切或先生成再换；合并视图：用上次的位姿在内存里重拼
        （直接拼接重算 F·X；配准拼接复用上次 ICP 精修位姿，不重跑 ICP）。
        没有可重渲染的视图（还没采过 / 演示数据）时只记状态，下一次采集/拼接生效。
        """
        enabled = bool(params.get("enabled"))
        if self._stitch_running():
            self.stitch_panel.set_lingbot_enabled(not enabled)
            self.log("WARN", "LingBot 优化云：有任务在跑 —— 等它结束再切（勾选已回弹）")
            return
        self.log("INFO", "点云来源："
                         + ("LingBot 优化云（样本缺 lingbot_cloud_00.npz 的会现场生成）"
                            if enabled else "原始深度云（cloud_00.npz）"))
        last = self._stitch_last or {}
        if not last or self.stitch_panel.demo_active():
            self.stitch_panel.set_step(
                "点云来源已切换 —— 下一次「采集当前点位」/「拼接」用新来源", "idle")
            return
        if last.get("kind") == "sample":
            if not enabled:
                self._render_sample(last.get("result") or {}, "raw")
                return
            if (last.get("variants") or {}).get("lingbot"):
                self._render_sample(last.get("result") or {}, "lingbot")
                return
            self._start_lingbot_sample_job(last.get("result") or {})
            return

        # ------- 合并视图：没有标定重拼不了
        if self._stitch_handeye() is None:
            self.stitch_panel.set_lingbot_enabled(not enabled)
            self.log("WARN", "LingBot 优化云：没有可用的标定结果（③页 result.json）—— "
                             "重拼合并结果需要它；先选好标定再切（勾选已回弹）")
            return
        wanted = "lingbot" if enabled else "raw"
        variant = (last.get("variants") or {}).get(wanted)
        if variant is not None:
            self._show_stitch_variant(last, variant)
            return
        self._start_lingbot_merge_job(last, enabled)

    def _on_stitch_progress(self, percent: int, text: str) -> None:
        self.stitch_panel.progress.setValue(int(percent))
        if text:
            self.stitch_panel.set_step(str(text), "run")

    def _on_stitch_stitched(self, summary) -> None:
        """拼接完成：3D 框里换成合并结果（按样本着色）。"""
        worker = self._stitch_worker
        if worker is not None and worker.isRunning():
            worker.wait(3000)
        self._stitch_result = summary
        self.stitch_panel.set_busy(False)
        self.stitch_panel.progress.setValue(100)

        used = len(summary["per_sample"])
        total = int(summary.get("total_available") or used)
        saved = bool(summary.get("saved"))
        source = str(summary.get("cloud_source") or "raw")
        suffix = " · LingBot 优化云" if source == "lingbot" else ""
        self._stitch_result_kind = "direct"
        self._stitch_last = {
            "kind": "merged", "mode": "direct",
            "indices": [int(value) for value in (summary.get("indices") or [])],
            "poses": None,
            "variants": {source: summary},
        }
        self.stitch_panel.show_cloud(summary["xyz"], summary["rgb"], summary["sample_ids"],
                                     note=f"拼接 {used}/{total} 个样本{suffix}"
                                          + ("" if saved else "（子集试拼 · 未落盘）"))
        self.stitch_panel.set_color_mode("sample")
        self.stitch_panel.set_counters(used, int(summary["points"]))
        size = summary["size_m"] * 1000.0
        self.stitch_panel.set_step(
            f"拼接完成：{used}/{total} 个样本 · {int(summary['points']):,} 点 · 包围盒 "
            f"{size[0]:.0f}×{size[1]:.0f}×{size[2]:.0f} mm（基座系）"
            + ("· 已落盘" if saved else "· 未落盘"), "done")
        overlap = summary.get("overlap")
        if overlap:
            self.log("INFO", f"重叠贴合度抽查：样本间最近邻中位 {overlap['median_mm']:.2f}mm"
                             "（下界是采样间距，不是标定误差）")
        if saved:
            self.log("INFO", f"已写 stitched/merged.npz + meta.json（cloud_source={source}）；"
                             "可以点「导出 PLY」给外部工具看")
        else:
            self.log("INFO", "这是**子集试拼**：只在内存里显示、没写盘（免得盖掉整批结果）；"
                             "换个勾选再拼就能对比；要存档就勾上全部能拼的样本重拼一次")
            self.log("INFO", "导出 PLY 会给子集另起名字（merged_subset_001-003.ply）")

    def _on_stitch_failed(self, message: str) -> None:
        worker = self._stitch_worker
        if worker is not None and worker.isRunning():
            worker.wait(3000)
        self._finish_scan()
        self.stitch_panel.set_busy(False)
        self._resume_previews()
        self._resume_drag_if_paused()
        self.stitch_panel.set_preview_status("出错", "err")
        self.stitch_panel.set_step(f"出错：{message}", "error")
        self.log("ERROR", f"④页任务失败：{message}")

    # ============================================================ 参数记忆
    # 参数值保存在项目 JSON；这里只记连接参数和用户选择的配置路径。
    def _load_settings(self) -> None:
        settings = QSettings("d405_handeye", "d405_handeye")
        lingbot_device = str(settings.value("stitch/lingbot_device", config.LINGBOT_DEVICE) or
                             config.LINGBOT_DEVICE).lower()
        if lingbot_device not in {"auto", "cpu", "cuda"}:
            lingbot_device = config.LINGBOT_DEVICE
        self.stitch_panel.combo_lingbot_device.setCurrentIndex(
            max(0, self.stitch_panel.combo_lingbot_device.findData(lingbot_device)))
        ip = str(settings.value("robot/ip", "") or "")
        port = int(settings.value("robot/port", 0) or 0)
        if ip:
            self.connection_panel.edit_ip.setText(ip)
        if port:
            self.connection_panel.spin_port.setValue(port)
        for key, edit in (("tcp_config_path", self.reference_panel.edit_tcp_config),
                          ("base_config_path", self.reference_panel.edit_base_config)):
            value = str(settings.value("reference/" + key, "") or "")
            if value and Path(value).is_file():
                edit.setText(value)

    def _save_settings(self, ip: str, port: int) -> None:
        settings = QSettings("d405_handeye", "d405_handeye")
        settings.setValue("robot/ip", ip)
        settings.setValue("robot/port", int(port))

    def _save_lingbot_device_setting(self, _index: int = -1) -> None:
        device = str(self.stitch_panel.combo_lingbot_device.currentData() or config.LINGBOT_DEVICE)
        QSettings("d405_handeye", "d405_handeye").setValue("stitch/lingbot_device", device)

    # ============================================================ ⑤ 基准点云配准与法兰轨迹
    def _do_reference_tcp_load(self, params: dict, quiet: bool = False) -> None:
        from calib import reference_registration as reference
        path = params.get("tcp_config_path") or str(config.REFERENCE_TOOL_TCP)
        try:
            data = reference.load_tool_tcp(path)
            self.reference_panel.set_tool_tcp(data)
            QSettings("d405_handeye", "d405_handeye").setValue("reference/tcp_config_path", data["path"])
            if not quiet:
                self.log("INFO", f"⑤ 工具 TCP 已载入（mm/°）：{data['pose_mm_deg']}；{data['path']}")
        except Exception as exc:
            self.log("ERROR", f"⑤ 载入工具 TCP 失败：{exc}")

    def _do_reference_tcp_save(self, params: dict) -> None:
        self._save_reference_compensation(params, only="tcp")

    def _do_reference_base_load(self, params: dict, quiet: bool = False) -> None:
        from calib import reference_registration as reference
        path = params.get("base_config_path") or str(config.REFERENCE_BASE_POSITION)
        try:
            data = reference.load_base_position(path)
            if data["enabled"] and data.get("source_cloud"):
                current_source = str(Path(params.get("source_path") or "").expanduser().resolve())
                saved_source = str(Path(data["source_cloud"]).expanduser().resolve())
                if current_source != saved_source:
                    data["enabled"] = False
                    self.log("INFO", "⑤ D405 源云与位移配置的采图源不一致，旧底盘位移已关闭")
            self.reference_panel.set_base_position(data)
            QSettings("d405_handeye", "d405_handeye").setValue("reference/base_config_path", data["path"])
            if not quiet:
                self.log("INFO", f"⑤ 底盘/Base 位移已载入：启用={data['enabled']}，XY/yaw={data['xyyaw_mm_deg']}；{data['path']}")
        except Exception as exc:
            self.log("ERROR", f"⑤ 载入底盘/Base 位移失败：{exc}")

    def _do_reference_base_save(self, params: dict) -> None:
        self._save_reference_compensation(params, only="base")

    def _save_reference_compensation(self, params: dict, only: str = "both") -> bool:
        from calib import reference_registration as reference
        try:
            # 先完整校验，防止半份参数已写入、另一半才发现无效。
            reference.TrajectorySettings.from_params(params)
            preferences = QSettings("d405_handeye", "d405_handeye")
            if only in ("tcp", "both"):
                data = reference.save_tool_tcp(
                    params.get("tcp_config_path") or config.REFERENCE_TOOL_TCP, params["tcp_pose"])
                self.reference_panel.lbl_tcp_file.setText("已保存：" + data["path"])
                preferences.setValue("reference/tcp_config_path", data["path"])
                self.log("INFO", f"⑤ 工具 TCP 已保存（mm/°）：{data['pose_mm_deg']}；{data['path']}")
            if only in ("base", "both"):
                data = reference.save_base_position(
                    params.get("base_config_path") or config.REFERENCE_BASE_POSITION,
                    bool(params.get("base_position_enabled")), params["base_position_xyyaw_mm_deg"],
                    source_path=params.get("source_path") or "")
                preferences.setValue("reference/base_config_path", data["path"])
                self.log("INFO", f"⑤ 底盘/Base 位移已保存：启用={data['enabled']}，XY/yaw={data['xyyaw_mm_deg']}；{data['path']}")
        except Exception as exc:
            self.log("ERROR", f"⑤ 保存补偿配置失败：{exc}")
            return False
        return True

    def _reference_running(self) -> bool:
        return self._reference_worker is not None and self._reference_worker.isRunning()

    def _start_reference_worker(self, worker, on_result, label: str) -> None:
        """启动⑤页一次性计算线程，并统一接进度、日志和失败处理。"""
        if self._reference_running():
            self.log("WARN", "⑤页已有任务正在运行，请等待当前任务结束")
            return
        self._reference_worker = worker
        self.reference_panel.set_busy(True)
        self.reference_panel.set_progress(0, label)
        worker.log.connect(self.log)
        worker.progress.connect(self.reference_panel.set_progress)
        worker.result.connect(on_result)
        worker.failed.connect(self._on_reference_failed)
        worker.finished.connect(lambda: self._on_reference_worker_finished(worker))
        worker.start()

    def _on_reference_worker_finished(self, worker) -> None:
        if self._reference_worker is worker:
            self._reference_worker = None
        worker.deleteLater()

    def _on_reference_failed(self, message: str) -> None:
        self.reference_panel.set_failed(message)
        self.log("ERROR", f"⑤ 基准配准/轨迹失败：{message}")

    def _reference_inputs_current(self, params: dict) -> bool:
        """防止编辑了文件框却忘记重新加载，导致拿旧点云计算。"""
        if self._reference_data is None:
            self.log("WARN", "请先在⑤页点击“加载并预览”")
            return False
        checks = (
            ("source_path", self._reference_data["source"].get("path")),
            ("reference_path", self._reference_data["reference"].get("path")),
        )
        for key, actual in checks:
            try:
                expected = str(Path(params.get(key) or "").expanduser().resolve())
                current = str(Path(actual or "").expanduser().resolve())
            except Exception:  # noqa: BLE001 - 路径提示，不该带崩界面
                expected, current = str(params.get(key) or ""), str(actual or "")
            if expected != current:
                self.log("WARN", "⑤页输入路径已修改，请先重新点击“加载并预览”")
                return False
        for name in ('source', 'reference'):
            unit = self._reference_data[name].get('requested_unit')
            if unit is not None and params.get(name + '_unit', unit) != unit:
                self.log("WARN", "⑤页点云单位已修改，请先重新点击“加载并预览”")
                return False
        return True

    def _do_reference_manual_load(self, params: dict, quiet: bool = False) -> None:
        from calib import reference_registration as reference

        path = params.get("manual_config_path") or str(config.REFERENCE_MANUAL_ALIGNMENT)
        try:
            data = reference.load_manual_alignment(path)
        except Exception as exc:  # noqa: BLE001 - 配置错误显示到 GUI
            if not quiet:
                self.log("ERROR", f"载入手动对齐配置失败：{exc}")
            return
        self.reference_panel.set_manual_alignment(data)
        if not quiet:
            state = "已启用" if data["configured"] else "未配置模板，未启用"
            self.log("INFO", f"手动对齐配置已载入（{state}）：{data['path']}")

    def _do_reference_manual_save(self, params: dict) -> None:
        from calib import reference_registration as reference

        path = params.get("manual_config_path") or str(config.REFERENCE_MANUAL_ALIGNMENT)
        matrix = params.get("T_reference_from_base_manual")
        try:
            data = reference.save_manual_alignment(
                path, matrix,
                source_path=params.get("source_path", ""),
                reference_path=params.get("reference_path", ""),
                source_roi_base_m=params.get("source_roi"),
                note="功能5手动粗对齐；D405/base → 数采/reference",
                configured=True)
        except Exception as exc:  # noqa: BLE001
            self.log("ERROR", f"保存手动对齐配置失败：{exc}")
            return
        self.reference_panel.set_manual_alignment(data)
        self.log("INFO", f"手动初值已保存：{data['path']} · "
                 "p_reference = T_reference_from_base @ p_base"
                 + (" · 已保存 base 系 ROI" if data.get("source_roi_base_m") else
                    " · 当前未保存 ROI"))

    def _do_reference_roi_save(self, params: dict) -> None:
        if params.get("source_roi") is None:
            self.log("WARN", "当前没有启用的⑤页 D405/base ROI；请先填充或编辑 ROI")
            return
        from calib import reference_registration as reference

        path = params.get("manual_config_path") or str(config.REFERENCE_MANUAL_ALIGNMENT)
        try:
            data = reference.save_manual_alignment(
                path, params.get("T_reference_from_base_manual"),
                source_path=params.get("source_path", ""),
                reference_path=params.get("reference_path", ""),
                source_roi_base_m=params.get("source_roi"),
                note="功能5 D405/base 配准 ROI",
                configured=bool(params.get("use_manual_alignment")))
        except Exception as exc:  # noqa: BLE001
            self.log("ERROR", f"保存 ROI 失败：{exc}")
            return
        self.reference_panel.set_manual_alignment(data)
        self.log("INFO", f"⑤页 D405/base ROI 已保存到：{data['path']}")

    def _do_reference_roi_load(self, params: dict) -> None:
        path = params.get("manual_config_path") or str(config.REFERENCE_MANUAL_ALIGNMENT)
        from calib import reference_registration as reference

        try:
            data = reference.load_manual_alignment(path)
        except Exception as exc:  # noqa: BLE001
            self.log("ERROR", f"载入 ROI 失败：{exc}")
            return
        if data.get("source_roi_base_m") is None:
            self.log("WARN", f"配置中没有 source_roi_base_m：{path}")
            return
        self.reference_panel.set_manual_alignment(data)
        self.log("INFO", f"已从配置恢复⑤页 D405/base ROI：{path}")

    def _invalidate_reference_registration(self):
        self._reference_registration = None
        self._reference_trajectory = None

    def _do_reference_load(self, params: dict) -> None:
        from calib import reference_registration as reference
        from calib.reference_worker import ReferenceWorker

        source_path = params.get("source_path")
        reference_path = params.get("reference_path")
        # Normal ⑤ loading owns only clouds. An explicit ⑥ trajectory import
        # loads its reference and position/pose data together in this worker.
        trajectory_path = params.get('trajectory_path') if params.get('load_reference_trajectory') else None
        if not source_path or not reference_path:
            self.log("WARN", "⑤页须选择现场点云和数采参考 Mesh 或基准云")
            return
        handeye_path = self.stitch_panel.current_calib()

        def job(progress, log):
            progress(5, "读取现场点云、采图位姿和参考数据")
            data = reference.load_inputs(
                source_path, reference_path, trajectory_path,
                source_unit=params.get("source_unit", "auto"),
                reference_unit=params.get("reference_unit", "auto"), handeye_path=handeye_path)
            log("INFO", f"⑤ 输入已加载：现场点云 {len(data['source']['xyz']):,} 点 · "
                        f"基准 {len(data['reference']['xyz']):,} 点")
            progress(100, "输入文件加载完成")
            return data

        def done(data):
            self._reference_data = data
            self._reference_registration = None
            self._reference_trajectory = None
            self.reference_panel.set_loaded(data)
            if trajectory_path:
                self.reference_panel.spin_resample.setValue(0)
            self.authoring_panel.set_loaded(data)
            if trajectory_path:
                self.reference_panel.combo_view.setCurrentIndex(self.reference_panel.combo_view.findData('reference'))
                self.reference_panel._refresh_view()
                self.tabs.setCurrentIndex(5)
                pose_note=('已读到逐点TCP姿态；可沿用原始Z方向。'
                           if data['trajectory'].get('quaternions') is not None else '仅有XYZ。')
                self.log('INFO','⑥ 轨迹与配套参考云已一起载入；'+pose_note+
                         '请在⑤对当前参考云重新配准。')

        self._start_reference_worker(
            ReferenceWorker(job, parent=self), done, "正在读取点云和轨迹 …")

    def _do_reference_register(self, params: dict) -> None:
        if not self._reference_inputs_current(params):
            return
        from calib import reference_registration as reference
        from calib.registration_document import register_with_history
        from calib.reference_worker import ReferenceWorker

        data = self._reference_data
        settings = reference.RegistrationSettings.from_params(params)
        source_roi = params.get("source_roi")
        manual = (params.get("T_reference_from_base_manual")
                  if params.get("use_manual_alignment") else None)
        initial = (self._reference_registration["T_base_from_reference"]
                   if manual is None and self._reference_registration is not None else None)
        self.log("INFO", f"⑤ 开始配准：{settings.describe()}"
                 + (" · 使用现场 ROI" if source_roi is not None else " · 从现场点云筛选有效区域")
                 + (" · 采用手动 T_reference←base 初值"
                    if manual is not None else " · 自动 FPFH 粗配准")
                 + (" · 复用当前矩阵作候选初值" if initial is not None else ""))

        def job(progress, log):
            return register_with_history(
                data, settings, output_dir=params.get("output_dir"),
                source_roi=source_roi,
                initial_transform=initial,
                manual_transform_reference_from_base=manual,
                on_progress=progress, on_log=log)

        def done(result):
            self._reference_registration = result
            self._reference_trajectory = None
            self.reference_panel.set_registration(result)
            self.authoring_panel.set_registration(result)
            metric = result.get("metrics") or {}
            if not reference.registration_fit_passed(metric):
                self.log("WARN", "⑤ 当前配准的重叠或几何约束不足，请检查双色叠加并核对粗对齐")
            for name in ("T_reference_from_base", "T_base_from_reference"):
                matrix = result[name]
                self.log("INFO", f"⑤ 已得到 {name}：\n" +
                         "\n".join("  " + " ".join(f"{value:+.8f}" for value in row)
                                    for row in matrix))

        self._start_reference_worker(
            ReferenceWorker(job, parent=self), done,
            "正在按手动初值检查重叠区域 …" if manual is not None
            else "正在做 FPFH 粗配准 …")

    def _do_reference_generate(self, params: dict) -> None:
        if not self._reference_inputs_current(params):
            return
        if self._reference_registration is None:
            self.log("WARN", "请先完成⑤页点云配准，再生成法兰轨迹")
            return
        paths = params.get("paths_reference") or []
        if not any(len(item) for item in paths):
            self.log("WARN", "基准轨迹为空：请导入 POLY/TCP JSON 或在基准云上点选")
            return
        from calib import reference_registration as reference
        from calib.reference_worker import ReferenceWorker

        settings = reference.TrajectorySettings.from_params(params)
        if not self._save_reference_compensation(params):
            return

        def job(progress, log):
            if settings.orientation_mode == "base_negative_z":
                progress(10, "按轨迹切向生成法兰姿态，Z 固定朝 Base -Z")
            elif settings.orientation_mode == "original_tcp_z":
                progress(10, "沿用原始TCP Z轴，按配准/当前Base/TCP计算法兰")
            elif settings.orientation_mode == "edited_tcp":
                progress(10, "保留完整TCP姿态，按配准/当前Base/TCP计算法兰")
            else:
                progress(10, "估计轨迹点的局部表面法向")
            reference_points, _ = reference.registration_reference_view(
                self._reference_data["reference"], self._reference_registration)
            outcome = reference.build_flange_trajectory(
                paths, reference_points,
                self._reference_registration["T_base_from_reference"],
                settings=settings, reference_quaternions=params.get("reference_quaternions"))
            direction = {"base_negative_z": "法兰 Z=Base -Z",
                         "surface_normal": "工具 Z=局部表面法向",
                         "original_tcp_z": "沿用原始TCP Z",
                         "edited_tcp": "保留完整TCP姿态"}[settings.orientation_mode]
            log("WARN", f"已生成 {outcome['count']} 个几何法兰位姿（{direction}）；"
                        "执行前仍需 IK、关节限位、碰撞、速度及 TCP 校验")
            log("INFO", f"补偿已应用一次：TCP={params['tcp_pose']} mm/°；"
                        f"底盘位移启用={settings.base_position_enabled}，"
                        f"XY/yaw={params['base_position_xyyaw_mm_deg']} mm/°")
            progress(100, "法兰轨迹生成完成")
            return outcome

        def done(result):
            self._reference_trajectory = result
            self.reference_panel.set_trajectory(result)
            self.authoring_panel.set_generated(result)
            self.tabs.setCurrentIndex(5)

        self._start_reference_worker(
            ReferenceWorker(job, parent=self), done, "正在生成法兰轨迹 …")

    def _do_reference_save_poly(self, params: dict) -> None:
        from calib import reference_registration as reference

        paths = params.get("paths_reference") or []
        output = params.get("save_poly_path")
        if not output or not any(len(item) for item in paths):
            self.log("WARN", "没有可保存的编辑轨迹")
            return
        try:
            saved = reference.save_poly(output, paths)
        except Exception as exc:  # noqa: BLE001 - 文件错误显示到 GUI
            self.log("ERROR", f"保存 .poly 失败：{exc}")
            return
        self.log("INFO", f"编辑轨迹已保存：{saved}")

    def _do_reference_export(self, params: dict) -> None:
        if not self._reference_inputs_current(params):
            return
        if self._reference_registration is None:
            self.log("WARN", "尚无配准结果，不能导出")
            return
        output_dir = params.get("output_dir")
        if not output_dir:
            self.log("WARN", "请选择⑤页输出目录")
            return
        from calib import reference_registration as reference
        from calib.reference_worker import ReferenceWorker

        def job(progress, log):
            progress(10, "只导出采图Base下的配准矩阵与对齐云；不应用TCP或底盘补偿")
            outcome = reference.export_results(
                output_dir,
                source=self._reference_data["source"],
                reference=self._reference_data["reference"],
                registration=self._reference_registration)
            from calib.registration_document import save_registration
            traces=save_registration(Path(output_dir)/'registration.json',self._reference_data,
                                     self._reference_registration)
            outcome['files'].update(traces)
            log("INFO", f"⑤ 结果已导出：{outcome['directory']}")
            progress(100, "导出完成")
            return outcome

        def done(result):
            self.reference_panel.set_progress(100, f"已导出 {len(result['files'])} 个结果文件")
            self.reference_panel.set_busy(False)
            for name, path in result["files"].items():
                self.log("INFO", f"  {name}: {path}")

        self._start_reference_worker(
            ReferenceWorker(job, parent=self), done, "正在导出配准与轨迹 …")

    # ============================================================ 动作分发
    def _on_emergency(self) -> None:
        """急停（Esc / 红色按钮）：主线程直发，不排队、不加锁。"""
        if self._scan_sequence is not None:
            self._scan_sequence.cancelled.set()
        if self.controller_owned:
            if self.force_panel.owns_controller:self.force_panel.request_stop()
            else:self.trajectory_panel.request_stop()
            self.motion_bar.set_alarm_text("⑦/⑧停止已请求；紧急情况按物理急停")
            return
        actions = []
        if self._dragging:
            if self._call_now("停止拖动示教", self.client.stop_drag_teach):
                self._set_dragging(False)
                actions.append("退出拖动")
        if self.client.connected:
            if self._call_now("轨迹急停", self.client.stop_now):
                actions.append("轨迹急停")
        if actions:
            self.motion_bar.set_alarm_text("急停已下发：" + " + ".join(actions))
            self.log("WARN", f"急停已下发（{' + '.join(actions)}）—— 轨迹不可恢复，确认安全后再操作")
        else:
            self.motion_bar.set_alarm_text("急停：未连接")
            self.log("WARN", "急停：机械臂未连接，未下发指令")

    def _on_action(self, cmd: str, label: str, params: dict) -> None:
        """所有面板按钮的唯一落点：安全确认 → 已实现分发 → 未实现记录。"""
        if self._workflow_busy and cmd.startswith(("arm.", "camera.", "capture.", "stitch.", "force.")):
            self.log("WARN", "⑨流程正在运行，请等待当前阶段结束")
            return
        if self._scan_sequence is not None and cmd != "stitch.auto_stop" and cmd.startswith(
                ("arm.", "camera.", "capture.", "stitch.")):
            self.log("WARN", "④自动采图中，请先停止并等待结束")
            return
        if self.controller_owned and (
                cmd.startswith(("arm.", "capture.")) or cmd in ("stitch.capture", "stitch.auto_capture", "stitch.mark_position")):
            self.log("WARN", "⑦/⑧任务进行中，请等待结束后再使用：" + label)
            return
        if cmd in DANGEROUS:
            title, details = DANGEROUS[cmd]
            if not SafetyDialog.confirm(title, details, danger=True, parent=self):
                self.log("WARN", f"已取消：{label}")
                return

        handler_name = IMPLEMENTED.get(cmd)
        if handler_name is not None:
            getattr(self, handler_name)(params)
            return

        self._pending_count += 1
        self.lbl_pending.setText(f"未实现点击：{self._pending_count} 次")

        phase = PHASE_BY_PREFIX.get(cmd.split(".", 1)[0], "?")
        self.log("INFO", f"[未实现] 阶段 {phase} · {label}{self._format_params(params)}")

    @staticmethod
    def _format_params(params: dict) -> str:
        """把参数字典压成一行（过长的值截断，避免刷屏）。"""
        if not params:
            return ""
        parts = []
        for key, value in params.items():
            text = str(value)
            if len(text) > 48:
                text = text[:45] + "…"
            if isinstance(value, (tuple, list)):
                text = "(" + ",".join(str(item) for item in value) + ")"
            parts.append(f"{key}={text}")
        return "  " + " ".join(parts)

    # ============================================================ 退出
    def closeEvent(self, event) -> None:  # noqa: N802 - Qt 命名约定
        """关窗：停定时器 → 中止采集 → 退出拖动 → 停线程 → 断开连接（顺序不能反）。"""
        if self._workflow_busy:
            if self._workflow_sequence is not None:
                self._workflow_sequence.cancelled.set()
            event.ignore()
            self.log("WARN", "⑨流程仍在收尾，请等待当前阶段结束后关闭窗口")
            return
        if self._scan_sequence is not None:
            self._do_stitch_auto_stop({})
            event.ignore()
            self.log("WARN", "正在停止自动采图，请等收尾完成后关闭窗口")
            return
        if not self.force_panel.shutdown():
            event.ignore()
            return
        if not self.trajectory_panel.shutdown():
            event.ignore()
            return
        self.solve_panel.shutdown_validation()
        self._preview_timer.stop()
        self._live_timer.stop()
        try:
            self._live_stream_obj().close()  # 常驻流要关掉，把相机交还
        except Exception:  # noqa: BLE001 - 退出路径，尽力而为
            pass
        if self._capture_worker is not None and self._capture_worker.isRunning():
            self.log("WARN", "窗口关闭：正在中止采集并等它收尾 …")
            self._capture_worker.stop()
        if self._stitch_worker is not None and self._stitch_worker.isRunning():
            self.log("WARN", "窗口关闭：等④页拼接采图线程收尾 …")
            self._stitch_worker.wait(8000)
        if self._solve_worker is not None and self._solve_worker.isRunning():
            self.log("INFO", "窗口关闭：等求解线程收尾 …")
            self._solve_worker.wait(5000)  # 纯计算，等它跑完比中途杀干净
        if self._reference_worker is not None and self._reference_worker.isRunning():
            self.log("INFO", "窗口关闭：等⑤页点云计算线程收尾 …")
            self._reference_worker.wait()  # Open3D RANSAC 不可安全强杀，等线程自然退出
        if self._dragging:
            try:
                self.client.stop_drag_teach()
            except Exception:  # noqa: BLE001 - 已经在退出，尽力而为
                pass
        self.state_poller.stop()
        self.camera_worker.stop()
        self.motion_worker.stop()
        try:
            self.client.disconnect()
        except Exception:  # noqa: BLE001
            pass
        super().closeEvent(event)
