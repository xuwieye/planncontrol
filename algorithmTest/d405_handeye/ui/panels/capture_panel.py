# -*- coding: utf-8 -*-
"""② 采集页（实现属阶段 D：采集状态机接线后启用）。

对应 docs/PLAN.md 的采集流程：**以基准位姿为中心随机走 N（默认 20）个点位 →
停稳 → 抓 3 帧（本机 D405）→ 本地检板（失败换点重试）→ 存样**，
外加「手动单点采集」（不动机械臂，手拖到位后直接抓）。

本页把「一次样本的完整状态机」摊在同一屏上，方便评审流程对不对：

    移动到 pose_k → 等待停稳 → 连抓 3 帧 → 检测选最佳帧 → 存盘

页面本身**不含任何采集逻辑**（那是 ``calib/capture.py`` 的事，它不依赖 Qt、
可以干跑测试）：这里只负责把参数打包成 ``action_requested``，再把实现层回报的
信号（状态 / 进度 / 样本行 / 预览图）画出来。
"""

from __future__ import annotations

from typing import List, Optional, Sequence

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QCheckBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QDoubleSpinBox,
    QVBoxLayout,
    QWidget,
)

import config
from ui.widgets.image_view import ImageView
from ui.widgets.pose_table import PoseTable
from ui.widgets.section import Section, hint_label, pending_label
from ui.widgets.status_led import StatusLed

#: 样本表列定义 ``(标题, 宽度)``，宽度 0 = 自适应拉伸
SAMPLE_COLUMNS = [
    ("#", 34),
    ("状态", 66),
    ("X (mm)", 74),
    ("Y (mm)", 74),
    ("Z (mm)", 74),
    ("RX (°)", 68),
    ("RY (°)", 68),
    ("RZ (°)", 68),
    ("角点", 52),
    ("重投影 px", 68),
    ("耗时 s", 54),
]

#: 状态码 -> 表格里显示的短标签
STATUS_LABEL = {"ok": "✔ 完成", "retry": "↻ 重试", "fail": "✖ 跳过",
                "warn": "⚠ 无位姿"}

#: 步骤条 level -> 状态灯（绿 / 黄 / 红 / 灰）
LED_BY_LEVEL = {"idle": (None, "空闲"), "run": (True, "采集中"),
                "warn": ("warn", "已暂停"), "error": (False, "采集出错"),
                "done": (True, "采集结束")}


class CapturePanel(QWidget):
    """自动 N 点采集 + 手动单点采集（纯界面）。"""

    #: 实现阶段（docs/PLAN.md 的 Phase D）
    PHASE = "D"

    action_requested = pyqtSignal(str, str, dict)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        #: 样本序号 -> 表格行号（重试/失败要落在同一行上）
        self._row_of_index: dict = {}
        #: 当前是不是在采集中（按钮/开关的置灰状态）
        self._busy = False

        self._build_settings()
        self._build_run()
        self._build_views()
        self._wire()

        outer = QHBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(12)

        left = QWidget(self)
        left_column = QVBoxLayout(left)
        left_column.setContentsMargins(0, 0, 0, 0)
        left_column.setSpacing(10)
        left_column.addWidget(self._settings)
        left_column.addWidget(self._run)
        left_column.addWidget(hint_label(
            "失败处理：检出/停稳失败 → 换点重抽（重试点落在同一格）；"
            "单点重试用完 → 跳过；累计跳过超上限 → 整轮中止。"
            "抓帧 + 检测在采集线程里跑，界面不会卡。"
        ))
        left_column.addStretch(1)
        left.setFixedWidth(356)

        outer.addWidget(left, 0)
        outer.addWidget(self._views, 1)

        self.set_busy(False)
        self.reset_run()

    # ============================================================ 设置
    def _build_settings(self) -> None:
        self._settings = Section(
            "采样设置",
            hint="纯随机 + 轻量去重（两两过近则重抽，仅作保险）；范围均相对基准位姿",
        )

        self.chk_use_current = QCheckBox("用开始采集那一刻的位姿作基准", self._settings)
        self.chk_use_current.setChecked(config.CAPTURE_USE_CURRENT_AS_BASE)
        self.chk_use_current.setToolTip(
            "勾上：以「开始采集那一刻」的位姿为中心生成随机位姿\n"
            "不勾：用①页「记录基准位姿」记下的那一个（先拖到理想位置再固定）"
        )
        self.btn_mark_base = QPushButton("记录基准位姿", self._settings)
        self.btn_mark_base.setToolTip("把当前位姿记为随机中心（也可在①页记录）")
        self._settings.add_row_widgets("基准", self.chk_use_current, self.btn_mark_base)

        self.spin_count = self._spin(5, 60, int(config.CAPTURE_TARGET),
                                     self._settings, suffix=" 个")
        self._settings.add_row("目标成功样本数", self.spin_count)

        # 随机范围块作为整行插在「目标样本数」之后 —— 直接塞 body 的话会排在
        # 表单所有行之后（Section 的 form 布局永远在 body 前面）
        range_holder = QWidget(self._settings)
        range_layout = QVBoxLayout(range_holder)
        range_layout.setContentsMargins(0, 2, 0, 0)
        range_layout.setSpacing(4)
        range_layout.addWidget(QLabel("随机范围（相对基准）", range_holder))

        grid = QGridLayout()
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(4)
        # 标签写短一点：中文 + mm/° 在 200% 缩放下很占地方，写全了会被截断
        # 初值一律来自 config.py（与 CaptureSettings 的字段默认值是同一份）；
        # 下限故意放到默认值以下 —— 实机微调时还得能再收窄
        self.spin_dx = self._dspin(2, 300, config.CAPTURE_RANGE_MM[0], grid, 0, 0, "ΔX", "mm")
        self.spin_dy = self._dspin(2, 300, config.CAPTURE_RANGE_MM[1], grid, 0, 1, "ΔY", "mm")
        self.spin_dz = self._dspin(2, 300, config.CAPTURE_RANGE_MM[2], grid, 0, 2, "ΔZ", "mm")
        self.spin_drx = self._dspin(1, 60, config.CAPTURE_RANGE_DEG[0], grid, 1, 0, "ΔRX", "°")
        self.spin_dry = self._dspin(1, 60, config.CAPTURE_RANGE_DEG[1], grid, 1, 1, "ΔRY", "°")
        self.spin_drz = self._dspin(1, 60, config.CAPTURE_RANGE_DEG[2], grid, 1, 2, "ΔRZ", "°")
        for column in range(3):
            grid.setColumnStretch(column, 1)
        range_layout.addLayout(grid)
        self._settings.form.addRow(range_holder)

        self.spin_min_dist = self._spin(2, 300, int(config.CAPTURE_MIN_DISTANCE_MM),
                                        self._settings, suffix=" mm")
        self.spin_min_angle = self._spin(1, 90, int(config.CAPTURE_MIN_ANGLE_DEG),
                                         self._settings, suffix=" °")
        self._settings.add_row_widgets("去重最小间距", self.spin_min_dist, self.spin_min_angle)

        self.spin_frames = self._spin(1, 10, int(config.CAPTURE_FRAMES_PER_POSE),
                                      self._settings, suffix=" 帧")
        self._settings.add_row("每点位连抓", self.spin_frames)

        self.spin_retry = self._spin(0, 20, int(config.CAPTURE_RETRY_LIMIT),
                                     self._settings, suffix=" 次")
        self.spin_skip = self._spin(0, 20, int(config.CAPTURE_SKIP_LIMIT),
                                    self._settings, suffix=" 次")
        self._settings.add_row_widgets("单点重试 / 总跳过上限", self.spin_retry, self.spin_skip)

        self.spin_stable_ms = self._spin(100, 5000, int(config.CAPTURE_SETTLE_MS),
                                         self._settings, suffix=" ms")
        self.spin_stable_v = self._spin(1, 50, int(config.CAPTURE_SETTLE_SPEED_MM_S),
                                        self._settings, suffix=" mm/s")
        self.spin_stable_w = self._spin(1, 20, int(config.CAPTURE_SETTLE_ANGLE_DEG_S),
                                        self._settings, suffix=" °/s")
        self._settings.add_row_widgets("停稳判定", self.spin_stable_ms,
                                       self.spin_stable_v, self.spin_stable_w)

        self.spin_min_corners = self._spin(6, 60, int(config.CAPTURE_MIN_CORNERS),
                                           self._settings, suffix=" 个")
        self._settings.add_row("最少检出角点", self.spin_min_corners)

        self.chk_auto_zero = QCheckBox("采集前自动切零工具系（结束后恢复）", self._settings)
        self.chk_auto_zero.setChecked(config.CAPTURE_AUTO_ZERO_TOOL)
        self.chk_auto_zero.setToolTip(
            "标定记录必须是**法兰位姿**：先建「零 TCP」工具系并切换，跑完恢复原工具系"
        )
        self._settings.body.addWidget(self.chk_auto_zero)

        self._settings.body.addWidget(hint_label(
            "走位速度取顶部急停条上的速度倍率（采集建议 ≤20%）"
        ))

    @staticmethod
    def _spin(low: int, high: int, value: int, parent: QWidget, suffix: str = "") -> QSpinBox:
        spin = QSpinBox(parent)
        spin.setRange(low, high)
        spin.setValue(value)
        spin.setSuffix(suffix)
        spin.setFixedWidth(96)
        return spin

    @staticmethod
    def _dspin(low: float, high: float, value: float, grid: QGridLayout,
               row: int, col: int, label: str, unit: str) -> QDoubleSpinBox:
        holder = QWidget()
        layout = QHBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        caption = QLabel(label, holder)
        caption.setObjectName("lbl_hint")
        caption.setToolTip(f"{label}：相对基准位姿的随机范围（± {unit}）")

        spin = QDoubleSpinBox(holder)
        spin.setRange(low, high)
        spin.setValue(value)
        spin.setDecimals(0)
        spin.setSuffix(f" {unit}")
        spin.setMinimumWidth(74)

        layout.addWidget(caption)
        layout.addWidget(spin, 1)
        grid.addWidget(holder, row, col)
        return spin

    # ============================================================ 采集控制
    def _build_run(self) -> None:
        self._run = Section("采集控制", hint="某位姿检测失败则换点重抽，补足到目标成功数")

        self.btn_start = QPushButton("开始自动采集", self._run)
        self.btn_start.setObjectName("btn_primary")
        self.btn_start.setToolTip("连续走 N 个随机位姿；点前会弹确认框")
        self.btn_pause = QPushButton("暂停", self._run)
        self.btn_abort = QPushButton("中止", self._run)
        self.btn_abort.setObjectName("btn_danger")
        self._run.add_row_widgets("自动", self.btn_start, self.btn_pause, self.btn_abort)

        self.btn_mark = QPushButton("手动单点采集", self._run)
        self.btn_mark.setToolTip(
            "手拖到位后点一下：跳过随机走位，直接抓帧 + 检测 + 存盘。\n"
            "相机支架未就绪时也能先跑通全链路（可不给电）。"
        )
        self._run.add_row("手动", self.btn_mark)

        self.progress = QProgressBar(self._run)
        self.progress.setRange(0, int(config.CAPTURE_TARGET))
        self.progress.setValue(0)
        self.progress.setFormat("%v / %m")
        self._run.body.addWidget(self.progress)

        counters = QHBoxLayout()
        counters.setSpacing(12)
        self.led_state = StatusLed("空闲", self._run)
        self.lbl_counters = QLabel("成功 0 · 失败 0 · 重试 0 · 跳过 0", self._run)
        self.lbl_counters.setObjectName("lbl_hint")
        counters.addWidget(self.led_state)
        counters.addStretch(1)
        counters.addWidget(self.lbl_counters)
        self._run.body.addLayout(counters)

        self.lbl_step = QLabel("待开始：移动到 pose_000 → 等待停稳 → 连抓 3 帧 → 检测 → 存盘",
                               self._run)
        self.lbl_step.setObjectName("lbl_step")
        self.lbl_step.setWordWrap(True)
        self._run.body.addWidget(self.lbl_step)

        self._run.body.addWidget(hint_label(
            "存盘结构：calib_data/<session>/samples/pose_XXX/{pose.json, color_00..02.jpg, overlay.jpg}"
        ))

        self.lbl_session = QLabel("会话：未开始（点「开始自动采集」时自动建 session_<时间戳>）",
                                  self._run)
        self.lbl_session.setObjectName("lbl_mono")
        self.lbl_session.setWordWrap(True)
        self._run.body.addWidget(self.lbl_session)

    # ============================================================ 右侧视图
    def _build_views(self) -> None:
        self._views = QWidget(self)
        column = QVBoxLayout(self._views)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(10)

        self.view_current = ImageView("当前样本预览（color + 检出叠加）",
                                      "停稳后连抓 3 帧，取检测最好的一帧",
                                      max_height=420,
                                      parent=self._views)
        self.view_current.set_watermark("")
        self.view_current.set_empty_text("未开始采集")
        self.view_current.set_status("待开始", "idle")
        column.addWidget(self.view_current, 0)

        samples = Section("样本列表", hint="逐点追加；重试/失败回填同一行")
        self.table_samples = PoseTable(SAMPLE_COLUMNS, parent=samples)
        samples.body.addWidget(self.table_samples, 1)
        column.addWidget(samples, 4)

        column.addWidget(pending_label(
            "逐样本记录：实际位姿（停稳后回读，不是目标值）+ 检出角点数 + PnP 重投影 RMS"
        ))

    # ============================================================ 接线
    def _wire(self) -> None:
        self.btn_mark_base.clicked.connect(
            lambda: self._emit("capture.mark_base", "记录基准位姿"))
        self.btn_start.clicked.connect(
            lambda: self._emit("capture.start", "开始自动采集", **self.settings()))
        self.btn_pause.clicked.connect(
            lambda: self._emit("capture.pause", "暂停采集"))
        self.btn_abort.clicked.connect(
            lambda: self._emit("capture.abort", "中止采集"))
        self.btn_mark.clicked.connect(
            lambda: self._emit("capture.mark_current", "手动单点采集"))

    def _emit(self, cmd: str, label: str, **params) -> None:
        self.action_requested.emit(cmd, label, params)

    # ============================================================ 对外接口
    def settings(self) -> dict:
        """把当前界面参数打包给实现层（阶段 D 用）。

        基准位姿 / 走位速度不在这里 —— 它们由主窗口补上
        （基准位姿属机械臂状态，走位速度属急停条）。
        """
        return {
            "target": self.spin_count.value(),
            "range_mm": (self.spin_dx.value(), self.spin_dy.value(), self.spin_dz.value()),
            "range_deg": (self.spin_drx.value(), self.spin_dry.value(), self.spin_drz.value()),
            "min_distance_mm": self.spin_min_dist.value(),
            "min_angle_deg": self.spin_min_angle.value(),
            "frames_per_pose": self.spin_frames.value(),
            "retry_limit": self.spin_retry.value(),
            "skip_limit": self.spin_skip.value(),
            "settle": (self.spin_stable_ms.value(), self.spin_stable_v.value(),
                       self.spin_stable_w.value()),
            "min_corners": self.spin_min_corners.value(),
            "auto_zero_tool": self.chk_auto_zero.isChecked(),
            "use_current_as_base": self.chk_use_current.isChecked(),
        }

    # ============================================================ 状态更新
    def set_busy(self, busy: bool) -> None:
        """采集期间：设置项锁住，暂停/中止变可用（手动与自动互斥）。"""
        self._busy = bool(busy)
        for widget in (self.spin_count, self.spin_dx, self.spin_dy, self.spin_dz,
                       self.spin_drx, self.spin_dry, self.spin_drz,
                       self.spin_min_dist, self.spin_min_angle, self.spin_frames,
                       self.spin_retry, self.spin_skip, self.spin_stable_ms,
                       self.spin_stable_v, self.spin_stable_w, self.spin_min_corners,
                       self.chk_auto_zero, self.chk_use_current, self.btn_mark_base):
            widget.setEnabled(not busy)

        self.btn_start.setEnabled(not busy)
        self.btn_pause.setEnabled(busy)
        self.btn_abort.setEnabled(busy)
        self.btn_mark.setEnabled(not busy)
        if not busy:
            self.btn_pause.setText("暂停")

    def set_paused(self, paused: bool) -> None:
        self.btn_pause.setText("继续" if paused else "暂停")

    def set_progress(self, data: dict) -> None:
        """刷新进度条与计数（``done/failed/retries/skipped/target``）。"""
        target = int(data.get("target") or 0)
        if target > 0:
            self.progress.setRange(0, target)
        self.progress.setValue(int(data.get("done") or 0))
        self.lbl_counters.setText(
            f"成功 {int(data.get('done') or 0)} · 失败 {int(data.get('failed') or 0)} · "
            f"重试 {int(data.get('retries') or 0)} · 跳过 {int(data.get('skipped') or 0)}"
        )

    def set_step(self, text: str, level: str = "run") -> None:
        """步骤条 + 状态灯。"""
        self.lbl_step.setText(text)
        state, caption = LED_BY_LEVEL.get(level, LED_BY_LEVEL["run"])
        self.led_state.set_state(state, caption)

    def set_sample(self, data: dict) -> None:
        """样本行：``status=ok`` 追加，``retry/fail`` 更新同一行。"""
        index = int(data.get("index", 0))
        status = str(data.get("status", "ok"))
        row = list(data.get("row") or self._blank_row(index))
        if len(row) > 1:
            row[1] = STATUS_LABEL.get(status, status)

        existing = self._row_of_index.get(index)
        if existing is None:
            self._row_of_index[index] = self.table_samples.append_row(row)
        else:
            self.table_samples.update_row(existing, row)
        self.table_samples.select_row(self._row_of_index[index])
        self.table_samples.scroll_to_bottom()

    def set_preview(self, pixmap: Optional[QPixmap]) -> None:
        """当前样本预览（由实现层把图像转成 QPixmap 后喂进来）。"""
        if pixmap is None:
            return
        self.view_current.set_pixmap(pixmap)

    def set_preview_status(self, text: str, level: str = "idle") -> None:
        self.view_current.set_status(text, level)

    def set_session(self, path: str) -> None:
        """显示当前会话目录（主窗口建好会话后调用）。"""
        self.lbl_session.setText(f"会话：{path}")
        self.lbl_session.setToolTip(path)

    def reset_run(self) -> None:
        """开始新的一轮：清空表格与计数（上一轮的数据不要留在表里）。"""
        self.table_samples.clear_rows()
        self._row_of_index.clear()
        self.progress.setRange(0, self.spin_count.value())
        self.progress.setValue(0)
        self.lbl_counters.setText("成功 0 · 失败 0 · 重试 0 · 跳过 0")
        self.set_step("待开始：移动到 pose_000 → 等待停稳 → 连抓 "
                      f"{self.spin_frames.value()} 帧 → 检测 → 存盘", "idle")

    @staticmethod
    def _blank_row(index: int) -> List[str]:
        """占位行：只填序号，其余留「—」（重试/失败时先占位，成功后再填实际值）。"""
        row = ["—"] * len(SAMPLE_COLUMNS)
        row[0] = f"{index:03d}"
        row[1] = "进行中"
        return row
