# -*- coding: utf-8 -*-
"""③ 求解页（实现属阶段 E：求解管线接线后启用）。

对应 docs/PLAN.md Phase E：**在已采会话上离线求解 X = T_flange←camera_optical**。

* 数据源：``calib_data/`` 里的会话（下拉选择 + 刷新；不接硬件）
* 求解方法：5 种闭式解（cv2.calibrateHandEye 的全部枚举）+ 可选两阶段 BA 精化
* 结果视图：方法一致性对比表 → 激励诊断 → 主结果（4×4 矩阵 + 平移 mm / 旋转 °）
  → 逐样本误差表
* 验证：读取已采样本，固定 X 做同会话一致性/独立新样本检验；
  支持误差曲线、训练/重复样本排除、锚定新板位置和报告导出，不运动、不连接相机。

页面本身不含求解逻辑（那是 ``calib/solver.py`` 的事，不依赖 Qt、可干跑测试），
只把参数打包成 ``action_requested``，再把结果信号画出来。
"""

from __future__ import annotations

from typing import Optional, Sequence

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import config
from ui.widgets.pose_table import PoseReadout, PoseTable
from ui.widgets.section import Section, hint_label, mono_label, verdict_label
from ui.widgets.status_led import StatusLed
from ui.widgets.handeye_validation import HandeyeValidationWidget

#: 闭式解方法（cv2.calibrateHandEye 全枚举）：``(命令参数, 显示名, tooltip)``
METHODS = (
    ("tsai", "Tsai", "cv2.CALIB_HAND_EYE_TSAI：经典两步法（闭式）"),
    ("park", "Park", "cv2.CALIB_HAND_EYE_PARK：基于螺旋运动的闭式解"),
    ("horaud", "Horaud", "cv2.CALIB_HAND_EYE_HORAUD：线性闭式解"),
    ("andreff", "Andreff", "cv2.CALIB_HAND_EYE_ANDREFF：线性闭式解"),
    ("daniilidis", "Daniilidis", "cv2.CALIB_HAND_EYE_DANIILIDIS：四元数法；无 BA 时作主结果"),
)

#: 方法一致性对比表列 ``(标题, 宽度)``，宽度 0 = 自适应拉伸
#: ⚠ 表头只写 4~5 个字、不带单位（单位在卡片说明里统一说）——
#: 右栏总宽有限（~400px），带单位写全了会被裁成半个字
METHOD_COLUMNS = [
    ("方法", 86),
    ("平移差", 66),
    ("旋转差", 62),
    ("残差", 58),
    ("留出集", 62),
    ("备注", 0),
]

#: 逐样本误差表列（“样本”列要放得下 pose_001，窄了会被省略号吃掉）
SAMPLE_COLUMNS = [
    ("样本", 86),
    ("平移 mm", 76),
    ("旋转 °", 62),
    ("RMS px", 68),
    ("结论", 0),
]


class SolvePanel(QWidget):
    """求解设置 + 结果与诊断视图（纯界面）。"""

    #: 实现阶段（docs/PLAN.md 的 Phase E）
    PHASE = "E"

    action_requested = pyqtSignal(str, str, dict)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        self._busy = False          # 求解进行中（锁本页设置）
        self._result_session = ""   # 最近一次求解结果的会话（保存/导出按钮据此放行）

        outer = QHBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(12)

        # -------------------------------------------------------- 左列
        left = QWidget(self)
        left.setFixedWidth(330)
        left_column = QVBoxLayout(left)
        left_column.setContentsMargins(0, 0, 0, 0)
        left_column.setSpacing(10)

        source = Section("数据源", hint="从 calib_data/ 里挑一个已采会话重解，不依赖现场硬件")
        self.combo_session = QComboBox(source)
        # 内容不写死：主窗口开窗时和点「刷新」时都会调 set_sessions() 现扫 calib_data/
        # 下拉框里是长会话名，不锁宽的话会把整页顶宽（完整名在 tooltip）
        self.combo_session.setFixedWidth(206)
        self.combo_session.setToolTip("已采会话 · 读自 calib_data/（点「刷新」重扫）")
        self.btn_refresh = QPushButton("刷新", source)
        source.add_row_widgets("会话", self.combo_session, self.btn_refresh)

        self.lbl_summary = QLabel("（calib_data 下还没有会话）", source)
        self.lbl_summary.setObjectName("lbl_hint")
        self.lbl_summary.setWordWrap(True)
        source.body.addWidget(self.lbl_summary)
        source.body.addWidget(hint_label(
            "选定会话 → 勾方法与选项 → 点「开始求解」。数据已采在盘上，本页不接硬件"
        ))
        left_column.addWidget(source)

        methods = Section(
            "求解方法",
            hint="5 个闭式法 = cv2.calibrateHandEye 的全部枚举；BA 精化在下面勾选",
        )

        # 两列排开：一行一个方法再加一行说明会白吃 7 行高度，说明文字放 tooltip
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(2)
        self.chk_methods = {}
        for index, (method_id, name, note) in enumerate(METHODS):
            box = QCheckBox(name, methods)
            box.setChecked(True)
            box.setToolTip(note)
            box.toggled.connect(self._refresh_method_count)
            grid.addWidget(box, index // 2, index % 2)
            self.chk_methods[method_id] = box
        methods.body.addLayout(grid)

        self.btn_all = QPushButton("全选", methods)
        self.btn_none = QPushButton("全不选", methods)
        self.lbl_method_count = QLabel("", methods)
        self.lbl_method_count.setObjectName("lbl_hint")
        methods.add_row_widgets("批量", self.btn_all, self.btn_none, self.lbl_method_count)
        left_column.addWidget(methods)

        options = Section("求解选项")
        self.spin_holdout = self._spin(0, 10, int(config.SOLVE_HOLDOUT), options, " 个")
        self.spin_seed = self._spin(0, 99999, int(config.SOLVE_SEED), options, "")
        self.spin_bootstrap = self._spin(0, 200, int(config.SOLVE_BOOTSTRAP), options, " 次")

        options.add_row("留出集", self.spin_holdout)
        options.add_row("固定随机种子", self.spin_seed)
        options.add_row("Bootstrap", self.spin_bootstrap)

        self.chk_huber = QCheckBox("BA 挂 Huber 鲁棒核", options)
        self.chk_huber.setChecked(True)
        self.chk_huber.setToolTip("抑制野值样本对精化结果的影响")
        self.chk_undistort = QCheckBox("PnP 前先 undistortPoints", options)
        self.chk_undistort.setChecked(True)
        self.chk_redetect = QCheckBox("重新检出（不用 pose.json 里的 PnP）", options)
        self.chk_redetect.setChecked(False)
        self.chk_redetect.setToolTip(
            "勾上：用当前板参数 + 会话内参重新跑 ChArUco + PnP（换过板/改过检出参数时用，慢一些）\n"
            "不勾：直接用采集时存下的 T_cam_board"
        )
        self.chk_use_ba = QCheckBox("以 BA 结果为主结果", options)
        self.chk_use_ba.setChecked(True)
        self.chk_use_ba.setToolTip("不勾则主结果取 Daniilidis 闭式解")
        options.body.addWidget(self.chk_huber)
        options.body.addWidget(self.chk_undistort)
        options.body.addWidget(self.chk_redetect)
        options.body.addWidget(self.chk_use_ba)

        self.btn_solve = QPushButton("开始求解", options)
        self.btn_solve.setObjectName("btn_primary")
        options.add_row("执行", self.btn_solve)

        self.progress = QProgressBar(options)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        options.body.addWidget(self.progress)

        # 长文本不参与最小宽度：不设 Ignored 会把左列顶宽（200% 缩放下尤其明显）
        self.lbl_step = QLabel("（还没求解）")
        self.lbl_step.setObjectName("lbl_hint")
        self.lbl_step.setWordWrap(True)
        self.lbl_step.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        options.body.addWidget(self.lbl_step)
        left_column.addWidget(options)

        left_column.addWidget(hint_label(
            "流程：选会话 → 勾方法 → 「开始求解」。首批解在盘上，本页不接硬件；"
            "解完会写 result.json，并可导出 YAML"
        ))
        left_column.addStretch(1)

        # -------------------------------------------------------- 右列
        right = QWidget(self)
        right_column = QVBoxLayout(right)
        right_column.setContentsMargins(0, 0, 0, 0)
        right_column.setSpacing(10)

        table_section = Section(
            "方法一致性对比",
            hint="单位 mm / °。平移差、旋转差 = 该方法与主结果的差；残差 = 该方法的逐样本一致性中位；"
                 "留出集 = 只用训练集解、再让留出样本复核的结果。5 法一致（<0.3° / <3mm）⇒ 数据好；"
                 "散布大 ⇒ 激励不足或有野值",
        )
        self.table_methods = PoseTable(METHOD_COLUMNS, auto_height=True, parent=table_section)
        self.table_methods.set_rows([])
        table_section.body.addWidget(self.table_methods)
        right_column.addWidget(table_section)

        diagnose = Section("激励诊断", hint="只报警不拒绝：运动对旋转轴分布 + 条件数（<15 好 / <50 警告）")
        row = QHBoxLayout()
        row.addWidget(QLabel("旋转轴条件数", diagnose))
        self.lbl_cond = mono_label("—")
        row.addWidget(self.lbl_cond)
        row.addSpacing(16)
        row.addWidget(QLabel("结论", diagnose))
        row.addStretch(1)
        diagnose.body.addLayout(row)
        self.lbl_diagnose = verdict_label("（还没求解）", "idle", diagnose)
        diagnose.body.addWidget(self.lbl_diagnose)
        self.lbl_bootstrap = QLabel("bootstrap：—", diagnose)
        self.lbl_bootstrap.setObjectName("lbl_hint")
        self.lbl_bootstrap.setWordWrap(True)
        diagnose.body.addWidget(self.lbl_bootstrap)
        right_column.addWidget(diagnose)

        result = Section("主结果  X = T_flange←camera_optical",
                         hint="闭式解作初值 → 两阶段 BA 精化；单位：平移 mm / 旋转 °（内部 m + rad）")
        self.lbl_meta = QLabel("（还没求解）—— 选定会话后点「开始求解」", result)
        self.lbl_meta.setObjectName("lbl_hint")
        self.lbl_meta.setWordWrap(True)

        self.lbl_matrix = mono_label("（4×4 矩阵）")
        self.lbl_matrix.setStyleSheet("font-size: 13px;")
        self.lbl_matrix.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        self.readout_result = PoseReadout(columns=3, big=True, parent=result)
        self.readout_result.set_pose(None)

        self.lbl_quat = mono_label("四元数：—")

        # 矩阵与读数上下排：并排放会把右列的最小宽度顶到 700+，整页被挤出窗口
        result.body.addWidget(self.lbl_meta)
        result.body.addWidget(self.lbl_matrix)
        result.body.addWidget(self.readout_result)
        result.body.addWidget(self.lbl_quat)

        self.btn_save_result = QPushButton("保存 result.json", result)
        self.btn_export_yaml = QPushButton("导出 YAML（flange→camera）", result)
        result.add_row_widgets("输出", self.btn_save_result, self.btn_export_yaml)
        right_column.addWidget(result)

        samples = Section("逐样本误差", hint="M_i = F_i·X·C_i 对均值 Ȳ 的偏差（mm, °）；RMS 为 PnP 重投影")
        self.table_samples = PoseTable(SAMPLE_COLUMNS, auto_height=True, parent=samples)
        self.table_samples.set_rows([])
        samples.body.addWidget(self.table_samples)
        right_column.addWidget(samples)

        self.validation = HandeyeValidationWidget(self)
        self.btn_verify = self.validation.btn_run
        self.lbl_verify = self.validation.lbl_status
        self.validation.busy_changed.connect(
            lambda busy: self.btn_solve.setEnabled(not busy and not self._busy))
        right_column.addWidget(self.validation)

        right_column.addStretch(1)

        outer.addWidget(left, 0)
        outer.addWidget(right, 1)

        self._wire()
        self._refresh_method_count()
        self.set_busy(False)

    # ============================================================ 辅助
    @staticmethod
    def _spin(low: int, high: int, value: int, parent: QWidget, suffix: str = "") -> QSpinBox:
        spin = QSpinBox(parent)
        spin.setRange(low, high)
        spin.setValue(value)
        spin.setSuffix(suffix)
        spin.setFixedWidth(94)
        return spin

    def _refresh_method_count(self) -> None:
        count = sum(1 for box in self.chk_methods.values() if box.isChecked())
        self.lbl_method_count.setText(f"已选 {count}/5")

    # ============================================================ 接线
    def _wire(self) -> None:
        self.btn_refresh.clicked.connect(
            lambda: self._emit("dataset.refresh", "刷新会话列表"))
        self.btn_all.clicked.connect(
            lambda: [box.setChecked(True) for box in self.chk_methods.values()])
        self.btn_none.clicked.connect(
            lambda: [box.setChecked(False) for box in self.chk_methods.values()])
        self.btn_solve.clicked.connect(
            lambda: self._emit("solve.run", "开始求解", **self.settings()))
        self.btn_save_result.clicked.connect(
            lambda: self._emit("solve.save_result", "保存 result.json",
                               session=self._result_session))
        self.btn_export_yaml.clicked.connect(
            lambda: self._emit("solve.export_yaml", "导出 YAML",
                               session=self._result_session))

    def _emit(self, cmd: str, label: str, **params) -> None:
        self.action_requested.emit(cmd, label, params)

    # ============================================================ 对外接口
    def settings(self) -> dict:
        """把当前界面参数打包给实现层（阶段 E 用）。"""
        return {
            "session": self.combo_session.currentData() or "",
            "methods": [mid for mid, box in self.chk_methods.items() if box.isChecked()],
            "holdout": self.spin_holdout.value(),
            "seed": self.spin_seed.value(),
            "bootstrap": self.spin_bootstrap.value(),
            "huber": self.chk_huber.isChecked(),
            "undistort": self.chk_undistort.isChecked(),
            "redetect": self.chk_redetect.isChecked(),
            "use_ba_as_main": self.chk_use_ba.isChecked(),
        }

    def current_session(self) -> str:
        return str(self.combo_session.currentData() or "")

    # ============================================================ 状态更新
    def set_sessions(self, sessions: Sequence[dict]) -> None:
        """填充会话下拉框（真实扫描 ``calib_data/`` 的结果）。

        显示文本是会话名，**数据是目录路径** —— 求解层只认目录（相对名字再拼一次
        ``calib_data/`` 会多一处假设，届时换根目录就静默查不到了）。
        """
        current = self.current_session()
        self.combo_session.clear()
        for item in sessions:
            name = str(item.get("name", ""))
            path = str(item.get("path") or name)
            usable = int(item.get("usable", item.get("samples", 0)) or 0)
            total = int(item.get("samples", 0) or 0)
            mark = "已有结果" if item.get("has_result") else "未求解"
            count = f"{usable} 可用" if usable == total else f"{usable}/{total} 可用"
            self.combo_session.addItem(f"{name}（{count} · {mark}）", path)
        if not sessions:
            self.combo_session.addItem("（calib_data 下还没有会话）", "")
        else:
            index = self.combo_session.findData(current)
            if index >= 0:
                self.combo_session.setCurrentIndex(index)
        self.validation.set_sessions(sessions)

    def set_summary(self, text: str) -> None:
        self.lbl_summary.setText(text)

    def set_busy(self, busy: bool) -> None:
        """求解期间：设置项锁住，按钮置灰。"""
        self._busy = bool(busy)
        for widget in (self.combo_session, self.btn_refresh, self.spin_holdout,
                       self.spin_seed, self.spin_bootstrap, self.chk_huber,
                       self.chk_undistort, self.chk_redetect, self.chk_use_ba,
                       self.btn_all, self.btn_none):
            widget.setEnabled(not busy)
        for box in self.chk_methods.values():
            box.setEnabled(not busy)
        self.btn_solve.setEnabled(not busy and not self.validation.running())
        self.btn_verify.setEnabled(not busy)
        self.btn_save_result.setEnabled(not busy and bool(self._result_session))
        self.btn_export_yaml.setEnabled(not busy and bool(self._result_session))
        self.validation.set_busy(busy)

    def set_validation_result(self, result) -> None:
        self.validation.set_result(result)

    def shutdown_validation(self) -> None:
        self.validation.shutdown()

    def set_progress(self, value: int, text: str = "") -> None:
        self.progress.setValue(int(value))
        if text:
            self.lbl_step.setText(text)

    def set_step(self, text: str, level: str = "idle") -> None:
        self.lbl_step.setText(text)

    def set_method_rows(self, rows: Sequence[Sequence[str]]) -> None:
        self.table_methods.set_rows(rows)

    def set_diagnose(self, condition: str, text: str, level: str = "idle",
                     bootstrap: str = "") -> None:
        self.lbl_cond.setText(condition)
        self.lbl_diagnose.setText(text)
        self.lbl_bootstrap.setText(f"bootstrap：{bootstrap}" if bootstrap else "bootstrap：—")
        self.lbl_diagnose.setObjectName(
            {"ok": "lbl_error_ok", "warn": "lbl_error_warn", "bad": "lbl_error_bad"}
            .get(level, "lbl_hint"))
        self.lbl_diagnose.setStyleSheet("")  # 让 objectName 对应的样式重新生效
        self.lbl_diagnose.style().unpolish(self.lbl_diagnose)
        self.lbl_diagnose.style().polish(self.lbl_diagnose)

    def set_main_result(self, session: str, meta: str, matrix_text: str,
                        pose_mm_deg: Optional[Sequence[float]], quaternion: str = "") -> None:
        """主结果：4×4 矩阵（等宽）+ 平移 mm / 旋转 ° + 四元数。"""
        self._result_session = session
        self.lbl_meta.setText(meta)
        self.lbl_matrix.setText(matrix_text)
        self.readout_result.set_pose(pose_mm_deg)
        self.lbl_quat.setText(f"四元数（xyzw）：{quaternion}" if quaternion else "四元数：—")
        self.set_busy(self._busy)  # 刷新保存/导出按钮的可用性

    def set_sample_rows(self, rows: Sequence[Sequence[str]]) -> None:
        self.table_samples.set_rows(rows)

    def set_verify(self, level: str, text: str) -> None:
        self.lbl_verify.setText(text)
        self.lbl_verify.setObjectName(
            {"ok": "lbl_error_ok", "warn": "lbl_error_warn", "bad": "lbl_error_bad"}
            .get(level, "lbl_hint"))
        self.lbl_verify.style().unpolish(self.lbl_verify)
        self.lbl_verify.style().polish(self.lbl_verify)
