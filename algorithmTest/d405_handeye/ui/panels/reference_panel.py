# -*- coding: utf-8 -*-
"""⑤ 基准点云配准与法兰轨迹页。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import config
from calib import reference_registration as reference
from trajectory_editor.core import DEFAULT_RADIUS_M, coverage_radii
from ui.widgets.cloud_view import CloudView
from ui.widgets.pose_table import PoseTable
from ui.widgets.section import Section, hint_label


TRAJECTORY_COLUMNS = [
    ("段", 38), ("#", 42), ("X mm", 70), ("Y mm", 70), ("Z mm", 70),
    ("RX °", 66), ("RY °", 66), ("RZ °", 66),
]


class ReferencePanel(QWidget):
    """D405 基座云 ↔ 数采基准云配准、轨迹点选和法兰位姿导出。"""

    PHASE = "H"
    action_requested = pyqtSignal(str, str, dict)
    trajectory_parameters_changed = pyqtSignal()
    registration_invalidated = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._busy = False
        self._loaded = None
        self._registration = None
        self._trajectory = None
        self._paths_ref: list[np.ndarray] = []
        self._editor_quaternions = None
        self._coverage_radii = []
        self._coverage_default_radius = DEFAULT_RADIUS_M
        self._segment_names = []
        self._pose_source = None
        self._active_segment = 0
        self._source_roi = None

        self._build_files()
        self._build_registration()
        self._build_compensation()
        self._build_trajectory()
        self._build_result()
        self._build_view()
        self._wire()

        left = QWidget(self)
        left.setFixedWidth(390)
        left_box = QVBoxLayout(left)
        left_box.setContentsMargins(0, 0, 0, 0)
        left_box.setSpacing(9)
        left_box.addWidget(self._files)
        left_box.addWidget(self._registration_card)
        left_box.addWidget(self._tcp_card)
        left_box.addWidget(self._base_card)
        left_box.addWidget(self._trajectory_card)
        left_box.addWidget(self._result_card)
        left_box.addWidget(hint_label(
            "⑤只负责点云配准与保存矩阵；⑥负责轨迹编辑、TCP和实际底盘位移补偿；⑧负责真机执行。"))
        left_box.addStretch(1)

        outer = QHBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(12)
        outer.addWidget(left, 0)
        outer.addWidget(self._view_card, 1)
        self.set_busy(False)
        self.btn_export.setText("保存配准矩阵与对齐云（不含轨迹）")
        self.trajectory_table.hide()
        self.btn_load_registration = QPushButton("载入已保存的配准 JSON…", self._result_card)
        self._result_card.body.addWidget(self.btn_load_registration)
        self.btn_load_registration.clicked.connect(self._load_registration)

    # ============================================================ 构建
    def _path_row(self, section: Section, label: str, value: str, kind: str):
        edit = QLineEdit(value, section)
        edit.setMinimumWidth(215)
        button = QPushButton("浏览…", section)
        button.setFixedWidth(66)
        section.add_row_widgets(label, edit, button)
        button.clicked.connect(lambda _checked=False: self._browse(edit, kind))
        return edit

    def _build_files(self) -> None:
        self._files = Section(
            "输入与输出",
            hint="支持④的 Base 拼接云或单帧 scan.json。未绑定手眼的单帧使用④当前选中的标定结果。")
        latest = reference.discover_latest_merged()
        self.edit_source = self._path_row(
            self._files, "现场点云", str(latest or ""), "cloud")
        self.edit_reference = self._path_row(
            self._files, "数采基准云 / Mesh", str(config.REFERENCE_CLOUD), "reference")
        self.edit_poly = self._path_row(
            self._files, "基准轨迹", str(config.REFERENCE_TRAJECTORY), "poly")
        self.edit_output = self._path_row(
            self._files, "输出目录", str(config.REFERENCE_OUTPUT_ROOT), "directory")

        units = QWidget(self._files)
        units_box = QHBoxLayout(units)
        units_box.setContentsMargins(0, 0, 0, 0)
        self.combo_source_unit = QComboBox(units)
        self.combo_reference_unit = QComboBox(units)
        for combo in (self.combo_source_unit, self.combo_reference_unit):
            combo.addItem("自动", "auto")
            combo.addItem("米", "m")
            combo.addItem("毫米", "mm")
        units_box.addWidget(QLabel("源"))
        units_box.addWidget(self.combo_source_unit)
        units_box.addWidget(QLabel("基准/轨迹"))
        units_box.addWidget(self.combo_reference_unit)
        self._files.add_row("单位", units)

        self.btn_load = QPushButton("加载并预览", self._files)
        self.btn_load.setObjectName("btn_primary")
        self.lbl_files = QLabel("尚未加载", self._files)
        self.lbl_files.setObjectName("lbl_hint")
        self.lbl_files.setWordWrap(True)
        self._files.body.addWidget(self.btn_load)
        self._files.body.addWidget(self.lbl_files)

    def _dspin(self, low, high, value, suffix="", decimals=2):
        spin = QDoubleSpinBox(self)
        spin.setRange(float(low), float(high))
        spin.setDecimals(int(decimals))
        spin.setValue(float(value))
        spin.setSuffix(suffix)
        spin.setFixedWidth(105)
        return spin

    def _build_registration(self) -> None:
        self._registration_card = Section(
            "跨传感器点云配准",
            hint="推荐先手动设置 T_reference←base，把 D405 搬到数采坐标系预览对齐，再在 "
                 "reference 系做多尺度点到面 ICP；未启用手动初值时才走 FPFH 全局粗配准。")

        self.edit_manual_config = self._path_row(
            self._registration_card, "手动初值配置",
            str(config.REFERENCE_MANUAL_ALIGNMENT), "json")
        self.chk_manual_alignment = QCheckBox(
            "使用手动初值：p_reference = T_reference←base · p_base",
            self._registration_card)
        self.chk_manual_alignment.setChecked(False)
        self._registration_card.body.addWidget(self.chk_manual_alignment)

        manual_box = QWidget(self._registration_card)
        manual_grid = QGridLayout(manual_box)
        manual_grid.setContentsMargins(0, 0, 0, 0)
        manual_grid.setSpacing(4)
        self.manual_spins = []
        for index, name in enumerate(("X", "Y", "Z", "RX", "RY", "RZ")):
            spin = self._dspin(-10000.0 if index < 3 else -360.0,
                               10000.0 if index < 3 else 360.0,
                               0.0, " mm" if index < 3 else " °",
                               2 if index < 3 else 3)
            manual_grid.addWidget(QLabel(name), index // 3 * 2, index % 3)
            manual_grid.addWidget(spin, index // 3 * 2 + 1, index % 3)
            self.manual_spins.append(spin)
        self._registration_card.body.addWidget(
            QLabel("D405/base → 数采/reference 初值（XYZ mm，RXYZ ° / XYZ欧拉）"))
        self._registration_card.body.addWidget(manual_box)

        manual_buttons = QWidget(self._registration_card)
        manual_buttons_box = QHBoxLayout(manual_buttons)
        manual_buttons_box.setContentsMargins(0, 0, 0, 0)
        self.btn_manual_load = QPushButton("载入配置", manual_buttons)
        self.btn_manual_save = QPushButton("保存配置", manual_buttons)
        self.btn_manual_identity = QPushButton("单位阵", manual_buttons)
        self.btn_manual_preview = QPushButton("预览手动对齐", manual_buttons)
        for widget in (self.btn_manual_load, self.btn_manual_save,
                       self.btn_manual_identity, self.btn_manual_preview):
            manual_buttons_box.addWidget(widget)
        self._registration_card.body.addWidget(manual_buttons)
        self.lbl_manual = QLabel("手动初值尚未配置", self._registration_card)
        self.lbl_manual.setObjectName("lbl_hint")
        self.lbl_manual.setWordWrap(True)
        self._registration_card.body.addWidget(self.lbl_manual)

        self.combo_reference_sampling = QComboBox(self._registration_card)
        self.combo_reference_sampling.addItem("自动匹配 D405 点距（Mesh）", "auto")
        self.combo_reference_sampling.addItem("手动设置基准体素", "manual")
        self.combo_reference_sampling.addItem("原始点云 / Mesh 顶点", "vertices")
        self.spin_reference_voxel = self._dspin(0.5, 50.0, 4.0, " mm")
        self.spin_reference_voxel.setEnabled(False)
        self.combo_reference_sampling.currentIndexChanged.connect(
            lambda: self.spin_reference_voxel.setEnabled(self.combo_reference_sampling.currentData() == "manual"))
        self._registration_card.add_row("基准采样", self.combo_reference_sampling)
        self._registration_card.add_row("手动基准体素", self.spin_reference_voxel)
        self.lbl_reference_sampling = QLabel(self._registration_card)
        self.lbl_reference_sampling.setWordWrap(True)
        self.lbl_reference_sampling.hide()
        self._registration_card.body.addWidget(self.lbl_reference_sampling)

        self.spin_reg_voxel = self._dspin(2.0, 50.0,
                                           config.REFERENCE_REG_VOXEL_M * 1000.0, " mm")
        self.spin_global_distance = self._dspin(
            5.0, 200.0, config.REFERENCE_REG_GLOBAL_DISTANCE_M * 1000.0, " mm")
        self.spin_coarse_normal = self._dspin(2.0, 150.0, config.REFERENCE_REG_NORMAL_RADIUS_M * 1000.0, " mm")
        self.spin_coarse_feature = self._dspin(4.0, 200.0, config.REFERENCE_REG_FEATURE_RADIUS_M * 1000.0, " mm")
        self.spin_ransac = QSpinBox(self._registration_card)
        self.spin_ransac.setRange(1000, 2_000_000)
        self.spin_ransac.setSingleStep(10_000)
        self.spin_ransac.setValue(int(config.REFERENCE_REG_RANSAC_ITER))
        self.spin_ransac.setFixedWidth(112)
        self._registration_card.add_row("粗配准体素", self.spin_reg_voxel)
        self._registration_card.add_row("粗配准法向半径", self.spin_coarse_normal)
        self._registration_card.add_row("FPFH 特征半径", self.spin_coarse_feature)
        self._registration_card.add_row("全局对应距离", self.spin_global_distance)
        self._registration_card.add_row("RANSAC 上限", self.spin_ransac)

        fine = QWidget(self._registration_card)
        grid = QGridLayout(fine)
        grid.setContentsMargins(0, 4, 0, 0)
        for col, text in enumerate(('精配准', '体素 mm', '法向 mm', '对应 mm', '迭代')):
            grid.addWidget(QLabel(text, fine), 0, col)
        self.fine_spins = []
        for i, stage in enumerate(reference.RegistrationSettings().fine_stages(), start=1):
            grid.addWidget(QLabel(f'第 {i} 级', fine), i, 0)
            values = (stage.voxel_m * 1000., stage.normal_radius_m * 1000., stage.distance_m * 1000.)
            distance_widgets = [self._dspin(.1, 100., value, '') for value in values]
            iterations = QSpinBox(fine)
            iterations.setRange(1, 500)
            iterations.setValue(stage.max_iter)
            row = [*distance_widgets, iterations]
            for column, widget in enumerate(row, start=1):
                widget.setFixedWidth(61)
                grid.addWidget(widget, i, column)
            self.fine_spins.append(row)
        self.fine_controls = fine
        self._registration_card.body.addWidget(fine)

        self.chk_source_roi = QCheckBox("配准只使用现场裁剪盒内点", self._registration_card)
        self.chk_source_roi.setChecked(False)
        self._registration_card.body.addWidget(self.chk_source_roi)

        row = QWidget(self._registration_card)
        row_box = QHBoxLayout(row)
        row_box.setContentsMargins(0, 0, 0, 0)
        self.btn_roi_fill = QPushButton("ROI填满源云", row)
        self.btn_roi_edit = QPushButton("编辑ROI", row)
        self.btn_roi_edit.setCheckable(True)
        self.btn_roi_clear = QPushButton("清除ROI", row)
        row_box.addWidget(self.btn_roi_fill)
        row_box.addWidget(self.btn_roi_edit)
        row_box.addWidget(self.btn_roi_clear)
        self._registration_card.body.addWidget(row)

        roi_file_row = QWidget(self._registration_card)
        roi_file_box = QHBoxLayout(roi_file_row)
        roi_file_box.setContentsMargins(0, 0, 0, 0)
        self.btn_roi_save = QPushButton("保存 ROI 到配置", roi_file_row)
        self.btn_roi_load = QPushButton("从配置载入 ROI", roi_file_row)
        roi_file_box.addWidget(self.btn_roi_save)
        roi_file_box.addWidget(self.btn_roi_load)
        self._registration_card.body.addWidget(roi_file_row)

        self.btn_register = QPushButton("自动配准并求变换矩阵", self._registration_card)
        self.btn_register.setObjectName("btn_primary")
        self._registration_card.body.addWidget(self.btn_register)

    def _build_compensation(self) -> None:
        self._tcp_card = Section(
            "工具头补偿 · 法兰 → 刷头 TCP",
            hint="填刷头接触点相对零工具法兰的位置；XYZ 用 mm，旋转用 °。生成及导出时自动保存配置。")
        self.edit_tcp_config = self._path_row(
            self._tcp_card, "TCP 配置", str(config.REFERENCE_TOOL_TCP), "json")
        tcp_box = QWidget(self._tcp_card)
        grid = QGridLayout(tcp_box)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(4)
        self.tcp_spins = []
        defaults = list(config.REFERENCE_TRAJECTORY_TCP_POSE)
        defaults = [value * 1000.0 for value in defaults[:3]] + [math.degrees(value) for value in defaults[3:]]
        for index, name in enumerate(("X", "Y", "Z", "RX", "RY", "RZ")):
            spin = self._dspin(-1000.0 if index < 3 else -360.0,
                               1000.0 if index < 3 else 360.0,
                               defaults[index], " mm" if index < 3 else " °", 2)
            grid.addWidget(QLabel(name), index // 3 * 2, index % 3)
            grid.addWidget(spin, index // 3 * 2 + 1, index % 3)
            self.tcp_spins.append(spin)
        self._tcp_card.body.addWidget(tcp_box)
        buttons = QWidget(self._tcp_card)
        row = QHBoxLayout(buttons)
        row.setContentsMargins(0, 0, 0, 0)
        self.btn_tcp_load = QPushButton("载入 TCP", buttons)
        self.btn_tcp_save = QPushButton("保存 TCP", buttons)
        self.btn_tcp_default = QPushButton("恢复 +Z 373mm", buttons)
        for button in (self.btn_tcp_load, self.btn_tcp_save, self.btn_tcp_default):
            row.addWidget(button)
        self._tcp_card.body.addWidget(buttons)
        self.lbl_tcp = QLabel(self._tcp_card)
        self.lbl_tcp.setWordWrap(True)
        self._tcp_card.body.addWidget(self.lbl_tcp)
        self.lbl_tcp_file = hint_label("启动时自动载入该 JSON；更换刷头后修改并保存。")
        self._tcp_card.body.addWidget(self.lbl_tcp_file)

        self._base_card = Section(
            "底盘位置补偿 · 采图 Base → 当前 Base",
            hint="填写当前机械臂 Base 原点在采图时 Base 下的位置及转角。正装平地使用 ΔX、ΔY、Δyaw；不填地面安装高度。")
        self.edit_base_config = self._path_row(
            self._base_card, "位移配置", str(config.REFERENCE_BASE_POSITION), "json")
        self.chk_base_position = QCheckBox("启用采图后的实际底盘/Base 位移补偿", self._base_card)
        self._base_card.body.addWidget(self.chk_base_position)
        box = QWidget(self._base_card)
        grid = QGridLayout(box)
        grid.setContentsMargins(0, 0, 0, 0)
        self.base_position_spins = []
        for index, name in enumerate(("ΔX", "ΔY", "Δyaw")):
            spin = self._dspin(-10000 if index < 2 else -360,
                               10000 if index < 2 else 360, 0,
                               " mm" if index < 2 else " °", 2)
            grid.addWidget(QLabel(name), 0, index)
            grid.addWidget(spin, 1, index)
            self.base_position_spins.append(spin)
        self._base_card.body.addWidget(box)
        buttons = QWidget(self._base_card)
        row = QHBoxLayout(buttons)
        row.setContentsMargins(0, 0, 0, 0)
        self.btn_base_load = QPushButton("载入位移", buttons)
        self.btn_base_save = QPushButton("保存位移", buttons)
        self.btn_base_reset = QPushButton("归零并关闭", buttons)
        for button in (self.btn_base_load, self.btn_base_save, self.btn_base_reset):
            row.addWidget(button)
        self._base_card.body.addWidget(buttons)
        self.lbl_base_position = QLabel(self._base_card)
        self.lbl_base_position.setWordWrap(True)
        self._base_card.body.addWidget(self.lbl_base_position)
        self._base_card.body.addWidget(hint_label(
            "实际沿旧 Base -X 移动300mm：填 ΔX=-300，目标在新 Base 的 X 自动增加300mm。"
            "重新采图后请归零。底盘中心有安装偏置时，需先换算为机械臂 Base 的位移。"))
        self._update_compensation_summary()

    def _build_trajectory(self) -> None:
        self._trajectory_card = Section(
            "基准云轨迹 → 法兰轨迹",
            hint="可设法兰朝下，也可使用表面法向或导入的刷头 TCP 方向。"
                 "先换到当前 Base，再按工具 TCP 反算法兰。")
        self.combo_orientation = QComboBox(self._trajectory_card)
        self.combo_orientation.addItem("固定朝 Base -Z（推荐）", "base_negative_z")
        self.combo_orientation.addItem("沿基准云表面法向", "surface_normal")
        self.combo_orientation.addItem("沿用原始 TCP Z 轴", "original_tcp_z")
        i = self.combo_orientation.findData("original_tcp_z")
        self.combo_orientation.setItemData(i,
            "只保留Z方向；按轨迹切向重算X/Y，可能与原编辑器差很多。要三个轴一致请选保留完整TCP姿态。",
            Qt.ToolTipRole)
        self.combo_orientation.addItem("保留完整 TCP 姿态", "edited_tcp")
        default_mode = str(config.REFERENCE_TRAJECTORY_ORIENTATION_MODE)
        default_index = self.combo_orientation.findData(default_mode)
        self.combo_orientation.setCurrentIndex(max(0, default_index))
        self.spin_resample = self._dspin(0.0, 100.0,
                                         config.REFERENCE_TRAJECTORY_RESAMPLE_M * 1000.0,
                                         " mm")
        self.spin_normal_k = QSpinBox(self._trajectory_card)
        self.spin_normal_k.setRange(6, 200)
        self.spin_normal_k.setValue(int(config.REFERENCE_TRAJECTORY_NORMAL_K))
        self.spin_normal_k.setFixedWidth(105)
        self.spin_standoff = self._dspin(-200.0, 200.0,
                                         config.REFERENCE_TRAJECTORY_STANDOFF_M * 1000.0,
                                         " mm")
        self.chk_reverse_normal = QCheckBox("表面法向模式：整体反向", self._trajectory_card)
        self.chk_reverse_normal.setEnabled(
            self.combo_orientation.currentData() == "surface_normal")
        self._trajectory_card.add_row("轨迹姿态", self.combo_orientation)
        self._trajectory_card.add_row("插值间距（0保留）", self.spin_resample)
        self._trajectory_card.add_row("法向近邻数", self.spin_normal_k)
        self._trajectory_card.add_row("表面退让", self.spin_standoff)
        self._trajectory_card.body.addWidget(self.chk_reverse_normal)

        edit_row = QWidget(self._trajectory_card)
        edit_box = QHBoxLayout(edit_row)
        edit_box.setContentsMargins(0, 0, 0, 0)
        self.btn_pick = QPushButton("在基准云点选", edit_row)
        self.btn_pick.setCheckable(True)
        self.btn_new_segment = QPushButton("新段", edit_row)
        self.btn_undo = QPushButton("撤销点", edit_row)
        self.btn_clear_path = QPushButton("清空", edit_row)
        for widget in (self.btn_pick, self.btn_new_segment, self.btn_undo, self.btn_clear_path):
            edit_box.addWidget(widget)
        self._trajectory_card.body.addWidget(edit_row)

        save_row = QWidget(self._trajectory_card)
        save_box = QHBoxLayout(save_row)
        save_box.setContentsMargins(0, 0, 0, 0)
        self.btn_save_poly = QPushButton("另存编辑轨迹 .poly", save_row)
        self.btn_generate = QPushButton("生成法兰轨迹", save_row)
        self.btn_generate.setObjectName("btn_primary")
        save_box.addWidget(self.btn_save_poly)
        save_box.addWidget(self.btn_generate)
        self._trajectory_card.body.addWidget(save_row)
        self.btn_surface_editor = QPushButton("高级轨迹编辑：拖点 / 圆滑 / 姿态 / 工程", self._trajectory_card)
        self.btn_surface_editor.clicked.connect(self._open_surface_editor)
        self._trajectory_card.body.addWidget(self.btn_surface_editor)
        self.lbl_path = QLabel("轨迹尚未加载", self._trajectory_card)
        self.lbl_path.setObjectName("lbl_hint")
        self.lbl_path.setWordWrap(True)
        self._trajectory_card.body.addWidget(self.lbl_path)
        self._sync_pose_modes()

    def _build_result(self) -> None:
        self._result_card = Section("结果与导出")
        self.progress = QProgressBar(self._result_card)
        self.progress.setRange(0, 100)
        self.lbl_state = QLabel("空闲", self._result_card)
        self.lbl_state.setWordWrap(True)
        self.matrix_text = QPlainTextEdit(self._result_card)
        self.matrix_text.setReadOnly(True)
        self.matrix_text.setMaximumHeight(220)
        self.matrix_text.setPlaceholderText(
            "完成配准后显示 T_reference←base 与 T_base←reference")
        self.btn_export = QPushButton("导出矩阵、对齐云和法兰轨迹", self._result_card)
        self._result_card.body.addWidget(self.progress)
        self._result_card.body.addWidget(self.lbl_state)
        self._result_card.body.addWidget(self.matrix_text)
        self._result_card.body.addWidget(self.btn_export)

    def _build_view(self) -> None:
        self._view_card = Section(
            "三维预览与轨迹点选",
            hint="D405源：框源云 ROI；基准云：可左键点选轨迹；配准叠加：检查双色点云；"
                 "最终法兰：检查中心线、段首尾和 XYZ 姿态轴。")
        tools = QWidget(self._view_card)
        tools_box = QHBoxLayout(tools)
        tools_box.setContentsMargins(0, 0, 0, 0)
        self.combo_view = QComboBox(tools)
        self.combo_view.addItem("D405 源云（基座系）", "source")
        self.combo_view.addItem("数采基准云（数采系）", "reference")
        self.combo_view.addItem("手动初值叠加（数采系）", "manual")
        self.combo_view.addItem("配准叠加（基座系）", "overlay")
        self.combo_view.addItem("轨迹预览（当前Base系）", "flange")
        self.combo_path_role = QComboBox(tools)
        self.combo_path_role.addItem("刷头TCP接触轨迹", "tcp")
        self.combo_path_role.addItem("法兰原点轨迹", "flange")
        self.combo_path_role.addItem("TCP与法兰同时显示", "both")
        self.combo_path_role.setToolTip("贴在曲面上的是刷头TCP；法兰按工具长度偏置。两者使用同一Base坐标系。")
        self.btn_fit = QPushButton("适应视图", tools)
        self.lbl_view = QLabel("尚未加载", tools)
        self.lbl_view.setObjectName("lbl_hint")
        tools_box.addWidget(QLabel("显示"))
        tools_box.addWidget(self.combo_view)
        tools_box.addWidget(self.combo_path_role)
        self.combo_path_role.currentIndexChanged.connect(self._refresh_view)
        tools_box.addWidget(self.btn_fit)
        tools_box.addWidget(self.lbl_view, 1)

        self.cloud = CloudView(self._view_card)
        self.cloud.set_max_points(int(config.STITCH_VIEW_MAX_POINTS))
        self.cloud.set_empty_text("加载 D405 拼接云和数采基准云后在这里预览")
        self.trajectory_table = PoseTable(TRAJECTORY_COLUMNS, parent=self._view_card)
        self.trajectory_table.table.setMaximumHeight(190)
        self._view_card.body.addWidget(tools)
        self._view_card.body.addWidget(self.cloud, 1)
        # Geometric trajectory preview lives in ⑥; keep the legacy data adapter hidden.
        self.trajectory_table.hide()

    def _wire(self) -> None:
        self.btn_load.clicked.connect(lambda: self._emit("reference.load", "加载点云与轨迹"))
        self.btn_register.clicked.connect(
            lambda: self._emit("reference.register", "基准点云配准"))
        self.btn_generate.clicked.connect(
            lambda: self._emit("reference.generate", "生成法兰轨迹"))
        self.btn_export.clicked.connect(
            lambda: self._emit("reference.export", "导出配准与轨迹"))
        self.btn_save_poly.clicked.connect(self._request_save_poly)
        self.btn_manual_load.clicked.connect(
            lambda: self._emit("reference.manual_load", "载入手动对齐配置"))
        self.btn_manual_save.clicked.connect(
            lambda: self._emit("reference.manual_save", "保存手动对齐配置"))
        self.btn_manual_identity.clicked.connect(self._manual_identity)
        self.btn_manual_preview.clicked.connect(self._manual_preview)
        self.btn_tcp_load.clicked.connect(lambda: self._emit("reference.tcp_load", "载入工具 TCP"))
        self.btn_tcp_save.clicked.connect(lambda: self._emit("reference.tcp_save", "保存工具 TCP"))
        self.btn_tcp_default.clicked.connect(self._tcp_default)
        self.btn_base_load.clicked.connect(lambda: self._emit("reference.base_load", "载入底盘位移"))
        self.btn_base_save.clicked.connect(lambda: self._emit("reference.base_save", "保存底盘位移"))
        self.btn_base_reset.clicked.connect(self._base_reset)
        self.edit_source.textChanged.connect(self._source_changed)
        for spin in (self.tcp_spins + self.base_position_spins
                     + [self.spin_resample, self.spin_normal_k, self.spin_standoff]):
            spin.valueChanged.connect(self._trajectory_parameters_changed)
        self.chk_base_position.toggled.connect(self._trajectory_parameters_changed)
        self.chk_reverse_normal.toggled.connect(self._trajectory_parameters_changed)
        self.combo_orientation.currentIndexChanged.connect(self._trajectory_parameters_changed)
        for spin in self.manual_spins:
            spin.editingFinished.connect(self._manual_changed)
        self.combo_view.currentIndexChanged.connect(lambda _index: self._refresh_view())
        self.btn_fit.clicked.connect(self.cloud.fit_view)
        self.btn_roi_fill.clicked.connect(self._fill_roi)
        self.btn_roi_edit.toggled.connect(self._toggle_roi)
        self.btn_roi_clear.clicked.connect(self._clear_roi)
        self.btn_roi_save.clicked.connect(
            lambda: self._emit("reference.roi_save", "保存配准 ROI"))
        self.btn_roi_load.clicked.connect(
            lambda: self._emit("reference.roi_load", "载入配准 ROI"))
        self.cloud.box_changed.connect(self._on_box_changed)
        self.cloud.edit_mode_changed.connect(self.btn_roi_edit.setChecked)
        self.btn_pick.toggled.connect(self._toggle_pick)
        self.combo_orientation.currentIndexChanged.connect(
            lambda _index: self.chk_reverse_normal.setEnabled(
                self.combo_orientation.currentData() == "surface_normal"))
        self.cloud.point_picked.connect(self._on_point_picked)
        self.btn_new_segment.clicked.connect(self._new_segment)
        self.btn_undo.clicked.connect(self._undo_point)
        self.btn_clear_path.clicked.connect(self._clear_paths)

    # ============================================================ 参数/动作
    def _update_compensation_summary(self) -> None:
        values = [spin.value() for spin in self.tcp_spins]
        simple = all(abs(values[i]) < 1e-8 for i in (0, 1, 3, 4, 5))
        self.lbl_tcp.setText(
            f"TCP 沿法兰 +Z {values[2]:g} mm；Z 朝 Base -Z 时，法兰相对接触点上移 {values[2]:g} mm。"
            if simple else "TCP 为一般六维偏置；系统按 T_base←flange = T_base←tool × inv(T_flange←tool) 计算。")
        enabled = self.chk_base_position.isChecked()
        dx, dy, yaw = [spin.value() for spin in self.base_position_spins]
        entered = f"X {dx:+g} mm，Y {dy:+g} mm，Yaw {yaw:+g}°"
        self.lbl_base_position.setText(
            f"下次生成采用 {entered}。这是当前 Base 在采图 Base 中的位姿，轨迹使用其逆变换。"
            if enabled else f"补偿关闭，输入 {entered} 未应用。下次生成按采图 Base 与当前 Base 重合处理。")

    def _trajectory_parameters_changed(self, *_args) -> None:
        self._update_compensation_summary()
        self._refresh_current_matrix()
        if self._trajectory is not None:
            self._trajectory = None
            self.trajectory_table.set_rows([])
            self.lbl_state.setText("补偿/轨迹参数已修改，请重新生成预览；导出会按当前参数重新计算。")
            self._refresh_view()
        self.trajectory_parameters_changed.emit()

    def _refresh_current_matrix(self) -> None:
        if self._registration is None:
            return
        text = self.matrix_text.toPlainText().split("\n\n当前 Base")[0]
        settings = reference.TrajectorySettings.from_params(self.params())
        if settings.base_position_enabled:
            matrix = reference.base_position_matrices(
                settings, self._registration["T_base_from_reference"])["T_current_base_from_reference"]
            text += "\n\n当前 Base ← reference（⑥生成预览，⑤保存仍为采图Base）:\n" + "\n".join(
                "  " + " ".join(f"{value:+.8f}" for value in row) for row in matrix)
        self.matrix_text.setPlainText(text)

    def set_tool_tcp(self, data: dict) -> None:
        if any(not spin.minimum() <= value <= spin.maximum()
               for spin, value in zip(self.tcp_spins, data["pose_mm_deg"])):
            raise reference.ReferenceRegistrationError("TCP 超出界面支持范围（XYZ ±1000mm / RXYZ ±360°）")
        for spin, value in zip(self.tcp_spins, data["pose_mm_deg"]):
            old = spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(old)
        self.edit_tcp_config.setText(data["path"])
        self.lbl_tcp_file.setText("配置：" + data["path"])
        self._trajectory_parameters_changed()

    def set_base_position(self, data: dict) -> None:
        if any(not spin.minimum() <= value <= spin.maximum()
               for spin, value in zip(self.base_position_spins, data["xyyaw_mm_deg"])):
            raise reference.ReferenceRegistrationError("底盘/Base 位移超出界面支持范围（XY ±10000mm / yaw ±360°）")
        for spin, value in zip(self.base_position_spins, data["xyyaw_mm_deg"]):
            old = spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(old)
        old = self.chk_base_position.blockSignals(True)
        self.chk_base_position.setChecked(data["enabled"])
        self.chk_base_position.blockSignals(old)
        self.edit_base_config.setText(data["path"])
        self._trajectory_parameters_changed()

    def _tcp_default(self) -> None:
        for spin, value in zip(self.tcp_spins, (0, 0, 373, 0, 0, 0)):
            spin.setValue(value)
        self._trajectory_parameters_changed()

    def _base_reset(self) -> None:
        self.chk_base_position.setChecked(False)
        for spin in self.base_position_spins:
            spin.setValue(0)
        self._trajectory_parameters_changed()

    def _source_changed(self, *_args) -> None:
        if self.chk_base_position.isChecked():
            self.chk_base_position.setChecked(False)
            self.lbl_base_position.setText("D405 源云已更换，旧底盘位移已关闭；请按新采图位置重新配置。")

    def _browse(self, edit: QLineEdit, kind: str) -> None:
        start = edit.text().strip() or str(config.ROOT_DIR)
        if kind == "directory":
            value = QFileDialog.getExistingDirectory(self, "选择输出目录", start)
        else:
            if kind == "cloud":
                filters = "现场点云和④单帧 (*.npz *.xyz *.txt *.csv *.ply *.pcd scan.json);;所有文件 (*)"
            elif kind == "reference":
                filters = "点云和 Mesh (*.npz *.xyz *.txt *.csv *.ply *.pcd *.obj *.stl *.off);;所有文件 (*)"
            elif kind == "json":
                filters = "手动对齐配置 (*.json);;所有文件 (*)"
            else:
                filters = "轨迹 (*.poly *.txt *.json);;所有文件 (*)"
            value, _selected = QFileDialog.getOpenFileName(self, "选择文件", start, filters)
        if value:
            edit.setText(value)

    def manual_matrix(self) -> np.ndarray:
        """当前六个框对应的 ``T_reference_from_base``。"""
        return reference.pose_mm_deg_to_matrix(
            [spin.value() for spin in self.manual_spins])

    def set_manual_alignment(self, data: dict) -> None:
        """由 JSON 加载结果回填手动初值；模板 configured=false 时不自动启用。"""
        previous_manual = self.manual_matrix()
        values = data.get("pose_mm_deg") or reference.matrix_to_pose_mm_deg(data["matrix"])
        for spin, value in zip(self.manual_spins, values):
            spin.blockSignals(True)
            spin.setValue(float(value))
            spin.blockSignals(False)
        configured = bool(data.get("configured", True))
        self.chk_manual_alignment.setChecked(configured)
        roi = data.get("source_roi_base_m")
        if roi is None:
            self._source_roi = None
            self.chk_source_roi.setChecked(False)
        else:
            values = np.asarray(roi, dtype=np.float64).reshape(2, 3)
            self._source_roi = (values[0].copy(), values[1].copy())
            self.chk_source_roi.setChecked(True)
        if configured:
            self.lbl_manual.setText(
                f"已载入：{data.get('path', '')} · 方向 D405/base → 数采/reference"
                + (" · 含 base 系 ROI" if roi is not None else " · 不含 ROI"))
        else:
            self.lbl_manual.setText("当前 JSON 是未配置模板（configured=false）；"
                                    "请调整六维初值、预览后再保存"
                                    + ("；其中已保存 base 系 ROI" if roi is not None else ""))
        if self._loaded is not None:
            if not np.allclose(previous_manual, self.manual_matrix(), atol=1e-10):
                self._invalidate_registration_preview()
            self._refresh_view()

    def _manual_changed(self) -> None:
        self.chk_manual_alignment.setChecked(True)
        self.lbl_manual.setText("手动初值已修改但尚未保存；方向 D405/base → 数采/reference")
        self._invalidate_registration_preview()
        if self.combo_view.currentData() == "manual":
            self._refresh_view()

    def _invalidate_registration_preview(self):
        if self._registration is not None:
            self._registration = None
            self._trajectory = None
            self.matrix_text.clear()
            self.registration_invalidated.emit()
            self.trajectory_parameters_changed.emit()
            self.lbl_state.setText("手动初值已变化，旧配准/生成预览已失效；请重新配准，再在⑥生成或更新轨迹坐标。")
            self._refresh_view()

    def _manual_identity(self) -> None:
        for spin in self.manual_spins:
            spin.blockSignals(True)
            spin.setValue(0.0)
            spin.blockSignals(False)
        self._manual_changed()

    def _manual_preview(self) -> None:
        index = self.combo_view.findData("manual")
        if index >= 0:
            self.combo_view.setCurrentIndex(index)
        self._refresh_view()

    def params(self) -> dict:
        roi = self._source_roi if self.chk_source_roi.isChecked() else None
        return {
            "source_path": self.edit_source.text().strip(),
            "reference_path": self.edit_reference.text().strip(),
            "trajectory_path": self.edit_poly.text().strip(),
            "output_dir": self.edit_output.text().strip(),
            "source_unit": self.combo_source_unit.currentData(),
            "reference_unit": self.combo_reference_unit.currentData(),
            "reference_sampling": self.combo_reference_sampling.currentData(),
            "reference_voxel_mm": self.spin_reference_voxel.value(),
            "voxel_mm": self.spin_reg_voxel.value(),
            "normal_radius_mm": self.spin_coarse_normal.value(),
            "feature_radius_mm": self.spin_coarse_feature.value(),
            "global_distance_mm": self.spin_global_distance.value(),
            "ransac_iter": self.spin_ransac.value(),
            "icp_voxels_mm": [stage[0].value() for stage in self.fine_spins],
            "icp_normal_radii_mm": [stage[1].value() for stage in self.fine_spins],
            "icp_scales_mm": [stage[2].value() for stage in self.fine_spins],
            "icp_iterations": [stage[3].value() for stage in self.fine_spins],
            "manual_config_path": self.edit_manual_config.text().strip(),
            "use_manual_alignment": self.chk_manual_alignment.isChecked(),
            "manual_pose_mm_deg": [spin.value() for spin in self.manual_spins],
            "T_reference_from_base_manual": self.manual_matrix().tolist(),
            "source_roi": None if roi is None else [roi[0].tolist(), roi[1].tolist()],
            "paths_reference": [item.tolist() for item in self._paths_ref if len(item)],
            "reference_quaternions": (None if self._editor_quaternions is None else
                                       [q.tolist() for p, q in zip(self._paths_ref, self._editor_quaternions) if len(p)]),
            "resample_mm": self.spin_resample.value(),
            "normal_k": self.spin_normal_k.value(),
            "standoff_mm": self.spin_standoff.value(),
            "orientation_mode": self.combo_orientation.currentData(),
            "reverse_normal": self.chk_reverse_normal.isChecked(),
            "tcp_pose": [spin.value() for spin in self.tcp_spins],
            "tcp_config_path": self.edit_tcp_config.text().strip(),
            "base_config_path": self.edit_base_config.text().strip(),
            "base_position_enabled": self.chk_base_position.isChecked(),
            "base_position_xyyaw_mm_deg": [spin.value() for spin in self.base_position_spins],
        }

    def _load_registration(self):
        path,_=QFileDialog.getOpenFileName(self,"载入采图Base←数采配准",self.edit_output.text(),"JSON (*.json)")
        if not path:return
        try:
            if self._loaded is None:raise ValueError('请先加载与配准文件对应的两份点云')
            from calib.registration_document import load_registration
            result=load_registration(path,self._loaded)
            host=self.window()
            host._reference_registration=result;host._reference_trajectory=None
            self.set_registration(result);host.authoring_panel.set_registration(result)
        except Exception as e:self.lbl_state.setText('载入配准失败：'+str(e))

    def _emit(self, cmd: str, label: str) -> None:
        self.action_requested.emit(cmd, label, self.params())

    def _request_save_poly(self) -> None:
        default = Path(self.edit_poly.text().strip() or config.REFERENCE_TRAJECTORY)
        suggested = default.with_name(default.stem + "_edited.poly")
        value, _selected = QFileDialog.getSaveFileName(
            self, "另存编辑轨迹", str(suggested), "轨迹 (*.poly);;所有文件 (*)")
        if value:
            params = self.params()
            params["save_poly_path"] = value
            self.action_requested.emit("reference.save_poly", "保存编辑轨迹", params)

    # ============================================================ 结果入口
    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        self._tcp_card.setEnabled(not self._busy)
        self._base_card.setEnabled(not self._busy)
        self._trajectory_card.setEnabled(not self._busy)
        self.combo_reference_sampling.setEnabled(not busy)
        self.spin_reference_voxel.setEnabled(not busy and self.combo_reference_sampling.currentData() == "manual")
        for control in (self.spin_reg_voxel, self.spin_coarse_normal, self.spin_coarse_feature,
                        self.spin_global_distance, self.spin_ransac, self.fine_controls):
            control.setEnabled(not busy)
        for widget in (self.btn_load, self.btn_register, self.btn_generate, self.btn_export,
                       self.btn_save_poly, self.btn_manual_load, self.btn_manual_save,
                       self.btn_roi_save, self.btn_roi_load):
            widget.setEnabled(not self._busy)
        if busy:
            self.progress.setRange(0, 100)

    def set_progress(self, percent: int, text: str) -> None:
        self.progress.setValue(max(0, min(100, int(percent))))
        self.lbl_state.setText(str(text))

    def set_failed(self, message: str) -> None:
        self.set_busy(False)
        self.lbl_state.setText(f"失败：{message}")

    def set_loaded(self, data: dict) -> None:
        self._loaded = data
        self._registration = None
        self._trajectory = None
        self.btn_roi_edit.setChecked(False)
        self.btn_pick.setChecked(False)
        self.set_reference_trajectory(data.get("trajectory"))
        source = data["source"]
        target = data["reference"]
        triangles = target.get("triangles")
        reference_description = (f"Mesh {len(target['xyz']):,} 顶点 / {len(triangles):,} 三角面"
                                 if triangles is not None else f"基准 {len(target['xyz']):,} 点")
        self.lbl_reference_sampling.hide()
        views = len(source.get('views') or ())
        source_type = '④单帧已转 Base' if source.get('single_view_transform') is not None else '现场 Base 点云'
        evidence = f' · 深度视角 {views}/{source["expected_views"]}' if source.get('expected_views') else ''
        self.lbl_files.setText(
            f"{source_type} {len(source['xyz']):,} 点（{source['unit']}）{evidence} · "
            f"{reference_description}（{target['unit']}） · "
            f"轨迹 {sum(len(item) for item in self._paths_ref)} 点/{len(self._paths_ref)} 段")
        self.combo_view.setCurrentIndex(0)
        self.matrix_text.clear()
        self.trajectory_table.set_rows([])
        self.set_progress(100, "文件加载完成。可框选现场工件，或直接配准")
        self.set_busy(False)
        self._refresh_view()

    def set_registration(self, result: dict) -> None:
        self._registration = result
        self._trajectory = None
        sampling = result.get("reference_sampling")
        self.lbl_reference_sampling.setVisible(sampling is not None)
        if sampling:
            self.lbl_reference_sampling.setText(
                f"配准用基准 {sampling['reference_sampled_points']:,} 点 · "
                f"体素 {sampling['voxel_mm']:.2f} mm\n"
                f"点距中位数 D405 {sampling['d405_spacing_mm']:.2f} mm / "
                f"基准 {sampling['sampled_spacing_mm']:.2f} mm")
        matrix_ref_base = np.asarray(result["T_reference_from_base"], dtype=np.float64)
        matrix_base_ref = np.asarray(result["T_base_from_reference"], dtype=np.float64)
        manual = result.get("T_reference_from_base_manual")
        blocks = []
        if manual is not None:
            blocks.append("手动初值 T_reference←base:\n" + "\n".join(
                "  " + " ".join(f"{value:+.8f}" for value in row)
                for row in np.asarray(manual)))
        blocks.append("最终 T_reference←captureBase（采图 D405→数采）:\n" + "\n".join(
            "  " + " ".join(f"{value:+.8f}" for value in row)
            for row in matrix_ref_base))
        blocks.append("最终 T_captureBase←reference（轨迹→采图基座）:\n" + "\n".join(
            "  " + " ".join(f"{value:+.8f}" for value in row)
            for row in matrix_base_ref))
        from calib.coordinate_trace import registration_trace,format_trace
        trace=format_trace(registration_trace(result,inputs=self._loaded or {}))
        self.matrix_text.setPlainText(trace)
        host=self.window()
        if hasattr(host,'log'):host.log('INFO','⑤ '+trace)
        self._refresh_current_matrix()
        metric = result.get("metrics") or {}
        weak = not reference.registration_fit_passed(metric)
        prefix = (result.get("registration_reused") or
                  ("配准完成但贴合较弱，请调 ROI 并检查叠加" if weak else "配准完成"))
        if metric.get('kind') == 'visible_point_to_mesh':
            def mm(key):
                value = metric.get(key)
                return '—' if value is None else f'{value:.2f}'

            reverse = metric.get('reverse_coverage') or {}
            theoretical = reverse.get('theoretical_visible_area_fraction')
            visibility = f'{theoretical:.1%}' if theoretical is not None else '未知（仅用点云支持）'
            reverse_fit = reverse.get('visible_within_10mm')
            coverage = (f'可见区 10 mm 内覆盖 {reverse_fit:.1%}' if reverse_fit is not None
                        else f'已观测区 10 mm 内覆盖 {reverse.get("within_10mm", 0):.1%}')
            gaps = ''
            if theoretical is not None:
                gaps = (f"\n视野外或自遮挡 {reverse.get('outside_view_or_self_occluded_area_fraction', 0):.1%} · "
                        f"缺深度 {reverse.get('visible_missing_depth_area_fraction', 0):.1%} · "
                        f"深度不一致 {reverse.get('visible_depth_disagreement_area_fraction', 0):.1%}")
            self.lbl_reference_sampling.setVisible(True)
            self.lbl_reference_sampling.setText(
                f"现场点→Mesh · Median / P90 / P95 {mm('median_mm')} / {mm('p90_mm')} / {mm('p95_mm')} mm\n"
                f"模板理论可见 {visibility} · 实际观测 {reverse.get('observed_area_fraction', 0):.1%} · "
                f"未知 {reverse.get('unknown_area_fraction', 1):.1%}\n"
                f"{coverage} · 几何秩 {metric.get('geometry_rank', 0)}/6{gaps}")
            self.set_progress(100, f"{prefix} · Point-to-Mesh · 有效评价 {metric.get('count', 0):,} 点")
        else:
            self.set_progress(100, f"{prefix}：中位 {metric.get('median_mm', 0):.2f} mm · "
                              f"P90 {metric.get('p90_mm', 0):.2f} mm · "
                              f"10mm内 {metric.get('within_10mm', 0)*100:.1f}%")
        self.combo_view.setCurrentIndex(self.combo_view.findData("overlay"))
        self.set_busy(False)
        self._refresh_view()

    def set_trajectory(self, result: dict) -> None:
        self._trajectory = result
        rows = []
        for segment in result["segments"]:
            for index, pose in enumerate(np.asarray(segment["flange_poses"])):
                display = [value * 1000.0 for value in pose[:3]] \
                    + [math.degrees(value) for value in pose[3:]]
                rows.append([str(segment["segment"] + 1), str(index + 1)]
                            + [f"{value:+.2f}" for value in display])
        self.trajectory_table.set_rows(rows[:200])
        self.set_progress(100, f"已生成 {len(rows)} 个已补偿法兰位姿 / {len(result['segments'])} 段；"
                          "尚未做 IK、碰撞和关节限位检查")
        self.combo_view.setCurrentIndex(self.combo_view.findData("flange"))
        self.set_busy(False)
        self._refresh_view()

    # ============================================================ 视图/轨迹编辑
    def set_reference_trajectory(self, trajectory):
        from trajectory_editor.core import quaternions
        trajectory = trajectory or {}
        paths = [np.asarray(p, dtype=np.float64).copy() for p in trajectory.get("segments", [])]
        rotations = trajectory.get("quaternions")
        if rotations is not None:
            if len(paths) != len(rotations):
                raise ValueError("轨迹段数与逐点姿态不一致")
            rotations = [quaternions(q, len(p)) for p, q in zip(paths, rotations)]
        default_radius = float(coverage_radii(trajectory.get('default_coverage_radius_m',DEFAULT_RADIUS_M),1)[0])
        radii = trajectory.get('coverage_radii_m')
        if radii is None:
            radii = [default_radius]*len(paths)
        if len(radii)!=len(paths):
            raise ValueError('轨迹段数与逐点覆盖半径不一致')
        radii = [coverage_radii(value,len(path)) for path,value in zip(paths,radii)]
        names = trajectory.get('segment_names')
        if not names or len(names)!=len(paths):
            names = [f'轨迹段 {index+1}' for index in range(len(paths))]
        self._paths_ref = paths
        self._editor_quaternions = rotations
        self._coverage_default_radius = default_radius
        self._coverage_radii = radii
        self._segment_names = list(names)
        self._pose_source = "导入" if rotations is not None else None
        self._active_segment = max(0, len(paths) - 1)
        self._sync_pose_modes()
        if rotations is not None:
            # A fresh pose-bearing import starts from the original 6D poses.
            # The operator can choose Z-only after this import if desired.
            self.combo_orientation.setCurrentIndex(self.combo_orientation.findData("edited_tcp"))
            self.spin_resample.setValue(0.)
            self.spin_standoff.setValue(0.)
        self._update_path_label()

    def _sync_pose_modes(self):
        available = self._editor_quaternions is not None and any(len(p) for p in self._paths_ref)
        for mode in reference.POSE_ORIENTATION_MODES:
            index = self.combo_orientation.findData(mode)
            self.combo_orientation.model().item(index).setEnabled(available)
        if not available and self.combo_orientation.currentData() in reference.POSE_ORIENTATION_MODES:
            self.combo_orientation.setCurrentIndex(self.combo_orientation.findData("base_negative_z"))

    def _clear_editor_orientations(self):
        self._editor_quaternions = None
        self._pose_source = None
        self._sync_pose_modes()

    def _open_surface_editor(self):
        """A modal offline authoring view. It never imports hardware/controller modules."""
        try:
            from scipy.spatial.transform import Rotation
            from trajectory_editor.core import Document, Segment
            from trajectory_editor.gui import TrajectoryEditor
            if self._loaded is None:
                self.lbl_state.setText("请先加载参考点云；也可在 Windows 独立运行 python -m trajectory_editor")
                return
            if self._busy:
                return
            quats = self._editor_quaternions
            # Initialize from existing geometric TCP result whenever registration is available.
            if quats is None and self._registration is not None and any(len(p) for p in self._paths_ref):
                settings = reference.TrajectorySettings.from_params(self.params())
                if settings.orientation_mode in reference.POSE_ORIENTATION_MODES:
                    settings.orientation_mode = "base_negative_z"
                settings.resample_m = 0
                settings.standoff_m = 0
                result = reference.build_flange_trajectory(
                    self._paths_ref, self._loaded['reference']['xyz'],
                    self._registration['T_base_from_reference'], settings=settings)
                current_from_ref = result['base_position_compensation']['T_current_base_from_reference']
                nonempty = iter(result['segments'])
                quats = []
                for path in self._paths_ref:
                    if len(path):
                        tool = next(nonempty)['tool_matrices_base']
                        rotation_ref = np.asarray(current_from_ref)[:3, :3].T @ tool[:, :3, :3]
                        quats.append(Rotation.from_matrix(rotation_ref).as_quat())
                    else:
                        quats.append(np.empty((0, 4)))
            segments = [Segment(p, None if quats is None else quats[i], self._segment_names[i],self._coverage_radii[i])
                        for i, p in enumerate(self._paths_ref)]
            loaded_cloud = self._loaded['reference']
            doc = Document(segments or None, frame='reference',
                           cloud_path=loaded_cloud['path'],
                           cloud_unit='mm' if (loaded_cloud.get('scale') == .001
                                               or loaded_cloud.get('unit') in ('mm', 'mm(auto)')) else 'm',
                           default_radius_m=self._coverage_default_radius)
            dialog = TrajectoryEditor(self, document=doc, cloud_xyz=loaded_cloud['xyz'],
                                      cloud_rgb=loaded_cloud.get('rgb'), cloud_faces=loaded_cloud.get('triangles'),
                                      embedded=True)
            try:
                if dialog.exec_() != dialog.Accepted:
                    return
                segments = [s for s in dialog.doc.segments if len(s.xyz)]
                self._coverage_default_radius = dialog.doc.default_radius_m
            finally:
                dialog.deleteLater()
            self._paths_ref = [s.xyz.copy() for s in segments]
            self._editor_quaternions = [s.quat.copy() for s in segments] if segments else None
            self._coverage_radii = [s.radius_m.copy() for s in segments]
            self._segment_names = [s.name for s in segments]
            self._pose_source = "编辑" if segments else None
            self._sync_pose_modes()
            self._active_segment = 0
            self._trajectory = None
            self.spin_resample.setValue(0)  # The editor already resampled; preserve authored points.
            if segments:
                self.combo_orientation.setCurrentIndex(self.combo_orientation.findData('edited_tcp'))
            self.btn_pick.setChecked(False)
            self.trajectory_table.set_rows([])
            self._update_path_label()
            self._show_drawn_path()
            self.trajectory_parameters_changed.emit()
        except Exception as exc:
            self.lbl_state.setText(f'高级轨迹编辑失败：{exc}')

    def _on_box_changed(self, low, high) -> None:
        if self.combo_view.currentData() == "source":
            self._source_roi = None if low is None else (
                np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64))
            if low is not None:
                self.chk_source_roi.setChecked(True)

    def _fill_roi(self) -> None:
        self.combo_view.setCurrentIndex(0)
        if self.cloud.fill_box_from_cloud():
            self.chk_source_roi.setChecked(True)
            self.btn_roi_edit.setChecked(True)

    def _toggle_roi(self, enabled: bool) -> None:
        self.combo_view.setCurrentIndex(0)
        if not self.cloud.set_edit_mode(bool(enabled)):
            self.btn_roi_edit.setChecked(False)
        elif enabled and self.cloud.box() is not None:
            self.chk_source_roi.setChecked(True)

    def _clear_roi(self) -> None:
        self._source_roi = None
        self.cloud.clear_box()
        self.chk_source_roi.setChecked(False)

    def _toggle_pick(self, enabled: bool) -> None:
        if enabled:
            self.combo_view.setCurrentIndex(1)
            self.btn_roi_edit.setChecked(False)
        self.cloud.set_pick_enabled(bool(enabled))
        if self.combo_view.currentData() == "reference":
            self._refresh_view()

    def _show_drawn_path(self) -> None:
        registered = self._registration is not None
        mode = "overlay" if registered else "reference"
        index = self.combo_view.findData(mode)
        if index == self.combo_view.currentIndex():
            self._refresh_view()
        else:
            self.combo_view.setCurrentIndex(index)
        host = self.window()
        if hasattr(host, 'tabs'):
            host.tabs.setCurrentIndex(4)
        sampled = registered and self._registration.get("reference_points_used") is not None
        if sampled:
            text = '已将绘制轨迹叠加到配准用采样基准。到⑥可生成法兰轨迹。'
        elif registered:
            text = '已将绘制轨迹叠加到当前基准。到⑥可生成法兰轨迹。'
        else:
            text = '已应用绘制轨迹和 TCP 姿态。完成⑤配准后可在⑥生成法兰轨迹。'
        self.lbl_state.setText(text)

    def _on_point_picked(self, point) -> None:
        if self.combo_view.currentData() != "reference":
            return
        self._clear_editor_orientations()
        if not self._paths_ref:
            self._paths_ref.append(np.zeros((0, 3), dtype=np.float64))
            self._coverage_radii.append(np.empty(0))
            self._segment_names.append('轨迹段 1')
            self._active_segment = 0
        current = np.asarray(self._paths_ref[self._active_segment], dtype=np.float64).reshape(-1, 3)
        self._paths_ref[self._active_segment] = np.vstack([current, np.asarray(point).reshape(1, 3)])
        self._coverage_radii[self._active_segment] = np.append(
            self._coverage_radii[self._active_segment],self._coverage_default_radius)
        # 编辑轨迹不会改变两片点云之间的配准关系，只让已生成的法兰轨迹失效。
        self._trajectory = None
        self._update_path_label()
        self._refresh_view()

    def _new_segment(self) -> None:
        self._clear_editor_orientations()
        self._paths_ref.append(np.zeros((0, 3), dtype=np.float64))
        self._coverage_radii.append(np.empty(0))
        self._segment_names.append(f'轨迹段 {len(self._paths_ref)}')
        self._active_segment = len(self._paths_ref) - 1
        self._trajectory = None
        self.btn_pick.setChecked(True)
        self._update_path_label()

    def _undo_point(self) -> None:
        self._clear_editor_orientations()
        if not self._paths_ref:
            return
        current = self._paths_ref[self._active_segment]
        if len(current):
            self._paths_ref[self._active_segment] = current[:-1]
            self._coverage_radii[self._active_segment] = self._coverage_radii[self._active_segment][:-1]
        elif len(self._paths_ref) > 1:
            self._paths_ref.pop(self._active_segment)
            self._coverage_radii.pop(self._active_segment)
            self._segment_names.pop(self._active_segment)
            self._active_segment = len(self._paths_ref) - 1
        self._trajectory = None
        self._update_path_label()
        self._refresh_view()

    def _clear_paths(self) -> None:
        self._clear_editor_orientations()
        self._paths_ref = []
        self._coverage_radii = []
        self._segment_names = []
        self._active_segment = 0
        self._trajectory = None
        self._update_path_label()
        self._refresh_view()

    def _update_path_label(self) -> None:
        count = sum(len(item) for item in self._paths_ref)
        self.lbl_path.setText(f"基准系轨迹：{count} 点 / {len(self._paths_ref)} 段"
                              + (f" · 当前第 {self._active_segment + 1} 段"
                                 if count else "")
                              + (f"\n{self._pose_source}轨迹含逐点 TCP 姿态；核对编辑器时选保留完整 TCP 姿态。"
                                 if count and self._pose_source else
                                 "\n仅有 XYZ；沿用原姿态需导入 tcp_poses.json 或带姿态的配套文件。"
                                 if count else ""))

    def _refresh_view(self) -> None:
        if self._loaded is None:
            self.cloud.clear()
            return
        mode = self.combo_view.currentData()
        self.cloud.set_pick_enabled(self.btn_pick.isChecked() and mode == "reference")
        # clear_box 会发 box_changed；刷新源云视图时不能因此把已选 ROI 擦掉。
        saved_roi = self._source_roi
        self.cloud.blockSignals(True)
        self.cloud.clear_box()
        self.cloud.blockSignals(False)
        self._source_roi = saved_roi
        self.cloud.set_frames(None)
        source = self._loaded["source"]
        target = self._loaded["reference"]
        sampled = (self._registration or {}).get("reference_points_used")
        reference_xyz, reference_rgb = reference.registration_reference_view(target, self._registration)
        if mode == "source":
            self.cloud.set_cloud(source["xyz"], source.get("rgb"), fit=True,
                                 note="D405 / base", frame="base")
            self.cloud.set_paths([])
            if self._source_roi is not None:
                self.cloud.set_box(*self._source_roi)
            self.lbl_view.setText(self.cloud.stats_text())
            return
        if mode == "reference":
            picking = self.btn_pick.isChecked()
            self.cloud.set_cloud(target["xyz"] if picking else reference_xyz,
                                 target.get("rgb") if picking else reference_rgb, fit=True,
                                 note="配准用采样基准" if sampled is not None and not picking else "数采 / reference",
                                 frame="base")
            self.cloud.set_paths(self._paths_ref)
            self.lbl_view.setText(self.cloud.stats_text())
            return
        if mode == "manual":
            source_points = np.asarray(source["xyz"])
            if self.chk_source_roi.isChecked() and self._source_roi is not None:
                low, high = self._source_roi
                keep = np.all((source_points >= low) & (source_points <= high), axis=1)
                source_points = source_points[keep]
            moved = reference.transform_points(source_points, self.manual_matrix())
            points = np.vstack([moved, reference_xyz])
            ids = np.concatenate([np.zeros(len(moved), np.int32),
                                  np.ones(len(reference_xyz), np.int32)])
            self.cloud.set_cloud(points, None, ids, fit=True,
                                 note="样本1=D405经手动初值 · 样本2=数采基准",
                                 frame="reference")
            self.cloud.set_paths(self._paths_ref)
            self.lbl_view.setText(self.cloud.stats_text())
            return
        if self._registration is None:
            self.cloud.set_cloud(source["xyz"], source.get("rgb"), fit=True,
                                 note="尚未配准", frame="base")
            self.cloud.set_paths([])
            self.lbl_view.setText("尚未得到 T_base←reference")
            return
        aligned = np.asarray(self._registration["reference_aligned"])
        visibility = self._registration.get('reference_visible_aligned')
        if mode == 'overlay' and visibility is not None:
            aligned = np.asarray(visibility).reshape(-1, 3)
        elif sampled is not None:
            aligned = reference.transform_points(sampled, self._registration["T_base_from_reference"])
        source_used_raw = self._registration.get("source_points_used")
        if source_used_raw is None:
            source_used_raw = source["xyz"]
        source_used = np.asarray(source_used_raw)
        points = np.vstack([source_used, aligned])
        if mode == "flange" and self._trajectory is not None:
            compensation = self._trajectory.get("base_position_compensation") or {}
            motion = compensation.get("T_current_base_from_capture_base")
            if motion is not None:
                points = reference.transform_points(points, motion)
        ids = np.concatenate([np.zeros(len(source_used), np.int32), np.ones(len(aligned), np.int32)])
        self.cloud.set_cloud(points, None, ids, fit=True,
                             note="样本1=现场点云 · 样本2=" + ("Mesh 实测覆盖区域" if mode == 'overlay' and visibility is not None
                                                            else "配准用采样基准" if sampled is not None else "基准"),
                             frame="base")
        if mode == "flange":
            if self._trajectory is None:
                self.cloud.set_paths([])
                self.lbl_view.setText("尚未生成法兰轨迹")
                return
            flange_paths = []
            tcp_paths = []
            for segment in self._trajectory.get("segments", []):
                raw = segment.get("flange_matrices_base")
                if raw is None:
                    continue
                matrices = np.asarray(raw, dtype=np.float64).reshape(-1, 4, 4)
                if len(matrices):
                    flange_paths.append(matrices[:, :3, 3].copy())
                    tcp_paths.append(np.asarray(segment['tool_matrices_base'])[:, :3, 3].copy())
            role = self.combo_path_role.currentData()
            frames = np.asarray(self._trajectory.get(
                "tool_matrices" if role == 'tcp' else "flange_matrices", []), dtype=np.float64)
            frames = (frames.reshape(-1, 4, 4) if frames.size
                      else np.zeros((0, 4, 4), dtype=np.float64))
            paths = tcp_paths if role == 'tcp' else flange_paths if role == 'flange' else tcp_paths + flange_paths
            colors = ([(70, 235, 155)] * len(tcp_paths) if role == 'tcp' else
                      [(255, 214, 70)] * len(flange_paths) if role == 'flange' else
                      [(70, 235, 155)] * len(tcp_paths) + [(255, 214, 70)] * len(flange_paths))
            self.cloud.set_paths(
                paths, colors=colors,
                show_endpoints=True)
            self.cloud.set_frames(
                frames, axis_m=0.035,
                stride=max(1, int(math.ceil(len(frames) / 30))))
            self.cloud.set_note(
                f"{len(frames)} 位姿/{len(flange_paths)} 段 · "
                "绿线=刷头TCP · 黄线=法兰原点 · 点云与轨迹共用当前Base变换")
            self.lbl_view.setText(
                f"{len(frames)} 位姿 / {len(flange_paths)} 段 · "
                "TCP贴面（含退让设置）；法兰相差工具偏置；X红/Y绿/Z蓝")
            return

        matrix = self._registration["T_base_from_reference"]
        self.cloud.set_paths([reference.transform_points(item, matrix) for item in self._paths_ref])
        self.lbl_view.setText(self.cloud.stats_text())
