"""Reusable offline Qt dialog; standalone CLI and the fifth page share this editor."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QFontDatabase, QKeySequence
from PyQt5.QtWidgets import (QAbstractItemView, QAction, QApplication, QCheckBox, QComboBox,
    QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea, QSplitter,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .cloud_io import load_cloud, load_geometry, load_poly
from .core import (Document, Segment, Surface, default_quaternions, frames_from_z,
                   resample, rpy_degrees, smooth_orientations)
from .view import EditorView


def ensure_fonts(app):
    # Qt offscreen on Windows does not discover system fonts automatically.
    if sys.platform == 'win32' and not QFontDatabase().families():
        import os
        font = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts/msyh.ttc'
        if font.is_file():
            QFontDatabase.addApplicationFont(str(font))
    app.setFont(QFont('Microsoft YaHei' if sys.platform == 'win32' else 'Sans Serif', 9))


class TrajectoryEditor(QDialog):
    def __init__(self, parent=None, *, document=None, cloud_xyz=None, cloud_rgb=None, cloud_faces=None, embedded=False):
        super().__init__(parent)
        self.setWindowTitle('CleanBot · 点云表面轨迹编辑器（离线）')
        self.resize(1450, 940)
        self.doc = document or Document()
        self.embedded = embedded
        self._reference_cloud = str(Path(self.doc.cloud_path).resolve()) if self.doc.cloud_path else ''
        self._surface = None
        self.project_path = None
        self.active, self.selected = 0, -1
        self._updating = False
        self._accepted = False
        self._build()
        if cloud_xyz is not None:
            self.view.set_cloud(cloud_xyz, cloud_rgb, faces=cloud_faces)
        self.refresh()

    def _button(self, text, callback, layout):
        button = QPushButton(text)
        button.clicked.connect(lambda _=False: self.run(callback))
        if isinstance(layout, QFormLayout):
            layout.addRow(button)
        else:
            layout.addWidget(button)
        return button

    def _spin(self, low, high, value, suffix='', decimals=2):
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(decimals)
        spin.setValue(value)
        spin.setSuffix(suffix)
        return spin

    def _build(self):
        layout = QVBoxLayout(self)
        banner = QLabel('离线编辑：不连接、不驱动机械臂。点位角色：'+self.doc.pose_role+'；红/绿/蓝为 X/Y/Z。'
                        + ('法兰工程已完成配准与TCP反算，勿重复补偿；仍需逆解和完整路径检查。'
                           if self.doc.pose_role=='zero_tool_flange' else 'TCP工程导出后仍需配准、TCP反算、逆解和完整路径检查。'))
        banner.setWordWrap(True)
        self.banner = banner
        banner.setStyleSheet('background:#fff1cf;color:#805015;padding:10px;border-radius:5px;')
        layout.addWidget(banner)
        files = QHBoxLayout()
        self.file_toolbar = files
        self.btn_open_cloud = self._button('打开点云 PLY/XYZ…', self.open_cloud, files)
        self.unit = QComboBox()
        self.unit.addItem('导入文件单位：米', 'm')
        self.unit.addItem('导入文件单位：毫米', 'mm')
        self.unit.setCurrentIndex(max(0, self.unit.findData(self.doc.cloud_unit)))
        files.addWidget(self.unit)
        self._button('导入 POLY…', self.import_poly, files)
        self._button('打开工程…', self.open_project, files)
        self._button('保存工程…', self.save_project, files)
        self._button('导出 CSV/JSON/POLY…', self.export, files)
        if not self.embedded:
            self._button('演示数据', self.demo, files)
        layout.addLayout(files)
        self.cloud_label = QLabel('尚未加载点云；导入前请明确米/毫米，内部统一米，界面显示毫米。')
        self.cloud_label.setWordWrap(True)
        layout.addWidget(self.cloud_label)

        split = QSplitter(Qt.Horizontal)
        controls = QWidget()
        controls.setMinimumWidth(315)
        controls.setMaximumWidth(390)
        left = QVBoxLayout(controls)
        left.setContentsMargins(0, 0, 5, 0)

        group = QGroupBox('① 轨迹段与三维操作')
        box = QVBoxLayout(group)
        self.segment_combo = QComboBox()
        self.segment_combo.currentIndexChanged.connect(self.change_segment)
        box.addWidget(self.segment_combo)
        row = QHBoxLayout()
        self._button('新段', self.new_segment, row)
        self._button('删除段', self.delete_segment, row)
        reverse = self._button('反转段内点序', self.reverse_segment, row)
        reverse.setToolTip('交换当前段的首尾，沿同一组点反向走。每个点的姿态跟随原点。')
        box.addLayout(row)
        self.mode = QComboBox()
        for label, key in [('浏览 / 选点', 'orbit'), ('拖动点位（无需点云）', 'translate'),
                           ('拖动点位到点云表面', 'move'), ('拖动编辑姿态', 'rotate'), ('在点云上采点', 'add')]:
            self.mode.addItem(label, key)
        self.mode.currentIndexChanged.connect(self.change_mode)
        box.addWidget(self.mode)
        self.translation_axis = QComboBox()
        for label, axis in [('拖动方向：视图平面', None), ('拖动方向：X 轴', 0),
                            ('拖动方向：Y 轴', 1), ('拖动方向：Z 轴', 2)]:
            self.translation_axis.addItem(label, axis)
        self.translation_axis.currentIndexChanged.connect(self.change_mode)
        box.addWidget(self.translation_axis)
        self.axis = QComboBox()
        self.axis.addItems(['拖转轴：参考 X', '拖转轴：参考 Y', '拖转轴：参考 Z'])
        self.axis.setCurrentIndex(2)
        self.axis.currentIndexChanged.connect(self.change_mode)
        box.addWidget(self.axis)
        row = QHBoxLayout()
        self._button('选点后插入', self.insert_point, row)
        self._button('删除选中点', self.delete_points, row)
        box.addLayout(row)
        row = QHBoxLayout()
        self._button('点上移', lambda: self.reorder(-1), row)
        self._button('点下移', lambda: self.reorder(1), row)
        self._button('撤销', self.undo, row)
        self._button('重做', self.redo, row)
        box.addLayout(row)
        left.addWidget(group)

        group = QGroupBox('② 点位 / 姿态（当前轨迹坐标系）')
        grid = QGridLayout(group)
        self.pose_spins = []
        for i, name in enumerate(['X', 'Y', 'Z', 'RX', 'RY', 'RZ']):
            spin = self._spin(-1e6 if i < 3 else -3600, 1e6 if i < 3 else 3600, 0,
                              ' mm' if i < 3 else ' °', 3)
            self.pose_spins.append(spin)
            grid.addWidget(QLabel(name), i // 3 * 2, i % 3)
            grid.addWidget(spin, i // 3 * 2 + 1, i % 3)
        self.btn_apply_pose = QPushButton('更新当前点 XYZ + 姿态')
        self.btn_apply_pose.clicked.connect(lambda: self.run(self.apply_pose))
        grid.addWidget(self.btn_apply_pose, 4, 0, 1, 3)
        self.btn_apply_rotation = QPushButton('将 RX/RY/RZ 赋给选中各点')
        self.btn_apply_rotation.clicked.connect(lambda: self.run(self.apply_rotation))
        grid.addWidget(self.btn_apply_rotation, 5, 0, 1, 3)
        convention = QLabel('R = Rz(RZ) · Ry(RY) · Rx(RX)；工程保存四元数，避免欧拉角跨 ±180° 歧义。')
        convention.setWordWrap(True)
        grid.addWidget(convention, 6, 0, 1, 3)
        left.addWidget(group)

        self.radius_group = QGroupBox('点半径 / 覆盖范围')
        radius_form = QFormLayout(self.radius_group)
        self.new_radius = self._spin(0, 1e6, self.doc.default_radius_m * 1000, ' mm', 3)
        self.new_radius.editingFinished.connect(lambda: self.run(self.change_default_radius))
        radius_form.addRow('新采点默认半径', self.new_radius)
        self.radius = self._spin(0, 1e6, self.doc.default_radius_m * 1000, ' mm', 3)
        radius_form.addRow('覆盖半径', self.radius)
        radius_actions = QHBoxLayout()
        self.btn_apply_radius = self._button('赋给选中点', self.apply_radius, radius_actions)
        self.btn_segment_radius = self._button('赋给当前整段', lambda: self.apply_radius(entire_segment=True),
                                              radius_actions)
        radius_form.addRow(radius_actions)
        self.radius_info = QLabel()
        self.radius_info.setWordWrap(True)
        radius_form.addRow(self.radius_info)
        left.addWidget(self.radius_group)

        group = QGroupBox('③ 圆滑 / 贴面 / 姿态生成')
        form = QFormLayout(group)
        self.step = self._spin(.1, 200, 5, ' mm')
        self.strength = self._spin(0, 1, .65, '', 2)
        self.max_snap = self._spin(.1, 200, 20, ' mm')
        self.max_deviation = self._spin(.1, 1000, 15, ' mm')
        self.snap = QCheckBox('圆滑后贴面（网格 / 点云局部 PCA）')
        self.snap.setChecked(True)
        form.addRow('输出采样间距', self.step)
        form.addRow('圆滑强度 0～1', self.strength)
        form.addRow('贴面距离上限', self.max_snap)
        form.addRow('路径偏移上限', self.max_deviation)
        form.addRow(self.snap)
        row = QHBoxLayout()
        self._button('重采样（不圆滑）', lambda: self.process_curve(False), row)
        self._button('圆滑当前段', lambda: self.process_curve(True), row)
        form.addRow(row)
        self.orientation = QComboBox()
        self.orientation.addItems(['TCP Z 朝参考 -Z；X 沿切向', 'TCP Z 朝参考 +Z；X 沿切向',
                                   'TCP Z 沿局部法向（参考 +Z 半球）', 'TCP Z 反局部法向'])
        form.addRow(self.orientation)
        row = QHBoxLayout()
        self._button('生成本段姿态', self.generate_orientation, row)
        self._button('平滑本段姿态', self.smooth_rotation, row)
        form.addRow(row)
        note = QLabel('不跨段连接。圆滑固定段首尾并显示偏移；贴面不能代替碰撞检查。法向方向需人工核对。')
        note.setWordWrap(True)
        form.addRow(note)
        left.addWidget(group)

        group = QGroupBox('④ 坐标与导出')
        form = QFormLayout(group)
        self.frame = QLineEdit(self.doc.frame)
        self.frame.setReadOnly(self.embedded)
        self.frame.editingFinished.connect(lambda: self.run(self.change_frame))
        form.addRow('轨迹坐标系名称', self.frame)
        note = QLabel('改名称不做坐标变换。JSON 保留完整姿态；POLY 只有 XYZ。法兰工程已补偿TCP，不能再次减工具长度。')
        note.setWordWrap(True)
        form.addRow(note)
        if self.embedded:
            self._button('应用编辑（保留完整姿态）', self.apply_to_parent, form)
        left.addWidget(group)
        left.addStretch()
        scroll = QScrollArea()
        scroll.setMaximumWidth(410)
        scroll.setWidgetResizable(True)
        scroll.setWidget(controls)
        split.addWidget(scroll)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        row = QHBoxLayout()
        for text, name in [('适应视图', None), ('透视', 'iso'), ('俯视', 'top'),
                           ('前视', 'front'), ('侧视', 'side')]:
            self._button(text, lambda n=name: self.view.fit_view() if n is None else self.view.preset(n), row)
        self.show_axes = QCheckBox('显示姿态轴')
        self.show_axes.setChecked(True)
        self.show_axes.toggled.connect(self.toggle_axes)
        row.addWidget(self.show_axes)
        self.show_mesh = QCheckBox('网格填充')
        self.show_mesh.setChecked(True)
        self.show_mesh.toggled.connect(self.toggle_mesh)
        row.addWidget(self.show_mesh)
        self.drag_points = QCheckBox('拖动点位')
        self.drag_points.setToolTip('左键按住轨迹点拖动；可在左侧锁定 X、Y 或 Z。松开应用，Esc 取消。')
        self.drag_points.toggled.connect(self.toggle_point_drag)
        row.insertWidget(0, self.drag_points)
        right_layout.addLayout(row)
        self.view = EditorView()
        self.view.point_added.connect(lambda p: self.run(lambda: self.add_point(p)))
        self.view.point_selected.connect(self.select_from_view)
        self.view.point_moved.connect(lambda s, i, p: self.run(lambda: self.move_point(s, i, p)))
        self.view.point_rotated.connect(lambda s, i, q: self.run(lambda: self.rotate_point(s, i, q)))
        self.coverage_controls = QWidget()
        coverage_row = QHBoxLayout(self.coverage_controls)
        coverage_row.setContentsMargins(0, 0, 0, 0)
        self.show_coverage = QCheckBox('显示覆盖圆')
        self.show_sweep = QCheckBox('显示连续覆盖带')
        self.show_coverage.setChecked(True)
        self.coverage_opacity = self._spin(5, 80, 28, ' %', 0)
        for control in (self.show_coverage, self.show_sweep):
            control.toggled.connect(self.toggle_coverage)
            coverage_row.addWidget(control)
        self.coverage_opacity.valueChanged.connect(self.toggle_coverage)
        coverage_row.addWidget(QLabel('覆盖不透明度'))
        coverage_row.addWidget(self.coverage_opacity)
        coverage_row.addStretch()
        right_layout.addWidget(self.coverage_controls)
        right_layout.addWidget(self.view, 1)
        self.change_mode()
        self.table = QTableWidget(0, 8)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.itemSelectionChanged.connect(self.selection_changed)
        self.table.cellChanged.connect(self.cell_changed)
        self.table.setMaximumHeight(240)
        right_layout.addWidget(self.table)
        self._set_coverage_controls()
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([380, 1040])
        layout.addWidget(split, 1)
        self.status = QLabel('就绪；本程序无真机控制接口。')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.btn_open_cloud.setEnabled(not self.embedded)
        for key, callback in [('Ctrl+Z', self.undo), ('Ctrl+Y', self.redo), ('Ctrl+S', self.save_project)]:
            action = QAction(self)
            action.setShortcut(QKeySequence(key))
            action.triggered.connect(lambda _=False, f=callback: self.run(f))
            self.addAction(action)

    def message(self, text, error=False):
        self.status.setText(str(text))
        self.status.setStyleSheet('color:#c53535;' if error else 'color:#23744b;')

    def run(self, callback):
        try:
            callback()
        except Exception as exc:
            self.message(f'操作未完成：{exc}', True)

    def refresh(self):
        self._updating = True
        if not self.doc.segments:
            self.doc.segments = [Segment(radius_m=self.doc.default_radius_m if self.doc.pose_role == 'tool_tcp' else None)]
        self.active = max(0, min(self.active, len(self.doc.segments) - 1))
        self.segment_combo.clear()
        for i, s in enumerate(self.doc.segments):
            self.segment_combo.addItem(f'{i + 1}. {s.name}（{len(s.xyz)} 点）')
        self.segment_combo.setCurrentIndex(self.active)
        self.frame.setText(self.doc.frame)
        self._set_coverage_controls()
        segment = self.doc.segments[self.active]
        self.selected = min(self.selected, len(segment.xyz) - 1)
        self.table.blockSignals(True)
        self.table.setRowCount(len(segment.xyz))
        angles = rpy_degrees(segment.quat) if len(segment.xyz) else []
        matrices = Rotation.from_quat(segment.quat).as_matrix() if len(segment.xyz) else []
        for i, (p, angle) in enumerate(zip(segment.xyz, angles)):
            values = [str(i + 1), *[f'{x:.3f}' for x in p * 1000], *[f'{x:.3f}' for x in angle],
                      ','.join(f'{v:+.2f}' for v in matrices[i, :, 2])]
            if self.doc.pose_role == 'tool_tcp':
                values.append(f'{segment.radius_m[i]*1000:.3f}')
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col in (0, 7):
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(i, col, item)
        if self.selected >= 0:
            self.table.selectRow(self.selected)
        self.table.blockSignals(False)
        self._updating = False
        self.selection_changed()
        self.cloud_label.setText(f'点云：{self.doc.cloud_path or "内存/尚未加载"} · {len(self.view.points):,} 点 · '
                                 + (f'{len(self.view.faces):,} 三角面 · ' if self.view.faces is not None else '')
                                 +
                                 f'导入单位 {self.doc.cloud_unit} · 轨迹系 {self.doc.frame}'
                                 + (' · 工程有未保存修改' if self.doc.dirty else ''))

    def change_segment(self, index):
        if not self._updating and index >= 0:
            self.active, self.selected = index, -1
            self.refresh()

    def change_mode(self, *_):
        if hasattr(self, 'view'):
            self.view.cancel_drag()
            mode = self.mode.currentData()
            self.view.mode = mode
            self.view.rotation_axis = self.axis.currentIndex()
            self.view.translation_axis = self.translation_axis.currentData()
            self.translation_axis.setVisible(mode == 'translate')
            self.axis.setVisible(mode == 'rotate')
            blocked = self.drag_points.blockSignals(True)
            self.drag_points.setChecked(mode == 'translate')
            self.drag_points.blockSignals(blocked)
            self.view.update()

    def toggle_point_drag(self, enabled):
        self.mode.setCurrentIndex(self.mode.findData('translate' if enabled else 'orbit'))

    def toggle_axes(self, value):
        self.view.show_frames = value
        self.view.update()

    def toggle_mesh(self, value):
        self.view.show_mesh = value
        self.view.invalidate()

    def _set_coverage_controls(self):
        tcp = self.doc.pose_role == 'tool_tcp'
        self.radius_group.setVisible(tcp)
        self.coverage_controls.setVisible(tcp)
        self.new_radius.setValue(self.doc.default_radius_m * 1000)
        columns = ['#', 'X mm', 'Y mm', 'Z mm', 'RX °', 'RY °', 'RZ °', 'TCP Z' if tcp else '法兰 Z']
        if tcp:
            columns.append('半径 mm')
        self.table.setColumnCount(len(columns))
        self.table.setHorizontalHeaderLabels(columns)
        self.toggle_coverage()

    def toggle_coverage(self, *_):
        tcp = self.doc.pose_role == 'tool_tcp'
        self.view.set_coverage_display(tcp and self.show_coverage.isChecked(),
                                       tcp and self.show_sweep.isChecked(),
                                       self.coverage_opacity.value() / 100)

    def selection_changed(self):
        if self._updating:
            return
        rows = sorted({idx.row() for idx in self.table.selectionModel().selectedRows()})
        if rows:
            self.selected = self.table.currentRow() if self.table.currentRow() in rows else rows[0]
        else:
            self.selected = -1
        segment = self.doc.segments[self.active]
        if 0 <= self.selected < len(segment.xyz):
            values = [*(segment.xyz[self.selected] * 1000), *rpy_degrees(segment.quat[self.selected])]
            for spin, value in zip(self.pose_spins, values):
                spin.setValue(value)
        if self.doc.pose_role == 'tool_tcp':
            self.btn_apply_radius.setEnabled(self.selected >= 0)
            self.btn_segment_radius.setEnabled(len(segment.xyz) > 0)
            if self.selected >= 0:
                radius_mm = segment.radius_m[self.selected] * 1000
                self.radius.setValue(radius_mm)
                self.radius_info.setText(f'选中点半径 {radius_mm:g} mm / 直径 {radius_mm*2:g} mm')
            else:
                self.radius_info.setText('半径为 0 的点不显示覆盖圆。')
        self.btn_apply_pose.setEnabled(self.selected >= 0)
        self.btn_apply_rotation.setEnabled(self.selected >= 0)
        self.view.set_segments(self.doc.segments, (self.active, self.selected))

    def select_from_view(self, sid, i):
        self.active, self.selected = sid, i
        self.refresh()

    def cell_changed(self, row, col):
        if not self._updating and col == 8 and self.doc.pose_role == 'tool_tcp':
            def commit_radius():
                radius = float(self.table.item(row, col).text())
                if not np.isfinite(radius) or not 0 <= radius <= self.radius.maximum():
                    raise ValueError('覆盖半径必须为界面范围内的非负有限数')
                self._set_radii([row], radius / 1000)
                self.selected = row
            self.run(commit_radius)
            self.refresh()
            return
        if self._updating or col not in range(1, 7):
            return
        def commit():
            values = np.array([float(self.table.item(row, c).text()) for c in range(1, 7)])
            if not np.isfinite(values).all():
                raise ValueError('必须输入有限数字')
            self.doc.checkpoint()
            seg = self.doc.segments[self.active]
            seg.xyz[row] = values[:3] / 1000
            seg.quat[row] = Rotation.from_euler('xyz', values[3:], degrees=True).as_quat()
            self.selected = row
        self.run(commit)
        self.refresh()

    def add_point(self, p):
        self.doc.checkpoint()
        seg = self.doc.segments[self.active]
        q = seg.quat[-1] if len(seg.xyz) else default_quaternions(1)[0]
        seg.xyz = np.vstack([seg.xyz, p])
        seg.quat = np.vstack([seg.quat, q])
        if seg.radius_m is not None:
            seg.radius_m = np.r_[seg.radius_m, self.doc.default_radius_m]
        self.selected = len(seg.xyz) - 1
        self.refresh()

    def new_segment(self):
        self.doc.checkpoint()
        radius = self.doc.default_radius_m if self.doc.pose_role == 'tool_tcp' else None
        self.doc.segments.append(Segment(name=f'轨迹段 {len(self.doc.segments) + 1}', radius_m=radius))
        self.active, self.selected = len(self.doc.segments) - 1, -1
        self.refresh()

    def delete_segment(self):
        self.doc.checkpoint()
        self.doc.segments.pop(self.active)
        self.selected = -1
        self.refresh()

    def reverse_segment(self):
        self.doc.checkpoint()
        s = self.doc.segments[self.active]
        radius = None if s.radius_m is None else s.radius_m[::-1]
        self.doc.segments[self.active] = Segment(s.xyz[::-1], s.quat[::-1], s.name, radius)
        self.refresh()

    def insert_point(self):
        s = self.doc.segments[self.active]
        i = self.selected
        if i < 0 or i >= len(s.xyz) - 1:
            raise ValueError('请选择非末尾点；将向下一点之间插入中点')
        p = (s.xyz[i] + s.xyz[i + 1]) / 2
        q = Slerp([0, 1], Rotation.from_quat(s.quat[i:i + 2]))([.5]).as_quat()[0]
        radius = None if s.radius_m is None else np.insert(s.radius_m, i + 1, s.radius_m[i:i+2].mean())
        self.doc.checkpoint()
        self.doc.segments[self.active] = Segment(np.insert(s.xyz, i + 1, p, axis=0),
                                                np.insert(s.quat, i + 1, q, axis=0), s.name, radius)
        self.selected = i + 1
        self.refresh()

    def delete_points(self):
        rows = sorted({idx.row() for idx in self.table.selectionModel().selectedRows()})
        if not rows:
            raise ValueError('请先选中轨迹点，可按 Ctrl 多选')
        s = self.doc.segments[self.active]
        self.doc.checkpoint()
        radius = None if s.radius_m is None else np.delete(s.radius_m, rows)
        self.doc.segments[self.active] = Segment(np.delete(s.xyz, rows, 0), np.delete(s.quat, rows, 0), s.name, radius)
        self.selected = min(rows[0], len(self.doc.segments[self.active].xyz) - 1)
        self.refresh()

    def reorder(self, direction):
        s, i = self.doc.segments[self.active], self.selected
        j = i + direction
        if i < 0 or j < 0 or j >= len(s.xyz):
            return
        self.doc.checkpoint()
        s.xyz[[i, j]], s.quat[[i, j]] = s.xyz[[j, i]], s.quat[[j, i]]
        if s.radius_m is not None:
            s.radius_m[[i, j]] = s.radius_m[[j, i]]
        self.selected = j
        self.refresh()

    def move_point(self, sid, i, p):
        self.doc.checkpoint()
        self.doc.segments[sid].xyz[i] = p
        self.active, self.selected = sid, i
        self.refresh()

    def rotate_point(self, sid, i, q):
        self.doc.checkpoint()
        self.doc.segments[sid].quat[i] = q
        self.active, self.selected = sid, i
        self.refresh()

    def apply_pose(self):
        if self.selected < 0:
            return
        values = np.array([s.value() for s in self.pose_spins])
        self.doc.checkpoint()
        seg = self.doc.segments[self.active]
        seg.xyz[self.selected] = values[:3] / 1000
        seg.quat[self.selected] = Rotation.from_euler('xyz', values[3:], degrees=True).as_quat()
        self.refresh()

    def apply_rotation(self):
        rows = [idx.row() for idx in self.table.selectionModel().selectedRows()]
        if not rows:
            return
        q = Rotation.from_euler('xyz', [s.value() for s in self.pose_spins[3:]], degrees=True).as_quat()
        self.doc.checkpoint()
        self.doc.segments[self.active].quat[rows] = q
        self.refresh()

    def change_default_radius(self):
        radius = self.new_radius.value() / 1000
        if self.doc.pose_role != 'tool_tcp' or radius == self.doc.default_radius_m:
            return
        self.doc.checkpoint()
        self.doc.default_radius_m = radius
        self.refresh()

    def _set_radii(self, rows, radius):
        values = self.doc.segments[self.active].radius_m
        if not np.all(values[rows] == radius):
            self.doc.checkpoint()
            values[rows] = radius

    def apply_radius(self, entire_segment=False):
        if self.doc.pose_role != 'tool_tcp':
            return
        segment = self.doc.segments[self.active]
        rows = (list(range(len(segment.xyz))) if entire_segment else
                [index.row() for index in self.table.selectionModel().selectedRows()])
        if not rows:
            raise ValueError('请先选择有轨迹点的范围')
        self._set_radii(rows, self.radius.value() / 1000)
        self.refresh()

    def surface(self):
        if self._surface is None:
            self._surface = self.view.mesh or Surface(self.view.points)
        return self._surface

    def process_curve(self, smooth):
        s = self.doc.segments[self.active]
        result, report = resample(s, self.step.value() / 1000,
                                  self.strength.value() if smooth else 0,
                                  self.surface() if self.snap.isChecked() else None,
                                  self.max_snap.value() / 1000)
        if report['max_path_deviation_mm'] > self.max_deviation.value():
            raise ValueError(f'圆滑偏移 {report["max_path_deviation_mm"]:.2f} mm 超过上限；原轨迹保留')
        self.doc.checkpoint()
        self.doc.segments[self.active] = result
        self.selected = -1
        self.refresh()
        self.message(f'{report["points_before"]} → {report["points_after"]} 点；'
                     f'相对原折线最大偏移 {report["max_path_deviation_mm"]:.2f} mm；'
                     f'最大贴面位移 {report["max_projection_mm"]:.2f} mm。尚未做 IK/碰撞检查。')

    def generate_orientation(self):
        s = self.doc.segments[self.active]
        if not len(s.xyz):
            return
        mode = self.orientation.currentIndex()
        if mode < 2:
            normals = np.tile([0., 0, -1 if mode == 0 else 1], (len(s.xyz), 1))
        else:
            _, normals = self.surface().project(s.xyz, self.max_snap.value() / 1000)
            for i, n in enumerate(normals):
                if (i == 0 and n[2] < 0) or (i > 0 and np.dot(n, normals[i - 1]) < 0):
                    normals[i] *= -1
            if mode == 3:
                normals *= -1
        q = frames_from_z(s.xyz, normals)
        self.doc.checkpoint()
        s.quat = q
        self.refresh()
        self.message('已生成 TCP 姿态；这是参考坐标系方向，不是自动假定的机械臂 Base 方向。')

    def smooth_rotation(self):
        result = smooth_orientations(self.doc.segments[self.active])
        self.doc.checkpoint()
        self.doc.segments[self.active] = result
        self.refresh()
        self.message('姿态使用四元数短弧平滑，保留段首尾姿态；位置未改变。')

    def undo(self):
        self.doc.undo()
        self.refresh()

    def redo(self):
        self.doc.redo()
        self.refresh()

    def change_frame(self):
        name = self.frame.text().strip()
        if not name:
            self.frame.setText(self.doc.frame)
            raise ValueError('坐标系名称不能为空')
        if name != self.doc.frame:
            self.doc.checkpoint()
            self.doc.frame = name
            self.refresh()
            self.message('仅修改了坐标系标签，没有施加任何空间变换。')

    def confirm_discard(self):
        return not self.doc.dirty or QMessageBox.question(
            self, '未保存的轨迹', '工程有未保存修改，是否放弃这些修改？',
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes

    def open_cloud(self):
        path, _ = QFileDialog.getOpenFileName(self, '选择点云（先确认单位）', '',
                                            '点云 (*.ply *.xyz *.txt *.csv *.npz)')
        if not path:
            return
        points, colors, faces = load_geometry(path, self.unit.currentData())
        if not self.confirm_discard():
            return
        # A new cloud starts a new project: never silently reattach old paths to different geometry.
        self.doc = Document(cloud_path=str(Path(path).resolve()), cloud_unit=self.unit.currentData(), frame='ply_file')
        self.project_path, self.active, self.selected = None, 0, -1
        self._surface = None
        self.view.set_cloud(points, colors, faces=faces)
        self.refresh()
        lo, hi = points.min(axis=0) * 1000, points.max(axis=0) * 1000
        self.message(f'加载完成；包围盒尺寸 mm：{np.round(hi - lo, 2)}。请核对尺度，再采点。')

    def import_poly(self):
        path, _ = QFileDialog.getOpenFileName(self, '导入位置轨迹，使用顶部所选单位', '', '轨迹 (*.poly *.txt)')
        if path:
            paths = load_poly(path, self.unit.currentData())
            self.doc.checkpoint()
            radius = self.doc.default_radius_m if self.doc.pose_role == 'tool_tcp' else None
            self.doc.segments = [Segment(p, name=f'导入段 {i + 1}', radius_m=radius) for i, p in enumerate(paths)]
            self.active, self.selected = 0, -1
            self.refresh()
            self.message('POLY 不含姿态，暂以 TCP Z 朝参考 -Z 初始化；请生成或编辑姿态。')

    def open_project(self):
        path, _ = QFileDialog.getOpenFileName(self, '打开完整姿态工程', '', '工程 (*.json)')
        if not path:
            return
        doc = Document.load(path)
        points = colors = faces = None
        if self.embedded:
            actual = str(Path(doc.cloud_path).resolve()) if doc.cloud_path else ''
            if (doc.frame != self.doc.frame or doc.pose_role != self.doc.pose_role or actual != self._reference_cloud):
                raise ValueError('工程的参考云/坐标系/位姿角色不同；请用⑥的导入按钮，不能仅改名称套用')
        elif doc.cloud_path:
            points, colors, faces = load_geometry(doc.cloud_path, doc.cloud_unit)
        if not self.confirm_discard():
            return
        self.doc, self.project_path = doc, path
        self.active, self.selected = 0, -1
        if not self.embedded:
            self.view.set_cloud(points if points is not None else np.empty((0, 3)), colors, faces=faces)
            self._surface = None
        self.refresh()
        self.message('工程已打开，完整姿态已恢复。')

    def save_project(self):
        path, _ = QFileDialog.getSaveFileName(self, '保存可继续编辑的工程',
                                            str(self.project_path or 'trajectory_project.json'), '工程 (*.json)')
        if path:
            if not path.lower().endswith('.json'):
                path += '.json'
            self.doc.save(path)
            self.project_path = path
            self.refresh()
            self.message('工程已保存（覆盖前自动生成 .bak 备份）：' + path)

    def export(self):
        folder = QFileDialog.getExistingDirectory(self, '选择导出目录（同名文件覆盖前自动备份）')
        if folder:
            self.doc.export(folder)
            self.message('已导出带坐标系/位姿角色的 CSV/JSON、trajectory.poly 和说明；工程文件请另行保存。')

    def apply_to_parent(self):
        if self.doc.frame != 'reference':
            raise ValueError('应用到⑤页时轨迹必须属于 reference 坐标系')
        if not any(len(s.xyz) for s in self.doc.segments):
            raise ValueError('轨迹为空')
        self._accepted = True
        self.accept()

    def demo(self):
        if not self.confirm_discard():
            return
        x, y = np.meshgrid(np.linspace(-.25, .25, 180), np.linspace(-.18, .18, 130))
        z = .05 * np.cos(x * 8) + .2 * y * y
        cloud = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
        t = np.linspace(-.18, .18, 9)
        path = np.column_stack([t, .09 * np.sin(t * 17), np.zeros(len(t))])
        path[:, 2] = .05 * np.cos(path[:, 0] * 8) + .2 * path[:, 1] ** 2
        self.doc = Document([Segment(path, frames_from_z(path, np.tile([0, 0, -1.], (len(t), 1))))])
        self.project_path, self.active, self.selected = None, 0, -1
        self._surface = None
        self.view.set_cloud(cloud)
        self.refresh()
        self.view.fit_view()
        self.message('演示数据已加载，可拖点、拖转姿态、圆滑和导出；不是实机轨迹。')

    def closeEvent(self, event):
        if self._accepted or self.confirm_discard():
            event.accept()
        else:
            event.ignore()

    def reject(self):
        if self._accepted or self.confirm_discard():
            super().reject()


def main():
    parser = argparse.ArgumentParser(description='离线 PLY 表面轨迹编辑器，无硬件控制接口')
    parser.add_argument('--cloud')
    parser.add_argument('--unit', choices=['m', 'mm'], default='m')
    parser.add_argument('--project')
    parser.add_argument('--frame', default='ply_file', help='坐标系标签，不对几何施加变换')
    parser.add_argument('--demo', action='store_true')
    parser.add_argument('--pick', action='store_true', help='启动后进入表面采点模式')
    parser.add_argument('--yaw', type=float, default=-135., help='观察相机方位角，不改变模型坐标')
    parser.add_argument('--pitch', type=float, default=35., help='观察相机俯仰角，不改变模型坐标')
    args = parser.parse_args()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setStyle('Fusion')
    ensure_fonts(app)
    doc = Document.load(args.project) if args.project else Document(cloud_path=args.cloud or '', cloud_unit=args.unit, frame=args.frame)
    xyz = rgb = faces = None
    if doc.cloud_path:
        xyz, rgb, faces = load_geometry(doc.cloud_path, doc.cloud_unit)
    editor = TrajectoryEditor(document=doc, cloud_xyz=xyz, cloud_rgb=rgb, cloud_faces=faces)
    editor.project_path = args.project
    editor.view.camera.yaw_deg = args.yaw
    editor.view.camera.pitch_deg = max(-89., min(89., args.pitch))
    editor.view.invalidate()
    if args.pick:
        editor.mode.setCurrentIndex(editor.mode.findData('add'))
    screen = app.primaryScreen()
    if screen:
        area = screen.availableGeometry()
        editor.resize(min(1450, area.width()-50), min(940, area.height()-70))
    if args.demo:
        editor.demo()
    editor.show()
    return app.exec_()


if __name__ == '__main__':
    raise SystemExit(main())
