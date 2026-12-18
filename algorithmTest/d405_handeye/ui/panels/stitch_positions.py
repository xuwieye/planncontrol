"""Ordered teaching positions for ④. Only a confirmed run emits a motion request."""
import json
import math
from numbers import Real
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QDialog, QFileDialog, QHBoxLayout,
                             QHeaderView, QLabel, QMessageBox, QPushButton, QSpinBox,
                             QTableWidget, QTableWidgetItem, QVBoxLayout)

import config
from calib.stitch_positions import DEFAULT_SPEED_PERCENT, SPEED_RANGE, valid_speed
from trajectory_editor.core import atomic_write

SCHEMA = 'cleanbot.stitch_positions.v1'


def checked_row(row):
    if (not isinstance(row, (tuple, list)) or len(row) != 7 or
            any(isinstance(x, bool) or not isinstance(x, Real) or not -360 <= x <= 360 or
                not math.isfinite(x) for x in row)):
        raise ValueError('点位必须包含 J1～J7 七个有效关节角，单位为度。')
    return [float(x) for x in row]


def read_position_file(path):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if (not isinstance(data, dict) or data.get('schema') != SCHEMA or
            not isinstance(data.get('positions_deg'), list) or not data['positions_deg']):
        raise ValueError('请选择④保存的机械臂采图点位文件。')
    rows = [checked_row(row) for row in data['positions_deg']]
    speed = data.get('speed_percent', DEFAULT_SPEED_PERCENT)
    if not valid_speed(speed):
        raise ValueError('关节速度必须为 1～10 之间的整数百分比。')
    names = data.get('names', [''] * len(rows))
    if (not isinstance(names, list) or len(names) != len(rows) or
            any(not isinstance(label, str) or len(label) > 40 or not label.isprintable()
                for label in names)):
        raise ValueError('请核对点位名称及数量。')
    return rows, names, speed


def read_positions(path):
    return read_position_file(path)[0]


class PositionEditor(QDialog):
    def __init__(self, panel):
        super().__init__(panel)
        self.panel = panel
        self.rows = []
        self.names = []
        self.busy = self.dragging = False
        self.setWindowTitle('④ 机械臂点位 · 按顺序自动采图')
        self.resize(840, 510)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('在④拖动示教，停稳后记录关节角。默认从第 1 行开始，每点停稳后采图。'))
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels([f'J{i} (°)' for i in range(1, 8)])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        layout.addWidget(self.table, 1)
        tools = QHBoxLayout()
        layout.addLayout(tools)
        self.mark = QPushButton('记录当前点位')
        self.up = QPushButton('上移')
        self.down = QPushButton('下移')
        self.remove = QPushButton('删除选中')
        self.save = QPushButton('保存点位…')
        self.load = QPushButton('读取点位…')
        for button in (self.mark, self.up, self.down, self.remove):
            tools.addWidget(button)
        tools.addStretch()
        tools.addWidget(self.load)
        tools.addWidget(self.save)
        self.note = QLabel('读取和编辑点位不会移动机械臂。关闭程序前请保存需要复用的点位。')
        self.note.setTextFormat(Qt.PlainText)
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.span = QLabel()
        self.span.setTextFormat(Qt.PlainText)
        self.span.setWordWrap(True)
        self.span.hide()
        layout.addWidget(self.span)
        self.resume = QCheckBox('从选中点续采（请先读取原会话，选中第 2 行或之后的点位）')
        self.resume.setChecked(False)
        layout.addWidget(self.resume)
        self.plan = QLabel()
        self.plan.setTextFormat(Qt.PlainText)
        self.plan.setWordWrap(True)
        layout.addWidget(self.plan)
        self.confirm = QCheckBox('已核对设备、当前位置到本次起点及后续路径净空，实体急停可用，确认本次真实运动。')
        layout.addWidget(self.confirm)
        run = QHBoxLayout()
        layout.addLayout(run)
        self.speed = QSpinBox()
        self.speed.setRange(*SPEED_RANGE)
        self.speed.setValue(DEFAULT_SPEED_PERCENT)
        self.speed.setSuffix(' %')
        self.speed.setFocusPolicy(Qt.StrongFocus)
        run.addWidget(QLabel('关节速度'))
        run.addWidget(self.speed)
        run.addStretch()
        self.close_button = QPushButton('返回④')
        self.start = QPushButton('按顺序自动采图')
        self.start.setObjectName('btn_primary')
        run.addWidget(self.close_button)
        run.addWidget(self.start)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        self.mark.clicked.connect(self.mark_current)
        self.up.clicked.connect(lambda: self._move(-1))
        self.down.clicked.connect(lambda: self._move(1))
        self.remove.clicked.connect(self._remove)
        self.load.clicked.connect(self._load)
        self.save.clicked.connect(self._save)
        self.start.clicked.connect(self._start)
        self.close_button.clicked.connect(self.reject)
        self.table.currentCellChanged.connect(self.invalidate)
        self.table.itemSelectionChanged.connect(self.invalidate)
        self.resume.toggled.connect(self._clear_confirmation)
        self.confirm.toggled.connect(self.sync)
        self.speed.valueChanged.connect(self.invalidate)
        self.sync()

    def mark_current(self):
        if not self.busy:
            self.invalidate()
            self.panel._emit('stitch.mark_position', '记录当前点位')

    def show_editor(self):
        self.invalidate()
        self.show()
        self.raise_()
        self.activateWindow()

    def hideEvent(self, event):
        self.invalidate()
        super().hideEvent(event)

    def invalidate(self):
        self.resume.setChecked(False)
        self._clear_confirmation()

    def _clear_confirmation(self):
        self.confirm.setChecked(False)
        self.sync()

    def _resume_row(self):
        selected = self.table.selectionModel().selectedRows()
        if len(selected) == 1:
            row = selected[0].row()
            if 0 < row < len(self.rows) and row == self.table.currentRow():
                return row
        return None

    def set_state(self, busy, dragging):
        self.busy, self.dragging = busy, dragging
        if busy or dragging:
            self.invalidate()
        else:
            self.sync()

    def sync(self):
        n = len(self.rows)
        index = self.table.currentRow()
        self.mark.setEnabled(not self.busy)
        self.load.setEnabled(not self.busy)
        self.save.setEnabled(not self.busy and n > 0)
        self.up.setEnabled(not self.busy and index > 0)
        self.down.setEnabled(not self.busy and 0 <= index < n-1)
        self.remove.setEnabled(not self.busy and 0 <= index < n)
        self.speed.setEnabled(not self.busy)
        resume_row = self._resume_row()
        self.resume.setEnabled(resume_row is not None and not self.busy and not self.dragging)
        resuming = self.resume.isChecked()
        first = resume_row if resuming else 0
        enabled = bool(n and first is not None and not self.busy and not self.dragging)
        self.confirm.setEnabled(enabled)
        self.confirm.setToolTip('请先停止拖动示教。' if self.dragging else '')
        self.start.setEnabled(enabled and self.confirm.isChecked())
        action = '续采' if resuming else '自动采图'
        speed = self.speed.value()
        count = n - first if first is not None else 0
        if count:
            name = self.names[first]
            label = f'第 {first+1} 点' + (f'（{name}）' if name else '')
            detail = '机械臂须已在该点，原地补拍。' if resuming else '机械臂将前往起点。'
            if resuming and count > 1:
                detail += '补拍后将依次移动到后续点位。'
            self.plan.setText(f'本次起点为{label}，剩余 {count} 点，关节速度 {speed}%。{detail}')
        else:
            self.plan.setText('请先记录或读取点位。')
        self.start.setText(f'{action} · {count} 点 · {speed}%' if not self.dragging else '请先停止拖动')

    def add_position(self, joints):
        self.rows.append(checked_row(list(joints)))
        self.names.append('')
        self._render(len(self.rows)-1, '已记录当前点位')

    def _render(self, selected, message):
        self.invalidate()
        self.table.setRowCount(len(self.rows))
        labels = [label or str(i+1) for i, label in enumerate(self.names)]
        self.table.setVerticalHeaderLabels(labels)
        self.span.setVisible(len(self.rows) > 1)
        if len(self.rows) > 1:
            angle, i, joint = max(
                (abs(x-y), i, j)
                for i, (a, b) in enumerate(zip(self.rows, self.rows[1:]))
                for j, (x, y) in enumerate(zip(a, b), 1))
            self.span.setText(f'相邻点最大关节变化为 {labels[i]} → {labels[i+1]} 的 J{joint} '
                              f'{angle:.3f}°，请核对这段路径的净空。')
        for i, row in enumerate(self.rows):
            for j, angle in enumerate(row):
                cell = QTableWidgetItem(f'{angle:.3f}')
                cell.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(i, j, cell)
        if self.rows:
            self.table.setCurrentCell(max(0, min(selected, len(self.rows)-1)), 0)
        self.panel.btn_positions.setText(f'点位 / 自动采图 ({len(self.rows)})')
        self.note.setText(f'{message}，共 {len(self.rows)} 个点位。')
        self.sync()

    def _remove(self):
        i = self.table.currentRow()
        if not self.busy and 0 <= i < len(self.rows):
            del self.rows[i]
            del self.names[i]
            self._render(i, '已删除选中点位')

    def _move(self, direction):
        i = self.table.currentRow()
        j = i + direction
        if not self.busy and 0 <= i < len(self.rows) and 0 <= j < len(self.rows):
            self.rows[i], self.rows[j] = self.rows[j], self.rows[i]
            self.names[i], self.names[j] = self.names[j], self.names[i]
            self._render(j, '已更新采图顺序')

    def _load(self):
        self.invalidate()
        name, _ = QFileDialog.getOpenFileName(self, '读取采图点位', str(config.STITCH_ROOT), '采图点位 (*.json)')
        if not name or self.busy:
            return
        try:
            rows, names, speed = read_position_file(name)
        except (OSError, ValueError, RecursionError) as exc:
            self.note.setText(f'读取失败，已保留原列表。{exc}')
            return
        if self.rows and QMessageBox.question(
                self, '读取采图点位', f'用文件中的 {len(rows)} 个点位替换当前列表，并将关节速度设为 {speed}%？',
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        if not self.busy:
            self.rows, self.names = rows, names
            self.speed.setValue(speed)
            self._render(0, '已读取 '+Path(name).name)

    def _save(self):
        self.invalidate()
        name, _ = QFileDialog.getSaveFileName(self, '保存采图点位', str(config.STITCH_ROOT/'positions.json'),
                                              '采图点位 (*.json)')
        if not name or self.busy or not self.rows:
            return
        try:
            doc = dict(schema=SCHEMA, positions_deg=self.rows, speed_percent=self.speed.value())
            if any(self.names):
                doc['names'] = self.names
            atomic_write(name, json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
            self.note.setText('点位已保存到 '+name)
        except (OSError, ValueError) as exc:
            self.note.setText(f'保存失败。{exc}')

    def _start(self):
        if not self.rows or self.busy or self.dragging or not self.confirm.isChecked():
            return
        positions = [checked_row(row) for row in self.rows]
        params = dict(self.panel.settings(), positions=positions, speed=self.speed.value(), confirmed=True)
        if self.resume.isChecked():
            row = self._resume_row()
            if row is None:
                self.invalidate()
                return
            params['start_index'] = row + 1
        self.invalidate()
        self.hide()
        self.panel._emit('stitch.auto_capture', '按点位自动采图', **params)
