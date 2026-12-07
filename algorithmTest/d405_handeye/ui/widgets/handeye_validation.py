"""③ offline validation card. Self-contained worker, residual plots and report export."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
from PyQt5.QtCore import Qt, QPointF, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPen
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox,
    QFileDialog, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QProgressBar,
    QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from calib.handeye_validation import ValidationSettings, read_calibration, export_report
from calib.validation_worker import ValidationWorker
from ui.widgets.section import Section


class ResidualPlot(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.report = None
        self.setMinimumHeight(155)

    def set_report(self, report):
        self.report = report
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor('#f6f8fb'))
        p.setRenderHint(QPainter.Antialiasing)
        if not self.report:
            p.setPen(QColor('#6b7280'))
            p.drawText(15, 35, '运行验证后显示：评估样本平移 / 旋转误差，虚线为阈值')
            return
        rows = [r for r in self.report['rows'] if r['role'] == 'evaluation']
        width, height = self.width(), self.height()
        for chart, (key, label, threshold_key) in enumerate([
            ('translation_mm', '平移 mm', 'translation_mm'), ('rotation_deg', '旋转 °', 'rotation_deg')]):
            left = chart * width / 2 + 48
            right = (chart + 1) * width / 2 - 16
            top, bottom = 30., height - 26.
            threshold = self.report['settings'][threshold_key]
            maximum = max(threshold * 1.2, max((r[key] for r in rows), default=0) * 1.1)
            p.setPen(QPen(QColor('#9ca7b5'), 1))
            p.drawLine(QPointF(left, top), QPointF(left, bottom))
            p.drawLine(QPointF(left, bottom), QPointF(right, bottom))
            p.drawText(QPointF(left, 17), label)
            p.drawText(QPointF(left - 43, top + 5), f'{maximum:.2g}')
            p.drawText(QPointF(left - 15, bottom + 4), '0')
            line_y = bottom - threshold / maximum * (bottom - top)
            p.setPen(QPen(QColor('#dc9635'), 1, Qt.DashLine))
            p.drawLine(QPointF(left, line_y), QPointF(right, line_y))
            p.drawText(QPointF(left + 3, line_y - 3), f'阈值 {threshold:g}')
            positions = []
            for i, row in enumerate(rows):
                x = left + (right - left) * i / max(1, len(rows) - 1)
                y = bottom - row[key] / maximum * (bottom - top)
                positions.append(QPointF(x, y))
            p.setPen(QPen(QColor('#7399ce'), 1))
            for a, b in zip(positions[:-1], positions[1:]): p.drawLine(a, b)
            for pos, row in zip(positions, rows):
                color = QColor('#c93636' if row['status'] == 'FAIL' else '#d99c30'
                               if row['status'] == 'QUALITY_UNKNOWN' else '#2e9e4f')
                p.setPen(QPen(color, 1)); p.setBrush(color); p.drawEllipse(pos, 3, 3)
            p.setPen(QColor('#6b7280'))
            p.drawText(QPointF(left, height - 6), f'按表中评估样本顺序（{len(rows)} 点；不含锚定点）')


class HandeyeValidationWidget(Section):
    busy_changed = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__('手眼关系验证（离线，不运动）',
                         hint='固定 X 不重解：检查 F·X·C 是否得到稳定的标定板位姿。'
                              '同会话一致性 ≠ 独立精度；不会随机走点、上电或打开相机。', parent=parent)
        self._source = None
        self._report = None
        self._worker = None
        self._external_busy = False
        self._revision = 0
        self._run_revision = None
        self._build()
        self._refresh_buttons()

    def _build(self):
        row = QHBoxLayout()
        self.edit_result = QLineEdit()
        self.edit_result.setReadOnly(True)
        self.edit_result.setPlaceholderText('求解完成自动载入内存结果，或选择历史 result.json')
        self.btn_load = QPushButton('加载结果 JSON…')
        self.btn_load.clicked.connect(self._browse_result)
        row.addWidget(self.edit_result, 1); row.addWidget(self.btn_load)
        self.body.addLayout(row)

        grid = QGridLayout()
        self.combo_mode = QComboBox()
        self.combo_mode.addItem('同会话一致性（非独立验证）', 'consistency')
        self.combo_mode.addItem('独立新样本验证（剔除训练/重复样本）', 'independent')
        grid.addWidget(QLabel('验证模式'), 0, 0)
        grid.addWidget(self.combo_mode, 0, 1, 1, 3)
        self.combo_session = QComboBox()
        self.combo_session.setMinimumContentsLength(18)
        self.combo_session.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.btn_session = QPushButton('其他会话…')
        self.btn_session.clicked.connect(self._browse_session)
        grid.addWidget(QLabel('已采验证会话'), 1, 0)
        grid.addWidget(self.combo_session, 1, 1, 1, 2)
        grid.addWidget(self.btn_session, 1, 3)
        self.mm = self._spin(.01, 1000, 10, ' mm')
        self.deg = self._spin(.001, 180, 1.5, ' °', 3)
        self.rms = self._spin(.01, 100, 2, ' px')
        grid.addWidget(QLabel('阈值：平移 / 旋转 / PnP'), 2, 0)
        for i, spin in enumerate((self.mm, self.deg, self.rms)): grid.addWidget(spin, 2, i + 1)
        self.body.addLayout(grid)

        self.chk_same_board = QCheckBox('板相对机械臂 Base 未变（基座/底盘也未移动）：使用原 Y')
        self.chk_same_board.setToolTip('未勾选时，前 N 个新样本只确定验证会话的板位置，其余样本才用于评估')
        self.anchors = QSpinBox()
        self.anchors.setRange(1, 100); self.anchors.setValue(3); self.anchors.setSuffix(' 个锚定点')
        self.chk_redetect = QCheckBox('从保存图像重新检出（不连接相机）')
        self.chk_static = QCheckBox('确认：会话内基座静止、板固定，相机/法兰安装未变（独立模式必选）')
        self.body.addWidget(self.chk_same_board)
        row = QHBoxLayout(); row.addWidget(self.anchors); row.addWidget(self.chk_redetect); row.addStretch()
        self.body.addLayout(row)
        self.body.addWidget(self.chk_static)
        self.lbl_scope = QLabel()
        self.lbl_scope.setWordWrap(True)
        self.body.addWidget(self.lbl_scope)

        row = QHBoxLayout()
        self.btn_run = QPushButton('运行离线验证')
        self.btn_run.setObjectName('btn_primary')
        self.btn_export = QPushButton('导出验证报告 JSON + CSV…')
        self.btn_run.clicked.connect(self.run_validation)
        self.btn_export.clicked.connect(self._export)
        row.addWidget(self.btn_run); row.addWidget(self.btn_export)
        self.body.addLayout(row)
        self.progress = QProgressBar(); self.progress.setValue(0)
        self.body.addWidget(self.progress)
        self.lbl_status = QLabel('尚未验证。加载结果后选择会话，再点击运行。')
        self.lbl_status.setWordWrap(True); self.body.addWidget(self.lbl_status)
        self.lbl_metrics = QLabel('误差统计：—')
        self.lbl_metrics.setWordWrap(True); self.body.addWidget(self.lbl_metrics)
        self.plot = ResidualPlot(self); self.body.addWidget(self.plot)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(['样本', '用途', '平移 mm', '旋转 °', 'PnP px', '状态'])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setMinimumHeight(180); self.table.setMaximumHeight(270)
        self.body.addWidget(self.table)
        self.lbl_warnings = QLabel(); self.lbl_warnings.setWordWrap(True)
        self.body.addWidget(self.lbl_warnings)
        for combo in (self.combo_mode, self.combo_session): combo.currentIndexChanged.connect(self.invalidate)
        for spin in (self.mm, self.deg, self.rms, self.anchors): spin.valueChanged.connect(self.invalidate)
        for box in (self.chk_same_board, self.chk_redetect, self.chk_static): box.toggled.connect(self.invalidate)
        self._update_scope()

    @staticmethod
    def _spin(low, high, value, suffix, decimals=2):
        spin = QDoubleSpinBox(); spin.setRange(low, high); spin.setDecimals(decimals)
        spin.setValue(value); spin.setSuffix(suffix)
        return spin

    def _message(self, text, level='warn'):
        self.lbl_status.setText(text)
        self.lbl_status.setStyleSheet('color:' + {'ok': '#2e9e4f', 'bad': '#c93636', 'warn': '#a46a13'}[level])

    def _update_scope(self):
        independent = self.combo_mode.currentData() == 'independent'
        busy = self.running() or self._external_busy
        self.chk_same_board.setEnabled(independent and not busy)
        self.chk_static.setEnabled(independent and not busy)
        self.anchors.setEnabled(independent and not self.chk_same_board.isChecked() and not busy)
        self.lbl_scope.setText(
            ('独立模式：X 始终不变，训练/复制样本不计分；至少 3 个评估点。'
             + ('必须保持与训练时相同的板位置。' if self.chk_same_board.isChecked() else
                f'前 {self.anchors.value()} 点只锚定 Y，其余才用于评估；允许板在两个会话之间移动。'))
            if independent else '同会话模式：与原求解 Y 比较，只能检查数据自洽；不等于机械臂/相机绝对精度。')

    def invalidate(self, *_):
        self._revision += 1
        self._report = None
        self.plot.set_report(None)
        self.table.setRowCount(0)
        self.lbl_metrics.setText('误差统计：—')
        self.lbl_warnings.clear()
        self._update_scope(); self._refresh_buttons()
        if not self.running(): self._message('参数或数据源已改变，请重新运行验证。')

    def set_result(self, result):
        self._source = read_calibration(result)
        is_memory = self._source.get('_source_kind') == 'current_memory_result'
        self.edit_result.setText(('本次内存结果：' + str(self._source.get('session', ''))) if is_memory
                                 else str(self._source.get('_result_path') or self._source.get('session', '')))
        directory = str(self._source.get('session_dir') or '')
        origin = Path(self._source.get('_result_path') or '.').parent
        if (origin / 'meta.json').is_file() and origin.name == self._source.get('session'):
            directory = str(origin)
        if directory and Path(directory).is_dir() and self.combo_mode.currentData() == 'consistency':
            i = self.combo_session.findData(directory)
            if i < 0:
                self.combo_session.addItem(Path(directory).name, directory)
                i = self.combo_session.count() - 1
            self.combo_session.setCurrentIndex(i)
        self.invalidate()

    def set_sessions(self, sessions):
        current = self.combo_session.currentData()
        self.combo_session.blockSignals(True)
        self.combo_session.clear()
        for item in sessions:
            self.combo_session.addItem(str(item.get('name', '')), str(item.get('path') or item.get('name', '')))
        if current and self.combo_session.findData(current) < 0:
            self.combo_session.addItem(Path(current).name, current)
        if current:
            self.combo_session.setCurrentIndex(self.combo_session.findData(current))
        self.combo_session.blockSignals(False)
        self._refresh_buttons()

    def _browse_result(self):
        path, _ = QFileDialog.getOpenFileName(self, '加载 eye-in-hand result.json', '', '手眼结果 (*.json)')
        if not path: return
        try:
            self._source = read_calibration(path)
            self.edit_result.setText(path)
            self.invalidate()
        except Exception as exc: self._message('加载失败：' + str(exc), 'bad')

    def _browse_session(self):
        path = QFileDialog.getExistingDirectory(self, '选择包含 meta.json / samples 的验证会话')
        if path:
            i = self.combo_session.findData(path)
            if i < 0:
                self.combo_session.addItem(Path(path).name, path)
                i = self.combo_session.count() - 1
            self.combo_session.setCurrentIndex(i)

    def running(self):
        return self._worker is not None and self._worker.isRunning()

    def set_busy(self, value):
        self._external_busy = bool(value)
        self._refresh_buttons()

    def _refresh_buttons(self):
        busy = self.running() or self._external_busy
        for control in (self.btn_load, self.btn_session, self.combo_mode, self.combo_session,
                        self.mm, self.deg, self.rms, self.chk_redetect): control.setEnabled(not busy)
        self.btn_run.setEnabled(not busy and self._source is not None and bool(self.combo_session.currentData()))
        self.btn_export.setEnabled(not busy and self._report is not None)
        self._update_scope()

    def run_validation(self):
        if self.running() or self._external_busy: return
        try:
            if self._source is None: raise ValueError('请先求解或加载历史结果')
            settings = ValidationSettings(mode=self.combo_mode.currentData(),
                translation_mm=self.mm.value(), rotation_deg=self.deg.value(), pnp_rms_px=self.rms.value(),
                anchor_count=self.anchors.value(), use_training_board=self.chk_same_board.isChecked(),
                board_static_confirmed=self.chk_static.isChecked(), redetect=self.chk_redetect.isChecked()).checked()
            directory = self.combo_session.currentData()
            if not directory: raise ValueError('请选择已采会话')
            self.invalidate()
            self._run_revision = self._revision
            worker = ValidationWorker(copy.deepcopy(self._source), directory, settings, parent=self)
            worker.progress.connect(self._progress)
            worker.completed.connect(self._complete)
            worker.failed.connect(self._failed)
            worker.finished.connect(self._finished)
            self._worker = worker
            self.progress.setValue(0)
            worker.start()
            self.busy_changed.emit(True)
            self._refresh_buttons()
            self._message('正在读取磁盘样本并离线验证；没有连接相机/机械臂。')
        except Exception as exc: self._message('验证未开始：' + str(exc), 'bad')

    def _progress(self, percent, text):
        self.progress.setValue(percent)
        self.lbl_status.setText(text)

    def _complete(self, report):
        if self._run_revision != self._revision:
            self._message('数据源已改变，旧验证结果已丢弃；请重新运行。')
            return
        self._report = report
        self.show_report(report)

    def _failed(self, text):
        self._report = None
        self._message('验证失败：' + text, 'bad')

    def _finished(self):
        worker, self._worker = self._worker, None
        if worker is not None: worker.deleteLater()
        self.busy_changed.emit(False)
        self._refresh_buttons()

    def show_report(self, report):
        label = {'PASS': '独立样本在当前阈值下达标（不是绝对精度证明）',
                 'SELF_CONSISTENT': '训练/所选样本自洽，尚未完成独立验证',
                 'LIMITED': '样本误差达标，但覆盖或数据完整性不足',
                 'INCOMPLETE': '存在缺失的 PnP 质量记录，不能判定通过',
                 'FAIL': '验证未达标，请检查异常样本、板固定、坐标方向和安装'}[report['verdict']]
        self._message(label, 'ok' if report['verdict'] == 'PASS' else 'bad' if report['verdict'] == 'FAIL' else 'warn')
        mm, deg, motion = report['translation_mm'], report['rotation_deg'], report['motion_closure']
        self.lbl_metrics.setText(
            f"评估 {report['evaluation_count']} 点，逐点达标 {report['pass_count']}；锚定 {report['anchor_count']}，排除训练/重复 {report['excluded_count']}。\n"
            f"平移 mm：均值 {mm['mean']:.3f} / RMS {mm['rms']:.3f} / P95 {mm['p95']:.3f} / 最大 {mm['max']:.3f}；"
            f"旋转 °：均值 {deg['mean']:.3f} / RMS {deg['rms']:.3f} / P95 {deg['p95']:.3f} / 最大 {deg['max']:.3f}。\n"
            f"AX=XB 闭环 {motion['pair_count']} 对：平移中位 {motion['translation_mm']['median']:.3f} mm，"
            f"旋转中位 {motion['rotation_deg']['median']:.3f}°；旋转轴覆盖秩 {motion['rotation_axis_rank']}。")
        rows = report['rows'] + [dict(r, status='EXCLUDED') for r in report['excluded']] + [
            dict(r, role='skipped', status='INVALID') for r in report['skipped']]
        self.table.setRowCount(len(rows))
        roles = {'evaluation': '评估', 'anchor': '锚定不计分', 'excluded_training': '训练排除',
                 'excluded_duplicate': '重复排除', 'skipped': '无效'}
        status = {'PASS': '达标', 'FAIL': '超阈值', 'ANCHOR': '不计分',
                  'QUALITY_UNKNOWN': '质量未确认', 'EXCLUDED': '不计分', 'INVALID': '无效'}
        for i, row in enumerate(rows):
            values = [row['name'], roles.get(row['role'], row['role']),
                      f"{row['translation_mm']:.3f}" if 'translation_mm' in row else '—',
                      f"{row['rotation_deg']:.3f}" if 'rotation_deg' in row else '—',
                      f"{row['rms_px']:.3f}" if row.get('rms_px') is not None else '—',
                      status.get(row['status'], row['status'])]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if row['status'] in ('FAIL', 'INVALID'): item.setForeground(QColor('#c93636'))
                if row.get('reason'): item.setToolTip(row['reason'])
                self.table.setItem(i, column, item)
        self.plot.set_report(report)
        self.lbl_warnings.setText('\n'.join('• ' + str(w) for w in report['warnings']) + '\n' + report['notes'])

    def _export(self):
        if self._report is None: return
        path, _ = QFileDialog.getSaveFileName(self, '保存验证报告（同名文件先备份）',
                                            'handeye_validation.json', '验证报告 (*.json)')
        if path:
            try:
                files = export_report(self._report, path)
                self._message('已导出：' + '；'.join(str(f) for f in files))
            except Exception as exc: self._message('报告保存失败：' + str(exc), 'bad')

    def shutdown(self):
        if self.running():
            self._worker.requestInterruption()
            self._worker.wait()  # Never destroy a live QThread; current saved-image operation finishes first.
