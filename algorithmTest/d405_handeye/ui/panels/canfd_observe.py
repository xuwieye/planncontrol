"""Read-only Gemini observation for ordinary CANFD trajectory execution in ⑧."""
import hashlib
import math
from contextlib import contextmanager
from pathlib import Path
import time

from PyQt5 import QtCore, QtWidgets

from .visual_report import VisualReport


class CanfdObserve(QtWidgets.QWidget):
    def __init__(self, compact):
        super().__init__(compact)
        self.compact = compact
        self._source = None
        self._running = False
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        controls = QtWidgets.QHBoxLayout()
        layout.addLayout(controls)
        self.check = QtWidgets.QCheckBox('Gemini 336L 视觉伺服 · 仅观测')
        self.check.setToolTip('普通 CANFD 整条轨迹或选定段执行时显示视觉偏差。'
                              '仍会真实运动，沿用原关节指令。预计算不会打开相机。')
        self.handeye = QtWidgets.QLineEdit()
        self.handeye.setPlaceholderText('③ 当前相机的手眼 result.json')
        self.browse = QtWidgets.QPushButton('选择手眼结果…')
        controls.addWidget(self.check)
        controls.addWidget(self.handeye, 1)
        controls.addWidget(self.browse)
        extra = QtWidgets.QHBoxLayout()
        layout.addLayout(extra)
        self.reference = QtWidgets.QLineEdit()
        self.reference.setPlaceholderText('选填 · 实时 XY 观测需与本轨迹同一 Base 的⑥点云快照')
        self.reference.setClearButtonEnabled(True)
        self.choose_reference = QtWidgets.QPushButton('选观测参考云…')
        extra.addWidget(self.reference, 1)
        extra.addWidget(self.choose_reference)
        self.reference.textChanged.connect(self._changed)
        self.choose_reference.clicked.connect(self._choose_reference)
        registration = QtWidgets.QHBoxLayout()
        layout.addLayout(registration)
        self.registration = QtWidgets.QLineEdit()
        self.registration.setPlaceholderText('选填 · 同一 Base 的⑤ registration.json，仅用于结束后配准')
        self.registration.setClearButtonEnabled(True)
        self.choose_registration = QtWidgets.QPushButton('选⑤配准结果…')
        registration.addWidget(self.registration, 1)
        registration.addWidget(self.choose_registration)
        self.registration.textChanged.connect(self._changed)
        self.choose_registration.clicked.connect(self._choose_registration)
        self.reference_note = QtWidgets.QLabel(
            '两项最多选一项。均留空时，结束后尝试用⑥轨迹关联的⑤模板配准。'
            '无模板仅记录深度，实时 XY 偏差未知。')
        self.reference_note.setWordWrap(True)
        layout.addWidget(self.reference_note)
        self.readout = QtWidgets.QLabel()
        self.readout.setTextFormat(QtCore.Qt.PlainText)
        self.readout.setWordWrap(True)
        layout.addWidget(self.readout)
        self.report = VisualReport(self, compact.window.service)
        layout.addWidget(self.report)
        self._expiry = QtCore.QTimer(self)
        self._expiry.setSingleShot(True)
        self._expiry.setTimerType(QtCore.Qt.PreciseTimer)
        self._expiry.timeout.connect(self._expired)
        self.check.toggled.connect(self._changed)
        self.handeye.textChanged.connect(self._changed)
        self.browse.clicked.connect(self._choose)

    def _choose(self):
        from config import DATA_ROOT
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, '选择③ Gemini 336L 手眼标定结果', str(DATA_ROOT), '手眼结果 (result.json)')
        if selected:
            self.handeye.setText(selected)

    def _choose_reference(self):
        from config import DATA_ROOT
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, '选择与轨迹同一 Base 的⑥点云快照，仅供观测', str(DATA_ROOT),
            '⑥ 当前 Base 米制点云 (point_cloud_current_base.npy)')
        if selected:
            self.reference.setText(selected)

    def _choose_registration(self):
        from config import DATA_ROOT
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, '选择与轨迹同一 Base 的⑤配准结果，仅用于事后检测', str(DATA_ROOT),
            '⑤ 配准结果 (registration.json)')
        if selected:
            self.registration.setText(selected)

    def _changed(self):
        self._reset()
        self.compact.window.invalidate()

    def _reset(self):
        self._running = False
        self._expiry.stop()
        self.report.clear()
        self.readout.setText('执行时会真实运动，仅记录偏差，不纠偏。请先关闭①和④的相机预览。')

    @contextmanager
    def loading_preview(self, report_sha256):
        """Carry explicit choices only across export of this same ⑥ report."""
        reference, registration = self.reference.text(), self.registration.text()
        yield
        service = self.compact.window.service
        evidence = (service.program or {}).get('evidence') or {}
        if (self.check.isChecked() and report_sha256 and evidence.get('report_sha256') == report_sha256
                and 'point_cloud' not in evidence):
            self.reference.setText(reference)
            self.registration.setText(registration)

    def sync(self):
        w = self.compact.window
        service = w.service
        streaming = service.config.execution_mode == 'canfd_stream'
        preview = getattr(self.compact.panel, 'pending_ik', None) or {}
        source = (streaming, service.path, service.digest, service.execution_phase_index,
                  preview.get('report_sha256'))
        if source != self._source:
            if self._source is not None:
                with QtCore.QSignalBlocker(self.reference), QtCore.QSignalBlocker(self.registration):
                    self.reference.clear()
                    self.registration.clear()
            self._source = source
            self._reset()
        if not streaming and self.check.isChecked():
            with QtCore.QSignalBlocker(self.check):
                self.check.setChecked(False)
        self.setVisible(streaming)
        idle = not (w.normal_busy or service.busy or (hasattr(w, 'peer_busy') and w.peer_busy()))
        self.check.setEnabled(streaming and idle)
        active = streaming and self.check.isChecked()
        for widget in (self.handeye, self.browse):
            widget.setVisible(active)
            widget.setEnabled(active and idle)
        self.readout.setVisible(active)
        self.report.setVisible(active)
        self.report.setEnabled(idle)
        bound = ((service.program or {}).get('evidence') or {}).get('point_cloud') or preview.get('cloud_bound')
        self.reference_note.setVisible(active and not bound)
        for widget in (self.reference, self.choose_reference):
            widget.setVisible(active and not bound)
            widget.setEnabled(active and idle and not bound and not self.registration.text().strip())
        for widget in (self.registration, self.choose_registration):
            widget.setVisible(active and not bound)
            widget.setEnabled(active and idle and not bound and not self.reference.text().strip())

    def options(self):
        """Snapshot the hand-eye file on the GUI thread before dispatching the worker."""
        if not self.check.isChecked():
            return {}
        from cleanbot_hardware.editor_program import SCHEMA
        from cleanbot_hardware.visual_servo import load_calibration
        import config
        service = self.compact.window.service
        if service.config.execution_mode != 'canfd_stream':
            raise ValueError('普通视觉观测仅适用于 CANFD 流式执行。')
        program = service.program or {}
        cloud = (program.get('evidence') or {}).get('point_cloud')
        if program.get('schema') != SCHEMA:
            raise ValueError('请导入⑥已检查的关节程序。')
        if cloud is not None and (not isinstance(cloud, dict) or not cloud.get('path') or not cloud.get('sha256')):
            raise ValueError('轨迹的配准云绑定不完整，请重新检查。')
        host = self.compact.panel.host
        auto = getattr(getattr(host, 'connection_panel', None), 'chk_auto_preview', None)
        stitch = getattr(host, 'stitch_panel', None)
        worker = getattr(host, 'camera_worker', None)
        if ((auto is not None and auto.isChecked()) or (stitch is not None and stitch.live_preview())
                or getattr(getattr(host, '_live_stream', None), 'opened', False)
                or (worker is not None and worker.pending())):
            raise ValueError('请先关闭①和④相机预览，等待相机释放后再执行。')
        path = Path(self.handeye.text().strip()).expanduser()
        if path.name != 'result.json' or not path.is_file():
            raise ValueError('请选择③ Gemini 336L 的手眼标定结果 result.json。')
        path = path.resolve()
        options = dict(mode='observe', handeye_path=str(path),
                       handeye_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if not cloud and self.registration.text().strip():
            if self.reference.text().strip():
                raise ValueError('⑥点云快照和⑤配准结果只能选择一项。')
            registration = Path(self.registration.text().strip()).expanduser().resolve()
            if registration.name != 'registration.json' or not registration.is_file():
                raise ValueError('请选择同一 Base 的⑤配准结果 registration.json。')
            options.update(registration_path=str(registration),
                           registration_sha256=hashlib.sha256(registration.read_bytes()).hexdigest())
        if not cloud and self.reference.text().strip():
            from cleanbot_hardware.point_cloud_collision import ASSET
            reference = Path(self.reference.text().strip()).expanduser().resolve()
            if reference.name != ASSET or not reference.is_file():
                raise ValueError('请选用同一 Base 的⑥米制快照 '+ASSET+'，或留空。')
            options.update(reference_path=str(reference),
                           reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest())
        camera, _ = load_calibration(options)
        if (config.CAMERA_BACKEND != config.GEMINI_BACKEND
                or (config.GEMINI_SERIAL and camera['serial'] != config.GEMINI_SERIAL)):
            raise ValueError('请核对当前 Gemini 336L 的序列号和手眼标定文件。')
        return {'visual_servo': options}

    def begin(self):
        self._reset()
        self._running = self.check.isChecked()
        if self._running:
            self.report.begin()
            self.readout.setText('工具 XY 偏差未知 · 等待本次视觉反馈')

    def finish(self):
        if self._running:
            self._running = False
            self._expiry.stop()
            self.readout.setText('本次观测已结束。仅记录偏差，未调整普通轨迹。')

    def _expired(self):
        if self._running:
            self.readout.setText('工具 XY 偏差未知 · 视觉反馈已过期')

    def feedback(self, row):
        if not self._running or not isinstance(row, dict) or row.get('mode') != 'observe':
            return
        from cleanbot_hardware.visual_servo import MAX_AGE_S
        self._expiry.stop()
        stamp = row.get('stamp_s')
        finite = lambda v: isinstance(v, (int, float)) and math.isfinite(v)
        age = time.monotonic() - stamp if finite(stamp) else None
        xy = row.get('offset_tool_mm')
        if row.get('depth_only') and age is not None and 0 <= age <= MAX_AGE_S:
            z = row.get('ring_median_z_mm')
            median = f'环带 Z 中位数 {z:+.2f} mm' if finite(z) else '环带深度不足'
            self.readout.setText(f"有效深度 {row['depth_points']} 点 · 刷头环带 {row['roi_points']} 点 · "
                                 f"{median} · 帧龄 {age*1000:.0f} ms · 无参考云，XY 偏差未知")
            self._expiry.start(max(1, int((MAX_AGE_S-age)*1000)))
            return
        if (row.get('valid') is True and age is not None and 0 <= age <= MAX_AGE_S
                and isinstance(xy, (list, tuple)) and len(xy) == 2 and all(map(finite, xy))):
            self.readout.setText(f'工具 XY 偏差 ({xy[0]:+.2f}, {xy[1]:+.2f}) mm · '
                                 f'帧龄 {age * 1000:.0f} ms · 仅观测，未纠偏')
            self._expiry.start(max(1, int((MAX_AGE_S - age) * 1000)))
        else:
            reason = ('视觉反馈已过期' if row.get('valid') else row.get('status') or '等待有效观测')
            self.readout.setText('工具 XY 偏差未知 · ' + str(reason))
