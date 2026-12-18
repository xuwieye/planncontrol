"""Read-only inspection results shared by the two execution modes in ⑧."""
import json
from pathlib import Path

from PyQt5 import QtCore, QtWidgets


class VisualReport(QtWidgets.QWidget):
    def __init__(self, parent, service, *, force=False):
        super().__init__(parent)
        self.service = service
        self.force = force
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.summary = QtWidgets.QLabel()
        self.summary.setTextFormat(QtCore.Qt.PlainText)
        self.summary.setWordWrap(True)
        self.view = QtWidgets.QPushButton('查看检测报告')
        self.history = QtWidgets.QPushButton('历史报告…')
        layout.addWidget(self.summary, 1)
        layout.addWidget(self.view)
        layout.addWidget(self.history)
        self.view.clicked.connect(self._view_current)
        self.history.clicked.connect(self._open_history)
        self.clear()

    def clear(self):
        self._pending = False
        self._previous = None
        self._text = self._path = ''
        self.summary.setText('执行结束后显示本次视觉检测结果。')
        self.view.setEnabled(False)

    def _last_summary(self):
        key = 'last_force_summary' if self.force else 'last_connected_summary'
        return getattr(getattr(self.service, 'client', None), key, None)

    def begin(self):
        self.clear()
        self._previous = self._last_summary()
        self._pending = True
        self.summary.setText('等待本次视觉检测结果…')

    def failed(self):
        # A preflight failure can leave the preceding run on the client.
        data = self._last_summary() if self._pending else None
        self.result(data if data is not self._previous else None)

    def result(self, data):
        self.clear()
        visual = data.get('visual_servo') if isinstance(data, dict) else None
        item = visual.get('inspection') if isinstance(visual, dict) else None
        if not isinstance(item, dict) or item.get('status') not in ('ready', 'error'):
            self.summary.setText('本次未取得视觉检测报告，精度未知。')
            return
        label = '本次检测' if item['status'] == 'ready' else '检测异常，精度未知'
        self.summary.setText(label + ' · ' + str(item.get('summary') or '无摘要'))
        self._path = str(item.get('path') or '')
        if isinstance(item.get('text'), str) and item['text'].strip():
            self._text = item['text']
            self.view.setEnabled(True)

    def _view_current(self):
        if self._text:
            self._show('本次视觉检测报告', self._text, self._path)

    def _open_history(self):
        import config
        root = Path(getattr(self.service, 'data_root', None) or config.ROOT_DIR)
        if self.force:
            folder = root / 'force_stream_runs'
        else:
            program = getattr(self.service, 'path', None)
            folder = (Path(program).parent if program else root) / 'canfd_runs'
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, '打开历史视觉检测报告', str(folder if folder.is_dir() else root),
            '视觉检测报告 (visual_report.json)')
        if not selected:
            return
        try:
            item = json.loads(Path(selected).read_text(encoding='utf-8-sig'))
            if (not isinstance(item, dict) or item.get('schema') != 'cleanbot.visual_inspection.v1'
                    or not isinstance(item.get('text'), str) or not item['text'].strip()):
                raise ValueError('请选择⑧生成的 visual_report.json。')
        except (OSError, ValueError, RecursionError) as error:
            QtWidgets.QMessageBox.warning(self, '无法打开检测报告', str(error))
            return
        self._show('历史视觉检测报告（只读）', item['text'], selected)

    def _show(self, title, text, path):
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle(title)
        layout = QtWidgets.QVBoxLayout(dialog)
        body = QtWidgets.QPlainTextEdit()
        body.setReadOnly(True)
        body.setPlainText(text + ('\n\n报告文件  ' + path if path else ''))
        layout.addWidget(body)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.resize(800, 560)
        try:
            dialog.exec_()
        finally:
            dialog.deleteLater()
