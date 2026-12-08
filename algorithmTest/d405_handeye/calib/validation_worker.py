"""Read-only validation worker. No imports of robot/control/camera streaming clients."""
from PyQt5.QtCore import QThread, pyqtSignal
from calib.handeye_validation import ValidationError, validate_session


class ValidationWorker(QThread):
    completed = pyqtSignal(object)
    failed = pyqtSignal(str)
    progress = pyqtSignal(int, str)

    def __init__(self, source, directory, settings, parent=None):
        super().__init__(parent)
        self.source, self.directory, self.settings = source, directory, settings

    def _progress(self, percent, text):
        if self.isInterruptionRequested():
            raise ValidationError('验证已取消（没有运动）')
        self.progress.emit(percent, text)

    def run(self):
        try:
            report = validate_session(self.source, self.directory, self.settings,
                                      on_progress=self._progress)
            if not self.isInterruptionRequested(): self.completed.emit(report)
        except Exception as exc:
            self.failed.emit(str(exc))
