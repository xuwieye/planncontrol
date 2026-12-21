"""Background worker for the ⑨ four-stage hardware workflow."""

from __future__ import annotations

import traceback

from PyQt5.QtCore import QThread, pyqtSignal

from workflow_pipeline import WorkflowConfig, WorkflowError, run_all


class WorkflowWorker(QThread):
    stage = pyqtSignal(str, bool)
    log = pyqtSignal(str, str)
    progress = pyqtSignal(int, str)
    completed = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, config_path, runner, handeye, sequence, service, confirmations,
                 camera_released=None, live_stream=None, parent=None):
        super().__init__(parent)
        self.config_path = config_path
        self.runner = runner
        self.handeye = handeye
        self.sequence = sequence
        self.service = service
        self.confirmations = dict(confirmations)
        self.camera_released = camera_released
        self.live_stream = live_stream

    def run(self):
        previous_event = self.runner.on_event
        previous_progress = self.runner.on_progress
        self.runner.on_event = self._runner_event
        self.runner.on_progress = self._runner_progress
        try:
            if self.camera_released is not None:
                import time
                deadline = time.monotonic() + 6.0
                while not self.camera_released.is_set():
                    if self.sequence.cancelled.wait(0.03):
                        raise WorkflowError("④采图已取消，未开始走位")
                    if time.monotonic() >= deadline:
                        raise WorkflowError("相机预览尚未释放，未开始走位")
                if getattr(self.live_stream, "opened", False):
                    raise WorkflowError("相机预览流未关闭，未开始走位")
            config = WorkflowConfig.load(self.config_path)
            result = run_all(
                config,
                capture_confirmed=self.confirmations.get("capture") == "RUN_REAL_CAPTURE",
                operator_confirmed=self.confirmations.get("operator") == "RUN_REAL_HARDWARE",
                controller_identity_confirmed=(
                    self.confirmations.get("controller") == "CONTROLLER_ID_CONFIRMED"),
                service=self.service,
                capture_runner=self.runner,
                handeye=self.handeye,
                scan_sequence=self.sequence,
                on_stage=lambda text, capture: self.stage.emit(str(text), bool(capture)),
            )
        except Exception as error:
            traceback.print_exc()
            self.failed.emit(str(error) or error.__class__.__name__)
        else:
            self.completed.emit(result)
        finally:
            self.runner.on_event = previous_event
            self.runner.on_progress = previous_progress

    def _runner_event(self, kind, payload=None):
        payload = dict(payload or {})
        if kind == "log":
            self.log.emit(str(payload.get("level", "INFO")), str(payload.get("message", "")))
        elif kind == "state":
            self.log.emit("INFO", str(payload.get("text", "")))

    def _runner_progress(self, percent, text):
        self.progress.emit(int(percent), str(text))
