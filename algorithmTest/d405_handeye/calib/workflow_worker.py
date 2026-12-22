"""Background worker for the ⑨ four-stage hardware workflow."""

from __future__ import annotations

import json
import traceback

from PyQt5.QtCore import QThread, pyqtSignal

from workflow_pipeline import (
    WorkflowConfig,
    WorkflowError,
    capture_and_stitch,
    execute,
    register,
    run_all,
    solve,
)
from trajectory_editor.core import atomic_write


class WorkflowWorker(QThread):
    stage = pyqtSignal(str, bool)
    log = pyqtSignal(str, str)
    progress = pyqtSignal(int, str)
    completed = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, config_path, stage="all", runner=None, handeye=None, sequence=None, service=None,
                 camera_released=None, live_stream=None, parent=None):
        super().__init__(parent)
        self.config_path = config_path
        self.stage_name = str(stage)
        self.runner = runner
        self.handeye = handeye
        self.sequence = sequence
        self.service = service
        self.camera_released = camera_released
        self.live_stream = live_stream

    def run(self):
        previous_event = self.runner.on_event if self.runner is not None else None
        previous_progress = self.runner.on_progress if self.runner is not None else None
        if self.runner is not None:
            self.runner.on_event = self._runner_event
            self.runner.on_progress = self._runner_progress
        try:
            if self.stage_name in ("all", "capture-stitch") and self.camera_released is not None:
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
            if self.stage_name == "all":
                result = run_all(
                    config,
                    capture_confirmed=True,
                    operator_confirmed=True,
                    controller_identity_confirmed=True,
                    service=self.service,
                    capture_runner=self.runner,
                    handeye=self.handeye,
                    scan_sequence=self.sequence,
                    on_stage=lambda text, capture: self.stage.emit(str(text), bool(capture)),
                )
            elif self.stage_name == "capture-stitch":
                self.stage.emit("④ 自动采图拼接", True)
                result = capture_and_stitch(
                    config, runner=self.runner, handeye=self.handeye,
                    confirmed=True, sequence=self.sequence)
            elif self.stage_name == "register":
                self.stage.emit("⑤ Mesh 可见区配准", False)
                merged_cloud = config.get("merged_cloud")
                result = register(config, source_path=(None if merged_cloud in (None, "", "latest")
                                                        else merged_cloud))
            elif self.stage_name == "solve":
                self.stage.emit("⑥ IK 与完整路径审核", False)
                result = solve(config)
            elif self.stage_name == "execute":
                self.stage.emit("⑧ CANFD 执行", False)
                result = execute(
                    config, service=self.service,
                    operator_confirmed=True, controller_identity_confirmed=True)
            else:
                raise WorkflowError(f"未知工作流阶段：{self.stage_name}")
            self._persist_artifacts(config, self.stage_name, result)
            self.stage.emit(f"{self.stage_name} 完成", False)
        except Exception as error:
            traceback.print_exc()
            self.failed.emit(str(error) or error.__class__.__name__)
        else:
            self.completed.emit({"stage": self.stage_name, "result": result})
        finally:
            if self.runner is not None:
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

    @staticmethod
    def _persist_artifacts(config, stage, result):
        values = dict(config.values)
        if stage == "all":
            stages = result.get("stages") or {}
            capture = stages.get("capture_stitch") or {}
            registration = stages.get("registration") or {}
            ik = stages.get("ik") or {}
        elif stage == "capture-stitch":
            capture, registration, ik = result, {}, {}
        elif stage == "register":
            capture = {"merged_cloud": result.get("source")}
            registration, ik = result, {}
        elif stage == "solve":
            capture, registration, ik = {}, {}, result
        elif stage == "execute":
            capture, registration, ik = {}, {}, {"program": result.get("program")}
        else:
            capture, registration, ik = {}, {}, {}
        if capture.get("merged_cloud"):
            values["merged_cloud"] = str(capture["merged_cloud"])
        if registration.get("registration"):
            values["registration_file"] = str(registration["registration"])
        if ik.get("program"):
            values["program"] = str(ik["program"])
        atomic_write(config.config_path, json.dumps(values, ensure_ascii=False, indent=2) + "\n")
