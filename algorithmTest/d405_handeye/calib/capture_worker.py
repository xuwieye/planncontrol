# -*- coding: utf-8 -*-
"""采集线程：把 :class:`calib.capture.CaptureRunner` 跑到后台，事件转成 Qt 信号。

为什么必须单开一条线程（而不是塞进 ``MotionWorker`` 那条 FIFO）：
一轮采集是「走位 → 等停稳 → 抓帧 → 检测 → 存盘」的长流程，中间还要响应
**暂停 / 中止**；塞进 FIFO 的话，暂停与中止会排在当前命令后面，等于没生效。

信号约定（与 ``robot/motion_worker.py``、``camera/frame_worker.py`` 同款风格）::

    log      (level, message)          —— 日志面板
    state    (text, level)             —— 采集页步骤条（run/warn/error/done/idle）
    progress (dict)                    —— 进度条 + 计数
    sample   (dict)                    —— 样本表一行（+ 可能的叠加图路径）
    finished (dict)                    —— 收尾摘要（含 status/counts）
    failed   (str)                     —— 非预期异常（会带完整栈到 stderr）

安全提示：``abort()`` 只是在**点位之间**生效（不会打断正在走的轨迹，
那是急停条的职责）；要立刻停住请用 Esc / 急停按钮。
"""

from __future__ import annotations

import sys
import traceback
from typing import Any, Callable, Dict, Optional

from PyQt5.QtCore import QThread, pyqtSignal

from calib.capture import CaptureAborted, CaptureRunner

#: 等待线程退出（含正在执行的收尾动作）的最长时间
_STOP_WAIT_MS = 8000


class CaptureWorker(QThread):
    """跑一轮采集的线程。

    :param runner: :class:`calib.capture.CaptureRunner`（事件出口由本类接管）
    :param job: 无参可调用对象，返回收尾摘要（例如 ``lambda: runner.run_auto(pose)``）
    """

    log = pyqtSignal(str, str)
    state = pyqtSignal(str, str)
    progress = pyqtSignal(dict)
    sample = pyqtSignal(dict)
    finished = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, runner: CaptureRunner, job: Callable[[], Dict],
                 parent: Any = None) -> None:
        super().__init__(parent)
        self.runner = runner
        self._job = job
        runner.on_event = self._on_event

    # ================================================================ 接口
    def request_pause(self, paused: bool) -> None:
        """暂停 / 继续（在下一个点位之间生效）。"""
        self.runner.request_pause(paused)

    def abort(self, reason: str = "用户中止") -> None:
        """请求中止（在下一个点位之间生效）。"""
        self.runner.abort(reason)

    def stop(self, wait_ms: int = _STOP_WAIT_MS) -> None:
        """中止并等待线程结束（关窗口时用：不能把线程留在半路）。"""
        self.abort("窗口关闭")
        self.wait(wait_ms)

    # ================================================================ 内部
    def _on_event(self, kind: str, payload: Optional[Dict] = None) -> None:
        payload = dict(payload or {})
        if kind == "log":
            self.log.emit(str(payload.get("level", "INFO")), str(payload.get("message", "")))
        elif kind == "state":
            self.state.emit(str(payload.get("text", "")), str(payload.get("level", "run")))
        elif kind == "progress":
            self.progress.emit(payload)
        elif kind == "sample":
            self.sample.emit(payload)

    def run(self) -> None:  # noqa: D102 - QThread 约定
        try:
            summary = self._job()
        except CaptureAborted as exc:
            self.finished.emit({"status": "aborted", "reason": str(exc), **self.runner.counts})
        except Exception as exc:  # noqa: BLE001 - 线程边界必须兜住所有异常
            if not isinstance(exc, RuntimeError):
                traceback.print_exc(file=sys.stderr)
            self.failed.emit(str(exc) or exc.__class__.__name__)
        else:
            self.finished.emit(dict(summary or {}))
