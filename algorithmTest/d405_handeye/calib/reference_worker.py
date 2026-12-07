# -*- coding: utf-8 -*-
"""⑤页点云配准/轨迹生成后台线程。"""

from __future__ import annotations

import sys
import traceback
from typing import Any, Callable, Dict

from PyQt5.QtCore import QThread, pyqtSignal


class ReferenceWorker(QThread):
    """执行 ``job(progress, log) -> dict``，避免 Open3D/近邻计算卡住 GUI。"""

    log = pyqtSignal(str, str)
    progress = pyqtSignal(int, str)
    result = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, job: Callable[[Callable[[int, str], None],
                                      Callable[[str, str], None]], Dict],
                 parent: Any = None) -> None:
        super().__init__(parent)
        self._job = job

    def run(self) -> None:  # noqa: D102 - QThread 约定
        try:
            outcome = self._job(
                lambda percent, text: self.progress.emit(int(percent), str(text)),
                lambda level, text: self.log.emit(str(level), str(text)))
        except Exception as exc:  # noqa: BLE001 - 线程边界统一转失败信号
            if not isinstance(exc, RuntimeError):
                traceback.print_exc(file=sys.stderr)
            self.failed.emit(str(exc) or exc.__class__.__name__)
        else:
            self.result.emit(outcome)
