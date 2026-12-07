# -*- coding: utf-8 -*-
"""拼接采图线程：把 :class:`calib.stitch.StitchRunner` 的抓图 / 拼接放到后台跑。

为什么要单开线程：

* **抓一个点位** ≈ 开流 + 预热（约 1s）+ 抓 3 帧 + 建云（几十万点的反投影、取色、写盘），
  放主线程界面会卡住；
* **拼接**会读全部样本点云再合并（含体素抽稀、最近邻抽查），样本多了要几秒。

信号约定（与 ``calib/capture_worker.py``、``calib/solve_worker.py`` 同款）::

    log      (level, message)   —— 日志面板
    state    (text, level)      —— ④页步骤条（run/warn/error/done/idle）
    progress (percent, text)    —— 进度条（拼接用）
    sample   (dict)             —— 样本表一行（抓完一个点位发一次）
    result   (object)           —— 本次任务的成功结果（抓图结果 / 拼接摘要）
    failed   (str)              —— 失败（消息可直接显示）

结果信号叫 ``result`` 而不是 ``finished``：``QThread`` 自带无参的 ``finished``，
同名覆盖过容易把自己坑到。
"""

from __future__ import annotations

import sys
import traceback
from typing import Any, Callable, Dict, Optional

from PyQt5.QtCore import QThread, pyqtSignal

from calib.stitch import StitchRunner


class StitchWorker(QThread):
    """跑一次 ④页任务（采集一个点位 / 拼一次）的线程。

    :param runner: :class:`calib.stitch.StitchRunner`（事件出口由本类接管）
    :param job: 无参可调用对象，返回本次任务的结果字典
    """

    log = pyqtSignal(str, str)
    state = pyqtSignal(str, str)
    progress = pyqtSignal(int, str)
    sample = pyqtSignal(dict)
    result = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, runner: StitchRunner, job: Callable[[], Dict],
                 parent: Any = None) -> None:
        super().__init__(parent)
        self.runner = runner
        self._job = job
        runner.on_event = self._on_event
        runner.on_progress = self._on_progress

    # ================================================================ 内部
    def _on_event(self, kind: str, payload: Optional[Dict] = None) -> None:
        payload = dict(payload or {})
        if kind == "log":
            self.log.emit(str(payload.get("level", "INFO")), str(payload.get("message", "")))
        elif kind == "state":
            self.state.emit(str(payload.get("text", "")), str(payload.get("level", "run")))
        elif kind == "sample":
            self.sample.emit(payload)

    def _on_progress(self, percent: int, text: str) -> None:
        self.progress.emit(int(percent), str(text))

    # ================================================================ 线程体
    def run(self) -> None:  # noqa: D102 - QThread 约定
        try:
            outcome = self._job()
        except Exception as exc:  # noqa: BLE001 - 线程边界必须兜住所有异常
            if not isinstance(exc, RuntimeError):
                traceback.print_exc(file=sys.stderr)
            self.failed.emit(str(exc) or exc.__class__.__name__)
        else:
            self.result.emit(outcome)
