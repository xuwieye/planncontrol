# -*- coding: utf-8 -*-
"""求解线程：把 :func:`calib.solver.solve_session` 放到后台跑，事件转成 Qt 信号。

求解是纯计算（读盘 + 闭式解 + BA + bootstrap），但 20 个样本 × bootstrap 50 次
也要几秒钟 —— 放主线程会让界面卡住，进度条也刷不动。

信号约定::

    log      (level, message)  —— 日志面板
    progress (percent, text)   —— 进度条 + 步骤文字
    solved   (SolveResult)     —— 成功（用 object 传，避免 Qt 复制大对象）
    failed   (str)             —— 失败（消息可直接显示）

名字用 ``solved`` 而不是 ``finished``：``QThread`` 自带无参的 ``finished``
信号，同名覆盖容易被自己坑到（关窗时对不上谁发的）。
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path
from typing import Any, Optional

from PyQt5.QtCore import QThread, pyqtSignal

from calib.solver import SolverSettings, solve_session


class SolveWorker(QThread):
    """跑一轮求解的线程。"""

    log = pyqtSignal(str, str)
    progress = pyqtSignal(int, str)
    solved = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, directory, settings: Optional[SolverSettings] = None,
                 parent: Any = None) -> None:
        super().__init__(parent)
        self.directory = Path(directory)
        self.settings = settings or SolverSettings()

    # ================================================================ 线程体
    def run(self) -> None:  # noqa: D102 - QThread 约定
        try:
            result = solve_session(
                self.directory, self.settings,
                on_log=lambda level, message: self.log.emit(str(level), str(message)),
                on_progress=lambda percent, text: self.progress.emit(int(percent), str(text)),
            )
        except Exception as exc:  # noqa: BLE001 - 线程边界必须兜住所有异常
            if not isinstance(exc, RuntimeError):
                traceback.print_exc(file=sys.stderr)
            self.failed.emit(str(exc) or exc.__class__.__name__)
        else:
            self.solved.emit(result)
