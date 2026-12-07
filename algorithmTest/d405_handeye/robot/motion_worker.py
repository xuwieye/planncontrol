# -*- coding: utf-8 -*-
"""串行命令执行线程。

所有可能阻塞的 SDK 调用都提交到这里执行，保证两件事：

1. **UI 线程永不阻塞** —— ``rm_movej(block=1)`` 会一直等到机械臂到位，
   放在主线程会让整个界面冻住
2. **命令按提交顺序串行执行** —— 不会出现「上电还没完成就开始运动」

用法::

    worker.submit("connect", client.connect, config.ROBOT_IP, config.ROBOT_PORT)   # 地址见 config.py

    worker.started.connect(...)     # (命令名)          开始执行
    worker.succeeded.connect(...)   # (命令名, 返回值)   执行成功
    worker.failed.connect(...)      # (命令名, 错误信息) 执行失败

``name`` 只用于回传分发，本类不解释它的含义。
"""

from __future__ import annotations

import queue
import sys
import traceback
from typing import Any, Callable

from PyQt5.QtCore import QThread, pyqtSignal

#: 等待线程退出（含正在执行的命令）的最长时间
_STOP_WAIT_MS = 5000


class MotionWorker(QThread):
    """FIFO 命令队列线程。"""

    #: 命令开始执行：(命令名)
    started = pyqtSignal(str)
    #: 命令执行成功：(命令名, 返回值)
    succeeded = pyqtSignal(str, object)
    #: 命令执行失败：(命令名, 错误信息)
    failed = pyqtSignal(str, str)

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self._queue: queue.Queue[tuple[str, Callable[..., Any], tuple, dict]] = queue.Queue()
        self._running = True

    # ================================================================ 接口
    def submit(self, name: str, func: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        """把一条命令排进队列。``func`` 会在工作线程里被调用。"""
        self._queue.put((name, func, args, kwargs))

    def pending(self) -> int:
        """队列中还没开始执行的命令数。"""
        return self._queue.qsize()

    def stop(self) -> None:
        """请求退出并等待线程结束（会等当前命令跑完）。"""
        self._running = False
        self.wait(_STOP_WAIT_MS)

    # ================================================================ 线程体
    def run(self) -> None:  # noqa: D102 - QThread 约定
        while self._running:
            try:
                name, func, args, kwargs = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue

            self.started.emit(name)
            try:
                result = func(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - 线程边界必须兜住所有异常
                # 非预期异常打到 stderr，方便在终端里排查
                if not isinstance(exc, RuntimeError):
                    traceback.print_exc(file=sys.stderr)
                self.failed.emit(name, str(exc) or exc.__class__.__name__)
            else:
                self.succeeded.emit(name, result)
