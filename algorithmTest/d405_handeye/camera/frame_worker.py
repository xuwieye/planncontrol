# -*- coding: utf-8 -*-
"""抓图线程：抓图要开流 + 预热（约 1 秒，期间阻塞），必须离开 UI 线程。

与 ``robot/motion_worker.py`` 同款 FIFO 命令队列：结果用 ``succeeded(name, result)``
回传，失败用 ``failed(name, message)``。当前提交的名字：

===========  ==========================================================
``probe``    :meth:`camera.local_d405.LocalD405.probe`（import pyrealsense2 + 枚举设备）
``grab``     用户点「抓一帧」→ 抓图 + 检出
``grab_auto``  自动预览的定时抓图（失败只提示一次，见主窗口）
===========  ==========================================================
"""

from __future__ import annotations

import queue
import sys
import traceback
from typing import Any, Callable

from PyQt5.QtCore import QThread, pyqtSignal

#: 等待线程退出（含正在执行的命令）的最长时间
_STOP_WAIT_MS = 5000


class FrameWorker(QThread):
    """FIFO 命令队列线程（相机版）。"""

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
                if not isinstance(exc, RuntimeError):
                    traceback.print_exc(file=sys.stderr)
                self.failed.emit(name, str(exc) or exc.__class__.__name__)
            else:
                self.succeeded.emit(name, result)
