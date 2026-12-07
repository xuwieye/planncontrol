# -*- coding: utf-8 -*-
"""把「槽函数里没接住的异常」变成一条日志，而不是让整个进程 abort。

背景（**实测确认**，``ui_review/_probe_slot.py`` 跑的对比）::

    不装 hook：RuntimeError 抛出 → 进程直接死，退出码 -1073740791 (0xC0000409)
    装了 hook：同样抛出 → 打完整栈 + 事件循环继续跑，退出码 0

PyQt5 对「信号回调 / 槽函数里未接住的 Python 异常」默认调用 ``qFatal()``。
对一个「机械臂正在走位、相机正在采图」的工具来说，一条刷新界面的代码写错
就把整个程序带走，代价太大 —— 采集进程没了，控制器那头还在按上一条轨迹走。

装上这个 hook 后异常降级成一条 ERROR 日志（完整栈同时打到 stderr）。
**这是刻意的取舍**：不静默 —— 日志里一定看得见，且带文件名行号；
但也不因为一个界面刷新失败就终止整台设备的运行。
"""

from __future__ import annotations

import sys
import traceback
from typing import Callable, Optional

#: 日志回调签名：``(level, message)``
LogSink = Callable[[str, str], None]


def format_exception(exc_type, exc_value, exc_tb) -> str:
    """完整可读的异常文本（含各层栈）。"""
    return "".join(
        traceback.format_exception(exc_type, exc_value, exc_tb)
    ).rstrip()


def innermost_frame(exc_tb) -> str:
    """最内层的「文件:行号 函数名」——日志面板一行放不下完整栈，先给位置。"""
    frame = exc_tb
    while frame is not None and frame.tb_next is not None:
        frame = frame.tb_next
    if frame is None:
        return "?"
    code = frame.tb_frame.f_code
    return f"{code.co_filename}:{frame.tb_lineno} {code.co_name}()"


def install_excepthook(log: Optional[LogSink] = None, echo: bool = True) -> None:
    """装钩子。``log`` 通常是 ``MainWindow.log``；可以先不传，建好窗口再装一次。

    :param log: ``(level, message)`` 回调，异常摘要会以 ``ERROR`` 级别送进去
    :param echo: 是否把完整栈同时打到 stderr（截图/无头模式下也看得到）
    """

    def hook(exc_type, exc_value, exc_tb) -> None:
        # Ctrl+C 走原生路径：那是用户要退出
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return

        if echo:
            # 完整栈：出错时第一时间能拿到，不用去猜
            print(format_exception(exc_type, exc_value, exc_tb),
                  file=sys.stderr, flush=True)
        if log is not None:
            try:
                log("ERROR", f"界面线程出现未处理异常（程序继续运行）："
                             f"{exc_type.__name__}: {exc_value} "
                             f"@ {innermost_frame(exc_tb)}")
            except Exception:  # noqa: BLE001 - 记日志本身失败就算了，别再抛
                pass

    sys.excepthook = hook


class ThreadExcepthook:
    """给 ``threading.excepthook`` 用（Python 3.8+）：别的线程炸了也记一条。

    采集线程、相机线程都是 ``threading.Thread`` 派生的 Qt 线程；
    它们里面若真抛到线程外，默认只是把栈打到 stderr。这里顺手也送进日志面板。
    """

    def __init__(self, log: Optional[LogSink] = None) -> None:
        self.log = log

    def __call__(self, args) -> None:
        text = format_exception(args.exc_type, args.exc_value, args.exc_traceback)
        print(f"[线程 {getattr(args.thread, 'name', '?')}] {text}",
              file=sys.stderr, flush=True)
        if self.log is not None:
            try:
                self.log("ERROR", f"子线程 {getattr(args.thread, 'name', '?')} 出现未处理异常："
                                  f"{args.exc_type.__name__}: {args.exc_value}")
            except Exception:  # noqa: BLE001
                pass
