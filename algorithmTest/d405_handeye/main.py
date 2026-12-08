#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""d405_handeye —— D405 手眼标定工具（eye-in-hand）启动入口。

当前处于**界面骨架阶段**：三个页面（① 连接与示教 / ② 采集 / ③ 求解）的
控件与命令分发已就位，但没有接任何硬件 —— 点击只会在日志栏留下
``[未实现] 阶段 ? · 功能名`` 记录；危险动作（上电/下电/开始采集/中止）会先弹
二次确认框。实施步骤与验收判据见 ``docs/PLAN.md``。

用法::

    python main.py                    # 打开界面
    python main.py -v                 # 界面上的操作同步打到控制台（无头调试）
    python main.py --screenshot out/  # 三个页面各渲染一张 PNG 后退出（评审/回归）

.. note::
   这个文件刻意做得很薄，并且只在 ``__main__`` 里 import 主程序 ——
   Windows 的 multiprocessing(spawn) 创建子进程时会重新 import 主脚本，
   薄入口 + ``freeze_support()`` 可以避免子进程把整个界面重建一遍。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Windows 控制台默认是 GBK，日志里的 ↔、σ 这类字符会直接抛 UnicodeEncodeError。
# 在入口处统一切成 UTF-8，并允许替换无法编码的字符。
for _stream in ("stdout", "stderr"):
    _obj = getattr(sys, _stream, None)
    if _obj is not None and hasattr(_obj, "reconfigure"):
        try:
            _obj.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001 - 改不动就算了
            pass


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="D405 手眼标定工具（界面骨架阶段）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="把界面日志同步打到 stdout（无头调试用）")
    parser.add_argument("--screenshot", metavar="DIR", default=None,
                        help="把每个页面各渲染成 PNG 到 DIR 后退出（用于评审/回归）")
    return parser.parse_args(argv)


def pump(app, seconds: float = 0.4) -> None:
    """跑一小段事件循环（截图前让布局稳定下来）。"""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)


def main(argv=None) -> int:
    args = parse_args(argv)

    try:
        import multiprocessing

        multiprocessing.freeze_support()
    except Exception:  # noqa: BLE001
        pass

    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtWidgets import QApplication

    from ui.error_hook import ThreadExcepthook, install_excepthook
    from ui.main_window import MainWindow
    from ui.style import STYLESHEET

    # 先装钩子再建界面：PyQt5 对「槽函数里未接住的异常」默认调 qFatal() 直接干掉进程。
    # 装了钩子之后，异常降级成一条 ERROR 日志 + stderr 上的完整栈，事件循环继续跑。
    install_excepthook()
    import threading

    threading.excepthook = ThreadExcepthook()

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    app.setApplicationName("d405_handeye")
    app.setStyleSheet(STYLESHEET)

    window = MainWindow()
    window.set_log_echo(args.verbose)
    # 界面建好后把日志面板接上：异常摘要直接进左侧日志栏，完整栈仍在 stderr
    install_excepthook(window.log)
    threading.excepthook = ThreadExcepthook(window.log)
    window.show()

    def event_loop():
        result=app.exec_()
        # Release native widgets before Python's arbitrary wrapper/closure GC
        # order. Keep QApplication alive while pending Qt deletes are flushed.
        install_excepthook()
        threading.excepthook=ThreadExcepthook()
        from ui.lifecycle import dispose_closed_window
        dispose_closed_window(app,window)
        return result

    if not args.screenshot:
        return event_loop()

    # -------------------------------------------------------------- 截图模式
    # 放在事件循环内部跑（QTimer.singleShot），不要在外面手动 pump ——
    # 没有 exec_() 的 QApplication 在长时间 processEvents 下行为不稳定。
    def shoot() -> None:
        out_dir = Path(args.screenshot)
        out_dir.mkdir(parents=True, exist_ok=True)

        def clean(text: str) -> str:
            """页签名不能直接当文件名：里面的 ``/`` 会被当成路径分隔符，保存会静静失败。"""
            for bad in '/\\:*?"<>|':
                text = text.replace(bad, "_")
            return text.replace(" ", "_")

        def save(name: str) -> None:
            # 切页后滚动条与布局可能还没收敛，先把滚动位置归零、跑一次布局再抓图
            page = window.tabs.widget(window.tabs.currentIndex())
            page.horizontalScrollBar().setValue(0)
            page.verticalScrollBar().setValue(0)
            layout = page.widget().layout()
            if layout is not None:
                layout.activate()
            pump(app, 0.25)

            path = out_dir / f"{clean(name)}.png"
            if not window.grab().save(str(path)):
                print(f"  ⚠ 保存失败：{path}", flush=True)
                return
            print(f"  已保存 {path}", flush=True)

        def capture(panel, prefix: str) -> None:
            """先拍页面本身，页内还有子页签的话也各拍一张。"""
            save(prefix)
            get_inner = getattr(panel, "inner_tabs", None)
            if not callable(get_inner):
                return
            tabs_inner = get_inner()
            for inner_index in range(tabs_inner.count()):
                tabs_inner.setCurrentIndex(inner_index)
                pump(app, 0.8)
                label = tabs_inner.tabText(inner_index).replace(" ", "")
                save(f"{prefix}_{inner_index + 1}{label}")

        for index in range(window.tabs.count()):
            window.tabs.setCurrentIndex(index)
            # 切页后要等布局稳定再抓，否则拿到的是上一页的列宽/滚动条状态
            pump(app, 1.1)
            # 页签名形如「① 连接与示教」，去掉开头两个字符（序号 + 空格）
            suffix = window.tabs.tabText(index)[2:].strip()
            capture(window.tabs.widget(index).widget(), f"tab{index + 1}_{suffix}")

        window.close()
        app.quit()

    QTimer.singleShot(700, shoot)
    return event_loop()


if __name__ == "__main__":
    sys.exit(main())
