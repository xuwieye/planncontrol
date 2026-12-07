"""Deterministic Qt destruction after an accepted close and worker shutdown."""
from PyQt5.QtCore import QEvent,QThread


def dispose_closed_window(app,window):
    # Do not delete live QThreads. closeEvent owns cancellation/stop/join.
    if window.isVisible():raise RuntimeError('窗口尚未关闭，不能销毁')
    running=[type(t).__name__ for t in window.findChildren(QThread) if t.isRunning()]
    if running:raise RuntimeError('窗口退出后仍有线程运行：'+str(running))
    window.deleteLater()
    app.sendPostedEvents(None,QEvent.DeferredDelete)
    app.processEvents()
