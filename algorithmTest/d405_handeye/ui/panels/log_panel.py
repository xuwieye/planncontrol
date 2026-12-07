# -*- coding: utf-8 -*-
"""日志面板：时间 / 级别 / 内容，支持级别过滤、清空、保存。

``append_log()`` 是纯界面行为（写表格 + 着色），可以直接复用；
接线时把所有 SDK 调用的返回码都送给它，非 0 用 ERROR 级别。
"""

from __future__ import annotations

import datetime as _dt
from typing import Optional

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QMessageBox,
    QPushButton,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ui.style import COLOR_ERR, COLOR_SUBTLE, COLOR_WARN

#: 表格最多保留的行数，超出的从最旧开始删，避免长时间运行后内存膨胀
_MAX_ROWS = 2000

#: 换行单元格额外补的垂直余量（像素）
_ROW_PADDING = 4


class _LogItemDelegate(QStyledItemDelegate):
    """给换行后的日志多留一点垂直余量。"""

    def sizeHint(self, option, index):  # noqa: N802 - Qt 命名约定
        size = super().sizeHint(option, index)
        size.setHeight(size.height() + _ROW_PADDING)
        return size


class LogPanel(QWidget):
    """运行日志面板（纯界面）。"""

    LEVELS = ("DEBUG", "INFO", "WARN", "ERROR")

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        # ---------------------------------------------------------- 工具栏
        self.combo_level = QComboBox(self)
        self.combo_level.addItem("全部级别", None)
        for level in self.LEVELS:
            self.combo_level.addItem(level, level)
        self.combo_level.setFixedWidth(96)
        self.combo_level.setToolTip("按级别过滤日志")

        # 日志栏可能被拖成窄条，所以控件上的文字一律从简，完整含义放 tooltip
        self.chk_autoscroll = QCheckBox("滚动", self)
        self.chk_autoscroll.setChecked(True)
        self.chk_autoscroll.setToolTip("自动滚动到最新一条")

        self.btn_clear = QPushButton("清空", self)
        self.btn_clear.setToolTip("清空所有日志")

        self.btn_save = QPushButton("保存", self)
        self.btn_save.setToolTip("把当前日志保存为文本文件")

        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)
        toolbar.addWidget(self.combo_level)
        toolbar.addWidget(self.chk_autoscroll)
        toolbar.addStretch(1)
        toolbar.addWidget(self.btn_clear)
        toolbar.addWidget(self.btn_save)

        # ------------------------------------------------------------ 表格
        self.table = QTableWidget(0, 3, self)
        self.table.setHorizontalHeaderLabels(["时间", "级别", "内容"])
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        # 日志不能吞字符，宁可换行到下一行
        self.table.setTextElideMode(Qt.ElideNone)
        self.table.setItemDelegate(_LogItemDelegate(self.table))
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(True)

        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Fixed)
        header.setSectionResizeMode(1, QHeaderView.Fixed)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.setColumnWidth(0, 62)
        self.table.setColumnWidth(1, 58)

        # ------------------------------------------------------------ 组装
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addLayout(toolbar)
        layout.addWidget(self.table, 1)

        # -------------------------------------------------------- 内部联动
        self.combo_level.currentIndexChanged.connect(self._apply_filter)
        self.btn_clear.clicked.connect(self.clear_log)
        self.btn_save.clicked.connect(self.save_log)

    # ============================================================ 公开接口
    def append_log(self, level: str, message: str) -> None:
        """追加一条日志。

        :param level: ``DEBUG`` / ``INFO`` / ``WARN`` / ``ERROR``
        :param message: 正文
        """
        level = level.upper()

        row = self.table.rowCount()
        self.table.insertRow(row)

        timestamp = _dt.datetime.now().strftime("%H:%M:%S")
        color = {"ERROR": COLOR_ERR, "WARN": COLOR_WARN}.get(level, COLOR_SUBTLE)

        for col, text in enumerate((timestamp, level, message)):
            item = QTableWidgetItem(text)
            item.setToolTip(message)
            item.setForeground(Qt.gray if col != 1 else Qt.darkGray)
            self.table.setItem(row, col, item)

        # 时间列淡灰、级别列带语义色，便于扫读
        self.table.item(row, 0).setForeground(Qt.gray)
        self.table.item(row, 1).setForeground(Qt.red if level == "ERROR"
                                               else Qt.darkYellow if level == "WARN"
                                               else Qt.darkGray)
        if level == "ERROR":
            self.table.item(row, 2).setForeground(Qt.darkRed)

        while self.table.rowCount() > _MAX_ROWS:
            self.table.removeRow(0)

        self._apply_row_visibility(row)

        if self.chk_autoscroll.isChecked():
            self.table.scrollToBottom()

        _ = color  # 语义色常量保留引用，方便后续换 SVG 圆点

    def clear_log(self) -> None:
        self.table.setRowCount(0)

    def save_log(self) -> None:
        """把当前显示的日志导出为文本文件。"""
        default_name = _dt.datetime.now().strftime("d405_handeye_log_%Y%m%d_%H%M%S.txt")
        path, _ = QFileDialog.getSaveFileName(
            self, "保存日志", default_name, "文本文件 (*.txt);;所有文件 (*)"
        )
        if not path:
            return

        try:
            with open(path, "w", encoding="utf-8") as handle:
                for row in range(self.table.rowCount()):
                    cells = [self.table.item(row, col).text() for col in range(3)]
                    handle.write("\t".join(cells) + "\n")
        except OSError as exc:
            QMessageBox.warning(self, "保存失败", f"写入文件时出错：\n{exc}")
            return

        self.append_log("INFO", f"日志已保存到 {path}")

    # ============================================================ 内部
    def _current_filter(self) -> Optional[str]:
        return self.combo_level.currentData()

    def _apply_filter(self) -> None:
        for row in range(self.table.rowCount()):
            self._apply_row_visibility(row)

    def _apply_row_visibility(self, row: int) -> None:
        level_filter = self._current_filter()
        if level_filter is None:
            self.table.setRowHidden(row, False)
            return

        item = self.table.item(row, 1)
        level = item.text() if item is not None else ""
        self.table.setRowHidden(row, level != level_filter)
