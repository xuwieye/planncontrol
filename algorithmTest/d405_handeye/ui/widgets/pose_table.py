# -*- coding: utf-8 -*-
"""位姿相关的两个展示控件：

* :class:`PoseReadout` —— 6 个等宽大字读数（X/Y/Z mm + RX/RY/RZ °），
  连接页显示实时位姿、验证页显示手眼结果摘要都用它。
* :class:`PoseTable` —— 可配置列的位姿表格（采集页样本列表、验证页记录、求解页结果表）。

两者都是纯展示：数据由外部塞入，控件本身不认识「机械臂」「标定」这些概念。
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QGridLayout,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ui.style import COLOR_ERR, COLOR_IDLE, COLOR_OK, COLOR_SUBTLE, COLOR_WARN

#: 状态文字 -> 颜色（表格里 ✔ ✖ ↻ 这类前缀直接由这里着色）
_STATUS_COLORS = {
    "✔": COLOR_OK,
    "✓": COLOR_OK,
    "✖": COLOR_ERR,
    "✕": COLOR_ERR,
    "↻": COLOR_WARN,
    "⚠": COLOR_WARN,
    "…": COLOR_SUBTLE,
    "○": COLOR_IDLE,
}


class PoseReadout(QWidget):
    """一组「名称 + 等宽大字读数」的网格。

    默认是位姿的六个数（X/Y/Z mm + RX/RY/RZ °）；传 ``names`` 可以换成别的，
    比如连接页的七个关节角。

    :param columns: 每行几个量，默认 3（两行刚好放下 6 个）
    :param big: 大字模式（连接页实时位姿、验证页误差用大字）
    :param names: ``[(名称, 单位), …]``，单位为 ``""`` 时标题只显示名称
    """

    #: 默认轴名 -> 单位
    NAMES = (
        ("X", "mm"), ("Y", "mm"), ("Z", "mm"),
        ("RX", "°"), ("RY", "°"), ("RZ", "°"),
    )

    def __init__(
        self,
        columns: int = 3,
        big: bool = False,
        names: Optional[Sequence[Tuple[str, str]]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)

        self._names = tuple(names) if names else self.NAMES
        self._value_labels: list[QLabel] = []

        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(4)

        for index, (name, unit) in enumerate(self._names):
            row, col = divmod(index, columns)
            cell = QWidget(self)
            cell_layout = QVBoxLayout(cell)
            cell_layout.setContentsMargins(0, 0, 0, 0)
            cell_layout.setSpacing(0)

            caption = QLabel(f"{name}  ({unit})" if unit else name, cell)
            caption.setObjectName("lbl_hint")

            value = QLabel("—", cell)
            value.setObjectName("lbl_big" if big else "lbl_mono")
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)

            cell_layout.addWidget(caption)
            cell_layout.addWidget(value)

            grid.addWidget(cell, row, col)
            self._value_labels.append(value)

        if big:
            grid.setHorizontalSpacing(26)

    # ------------------------------------------------------------------
    def set_pose(self, values: Optional[Sequence[float]], decimals: int = 2) -> None:
        """塞入 ``[x, y, z, rx, ry, rz]``（mm/°）；``None`` 表示无数据。"""
        if values is None:
            for label in self._value_labels:
                label.setText("—")
            return

        for label, value in zip(self._value_labels, values):
            label.setText(f"{value:+.{decimals}f}" if value is not None else "—")

    def set_delta_colors(self, deltas: Optional[Sequence[float]],
                         warn: float = 3.0, bad: float = 10.0) -> None:
        """按偏差大小给读数着色（验证页用）。"""
        if deltas is None:
            return
        for label, delta in zip(self._value_labels, deltas):
            magnitude = abs(delta)
            color = COLOR_OK if magnitude <= warn else (
                COLOR_WARN if magnitude <= bad else COLOR_ERR)
            label.setStyleSheet(f"color: {color};")

    def clear_colors(self) -> None:
        for label in self._value_labels:
            label.setStyleSheet("")


class PoseTable(QWidget):
    """可配置列的位姿表格。

    用法::

        table = PoseTable([("序号", 48), ("状态", 56), ("X (mm)", 74)])
        table.set_rows([["1", "✔", "312.4"], ...])
        table.row_selected.connect(...)      # 选中某行
        table.checked_changed.connect(...)   # 勾选变化（需 ``checkable_first=True``）

    * 列宽：给 0 表示 ``Stretch``（剩余宽度平均分）
    * 单元格里出现 ``✔ ✖ ↻`` 等符号时自动着色
    * ``checkable_first=True`` 时首列是复选框（行数据首项留空字符串）；本类不解释□的含意，
      由调用方（如④页的「参与拼接」）决定，并提供 ``set_row_checkable / set_checked_rows`` 等接口
    """

    #: 选中某一行（行号，-1 表示没有选中）
    row_selected = pyqtSignal(int)

    #: 勾选状态变了（``checkable_first=True`` 时才有信号；程序化设置也会发）
    checked_changed = pyqtSignal()

    def __init__(
        self,
        columns: Sequence[Tuple[str, int]],
        first_align: int = Qt.AlignCenter,
        text_columns: bool = False,
        checkable_first: bool = False,
        auto_height: bool = False,
        row_height: int = 26,
        header_height: int = 27,
        parent: Optional[QWidget] = None,
    ) -> None:
        """
        :param first_align: 第一列的对齐方式（键值表可传 ``AlignLeft``）
        :param text_columns: ``True`` 时所有列左对齐（文字型表格，如变体定义表）
        :param checkable_first: 第一列放复选框而不是文字（行数据的第一项留空字符串）
        :param auto_height: 行数变化时把表格高度调到「刚好放得下」——
            小表格（对比表、统计表）一律用它，避免固定高度把最后一行切一半
        :param row_height: 行高。Qt 默认会按字体算出 ~45px，对读数表太宽松，统一压到 26
        :param header_height: 表头高度
        """
        super().__init__(parent)

        self._first_align = first_align
        self._text_columns = text_columns
        self._checkable_first = checkable_first
        self._auto_height = auto_height
        self.table = QTableWidget(0, len(columns), self)
        self.table.verticalHeader().setDefaultSectionSize(row_height)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.table.horizontalHeader().setFixedHeight(header_height)
        self.table.setHorizontalHeaderLabels([name for name, _ in columns])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)

        header = self.table.horizontalHeader()
        header.setHighlightSections(False)
        for index, (_, width) in enumerate(columns):
            if width <= 0:
                header.setSectionResizeMode(index, QHeaderView.Stretch)
            else:
                header.setSectionResizeMode(index, QHeaderView.Fixed)
                self.table.setColumnWidth(index, width)
        header.setStretchLastSection(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.table)

        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        if self._checkable_first:
            # 只有勾选型表格才接 itemChanged（其它表格逐点刷新文字很频繁，不接）
            self.table.itemChanged.connect(self._on_item_changed)

    # ============================================================ 数据
    def set_rows(self, rows: Sequence[Sequence[str]]) -> None:
        """整体替换所有行。"""
        self.table.setRowCount(0)
        for row in rows:
            self.append_row(row)
        self._apply_height()

    def append_row(self, values: Sequence[str]) -> int:
        """追加一行，返回行号。"""
        row = self.table.rowCount()
        self.table.insertRow(row)
        for col, text in enumerate(values):
            if col >= self.table.columnCount():
                break
            text = "" if text is None else str(text)
            item = QTableWidgetItem(text)

            if col == 0 and self._checkable_first:
                item.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled
                              | Qt.ItemIsSelectable)
                item.setCheckState(Qt.Checked)
                item.setTextAlignment(Qt.AlignCenter)
            else:
                color = self._status_color(text)
                if color is not None:
                    item.setForeground(QColor(color))
                if text.startswith(("✔", "✖", "↻", "⚠", "…", "○")):
                    item.setTextAlignment(Qt.AlignCenter)
                elif col == 0:
                    item.setTextAlignment(self._first_align)
                elif self._text_columns:
                    item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                else:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.table.setItem(row, col, item)
        self._apply_height()
        return row

    def checked_rows(self) -> Sequence[int]:
        """勾选了首列的复选框的行号（``checkable_first=True`` 时才有意义）。"""
        checked = []
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and item.checkState() == Qt.Checked:
                checked.append(row)
        return checked

    def checkable_rows(self) -> Sequence[int]:
        """**能勾**的行号（被 ``set_row_checkable(row, False)`` 锁住的行不在这里）。"""
        return [row for row in range(self.table.rowCount()) if self._is_checkable(row)]

    # ============================================================ 勾选（首列复选框）
    def set_row_checkable(self, row: int, allowed: bool) -> None:
        """本行能不能勾（``checkable_first=True`` 时才有意义）。

        「拼不了的样本」（无位姿 / 缺点云）用 ``False``：复选框还在、只是点不动，
        并同时去勾 —— 比直接藏一行好，用户能看到它为什么没进结果。
        """
        item = self._check_item(row)
        if item is None:
            return
        flags = Qt.ItemIsSelectable | Qt.ItemIsEnabled
        if allowed:
            flags |= Qt.ItemIsUserCheckable
        else:
            item.setCheckState(Qt.Unchecked)
        item.setFlags(flags)

    def set_row_checked(self, row: int, checked: bool) -> None:
        """程序化勾/去勾某行（会触发 ``checked_changed``）。"""
        item = self._check_item(row)
        if item is not None:
            item.setCheckState(Qt.Checked if checked else Qt.Unchecked)

    def set_all_checked(self, checked: bool) -> None:
        """全选 / 全不选（只动可勾的行，一次性发一个信号）。"""
        self.set_checked_rows(range(self.table.rowCount()) if checked else [])

    def invert_checked(self) -> None:
        """反选（可勾的行里，勾上的去勾、没勾的勾上；不可勾的保持不变）。"""
        flip = [row for row in range(self.table.rowCount())
                if self._is_checkable(row) and not self._is_checked(row)]
        self.set_checked_rows(flip)

    def set_checked_rows(self, rows: Sequence[int]) -> None:
        """把勾选状态一次设成「只勾 these rows」（不可勾的行跳过；批量，只发一个信号）。"""
        wanted = {int(row) for row in rows}
        blocked = self.table.blockSignals(True)
        try:
            for row in range(self.table.rowCount()):
                if self._is_checkable(row):
                    self.set_row_checked(row, row in wanted)
        finally:
            self.table.blockSignals(blocked)
        self.checked_changed.emit()

    def update_row(self, row: int, values: Sequence[str]) -> None:
        """就地更新某一行（采集过程中逐点刷新用）。"""
        if not 0 <= row < self.table.rowCount():
            return
        for col, text in enumerate(values):
            if col >= self.table.columnCount():
                break
            item = self.table.item(row, col)
            if item is None:
                item = QTableWidgetItem("")
                self.table.setItem(row, col, item)
            text = "" if text is None else str(text)
            item.setText(text)
            color = self._status_color(text)
            if color is not None:
                item.setForeground(QColor(color))

    def clear_rows(self) -> None:
        self.table.setRowCount(0)
        self._apply_height()

    def _apply_height(self) -> None:
        """把表格高度调到「表头 + 全部行」刚好放下（``auto_height=True`` 时生效）。"""
        if not self._auto_height:
            return

        header = self.table.horizontalHeader()
        header_h = max(header.height(), header.sizeHint().height(), 24)
        row_h = max(self.table.verticalHeader().defaultSectionSize(), 22)
        # 2×frameWidth 是边框，+4 是留一点余量，免得最后一行贴着下边框
        height = header_h + row_h * max(self.table.rowCount(), 1) \
            + 2 * self.table.frameWidth() + 4
        self.table.setFixedHeight(height)

    def row_count(self) -> int:
        return self.table.rowCount()

    def select_row(self, row: int) -> None:
        if 0 <= row < self.table.rowCount():
            self.table.selectRow(row)

    def scroll_to_bottom(self) -> None:
        """滚到最后一行（逐点追加时用）。

        .. note::
           ``PoseTable`` 是**包着** QTableWidget 的 QWidget，不是它的子类 ——
           调用要落在 ``self.table`` 上。直接写 ``PoseTable.scrollToBottom()``
           会 AttributeError（真机上就是这么崩的）。
        """
        self.table.scrollToBottom()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt 命名约定
        super().showEvent(event)
        # 表头实际高度要等控件显示后才准，这里再算一次，避免高度偏一截
        self._apply_height()

    def current_row(self) -> int:
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else -1

    # ============================================================ 内部
    def _check_item(self, row: int):
        """首列单元格（行号越界返回 ``None``）。"""
        if not 0 <= row < self.table.rowCount():
            return None
        return self.table.item(row, 0)

    def _is_checkable(self, row: int) -> bool:
        item = self._check_item(row)
        return item is not None and bool(item.flags() & Qt.ItemIsUserCheckable)

    def _is_checked(self, row: int) -> bool:
        item = self._check_item(row)
        return item is not None and item.checkState() == Qt.Checked

    @staticmethod
    def _status_color(text: str) -> Optional[str]:
        for symbol, color in _STATUS_COLORS.items():
            if symbol in text:
                return color
        return None

    def _on_selection_changed(self) -> None:
        self.row_selected.emit(self.current_row())

    def _on_item_changed(self, item) -> None:
        """首列复选框变了 —— 发一个概括信号（文字更新也会触发，重算一下勾选集没坏处）。"""
        if item is not None and item.column() == 0:
            self.checked_changed.emit()
