# -*- coding: utf-8 -*-
"""圆点 + 文字的状态指示器（沿用 ``../realmanTest`` 版本）。"""

from __future__ import annotations

from typing import Optional, Union

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QHBoxLayout, QLabel, QWidget

from ui.style import COLOR_ERR, COLOR_IDLE, COLOR_OK, COLOR_TEXT, COLOR_WARN


class StatusLed(QWidget):
    """一个小圆点加一段文字的指示灯。

    用法::

        led = StatusLed("未连接")
        led.set_state(None)          # 未知 / 未就绪 -> 灰
        led.set_state(True)          # 正常        -> 绿
        led.set_state(False)         # 异常        -> 红
        led.set_state("warn")        # 待实测 / 警告 -> 黄
        led.set_state(True, "已连接 <控制器IP>:<端口>")      # 地址默认值见 config.py

    纯展示控件，不含任何业务逻辑。
    """

    _COLOR_MAP = {
        None: COLOR_IDLE,
        True: COLOR_OK,
        False: COLOR_ERR,
        "warn": COLOR_WARN,
    }

    def __init__(self, text: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        self._dot = QLabel(self)
        self._dot.setFixedSize(11, 11)

        self._text = QLabel(text, self)
        self._text.setTextInteractionFlags(Qt.TextSelectableByMouse)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self._dot)
        layout.addWidget(self._text)
        layout.addStretch(1)

        self.set_state(None, text)

    # ------------------------------------------------------------------
    def set_state(self, state: Union[bool, str, None], text: Optional[str] = None) -> None:
        """更新指示灯。

        :param state: ``True`` 正常(绿) / ``False`` 异常(红) /
                      ``"warn"`` 警告(黄) / ``None`` 未知(灰)
        :param text: 为 ``None`` 时保留原文字
        """
        color = self._COLOR_MAP.get(state, COLOR_IDLE)
        self._dot.setStyleSheet(f"background-color: {color}; border-radius: 5px;")
        if text is not None:
            self._text.setText(text)
            self._text.setStyleSheet(f"color: {COLOR_TEXT};")
