"""Explicit browser entry to the existing CleanBot chassis console."""

from PyQt5.QtCore import QSettings, Qt, QUrl, QUrlQuery
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import QApplication, QLineEdit, QPushButton

import config
from ui.widgets.section import Section, hint_label


ADDRESS_SETTING = "chassis_console/address"


def _console_address(text):
    url = QUrl(text.strip(), QUrl.StrictMode)
    if (not url.isValid() or url.scheme() not in ("http", "https") or not url.host()
            or "@" in url.authority(QUrl.FullyEncoded) or url.hasFragment() or url.path() not in ("", "/")):
        raise ValueError("请输入控制台首页的 http:// 或 https:// 完整地址。")
    query = QUrlQuery(url).queryItems()
    if query and (len(query) != 1 or query[0][0] != "token" or not query[0][1]):
        raise ValueError("请使用启动输出的完整地址，或只填写控制台地址。")
    url.setPath("/")
    return url


class ChassisNavigationPanel(Section):
    """Delegate navigation and authorization to its existing browser console."""

    def __init__(self, parent=None):
        super().__init__("底盘导航", parent=parent)
        self.settings = QSettings("d405_handeye", "d405_handeye")
        try:
            saved = _console_address(self.settings.value(ADDRESS_SETTING, config.CHASSIS_CONSOLE_URL, type=str))
            saved.setQuery(None)
        except ValueError:
            saved = _console_address(config.CHASSIS_CONSOLE_URL)

        self.address = QLineEdit(saved.toString(), self)
        self.address.setToolTip("控制台重启后，可粘贴启动输出中带 token 的完整地址。仅记忆地址。")
        self.add_row("控制台地址", self.address)
        self.open_button = QPushButton("打开导航控制台", self)
        self.copy_button = QPushButton("复制地址", self)
        self.add_row_widgets("浏览器", self.open_button, self.copy_button)
        self.status = hint_label("连接、地图和路线在原控制台中操作。服务应已启动。")
        self.status.setTextFormat(Qt.PlainText)
        self.body.addWidget(self.status)
        self.open_button.clicked.connect(self.open_console)
        self.copy_button.clicked.connect(self.copy_address)

    def _read_address(self):
        url = _console_address(self.address.text())
        saved = QUrl(url)
        saved.setQuery(None)
        self.settings.setValue(ADDRESS_SETTING, saved.toString())
        self.address.setText(saved.toString())
        return url

    def open_console(self):
        try:
            url = self._read_address()
        except ValueError as error:
            self.status.setText(str(error))
            return
        if QDesktopServices.openUrl(url):
            self.status.setText("已请求打开浏览器。若控制台提示未授权，请使用本次启动的完整地址。")
        else:
            # Keep the one-time URL available for the explicit copy action.
            self.address.setText(url.toString())
            self.status.setText("此会话无法打开浏览器。请复制地址，到能访问控制台的浏览器打开。")

    def copy_address(self):
        try:
            url = self._read_address()
        except ValueError as error:
            self.status.setText(str(error))
            return
        QApplication.clipboard().setText(url.toString())
        self.status.setText("地址已复制。若使用 SSH 端口转发，请核对浏览器侧端口。")
