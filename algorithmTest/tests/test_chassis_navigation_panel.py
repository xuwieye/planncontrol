"""D405 navigation entry opens only the existing browser console on request."""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage"))

from PyQt5.QtCore import QSettings
from PyQt5.QtWidgets import QApplication

import config
from ui.panels.chassis_navigation_panel import ADDRESS_SETTING, _console_address
from ui.panels.connection_panel import ConnectionPanel


class ChassisNavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.profile = TemporaryDirectory()
        self.addCleanup(self.profile.cleanup)
        settings_path = str(Path(self.profile.name) / "d405.ini")
        settings = patch("ui.panels.chassis_navigation_panel.QSettings",
                         side_effect=lambda *_: QSettings(settings_path, QSettings.IniFormat))
        self.addCleanup(settings.stop)
        settings.start()
        browser = patch("ui.panels.chassis_navigation_panel.QDesktopServices.openUrl", return_value=True)
        self.addCleanup(browser.stop)
        self.browser = browser.start()
        network = patch("socket.socket.connect", side_effect=AssertionError("must not connect"))
        self.addCleanup(network.stop)
        network.start()
        self.connection = ConnectionPanel()
        self.addCleanup(self.connection.close)
        self.panel = self.connection.chassis_navigation
        self.commands = []
        self.connection.action_requested.connect(lambda *args: self.commands.append(args))

    def test_no_startup_launch_and_only_console_address_is_persisted(self):
        self.browser.assert_not_called()
        self.assertEqual(self.panel.address.text(), config.CHASSIS_CONSOLE_URL)
        address = "http://127.0.0.1:8766/"
        self.panel.address.setText(address + "?token=test-secret")
        self.panel.open_button.click()
        self.browser.assert_called_once()
        self.assertEqual(self.browser.call_args.args[0].toString(), address + "?token=test-secret")
        self.assertEqual(self.panel.settings.value(ADDRESS_SETTING), address)
        self.assertEqual(self.panel.address.text(), address)
        self.assertNotIn("test-secret", self.panel.status.text())
        reopened = ConnectionPanel()
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.chassis_navigation.address.text(), address)
        self.assertEqual(self.commands, [])

    def test_copy_manually_if_desktop_cannot_open_a_browser(self):
        self.browser.return_value = False
        address = "https://navigation.example/?token=one-use"
        self.panel.address.setText(address)
        self.panel.open_button.click()
        self.assertEqual(self.panel.address.text(), address)
        self.panel.copy_button.click()
        self.assertEqual(self.app.clipboard().text(), address)
        self.assertEqual(self.panel.settings.value(ADDRESS_SETTING), "https://navigation.example/")
        self.browser.assert_called_once()
        self.assertEqual(self.commands, [])

    def test_only_http_console_homepage_or_token_link_is_accepted(self):
        for value in ("", "file:///tmp/console", "javascript:alert(1)", "http://",
                      "http://localhost:65536/", "http://local@example.com/", "http://@localhost/",
                      "http://localhost/api/base/route", "http://localhost/#page",
                      "http://localhost/?token=", "http://localhost/?token=1&token=2",
                      "http://localhost/?other=1"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    _console_address(value)
        self.panel.address.setText("http://localhost/api/base/navigate")
        self.panel.open_button.click()
        self.browser.assert_not_called()
        self.assertFalse(self.panel.settings.contains(ADDRESS_SETTING))


if __name__ == "__main__":
    unittest.main(verbosity=2)
