"""Wheel events scroll pages, never change an editor's value (even when focused)."""
from PyQt5.QtCore import QObject, QEvent
from PyQt5.QtWidgets import QApplication, QAbstractSpinBox, QComboBox, QLineEdit, QScrollArea, QSlider


class EditorWheelGuard(QObject):
    def eventFilter(self, target, event):
        if event.type() == QEvent.Wheel:
            widget = target
            while widget is not None and not isinstance(widget, (QAbstractSpinBox, QComboBox, QSlider)):
                if not isinstance(widget, QLineEdit):
                    break
                widget = widget.parentWidget()
            if isinstance(widget, (QAbstractSpinBox, QComboBox, QSlider)):
                parent = widget.parentWidget()
                while parent is not None and not isinstance(parent, QScrollArea):
                    parent = parent.parentWidget()
                if parent is not None:
                    QApplication.sendEvent(parent.viewport(), event)
                event.accept()
                return True
        return super().eventFilter(target, event)


def install_wheel_guard():
    app = QApplication.instance()
    if app is not None and not hasattr(app, '_cleanbot_wheel_guard'):
        app._cleanbot_wheel_guard = EditorWheelGuard(app)
        app.installEventFilter(app._cleanbot_wheel_guard)
