"""⑨ 串联④采图、⑤配准、⑥逆解审核和⑧ CANFD 执行。"""

from __future__ import annotations

import json
from pathlib import Path

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import config
from trajectory_editor.core import atomic_write


PATH_FIELDS = (
    ("positions_file", "④ 采图点位"),
    ("merged_cloud", "④ 拼接点云"),
    ("handeye_result", "Gemini 336L 手眼标定"),
    ("reference_mesh", "⑤ 基准 Mesh"),
    ("manual_alignment", "⑤ 手动配准初值"),
    ("registration_file", "⑤ 配准结果文件"),
    ("registration_output", "⑤ 配准输出目录"),
    ("first_ik_report", "⑥ 首轮 IK 报告"),
    ("trajectory_geometry", "⑥ 法兰几何轨迹（可空）"),
    ("restriction_points", "⑥ 环境限制点"),
    ("model_root", "机器人模型目录"),
    ("ik_output", "⑥ IK 输出目录"),
    ("program", "⑧ 待执行程序"),
    ("output_root", "流程输出目录"),
)


class WorkflowPanel(QWidget):
    run_requested = pyqtSignal(str, dict)
    sync_requested = pyqtSignal()
    capture_stop_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.values = {}
        self._busy = False
        self._capture_active = False
        default_config = Path(config.ROOT_DIR) / "workflow_config.json"

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        intro = QLabel(
            "按④采图拼接、⑤ Mesh 配准、⑥逆解和完整路径审核、⑧ CANFD 执行的顺序运行。"
            "配置路径可直接在本页检查和修改。"
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        file_group = QGroupBox("流程配置文件")
        file_layout = QGridLayout(file_group)
        self.config_path = QLineEdit(str(default_config))
        self.config_path.setMinimumWidth(420)
        self.browse_config = QPushButton("选择…")
        self.load_button = QPushButton("读取")
        self.save_button = QPushButton("保存")
        file_layout.addWidget(QLabel("配置文件"), 0, 0)
        file_layout.addWidget(self.config_path, 0, 1)
        file_layout.addWidget(self.browse_config, 0, 2)
        file_layout.addWidget(self.load_button, 0, 3)
        file_layout.addWidget(self.save_button, 0, 4)
        layout.addWidget(file_group)

        paths_group = QGroupBox("输入文件与目录")
        paths_layout = QGridLayout(paths_group)
        self.path_edits = {}
        for row, (key, label) in enumerate(PATH_FIELDS):
            edit = QLineEdit()
            edit.setMinimumWidth(420)
            browse = QPushButton("浏览…")
            paths_layout.addWidget(QLabel(label), row, 0)
            paths_layout.addWidget(edit, row, 1)
            paths_layout.addWidget(browse, row, 2)
            browse.clicked.connect(lambda _checked=False, item=key: self._browse_path(item))
            self.path_edits[key] = edit
        self.sync_button = QPushButton("从④⑤⑧页面读取当前选择")
        paths_layout.addWidget(self.sync_button, len(PATH_FIELDS), 1, 1, 2)
        layout.addWidget(paths_group)

        motion_group = QGroupBox("控制器与执行参数")
        motion_layout = QGridLayout(motion_group)
        self.robot_ip = QLineEdit()
        self.robot_port = QSpinBox()
        self.robot_port.setRange(1, 65535)
        self.speed_percent = QSpinBox()
        self.speed_percent.setRange(1, 100)
        self.frequency_hz = QComboBox()
        for frequency in (10, 50, 200):
            self.frequency_hz.addItem(f"{frequency} Hz", frequency)
        for column, (label, control) in enumerate((
            ("机械臂 IP", self.robot_ip), ("端口", self.robot_port),
            ("轨迹速度 %", self.speed_percent), ("CANFD Hz", self.frequency_hz),
        )):
            motion_layout.addWidget(QLabel(label), 0, column * 2)
            motion_layout.addWidget(control, 0, column * 2 + 1)
        layout.addWidget(motion_group)

        controls = QHBoxLayout()
        self.capture_button = QPushButton("单独执行④")
        self.register_button = QPushButton("单独执行⑤")
        self.solve_button = QPushButton("单独执行⑥")
        self.execute_button = QPushButton("单独执行⑧")
        self.run_button = QPushButton("执行全部 ④→⑤→⑥→⑧")
        self.run_button.setObjectName("btn_primary")
        self.stop_capture_button = QPushButton("停止当前采图")
        self.stop_capture_button.setEnabled(False)
        self.status = QLabel("未运行")
        self.status.setWordWrap(True)
        for button in (self.capture_button, self.register_button, self.solve_button,
                       self.execute_button):
            controls.addWidget(button)
        controls.addWidget(self.run_button)
        controls.addWidget(self.stop_capture_button)
        controls.addWidget(self.status, 1)
        layout.addLayout(controls)

        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setMaximumBlockCount(1500)
        layout.addWidget(self.output, 1)

        self.browse_config.clicked.connect(self._browse_config)
        self.load_button.clicked.connect(self.load_config)
        self.save_button.clicked.connect(self.save_config)
        self.sync_button.clicked.connect(self.sync_requested.emit)
        self.capture_button.clicked.connect(lambda: self.request_run("capture-stitch"))
        self.register_button.clicked.connect(lambda: self.request_run("register"))
        self.solve_button.clicked.connect(lambda: self.request_run("solve"))
        self.execute_button.clicked.connect(lambda: self.request_run("execute"))
        self.run_button.clicked.connect(lambda: self.request_run("all"))
        self.stop_capture_button.clicked.connect(self.capture_stop_requested.emit)
        self.load_config()

    def load_config(self):
        path = Path(self.config_path.text().strip()).expanduser()
        source_path = path
        if not source_path.is_file() and path.name == "workflow_config.json":
            template_path = path.with_name("workflow_config.example.json")
            if template_path.is_file():
                source_path = template_path
        try:
            values = json.loads(source_path.read_text(encoding="utf-8-sig"))
            if not isinstance(values, dict):
                raise ValueError("配置文件根节点必须是 JSON 对象")
        except (OSError, ValueError) as error:
            self.status.setText(f"配置读取失败：{error}")
            return
        self.values = values
        for key, edit in self.path_edits.items():
            edit.setText(str(values.get(key, "")))
        self.robot_ip.setText(str(values.get("robot_ip", "192.168.200.1")))
        self.robot_port.setValue(int(values.get("robot_port", 8080)))
        self.speed_percent.setValue(int(values.get("speed_percent", 5)))
        frequency_index = self.frequency_hz.findData(int(values.get("frequency_hz", 200)))
        self.frequency_hz.setCurrentIndex(max(0, frequency_index))
        if source_path == path:
            self.status.setText(f"已读取配置：{path}")
        else:
            self.status.setText(f"已从模板读取：{source_path.name}，保存时创建 workflow_config.json")

    def save_config(self):
        values = dict(self.values)
        for key, edit in self.path_edits.items():
            values[key] = edit.text().strip()
        values["robot_ip"] = self.robot_ip.text().strip()
        values["robot_port"] = self.robot_port.value()
        values["speed_percent"] = self.speed_percent.value()
        values["frequency_hz"] = int(self.frequency_hz.currentData())
        path = Path(self.config_path.text().strip()).expanduser()
        try:
            atomic_write(path, json.dumps(values, ensure_ascii=False, indent=2) + "\n")
        except (OSError, ValueError) as error:
            self.status.setText(f"配置保存失败：{error}")
            return False
        self.values = values
        self.status.setText(f"配置已保存：{path}")
        return True

    def set_paths_from_pages(self, values):
        for key, value in values.items():
            if key in self.path_edits and value:
                self.path_edits[key].setText(str(value))

    def set_values_from_pages(self, values):
        self.values.update(values)
        self.set_paths_from_pages(values)
        for key, edit in self.path_edits.items():
            if key in values:
                self.values[key] = edit.text().strip()
        if "robot_ip" in values:
            self.robot_ip.setText(str(values["robot_ip"]))
            self.robot_port.setValue(int(values.get("robot_port", self.robot_port.value())))
        if "speed_percent" in values:
            self.speed_percent.setValue(int(values["speed_percent"]))
        if "frequency_hz" in values:
            index = self.frequency_hz.findData(int(values["frequency_hz"]))
            if index >= 0:
                self.frequency_hz.setCurrentIndex(index)
        if "robot_ip" in values:
            self.status.setText(f"已读取当前页面配置，机械臂 {values['robot_ip']}:{values.get('robot_port', 8080)}")

    def request_run(self, stage="all"):
        if not self.save_config():
            return
        self.output.clear()
        self.run_requested.emit(str(stage), {
            "config_path": str(Path(self.config_path.text().strip()).expanduser().resolve()),
        })

    def _browse_config(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择流程配置", self.config_path.text(), "JSON (*.json)"
        )
        if path:
            self.config_path.setText(path)
            self.load_config()

    def _browse_path(self, key):
        current = self.path_edits[key].text().strip()
        if key in {"model_root", "registration_output", "ik_output", "output_root"}:
            path = QFileDialog.getExistingDirectory(self, "选择模型目录", current)
        else:
            path, _ = QFileDialog.getOpenFileName(
                self, "选择配置文件", current, "所有支持文件 (*.*)"
            )
        if path:
            self.path_edits[key].setText(path)

    def set_running(self, running):
        self._busy = bool(running)
        for control in (self.config_path, self.browse_config, self.load_button,
                        self.save_button, self.sync_button, self.capture_button,
                        self.register_button, self.solve_button, self.execute_button,
                        self.run_button,
                        self.robot_ip, self.robot_port, self.speed_percent, self.frequency_hz,
                        *self.path_edits.values()):
            control.setEnabled(not self._busy)
        self.stop_capture_button.setEnabled(self._busy and self._capture_active)

    def set_stage(self, text, capture=False):
        self._capture_active = bool(capture)
        self.status.setText(str(text))
        self.stop_capture_button.setEnabled(self._busy and self._capture_active)

    def append_output(self, text):
        if text:
            self.output.appendPlainText(str(text))

    def finished(self, result, stage="all"):
        self.set_running(False)
        labels = {"all": "④→⑤→⑥→⑧ 全流程完成",
                  "capture-stitch": "④采图拼接完成",
                  "register": "⑤配准完成",
                  "solve": "⑥逆解与路径审核完成",
                  "execute": "⑧ CANFD 执行完成"}
        self.set_stage(labels.get(str(stage), f"{stage} 完成"))
        self.append_output(json.dumps(result, ensure_ascii=False, indent=2))

    def failed(self, message):
        self.set_running(False)
        self._capture_active = False
        self.set_stage(f"流程停止：{message}")
        self.append_output(f"ERROR: {message}")
