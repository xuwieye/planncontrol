# -*- coding: utf-8 -*-
"""配色常量与全局样式表（浅色主题，沿用 ``../realmanTest/ui/style.py`` 的语义色）。

语义色在 ``status_led`` / ``pose_readout`` / 各面板里复用，**不要**在面板里硬编码颜色值。

界面约定（评审时重点看这三条）：

* 绿色 = 正常 / 已完成；黄色 = 需要留意 / 待实测；红色 = 错误 / 危险动作
* 灰色 = 未就绪 / 未实现；凡是「实现属 P?」的提示一律灰色小字，不抢视觉
* 单位一律 **mm + °**（SDK 原生是 m + rad，转换属于实现层的事，界面只显示 mm/°）
"""

# ---------------------------------------------------------------- 语义色
COLOR_OK = "#2e9e4f"      # 正常 / 已连接 / 已使能
COLOR_WARN = "#e0a020"    # 警告 / 运动 / 待实测
COLOR_ERR = "#d63b3b"     # 错误 / 危险动作
COLOR_IDLE = "#9aa0a6"    # 未连接 / 未就绪
COLOR_TEXT = "#2d3440"
COLOR_SUBTLE = "#6b7280"  # 辅助说明文字
COLOR_ACCENT = "#2f6fdd"  # 主操作

#: 日志级别配色
LOG_COLORS = {
    "DEBUG": COLOR_SUBTLE,
    "INFO": COLOR_TEXT,
    "WARN": COLOR_WARN,
    "ERROR": COLOR_ERR,
}

#: 数值读数用的等宽字体（对齐后更容易扫读）
FONT_MONO = '"Consolas", "Cascadia Mono", "DejaVu Sans Mono", monospace'


STYLESHEET = """
QWidget {
    color: #2d3440;
    font-family: "Microsoft YaHei UI", "Segoe UI", "PingFang SC", "Noto Sans CJK SC", sans-serif;
    font-size: 12px;
}
QMainWindow, QDialog {
    background: #f5f6f8;
}

/* ------------------------------------------------------------ 标题 / 说明 */
QLabel#lbl_app_title {
    font-size: 15px;
    font-weight: bold;
}
QLabel#lbl_app_sub {
    color: #6b7280;
}
QLabel#lbl_hint {
    color: #6b7280;
}
QLabel#lbl_pending {
    color: #9aa0a6;
}
QLabel#lbl_step {
    font-size: 14px;
    font-weight: bold;
    color: #2f6fdd;
}
QLabel#lbl_big {
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: 18px;
    font-weight: bold;
}
QLabel#lbl_mono {
    font-family: "Consolas", "Cascadia Mono", monospace;
}
QLabel#lbl_error_ok   { color: #2e9e4f; font-weight: bold; }
QLabel#lbl_error_warn { color: #e0a020; font-weight: bold; }
QLabel#lbl_error_bad  { color: #d63b3b; font-weight: bold; }

/* 顶部「预览模式」横幅 */
QLabel#lbl_banner {
    background: #fff6dd;
    border: 1px solid #f0d9a0;
    border-radius: 4px;
    color: #8a6d1f;
    padding: 4px 10px;
}

/* ------------------------------------------------------------ 分组框 */
QGroupBox {
    border: 1px solid #d0d4da;
    border-radius: 6px;
    margin-top: 8px;
    padding: 20px 8px 8px 8px;
    font-weight: bold;
}
QGroupBox::title {
    subcontrol-origin: border;
    subcontrol-position: top left;
    left: 10px;
    top: 5px;
    padding: 0 4px;
    color: #4a5568;
}

/* ------------------------------------------------------------ 按钮 */
QPushButton {
    padding: 5px 12px;
    border: 1px solid #c4c9d0;
    border-radius: 4px;
    background: #f7f8fa;
}
QPushButton:hover   { background: #eef1f5; }
QPushButton:pressed { background: #e2e6ec; }
QPushButton:disabled {
    color: #9aa0a6;
    background: #f2f3f5;
    border-color: #e4e6ea;
}

/* 主操作按钮（开始采集 / 开始求解 / 开始验证） */
QPushButton#btn_primary {
    background: #2f6fdd;
    border: none;
    color: #ffffff;
    font-weight: bold;
    padding: 7px 16px;
}
QPushButton#btn_primary:hover   { background: #3d7ce8; }
QPushButton#btn_primary:pressed { background: #275cb8; }
QPushButton#btn_primary:disabled {
    background: #c3d3ee;
    color: #f2f6fd;
}

/* 危险操作按钮（下电 / 中止 / 切换工具系） */
QPushButton#btn_danger {
    background: #fdecec;
    border: 1px solid #e8b4b4;
    color: #a93232;
}
QPushButton#btn_danger:hover   { background: #fadede; }
QPushButton#btn_danger:pressed { background: #f6cfcf; }
QPushButton#btn_danger:disabled {
    background: #f4f4f5;
    border-color: #e4e6ea;
    color: #b0b4ba;
}

/* 急停：红底白字，字号加大 */
QPushButton#btn_emergency {
    background: #d63b3b;
    color: #ffffff;
    font-size: 15px;
    font-weight: bold;
    padding: 9px 28px;
    border: none;
    border-radius: 6px;
}
QPushButton#btn_emergency:hover   { background: #e04b4b; }
QPushButton#btn_emergency:pressed { background: #b32d2d; }

/* 急停解除：橙底白字 */
QPushButton#btn_release {
    background: #e0a020;
    color: #ffffff;
    font-weight: bold;
    padding: 9px 16px;
    border: none;
    border-radius: 6px;
}
QPushButton#btn_release:hover { background: #eab03a; }

/* 禁用态必须明显变灰，否则红/橙底会让按钮看起来仍可点 */
QPushButton#btn_emergency:disabled {
    background: #e2b6b6;
    color: #f6efef;
}
QPushButton#btn_release:disabled {
    background: #ecdcbc;
    color: #f7f3ea;
}

QToolButton {
    padding: 2px 8px;
    border: 1px solid #c4c9d0;
    border-radius: 4px;
    background: #f7f8fa;
    font-weight: bold;
}
QToolButton:hover { background: #eef1f5; }

/* ------------------------------------------------------------ 输入控件 */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {
    background: #ffffff;
    border: 1px solid #c4c9d0;
    border-radius: 4px;
    padding: 3px 6px;
}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled,
QComboBox:disabled, QPlainTextEdit:disabled {
    background: #f4f5f6;
    color: #9aa0a6;
}
QComboBox::drop-down { border: none; width: 16px; }

QSlider::groove:horizontal {
    height: 4px;
    background: #dfe2e7;
    border-radius: 2px;
}
QSlider::sub-page:horizontal { background: #9db9e8; border-radius: 2px; }
QSlider::handle:horizontal {
    width: 12px;
    margin: -5px 0;
    background: #2f6fdd;
    border-radius: 6px;
}

QProgressBar {
    border: 1px solid #c4c9d0;
    border-radius: 4px;
    background: #ffffff;
    height: 16px;
    text-align: center;
}
QProgressBar::chunk {
    background: #4a86e8;
    border-radius: 3px;
}

/* ------------------------------------------------------------ 表格 */
QTableWidget, QTableView {
    gridline-color: #e6e8eb;
    selection-background-color: #dce8f7;
    selection-color: #2d3440;
    border: 1px solid #d0d4da;
    border-radius: 4px;
}
QHeaderView::section {
    background: #f2f3f5;
    padding: 4px 6px;
    border: none;
    border-right: 1px solid #e0e2e6;
    border-bottom: 1px solid #e0e2e6;
}

/* ------------------------------------------------------------ 其它 */
QStatusBar { background: #f7f8fa; }
QStatusBar::item { border: none; }

QSplitter::handle { background: #e6e8eb; }

QDockWidget::title {
    background: #f2f3f5;
    padding: 5px 8px;
    border-bottom: 1px solid #e0e2e6;
    color: #4a5568;
    font-weight: bold;
}
QDockWidget::close-button,
QDockWidget::float-button {
    background: transparent;
    border: none;
}

QTabWidget::pane {
    border: 1px solid #d0d4da;
    border-radius: 6px;
    top: -1px;
}
QTabBar::tab {
    padding: 7px 18px;
    border: 1px solid #d0d4da;
    border-bottom: none;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    background: #eef0f3;
    margin-right: 2px;
}
QTabBar::tab:selected {
    background: #ffffff;
    font-weight: bold;
}
QTabBar::tab:hover:!selected { background: #f5f7fa; }

/* 占位框：图表 / 尚未实现的可视化区域 */
QFrame#placeholder {
    border: 1px dashed #c9ced6;
    border-radius: 4px;
    background: #fbfbfc;
}
QFrame#card {
    border: 1px solid #e0e2e6;
    border-radius: 6px;
    background: #ffffff;
}

QScrollArea { border: none; background: transparent; }
QScrollBar:vertical   { width: 10px; background: transparent; }
QScrollBar:horizontal { height: 10px; background: transparent; }
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {
    background: #c9ced6;
    border-radius: 4px;
    min-height: 24px;
    min-width: 24px;
}
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
"""
