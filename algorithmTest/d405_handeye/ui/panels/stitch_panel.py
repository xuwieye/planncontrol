# -*- coding: utf-8 -*-
"""④ 拼接采图页（**界面骨架**：采集与拼接属 Phase G，尚未接线）。

这一页要解决的事：③页解出的 ``X = T_flange←camera_optical`` 是**彩色光轴系**下的关系，
所以 ④页采到的点云必须先在**同一个 RGB 光轴系**下生成（深度点先经 ``extrinsics.depth_to_color``
外参），再乘 X 进法兰系、乘法兰位姿 F 进基座系 —— 把「拍 → 拼」串成一页，靠 3D 视图直接
看拼接对不对（重合区应该严丝合缝）。

分工照②③两页的老规矩：**本页不含任何算法**（那属于将来的 ``calib/stitch.py``，Qt-free、可干跑）；
这里只摆控件、把参数打包成 ``action_requested``，再把实现层回报的信号画出来。

按钮 → 命令（主窗口分发）::

    采集当前点位  stitch.capture     就地抓彩色+深度 → 点云（RGB 光轴系）→ 存盘
    直接拼接      stitch.stitch      按 F_i·X 把**勾选的**样本并到基座系
    配准拼接      stitch.stitch_registered  裁剪盒裁切 → ICP + 位姿图精修 → 再拼合（内核不落盘；
                                          每次点击自动存档按样本着色的对比 PLY，文件名带算法）
    导出 PLY      stitch.export_ply  给外部工具（MeshLab/CloudCompare）看
    新建会话      stitch.new_session 换一个新 scan_<时间戳> 目录
    读取会话      stitch.read_session     把 stitch_data/ 里已有会话读进表格（不重采就能试拼）
    刷新会话      stitch.refresh_sessions 重扫 stitch_data/

样本表首列「**参与**」是复选框：**只拼勾上的样本**。
勾满（= 会话里全部可用样本）时才落盘 ``stitched/merged.npz``；只勾一部分属于
试拼，只在内存里算、不落盘（避免子集结果盖掉整批结果）。无位姿的样本拼不了，
自动勾不上（行还在，能看出来它为什么没进结果）。

界面上的「演示数据」按钮只灌一组合成点云，**不接相机**，纯为了评审交互（旋转/缩放/上色）。
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import config
from ui.widgets.cloud_view import COLOR_MODES, CloudView
from ui.panels.stitch_positions import PositionEditor
from ui.widgets.image_view import ImageView
from ui.widgets.pose_table import PoseTable
from ui.widgets.section import Section, hint_label
from ui.widgets.status_led import StatusLed

#: 采集样本表列定义 ``(标题, 宽度)``，宽度 0 = 自适应拉伸；
#: 首列「参与」是复选框（``checkable_first=True``）：只把勾上的样本拼进结果。
#: 宽度按 12pt 字体刚好放得下内容定（«⚠ 无位姿» 82 / «231,204» 74 / «+412.3» 66）：
#: 日志栏展开时右栏只有 ~450px，先保证 参与/#/状态/点数/XYZ 看得全，其余横向滚动。
SAMPLE_COLUMNS = [
    ("参与", 44),
    ("#", 36),
    ("状态", 84),
    ("点数", 78),
    ("X (mm)", 72),
    ("Y (mm)", 72),
    ("Z (mm)", 72),
    ("RX (°)", 70),
    ("RY (°)", 70),
    ("RZ (°)", 70),
    ("备注", 0),
]

#: 步骤条 level -> 状态灯（绿 / 黄 / 红 / 灰）
LED_BY_LEVEL = {"idle": (None, "空闲"), "run": (True, "运行中"),
                "warn": ("warn", "注意"), "error": (False, "出错"),
                "done": (True, "完成")}

#: ④页「配准算法」单选：``(键, 按钮文字, 悬停说明)`` —— 键与 calib/register.py 的
#: ``ALGORITHMS`` 一一对应；tooltip 里的换行直接给 QToolTip 用（悬停按钮即显示）。
REG_ALGORITHMS = [
    ("baseline", "基线",
     "基线 ICP（现状）：多尺度 point-to-plane ICP（20→8→3mm），只惩罚法向偏差。\n"
     "· 沿光滑表面的「切向滑动」几乎不花代价，容易滑到另一个同样贴合的位置；\n"
     "· 滑出去的边（修正 > 15mm/2°）会被修正量闸拦下、沿用机械臂位姿；\n"
     "· 最快、最标准，是超参数最少的选择。"),
    ("limited", "受限（推荐）",
     "受限 ICP：和基线同一个 ICP，但每档结束后把「相对机械臂+手眼初值的修正」\n"
     "投影回预算内（默认 5mm/1°）—— 等于把事后那道闸提前装进优化器。\n"
     "· A/B 实测：10 条边 0 条超闸、贴合尾部不恶化、还能拿到小幅改善；\n"
     "· 预算按手眼残差量级设（几 mm），改 config.STITCH_REG_LIMIT_BUDGET_*。"),
    ("feature", "特征",
     "特征 ICP：只用曲率最高（棱/角/边缘）的前 30% 源点做 ICP，大平面不进代价。\n"
     "· 思路：让几何特征把切向滑动钉住；\n"
     "· 实测：对光滑件依旧会滑（特征点仍在同一张光滑面上），无本质改善；\n"
     "· 表面真有硬特征（孔/棱/台阶）时再试，或与「受限」组合用。"),
    ("coloricp", "ColorICP",
     "ColorICP：几何代价之外再加「颜色梯度」项（Open3D colored ICP）。\n"
     "· 思路：表面纹理/花纹会随滑动错位，颜色项把切向钉住；\n"
     "· 实测：本场景不稳（D405 跨视角颜色受曝光/JPEG 影响，细档会崩、个别边跑飞）、"
     "约 3× 慢；\n"
     "· 需要点云带 rgb；失败/缺颜色时该边自动回退基线 ICP。"),
]


class StitchPanel(QWidget):
    """④ 拼接采图（采集 + 拼接的界面；算法未接线）。"""

    #: 实现阶段（docs/PLAN.md 的 Phase G）
    PHASE = "G"

    action_requested = pyqtSignal(str, str, dict)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        #: 采集/拼接进行中（锁设置与按钮；3D 视图的交互永远可用）
        self._busy = False
        self._dragging = False
        self._auto_running = False
        #: 3D 里现在显示的是不是「演示数据」（切换点云来源时不该把它重渲染掉）
        self._demo_active = False
        #: 样本序号 -> 表格行号（重试/失败要落在同一行上）
        self._row_of_index: dict = {}
        #: 表格行号 -> 样本序号（「参与」勾选要的是样本序号，不是行号）
        self._index_of_row: dict = {}

        self._build_calib()
        self._build_settings()
        self._build_run()
        self._build_preview()
        self._build_views()
        self._wire()

        outer = QHBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(12)

        left = QWidget(self)
        left_column = QVBoxLayout(left)
        left_column.setContentsMargins(0, 0, 0, 0)
        left_column.setSpacing(10)
        left_column.addWidget(self._run)        # 按钮 + 状态放最上面
        left_column.addWidget(self._preview)    # 实时预览紧跟着：摆位姿时一直在看它
        left_column.addWidget(self._calib)      # 标定结果（每轮开始确认一次就行）
        left_column.addWidget(self._settings)   # 参数（不常改）放最后
        left_column.addWidget(hint_label(
            "采集要点：机械臂停稳再点「采集当前点位」（点云是 3 帧中位，动着拍会糊）；"
            "各个位姿之间要有**重叠区域**，拼接才有东西对齐。"
        ))
        left_column.addStretch(1)
        left.setFixedWidth(356)

        outer.addWidget(left, 0)
        outer.addWidget(self._views, 1)

        self.set_busy(False)

    # ============================================================ 标定结果
    def _build_calib(self) -> None:
        self._calib = Section(
            "标定结果 X = T_flange←camera（彩色光轴系）",
            hint="拼接用③页解出的手眼关系：T_基座←相机 = F_i · X；没解过标定先去③页",
        )
        self.combo_calib = QComboBox(self._calib)
        self.combo_calib.setFixedWidth(206)
        self.combo_calib.setToolTip("带 result.json 的会话（点「刷新」重扫 calib_data/）")
        self.btn_calib_refresh = QPushButton("刷新", self._calib)
        self._calib.add_row_widgets("会话", self.combo_calib, self.btn_calib_refresh)

        self.lbl_calib_summary = QLabel("（还没扫描 calib_data/）", self._calib)
        self.lbl_calib_summary.setObjectName("lbl_hint")
        self.lbl_calib_summary.setWordWrap(True)
        self._calib.body.addWidget(self.lbl_calib_summary)

    # ============================================================ 采集设置
    def _build_settings(self) -> None:
        self._settings = Section(
            "采集设置",
            hint="点云统一在 RGB 光轴系生成（与③页 PnP 同一坐标系）：深度点先经 "
                 "depth→color 外参，再乘 X、乘 F_i",
        )

        self.spin_depth_min = self._dspin(0.05, 5.0, config.STITCH_DEPTH_RANGE_M[0],
                                          self._settings, " m")
        self.spin_depth_max = self._dspin(0.05, 5.0, config.STITCH_DEPTH_RANGE_M[1],
                                          self._settings, " m")
        self._settings.add_row_widgets("深度范围", self.spin_depth_min,
                                       self.spin_depth_max)

        self.spin_stride = QSpinBox(self._settings)
        self.spin_stride.setRange(1, 8)
        self.spin_stride.setValue(int(config.STITCH_PIXEL_STRIDE))
        self.spin_stride.setSuffix(" 像素")
        self.spin_stride.setFixedWidth(96)
        self.spin_stride.setToolTip(
            "隔几个像素取一个点：1280×720 下步长 2 ≈ 23 万点/帧（存盘 ~3.5MB），\n"
            "步长越大越轻、点越稀"
        )
        self._settings.add_row("像素步长", self.spin_stride)

        self.spin_voxel = self._dspin(0.0, 50.0, config.STITCH_VOXEL_M * 1000.0,
                                      self._settings, " mm")
        self.spin_voxel.setToolTip("拼接时按体素抽稀（0 = 不抽稀）；3mm 通常既轻又看不出损失")
        self._settings.add_row("体素下采样", self.spin_voxel)

        self.spin_frames = QSpinBox(self._settings)
        self.spin_frames.setRange(1, 5)
        self.spin_frames.setValue(int(config.STITCH_CAPTURE_FRAMES))
        self.spin_frames.setSuffix(" 帧")
        self.spin_frames.setFixedWidth(96)
        self.spin_frames.setToolTip("同一停顿下连抓几帧，取深度中位降噪（相机不动，无需配准）")
        self._settings.add_row("每点位连抓", self.spin_frames)

        self.chk_auto_zero = QCheckBox("采集前自动切零工具系（记录法兰位姿）", self._settings)
        self.chk_auto_zero.setChecked(bool(config.STITCH_AUTO_ZERO_TOOL))
        self.chk_auto_zero.setToolTip(
            "拼接用的位姿必须是**法兰**位姿（与标定时一致）——\n"
            "工具系不是全零 TCP 时，控制器返回的是工具末端位姿，整批点云会系统性偏移"
        )
        self._settings.body.addWidget(self.chk_auto_zero)

        self.chk_settle = QCheckBox("采集前做静止检查（超时只警告）", self._settings)
        self.chk_settle.setChecked(bool(config.STITCH_SETTLE_CHECK))
        self.chk_settle.setToolTip("机械臂还在动就拍，点云会拖影；动的时候会先提醒再拍")
        self._settings.body.addWidget(self.chk_settle)

        self._settings.body.addWidget(hint_label(
            "手动采集请先停稳。自动采图请逐点记录，结束拖动后打开「点位 / 自动采图」核对顺序。"
        ))

    # ============================================================ 操作
    def _build_run(self) -> None:
        # 说明交给按钮 tooltip 与下面那行步骤文字（卡片矮一点，好让实时预览一屏可见）
        self._run = Section("操作")

        self.btn_mark_position = QPushButton("记录当前点位")
        self.btn_positions = QPushButton("点位 / 自动采图 (0)")
        self.btn_mark_position.setToolTip("停稳后读取当前七轴关节角，追加到采图队列。不会移动或采图。")
        self.btn_positions.setToolTip("查看、排序、保存和读取机械臂点位，确认后逐点自动采图。")
        teach = QHBoxLayout()
        teach.addWidget(self.btn_mark_position)
        teach.addWidget(self.btn_positions)
        self._run.body.addLayout(teach)
        self.position_editor = PositionEditor(self)
        self.btn_mark_position.clicked.connect(self.position_editor.mark_current)
        self.btn_positions.clicked.connect(self.position_editor.show_editor)
        self.btn_auto_stop = QPushButton("停止自动采图和运动")
        self.btn_auto_stop.setObjectName("btn_emergency")
        self.btn_auto_stop.clicked.connect(lambda: self._emit("stitch.auto_stop", "停止自动采图"))
        self._run.body.addWidget(self.btn_auto_stop)
        self.btn_auto_stop.hide()

        self.btn_capture = QPushButton("采集当前点位", self._run)
        self.btn_capture.setObjectName("btn_primary")
        self.btn_capture.setToolTip("就地抓彩色 + 深度 → RGB 光轴系点云 + 法兰位姿 → 存盘（不动机械臂）")
        self.btn_stitch = QPushButton("直接拼接", self._run)
        self.btn_stitch.setObjectName("btn_primary")
        self.btn_stitch.setToolTip("按 T_基座←相机 = F_i · X 把点云并到一个坐标系下显示\n"
                                   "（机械臂位姿 + 手眼 X，不做几何配准）")
        self.btn_stitch_registered = QPushButton("配准拼接", self._run)
        self.btn_stitch_registered.setToolTip(
            "先用裁剪盒裁出工件 → 多尺度 ICP + 位姿图把各样本对齐 → 再拼合显示\n"
            "要求：≥2 个参与样本 + 已选标定结果 + **已框好裁剪盒**（配准只看框里的点）；\n"
            "算法用下面「配准算法」四选一（悬停看各自特点，默认「受限」最稳）；\n"
            "结果不写 merged.npz，但**每次点击自动存档**一份按样本着色、只留裁剪盒内的对比 PLY\n"
            "（stitched/registered_<算法>_<时间戳>.ply，多趟互不覆盖）；\n"
            "想拿相机原色版就「导出 PLY」→ stitched/registered.ply")
        self._run.add_row_widgets("采集 / 拼接", self.btn_capture, self.btn_stitch,
                                  self.btn_stitch_registered)

        # 配准算法单选：每个按钮自带 tooltip（悬停显示特点说明；默认「受限」= A/B 实测最稳）
        self.reg_algorithms = QButtonGroup(self._run)
        algorithm_row = []
        for index, (key, label, tip) in enumerate(REG_ALGORITHMS):
            button = QRadioButton(label, self._run)
            button.setToolTip(tip)
            button.setProperty("algorithm", key)
            self.reg_algorithms.addButton(button, index)
            algorithm_row.append(button)
            if key == "limited":
                button.setChecked(True)
        self._run.add_row_widgets("配准算法", *algorithm_row)

        self.btn_export = QPushButton("导出 PLY", self._run)
        self.btn_export.setToolTip("把最近一次拼接结果写成 PLY，给 MeshLab / CloudCompare 看")
        self.btn_new_session = QPushButton("新建会话", self._run)
        self.btn_new_session.setToolTip("换一个新目录 stitch_data/scan_<时间戳>，从 1 号重新编号")
        self._run.add_row_widgets("结果", self.btn_export, self.btn_new_session)

        # 示教（手拖摆位）：不用回①页，在这一页就能拖着机械臂找下一个采集位姿
        self.btn_drag_start = QPushButton("开始拖动", self._run)
        self.btn_drag_start.setToolTip(
            "手拖摆位：手臂变柔顺，可以用手推到下一个采集位姿。\n"
            "要求：已连接 + 已使能（①页上电）；拖完记得停拖再采集。\n"
            "灵敏度 / 六维力复合拖动在①页的「拖动示教」卡片里调。"
        )
        self.btn_drag_stop = QPushButton("停止拖动", self._run)
        self.btn_drag_stop.setToolTip("手臂恢复刚性；采集时也会自动停拖（见下面的勾选）")
        self._run.add_row_widgets("示教", self.btn_drag_start, self.btn_drag_stop)

        self.chk_drag_auto_pause = QCheckBox("采集时自动暂停拖动（采完恢复）", self._run)
        self.chk_drag_auto_pause.setChecked(True)
        self.chk_drag_auto_pause.setToolTip(
            "点「采集当前点位」时先自动停拖（手臂变刚性、避免拍糊），采完再自动恢复拖动 ——\n"
            "手不用离开末端。不勾则要求自己先点「停止拖动」"
        )
        self._run.body.addWidget(self.chk_drag_auto_pause)

        self.progress = QProgressBar(self._run)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFormat("%p%")
        self._run.body.addWidget(self.progress)

        counters = QHBoxLayout()
        counters.setSpacing(12)
        self.led_state = StatusLed("空闲", self._run)
        self.lbl_counters = QLabel("样本 0 · 点云 0 点", self._run)
        self.lbl_counters.setObjectName("lbl_hint")
        counters.addWidget(self.led_state)
        counters.addStretch(1)
        counters.addWidget(self.lbl_counters)
        self._run.body.addLayout(counters)

        self.lbl_step = QLabel("待开始：拖到位姿 → 采集 → 换位姿再采 → 拼接", self._run)
        self.lbl_step.setObjectName("lbl_step")
        self.lbl_step.setWordWrap(True)
        self._run.body.addWidget(self.lbl_step)

        self.lbl_session = QLabel("会话：未创建（首次采集时新建）", self._run)
        self.lbl_session.setObjectName("lbl_mono")
        self.lbl_session.setWordWrap(True)
        self._run.body.addWidget(self.lbl_session)

    # ============================================================ 彩色预览
    def _build_preview(self) -> None:
        """「最近一帧彩色」卡片 —— 与 3D 视图**并排**放在右栏（两个都是"看"的东西）。"""
        self._preview = Section(
            "最近一帧彩色",
            hint="采集成功后显示这一帧；也可以开实时预览，摆位姿时盯着画面",
        )
        self.chk_live_preview = QCheckBox("实时预览", self._preview)
        self.chk_live_preview.setToolTip(
            "**常驻开流**，按下面的间隔取最新一帧（不写盘）。\n"
            "实测 D405 彩色 1280×720@30 给帧 33ms/帧，间隔 300ms 轻松跟得上；\n"
            "开着的时候相机被它占着：②/④页采集、①页抓一帧前会自动暂停，跑完自动恢复。"
        )
        self.spin_live_ms = QSpinBox(self._preview)
        self.spin_live_ms.setRange(100, 2000)
        self.spin_live_ms.setSingleStep(100)
        self.spin_live_ms.setValue(int(config.CAMERA_LIVE_INTERVAL_MS))
        self.spin_live_ms.setSuffix(" ms")
        self.spin_live_ms.setFixedWidth(84)
        self.spin_live_ms.setToolTip("每多少毫秒取一帧（改完立刻生效，不用重新勾选）")
        self._preview.add_row_widgets("刷新", self.chk_live_preview, self.spin_live_ms)

        self.view_color = ImageView("", "", max_height=170, parent=self._preview)
        self.view_color.set_empty_text("还没有采集（或打开上面的实时预览）")
        self.view_color.set_watermark("")  # 这里将来放真图，不是骨架阶段的占位图
        self.view_color.set_status("空闲", "idle")
        self._preview.body.addWidget(self.view_color)

    # ============================================================ 3D + 样本表（同一张卡片）
    def _build_views(self) -> None:
        """右栏只有**一张卡片**：「点云视图 + 采集样本」。

        为什么合在一起：样本表的「参与」勾选跟 3D 视图是同一件事（勾谁就拼谁、就显示谁），
        拆成两张卡片时，窗口不高（如 720p）样本表会被顶到屏幕外，用户看不到勾选列。
        """
        self._views = QWidget(self)
        column = QVBoxLayout(self._views)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(10)

        cloud = Section(
            "点云视图（3D）+ 采样样本",
            hint="世界系 = 机械臂基座系（Z 朝上，单位 mm）· 左键拖=旋转 · 滚轮=缩放 · "
                 "右键拖=平移 · 双击=适应视图 · R 复位 · F 适应",
        )
        self.cloud = CloudView(cloud)
        # 卡片里还要放下「参与」勾选 + 样本表：720p 屏上整块约 530px，
        # 3D 给 200 刚好让样本表也露在屏幕内（屏幕大就自动长高）
        self.cloud.setMinimumHeight(200)
        self.cloud.set_empty_text("还没有点云 —— 采集几个点位，或点「演示数据」看看效果")

        self.combo_color = QComboBox(cloud)
        for key, label, tip in COLOR_MODES:
            self.combo_color.addItem(label, key)
            self.combo_color.setItemData(self.combo_color.count() - 1, tip, Qt.ToolTipRole)
        self.combo_color.setFixedWidth(128)
        self.btn_fit = QPushButton("适应视图", cloud)
        self.btn_reset = QPushButton("复位视角", cloud)
        self.btn_demo = QPushButton("演示数据", cloud)
        self.btn_demo.setToolTip("载入一组合成点云（不接相机），只为检查 3D 视图的旋转/缩放/上色")
        cloud.add_row_widgets("显示", self.combo_color, self.btn_fit, self.btn_reset,
                              self.btn_demo)

        # LingBot 优化云：勾上后**显示与拼接**都改用 LingBot-Depth 精修后重建的点云
        # （样本目录里没有 lingbot_cloud_00.npz 就现场生成；实现见 calib/lingbot.py）。
        # 单独一行：卡片宽 ~630px，「显示」那行再塞一个复选框会把三个按钮挤扁。
        self.chk_lingbot = QCheckBox("LingBot 优化云（深度精修后重建，显示与拼接都用）", cloud)
        self.chk_lingbot.setToolTip(
            "勾上 = 点云用 LingBot-Depth 优化深度重建（样本目录里没有 lingbot_cloud_00.npz\n"
            "就现场生成：首次要加载模型 ~15s，之后每帧 ~2s；生成物留在样本目录里复用）。\n"
            "「直接拼接 / 配准拼接」也会改用优化云；切换时会用上次的位姿重拼当前画面。\n"
            "不勾 = 原始深度云（cloud_00.npz）。"
        )
        cloud.add_row_widgets("点云来源", self.chk_lingbot)
        self.combo_lingbot_device = QComboBox(cloud)
        for label, device in (("自动", "auto"), ("CPU", "cpu"), ("GPU / CUDA", "cuda")):
            self.combo_lingbot_device.addItem(label, device)
        default_device_index = self.combo_lingbot_device.findData(config.LINGBOT_DEVICE)
        self.combo_lingbot_device.setCurrentIndex(max(0, default_device_index))
        self.combo_lingbot_device.setFixedWidth(128)
        self.combo_lingbot_device.setToolTip(
            "LingBot 推理设备。自动模式在 Jetson 上使用 CPU，在桌面 CUDA 设备上使用 GPU。"
            "Jetson CPU 推理使用更低的默认分辨率级别。")
        cloud.add_row_widgets("LingBot 设备", self.combo_lingbot_device)

        self.spin_max_points = QSpinBox(cloud)
        self.spin_max_points.setRange(10_000, 2_000_000)
        self.spin_max_points.setSingleStep(50_000)
        self.spin_max_points.setValue(int(config.STITCH_VIEW_MAX_POINTS))
        self.spin_max_points.setSuffix(" 点")
        self.spin_max_points.setFixedWidth(112)
        self.spin_max_points.setToolTip("渲染点数上限，超了等间距抽稀（只影响画面，不改数据）")
        self.chk_grid = QCheckBox("地面网格", cloud)
        self.chk_grid.setChecked(True)
        self.chk_axes = QCheckBox("坐标三叉", cloud)
        self.chk_axes.setChecked(True)
        cloud.add_row_widgets("渲染", self.spin_max_points, self.chk_grid, self.chk_axes)

        # 裁剪盒（ROI）：只决定"显示哪些点"（点云本体/落盘文件一个字节都不改）；
        # 盒按基座系 mm 定义，与"参与"勾选完全解耦 —— 换勾选重拼后盒不变
        self.btn_box_edit = QPushButton("编辑裁剪盒", cloud)
        self.btn_box_edit.setCheckable(True)
        self.btn_box_edit.setToolTip(
            "开着时：拖盒子的面 = 收放，拖盒心 = 平移，空白处拖仍是转视角。\n"
            "盒只影响显示（点云与落盘文件不动），随时「清除」还原")
        self.btn_box_fill = QPushButton("用点云填充", cloud)
        self.btn_box_fill.setToolTip("把盒设成当前点云的包围盒（盒内 = 全部点）—— 先框住，再往里收")
        self.btn_box_clear = QPushButton("清除", cloud)
        self.btn_box_clear.setToolTip("取消过滤，显示全部点（点云数据从来没被改过；已存的 ROI 存档也不删）")
        self.lbl_box = QLabel("未过滤", cloud)
        self.lbl_box.setObjectName("lbl_hint")
        cloud.add_row_widgets("裁剪盒", self.btn_box_edit, self.btn_box_fill,
                              self.btn_box_clear, self.lbl_box)

        # ROI 存档：盒跟着**会话**走（stitch_data/scan_xxx/roi.json），只手动载入
        self.btn_roi_save = QPushButton("保存 ROI", cloud)
        self.btn_roi_save.setToolTip(
            "把当前裁剪盒存进本会话目录：stitch_data/scan_xxx/roi.json\n"
            "（只存盒的 6 个数，不动点云）——「清除」不会删掉它")
        self.btn_roi_load = QPushButton("载入 ROI", cloud)
        self.btn_roi_load.setToolTip(
            "把本会话目录里的 roi.json 读回来套上（不会自动套：开机/读取会话都只给你一句提示）")
        cloud.add_row_widgets("ROI 存档", self.btn_roi_save, self.btn_roi_load,
                              hint_label("→ 本会话目录/roi.json"))

        # 6 个数字框放在一块可隐可现的容器里：没盒时整块藏起来（不被它占屏高），
        # 设了盒（编辑/填充/手工）才出来，方便精确输入与核对
        self._box_editor = QWidget(cloud)
        grid = QGridLayout(self._box_editor)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(2)
        self._box_spins = []
        for row, suffix in enumerate(("X", "Y", "Z")):
            caption = QLabel(f"盒 {suffix}", self._box_editor)
            caption.setObjectName("lbl_hint")
            grid.addWidget(caption, row, 0)
            for slot, tip in ((1, "low"), (2, "high")):
                spin = QDoubleSpinBox(self._box_editor)
                spin.setRange(-5000.0, 5000.0)
                spin.setDecimals(1)
                spin.setSingleStep(5.0)
                spin.setSuffix(" mm")
                spin.setFixedWidth(104)
                spin.setToolTip(f"盒在 {suffix} 轴的 {tip}（基座系 mm）；填完按回车生效")
                grid.addWidget(spin, row, slot)
                self._box_spins.append(spin)
        grid.setColumnStretch(3, 1)
        cloud.body.addWidget(self._box_editor)
        self._box_editor.setVisible(False)

        # 「参与」：只拼（= 只看）勾上的样本。放 3D 卡片顶部一行，一眼就能看到这次拼哪几个
        self.btn_pick_all = QPushButton("全选", cloud)
        self.btn_pick_all.setToolTip("勾上全部能拼的样本（勾满 = 整批拼接，会落盘）")
        self.btn_pick_none = QPushButton("全不选", cloud)
        self.btn_pick_none.setToolTip("全部去勾（这时点「拼接」会被挡下）")
        self.btn_pick_invert = QPushButton("反选", cloud)
        self.btn_pick_invert.setToolTip("能拼的样本里：勾上的去勾、没勾的勾上")
        for button in (self.btn_pick_all, self.btn_pick_none, self.btn_pick_invert):
            button.setFixedWidth(58)
        self.lbl_pick = QLabel("参与 —", cloud)
        self.lbl_pick.setObjectName("lbl_hint")
        self.lbl_pick.setToolTip("在下面的样本表里勾「参与」——只拼勾上的样本（勾满才落盘）")
        cloud.add_row_widgets("参与拼接", self.btn_pick_all, self.btn_pick_none,
                              self.btn_pick_invert, self.lbl_pick)

        cloud.body.addWidget(hint_label(
            "采集样本：勾上「参与」的样本才会拼进结果（点行首方框就能切换；"
            "无位姿 / 缺点云的拼不了，自动勾不上）"))

        self.combo_session_stitch = QComboBox(cloud)
        self.combo_session_stitch.setFixedWidth(206)
        self.combo_session_stitch.setToolTip(
            "stitch_data/ 下已有的会话（点「刷新」重扫）：读进来就能勾子集试拼，也可以接着往里采")
        self.btn_session_read = QPushButton("读取", cloud)
        self.btn_session_read.setToolTip(
            "把选中会话的样本读进下表（不用重采就能试拼）；\n"
            "读完之后「采集当前点位」会接着写进这个会话（编号续排）")
        self.btn_session_refresh = QPushButton("刷新", cloud)
        self.btn_session_refresh.setToolTip("重扫 stitch_data/ 里的会话")
        session_row = QWidget(cloud)
        session_layout = QHBoxLayout(session_row)
        session_layout.setContentsMargins(0, 0, 0, 0)
        session_layout.setSpacing(6)
        session_caption = QLabel("会话", session_row)
        session_layout.addWidget(session_caption)
        session_layout.addWidget(self.combo_session_stitch)
        session_layout.addWidget(self.btn_session_read)
        session_layout.addWidget(self.btn_session_refresh)
        session_layout.addStretch(1)
        cloud.body.addWidget(session_row)

        # auto_height：表格高度跟着行数走（而不是把 3D 视图挤出去）；
        # 样本多了卡片会变高、整页滚动，但「参与」勾选永远在屏幕上
        self.table_samples = PoseTable(SAMPLE_COLUMNS, checkable_first=True,
                                       auto_height=True, parent=cloud)
        cloud.body.addWidget(self.table_samples)

        # 3D 视图放最后：多余的高度都给它（点云是「结果」，勾选是「操作」，操作在上更顺手）
        cloud.body.addWidget(self.cloud, 1)

        cloud.body.addWidget(hint_label(
            "落盘：stitch_data/scan_<时间戳>/samples/scan_XXX/{color_00.jpg, depth_0*.png, "
            "cloud_00.npz, scan.json} + stitched/merged.npz（子集试拼只在内存里算、不落盘）"))

        column.addWidget(cloud, 1)

    # ============================================================ 接线
    def _wire(self) -> None:
        self.btn_calib_refresh.clicked.connect(
            lambda: self._emit("dataset.refresh", "刷新标定结果"))
        self.btn_capture.clicked.connect(
            lambda: self._emit("stitch.capture", "采集当前点位", **self.settings()))
        self.btn_stitch.clicked.connect(
            lambda: self._emit("stitch.stitch", "直接拼接", indices=self.checked_indices(),
                               **self.settings()))
        self.btn_stitch_registered.clicked.connect(
            lambda: self._emit("stitch.stitch_registered", "配准拼接",
                               roi_mm=self.roi_bounds_mm(),
                               indices=self.checked_indices(), **self.settings()))
        self.btn_export.clicked.connect(
            lambda: self._emit("stitch.export_ply", "导出 PLY"))
        self.btn_new_session.clicked.connect(
            lambda: self._emit("stitch.new_session", "新建会话"))
        self.btn_session_read.clicked.connect(self._on_session_read)
        self.btn_session_refresh.clicked.connect(
            lambda: self._emit("stitch.refresh_sessions", "刷新拼接会话"))
        self.btn_pick_all.clicked.connect(lambda: self.table_samples.set_all_checked(True))
        self.btn_pick_none.clicked.connect(lambda: self.table_samples.set_all_checked(False))
        self.btn_pick_invert.clicked.connect(self.table_samples.invert_checked)
        self.table_samples.checked_changed.connect(self._refresh_pick_label)
        self.btn_drag_start.clicked.connect(
            lambda: self._emit("arm.drag_start", "开始拖动示教", multi=False))
        self.btn_drag_stop.clicked.connect(
            lambda: self._emit("arm.drag_stop", "停止拖动示教"))

        self.combo_color.currentIndexChanged.connect(
            lambda _index: self.cloud.set_color_mode(str(self.combo_color.currentData())))
        self.chk_lingbot.toggled.connect(self._on_lingbot_toggled)
        self.btn_box_edit.toggled.connect(self._on_box_edit_clicked)
        self.btn_box_fill.clicked.connect(self._on_box_fill)
        self.btn_box_clear.clicked.connect(self._on_box_clear)
        self.btn_roi_save.clicked.connect(lambda: self._emit("stitch.roi_save", "保存 ROI"))
        self.btn_roi_load.clicked.connect(lambda: self._emit("stitch.roi_load", "载入 ROI"))
        for spin in self._box_spins:
            spin.editingFinished.connect(self._on_box_spins_edited)
        self.cloud.box_changed.connect(self._on_box_changed)
        self.cloud.edit_mode_changed.connect(self._on_box_edit_mode)
        self.chk_live_preview.toggled.connect(
            lambda checked: self._emit("camera.live_preview", "④页实时预览",
                                       enabled=bool(checked)))
        self.combo_calib.currentIndexChanged.connect(self._refresh_calib_tooltip)
        self.btn_fit.clicked.connect(self.cloud.fit_view)
        self.btn_reset.clicked.connect(self.cloud.reset_view)
        self.btn_demo.clicked.connect(self._load_demo)

        self.spin_max_points.valueChanged.connect(
            lambda value: self.cloud.set_max_points(int(value)))
        self.chk_grid.toggled.connect(self.cloud.set_show_grid)
        self.chk_axes.toggled.connect(self.cloud.set_show_axes)

    def _emit(self, cmd: str, label: str, **params) -> None:
        self.action_requested.emit(cmd, label, params)

    def _on_lingbot_toggled(self, checked: bool) -> None:
        """点云来源开关（真动作交给主窗口：可能要先生成优化云、再用上次位姿重渲染）。"""
        self._emit("stitch.lingbot", "LingBot 优化云", enabled=bool(checked))

    # ============================================================ 对外接口
    def lingbot_enabled(self) -> bool:
        """「LingBot 优化云」是否勾上（采集/拼接/重渲染都读它）。"""
        return bool(self.chk_lingbot.isChecked())

    def set_lingbot_enabled(self, enabled: bool) -> None:
        """程序化切换（生成失败回弹用；blockSignals —— 不再触发一遍动作）。"""
        self.chk_lingbot.blockSignals(True)
        self.chk_lingbot.setChecked(bool(enabled))
        self.chk_lingbot.blockSignals(False)

    def demo_active(self) -> bool:
        """3D 里现在是不是「演示数据」（切换来源时不动它）。"""
        return bool(self._demo_active)

    def selected_algorithm(self) -> str:
        """当前选中的配准算法键（baseline / limited / feature / coloricp）。"""
        checked = self.reg_algorithms.checkedButton()
        if checked is None:
            return "baseline"
        return str(checked.property("algorithm") or "baseline")

    def settings(self) -> dict:
        """把界面参数打包给实现层（Phase G 用）。

        会话目录、机械臂位姿、速度不在这里 —— 它们由主窗口补（属运行期状态）。
        """
        return {
            "depth_range_m": (self.spin_depth_min.value(), self.spin_depth_max.value()),
            "pixel_stride": self.spin_stride.value(),
            "voxel_mm": self.spin_voxel.value(),
            "frames_per_pose": self.spin_frames.value(),
            "auto_zero_tool": self.chk_auto_zero.isChecked(),
            "settle_check": self.chk_settle.isChecked(),
            "reg_algorithm": self.selected_algorithm(),      # ④页「配准算法」单选
            "lingbot_device": str(self.combo_lingbot_device.currentData() or "auto"),
        }

    def current_calib(self) -> str:
        """当前选中的标定会话目录（空串 = 没得选）。"""
        return str(self.combo_calib.currentData() or "")

    def live_preview(self) -> bool:
        """“最近一帧彩色”的实时预览是不是开着。"""
        return bool(self.chk_live_preview.isChecked())

    def live_interval_ms(self) -> int:
        """实时预览取帧间隔（毫秒）——主窗口每次刷新都读它，所以改完立刻生效。"""
        return int(self.spin_live_ms.value())

    def set_live_preview(self, enabled: bool) -> None:
        """程序化开关实时预览（主窗口采集期间暂停/恢复用）——与手点同一条路径。"""
        self.chk_live_preview.setChecked(bool(enabled))

    def _refresh_calib_tooltip(self) -> None:
        """下拉框装不下长会话名：把完整内容放进 tooltip。"""
        text = str(self.combo_calib.currentText())
        path = self.current_calib()
        self.combo_calib.setToolTip(f"{text}\n{path}" if path else text)

    def set_sessions(self, sessions: Sequence[dict]) -> None:
        """填充标定结果下拉框：只列**已有 result.json** 的会话（数据是目录路径）。"""
        current = self.current_calib()
        usable = [item for item in sessions if item.get("has_result")]
        self.combo_calib.clear()
        for item in usable:
            samples = int(item.get("samples") or 0)
            self.combo_calib.addItem(f"{item.get('name', '')}（{samples} 样本 · 有 result）",
                                     str(item.get("path") or ""))
        if not usable:
            self.combo_calib.addItem("（没有 result.json —— 先去③页求解）", "")
            self._refresh_calib_tooltip()
            self.lbl_calib_summary.setText("没有可用标定结果：③页求解并保存 result.json 后，"
                                           "才能按位姿把点云拼到基座系")
            return
        index = self.combo_calib.findData(current)
        if index >= 0:
            self.combo_calib.setCurrentIndex(index)
        self._refresh_calib_tooltip()
        self.lbl_calib_summary.setText(
            f"找到 {len(usable)} 个带 result.json 的会话"
            "（X 摘要与校验结论在 Phase G 接线后显示）"
        )

    # ------------------------------------------------------------ 拼接会话（读旧数据）
    def set_stitch_sessions(self, sessions: Sequence[dict]) -> None:
        """填充「拼接会话」下拉框（``stitch_data/`` 下已有的 scan_* 会话）。"""
        current = self.current_stitch_session()
        self.combo_session_stitch.clear()
        if not sessions:
            self.combo_session_stitch.addItem("（stitch_data 下还没有会话）", "")
        for item in sessions:
            samples = int(item.get("samples") or 0)
            usable = int(item.get("usable") or 0)
            label = f"{item.get('name', '')}（{samples} 样本"
            label += f"· 能拼 {usable}）" if usable != samples else "）"
            self.combo_session_stitch.addItem(label, str(item.get("path") or ""))
        index = self.combo_session_stitch.findData(current)
        if index >= 0:
            self.combo_session_stitch.setCurrentIndex(index)
        self._refresh_stitch_session_tooltip()

    def current_stitch_session(self) -> str:
        """当前选中的拼接会话目录（空串 = 没得选）。"""
        return str(self.combo_session_stitch.currentData() or "")

    def _refresh_stitch_session_tooltip(self) -> None:
        text = str(self.combo_session_stitch.currentText())
        path = self.current_stitch_session()
        self.combo_session_stitch.setToolTip(f"{text}\n{path}" if path else text)

    def _on_session_read(self) -> None:
        """「读取」：没选会话时改成刷新，选了就请主窗口把样本读进来。"""
        session = self.current_stitch_session()
        if not session:
            self._emit("stitch.refresh_sessions", "刷新拼接会话")
            return
        self._emit("stitch.read_session", "读取拼接会话", session=session)

    def add_position(self, joints) -> None:
        self.position_editor.add_position(joints)
        self.set_step(f"已记录第 {len(self.position_editor.rows)} 个机械臂点位", "done")

    def set_auto_running(self, running: bool) -> None:
        self._auto_running = bool(running)
        self.set_busy(self._auto_running)
        self.btn_auto_stop.setVisible(self._auto_running)
        if running:
            self.position_editor.hide()
            self.btn_auto_stop.setFocus(Qt.OtherFocusReason)

    def set_busy(self, busy: bool) -> None:
        """采集/拼接进行中：锁住设置与动作按钮（3D 视图的交互不受影响）。"""
        busy = self._busy = bool(busy or self._auto_running)
        self.position_editor.set_state(busy, self._dragging)
        self.btn_positions.setEnabled(not busy)
        self.btn_mark_position.setEnabled(not busy)
        self.btn_auto_stop.setEnabled(self._auto_running)
        for widget in (self.combo_calib, self.btn_calib_refresh, self.spin_depth_min,
                       self.spin_depth_max, self.spin_stride, self.spin_voxel,
                       self.spin_frames, self.chk_auto_zero, self.chk_settle,
                       self.chk_live_preview, self.spin_live_ms, self.btn_new_session,
                       self.combo_session_stitch, self.btn_session_read,
                       self.btn_session_refresh, self.btn_pick_all, self.btn_pick_none,
                       self.btn_pick_invert, self.chk_lingbot, self.combo_lingbot_device,
                       self.chk_drag_auto_pause, self.btn_drag_start):
            widget.setEnabled(not busy)
        self.btn_capture.setEnabled(not busy)
        self.btn_stitch.setEnabled(not busy)
        self.btn_stitch_registered.setEnabled(not busy)
        self.btn_export.setEnabled(not busy)
        self.btn_drag_start.setEnabled(not busy and not self._dragging)
        for button in self.reg_algorithms.buttons():
            button.setEnabled(not busy)
        self.btn_drag_stop.setEnabled(self._dragging)

    def set_dragging(self, dragging: bool) -> None:
        """主窗口切换拖动状态时调用（按钮可用性 + 文字提示）。"""
        self._dragging = bool(dragging)
        self.position_editor.set_state(self._busy, self._dragging)
        self.btn_drag_start.setEnabled(not self._dragging and not self._busy)
        self.btn_drag_stop.setEnabled(self._dragging)
        self.btn_drag_start.setText("拖动中…" if self._dragging else "开始拖动")

    def drag_auto_pause(self) -> bool:
        """采集时是不是自动停拖（采完再恢复）。"""
        return bool(self.chk_drag_auto_pause.isChecked())

    def set_calib_summary(self, text: str, level: str = "idle", tooltip: str = "") -> None:
        """标定结果摘要（读 result.json 得到的 X 摘要；``level`` 取 ok/warn/bad）。

        卡位窄，所以界面上只放短摘要；完整信息（会话名 / 求解时间 / 矩阵路径）走 tooltip。
        """
        self.lbl_calib_summary.setText(text)
        if tooltip:
            self.lbl_calib_summary.setToolTip(tooltip)
        self.lbl_calib_summary.setObjectName(
            {"ok": "lbl_error_ok", "warn": "lbl_error_warn", "bad": "lbl_error_bad"}
            .get(str(level), "lbl_hint"))
        self.lbl_calib_summary.setStyleSheet("")  # 让 objectName 对应的样式重新生效
        self.lbl_calib_summary.style().unpolish(self.lbl_calib_summary)
        self.lbl_calib_summary.style().polish(self.lbl_calib_summary)

    def show_cloud(self, points, colors=None, sample_ids=None, *, note: str = "",
                   fit: bool = True, frame: str = "base") -> None:
        """把一批点灌进 3D 视图（调用方负责先换算到要显示的那个坐标系）。

        :param frame: ``"base"``（基座系 —— 裁剪盒生效）/ ``"camera"``（彩色光轴系）
        """
        self._demo_active = False
        self.cloud.set_cloud(points, colors, sample_ids, fit=fit, note=note, frame=frame)
        self.cloud.set_color_mode(str(self.combo_color.currentData()))
        self._refresh_box_label()

    def clear_cloud(self) -> None:
        """清空 3D 视图（新建会话 / 读另一个会话时用）；裁剪盒不受影响。"""
        self._demo_active = False
        self.cloud.clear()
        self._refresh_box_label()

    def roi_bounds(self):
        """当前裁剪盒（米）—— 存盘用；没有盒返回 ``None``。"""
        box = self.cloud.box()
        return None if box is None else (box[0], box[1])

    def roi_bounds_mm(self):
        """裁剪盒的 6 个数（毫米、基座系，``[[low], [high]]``）—— 配准拼接的入参。

        没设盒时返回 ``None``（主窗口会拒绝并提示先框一个）。
        """
        box = self.cloud.box()
        if box is None:
            return None
        low, high = box
        return [[float(value) * 1000.0 for value in low],
                [float(value) * 1000.0 for value in high]]

    def apply_roi(self, low, high, *, note: str = "") -> None:
        """套用一份存档里的 ROI（米）并刷新标签/数字框（「载入 ROI」成功后调用）。"""
        self.cloud.set_box(low, high)
        if note:
            self.set_step(note, "done")

    # ------------------------------------------------------------ 裁剪盒（只影响显示）
    def _on_box_edit_clicked(self, on: bool) -> None:
        """「编辑/完成」按钮（可勾选按钮）——进编辑模式前没有盒就自动用点云填充。"""
        if not on:
            self.cloud.set_edit_mode(False)
            return
        if not self.cloud.set_edit_mode(True):
            self.btn_box_edit.blockSignals(True)
            self.btn_box_edit.setChecked(False)
            self.btn_box_edit.blockSignals(False)
            self.set_step("裁剪盒：还没有点云可框 —— 先采集或拼接出点云", "warn")

    def _on_box_edit_mode(self, editing: bool) -> None:
        """视图侧切了编辑模式（如程序化调用）→ 同步按钮文字与勾选态。"""
        self.btn_box_edit.blockSignals(True)
        self.btn_box_edit.setChecked(bool(editing))
        self.btn_box_edit.blockSignals(False)
        self.btn_box_edit.setText("完成编辑" if editing else "编辑裁剪盒")
        if editing:
            self.set_step("裁剪盒编辑中：拖面 = 收放 · 拖盒心 = 平移 · 空白处拖 = 转视角", "run")

    def _on_box_fill(self) -> None:
        """把盒设成当前点云的包围盒（盒内 = 全部点）—— 先框住，再往里收。"""
        if not self.cloud.fill_box_from_cloud():
            self.set_step("裁剪盒：还没有点云可框 —— 先采集或拼接出点云", "warn")
            return
        inside, total = self.cloud.box_stats()
        self.set_step(f"裁剪盒 = 当前点云的包围盒：盒内 {inside:,} / {total:,} 点"
                      " —— 拖面或改数字往里收", "done")

    def _on_box_clear(self) -> None:
        """取消过滤，回到显示全部点。"""
        if self.cloud.box() is None:
            self.set_step("裁剪盒：本来就没过滤（显示全部点）", "idle")
            return
        self.cloud.clear_box()
        self.set_step("裁剪盒已清除：显示全部点（点云数据从未被改动）", "idle")

    def _on_box_changed(self, low, high) -> None:
        """视图里的盒变了（拖面 / 拖盒心 / 程序设置）→ 同步数字框与标签。"""
        self._sync_box_widgets(low, high)

    def _sync_box_widgets(self, low, high) -> None:
        """把盒（米）填进 6 个数字框（mm）；``low/high`` 为 ``None`` 时置灰。"""
        values = None
        if low is not None and high is not None:
            values = [float(low[0]), float(high[0]), float(low[1]),
                      float(high[1]), float(low[2]), float(high[2])]
        for index, spin in enumerate(self._box_spins):
            spin.blockSignals(True)
            if values is not None:
                spin.setValue(values[index] * 1000.0)
            spin.setEnabled(values is not None)
            spin.blockSignals(False)
        self._box_editor.setVisible(values is not None)
        self._refresh_box_label()

    def _on_box_spins_edited(self) -> None:
        """手填数字（回车/失焦）→ 直接设盒；没盒时什么都不做。"""
        if self.cloud.box() is None:
            return
        values = [spin.value() / 1000.0 for spin in self._box_spins]
        self.cloud.set_box([values[0], values[2], values[4]],
                           [values[1], values[3], values[5]])

    def _refresh_box_label(self) -> None:
        """盒内点数/占比标签（换点云后分母也变，所以每次灌点云都要刷）。

        卡片窄（3 个按钮 + 这行标签），所以只放最省的写法，细节走 tooltip。
        """
        inside, total = self.cloud.box_stats()
        if self.cloud.box() is None:
            self.lbl_box.setText("未过滤")
            self.lbl_box.setToolTip(f"当前显示全部 {total:,} 点。点「编辑裁剪盒」把不要的点"
                                    "框出去 —— 只影响显示，不改点云与落盘文件")
            return
        if total == 0:
            self.lbl_box.setText("盒内 —")
        else:
            self.lbl_box.setText(f"盒内 {inside:,}/{total:,}（{100.0 * inside / total:.0f}%）"
                                 + ("⚠" if inside == 0 else ""))
        tip = (f"盒内 {inside:,} / 共 {total:,} 点（基座系 mm 定义）；"
               "勾选不同样本重拼后盒不变（盒只影响显示）")
        if total and inside == 0:
            tip += "\n⚠ 全被滤掉了：换过会话/工作区时盒可能已经不在点云上 —— 点「用点云填充」重新框"
        self.lbl_box.setToolTip(tip)

    def set_color_mode(self, mode: str) -> None:
        """设置着色模式（同时同步下拉框，让界面和实际显示一致）。"""
        index = self.combo_color.findData(str(mode))
        if index >= 0:
            self.combo_color.setCurrentIndex(index)  # 会触发 currentIndexChanged → 视图
        else:
            self.cloud.set_color_mode(str(mode))

    def set_sample(self, data: dict) -> None:
        """样本表一行：``status=ok`` 追加，``warn/fail`` 更新同一行。"""
        index = int(data.get("index") or 0)
        existing = self._row_of_index.get(index)
        if existing is None:
            existing = self._insert_row(data)
        else:
            self._update_row(existing, data)
        self.table_samples.select_row(existing)
        self.table_samples.scroll_to_bottom()
        self._refresh_pick_label()

    def load_session_rows(self, rows: Sequence[dict]) -> None:
        """把「读取会话」读到的样本装进表格并**全勾**（全勾 = 整批拼接，与老行为一致）。"""
        self.reset_samples()
        for data in rows:
            self._insert_row(data)
        self.table_samples.set_all_checked(True)
        self._refresh_pick_label()

    def _insert_row(self, data: dict) -> int:
        """装一行（``row_for`` 出来的数据列），返回行号；首列由表格填复选框。

        ``status != ok`` 的样本（拼不了的）自动不可勾 —— 行留着，能看出原因。
        """
        index = int(data.get("index") or 0)
        width = len(SAMPLE_COLUMNS) - 1          # 首列「参与」不属数据列
        row = list(data.get("row") or [])
        if not row:
            row = ["—"] * width
            row[0] = f"{index:03d}"
        row += ["—"] * (width - len(row))
        number = self.table_samples.append_row([""] + row[:width])
        self._row_of_index[index] = number
        self._index_of_row[number] = index
        if str(data.get("status") or "ok") != "ok":
            self.table_samples.set_row_checkable(number, False)
        return number

    def _update_row(self, number: int, data: dict) -> None:
        """就地刷新一行（采集重试 / 失败回写：行号不变）。"""
        width = len(SAMPLE_COLUMNS) - 1
        row = list(data.get("row") or [])
        row += ["—"] * (width - len(row))
        self.table_samples.update_row(number, [""] + row[:width])
        if str(data.get("status") or "ok") != "ok":
            self.table_samples.set_row_checkable(number, False)

    def reset_samples(self) -> None:
        """清空样本表（新建会话 / 读另一个会话时用）。"""
        self.table_samples.clear_rows()
        self._row_of_index.clear()
        self._index_of_row.clear()
        self._refresh_pick_label()

    # ------------------------------------------------------------ 参与勾选
    def checked_indices(self) -> List[int]:
        """勾上「参与」的样本序号（升序）—— 「拼接」就拼这些。"""
        return sorted(self._index_of_row[row]
                      for row in self.table_samples.checked_rows()
                      if row in self._index_of_row)

    def selection_summary(self) -> tuple:
        """:returns: ``(勾上的个数, 能拼的个数, 拼不了的个数)``"""
        usable = len(self.table_samples.checkable_rows())
        checked = len(self.checked_indices())
        return checked, usable, self.table_samples.row_count() - usable

    def _refresh_pick_label(self) -> None:
        """「参与 k/N」计数 + 拼接按钮的 tooltip（勾少了会提示只试拼不落盘）。"""
        checked, usable, unusable = self.selection_summary()
        text = f"参与 {checked}/{usable}" if usable else "参与 —"
        if unusable:
            text += f"（{unusable} 个拼不了）"
        self.lbl_pick.setText(text)

        tip = (f"按 T_基座←相机 = F_i · X 把**勾选的 {checked} 个**样本并到一个坐标系下显示"
               if usable else "按 T_基座←相机 = F_i · X 把勾选的样本并到一个坐标系下显示")
        if usable:
            tip += (f"（会话里能拼的共 {usable} 个）\n"
                    + ("勾满了：会写 stitched/merged.npz" if checked >= usable
                       else "勾少了：只试拼、不落盘（避免子集结果盖掉整批结果）"))
        self.btn_stitch.setToolTip(tip)

    def set_step(self, text: str, level: str = "run") -> None:
        """步骤条 + 状态灯。"""
        self.lbl_step.setText(text)
        state, caption = LED_BY_LEVEL.get(level, LED_BY_LEVEL["run"])
        self.led_state.set_state(state, caption)

    def set_session(self, path: str) -> None:
        """显示当前会话目录（主窗口建好会话后调用）。"""
        self.lbl_session.setText(f"会话：{path}")
        self.lbl_session.setToolTip(path)

    def set_counters(self, samples: int, points: int) -> None:
        self.lbl_counters.setText(f"样本 {int(samples)} · 点云 {int(points):,} 点")

    def set_preview(self, pixmap: Optional[QPixmap]) -> None:
        """最近一帧彩色（由实现层把图像转成 QPixmap 后喂进来）。"""
        if pixmap is not None and not pixmap.isNull():
            self.view_color.set_pixmap(pixmap)

    def set_preview_status(self, text: str, level: str = "idle") -> None:
        self.view_color.set_status(text, level)

    # ============================================================ 演示数据
    def _load_demo(self) -> None:
        """灌一组合成点云：只为检查 3D 视图好不好用（不接相机、不写盘）。"""
        points, colors, ids = _demo_scene()
        self._demo_active = True
        self.cloud.set_cloud(points, colors, ids, fit=True, note="演示数据（合成）")
        self.cloud.set_color_mode(str(self.combo_color.currentData()))
        self._refresh_box_label()
        self.set_step("已载入演示点云：拖动 / 滚轮 / 双击适应，三种着色自己试 —— "
                      "这组数据不接相机、不写盘", "idle")

    # ============================================================ 小工具
    @staticmethod
    def _dspin(low: float, high: float, value: float, parent: QWidget,
               suffix: str) -> QDoubleSpinBox:
        spin = QDoubleSpinBox(parent)
        spin.setRange(low, high)
        spin.setValue(float(value))
        spin.setDecimals(2 if high <= 5.0 else 1)
        spin.setSuffix(suffix)
        spin.setFixedWidth(96)
        return spin


# ====================================================================== 演示场景
def _demo_scene() -> tuple:
    """合成一小片「地面 + 球」，按绕 Z 的扇区切成 3 个样本（相邻扇区故意重叠）。

    :returns: ``(points(N,3) 米, colors(N,3) uint8 原色, sample_ids(N,) int32)``
    """
    rng = np.random.default_rng(7)

    # 地面：±0.4m 方形，带一点点噪声（更像真点云）
    grid = np.linspace(-0.4, 0.4, 90)
    gx, gy = np.meshgrid(grid, grid)
    ground = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1)
    ground = ground + rng.normal(0.0, 0.0015, ground.shape)

    # 球：半径 0.12m，球心 (0, 0, 0.12) —— 用斐波那契球面点，分布均匀
    count = 12000
    index = np.arange(count) + 0.5
    phi = np.arccos(1.0 - 2.0 * index / count)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * index
    sphere = np.stack([np.sin(phi) * np.cos(theta),
                       np.sin(phi) * np.sin(theta),
                       np.cos(phi)], axis=1) * 0.12
    sphere[:, 2] += 0.12
    sphere = sphere + rng.normal(0.0, 0.0015, sphere.shape)

    points = np.concatenate([ground, sphere], axis=0)
    colors = np.zeros((points.shape[0], 3), dtype=np.uint8)
    colors[:ground.shape[0]] = (122, 106, 86)     # 地面：木色
    colors[ground.shape[0]:] = (172, 178, 190)    # 球：浅灰

    # 按绕 Z 方位角切 3 个「样本」（±60° 扇区 + 12° 重叠 —— 演示「不同颜色」）
    angle = np.degrees(np.arctan2(points[:, 1], points[:, 0]))
    ids = np.full(points.shape[0], -1, dtype=np.int32)
    for sample, centre in enumerate((-120.0, 0.0, 120.0)):
        delta = np.abs((angle - centre + 180.0) % 360.0 - 180.0)
        ids[(delta <= 72.0) & (ids < 0)] = sample
    keep = ids >= 0
    return points[keep], colors[keep], ids[keep]
