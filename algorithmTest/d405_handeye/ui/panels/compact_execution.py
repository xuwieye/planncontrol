"""Presentation-only simplification. All existing service/client motion checks remain in force."""
from PyQt5 import QtCore,QtWidgets
import math
from cleanbot_hardware.canfd_profile import MOTION_FREQUENCIES_HZ, transport_profile


class _ViewerDialog(QtWidgets.QDialog):
    """Non-modal container for the same view; closing/Esc only re-embeds it."""
    def __init__(self,owner):
        super().__init__(owner,QtCore.Qt.Window)
        self.owner=owner;self.setModal(False);self.setWindowTitle('⑧ 真机实时姿态 / 文件轨迹 / 限制点 · 只读大窗')
        self.setWindowFlag(QtCore.Qt.WindowMaximizeButtonHint,True)
        self.layout_box=QtWidgets.QVBoxLayout(self)
        row=QtWidgets.QHBoxLayout();self.layout_box.addLayout(row)
        self.restore_btn=QtWidgets.QPushButton('返回⑧内嵌（Esc）');self.restore_btn.clicked.connect(owner.restore_view)
        self.maximize_btn=QtWidgets.QPushButton('最大化 / 还原');self.maximize_btn.clicked.connect(self.toggle_maximize)
        self.stop_btn=QtWidgets.QPushButton('立即停止运动（保持动力）')
        self.stop_btn.setMinimumHeight(45)
        self.stop_btn.setStyleSheet('background:#be1727;color:white;font-weight:bold;padding:8px')
        self.stop_btn.setToolTip('调用⑧原有软件停止入口；不是物理急停。关闭大窗不会停止或恢复运动。')
        self.stop_btn.clicked.connect(owner.window.stop_btn.click)
        row.addWidget(self.restore_btn);row.addWidget(self.maximize_btn);row.addWidget(self.stop_btn,1)
        self.note=QtWidgets.QLabel('同一份实时反馈和轨迹；无额外SDK连接。关闭/Esc返回主页面，不停止或恢复任务。实体急停须可触达。')
        self.note.setWordWrap(True);self.layout_box.addWidget(self.note)

    def toggle_maximize(self):
        if self.isMaximized():self.showNormal()
        else:self.showMaximized()

    def reject(self):self.owner.restore_view()

    def closeEvent(self,event):
        self.owner.restore_view();event.accept()


class CompactExecution(QtWidgets.QWidget):
    def __init__(self,panel,legacy_body):
        super().__init__(panel)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding,QtWidgets.QSizePolicy.Expanding)
        self.panel=panel;self.window=w=panel.window
        self._setting_confirmation=False;self._request_blocked=False;self.direct_mode=True
        self.viewer_dialog=None
        self._canfd_speed_preview=None
        layout=QtWidgets.QVBoxLayout(self);layout.setContentsMargins(0,0,0,0)
        files=QtWidgets.QHBoxLayout()
        files.addWidget(QtWidgets.QLabel('轨迹'));files.addWidget(w.path,1);files.addWidget(w.import_btn)
        w.path.setReadOnly(True)
        w.import_btn.setText('导入…')
        w.import_btn.setToolTip('可选择⑥的 ik_report.json：自动解析同次检查绑定的关节程序；也可直接导入完整检查包内的 joint_program.json。导入不运动。')
        layout.addLayout(files)
        self.program_label=QtWidgets.QLabel();self.program_label.setWordWrap(True);layout.addWidget(self.program_label)
        scope=QtWidgets.QHBoxLayout();layout.addLayout(scope)
        scope.addWidget(QtWidgets.QLabel('普通执行范围'))
        self.execution_phase=QtWidgets.QComboBox()
        self.execution_phase.setToolTip('普通执行与时间规划共用此范围。选单段时从当前姿态检查进场，到所选段末点停稳。右侧三维视图仍显示原文件。')
        self.execution_phase.currentIndexChanged.connect(self.execution_phase_changed)
        self._phase_options_key=None
        scope.addWidget(self.execution_phase,1)
        layout.addWidget(w.joint_label)
        self.parameters=QtWidgets.QLabel(self);self.parameters.setWordWrap(True);self.parameters.hide()
        speeds=QtWidgets.QHBoxLayout()
        speeds.addWidget(QtWidgets.QLabel('轨迹速度（1–100%）'))
        self.requested_speed=QtWidgets.QSpinBox();self.requested_speed.setRange(1,100)
        self.requested_speed.setValue(w.speed.value());speeds.addWidget(self.requested_speed)
        self.speed_status=QtWidgets.QLabel();self.speed_status.setWordWrap(True);speeds.addWidget(self.speed_status,1)
        layout.addLayout(speeds)
        tcp_speeds=QtWidgets.QHBoxLayout()
        self.planned_tcp_speed=QtWidgets.QLabel();self.planned_tcp_speed.setWordWrap(True)
        self.actual_tcp_speed=QtWidgets.QLabel()
        self.actual_tcp_speed.setMinimumWidth(self.actual_tcp_speed.fontMetrics().horizontalAdvance('TCP 实际估算  0000.0 mm/s'))
        self.actual_tcp_speed.setToolTip('最近的真机关节角与关节速度，经绑定的机械臂模型和刷头 TCP 换算。反馈过期或执行结束时清空。')
        self.show_actual_tcp_speed('')
        tcp_speeds.addWidget(self.planned_tcp_speed,1);tcp_speeds.addWidget(self.actual_tcp_speed)
        layout.addLayout(tcp_speeds)
        self.requested_speed.setToolTip('直接采用此值作为API v（1–100）。改速清除本次确认；点击执行时后台重新检查。不修改控制器额定参数或示教器全局倍率。')
        modes=QtWidgets.QHBoxLayout();layout.addLayout(modes)
        modes.addWidget(QtWidgets.QLabel('执行方式'))
        self.motion_mode=QtWidgets.QComboBox()
        self.motion_mode.addItem('逐点停稳（原方式）','stop_at_points')
        self.motion_mode.addItem('整段连续（控制器程序）','controller_program')
        self.motion_mode.addItem('示教式连续（保留关节目标）','teach_replay')
        self.motion_mode.addItem('CANFD 流式（频率可选）','canfd_stream')
        self.motion_mode.addItem('分批连接（批末停稳）','connected_exact')
        self.motion_mode.setCurrentIndex(self.motion_mode.findData(w.service.config.execution_mode))
        modes.addWidget(self.motion_mode)
        modes.addWidget(QtWidgets.QLabel('交融 r（0–100%）'))
        self.blend_percent=QtWidgets.QSpinBox();self.blend_percent.setRange(0,100)
        self.blend_percent.setSuffix('%')
        self.execution_preferences=QtCore.QSettings(QtCore.QSettings.defaultFormat(),
            QtCore.QSettings.UserScope,'d405_handeye','d405_handeye')
        try:
            stored=self.execution_preferences.value('execution/blend_percent',w.service.config.blend_percent,type=int)
            if not 0<=stored<=100:stored=0
        except (TypeError,ValueError):stored=0
        w.service.set_blend_percent(stored)
        self.blend_percent.setValue(w.service.config.blend_percent);modes.addWidget(self.blend_percent)
        self.blend_percent.setToolTip('官方MoveJ交融半径百分比系数，整数0～100，不是毫米。整段连续的中间点使用；进场首点和整条末点r=0。分批方式另有批末停车。非零值允许略过中间点，原逐点检查不验证交融过渡。修改自动保存并取消本次确认；不发送设备指令。')
        self.blend_percent.valueChanged.connect(self.blend_changed)
        self.motion_note=QtWidgets.QLabel();self.motion_note.setWordWrap(True);modes.addWidget(self.motion_note,1)
        self.motion_mode.setToolTip('整段连续：一次预载全部目标，首点为进场停靠，其余中间点交融，整条末点停止；无64点批次停车。分批连接保留旧的批末停稳方式。目标和顺序不改；急转弯或关节分支跳变仍可能减速。')
        self.motion_mode.currentIndexChanged.connect(self.mode_changed)
        frequency_row=QtWidgets.QHBoxLayout();layout.addLayout(frequency_row)
        frequency_row.addWidget(QtWidgets.QLabel('CANFD 规划频率'))
        self.canfd_frequency=QtWidgets.QComboBox()
        for hz in MOTION_FREQUENCIES_HZ:
            self.canfd_frequency.addItem(f'{hz} Hz / {1000//hz} ms',hz)
        try:
            hz=self.execution_preferences.value('execution/canfd_frequency_hz',w.service.config.canfd_frequency_hz,type=int)
            if hz not in MOTION_FREQUENCIES_HZ:hz=200
        except (TypeError,ValueError):hz=200
        w.service.set_canfd_frequency(hz)
        self.canfd_frequency.setCurrentIndex(self.canfd_frequency.findData(hz))
        self.canfd_frequency.setToolTip('所选频率确定时间规划网格。开启插值时默认保持200 Hz高跟随发送，可勾选按所选频率实际发送。关掉插值后，每个周期只发一个原始点。')
        frequency_row.addWidget(self.canfd_frequency)
        self.canfd_interpolation=QtWidgets.QCheckBox('CANFD 点间插值')
        enabled=self.execution_preferences.value('execution/canfd_interpolate_points',
            w.service.config.canfd_interpolate_points,type=bool)
        w.service.set_canfd_interpolation(enabled)
        self.canfd_interpolation.setChecked(enabled)
        self.canfd_interpolation.setToolTip('关闭后从首点起每周期使用一个原始关节目标。'
            '任一点超过速度、加速度或jerk限制时整次拒绝下发。进场仍独立规划和检查。')
        self.canfd_interpolation.toggled.connect(self.interpolation_changed)
        frequency_row.addWidget(self.canfd_interpolation)
        self.canfd_low_follow=QtWidgets.QCheckBox('按所选频率实际发送（低跟随）')
        low_follow=self.execution_preferences.value('execution/canfd_low_follow',
            w.service.config.canfd_low_follow,type=bool)
        w.service.set_canfd_low_follow(low_follow)
        self.canfd_low_follow.setChecked(low_follow)
        self.canfd_low_follow.setToolTip('仅用于开启插值的10 / 50 Hz档。默认以200 Hz高跟随重采样同一条曲线，保留规划时长和原关节目标。勾选后实际以10 / 50 Hz低跟随发送，仍可能因跟踪偏差停止。')
        self.canfd_low_follow.toggled.connect(self.low_follow_changed)
        frequency_row.addWidget(self.canfd_low_follow)
        self.frequency_note=QtWidgets.QLabel();self.frequency_note.setWordWrap(True)
        frequency_row.addWidget(self.frequency_note,1)
        self.canfd_frequency.currentIndexChanged.connect(self.frequency_changed)
        from .canfd_observe import CanfdObserve
        self.canfd_observe=CanfdObserve(self)
        layout.addWidget(self.canfd_observe)
        ahead=QtWidgets.QHBoxLayout();layout.addLayout(ahead)
        ahead.addWidget(QtWidgets.QLabel('预规划窗口（秒）'))
        self.lookahead=QtWidgets.QDoubleSpinBox();self.lookahead.setRange(0,600);self.lookahead.setDecimals(2)
        self.lookahead.setSingleStep(.5);self.lookahead.setSpecialValueText('自动（每批≤64点）')
        try:
            stored=self.execution_preferences.value('execution/lookahead_s',w.service.config.lookahead_s,type=float)
            if not math.isfinite(stored) or not 0<=stored<=600:stored=0.
        except (TypeError,ValueError):stored=0.
        w.service.set_lookahead_s(stored);self.lookahead.setValue(w.service.config.lookahead_s)
        ahead.addWidget(self.lookahead)
        self.lookahead_note=QtWidgets.QLabel();self.lookahead_note.setWordWrap(True);ahead.addWidget(self.lookahead_note,1)
        self.lookahead.setToolTip('0保留原每批最多64点；非零按关节变化、API速度及读取到的速度/加速度估算缓存时长。每批至少2点（剩余仅1点除外），最多64点；批内提前连发，不逐点等到位。秒数不是发送间隔、精确运动时间或控制器内部前瞻参数。窗口太小会增加批次停顿，无法保证更顺滑。修改自动保存并取消本次确认。')
        self.lookahead.valueChanged.connect(self.lookahead_changed)
        timing=QtWidgets.QHBoxLayout();layout.addLayout(timing)
        self.time_plan_btn=QtWidgets.QPushButton('只改时间规划 / 保存（不运动）')
        timing.addWidget(self.time_plan_btn)
        self.plan_jerk_enabled=QtWidgets.QCheckBox('限制轨迹 jerk')
        self.plan_jerk_enabled.setChecked(w.service.config.canfd_plan_jerk_enabled)
        self.plan_jerk_enabled.setToolTip('仅用于普通 CANFD 点间插值。关闭后轨迹仍限制关节速度和加速度，进场仍使用下方 jerk 上限。')
        self.plan_jerk_enabled.toggled.connect(self.canfd_planning_options_changed)
        timing.addWidget(self.plan_jerk_enabled)
        timing.addWidget(QtWidgets.QLabel('规划 jerk（°/s³）'))
        self.plan_jerk=QtWidgets.QDoubleSpinBox();self.plan_jerk.setDecimals(1)
        self.plan_jerk.setRange(.1,1000000);self.plan_jerk.setValue(6000.)
        try:
            jerk=self.execution_preferences.value('execution/plan_jerk',w.service.config.plan_jerk_deg_s3,type=float)
            if not math.isfinite(jerk) or not .1<=jerk<=1e6:jerk=6000.
        except (TypeError,ValueError):jerk=6000.
        w.service.set_plan_jerk(jerk);self.plan_jerk.setValue(jerk)
        self.plan_jerk.valueChanged.connect(self.jerk_changed)
        self.plan_jerk.setToolTip('关节加速度的变化率。普通 CANFD 的有效限制等于此值 × 轨迹速度百分比。提高上限只会缩短受 jerk 限制的点间时间。')
        timing.addWidget(self.plan_jerk)
        self.timing_note=QtWidgets.QLabel('保留关节目标；单独导出时间文件，不改变当前执行方式。')
        self.timing_note.setWordWrap(True);timing.addWidget(self.timing_note,1)
        self.time_plan_btn.clicked.connect(self.prepare_time_plan)
        w.operator_opt_in.hide()
        review_row=QtWidgets.QHBoxLayout()
        self.prepare_btn=QtWidgets.QPushButton('检查路径并加载（不运动）',self)
        self.prepare_btn.clicked.connect(self.prepare)
        self.skip_sampled_path=QtWidgets.QCheckBox('关闭完整路径检查（本轨迹）',self)
        self.skip_sampled_path.setToolTip('使用当前步差配置下通过完整模型单点检查的关节解。勾选后跳过⑥的整条连线与插值碰撞扫描。')
        self.skip_sampled_path.toggled.connect(panel.set_skip_sampled_path)
        review_row.addWidget(self.prepare_btn)
        review_row.addWidget(self.skip_sampled_path)
        review_row.addStretch()
        layout.addLayout(review_row)
        self.prepare_btn.hide()
        self.skip_sampled_path.hide()
        self.sample_canfd_startup_geometry=QtWidgets.QCheckBox('⑧启动时采样检查进场和原始点直发路径')
        self.sample_canfd_startup_geometry.setChecked(w.service.config.canfd_sample_startup_geometry)
        self.sample_canfd_startup_geometry.setToolTip('关闭后，跳过进场中间几何和原始点直发连线的采样。进场端点、奇异位、窗口内设备和轨迹确认、关节限位及直发动态验算继续生效。')
        self.sample_canfd_startup_geometry.toggled.connect(self.canfd_planning_options_changed)
        layout.addWidget(self.sample_canfd_startup_geometry)
        self.confirm=QtWidgets.QCheckBox('确认本次运动：已核对设备反馈、进场及完整路径净空，实体急停可触达。')
        layout.addWidget(self.confirm)
        actions=QtWidgets.QHBoxLayout();actions.addWidget(w.execute_btn,1);actions.addWidget(w.stop_btn,1)
        layout.addLayout(actions);layout.addWidget(w.progress)
        from .force_execution_controls import ForceExecutionControls
        self.force_controls=ForceExecutionControls(self)
        self.force_profile=self.force_controls.profile
        force_toggle=QtWidgets.QCheckBox('展开真实力控擦拭（使用⑦标定配置）')
        layout.addWidget(force_toggle);layout.addWidget(self.force_controls);self.force_controls.hide()
        force_toggle.toggled.connect(self.force_controls.setVisible)
        self.reasons_btn=QtWidgets.QPushButton('打印当前不能执行的详细原因（不运动）',self)
        self.reasons_btn.clicked.connect(lambda:w.explain_execution())
        self.reasons_btn.setToolTip('只读当前界面和缓存：列出所有未满足条件、文件路径、速度来源及反馈，写入日志；不连接或控制设备。')
        self.reasons_btn.hide()
        self.details_btn=QtWidgets.QPushButton('展开详细参数 / 检查项 / 旧程序工具',self)
        self.details_btn.hide()
        self.details=QtWidgets.QWidget(self);details_layout=QtWidgets.QVBoxLayout(self.details)
        details_layout.setContentsMargins(0,0,0,0)
        details_layout.addWidget(legacy_body);self.details.hide()
        from ui.panels.live_robot_view import LiveRobotView
        self.viewer_slot=QtWidgets.QWidget(self)
        self.viewer_layout=QtWidgets.QVBoxLayout(self.viewer_slot);self.viewer_layout.setContentsMargins(0,0,0,0)
        self.viewer_slot.setSizePolicy(QtWidgets.QSizePolicy.Expanding,QtWidgets.QSizePolicy.Expanding)
        self.live_view=LiveRobotView(panel.data_root,w.service.settings,self.viewer_slot)
        self.live_view.tcp_speed_changed.connect(self.show_actual_tcp_speed)
        self.viewer_layout.addWidget(self.live_view,1);layout.addWidget(self.viewer_slot,1)
        self.live_view.detach_requested.connect(self.detach_view)
        self.detached_note=QtWidgets.QPushButton('三维窗口已独立显示；点击返回⑧内嵌',self.viewer_slot)
        self.detached_note.clicked.connect(self.restore_view);self.viewer_layout.addWidget(self.detached_note);self.detached_note.hide()
        self.log_toggle=QtWidgets.QToolButton(self);self.log_toggle.setText('展开执行日志（详细日志仍保存到文件）')
        self.log_toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.log_toggle.setArrowType(QtCore.Qt.RightArrow);self.log_toggle.setCheckable(True)
        layout.addWidget(self.log_toggle)
        self._log=QtWidgets.QPlainTextEdit();self._log.setReadOnly(True);self._log.setMaximumHeight(140)
        self._log.setMinimumHeight(80);self._log.setMaximumBlockCount(500);self._log.hide()
        layout.addWidget(self._log)
        self.log_toggle.toggled.connect(self._toggle_log)
        w.log_line.connect(self._log.appendPlainText)
        self.requested_speed.valueChanged.connect(self.speed_changed)
        self.requested_speed.editingFinished.connect(self.speed_edit_finished)
        self.confirm.toggled.connect(self.confirm_changed)
        for field in (w.station_confirm,w.air_confirm,w.identity_confirm,w.confirm):
            field.toggled.connect(self.sync_confirmation)
        w.compact=self
        self._host=panel.host;self._host.installEventFilter(self)
        self.sync()

    def _toggle_log(self,checked):
        self._log.setVisible(checked)
        self.log_toggle.setArrowType(QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow)
        self.log_toggle.setText('收起执行日志' if checked else '展开执行日志（详细日志仍保存到文件）')

    def detach_view(self):
        if self.viewer_dialog is None:self.viewer_dialog=_ViewerDialog(self)
        dialog=self.viewer_dialog
        if self.live_view.parentWidget() is not dialog:
            self.viewer_layout.removeWidget(self.live_view)
            dialog.layout_box.addWidget(self.live_view,1);self.live_view.show()
            self.detached_note.show();self.viewer_slot.setSizePolicy(QtWidgets.QSizePolicy.Expanding,QtWidgets.QSizePolicy.Maximum)
            self.live_view.expand_btn.setText('窗口已独立显示')
        dialog.stop_btn.setEnabled(self.window.stop_btn.isEnabled())
        screen=self.screen() or QtWidgets.QApplication.primaryScreen()
        if screen is not None:dialog.setGeometry(screen.availableGeometry().adjusted(20,20,-20,-20))
        dialog.showMaximized();dialog.raise_();dialog.activateWindow()

    def restore_view(self):
        dialog=self.viewer_dialog
        if dialog is None:return
        if self.live_view.parentWidget() is dialog:
            dialog.layout_box.removeWidget(self.live_view)
            self.live_view.setParent(self.viewer_slot);self.viewer_layout.insertWidget(0,self.live_view,1)
            self.viewer_slot.setSizePolicy(QtWidgets.QSizePolicy.Expanding,QtWidgets.QSizePolicy.Expanding)
            self.detached_note.hide();self.live_view.expand_btn.setText('独立大窗 / 最大化');self.live_view.show()
        dialog.hide()

    def eventFilter(self,watched,event):
        # Reparent before the host's normal shutdown/disconnect/deferred deletion.
        # No connection, motion, stop, or resume is caused by this window action.
        if watched is self._host and event.type()==QtCore.QEvent.Close:self.restore_view()
        return super().eventFilter(watched,event)

    def _details(self,checked):
        self.details.hide()  # Retired; old details cannot be re-exposed.

    def speed_changed(self,value):
        w=self.window
        # Preserve the request, never silently clamp a high number and run at a different speed.
        w.invalidate()
        self._request_blocked=not 1<=value<=100
        if not self._request_blocked:w.speed.setValue(value)
        w.update_buttons()

    def mode_changed(self,*_):
        w=self.window
        try:
            if self.panel.owns_controller:raise ValueError('任务未结束，不能改变当前执行方式')
            w.service.set_execution_mode(self.motion_mode.currentData());w.confirm.setChecked(False)
            self.confirm.setChecked(False)
            w.progress.setText('执行方式已改变；本次授权已取消。选择方式/速度不会运动，点击执行后重新检查。')
        except Exception as error:
            self.motion_mode.blockSignals(True)
            self.motion_mode.setCurrentIndex(self.motion_mode.findData(w.service.config.execution_mode))
            self.motion_mode.blockSignals(False);w.failure('执行方式',str(error))
        w.update_buttons()

    def jerk_changed(self,value):
        w=self.window
        try:
            w.service.set_plan_jerk(value);w.invalidate()
            self.execution_preferences.setValue('execution/plan_jerk',value);self.execution_preferences.sync()
        except Exception as error:
            old=self.plan_jerk.blockSignals(True);self.plan_jerk.setValue(w.service.config.plan_jerk_deg_s3)
            self.plan_jerk.blockSignals(old);w.failure('规划jerk',str(error))
        w.update_buttons()

    def canfd_planning_options_changed(self,*_):
        w=self.window
        try:
            if self.panel.owns_controller:raise ValueError('任务未结束，不能改变 CANFD 检查或规划设置')
            w.service.set_canfd_planning_options(jerk_enabled=self.plan_jerk_enabled.isChecked(),
                sample_startup_geometry=self.sample_canfd_startup_geometry.isChecked())
            w.invalidate()
        except Exception as error:
            cfg=w.service.config
            with QtCore.QSignalBlocker(self.plan_jerk_enabled),QtCore.QSignalBlocker(self.sample_canfd_startup_geometry):
                self.plan_jerk_enabled.setChecked(cfg.canfd_plan_jerk_enabled)
                self.sample_canfd_startup_geometry.setChecked(cfg.canfd_sample_startup_geometry)
            w.failure('CANFD规划设置',str(error))
        w.update_buttons()

    def frequency_changed(self,*unused):
        w=self.window
        try:
            if self.panel.owns_controller:raise ValueError('任务未结束，不能改变发送频率')
            hz=self.canfd_frequency.currentData()
            w.service.set_canfd_frequency(hz);w.invalidate()
            self.execution_preferences.setValue('execution/canfd_frequency_hz',hz)
            self.execution_preferences.sync()
            w.progress.setText(f'CANFD频率已设置为{hz}Hz；本次确认已清除，未发送运动。')
        except Exception as error:
            old=self.canfd_frequency.blockSignals(True)
            self.canfd_frequency.setCurrentIndex(self.canfd_frequency.findData(w.service.config.canfd_frequency_hz))
            self.canfd_frequency.blockSignals(old);w.failure('CANFD频率',str(error))
        w.update_buttons()

    def interpolation_changed(self,enabled):
        w=self.window
        try:
            if self.panel.owns_controller:raise ValueError('任务未结束，不能改变CANFD点间插值')
            w.service.set_canfd_interpolation(enabled);w.invalidate()
            self.execution_preferences.setValue('execution/canfd_interpolate_points',enabled)
            self.execution_preferences.sync()
            w.progress.setText(f'CANFD点间插值已{"开启" if enabled else "关闭"}；本次确认已清除。')
        except Exception as error:
            with QtCore.QSignalBlocker(self.canfd_interpolation):
                self.canfd_interpolation.setChecked(w.service.config.canfd_interpolate_points)
            w.failure('CANFD点间插值',str(error))
        w.update_buttons()

    def low_follow_changed(self,enabled):
        w=self.window
        try:
            if self.panel.owns_controller:raise ValueError('任务未结束，不能改变CANFD发送频率')
            w.service.set_canfd_low_follow(enabled);w.invalidate()
            self.execution_preferences.setValue('execution/canfd_low_follow',enabled)
            self.execution_preferences.sync()
        except Exception as error:
            with QtCore.QSignalBlocker(self.canfd_low_follow):
                self.canfd_low_follow.setChecked(w.service.config.canfd_low_follow)
            w.failure('CANFD发送方式',str(error))
        w.update_buttons()

    def confirm_changed(self,checked):
        w=self.window;self._setting_confirmation=True
        try:
            # This single explicit operator acknowledgement replaces repeated visible checkboxes.
            # It does not set any program review, precheck, collision or speed approval flags.
            w.station_confirm.setChecked(checked)
            air=bool(w.service.program and w.service.program.get('schema')=='cleanbot.hardware_air_run.v1')
            w.air_confirm.setChecked(checked if air else False)
            w.identity_confirm.setChecked(checked)
            w.confirm.setChecked(checked)
        finally:self._setting_confirmation=False
        w.update_buttons()

    def blend_changed(self,value):
        w=self.window
        try:
            if self.panel.owns_controller:raise ValueError('任务未结束，不能改变交融参数')
            w.service.set_blend_percent(value)
            w.invalidate()
            self.execution_preferences.setValue('execution/blend_percent',value)
            self.execution_preferences.sync()
            if self.execution_preferences.status()!=QtCore.QSettings.NoError:
                raise ValueError('交融参数已应用到本次界面，但保存失败；请检查用户配置目录权限')
            w.progress.setText(f'交融r={value}%已保存；首点/每批末点仍r=0。'+
                ('非零交融允许略过中间点，原逐点检查不验证交融过渡。' if value else '零交融，不要求切角。'))
        except Exception as error:
            old=self.blend_percent.blockSignals(True)
            self.blend_percent.setValue(w.service.config.blend_percent);self.blend_percent.blockSignals(old)
            w.failure('交融参数',str(error))
        w.update_buttons()

    def speed_edit_finished(self):
        w=self.window
        if self._request_blocked:
            w.explain_execution(trigger='速度编辑完成但未放行')

    def lookahead_changed(self,value):
        w=self.window
        try:
            if self.panel.owns_controller:raise ValueError('任务未结束，不能改变预规划窗口')
            w.service.set_lookahead_s(value);w.invalidate()
            self.execution_preferences.setValue('execution/lookahead_s',value);self.execution_preferences.sync()
            if self.execution_preferences.status()!=QtCore.QSettings.NoError:
                raise ValueError('预规划窗口已应用，但保存失败；请检查用户配置目录权限')
            w.progress.setText(('预规划窗口已保存：估算'+f'{value:g}秒，最多64点。' if value else
                '预规划窗口已保存：自动按每批最多64点。')+'批内提前连发；不是点间等待，批次边界仍停稳。')
        except Exception as error:
            old=self.lookahead.blockSignals(True);self.lookahead.setValue(w.service.config.lookahead_s)
            self.lookahead.blockSignals(old);w.failure('预规划窗口',str(error))
        w.update_buttons()

    def prepare_time_plan(self):
        w=self.window
        if self.panel.owns_controller:return
        try:
            w.configure();w.invalidate();jerk=self.plan_jerk.value()
            continuous=w.service.config.execution_mode in ('teach_replay','canfd_stream')
            if w.service.config.execution_mode=='canfd_stream':
                self._canfd_speed_preview=None
            selection=w.service.execution_selection
            w.submit('连续曲线规划' if continuous else '时间规划',
                lambda:w.service.prepare_time_plan(jerk_deg_s3=jerk,continuous=continuous,expected_selection=selection))
        except Exception as error:w.failure('时间规划',str(error))

    def show_canfd_speed_preview(self, data):
        self._canfd_speed_preview=data
        self.sync()

    def show_actual_tcp_speed(self, text):
        self.actual_tcp_speed.setText('TCP 实际估算  '+(text or '— mm/s'))

    def _canfd_speed_text(self, request, hz, send_hz, interpolate):
        service=self.window.service
        data=self._canfd_speed_preview
        jerk=(self.plan_jerk.value() if not interpolate or service.config.canfd_plan_jerk_enabled else None)
        if (not data or data['source_program_sha256']!=service.digest
                or data.get('phase_index')!=service.execution_phase_index
                or data['plan_jerk_deg_s3']!=jerk):
            return 'TCP 规划 — mm/s（预计算或执行规划后显示）'
        speed=data['planned_tcp_speed']
        if ((speed['speed_percent'],data['reference_frequency_hz'],speed['frequency_hz'],speed['interpolate_points'])
                != (request,hz,send_hz,interpolate)):
            return 'TCP 规划 — mm/s（请按当前设置重新规划）'
        if speed['mean_mm_s'] is None:
            return 'TCP 规划 — mm/s（当前范围只有一个目标）'
        return (f'TCP 规划平均 {speed["mean_mm_s"]:.2f} mm/s，最高周期均速 '
                f'{speed["max_period_average_mm_s"]:.2f} mm/s。')

    def sync_confirmation(self,*_):
        if self._setting_confirmation:return
        w=self.window
        air=bool(w.service.program and w.service.program.get('schema')=='cleanbot.hardware_air_run.v1')
        checked=(w.station_confirm.isChecked() and w.identity_confirm.isChecked() and w.confirm.isChecked()
                 and (not air or w.air_confirm.isChecked()))
        old=self.confirm.blockSignals(True);self.confirm.setChecked(checked);self.confirm.blockSignals(old)

    def prepare(self):
        pending=self.panel.pending_ik
        if pending is not None and pending['worker'] is not None:
            self.panel.request_stop()
            self.prepare_btn.setEnabled(False)
            return
        if self.panel.owns_controller:return
        if (pending is not None or getattr(self.panel,'pending_geometry',None) is not None) and self.window.service.program is None:
            self.panel.audit_pending();return
        if self._request_blocked:
            self.window.progress.setText('速度申请未应用；请查看详细日志。此次未下发运动。')
            self.window.explain_execution('预检',trigger='准备检查时速度申请未应用');return
        self.window.precheck()

    def execution_phase_changed(self,_):
        w=self.window
        try:
            if self.panel.owns_controller or (hasattr(w,'peer_busy') and w.peer_busy()):
                raise ValueError('任务未结束，不能改变普通执行范围')
            w.service.set_execution_phase(self.execution_phase.currentData())
            w.invalidate()
            w.progress.setText('普通执行范围已改变，请重新确认现场与进场路径。')
        except Exception as error:w.failure('普通执行范围',str(error))
        w.update_buttons()

    def _sync_execution_phases(self,program):
        w=self.window;service=w.service;combo=self.execution_phase
        editor=bool(program and program.get('schema')=='cleanbot.editor_joint_program.v1')
        key=(service.path,service.digest,editor)
        blocked=combo.blockSignals(True)
        try:
            if key!=self._phase_options_key:
                combo.clear();combo.addItem('整条轨迹',None)
                if editor:
                    for index,phase in enumerate(program['phases']):
                        combo.addItem(f'第 {index+1} 段 · {phase["name"]} · {len(phase["waypoints_deg"])} 点',index)
                self._phase_options_key=key
            index=service.execution_phase_index
            combo.setCurrentIndex(0 if index is None else combo.findData(index))
        finally:combo.blockSignals(blocked)
        combo.setEnabled(editor and not self.panel.owns_controller and not (hasattr(w,'peer_busy') and w.peer_busy()))
        if editor:
            if index is None:w.execute_btn.setText(program['display_name'])
            else:
                count=len(program['phases'][index]['waypoints_deg'])
                w.execute_btn.setText(f'执行第 {index+1} 段（{count} 点，段末停稳）')

    def sync(self):
        if hasattr(self,'force_controls'):self.force_controls.sync()
        self.canfd_observe.sync()
        w=self.window;idle=not w.normal_busy;program=w.service.program
        pending=self.panel.pending_ik if program is None else None
        self._sync_execution_phases(program)
        if self.viewer_dialog is not None:self.viewer_dialog.stop_btn.setEnabled(w.stop_btn.isEnabled())
        if pending is None:
            self.live_view.configure(w.service.path,program,w.service.settings,w.service.digest)
        else:
            self.live_view.configure(pending['path'],pending['view'],w.service.settings)
        request=self.requested_speed.value()
        self._request_blocked=(not 1<=request<=100 or request!=w.speed.value())
        ready=not self._request_blocked
        if not ready:
            self.speed_status.setText(f'API速度{request}%尚未应用到执行配置。点“打印详细原因”查看；不会按不同速度静默执行。')
            self.speed_status.setStyleSheet('color:#b51621')
            w.check_btn.setEnabled(False);w.execute_btn.setEnabled(False)
            if self._request_blocked:w.move_start_btn.setEnabled(False)
        else:
            self.speed_status.setText(f'API v={request}%；点击执行后自动检查，通过才运动。' if program or pending else '请从⑥发送轨迹。')
            self.speed_status.setStyleSheet('color:#56616f')
        settings=w.service.settings;tcp=settings['tool_tcp_mm_deg'];g=settings['tool_geometry_mm']
        self.motion_mode.setEnabled(idle and not w.service.busy)
        streaming=w.service.config.execution_mode=='canfd_stream'
        interpolating=w.service.config.canfd_interpolate_points
        sample_geometry=w.service.config.canfd_sample_startup_geometry
        self.plan_jerk_enabled.setVisible(streaming and interpolating)
        self.plan_jerk_enabled.setEnabled(idle and not w.service.busy)
        self.sample_canfd_startup_geometry.setVisible(streaming)
        self.sample_canfd_startup_geometry.setEnabled(idle and not w.service.busy)
        hz=w.service.config.canfd_frequency_hz;ms=1000//hz
        transport=transport_profile(w.service.config)
        send_hz=transport['frequency_hz'];send_ms=1000//send_hz
        follow_name=transport['follow_name']
        self.planned_tcp_speed.setVisible(streaming)
        self.actual_tcp_speed.setVisible(streaming)
        if streaming:
            self.planned_tcp_speed.setText(self._canfd_speed_text(request,hz,send_hz,interpolating))
        self.canfd_frequency.setEnabled(idle and not w.service.busy and streaming)
        self.canfd_interpolation.setEnabled(idle and not w.service.busy and streaming)
        self.canfd_low_follow.setEnabled(idle and not w.service.busy and streaming and interpolating and hz!=200)
        self.canfd_low_follow.setVisible(streaming and interpolating and hz!=200)
        self.frequency_note.setText(f'规划 {hz} Hz，实际发送 {send_hz} Hz（{follow_name}）。'+
            ('低跟随可能滞后并触发跟踪偏差停止。' if not transport['follow'] else ''))
        teaching=w.service.config.execution_mode in ('teach_replay','canfd_stream')
        whole=w.service.config.execution_mode in ('controller_program','teach_replay')
        if whole and ready and program:
            self.speed_status.setText((f'时间规划比例={request}%；控制器复现倍率100%，比例只应用一次。' if teaching else
                f'程序运行倍率={request}%；路点速度100%，所选倍率仅应用一次。'))
        self.requested_speed.setToolTip(
            'CANFD插值按比例缩放各轴速度、加速度和jerk上限。直发按固定周期，并以该比例检查上限。'
            'TCP参考速度来自绑定模型的正解计算。' if streaming else
            '整段连续使用程序运行倍率1–100%，程序内节点速度100%；其余方式使用相应执行接口的速度比例。'
            '改值取消本次确认，不发送设备指令。')
        continuous=w.service.config.execution_mode in ('connected_exact','controller_program')
        blend=w.service.config.blend_percent
        self.blend_percent.setEnabled(idle and not w.service.busy and continuous and not teaching)
        self.lookahead.setEnabled(idle and not w.service.busy and continuous and not whole)
        window=w.service.config.lookahead_s
        self.lookahead_note.setText(('整段完整预载；无主机时间窗口、64点分批停车或逐点等待。' if whole else ((f'按估算{window:g}秒提前缓存；' if window else '按每批最多64点提前缓存；')+
            '每批≤64点，批内提前连发，批末停稳。小窗口可能增加停顿。') if continuous else
            '仅分批连接使用；逐点停稳不使用预规划窗口。'))
        self.motion_note.setText(((f'中间点r={blend}%；进场首点/整条末点r=0。' if whole else f'批内r={blend}%；首点/每批末点r=0。')+
            ('允许略过中间点；原逐点检查不验证交融过渡。' if blend else 'r=0仍可能逐点停稳。')) if continuous else
            '每点停稳，连续3次反馈确认；不使用交融。')
        if teaching:
            self.motion_note.setText('共享切向五次C2曲线，5ms整段复现；全部原目标保留，首末停稳；不使用MoveJ交融r。')
            self.lookahead_note.setText('先完整规划、检查新曲线并预载控制器；主机不做5ms实时发点，准备完成后才运动。')
        if streaming and ready:
            if interpolating:
                jerk_text=(f'轨迹 jerk 上限 {self.plan_jerk.value()*request/100:g} °/s³。'
                           if w.service.config.canfd_plan_jerk_enabled else '轨迹 jerk 上限已关闭。')
                self.speed_status.setText(f'关节时间规划 {request}%。'+jerk_text)
                self.motion_note.setText(f'五次C2曲线按{ms}ms规划 → 每{send_ms}ms发送 → CANFD{follow_name}。原关节目标保留，末点停稳。')
                self.lookahead_note.setText('每次重新规划，不读写缓存、不逐样本检查内部曲线。'+
                    ('启动时采样检查实际姿态到首点。' if sample_geometry else '进场几何仅查两端。'))
            else:
                self.speed_status.setText(f'直发按 {request}%核对关节动态上限，每 {ms} ms 发一个原始点。')
                self.motion_note.setText(f'原始关节点 → 每{ms}ms一个 → 官方CANFD{follow_name}；首点前仍单独规划进场，末点停稳。')
                self.lookahead_note.setText('执行前检查直发动态上限。'+('采样检查进场和原目标间路径。' if sample_geometry
                    else '进场几何仅查两端，原目标间路径不做采样。'))
        self.time_plan_btn.setText(('预计算插值 / 保存结果（不运动）' if interpolating else
            '检查原始点直发条件（不运动）') if streaming else
            '连续曲线规划 / 导出（不运动）' if teaching else '只改时间规划 / 保存（不运动）')
        self.timing_note.setText(('TCP 参考速度含所选范围内的段间过渡，不含进场和停稳等待。最高值为同一发送周期的均速。' if interpolating else
            '显示原目标间 TCP 参考速度并核对关节动态上限。') if streaming else
            '保留关节目标；单独导出时间文件，不改变当前执行方式。')
        self.live_view.motion_note.setText((f'{"整段连续" if whole else "分批连接"} r={blend}%：黄色点是文件目标，未逐点实测验收；绿色仅为反馈验证的终点。'+
            ('非零交融可能略过黄色点。' if blend else '')) if continuous else '')
        self.live_view.motion_note.setVisible(continuous)
        self.confirm.setText('确认本次运动：已核对设备反馈、进场及完整路径净空，实体急停可触达。'+
            ('本次启动几何采样已关闭。' if streaming and not sample_geometry else '')+
            ('普通执行的非零交融允许略过中间点。' if continuous and blend else ''))
        if teaching:
            self.live_view.motion_note.setText('示教式连续：黄色为原目标，曲线重新采样检查；实际跟踪由真机反馈显示，未逐点认证物理到达。')
            self.live_view.motion_note.show()
        if streaming:
            self.live_view.motion_note.setText(f'CANFD 实际发送 {send_hz} Hz · {follow_name}：黄色为原目标，机械臂模型来自实际UDP反馈；周期异常或反馈超时停止，不自动续发。')
        self.parameters.setText(f'共享①连接 · TCP {tcp[:3]} mm / {tcp[3:]}° · '
            f'刷杆Ø{g["shaft_diameter"]:g} / 刷头Ø{g["head_diameter"]:g} / 总长{g["total_length"]:g} mm\n'+
            (f'文件记录的生成站位 ΔX/ΔY/Δyaw={program["base_xyyaw_mm_deg"]}（mm/°）；不在⑧二次补偿，须现场核对。' if program else
             '执行直接使用文件中已生成的Base关节轨迹；⑧不另填或叠加Base位移。'))
        self.requested_speed.setEnabled(idle)
        self.time_plan_btn.setEnabled(bool(idle and not w.service.busy and program and w.service.path))
        self.plan_jerk.setEnabled(idle and not w.service.busy)
        if pending is not None:
            status='完整路径检查已关闭' if pending['skip_sampled_path'] else '完整路径检查仅手动启动'
            self.program_label.setText(f'⑥逆解预览 · {pending["points"]} 点 · {status}')
            result=self.panel.host.authoring_panel.ik_panel.result or {}
            cloud=result.get('point_cloud_review',{}).get('status')
            if pending['worker'] is not None:
                self.prepare_btn.setText('取消离线路径检查')
            elif pending['skip_sampled_path']:
                self.prepare_btn.setText('加载关节程序（不运动）')
            else:
                self.prepare_btn.setText('检查配准点云并加载（不运动）' if cloud in ('pending','failed') else '检查路径并加载（不运动）')
        else:
            self.program_label.setText(('当前：'+program.get('display_name','已导入关节程序')+'；只执行当前文件，不自动追加动作。') if program else '当前没有可执行程序；不自动加载旧45点轨迹。')
            self.prepare_btn.setText('到⑥编辑 / 逆解（不运动）' if program is None else '执行前检查（不运动）')
        can_skip=pending is not None and self.panel.can_skip_sampled_path()
        skip=can_skip and pending['skip_sampled_path']
        self.skip_sampled_path.setVisible(pending is not None)
        self.skip_sampled_path.setEnabled(idle and can_skip)
        with QtCore.QSignalBlocker(self.skip_sampled_path):
            self.skip_sampled_path.setChecked(skip)
        self.confirm.setEnabled(idle and (program is not None or skip) and w.service.client is not None)
        checking=pending is not None and pending['worker'] is not None
        self.prepare_btn.setVisible(pending is not None)
        self.prepare_btn.setEnabled((checking and not pending['worker'].isInterruptionRequested())
            or (idle and (pending is not None or program is not None or getattr(self.panel,'pending_geometry',None) is not None)))
        self.sync_confirmation()
        air=bool(program and program.get('schema')=='cleanbot.hardware_air_run.v1')
        acknowledged=(w.station_confirm.isChecked() and w.identity_confirm.isChecked() and w.confirm.isChecked()
            and (not air or w.air_confirm.isChecked()))
        guard=getattr(w,'operation_guard',None)
        reason=guard() if guard is not None and w.service.client is not None else ''
        if pending is not None:
            w.execute_btn.setText(f'执行整条轨迹（{pending["points"]} 点）')
        w.execute_btn.setEnabled(bool(idle and ready and (skip or (program and w.service.path)) and w.service.client is not None
            and acknowledged and not reason))
        scope_text=('仅执行本次所选段，从当前姿态进场，到该段末点停稳。' if w.service.execution_phase_index is not None else '')
        w.execute_btn.setToolTip(reason or ('先手动检查路径，或为本轨迹关闭完整路径检查。'
            if pending is not None and not skip else scope_text+'本次点击会核对文件、实际起点、控制器报警/限位和反馈。'))
