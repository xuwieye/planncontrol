"""Offline wiping draft and operator-started real read-only commissioning."""
from PyQt5 import QtCore,QtWidgets
from cleanbot_hardware.force_wiping import WipingSettings


class ForceWipingPanel(QtWidgets.QWidget):
    def __init__(self,owner):
        super().__init__(owner);self.owner=owner;self.window=owner.window
        service=self.window.service;self.source_path=service.path;self.digest=service.digest
        program=service.program or {};outer=QtWidgets.QVBoxLayout(self)
        splitter=QtWidgets.QSplitter(QtCore.Qt.Horizontal);outer.addWidget(splitter,1)
        scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True);scroll.setMinimumWidth(320);scroll.setMaximumWidth(450)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        settings_page=QtWidgets.QWidget();layout=QtWidgets.QVBoxLayout(settings_page);scroll.setWidget(settings_page)
        layout.setAlignment(QtCore.Qt.AlignTop)
        splitter.addWidget(scroll)
        from ui.panels.force_wiping_view import WipingVisualization
        self.visual=WipingVisualization(self);splitter.addWidget(self.visual);splitter.setSizes([380,1020])
        note=QtWidgets.QLabel('本页集中真实标定补偿、只读采集验证和轨迹参考；⑧可选规划式MoveL或关节力位高频透传。工具Z使用官方力跟踪模式，由控制器进行力位补偿；其余轴可选弹簧模式。接口不开放自定义质量、阻尼、刚度。须先完成真实标定与补偿验证；力补偿会改变实际位姿，原关节目标作为参考。')
        note.setWordWrap(True);layout.addWidget(note)
        self.source=source=QtWidgets.QPlainTextEdit();source.setReadOnly(True);source.setMaximumHeight(120)
        geometry=program if program else service.settings
        source.setPlainText(('当前源：'+str(self.source_path) if self.source_path else '未导入轨迹（不影响真实六维力采集）')+
            '\n配置刷头TCP：'+str(geometry.get('tool_tcp_mm_deg'))+' mm/°\n配置工具尺寸：'+str(geometry.get('tool_geometry_mm'))+
            '\n以上为轨迹配置，控制器活动工具以采集报告为准。')
        layout.addWidget(source)
        form=QtWidgets.QFormLayout();form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapAllRows);layout.addLayout(form)
        self.force=QtWidgets.QDoubleSpinBox();self.force.setRange(.1,999.9);self.force.setDecimals(1)
        self.force.setSuffix(' N');self.force.setValue(5.)
        self.force.setToolTip('输入正的接触力大小，期望带符号Fz由独立实测反力方向给出。5N为待验证候选值；输入范围不是机械臂或工具额定力范围。')
        form.addRow('目标接触力大小（正数）',self.force)
        self.sign=QtWidgets.QComboBox();self.sign.addItem('工具 +Z（须实测力方向）',1);self.sign.addItem('工具 −Z（须实测力方向）',-1)
        form.addRow('SDK下发施压力方向',self.sign)
        self.measured_sign=QtWidgets.QComboBox()
        self.measured_sign.addItem('沿用旧行为：与SDK方向同号',None)
        self.measured_sign.addItem('实测接触反力为工具 +Z',1)
        self.measured_sign.addItem('实测接触反力为工具 −Z',-1)
        form.addRow('实测接触反力方向',self.measured_sign)
        self.axis_profile=QtWidgets.QComboBox()
        self.axis_profile.addItem('Z恒力，其余五轴按轨迹运动','z_force_other_motion')
        self.axis_profile.addItem('工具Z力跟踪，其余五轴弹簧','z_force_other_spring')
        self.axis_profile.addItem('XY运动、Z力跟踪、旋转三轴弹簧（截图）','xy_motion_z_force_rotation_spring')
        self.axis_profile.addItem('原曲面模式：姿态自适应 / 姿态跟随','legacy')
        form.addRow('六轴控制方案',self.axis_profile)
        self.adaptive=QtWidgets.QComboBox();self.adaptive.addItem('模式8 · 恒力 + 姿态随曲面自适应',True)
        self.adaptive.addItem('模式4 · 恒力，姿态按轨迹参考',False);form.addRow('曲面贴合',self.adaptive)
        for combo in (self.sign,self.measured_sign,self.adaptive,self.axis_profile):
            combo.setMinimumContentsLength(10)
            combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.normal_speed=QtWidgets.QDoubleSpinBox();self.normal_speed.setRange(.1,1000.);self.normal_speed.setDecimals(1)
        self.normal_speed.setSuffix(' mm/s');self.normal_speed.setValue(5.)
        self.normal_speed.setToolTip('力控补偿轴速度草案，作用于开启力控的轴；不是沿轨迹擦拭速度，未验证实机上限。')
        form.addRow('力控补偿线速度草案',self.normal_speed)
        self.angular_speed=QtWidgets.QDoubleSpinBox();self.angular_speed.setRange(.1,360.);self.angular_speed.setDecimals(1)
        self.angular_speed.setSuffix(' °/s');self.angular_speed.setValue(5.)
        self.angular_speed.setToolTip('API参数草案。模式8会忽略Rx/Ry/Rz的单独模式设置，不将此数值当作已验证的姿态自适应限幅。')
        form.addRow('力控补偿角速度草案',self.angular_speed)
        self.mode_details=QtWidgets.QLabel();self.mode_details.setWordWrap(True)
        self.mode_details.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(self.mode_details)
        spring_note=QtWidgets.QLabel('弹簧模式使用控制器内部参数；本页不把期望力当作刚度，也不伪设质量/阻尼/刚度。纯弹簧轴是否跟随移动参考，须按固件在测试板核实。')
        spring_note.setWordWrap(True);layout.addWidget(spring_note)
        phase_hint=QtWidgets.QLabel('选择接触擦拭段（不默认勾选；进场、转场、退场必须分开）：')
        phase_hint.setWordWrap(True);layout.addWidget(phase_hint)
        self.phases=QtWidgets.QListWidget();self.phases.setMaximumHeight(150);layout.addWidget(self.phases)
        for sid,phase in enumerate(program.get('phases',[])):
            item=QtWidgets.QListWidgetItem(f'{sid+1}. {phase["name"]} · {len(phase["waypoints_deg"])}点')
            item.setData(QtCore.Qt.UserRole,sid);item.setFlags(item.flags()|QtCore.Qt.ItemIsUserCheckable)
            item.setCheckState(QtCore.Qt.Unchecked);self.phases.addItem(item)
        self.status=QtWidgets.QLabel('待验证：六维力标定、工具重量/重心补偿、控制器TCP、力方向、模式8固件支持、最大力/位移/倾角及接触退出。方案不能导入普通执行按钮。')
        self.status.setWordWrap(True);layout.addWidget(self.status)
        self.export_btn=QtWidgets.QPushButton('生成擦拭准备方案 / 保存（不运动）');layout.addWidget(self.export_btn)
        self.export_btn.setEnabled(program.get('schema')=='cleanbot.editor_joint_program.v1')
        self.export_btn.clicked.connect(self.prepare)
        self._visual_delay=QtCore.QTimer(self);self._visual_delay.setSingleShot(True);self._visual_delay.setInterval(160)
        self._visual_delay.timeout.connect(self.update_visual)
        for field in (self.force,self.normal_speed,self.angular_speed):field.valueChanged.connect(self.parameters_changed)
        self.sign.currentIndexChanged.connect(self.parameters_changed)
        self.measured_sign.currentIndexChanged.connect(self.parameters_changed)
        self.adaptive.currentIndexChanged.connect(self.parameters_changed)
        self.axis_profile.currentIndexChanged.connect(self.parameters_changed)
        self.phases.itemChanged.connect(self.parameters_changed)
        self.update_mode_details()

    def current_settings(self):
        return WipingSettings(target_force_n=self.force.value(),adaptive_posture=self.adaptive.currentData(),
            tool_z_sign=self.sign.currentData(),normal_velocity_mm_s=self.normal_speed.value(),
            angular_velocity_deg_s=self.angular_speed.value(),axis_profile=self.axis_profile.currentData(),
            measured_force_z_sign=self.measured_sign.currentData())

    def apply_settings(self,values):
        """Display a saved tool/profile without changing it or issuing device I/O."""
        settings=WipingSettings(**values);settings.validate()
        self.force.setValue(settings.target_force_n)
        for field,value in ((self.sign,settings.tool_z_sign),(self.measured_sign,settings.measured_force_z_sign),
                (self.axis_profile,settings.axis_profile),(self.adaptive,settings.adaptive_posture)):
            field.setCurrentIndex(field.findData(value))
        self.normal_speed.setValue(settings.normal_velocity_mm_s)
        self.angular_speed.setValue(settings.angular_velocity_deg_s)
        self.update_mode_details()

    def contact_indices(self):
        return [self.phases.item(i).data(QtCore.Qt.UserRole) for i in range(self.phases.count())
            if self.phases.item(i).checkState()==QtCore.Qt.Checked]

    def parameters_changed(self,*_):
        self.visual.clear_reference('参数/接触段已改变，请重新生成擦拭准备方案；实测力：无')
        self.update_mode_details()
        compact=getattr(self.owner.host.trajectory_panel,'compact',None)
        if compact is not None:compact.confirm.setChecked(False)
        self._visual_delay.start()

    def update_mode_details(self):
        self.refresh_mode_controls()
        try:
            settings=self.current_settings();p=settings.sdk_parameters()
            self.mode_details.setText('工具坐标系（mode=1） · X/Y/Z/Rx/Ry/Rz\n'
                'control_mode = '+str(p['control_mode'])+'（2弹簧 / 3运动 / 4力跟踪 / 8自适应）\n'
                'SDK下发 desired_force = '+str(p['desired_force'])+' N / Nm\n'
                f'期望实测工具Fz = {settings.expected_measured_force_z():+.3f} N（独立反力方向）\n'
                'SDK limit_vel 正速度上限 = '+str(p['limit_vel'])+' m/s / °/s；不是力方向\n'
                '反力方向仅用于主机接触判定、日志和曲线，不改变SDK命令或控制器内部闭环符号。模式4真实恒力收敛仍须固定板轻触验证。\n'
                'SDK采用物理单位；JSON协议整数缩放由SDK处理。')
        except Exception as error:self.mode_details.setText('六轴参数待配置：'+str(error))

    def refresh_mode_controls(self):
        legacy=self.axis_profile.currentData()=='legacy'
        self.adaptive.setEnabled(legacy and not self.owner.host.controller_owned)
        self.adaptive.setToolTip('仅“原曲面模式”使用此设置。当前弹簧方案的Z固定为模式4，旋转轴固定为模式2；不会启用模式8。'
            if not legacy else '模式8只适用于工具Z，开启时忽略三个旋转轴的单独模式。')
        if self.axis_profile.currentData()=='z_force_other_motion':
            self.adaptive.setToolTip('当前Z使用模式4恒力，其余五轴使用模式3跟随轨迹参考；不启用模式8姿态自适应。')

    def update_visual(self):
        try:self.visual.set_settings(self.current_settings())
        except Exception as error:self.status.setText('参考参数错误：'+str(error))

    def accept_preview(self,payload):
        from dataclasses import asdict
        saved_settings=WipingSettings(**payload['settings']);saved_settings.validate()
        if asdict(saved_settings)!=asdict(self.current_settings()) or [i for i,p in enumerate(payload['phases']) if p['contact']]!=self.contact_indices():
            self.visual.clear_reference('生成期间参数已改变，请重新生成；实测力：无');return
        if self.window.service.digest!=self.digest:
            self.visual.clear_reference('当前源轨迹已改变，请刷新源轨迹；实测力：无');return
        self.visual.set_reference(payload)

    def prepare(self):
        w=self.window
        if self.owner.panel.owns_controller or w.normal_busy:return
        try:
            if w.service.path!=self.source_path or w.service.digest!=self.digest:
                raise ValueError('当前导入轨迹已变化，请刷新源轨迹')
            indices=self.contact_indices()
            if not indices:raise ValueError('请至少选择一个明确的接触擦拭段')
            settings=self.current_settings()
            settings.validate();w.invalidate()
            self.status.setText('正在后台生成离线方案，结果路径将显示在⑦力控日志；未连接或发送运动。')
            w.submit('擦拭准备',lambda:w.service.prepare_force_wiping(settings,indices))
        except Exception as error:self.status.setText('准备失败：'+str(error))

    def sync_source(self):
        service=self.window.service
        self.source_path,self.digest=service.path,service.digest
        program=service.program or {};geometry=program or service.settings
        self.source.setPlainText(('当前源：'+str(self.source_path) if self.source_path else '未导入轨迹（不影响真实六维力采集）')+
            '\n配置刷头TCP：'+str(geometry.get('tool_tcp_mm_deg'))+' mm/°\n配置工具尺寸：'+str(geometry.get('tool_geometry_mm'))+
            '\n以上为⑤⑥轨迹配置，控制器活动工具以采集报告为准。')
        old=self.phases.blockSignals(True);self.phases.clear()
        for sid,phase in enumerate(program.get('phases',[])):
            item=QtWidgets.QListWidgetItem(f'{sid+1}. {phase["name"]} · {len(phase["waypoints_deg"])}点')
            item.setData(QtCore.Qt.UserRole,sid);item.setFlags(item.flags()|QtCore.Qt.ItemIsUserCheckable)
            item.setCheckState(QtCore.Qt.Unchecked);self.phases.addItem(item)
        self.phases.blockSignals(old)
        self.export_btn.setEnabled(program.get('schema')=='cleanbot.editor_joint_program.v1')
        self.visual.clear_reference('源轨迹已更新；请重新选择接触段并生成方案。')
