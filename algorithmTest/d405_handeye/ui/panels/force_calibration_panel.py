"""Explicit operator actions for real calibration, load compensation and profiles."""
import json,re,math
from pathlib import Path
from PyQt5 import QtCore,QtWidgets
from cleanbot_hardware import force_calibration as api


class ForceCalibrationPanel(QtWidgets.QWidget):
    def __init__(self,owner):
        super().__init__();self.owner=owner;self.window=owner.window
        self.tool_report=None;self.calibration_report=None;self.validation_report=None;self.profile_path=None
        self._loading=False;self._tool_config_loaded=False
        layout=QtWidgets.QVBoxLayout(self);scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True);layout.addWidget(scroll)
        body=QtWidgets.QWidget();scroll.setWidget(body);box=QtWidgets.QVBoxLayout(body)
        note=QtWidgets.QLabel('已在官方示教器标定：完成下方三项确认，点击一次只读检查，约4秒后自动把执行配置填入⑧。沿用控制器补偿，不重新标定、不清零、不增加软件补偿。多姿态残余诊断和工具写入在高级功能中。')
        note.setWordWrap(True);box.addWidget(note)
        row=QtWidgets.QHBoxLayout();box.addLayout(row)
        self.tools=QtWidgets.QComboBox();row.addWidget(self.tools,1)
        self.load_tool_btn=QtWidgets.QPushButton('载入工具配置');self.load_tool_btn.clicked.connect(self.load_tool);row.addWidget(self.load_tool_btn)
        self.new_tool_btn=QtWidgets.QPushButton('新工具');self.new_tool_btn.clicked.connect(self.new_tool);row.addWidget(self.new_tool_btn)
        self.save_tool_btn=QtWidgets.QPushButton('保存此工具配置');self.save_tool_btn.clicked.connect(self.save_tool);row.addWidget(self.save_tool_btn)
        hint=QtWidgets.QLabel('不同工具分别保存，切换配置不写设备、不运动。控制器六维力重心参数是当前生效的一套；更换实物工具后，应重新执行该工具的四点标定、无接触清零和新空载验证，不能仅载入旧报告就认为已恢复传感器参数。')
        hint.setWordWrap(True);box.addWidget(hint)
        readback=QtWidgets.QGroupBox('已在官方示教器标定：只读获取，不重新写入或标定');read_layout=QtWidgets.QVBoxLayout(readback);box.addWidget(readback)
        read_row=QtWidgets.QHBoxLayout();read_layout.addLayout(read_row)
        self.read_name=QtWidgets.QLineEdit();self.read_name.setPlaceholderText('留空读取活动工具；或填写工具名，如 Clawcamer');read_row.addWidget(self.read_name,1)
        self.read_controller_btn=QtWidgets.QPushButton('从控制器读取工具/TCP/重量/重心');read_row.addWidget(self.read_controller_btn)
        self.read_controller_btn.clicked.connect(self.read_controller)
        self.activate_controller_btn=QtWidgets.QPushButton('将读取的工具设为活动工具（不运动）')
        self.activate_controller_btn.setToolTip('复用①连接，切换到已读取的已有工具并回读；不覆盖工具参数。切换后需重新生成⑧执行配置。')
        self.activate_controller_btn.clicked.connect(self.activate_controller);read_layout.addWidget(self.activate_controller_btn)
        read_hint=QtWidgets.QLabel('本页TCP位置和重心统一为mm，姿态为°，负载为kg。软件按SDK接口转换单位，报告保留原始值和转换来源。读取非活动工具时，SDK重心精度为1mm；活动工具保留0.001mm。示教器负载辨识提供质量和重心，末端六维力标定需单独确认。')
        read_hint.setWordWrap(True);read_layout.addWidget(read_hint)
        self.external_confirm=QtWidgets.QCheckBox('我已在示教器确认当前实物工具的末端力传感器标定成功');read_layout.addWidget(self.external_confirm)
        self.external_btn=QtWidgets.QPushButton('单独记录标定声明（可选；下方简化按钮会自动完成）');read_layout.addWidget(self.external_btn)
        self.external_btn.clicked.connect(self.record_external)
        self.sign_confirmed=QtWidgets.QCheckBox('已实测并确认SDK施压力方向和实测接触反力方向（两项均核对）');read_layout.addWidget(self.sign_confirmed)
        self.quick_no_contact=QtWidgets.QCheckBox('本次只读检查时，工具悬空、无外部接触且机械臂停稳');read_layout.addWidget(self.quick_no_contact)
        self.skip_diagnostic_thresholds=QtWidgets.QCheckBox('跳过噪声 / 空载残余阈值（仍采集并保存超限结果）')
        self.skip_diagnostic_thresholds.setToolTip('按本次勾选生成配置，并同步到⑧。原始超限结果仍为未通过；不清零、不扣除偏置。采集错误、无效数据、未停稳、突变及设备/工具变化仍会报错。')
        read_layout.addWidget(self.skip_diagnostic_thresholds)
        self.quick_profile=QtWidgets.QPushButton('只读检查并生成执行配置 → ⑧（约4秒，不运动）')
        self.quick_profile.clicked.connect(self.save_controller_profile);read_layout.addWidget(self.quick_profile)
        hint=QtWidgets.QLabel('此入口读取当前活动工具，检查真实剩余外力后生成 *_profile.json；采用“真实六维力 / 补偿验证”中的诊断阈值并记录实测值，不使用下方工具编辑草稿。阈值是软件诊断设置，不代表官方标定精度；超限请先排查原因。单姿态检查不代表多姿态补偿已验收。普通关节轨迹回放不需要力控配置。')
        hint.setWordWrap(True);read_layout.addWidget(hint)
        advanced_toggle=QtWidgets.QToolButton();advanced_toggle.setText('展开高级功能：重新标定 / 写入工具 / 多姿态报告');advanced_toggle.setCheckable(True);box.addWidget(advanced_toggle)
        advanced=QtWidgets.QWidget();box.addWidget(advanced);advanced.hide();advanced_toggle.toggled.connect(advanced.setVisible)
        main_box=box;box=QtWidgets.QVBoxLayout(advanced)
        self.points=QtWidgets.QTableWidget(4,7);self.points.setHorizontalHeaderLabels([f'J{i+1} °' for i in range(7)])
        self.points.setVerticalHeaderLabels([f'姿态{i+1}' for i in range(4)]);self.points.setMaximumHeight(180)
        self.points.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch);box.addWidget(self.points)
        row=QtWidgets.QHBoxLayout();box.addLayout(row)
        self.pose_index=QtWidgets.QComboBox();self.pose_index.addItems(['姿态1','姿态2','姿态3','姿态4']);row.addWidget(self.pose_index)
        self.record=QtWidgets.QPushButton('读取当前关节到此姿态（不运动）');row.addWidget(self.record);self.record.clicked.connect(self.record_pose)
        self.calibrate=QtWidgets.QPushButton('执行官方四点六维力标定（会运动）');box.addWidget(self.calibrate);self.calibrate.clicked.connect(self.start_calibration)
        note=QtWidgets.QLabel('请用示教器选择不同倾斜的空载姿态并逐一记录，检查四点之间完整运动空间。第4点下发后控制器自动运动；其速度由官方标定流程决定。软件不会在加载页面时标定。')
        note.setWordWrap(True);box.addWidget(note)
        form=QtWidgets.QFormLayout();box.addLayout(form)
        self.name=QtWidgets.QLineEdit('brushTCP');form.addRow('控制器工具名',self.name)
        self.mass=QtWidgets.QDoubleSpinBox();self.mass.setRange(0,100);self.mass.setDecimals(4);self.mass.setSuffix(' kg');self.mass.setSpecialValueText('请填写实测/辨识值')
        form.addRow('完整刷头工具重量',self.mass)
        self.com=[];com=QtWidgets.QWidget();r=QtWidgets.QHBoxLayout(com);r.setContentsMargins(0,0,0,0)
        for label in ('X','Y','Z'):
            r.addWidget(QtWidgets.QLabel(label));s=QtWidgets.QDoubleSpinBox();s.setRange(-3000,3000);s.setDecimals(3);s.setSuffix(' mm');r.addWidget(s);self.com.append(s)
        form.addRow('工具重心（法兰坐标系）',com)
        self.tcp_label=QtWidgets.QLabel();self.tcp_label.setWordWrap(True);form.addRow('沿用⑤⑥刷头TCP',self.tcp_label)
        self.tcp_fields=[];tcp_widget=QtWidgets.QWidget();tcp_grid=QtWidgets.QGridLayout(tcp_widget)
        for i,label in enumerate(('X mm','Y mm','Z mm','RX °','RY °','RZ °')):
            f=QtWidgets.QDoubleSpinBox();f.setRange(-3000,3000);f.setDecimals(4);self.tcp_fields.append(f)
            tcp_grid.addWidget(QtWidgets.QLabel(label),i//3,2*(i%3));tcp_grid.addWidget(f,i//3,2*(i%3)+1)
        form.addRow('此工具实际TCP',tcp_widget)
        identify_toggle=QtWidgets.QCheckBox('展开原始力辨识重量/重心（需要已知传感器安装坐标系）');box.addWidget(identify_toggle)
        identify=QtWidgets.QWidget();ident=QtWidgets.QVBoxLayout(identify);box.addWidget(identify);identify.hide()
        identify_toggle.toggled.connect(identify.setVisible)
        hint=QtWidgets.QLabel('至少4个完整、停稳、不同倾斜的真实空载记录。填法兰→六维力传感器的安装位姿；必须依据图纸/测量，不能把未知偏置当作0。解 F=b+m·g、M=bM+r×m·g；结果可填入重量/重心，仍需官方标定与写入后补偿验证。')
        hint.setWordWrap(True);ident.addWidget(hint)
        grid=QtWidgets.QGridLayout();ident.addLayout(grid);self.sensor=[]
        for i,label in enumerate(('X mm','Y mm','Z mm','RX °','RY °','RZ °')):
            f=QtWidgets.QDoubleSpinBox();f.setRange(-3000,3000);f.setDecimals(3);self.sensor.append(f)
            grid.addWidget(QtWidgets.QLabel(label),i//3,(i%3)*2);grid.addWidget(f,i//3,(i%3)*2+1)
        self.sensor_confirmed=QtWidgets.QCheckBox('已核实法兰→传感器原点/轴向及原始力符号');ident.addWidget(self.sensor_confirmed)
        self.identify=QtWidgets.QPushButton('从目录选择≥4份真实记录并辨识（不写控制器）');ident.addWidget(self.identify);self.identify.clicked.connect(self.identify_load)
        self.overwrite=QtWidgets.QCheckBox('允许覆盖同名工具（先备份，不修改其他工具）');box.addWidget(self.overwrite)
        row=QtWidgets.QHBoxLayout();box.addLayout(row)
        self.write_tool=QtWidgets.QPushButton('写入工具/TCP/质量/重心并回读');row.addWidget(self.write_tool);self.write_tool.clicked.connect(self.write)
        self.zero=QtWidgets.QPushButton('真实六维力清零（当前无接触）');row.addWidget(self.zero);self.zero.clicked.connect(self.clear_zero)
        self.calibration_confirmed=QtWidgets.QCheckBox('已在示教器确认本次传感器标定成功（本软件四点或外部标定）');box.addWidget(self.calibration_confirmed)
        self.validation_label=QtWidgets.QLabel('尚无本次补偿验证报告；请到“真实六维力 / 补偿验证”采集新记录并验证。')
        self.validation_label.setWordWrap(True);box.addWidget(self.validation_label)
        row=QtWidgets.QHBoxLayout();box.addLayout(row)
        self.load_reports=QtWidgets.QPushButton('恢复已保存的标定/工具/补偿报告');self.load_reports.clicked.connect(self.restore);row.addWidget(self.load_reports)
        self.save_profile=QtWidgets.QPushButton('使用多姿态验证报告保存配置 → ⑧');self.save_profile.clicked.connect(self.save);row.addWidget(self.save_profile)
        box=main_box
        self.result=QtWidgets.QPlainTextEdit();self.result.setReadOnly(True);self.result.setMinimumHeight(130);box.addWidget(self.result,1)
        self.action_widgets=[self.record,self.calibrate,self.write_tool,self.zero,self.save_profile,self.load_reports,self.identify,
            self.load_tool_btn,self.new_tool_btn,self.save_tool_btn,self.read_controller_btn,self.activate_controller_btn,self.external_btn,self.quick_profile]
        self.sync_source();self.refresh_tools()
        for f in [self.mass,*self.com,*self.tcp_fields]:f.valueChanged.connect(self.tool_edited)
        self.name.textEdited.connect(self.tool_edited)
        self.points.itemChanged.connect(self.points_edited)

    def sync_source(self):
        source=self.owner.service.program or self.owner.service.settings
        self.tcp_label.setText(str(source['tool_tcp_mm_deg'])+' mm / °（更换TCP后须在⑤⑥重新生成轨迹，不修改旧关节文件）')
        if not self._tool_config_loaded:
            self._loading=True
            for f,v in zip(self.tcp_fields,source['tool_tcp_mm_deg']):f.setValue(v)
            self._loading=False

    def refresh_tools(self):
        self.tools.clear();folder=self.owner.service.data_root/'force_configuration/tools'
        for path in sorted(folder.glob('*.json')):self.tools.addItem(path.stem,str(path))

    def tool_edited(self,*_):
        if self._loading:return
        self.tool_report=self.validation_report=self.profile_path=None
        self.external_confirm.setChecked(False)
        self.owner.host.trajectory_panel.compact.force_profile.clear()

    def points_edited(self,*_):
        if self._loading:return
        self.calibration_report=self.validation_report=self.profile_path=None
        self.calibration_confirmed.setChecked(False)
        self.owner.host.trajectory_panel.compact.force_profile.clear()

    def save_tool(self):
        try:
            name=self.name.text().strip()
            if not re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,9}',name):raise ValueError('工具名需为1～10位英文字母/数字/下划线')
            points=[[self.points.item(i,j).text() if self.points.item(i,j) is not None else '' for j in range(7)] for i in range(4)]
            from dataclasses import asdict
            data=dict(schema='cleanbot.tool_commissioning_config.v1',name=name,mass_kg=self.mass.value(),
                com_mm=[f.value() for f in self.com],tcp_mm_deg=[f.value() for f in self.tcp_fields],points_deg=points,
                sensor_pose_mm_deg=[f.value() for f in self.sensor],force_settings=asdict(self.owner.content.current_settings()),
                tool_report=self.tool_report,calibration_report=self.calibration_report,validation_report=self.validation_report,
                profile_path=self.profile_path,hardware_activated_by_load=False)
            path=self.owner.service.data_root/'force_configuration/tools'/(name+'.json');path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():api.archive(self.owner.service.data_root,'tool_config_before_save',json.loads(path.read_text(encoding='utf-8')))
            api.write(path,data);self._tool_config_loaded=True;self.refresh_tools();self.tools.setCurrentIndex(self.tools.findText(name))
            self.result.setPlainText('工具配置已保存：'+str(path)+'\n载入不会自动写控制器、归零或运动。')
        except Exception as error:self.result.setPlainText('保存工具配置失败：'+str(error))

    def load_tool(self):
        path=self.tools.currentData()
        if not path:return
        try:
            data=json.loads(Path(path).read_text(encoding='utf-8'))
            if data.get('schema')!='cleanbot.tool_commissioning_config.v1':raise ValueError('工具配置格式不符')
            from dataclasses import asdict
            from cleanbot_hardware.force_wiping import WipingSettings
            force_settings=WipingSettings(**data['force_settings']);force_settings.validate()
            settings=asdict(force_settings)
            com_mm=api.vector(data['com_mm'],3,'工具重心 mm')
            # Recover the displayed values from a legacy read-only report without changing its hash.
            report_path=data.get('tool_report')
            if report_path and Path(report_path).is_file():
                report=json.loads(Path(report_path).read_text(encoding='utf-8'))
                if report.get('schema')==api.READBACK_SCHEMA:
                    tool=api.tool_from_readback_report(report)
                    if tool['name']!=data['name']:raise ValueError('工具配置与只读报告的名称不一致')
                    com_mm=[tool[axis] for axis in api.TOOL_COM_FIELDS]
            self.check_com_range(com_mm)
            self._loading=True;self.name.setText(data['name']);self.mass.setValue(data['mass_kg'])
            for fields,values in ((self.com,com_mm),(self.tcp_fields,data['tcp_mm_deg']),(self.sensor,data['sensor_pose_mm_deg'])):
                for f,v in zip(fields,values):f.setValue(v)
            for i,row in enumerate(data['points_deg']):
                for j,v in enumerate(row):self.points.setItem(i,j,QtWidgets.QTableWidgetItem(str(v)))
            content=self.owner.content
            content.axis_profile.setCurrentIndex(content.axis_profile.findData(settings['axis_profile']))
            content.force.setValue(settings['target_force_n']);content.sign.setCurrentIndex(content.sign.findData(settings['tool_z_sign']))
            if hasattr(content,'measured_sign'):
                content.measured_sign.setCurrentIndex(content.measured_sign.findData(settings['measured_force_z_sign']))
            content.adaptive.setCurrentIndex(content.adaptive.findData(settings['adaptive_posture']))
            content.normal_speed.setValue(settings['normal_velocity_mm_s']);content.angular_speed.setValue(settings['angular_velocity_deg_s'])
            self.tool_report=data.get('tool_report');self.calibration_report=data.get('calibration_report')
            self.validation_report=data.get('validation_report');self.profile_path=None
            self.calibration_confirmed.setChecked(False);self.sign_confirmed.setChecked(False);self.sensor_confirmed.setChecked(False)
            self.external_confirm.setChecked(False)
            self.owner.host.trajectory_panel.compact.force_profile.clear();self._tool_config_loaded=True
            self.result.setPlainText('已载入 '+data['name']+' 的配置和历史报告。尚未写入或归零；更换实物后请重新标定并验证。')
        except Exception as error:self.result.setPlainText('载入工具配置失败：'+str(error))
        finally:self._loading=False

    def new_tool(self):
        self._loading=True;self._tool_config_loaded=False;self.name.clear();self.mass.setValue(0)
        for f in self.com:f.setValue(0)
        self.points.clearContents();self.tool_report=self.calibration_report=self.validation_report=self.profile_path=None
        self.calibration_confirmed.setChecked(False);self.sign_confirmed.setChecked(False);self.sensor_confirmed.setChecked(False)
        self.external_confirm.setChecked(False)
        self.owner.host.trajectory_panel.compact.force_profile.clear();self._loading=False;self.sync_source()

    def show_result(self,data):
        self.result.setPlainText(json.dumps(data,ensure_ascii=False,indent=2))
        action=data.get('action','')

    def read_controller(self):
        name=self.read_name.text().strip() or None
        self.window.submit('只读获取控制器工具',lambda:api.read_controller_tool(self.owner.service.require(),
            self.owner.service.data_root,name=name),callback=self.controller_read)

    def check_com_range(self,values):
        if any(not field.minimum()<=value<=field.maximum() for field,value in zip(self.com,values)):
            raise ValueError(f'重心 {values} mm 超出编辑范围，请核对示教器和原始报告')

    def activate_controller(self):
        try:
            if not self.tool_report:raise ValueError('请先填写工具名并点击“从控制器读取工具/TCP/重量/重心”')
            path=self.tool_report;report=json.loads(Path(path).read_text(encoding='utf-8'))
            tool=api.tool_from_readback_report(report);requested=self.read_name.text().strip()
            if requested and requested!=tool['name']:raise ValueError('输入工具名与已读取报告不同，请先重新读取')
            source=self.owner.service.program or self.owner.service.settings
            tcp=list(source['tool_tcp_mm_deg'])
            api.check_tool_selection(tool,expected_tcp_mm_deg=tcp)
            text=('将当前活动工具切换为 '+tool['name']+'，TCP='+str(report['tool_tcp_mm_deg'])+
                ' mm/°，负载='+str(tool['payload'])+' kg，重心='+str([tool[k] for k in api.TOOL_COM_FIELDS])+
                ' mm。只选择已有工具，不覆盖参数、不运动；将先保存原活动工具，切换后回读并清除旧执行配置。是否切换？')
            if not self.confirmed('切换已有活动工具',text):return
            self.profile_path=None;self.owner.host.trajectory_panel.compact.force_profile.clear()
            self.window.submit('切换已有活动工具',lambda:api.activate_controller_tool(
                self.owner.service.require(),self.owner.service.data_root,path,expected_tcp_mm_deg=tcp,
                confirmed=True,cancel=self.owner.service.force_cancel.is_set),callback=self.controller_activated)
        except Exception as error:self.result.setPlainText('不能切换：'+str(error))

    def controller_activated(self,data):
        self.controller_read(data['tool_readback']);self.show_result(data)
        self.quick_no_contact.setChecked(False)
        self.owner.host.trajectory_panel.compact.confirm.setChecked(False)
        self.validation_label.setText('活动工具已回读确认：'+data['tool']['name']+'；请重新核对本次标定、方向和悬空停稳条件，再生成执行配置。')

    def controller_read(self,data):
        try:
            self.check_com_range(data['com_mm'])
        except ValueError as error:
            self.result.setPlainText(f'{error}\n原始回读报告：{data["report_path"]}')
            return
        self._loading=True
        try:
            self.name.setText(data['requested']['name']);self.mass.setValue(data['mass_kg'])
            for field,value in zip(self.com,data['com_mm']):field.setValue(value)
            for field,value in zip(self.tcp_fields,data['tool_tcp_mm_deg']):field.setValue(value)
            self._tool_config_loaded=True;self.tool_report=data['report_path']
            self.calibration_report=self.validation_report=self.profile_path=None
            self.external_confirm.setChecked(False);self.calibration_confirmed.setChecked(False);self.sign_confirmed.setChecked(False)
            self.owner.host.trajectory_panel.compact.force_profile.clear()
            self.show_result(data)
            source=self.owner.service.program or self.owner.service.settings
            self.tcp_label.setText('⑤⑥当前TCP：'+str(source['tool_tcp_mm_deg'])+' mm/°；控制器读取TCP：'+
                str(data['tool_tcp_mm_deg'])+' mm/°。未修改⑤⑥，如不同须在那里更新并重新生成轨迹。')
            if data.get('selected_tool_is_active') is False:
                self.validation_label.setText('已读取非活动工具 '+data['requested']['name']+'；当前活动工具仍为 '+
                    str(data['context']['tool_frame'].get('name'))+'。请先点击“将读取的工具设为活动工具”，再生成执行配置。')
            else:
                self.validation_label.setText('已读取当前活动工具 '+data['requested']['name']+'；可用上方简化入口生成执行配置。')
        finally:self._loading=False

    def record_external(self):
        if not self.tool_report:self.result.setPlainText('请先从控制器读取当前活动工具配置。');return
        path=self.tool_report;confirmed=self.external_confirm.isChecked()
        self.window.submit('记录示教器标定声明',lambda:api.record_external_calibration(self.owner.service.require(),
            self.owner.service.data_root,path,confirmed=confirmed),callback=self.external_recorded)

    def external_recorded(self,data):
        self.calibration_report=data['report_path'];self.validation_report=self.profile_path=None
        self.calibration_confirmed.setChecked(False);self.owner.host.trajectory_panel.compact.force_profile.clear()
        self.validation_label.setText('已记录示教器标定来源声明。上方简化入口会读取当前工具并做一次约4秒的悬空静止检查。')
        self.show_result(data)

    def record_pose(self):
        index=self.pose_index.currentIndex()
        def done(data):
            for col,v in enumerate(data['joint']):self.points.setItem(index,col,QtWidgets.QTableWidgetItem(f'{v:.4f}'))
            self.pose_index.setCurrentIndex(min(3,index+1))
        self.window.submit('读取标定姿态',lambda:api.idle(self.owner.service.require()),callback=done)

    def confirmed(self,title,text):
        return QtWidgets.QMessageBox.question(self,title,text,QtWidgets.QMessageBox.Yes|QtWidgets.QMessageBox.No,QtWidgets.QMessageBox.No)==QtWidgets.QMessageBox.Yes

    def start_calibration(self):
        try:
            points=[[float(self.points.item(i,j).text()) for j in range(7)] for i in range(4)]
            if not self.confirmed('四点标定将运动','控制器将按下列关节姿态自动运动；不是只读采集。请核对空载、完整路径净空及急停。\n'+json.dumps(points)+'\n是否开始？'):return
            self.calibration_report=None;self.calibration_confirmed.setChecked(False);self.profile_path=None
            self.owner.host.trajectory_panel.compact.force_profile.clear()
            self.window.submit('真实四点标定',lambda:api.calibrate_four(self.owner.service.require(),self.owner.service.data_root,points,
                cancel=self.owner.service.force_cancel.is_set,on_sample=self.window.real_force_sample.emit),callback=self.calibrated,action='calibration')
        except Exception as error:self.result.setPlainText('不能开始：'+str(error))

    def calibrated(self,data):self.calibration_report=data['report_path'];self.show_result(data)

    def write(self):
        name=self.name.text();mass=self.mass.value();com=[f.value() for f in self.com];tcp=[f.value() for f in self.tcp_fields];overwrite=self.overwrite.isChecked()
        if not self.confirmed('写入工具补偿','将创建/更新并激活控制器工具 '+name+'，TCP='+str(tcp)+'，质量='+str(mass)+'kg，重心='+str(com)+'mm。\n不会运动；会先备份当前配置。是否写入？'):return
        self.tool_report=None;self.profile_path=None
        self.owner.host.trajectory_panel.compact.force_profile.clear()
        self.window.submit('写入工具补偿',lambda:api.configure_tool(self.owner.service.require(),self.owner.service.data_root,
            name=name,tcp_mm_deg=tcp,mass_kg=mass,com_mm=com,overwrite=overwrite),callback=self.tool_written)

    def tool_written(self,data):self.tool_report=data['report_path'];self.show_result(data)

    def identify_load(self):
        if not self.sensor_confirmed.isChecked():self.result.setPlainText('先核实传感器安装位姿和原始力方向。');return
        from .force_record_dialog import ForceRecordDialog
        real=self.owner.content.visual.real_panel
        dialog=ForceRecordDialog(self,self.owner.service.data_root/'force_commissioning',real._import_paths)
        real.import_dialog=dialog
        try:paths=dialog.selected_paths() if dialog.exec_()==QtWidgets.QDialog.Accepted else []
        finally:real.import_dialog=None;dialog.deleteLater()
        if not paths:return
        sensor=[f.value() for f in self.sensor]
        self.window.submit('辨识工具重量重心',lambda:api.identify_load(paths,self.owner.service.data_root,sensor),callback=self.identified)

    def identified(self,data):
        self.mass.setValue(data['mass_kg'])
        for f,v in zip(self.com,data['com_flange_mm']):f.setValue(v)
        self.show_result(data)

    def clear_zero(self):
        if not self.confirmed('真实清零','确认刷头空载、无接触且停稳。清零会改变当前补偿状态，旧验证配置将失效；之后需要重新采集验证。是否清零？'):return
        self.validation_report=None;self.profile_path=None
        self.owner.host.trajectory_panel.compact.force_profile.clear()
        self.window.submit('真实六维力清零',lambda:api.zero(self.owner.service.require(),self.owner.service.data_root),callback=self.show_result)

    def accept_validation(self,data):
        self.validation_report=data['report_path'];self.validation_label.setText('本次补偿验证：'+str(data['observed_validation_passed'])+'\n'+self.validation_report)

    def restore(self):
        # Reports are configuration/evidence, not trajectory calculation caches.
        paths,_=QtWidgets.QFileDialog.getOpenFileNames(self,'选择标定、工具和补偿报告',str(self.owner.service.data_root/'force_configuration'),'JSON (*.json)')
        try:
            for path in paths:
                data=json.loads(Path(path).read_text(encoding='utf-8'))
                if data.get('tool_write_verified') is True or (data.get('schema')==api.READBACK_SCHEMA and data.get('tool_readback_verified') is True):self.tool_report=path
                elif data.get('motion_observed_finished') is True or (data.get('schema')==api.EXTERNAL_CALIBRATION_SCHEMA and data.get('operator_confirmed') is True):self.calibration_report=path
                elif data.get('schema')=='cleanbot.force_compensation_validation.v1':self.validation_report=path
                else:raise ValueError('不是可恢复的标定/补偿报告：'+path)
            self.result.setPlainText(json.dumps(dict(tool=self.tool_report,calibration=self.calibration_report,validation=self.validation_report),ensure_ascii=False,indent=2))
        except Exception as error:self.result.setPlainText('恢复失败：'+str(error))

    def save(self):
        if not all((self.tool_report,self.calibration_report,self.validation_report)):
            self.result.setPlainText('先完成工具写入回读或控制器只读获取、标定记录或示教器声明，以及新空载补偿验证。');return
        args=(self.tool_report,self.calibration_report,self.validation_report)
        calibration=self.calibration_confirmed.isChecked();sign=self.sign_confirmed.isChecked()
        from dataclasses import asdict
        settings=asdict(self.owner.content.current_settings())
        self.window.submit('保存力传感配置',lambda:api.build_profile(self.owner.service.require(),self.owner.service.data_root,*args,
            calibration_confirmed=calibration,sign_confirmed=sign,force_settings=settings),callback=self.profile_saved)

    def profile_saved(self,data):
        # Re-display both explicitly saved directions; old profiles omit the
        # reaction field and are displayed as the legacy same-sign choice.
        content=self.owner.content
        if isinstance(data.get('force_settings_defaults'),dict) and hasattr(content,'apply_settings'):
            content.apply_settings(data['force_settings_defaults'])
        if data.get('validation_mode')==api.CONTROLLER_PROFILE_MODE:
            tool=data['tool'];pose=tool['pose'];self.check_com_range([tool[k] for k in api.TOOL_COM_FIELDS]);self._loading=True
            try:
                self.name.setText(tool['name']);self.mass.setValue(tool['payload'])
                for f,v in zip(self.com,[tool[k] for k in api.TOOL_COM_FIELDS]):f.setValue(v)
                tcp=[*(v*1000 for v in pose[:3]),*(math.degrees(v) for v in pose[3:])]
                for f,v in zip(self.tcp_fields,tcp):f.setValue(v)
                self._tool_config_loaded=True;self.tool_report=data['tool_report'];self.calibration_report=data['calibration_report']
                self.validation_report=None
                source=self.owner.service.program or self.owner.service.settings
                self.tcp_label.setText('⑤⑥轨迹TCP：'+str(source['tool_tcp_mm_deg'])+'；本次活动工具TCP：'+str(tcp)+' mm/°。不同则先在⑤⑥统一并重新生成轨迹。')
                outcome=('已按操作员选择跳过噪声/空载残余阈值；实测检查未通过。' if data.get('skipped_failed_checks') else
                    '单姿态只读检查已通过；未做多姿态残余验收。')
                self.validation_label.setText(outcome+'检查报告：'+data['compensation_report'])
            finally:self._loading=False
        self.profile_path=data['report_path'];self.show_result(data)
        self.owner.host.trajectory_panel.compact.force_profile.setText(self.profile_path)
        note='；噪声/空载残余超限已由操作员选择跳过' if data.get('skipped_failed_checks') else ''
        self.owner.content.status.setText('执行配置已生成并填入⑧：'+self.profile_path+note+'；尚未执行运动。')

    def save_controller_profile(self):
        if not self.external_confirm.isChecked():self.result.setPlainText('请确认当前实物工具已在示教器完成末端力传感器标定。');return
        if not self.sign_confirmed.isChecked():self.result.setPlainText('请实测并确认SDK施压力方向和实测接触反力方向，两项均需核对。');return
        if not self.quick_no_contact.isChecked():self.result.setPlainText('只读检查需要工具悬空、无接触且机械臂停稳。');return
        from dataclasses import asdict
        settings=asdict(self.owner.content.current_settings())
        thresholds=self.owner.content.visual.real_panel.thresholds()
        skip=self.skip_diagnostic_thresholds.isChecked()
        expected_name=self.read_name.text().strip() or None
        source=self.owner.service.program or self.owner.service.settings
        expected_tcp=list(source['tool_tcp_mm_deg'])
        self.profile_path=None;self.owner.host.trajectory_panel.compact.force_profile.clear()
        self.window.submit('官方标定只读检查',lambda:api.build_controller_profile(
            self.owner.service.require(),self.owner.service.data_root,
            calibration_confirmed=True,sign_confirmed=True,no_contact_confirmed=True,
            force_settings=settings,thresholds=thresholds,skip_diagnostic_thresholds=skip,cancel=self.owner.service.force_cancel.is_set,
            on_sample=self.window.real_force_sample.emit,expected_tool_name=expected_name,
            expected_tcp_mm_deg=expected_tcp),callback=self.profile_saved,action='readiness')

    def refresh(self):
        idle=not self.owner.host.controller_owned and not self.owner.host._robot_pending
        for w in self.action_widgets:w.setEnabled(idle)
        for kind in (QtWidgets.QLineEdit,QtWidgets.QAbstractSpinBox,QtWidgets.QComboBox,
                     QtWidgets.QTableWidget,QtWidgets.QCheckBox):
            for w in self.findChildren(kind):w.setEnabled(idle)
