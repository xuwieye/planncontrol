"""⑧ explicit force execution entry using the verified ⑦ sensor profile."""
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
from threading import Event

from PyQt5 import QtCore, QtWidgets

from cleanbot_hardware.editor_program import SCHEMA as EDITOR_PROGRAM_SCHEMA
from cleanbot_hardware.force_contact import validate_execution_limits
from cleanbot_hardware.force_limits import DEFAULT_EXECUTION_LIMITS, DEFAULT_WRENCH_LIMITS
from .visual_report import VisualReport


SIMPLE_ADVANCED_LIMITS = ('max_offset_mm', 'max_tilt_deg', 'contact_timeout_s')
CONTACT_IK_ACTION = '接触段离线重解'
WIPING_SPEED_KEY = 'execution/force_wiping_speed_percent'
DEFAULT_WIPING_SPEED = 20


class ForceExecutionControls(QtWidgets.QGroupBox):
    rebuild_progress = QtCore.pyqtSignal(str)
    visual_feedback = QtCore.pyqtSignal(object)

    def __init__(self,compact):
        super().__init__('真实力位混合擦拭 · 使用⑦标定配置');self.compact=compact;self.window=compact.window
        self._digest=None;layout=QtWidgets.QVBoxLayout(self)
        self._sequence=()
        self.rebuild_cancel = self.rebuild_result = None
        note=QtWidgets.QLabel('⑦生成执行配置后，选择接触段并勾选⑧运动确认。首点定位使用普通MoveJ，关节到位并停稳后显示TCP偏差。执行力控擦拭需重新确认，启动前会核对首点TCP。')
        note.setWordWrap(True);layout.addWidget(note)
        row=QtWidgets.QHBoxLayout();layout.addLayout(row)
        self.profile=QtWidgets.QLineEdit();self.profile.setPlaceholderText('⑦保存的力传感器配置 JSON');row.addWidget(self.profile,1)
        self.browse_btn=QtWidgets.QPushButton('选择⑦配置');self.browse_btn.clicked.connect(self.browse);row.addWidget(self.browse_btn)
        self.profile_state=QtWidgets.QLabel('尚未选择执行配置。工具回读报告和标定声明不直接用于⑧；请在⑦生成 *_profile.json。')
        self.profile_state.setWordWrap(True);layout.addWidget(self.profile_state)
        phase_row = QtWidgets.QHBoxLayout();layout.addLayout(phase_row)
        self.phase=QtWidgets.QComboBox();phase_row.addWidget(self.phase,1)
        self.sequence_button=QtWidgets.QPushButton('配置多段与衔接…')
        self.sequence_button.clicked.connect(self.edit_sequence)
        phase_row.addWidget(self.sequence_button)
        self.rebuild_button = QtWidgets.QPushButton('离线重解并加载')
        self.rebuild_button.setToolTip('读取⑧当前已导入关节程序绑定的名义几何、逐点容差和模型。'
            '仅重解所选接触段，另存并加载新关节程序。可离线操作。')
        self.rebuild_button.clicked.connect(self.rebuild_phase)
        phase_row.addWidget(self.rebuild_button)
        self.sequence_note=QtWidgets.QLabel()
        self.sequence_note.setWordWrap(True);self.sequence_note.hide();layout.addWidget(self.sequence_note)
        entry_row=QtWidgets.QHBoxLayout();layout.addLayout(entry_row)
        entry_row.addWidget(QtWidgets.QLabel('首点定位速度'))
        self.entry_speed=QtWidgets.QSpinBox();self.entry_speed.setRange(1,100);self.entry_speed.setSuffix(' %')
        default=int(getattr(self.window.service,'settings',{}).get('return_speed_percent',1))
        self._preferences=getattr(compact,'execution_preferences',None)
        if self._preferences is not None:
            try:default=self._preferences.value('execution/force_entry_speed',default,type=int)
            except (TypeError,ValueError):pass
        self.entry_speed.setValue(max(1,min(100,default)));entry_row.addWidget(self.entry_speed)
        self.position_start=QtWidgets.QPushButton('定位到所选接触段首点（不启动力控）')
        self.position_start.clicked.connect(self.position);entry_row.addWidget(self.position_start,1)
        self.split_entry=QtWidgets.QCheckBox('允许分步进场（每步停稳）')
        self.split_entry.setToolTip('直达因肩部奇异位余量被拦截时，可增加一个中间点。两步都通过检查后才运动；第一步停稳才发第二步。勾选后须重新确认进场净空。')
        layout.addWidget(self.split_entry)
        entry_note=QtWidgets.QLabel('使用所选段的原首点关节目标。默认直达；允许分步时，两步均用不交融的 MoveJ。定位只到首点，擦拭速度单独设置。')
        entry_note.setWordWrap(True);layout.addWidget(entry_note)
        transport_row=QtWidgets.QHBoxLayout();layout.addLayout(transport_row)
        self.transport=QtWidgets.QComboBox()
        self.transport.addItem('规划式力位混合 · MoveL','planned_movel')
        self.transport.addItem('CANFD时序 · 关节力位混合透传','force_joint_stream')
        transport_row.addWidget(self.transport,1)
        self.frequency=QtWidgets.QComboBox();self.frequency.addItem('50 Hz · 20 ms',50);self.frequency.addItem('200 Hz · 5 ms',200)
        default_frequency=self.frequency.findData(self.window.service.config.canfd_frequency_hz)
        self.frequency.setCurrentIndex(default_frequency if default_frequency>=0 else self.frequency.findData(200))
        transport_row.addWidget(self.frequency)
        speed_row=QtWidgets.QHBoxLayout();layout.addLayout(speed_row)
        speed_label=QtWidgets.QLabel('擦拭执行速度');speed_row.addWidget(speed_label)
        self.wiping_speed=QtWidgets.QSpinBox();self.wiping_speed.setRange(1,100);self.wiping_speed.setSuffix(' %')
        speed_label.setBuddy(self.wiping_speed)
        self.wiping_speed.setToolTip('仅用于当前接触段擦拭，独立于首点定位速度和普通轨迹速度。改速后需重新确认执行。')
        default=DEFAULT_WIPING_SPEED
        if self._preferences is not None:
            try:
                stored=self._preferences.value(WIPING_SPEED_KEY,default,type=int)
                if 1<=stored<=100:default=stored
            except (TypeError,ValueError):pass
        self.wiping_speed.setValue(default);speed_row.addWidget(self.wiping_speed);speed_row.addStretch()
        self.transport_note=QtWidgets.QLabel();self.transport_note.setWordWrap(True);layout.addWidget(self.transport_note)
        self.parameters=QtWidgets.QLabel('沿用⑦六轴模式、目标力和工具Z方向。')
        self.parameters.setWordWrap(True);layout.addWidget(self.parameters)
        self.simple_z_force=QtWidgets.QCheckBox('简化Z恒力');self.simple_z_force.setChecked(True)
        layout.addWidget(self.simple_z_force)
        self.simple_fields=QtWidgets.QWidget();simple_form=QtWidgets.QFormLayout(self.simple_fields)
        layout.addWidget(self.simple_fields)
        self.simple_target=self.force_field(5.,' N');simple_form.addRow('目标接触力',self.simple_target)
        self.simple_min=self.force_field(1.,' N');simple_form.addRow('允许接触压力下限',self.simple_min)
        self.simple_max=self.force_field(10.,' N');simple_form.addRow('允许接触压力上限',self.simple_max)
        simple_note=QtWidgets.QLabel('归一接触压力连续 0.2 秒处于允许范围后开始擦拭。工具 Z 按目标力补偿，姿态沿轨迹参考。')
        simple_note.setWordWrap(True);simple_form.addRow(simple_note)
        visual_row=QtWidgets.QHBoxLayout();layout.addLayout(visual_row)
        visual_row.addWidget(QtWidgets.QLabel('视觉伺服 · Gemini 336L'))
        self.visual_mode=QtWidgets.QComboBox()
        self.visual_mode.addItem('关闭（原有方式）','off')
        self.visual_mode.addItem('仅观测（执行原轨迹）','observe')
        self.visual_mode.addItem('视觉纠偏（工具 XY）','correct')
        visual_row.addWidget(self.visual_mode,1)
        self.visual_note=QtWidgets.QLabel();self.visual_note.setWordWrap(True);layout.addWidget(self.visual_note)
        self.visual_handeye=QtWidgets.QLineEdit()
        self.visual_handeye.setPlaceholderText('③ 末端 Gemini 336L 的手眼 result.json')
        self.visual_browse=QtWidgets.QPushButton('选择手眼结果…')
        handeye_row=QtWidgets.QHBoxLayout();layout.addLayout(handeye_row)
        handeye_row.addWidget(self.visual_handeye,1);handeye_row.addWidget(self.visual_browse)
        self.visual_readout=QtWidgets.QLabel();self.visual_readout.setWordWrap(True)
        self.visual_readout.setTextFormat(QtCore.Qt.PlainText);layout.addWidget(self.visual_readout)
        self.visual_report=VisualReport(self,self.window.service,force=True)
        layout.addWidget(self.visual_report)
        self.visual_browse.clicked.connect(self.browse_visual_handeye)
        self.visual_mode.currentIndexChanged.connect(self.visual_changed)
        self.visual_handeye.textChanged.connect(self.visual_changed)
        self.visual_feedback.connect(self.show_visual_feedback)
        protection = QtWidgets.QGroupBox('工具坐标力与力矩保护')
        protection_layout = QtWidgets.QGridLayout(protection)
        layout.addWidget(protection)
        self.wrench_limits = {}
        for index, (key, label, unit, tip) in enumerate((
                ('max_force_x_n', 'X 向力上限 |Fx|', ' N', '工具 X 向补偿外力的绝对值'),
                ('max_force_y_n', 'Y 向力上限 |Fy|', ' N', '工具 Y 向补偿外力的绝对值'),
                ('max_force_z_n', 'Z 向力上限 |Fz|', ' N', '工具 Z 向补偿外力的绝对值'),
                ('max_torque_nm', '合力矩上限', ' N·m', '工具坐标三轴补偿力矩的向量长度'))):
            default = DEFAULT_WRENCH_LIMITS[key]
            field = self.force_field(default, unit)
            if self._preferences is not None:
                try:
                    value = self._preferences.value('execution/force_protection/'+key, default, type=float)
                    if field.minimum() <= value <= field.maximum():
                        field.setValue(value)
                except (TypeError, ValueError):
                    pass
            field.setToolTip(tip+'超过此值即停止。')
            row, column = index // 2, 2 * (index % 2)
            protection_layout.addWidget(QtWidgets.QLabel(label), row, column)
            protection_layout.addWidget(field, row, column + 1)
            protection_layout.setColumnStretch(column + 1, 1)
            self.wrench_limits[key] = field
        self.advanced_toggle=QtWidgets.QCheckBox('展开高级设置')
        layout.addWidget(self.advanced_toggle)
        self.advanced=QtWidgets.QWidget();self.limit_form=QtWidgets.QFormLayout(self.advanced)
        layout.addWidget(self.advanced);self.advanced.hide();self.advanced_toggle.toggled.connect(self.advanced.setVisible)
        self.limits={}
        for name,label,value,suffix in (
            ('max_offset_mm','TCP 总位移上限',10.,' mm'),('max_tilt_deg','最大姿态偏离',15.,' °'),
            ('contact_threshold_n','接触检测阈值',1.,' N'),('contact_timeout_s','建立接触时限',3.,' s'),
            ('contact_tolerance_n','恒力允许偏差',.75,' N'),('contact_settle_s','先单点恒力稳定时间',1.,' s'),
            ('force_error_timeout_s','恒力偏差超时',2.,' s'),
            ('lost_contact_s','接触丢失时限',1.,' s')):
            f=QtWidgets.QDoubleSpinBox();f.setRange(.01,10000);f.setDecimals(2);f.setValue(value);f.setSuffix(suffix)
            self.limit_form.addRow(label,f);self.limits[name]=f
        self.limits['max_offset_mm'].setToolTip('参考 TCP 到实测 TCP 的三维距离，包含工具 Z 向力补偿。')
        self.endpoint_position_check=QtWidgets.QCheckBox('验收末点工具 XY（3 mm）')
        self.limit_form.addRow(self.endpoint_position_check)
        if self._preferences is not None:
            try:self.endpoint_position_check.setChecked(self._preferences.value('execution/force_stream/verify_endpoint_position',False,type=bool))
            except (TypeError,ValueError):pass
        self.execute=QtWidgets.QPushButton('执行选中接触段的真实力控擦拭');layout.addWidget(self.execute);self.execute.clicked.connect(self.run)
        self.status=QtWidgets.QLabel('未执行真实接触。普通轨迹按钮不启动力控。');self.status.setWordWrap(True);layout.addWidget(self.status)
        self.profile.textChanged.connect(self.parameters_changed);self.phase.currentIndexChanged.connect(self.parameters_changed)
        self.phase.currentIndexChanged.connect(self.selected_phase_changed)
        self.split_entry.toggled.connect(lambda *_:self.compact.confirm.setChecked(False))
        self.rebuild_progress.connect(self.status.setText)
        self.profile.textChanged.connect(self.describe_profile)
        self.transport.currentIndexChanged.connect(self.parameters_changed);self.frequency.currentIndexChanged.connect(self.parameters_changed)
        self.entry_speed.valueChanged.connect(self.entry_speed_changed)
        self.wiping_speed.valueChanged.connect(self.wiping_speed_changed)
        self.endpoint_position_check.toggled.connect(self.endpoint_position_changed)
        for field in self.limits.values():field.valueChanged.connect(self.parameters_changed)
        for key, field in self.wrench_limits.items():
            field.valueChanged.connect(lambda value, key=key: self.wrench_limit_changed(key, value))
        self.restore_simple_preferences()
        self.simple_z_force.toggled.connect(self.simple_parameters_changed)
        for field in (self.simple_target,self.simple_min,self.simple_max):field.valueChanged.connect(self.simple_parameters_changed)
        self.update_transport_note();self.update_parameters();self.update_rebuild_button()

    @staticmethod
    def force_field(value,suffix):
        field=QtWidgets.QDoubleSpinBox();field.setRange(.01,10000);field.setDecimals(2)
        field.setValue(value);field.setSuffix(suffix);return field

    def restore_simple_preferences(self):
        if self._preferences is None:return
        for key,field,default,kind in (
                ('enabled',self.simple_z_force,True,bool),('target_force_n',self.simple_target,5.,float),
                ('contact_min_force_n',self.simple_min,1.,float),('contact_max_force_n',self.simple_max,10.,float)):
            try:value=self._preferences.value('execution/simple_z_force/'+key,default,type=kind)
            except (TypeError,ValueError):continue
            if kind is float and (not math.isfinite(value) or not field.minimum()<=value<=field.maximum()):continue
            blocked=field.blockSignals(True)
            try:
                if kind is bool:field.setChecked(value)
                else:field.setValue(value)
            finally:field.blockSignals(blocked)

    def simple_parameters_changed(self,*_):
        if self._preferences is not None:
            for key,value in (('enabled',self.simple_z_force.isChecked()),('target_force_n',self.simple_target.value()),
                    ('contact_min_force_n',self.simple_min.value()),('contact_max_force_n',self.simple_max.value())):
                self._preferences.setValue('execution/simple_z_force/'+key,value)
            self._preferences.sync()
        self.parameters_changed()

    def execution_parameters(self):
        """Freeze this execution's settings without changing ⑦ or profile data."""
        settings=self.compact.panel.host.force_panel.content.current_settings()
        limits = {key: field.value() for key, field in self.wrench_limits.items()}
        if self.simple_z_force.isChecked():
            limits.update({name:self.limits[name].value() for name in SIMPLE_ADVANCED_LIMITS})
            lower,target,upper=self.simple_min.value(),self.simple_target.value(),self.simple_max.value()
            settings=replace(settings,axis_profile='z_force_other_motion',adaptive_posture=False,target_force_n=target)
            limits.update(contact_min_force_n=lower,contact_max_force_n=upper,contact_settle_s=.2)
        else:
            limits.update({key:field.value() for key,field in self.limits.items()})
        settings.validate()
        validate_execution_limits(limits, DEFAULT_EXECUTION_LIMITS, settings.target_force_n)
        return settings,limits

    def wrench_limit_changed(self, key, value):
        if self._preferences is not None:
            self._preferences.setValue('execution/force_protection/'+key,value)
            self._preferences.sync()
        self.parameters_changed()

    def entry_speed_changed(self,value):
        if self._preferences is not None:self._preferences.setValue('execution/force_entry_speed',value)
        self.parameters_changed()

    def wiping_speed_changed(self,value):
        if self._preferences is not None:
            self._preferences.setValue(WIPING_SPEED_KEY,value)
            self._preferences.sync()
        self.parameters_changed()

    def endpoint_position_changed(self,checked):
        if self._preferences is not None:
            self._preferences.setValue('execution/force_stream/verify_endpoint_position',checked)
        self.parameters_changed()

    def parameters_changed(self,*_):
        self.compact.confirm.setChecked(False)
        self.update_transport_note()
        self.update_parameters()

    def update_parameters(self):
        from cleanbot_hardware.force_wiping import TOOL_Z_FORCE_MOTION

        simple=self.simple_z_force.isChecked()
        stream=self.transport.currentData()=='force_joint_stream'
        offset=self.limits['max_offset_mm']
        label=self.limit_form.labelForField(offset)
        tool_z=stream and simple
        try:
            settings,limits=self.execution_parameters();p=settings.sdk_parameters()
            tool_z=stream and tuple(p['control_mode'])==TOOL_Z_FORCE_MOTION
            if simple:
                self.parameters.setText(f'⑧本次归一目标 {settings.target_force_n:g} N。'
                    f'对应实测工具 Fz {settings.expected_measured_force_z():+g} N，力方向沿用⑦。')
                return
            self.parameters.setText('⑧本次沿用⑦模式、目标力及高级接触判定参数。\n'
                '工具坐标六轴模式 '+str(p['control_mode'])+
                '；期望力/力矩 '+str(p['desired_force'])+' N/Nm。\n'
                f'期望实测工具Fz {settings.expected_measured_force_z():+g} N；SDK补偿速度 '+
                str(p['limit_vel'])+' m/s、°/s。')
        except Exception as error:self.parameters.setText('本次力控参数尚未有效：'+str(error))
        finally:
            label.setText('工具 Z 补偿上限' if tool_z else 'TCP 总位移上限')
            offset.setToolTip('擦拭时取当前参考点工具 Z 方向的偏移绝对值。启动前核对首点位置和姿态。'
                if tool_z else '参考 TCP 到实测 TCP 的三维距离，包含工具 Z 向力补偿。')

    def update_transport_note(self):
        stream=self.transport.currentData()=='force_joint_stream'
        idle=self.idle()
        simple=self.simple_z_force.isChecked()
        self.frequency.setVisible(stream)
        self.frequency.setEnabled(stream and idle)
        self.visual_mode.setEnabled(stream and idle)
        if not stream and self.visual_mode.currentData()!='off':
            self.visual_mode.setCurrentIndex(0)
        mode=self.visual_mode.currentData()
        active=stream and mode!='off'
        for control in (self.visual_handeye,self.visual_browse):
            control.setVisible(active)
            control.setEnabled(active and idle)
        self.visual_readout.setVisible(active and bool(self.visual_readout.text()))
        self.visual_report.setVisible(active)
        self.visual_report.setEnabled(idle)
        if active:
            requirements='仅限单接触段、简化 Z 恒力或等效六轴模式 [3,3,4,3,3,3]。需⑥绑定配准云，先关闭①和④相机预览。'
            effect=('仍会执行真实擦拭，仅显示视觉偏差，不改运动指令。' if mode=='observe' else
                    '会改变真实工具 XY 指令。控制器继续负责 Z 恒力，视觉失效将停止。请先仅观测核实偏差方向和净空。')
            self.visual_note.setText(effect+requirements)
        else:
            self.visual_note.setText('选择关节力位混合透传可启用视觉伺服。' if not stream else '视觉伺服关闭，按原轨迹擦拭。')
        self.endpoint_position_check.setVisible(stream)
        self.endpoint_position_check.setEnabled(stream and idle)
        self.simple_fields.setVisible(simple)
        self.simple_fields.setEnabled(simple and idle)
        for name,field in self.limits.items():
            visible=not simple or name in SIMPLE_ADVANCED_LIMITS
            field.setVisible(visible)
            self.limit_form.labelForField(field).setVisible(visible)
            field.setEnabled(visible and idle)
        endpoint_note='结束时验收末点工具 XY。' if self.endpoint_position_check.isChecked() else '结束时按实测力和停稳状态确认。'
        speed=self.wiping_speed.value()
        self.transport_note.setText(
            f'以 {speed}% 规划擦拭轨迹，按 {self.frequency.currentData()} Hz 发送关节参考。'+endpoint_note
            if stream else f'沿刷头 TCP 逐点 MoveL，指令速度 {speed}%，每点到位后等待 2 秒。')

    def browse(self):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'选择⑦最终执行配置（*_profile.json）',str(self.window.service.data_root/'force_configuration'),'力控执行配置 (*_profile.json);;JSON (*.json)')
        if path:self.profile.setText(path)

    def browse_visual_handeye(self):
        from config import DATA_ROOT
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'选择③ Gemini 336L 手眼标定结果',
            str(DATA_ROOT),'手眼结果 (result.json)')
        if path:self.visual_handeye.setText(path)

    def visual_changed(self,*_):
        self.visual_readout.clear()
        self.visual_report.clear()
        self.parameters_changed()

    def visual_options(self,settings):
        """Snapshot the exact hand-eye bytes for independent verification at execution."""
        if self.visual_mode.currentData()=='off':
            return {}
        from camera import GEMINI_BACKEND
        from calib.reference_registration import validate_rigid_matrix
        from cleanbot_hardware.force_wiping import TOOL_Z_FORCE_MOTION
        import config

        mode=self.visual_mode.currentData()
        if mode not in ('observe','correct') or self.transport.currentData()!='force_joint_stream':
            raise ValueError('视觉伺服仅支持关节力位混合透传。')
        if self._sequence:
            raise ValueError('视觉伺服仅支持单接触段，请在多段配置中恢复单段。')
        if tuple(settings.sdk_parameters()['control_mode'])!=TOOL_Z_FORCE_MOTION:
            raise ValueError('视觉伺服需要简化 Z 恒力或六轴模式 [3,3,4,3,3,3]。')
        program=self.window.service.program or {}
        cloud=(program.get('evidence') or {}).get('point_cloud')
        if (program.get('schema')!=EDITOR_PROGRAM_SCHEMA or not isinstance(cloud,dict)
                or not cloud.get('path') or not cloud.get('sha256')):
            raise ValueError('视觉伺服要求导入⑥绑定配准云的关节程序。')
        host=self.compact.panel.host
        auto=getattr(getattr(host,'connection_panel',None),'chk_auto_preview',None)
        stitch=getattr(host,'stitch_panel',None)
        worker=getattr(host,'camera_worker',None)
        if ((auto is not None and auto.isChecked()) or (stitch is not None and stitch.live_preview())
                or getattr(getattr(host,'_live_stream',None),'opened',False)
                or (worker is not None and worker.pending())):
            raise ValueError('请关闭①和④相机预览，等待相机释放后再启动视觉伺服。')
        path=Path(self.visual_handeye.text().strip()).expanduser()
        if path.name!='result.json' or not path.is_file():
            raise ValueError('请选择③ Gemini 336L 手眼标定的 result.json。')
        path=path.resolve()
        raw=path.read_bytes()
        result=json.loads(raw)
        camera=result.get('camera') if isinstance(result,dict) else None
        if (config.CAMERA_BACKEND!=GEMINI_BACKEND or not isinstance(camera,dict)
                or camera.get('backend')!=GEMINI_BACKEND or not camera.get('serial')
                or (config.GEMINI_SERIAL and camera['serial']!=config.GEMINI_SERIAL)):
            raise ValueError('视觉伺服需要与当前 Gemini 336L 序列号一致的手眼标定结果。')
        validate_rigid_matrix(result.get('X'),'手眼 X')
        return {'visual_servo':dict(mode=mode,handeye_path=str(path),handeye_sha256=hashlib.sha256(raw).hexdigest())}

    @QtCore.pyqtSlot(object)
    def show_visual_feedback(self,data):
        if not isinstance(data,dict) or data.get('mode')!=self.visual_mode.currentData():
            return
        def xy(pair):
            if not isinstance(pair,(list,tuple)) or len(pair)!=2:
                return '未知'
            if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in pair):
                return '未知'
            return f'({pair[0]:+.2f}, {pair[1]:+.2f}) mm'
        age=data.get('age_ms')
        age_text=f'{age:.0f} ms' if isinstance(age,(int,float)) and math.isfinite(age) else '未知'
        valid=data.get('valid') is True
        offset=xy(data.get('offset_tool_mm')) if valid else '未知'
        applied=xy(data.get('applied_tool_mm'))
        detail=''
        if data.get('mode')=='correct':
            residual=xy(data.get('residual_tool_mm')) if valid else '未知'
            cap=data.get('cap_mm')
            detail=f'\n滤波偏差减去指令修正 {residual}'
            if isinstance(cap,(float,int)) and math.isfinite(cap):
                detail+=f' · 本段上限 {cap:.2f} mm'
        self.visual_readout.setText(f'最近视觉反馈 · {"有效" if valid else "无效"} · {data.get("status","")} · 帧龄 {age_text}\n'
                                    f'工具 XY 偏差 {offset} · 指令修正 {applied}'+detail)
        self.visual_readout.show()

    def describe_profile(self):
        if not self.profile.text().strip():
            self.profile_state.setText('尚未生成/选择执行配置；请到⑦使用官方标定的简化入口。');return
        try:
            from cleanbot_hardware.force_execution import load_profile_file
            from cleanbot_hardware.force_calibration import CONTROLLER_PROFILE_MODE
            p=load_profile_file(self.profile.text().strip())
            mode='官方标定 + 单姿态只读检查' if p.get('validation_mode')==CONTROLLER_PROFILE_MODE else '多姿态残余验证'
            if p.get('skipped_failed_checks'):mode+='（实测诊断未通过；操作员已选择跳过噪声/空载残余阈值）'
            self.profile_state.setText('文件类型正确：'+mode+'；工具 '+str(p['tool'].get('name'))+
                '。执行时继续核对当前活动工具、TCP和首点；此处未读取设备或发送运动。')
        except Exception as error:self.profile_state.setText(str(error))

    def selected_phase_changed(self,*_):
        self.visual_report.clear()
        self.split_entry.setChecked(False)
        self.update_position_buttons()
        self.update_rebuild_button()

    def idle(self):
        w=self.window
        force_panel=getattr(self.compact.panel.host,'force_panel',None)
        return not w.normal_busy and not w.service.busy and not (force_panel and force_panel.owns_controller)

    def update_position_buttons(self):
        service=self.window.service
        can_position=self.idle() and service.client is not None and bool(service.program) and self.phase.currentIndex()>=0
        self.position_start.setEnabled(can_position)
        self.split_entry.setEnabled(can_position)

    def edit_sequence(self):
        from cleanbot_hardware.force_sequence import validate_sequence
        service=self.window.service
        program=service.program
        if not self.idle() or not program:return
        identity=(service.path,service.digest)
        selected=dict(self._sequence)
        dialog=QtWidgets.QDialog(self)
        dialog.setWindowTitle('⑧ 多段力控与衔接')
        layout=QtWidgets.QVBoxLayout(dialog)
        note=QtWidgets.QLabel('从上到下执行。用↑↓调整段顺序，跳过的段不执行。'
            '先定位到首个力控段的首点。相邻接触段首尾关节目标不同时，请在两段之间安排无力控衔接段。')
        note.setWordWrap(True);layout.addWidget(note)
        scroll=QtWidgets.QScrollArea(dialog);scroll.setWidgetResizable(True);layout.addWidget(scroll)
        body=QtWidgets.QWidget(scroll);scroll.setWidget(body);ordered_rows=QtWidgets.QVBoxLayout(body)
        ordered_rows.addStretch()
        phases=program['phases']
        order=[*selected,*(i for i in range(len(phases)) if i not in selected)]
        choices={}
        rows={}
        moves={}

        def update_move_buttons():
            for position,phase_index in enumerate(order):
                up,down=moves[phase_index]
                up.setEnabled(position>0)
                down.setEnabled(position+1<len(order))

        def move(phase_index,direction):
            position=order.index(phase_index)
            target=position+direction
            if not 0<=target<len(order):return
            order.pop(position);order.insert(target,phase_index)
            row=rows[phase_index]
            ordered_rows.removeWidget(row)
            ordered_rows.insertWidget(target,row)
            update_move_buttons()

        for i in order:
            phase=phases[i]
            row=QtWidgets.QWidget(body);fields=QtWidgets.QHBoxLayout(row)
            fields.setContentsMargins(0,0,0,0)
            fields.addWidget(QtWidgets.QLabel(f'第 {i+1} 段 · {phase["name"]} · {len(phase["waypoints_deg"])} 点'),1)
            combo=QtWidgets.QComboBox(row)
            combo.addItem('跳过',None)
            if len(phase['waypoints_deg'])>=2:combo.addItem('力控接触段','contact')
            combo.addItem('无力控衔接段','transition')
            initial=selected.get(i,'contact' if not selected and i==self.phase.currentData() else None)
            combo.setCurrentIndex(max(0,combo.findData(initial)))
            fields.addWidget(combo)
            up=QtWidgets.QPushButton('↑',row);up.setToolTip(f'上移第 {i+1} 段')
            down=QtWidgets.QPushButton('↓',row);down.setToolTip(f'下移第 {i+1} 段')
            up.clicked.connect(lambda _checked,index=i:move(index,-1))
            down.clicked.connect(lambda _checked,index=i:move(index,1))
            fields.addWidget(up);fields.addWidget(down)
            rows[i]=row;choices[i]=combo;moves[i]=(up,down)
            ordered_rows.insertWidget(ordered_rows.count()-1,row)
        update_move_buttons()
        warning=QtWidgets.QLabel();warning.setWordWrap(True);layout.addWidget(warning)
        buttons=QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok|QtWidgets.QDialogButtonBox.Cancel)
        single=buttons.addButton('恢复单段',QtWidgets.QDialogButtonBox.ResetRole)
        layout.addWidget(buttons)
        def apply(sequence):
            try:
                if not self.idle() or identity!=(service.path,service.digest):raise ValueError('关节程序已变化，请重新配置')
                if sequence:validate_sequence(program,sequence)
                self._sequence=sequence
                if sequence:self.phase.setCurrentIndex(self.phase.findData(sequence[0][0]))
                self.compact.confirm.setChecked(False)
                self.sync()
                dialog.accept()
            except (ValueError,RuntimeError) as error:warning.setText(str(error))
        buttons.accepted.connect(lambda:apply(tuple((i,choices[i].currentData())
            for i in order if choices[i].currentData())))
        buttons.rejected.connect(dialog.reject)
        single.clicked.connect(lambda:apply(()))
        dialog.resize(620,350)
        try:dialog.exec_()
        finally:dialog.deleteLater()

    def sync(self):
        w=self.window
        identity=(w.service.path,w.service.digest)
        if self._digest!=identity:
            self._sequence=()
            self.visual_mode.setCurrentIndex(0)
            self._digest=identity;self.phase.clear()
            for i,phase in enumerate((w.service.program or {}).get('phases',[])):
                self.phase.addItem(f'{i+1}. {phase["name"]} · {len(phase["waypoints_deg"])}点（须确认为接触段）',i)
            self.phase.setCurrentIndex(-1)
        idle=self.idle()
        for field in [self.profile,self.browse_btn,self.phase,self.transport,self.simple_z_force,
                      *self.wrench_limits.values(),*self.limits.values()]:field.setEnabled(idle)
        self.update_transport_note()
        self.entry_speed.setEnabled(idle);self.wiping_speed.setEnabled(idle)
        self.update_position_buttons()
        self.sequence_button.setEnabled(idle and bool(w.service.program))
        self.phase.setEnabled(idle and not self._sequence)
        self.sequence_note.setText(' → '.join(f'第 {i+1} 段'+('力控' if role=='contact' else '衔接')
            for i,role in self._sequence))
        self.sequence_note.setVisible(bool(self._sequence))
        self.execute.setText('执行已配置的多段力控擦拭' if self._sequence else '执行选中接触段的真实力控擦拭')
        self.execute.setEnabled(idle and w.service.client is not None and bool(w.service.program))
        self.update_rebuild_button()
        self.update_parameters()

    def update_rebuild_button(self, *_):
        if self.rebuild_cancel is not None:
            self.rebuild_button.setText('取消重解')
            self.rebuild_button.setEnabled(not self.rebuild_cancel.is_set())
            return
        w = self.window
        idle = self.idle()
        bound = (w.service.program or {}).get('schema') == EDITOR_PROGRAM_SCHEMA
        self.rebuild_button.setText('离线重解并加载')
        self.rebuild_button.setEnabled(idle and bound and not self._sequence and self.phase.currentIndex() >= 0)

    def rebuild_phase(self):
        if self.rebuild_cancel is not None:
            self.rebuild_cancel.set()
            self.update_rebuild_button()
            self.status.setText('正在取消离线重解。')
            return
        self.update_rebuild_button()
        if not self.rebuild_button.isEnabled():
            return
        w = self.window
        source, source_sha = w.service.path, w.service.digest
        phase = self.phase.currentData()
        output = w.service.data_root / 'force_contact_ik_runs'
        cancel = self.rebuild_cancel = Event()
        self.compact.confirm.setChecked(False)
        self.status.setText('正在读取所选接触段和⑥检查包。')
        self.update_rebuild_button()

        def operation():
            from cleanbot_hardware.contact_ik import rebuild

            def progress(done, total):
                if not cancel.is_set():
                    self.rebuild_progress.emit(f'离线重解已检查 {done}/{total} 点。')

            return rebuild(source, phase, output, expected_sha256=source_sha,
                           cancel=cancel.is_set, progress=progress)

        if w.submit_contact_ik(operation) is None:
            self.rebuild_cancel = None
            self.update_rebuild_button()
            self.status.setText('当前任务尚未结束，离线重解未启动。')

    def finish_rebuild(self):
        cancel, result = self.rebuild_cancel, self.rebuild_result
        self.rebuild_cancel = self.rebuild_result = None
        self.update_rebuild_button()
        if result is None:
            return
        if cancel is not None and cancel.is_set():
            self.status.setText('已取消加载重解结果。')
            return
        w = self.window
        path = result['program_path']
        if (str(w.service.path) != result['source_program_path']
                or w.service.digest != result['source_program_sha256']):
            self.status.setText('当前轨迹已变更。重解结果已保存，可通过⑧导入 '+path)
            return
        restriction_guard = getattr(w, 'active_restrictions_guard', None)
        reason = restriction_guard(w.service.program) if restriction_guard else ''
        if reason:
            self.status.setText(reason+' 重解结果已保存：'+path)
            return
        w.import_path(path)
        if str(w.service.path) != path:
            self.status.setText('重解结果已保存，加载未通过⑧检查。详情见⑧日志。'+path)
            return
        self.phase.setCurrentIndex(0)
        before = result['maximum_adjacent_joint_step_before_deg']
        after = result['maximum_adjacent_joint_step_after_deg']
        summary = (f'已加载第 {result["source_phase_index"] + 1} 段的离线重解结果，共 {result["points"]} 点。'
                   f'最大相邻关节变化 {before:.2f}° → {after:.2f}°。')
        w.progress.setText(summary)
        self.status.setText(summary+' 新关节程序：'+path)
        w.append(summary+'\n'+path)

    def position(self):
        w=self.window;host=self.compact.panel.host
        if w.normal_busy or w.service.busy or host.force_panel.owns_controller:return
        if not self.compact.confirm.isChecked():self.status.setText('请先勾选⑧本次运动确认，再点击首点定位。');return
        if self.phase.currentIndex()<0:self.status.setText('请先选择要定位的接触段。');return
        if not self.profile.text().strip():self.status.setText('请先选择⑦生成的执行配置，以核对实际刷头TCP。');return
        try:
            from cleanbot_hardware.force_execution import load_profile_file
            load_profile_file(self.profile.text().strip());w.configure()
            phase=self.phase.currentData();speed=self.entry_speed.value();profile=self.profile.text().strip()
            allow_split=self.split_entry.isChecked()
            program=w.service.path;epoch=w.service.stop_epoch;w.service.run_cancel.clear()
            self.compact.confirm.setChecked(False)
            self.compact.live_view.begin_run()
            def operation():
                from dataclasses import replace
                from cleanbot_hardware.force_entry import position
                service=w.service;client=service.require()
                with service.guard:service._idle();service.busy=True;service.invalidate()
                if not client.motion_lock.acquire(blocking=False):
                    with service.guard:service.busy=False
                    raise RuntimeError('机械臂运动句柄已占用')
                previous=client.config
                try:
                    client.config=replace(service.config,allow_motion=True)
                    return position(client,service.data_root,program,profile,phase,speed_percent=speed,
                        cancel=lambda:service.run_cancel.is_set() or service.stop_epoch!=epoch,
                        on_feedback=w.moving_feedback.emit,confirmed=True,allow_split_entry=allow_split)
                finally:
                    client.config=replace(previous,allow_motion=False);client.motion_lock.release()
                    with service.guard:service.busy=False
            if w.submit('接触段首点定位',operation) is None:
                self.compact.live_view.end_run('not_dispatched')
                self.status.setText('首点定位未派发；请查看⑧详细日志。');return
            strategy='允许分步进场' if allow_split else '直达进场'
            self.status.setText(f'正在核对所选段首点、活动TCP和进场路径；通过后以{speed}%定位（{strategy}），不启动力控。')
        except Exception as error:w.failure('接触段首点定位',str(error));self.status.setText(str(error))

    def run(self):
        w=self.window;host=self.compact.panel.host
        if w.normal_busy or w.service.busy or host.force_panel.owns_controller:return
        self.visual_report.clear()
        if not self.compact.confirm.isChecked():self.status.setText('请先勾选⑧本次运动确认。');return
        if self.phase.currentIndex()<0:self.status.setText('请明确选择一个接触擦拭段；不默认把进退场用于接触。');return
        if not self.profile.text().strip():self.status.setText('请先选择⑦验证后保存的力传感器配置。');return
        try:
            from cleanbot_hardware.force_execution import load_profile_file
            load_profile_file(self.profile.text().strip())
            settings,limits=self.execution_parameters();w.configure()
            phase=self.phase.currentData();profile=self.profile.text().strip()
            transport=self.transport.currentData();speed=self.wiping_speed.value()
            options={'speed_percent':speed}
            options.update(self.visual_options(settings))
            if transport=='force_joint_stream':
                options.update(frequency_hz=self.frequency.currentData(),
                               verify_endpoint_position=self.endpoint_position_check.isChecked())
            program=w.service.path;digest=w.service.digest;sequence=self._sequence
            entry_speed=self.entry_speed.value();allow_split=self.split_entry.isChecked()
            epoch=w.service.stop_epoch;w.service.run_cancel.clear()
            self.compact.confirm.setChecked(False)
            self.visual_readout.clear()
            self.visual_readout.hide()
            if 'visual_servo' in options:self.visual_report.begin()
            real=host.force_panel.content.visual.real_panel
            real.plot.rows.clear();real.latest=None;real.field.setCurrentIndex(3);real.plot.update()
            self.compact.live_view.begin_run()
            def operation():
                if transport=='force_joint_stream':
                    from cleanbot_hardware.force_stream import execute
                else:
                    from cleanbot_hardware.force_execution import execute
                service=w.service;client=service.require()
                with service.guard:service._idle();service.busy=True
                if not client.motion_lock.acquire(blocking=False):
                    with service.guard:service.busy=False
                    raise RuntimeError('机械臂运动句柄已占用')
                try:
                    def sample(row):
                        host.force_panel.window.real_force_sample.emit(row)
                        w.moving_feedback.emit(row['state'])
                        visual=(row.get('execution') or {}).get('visual_servo')
                        if visual is not None:self.visual_feedback.emit(visual)
                    cancelled=lambda:service.run_cancel.is_set() or service.stop_epoch!=epoch
                    if sequence:
                        from cleanbot_hardware.force_sequence import execute_sequence
                        return execute_sequence(client,service.data_root,program,profile,digest,sequence,execute,settings,limits,
                            entry_speed=entry_speed,allow_split_entry=allow_split,cancel=cancelled,
                            on_sample=sample,on_feedback=w.moving_feedback.emit,
                            on_progress=self.rebuild_progress.emit,contact_options=options)
                    return execute(client,service.data_root,program,profile,settings,phase,limits,
                        cancel=cancelled,on_sample=sample,confirmed=True,**options)
                finally:
                    client.motion_lock.release()
                    with service.guard:service.busy=False
            if w.submit('真实力控擦拭',operation) is None:
                self.visual_report.clear()
                self.compact.live_view.end_run('not_dispatched')
                self.status.setText('任务未派发；请查看⑧日志中的占用或提交失败原因。未开启力控。');return
            self.status.setText(f'擦拭执行速度 {speed}%；正在核对配置、工具、首点和实测力反馈。')
        except Exception as error:w.failure('真实力控擦拭',str(error));self.status.setText(str(error))
