"""⑧ reviewed hardware execution, embedded in the existing D405 application."""
import json
import math
import traceback
import uuid
from dataclasses import replace
from pathlib import Path

from PyQt5 import QtCore,QtWidgets
import config
from cleanbot_hardware.client import HardwareConfig
from cleanbot_hardware.board_service import BoardService
from cleanbot_hardware.gui import MainWindow as HardwareWindow
from cleanbot_hardware import execution_diagnostics as diagnostics
from ui.panels.force_execution_controls import CONTACT_IK_ACTION


class BoardWindow(HardwareWindow):
    log_line=QtCore.pyqtSignal(str)
    moving_feedback=QtCore.pyqtSignal(object)
    entry_feedback=QtCore.pyqtSignal(object)
    program_changed=QtCore.pyqtSignal()
    activity_changed=QtCore.pyqtSignal()
    geometry_imported=QtCore.pyqtSignal(str)
    import_started=QtCore.pyqtSignal()

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        settings=self.service.settings
        self.centralWidget().layout().itemAt(0).widget().setText(
            '⑧ 真机执行 · 复用①共享连接；启动不连接、不上电、不运动。\n'
            '接受⑥整条逆解/模型路径检查通过的关节程序，沿用⑤⑥参数；不重复变换或配置底座/TCP。软件停止不替代物理急停。')
        self._parameter_controls=[]
        self._syncing=False
        box=QtWidgets.QGroupBox('⑧ 执行速度 / ⑥来源参数（只读，不重复补偿）')
        grid=QtWidgets.QGridLayout(box)
        self.speed_cap=QtWidgets.QSpinBox();self.speed_cap.setRange(100,100);self.speed_cap.setValue(100);self.speed_cap.hide()
        self.return_speed=QtWidgets.QSpinBox();self.return_speed.setRange(1,100);self.return_speed.setValue(settings['return_speed_percent'])
        grid.addWidget(QtWidgets.QLabel('API官方参数范围：1–100%；不设额外总上限'),0,0,1,2)
        grid.addWidget(QtWidgets.QLabel('回起点速度（%）'),0,2);grid.addWidget(self.return_speed,0,3)
        # Move the original full-program speed widget into the parameter card.
        old_grid=self.speed.parentWidget().layout();old_grid.removeWidget(self.speed)
        for column in range(6):
            item=old_grid.itemAtPosition(0,column)
            if item and item.widget():item.widget().hide()
        self.speed_label.hide()
        old_grid.removeWidget(self.station_confirm);old_grid.addWidget(self.station_confirm,1,0,1,6)
        grid.addWidget(QtWidgets.QLabel('轨迹指令速度（%）'),1,0);grid.addWidget(self.speed,1,1)
        self.limit_note=QtWidgets.QLabel();self.limit_note.setWordWrap(True);grid.addWidget(self.limit_note,1,2,1,2)
        self.limit_note.setToolTip('直接采用页面API v（1–100）。历史速度字段不参与限速；不修改控制器关节最大速度、加速度、负载或全局倍率。')
        self.speed.setMaximum(100)
        self.speed.setValue(settings['program_speed_percent'])
        self._parameter_controls.extend([self.speed_cap,self.return_speed])
        self.base_pose=self._pose_row(grid,2,'Base 在世界系的安装位姿（mm / °）',settings['base_installation_pose_mm_deg'])
        self.tcp_pose=self._pose_row(grid,4,'刷头TCP 法兰→接触点（mm / °）',settings['tool_tcp_mm_deg'])
        geometry=settings['tool_geometry_mm'];self.geometry={}
        row=QtWidgets.QWidget();sizes=QtWidgets.QGridLayout(row);sizes.setContentsMargins(0,0,0,0)
        for column,(name,label) in enumerate([('shaft_diameter','刷杆直径'),('head_diameter','刷头最大直径'),('total_length','法兰到最远端总长（含刷头）')]):
            field=QtWidgets.QDoubleSpinBox();field.setRange(.1,3000);field.setDecimals(2);field.setSuffix(' mm');field.setValue(geometry[name])
            title=QtWidgets.QLabel(label);title.setWordWrap(True)
            sizes.addWidget(title,0,column);sizes.addWidget(field,1,column);sizes.setColumnStretch(column,1)
            self.geometry[name]=field;self._parameter_controls.append(field)
        grid.addWidget(row,6,0,1,4)
        # Retain compatibility fields for old files/tests, but remove the duplicate
        # editable installation/TCP forms entirely from the visible execution page.
        for index in range(2,7):
            for column in range(4):
                item=grid.itemAtPosition(index,column)
                if item and item.widget():item.widget().hide()
        self.geometry_note=QtWidgets.QLabel();self.geometry_note.setWordWrap(True);grid.addWidget(self.geometry_note,7,0,1,4)
        self.active_tcp=QtWidgets.QLabel('控制器活动工具帧：未读取。刷头TCP已用于轨迹补偿，不在下发时重复设置。')
        self.active_tcp.setWordWrap(True);grid.addWidget(self.active_tcp,8,0,1,4)
        self.centralWidget().layout().insertWidget(3,box)
        self.station_confirm.setText('文件记录的生成站位、现场安装和TCP已核对；完整路径已检查')
        self.air_confirm.setText('仅空载、现场无马桶，不用于接触刷洗；\n已检查底盘/支架/相机支架/线缆不在完整轨迹内')
        self.identity_confirm.setText('现场示教器IP/型号已核对；\n7轴当前角度与只读反馈逐轴一致（不是RViz）')
        self.confirm.setText('允许本次选定动作（一次授权）：\n已核对完整路径及现场净空，物理急停可触达')
        for field,value in zip(self.base,settings['measured_base_xyyaw_mm_deg']):field.setValue(value)
        self.base[2].setToolTip('当前Base相对采图Base的yaw。沿+Z从上往下看：逆时针为正，顺时针90°填−90°。先减XY位移，再取旋转的逆；不要直接修改J1。')
        self.base_pose[5].setToolTip('world→当前Base的安装yaw，用于场景模型一致性核对，不是手眼外参；与采图后的Δyaw属于不同变换。修改后旧模型/程序不再适用。')
        for field in self._parameter_controls+self.base:
            field.valueChanged.connect(self._parameters_changed)
        self.speed.valueChanged.connect(self._parameters_changed)
        self.save_btn.setText('保存⑧执行速度（不修改⑤⑥几何）')
        self.moving_feedback.connect(self._moving_feedback)
        self.entry_feedback.connect(self._entry_feedback)
        choice=QtWidgets.QGroupBox('执行版本：关键点版 / 旧密集版')
        buttons=QtWidgets.QVBoxLayout(choice);row=QtWidgets.QHBoxLayout()
        self.keypoints_btn=QtWidgets.QPushButton('加载45关键点版（46条指令）')
        self.dense_btn=QtWidgets.QPushButton('加载旧密集版（2370条，慢速对照）')
        row.addWidget(self.keypoints_btn);row.addWidget(self.dense_btn);buttons.addLayout(row)
        self.operator_btn=QtWidgets.QPushButton('加载旧空地调试文件（历史20%，实际速度采用当前页面值）')
        buttons.addWidget(self.operator_btn)
        self.operator_opt_in=QtWidgets.QCheckBox('启用6～20%空地调试（不保存授权）：\n已核对现场净空与身份；负载/动力学未验证，不用于接触刷洗')
        self.operator_opt_in.setStyleSheet('color:#a33b00');buttons.addWidget(self.operator_opt_in)
        self.profile_note=QtWidgets.QLabel();self.profile_note.setWordWrap(True);buttons.addWidget(self.profile_note)
        root=self.config_path.parent
        self.keypoints_btn.clicked.connect(lambda:self.import_path(root/'air_run_45_keypoints.json'))
        self.dense_btn.clicked.connect(lambda:self.import_path(root/'air_run_45.json'))
        self.operator_btn.clicked.connect(lambda:self.import_path(root/'air_run_45_keypoints_operator20.json'))
        self.operator_opt_in.toggled.connect(self._operator_mode_changed)
        self.centralWidget().layout().insertWidget(2,choice)
        authoring=QtWidgets.QGroupBox('配置 → 补偿位姿 → 逆解/程序（修改参数会实时更新下表，不运动）')
        authoring_layout=QtWidgets.QVBoxLayout(authoring)
        self.pose_note=QtWidgets.QLabel();self.pose_note.setWordWrap(True);authoring_layout.addWidget(self.pose_note)
        self.pose_table=QtWidgets.QTableWidget(0,8)
        self.pose_table.setHorizontalHeaderLabels(['点/段','X mm','Y mm','Z mm','RX °','RY °','RZ °','状态'])
        self.pose_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.pose_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.pose_table.setMaximumHeight(155);authoring_layout.addWidget(self.pose_table)
        self.regenerate_btn=QtWidgets.QPushButton('按当前配置更新位姿 / 逆解 / 对应程序（不运动）')
        self.regenerate_btn.clicked.connect(self.regenerate_configured);authoring_layout.addWidget(self.regenerate_btn)
        self.centralWidget().layout().insertWidget(4,authoring)
        # Geometric Base/TCP authoring belongs to ⑤⑥, never a second authoring path in ⑧.
        authoring.hide()
        self._profile_label()
        self._sync_parameters()

    def _profile_label(self):
        if not hasattr(self,'profile_note'):return
        if self.service.program and self.service.program.get('schema')=='cleanbot.editor_joint_program.v1':
            self.profile_note.setText('当前：⑥原顺序关节解，MoveJ逐目标停稳；⑧不再逆解/变换/补偿。结束停在末点，不自动返回。当前姿态不同于原种子时，后台重新检查当前→首点，不回旧种子。')
            self.execute_btn.setText(self.service.program['display_name']);self.operator_opt_in.hide();return
        sparse=self.service.program and self.service.program.get('execution_profile')=='keypoint_movej_stop.v1'
        self.profile_note.setText('当前：关键点版。仅下发45关键点＋返回；密集插值只检查，不逐点下发。接触点保留，IK可调整姿态；仅空载，不用于接触刷洗。' if sparse else
            '当前：旧密集版。2370点逐点停稳，保留用于对照。切换版本只加载文件，不连接、不运动。')
        if sparse:self.execute_btn.setText('执行45关键点＋返回（46条指令）')
        mode=bool(self.service.program and self.service.program.get('operator_speed_policy'))
        self.operator_opt_in.hide()
        if mode:self.profile_note.setText('当前：旧空地调试文件。文件历史速度字段不参与本次限速；API v由页面设置（1–100）。负载/动力学未验证，不改控制器负载或全局倍率。')
        if self.service.program and self.service.program.get('configuration_transfer_note'):
            self.profile_note.setText(self.profile_note.text()+'\n新站位有大范围进退场：入场J1约135°，返回约184°；须先在仿真查看完整扫掠并核对现场净空。')

    def import_configured(self,operator):
        try:
            target=self.service.configured_program(operator)
            if target is None:raise ValueError('当前配置尚无完整审核程序；位姿预览已更新，请点“按当前配置更新位姿/逆解”，不能加载旧站位程序代替。')
            self.import_path(target)
        except Exception as error:self.failure('加载配置对应程序',str(error))

    def _update_pose_preview(self):
        if not hasattr(self,'pose_table'):return
        try:
            preview=self.service.configured_preview();targets=preview['targets']
            actual=False;arm=None
            try:
                self.service._geometry_matches()
                if self.service.program and len(self.service.program.get('original_targets',[]))==45:
                    import numpy as np
                    from scipy.spatial.transform import Rotation
                    from cleanbot_hardware.offline_kinematics import Arm
                    if all(max(abs(a-b) for a,b in zip(desired['tcp_base_m'],reviewed['tcp_base_m']))<1e-6
                            for desired,reviewed in zip(targets,self.service.program['original_targets'])):
                        arm=Arm(self.service.data_root/'physical_model.urdf')
                        actual=True
            except Exception:pass
            self.pose_table.setRowCount(len(targets))
            for index,target in enumerate(targets):
                values=target['pose_mm_deg']
                if actual:
                    matrix=arm.fk(np.deg2rad(self.service.program['original_targets'][index]['joint_deg']))
                    values=[*(matrix[:3,3]*1000),*Rotation.from_matrix(matrix[:3,:3]).as_euler('xyz',degrees=True)]
                cells=[f'{target["point_id"]}/{target["segment"]+1}',*[f'{v:.3f}' for v in values],
                    '匹配审核IK' if actual else '补偿目标待IK']
                for column,value in enumerate(cells):self.pose_table.setItem(index,column,QtWidgets.QTableWidgetItem(value))
            self.pose_note.setText('已按当前配置更新45点：'+('下表为已匹配程序的实际IK法兰位姿（允许倾斜≤30°），不是旧关节角。' if actual else
                '下表为当前Base下的补偿目标法兰位姿，尚非可执行IK程序。')+
                ' 始终从采图Base原始目标重算，不累加补偿；world安装位姿只用于场景检查。')
            self.pose_note.setStyleSheet('color:#14652d' if actual else 'color:#9a6500')
        except Exception as error:
            self.pose_table.setRowCount(0);self.pose_note.setText('位姿更新失败：'+str(error));self.pose_note.setStyleSheet('color:#b51621')

    def regenerate_configured(self):
        try:
            self.service.apply_settings(self._values(),persist=True);self.invalidate()
            self.progress.setText('按当前配置导出位姿并更新逆解/匹配程序；只计算，不下发运动。')
            self.submit('按配置更新',self.service.regenerate_configured)
        except Exception as error:self.failure('按配置更新',str(error))

    def _operator_mode_changed(self,enabled):
        try:
            self.service.set_operator_speed_enabled(bool(enabled));self.invalidate()
        except Exception as error:self.failure('调试模式',str(error))
        self.update_buttons()

    def _moving_feedback(self,state):
        self._last_motion_feedback=state
        self.show_joints({'state':state})
        p=state.get('motion_progress')
        if p:
            if p.get('execution_mode')=='canfd_stream':
                if hasattr(self,'compact') and 'visual_servo' in p:
                    self.compact.canfd_observe.feedback(p['visual_servo'])
                stage=p.get('stage')
                if stage=='planning_continuous_curve':
                    self.progress.setText('CANFD：正在重新计算时间规划并核对实际起点，不读写缓存；尚未运动。')
                elif stage=='auditing_continuous_curve':
                    self.progress.setText(f'CANFD：实际起点→首点进场检查{p.get("checked_curve_samples",0)}个样本；'
                        '不读写检查缓存，不扫描内部曲线；尚未运动。')
                elif stage=='waiting_stream_feedback':
                    if p.get('tcp_speed_preview') and hasattr(self,'compact'):
                        self.compact.show_canfd_speed_preview(p['tcp_speed_preview'])
                    self.progress.setText('CANFD：等待独立UDP实际反馈，尚未发送运动。')
                else:
                    self.progress.setText(f'CANFD {p.get("frequency_hz",200)} Hz · {p.get("sent_samples",0)}/{p.get("planned_sample_count",0)}样本 · '
                        f'{p.get("elapsed_s",0):.1f}s · 最大迟到{p.get("maximum_lateness_ms",0):.3f}ms · '
                        f'末点差{p.get("final_target_error_deg",0):.3f}°')
            elif p.get('execution_mode')=='teach_replay':
                stage=p.get('stage')
                if stage=='planning_continuous_curve':
                    self.progress.setText('正在规划连续时间曲线（尚未运动）；保留全部原关节目标。')
                elif stage=='auditing_continuous_curve':
                    self.progress.setText(f'正在检查新连续曲线：边{p.get("checked_edge",0)+1}/{p.get("curve_edges",0)}，'
                        f'已检查{p.get("checked_curve_samples",0)}个样本；尚未运动。')
                elif stage=='preloading_program':
                    self.progress.setText('连续曲线已检查，正在整段预载示教复现文件（尚未运动）。')
                else:
                    self.progress.setText(f'示教式连续 · 程序ID={p.get("controller_program_id")} · '
                        f'运行{p.get("elapsed_s",0):.1f}s · 最近原目标≈{p.get("nearest_original_point_one_based","?")} · '
                        f'末点差{p.get("final_target_error_deg",0):.3f}°')
            elif p.get('execution_mode')=='controller_program':
                if p.get('stage')=='preloading_program':
                    self.progress.setText('正在预载完整程序到控制器（尚未启动）；无64点分批停车。')
                else:
                    self.progress.setText(f'整段连续 r={p.get("blend_r",0)}% · 程序ID={p.get("controller_program_id")} · '
                        f'运行{p.get("elapsed_s",0):.1f}s · 最近原目标≈第{p.get("nearest_original_point_one_based","?")}点（不代表已到位） · '
                        f'整条末点关节差{p.get("final_target_error_deg",0):.3f}°')
            elif p.get('execution_mode')=='connected_exact':
                self.progress.setText(f'连续连接 r={p.get("blend_r",0)}%：{p["phase"]} · '+
                    ('下发/规划中' if p.get('stage')=='queueing' else '等待本批末点反馈')+
                    f' · 本批点{p.get("batch_first_point_one_based","?")}～{p.get("batch_last_point_one_based","?")}' +
                    f' · 估算缓存{p.get("batch_estimated_motion_s",0):.2f}s' +
                    f' · 已接受{p["commands_accepted"]}条（不等于已到位） · API {p["api_speed_percent"]}% · 本批末点关节差{p["maximum_target_error_deg"]:.3f}°')
            else:self.progress.setText(f'运动中：{p["phase"]} · API指令{p["api_speed_percent"]}% · 本段{p["elapsed_s"]:.1f}s · 最大到位差{p["maximum_target_error_deg"]:.3f}°（控制器反馈）')

    def show_joints(self,data):
        super().show_joints(data)
        if hasattr(self,'compact'):
            self.compact.live_view.accept_state(data.get('state',{}),'⑧运动/共享控制器实际反馈')

    def _entry_feedback(self,data):
        self._last_entry_audit=data
        text={'checking':'正在检查当前姿态→轨迹首点；不回旧种子、不修改原关节目标。',
            'passed':'当前→首点进场检查通过；原关节目标保持不变，继续设备检查。',
            'failed':'当前→首点进场检查失败；未下发运动，请查看详细原因。'}
        self.progress.setText(text[data['status']])
        self._diagnostic('ENTRY_PATH_'+data['status'].upper(),'进场段检查',trigger='当前起点不同于⑥种子')

    def _pose_row(self,grid,index,title,values):
        grid.addWidget(QtWidgets.QLabel(title),index,0,1,4)
        row=QtWidgets.QWidget();layout=QtWidgets.QGridLayout(row);layout.setContentsMargins(0,0,0,0);fields=[]
        for i,(name,value) in enumerate(zip(['X','Y','Z','RX','RY','RZ'],values)):
            field=QtWidgets.QDoubleSpinBox();field.setRange(-10000,10000);field.setDecimals(2);field.setValue(value)
            field.setSuffix(' mm' if i<3 else ' °')
            layout.addWidget(QtWidgets.QLabel(name),i//3,2*(i%3));layout.addWidget(field,i//3,2*(i%3)+1)
            layout.setColumnStretch(2*(i%3)+1,1)
            fields.append(field);self._parameter_controls.append(field)
        grid.addWidget(row,index+1,0,1,4);return fields

    def _values(self):
        if self.service.program is not None:
            return dict(self.service.settings,speed_limit_percent=100,return_speed_percent=self.return_speed.value(),
                program_speed_percent=self.speed.value())
        return {'speed_limit_percent':self.speed_cap.value(),'return_speed_percent':self.return_speed.value(),
            'program_speed_percent':self.speed.value(),'tool_tcp_mm_deg':[w.value() for w in self.tcp_pose],
            'base_installation_pose_mm_deg':[w.value() for w in self.base_pose],
            'tool_geometry_mm':{name:w.value() for name,w in self.geometry.items()},
            'measured_base_xyyaw_mm_deg':[w.value() for w in self.base]}

    def _sync_parameters(self):
        if not hasattr(self,'speed_cap'):return
        self._syncing=True
        try:
            for field in (self.return_speed,self.speed):
                field.blockSignals(True);field.setMaximum(100);field.blockSignals(False)
        finally:self._syncing=False
        self._parameters_changed()

    def _parameters_changed(self,*_):
        if self._syncing or not hasattr(self,'tcp_pose'):return
        self._syncing=True
        try:
            for field in (self.return_speed,self.speed):
                field.blockSignals(True);field.setMaximum(100);field.blockSignals(False)
            self.invalidate()
            self.service.apply_settings(self._values())
            requested=self.speed.value()
            self.limit_note.setStyleSheet('color:#56616f')
            self.limit_note.setText(f'API v={requested}%（直接采用页面值）；'+self._speed_source_text()+'。修改速度后重新预检。')
            if self.service.program is None:
                self.limit_note.setText(f'API v={requested}% · 未加载有效关节程序；设置速度不等于授权执行')
            try:self.service._geometry_matches()
            except Exception as error:
                self.geometry_note.setStyleSheet('color:#b51621');self.geometry_note.setText(str(error))
            else:
                self.geometry_note.setStyleSheet('color:#14652d')
                program=self.service.program
                self.geometry_note.setText(('来源于导入文件（只读）：Base 在世界系的安装位姿='+str(program.get('base_installation_pose_mm_deg'))+
                    '；TCP='+str(program.get('tool_tcp_mm_deg'))+'；工具='+str(program.get('tool_geometry_mm'))+
                    '。⑧只下发关节角，不比较另一份配置，不重复应用安装/ΔBase/TCP。') if program else '几何参数由⑤⑥提供，⑧无需重复配置。')
        except Exception as error:self.failure('⑧参数',str(error))
        finally:self._syncing=False;self.update_buttons()

    def import_path(self,path):
        if not hasattr(self,'speed_cap'):return super().import_path(path)
        if self.normal_busy or self.service.busy or (hasattr(self,'peer_busy') and self.peer_busy()):
            self.failure('导入','任务未结束，不能替换轨迹；请先停止并等待结束');return
        self.import_started.emit()
        resolution=None
        try:
            # Revoke even when reading/resolving the next file fails. An old
            # valid program must not remain executable behind a failed import.
            self.service.clear_program();self.confirm.setChecked(False);self.station_confirm.setChecked(False)
            self._last_entry_audit=None;self._last_motion_point=None;self._last_motion_feedback=None
            self.identity_confirm.setChecked(False);self.air_confirm.setChecked(False)
            self.path.setText(str(path));self.update_buttons()
            from calib.trajectory_document import classify,read_json
            candidate=read_json(path);kind=classify(candidate)
            if kind in ('flange_geometry','flange_project','tcp_project','legacy_flange_geometry'):
                self.geometry_imported.emit(str(path))
                self.progress.setText('这是几何轨迹，已转到⑥编辑；需要逆解和完整路径审核后才可执行。不是文件损坏。')
                return
            from cleanbot_hardware.editor_program import REPORT_SCHEMA,resolve_report_program
            if candidate.get('schema')==REPORT_SCHEMA:
                path,resolution=resolve_report_program(path,self.service.data_root)
        except Exception as error:
            self.summary.setPlainText('拒绝导入：'+str(error))
            self.scope_label.setText('未加载可执行程序；旧程序及授权已清除')
            self.start_label.setText('轨迹起点（°）：未导入有效程序')
            self.failure('导入报告/轨迹',str(error));self.update_buttons();return
        if hasattr(self,'operator_opt_in'):self.operator_opt_in.setChecked(False)
        self.service.set_operator_speed_enabled(False)
        requested=self.speed.value();self._syncing=True;self.speed.blockSignals(True)
        try:
            super().import_path(path)
            self.speed.setMaximum(self.speed_cap.value());self.speed.setValue(requested)
        finally:self.speed.blockSignals(False);self._syncing=False
        guard=getattr(self,'active_restrictions_guard',None)
        if guard is not None and self.service.program is not None:
            reason=guard(self.service.program)
            if reason:
                self.service.clear_program();self.confirm.setChecked(False);self.identity_confirm.setChecked(False)
                self.scope_label.setText('当前限制点与程序不一致；旧程序已清除')
                self.summary.setPlainText(reason);self.failure('导入限制点校验',reason);self.update_buttons();return
        self._profile_label()
        self._sync_parameters()
        program=self.service.program
        if program and program.get('schema')=='cleanbot.editor_joint_program.v1':
            evidence=program.get('evidence',{})
            from cleanbot_hardware.editor_program import SAMPLED_PATH_SKIPPED
            skipped=program.get('sampled_path_policy')==SAMPLED_PATH_SKIPPED
            notice=(('端点已查配准参考云' if skipped else '⑥名义路径已查配准参考云') if evidence.get('point_cloud') is not None else
                    '配准点云避碰已关闭' if evidence.get('point_cloud_disabled') is True else '此文件未查配准参考云')
            if skipped:notice='完整路径检查已关闭 · '+notice
            self.scope_label.setText(self.scope_label.text()+' · '+notice)
        if resolution is not None and self.service.path==Path(path).resolve():
            action='找到同次检查绑定的关节程序' if resolution['resolution']=='existing_bound_program' else '按完整检查报告导出关节程序'
            self.append('已识别IK报告，'+action+'（'+str(resolution['points'])+'点）。\n'+json.dumps(resolution,ensure_ascii=False,indent=2))
            self.progress.setText(f'IK报告已解析为{resolution["points"]}点关节程序；导入未运动。确认现场后点击执行。')

    def update_buttons(self,*args):
        super().update_buttons(*args)
        source=(self.service.path,self.service.digest)
        if source!=getattr(self,'_last_source_identity',None):
            self._last_source_identity=source;self.program_changed.emit()
        if hasattr(self,'return_speed'):
            self.move_start_btn.setText(f'移动到起点（API v={self.return_speed.value()}%）')
            for field in self._parameter_controls:field.setEnabled(not self.normal_busy)
            if self.move_start_btn.isEnabled():self.move_start_btn.setToolTip(f'按已检查路径以{self.return_speed.value()}%回起点，到位即停')
            try:self.service._geometry_matches()
            except Exception as error:
                for button in [self.plan_start_btn,self.move_start_btn,self.check_btn,self.execute_btn]:
                    button.setEnabled(False);button.setToolTip(str(error))
            try:self.service._trajectory_speed_matches()
            except Exception as error:
                for button in [self.check_btn,self.execute_btn]:
                    button.setEnabled(False);button.setToolTip(str(error))
        if hasattr(self,'keypoints_btn'):
            self.keypoints_btn.setEnabled(not self.normal_busy and (self.config_path.parent/'air_run_45_keypoints.json').is_file())
            self.dense_btn.setEnabled(not self.normal_busy)
            self.operator_btn.setEnabled(not self.normal_busy and (self.config_path.parent/'air_run_45_keypoints_operator20.json').is_file())
            self.operator_opt_in.setEnabled(not self.normal_busy)
        if hasattr(self,'regenerate_btn'):self.regenerate_btn.setEnabled(not self.normal_busy)
        if hasattr(self,'compact'):self.compact.sync()

    def execute_start_return(self):
        if not self.confirm.isChecked() or not self.identity_confirm.isChecked():
            self.explain_execution('回起点',trigger='点击回起点');return
        super().execute_start_return()
        if self.normal_busy:self.progress.setText(f'回起点执行中（API v={self.return_speed.value()}%）；到位即停，不自动执行45点')

    def save(self):
        try:
            from cleanbot_hardware import board_settings
            values=self._values();self.service.apply_settings(values)
            path=self.service.data_root/'operator_settings.json';stored=board_settings.load(path)
            for name in ('program_speed_percent','return_speed_percent'):stored[name]=values[name]
            board_settings.save(path,stored)
            self.append('⑧速度已保存：'+str(path)+'；未修改⑤⑥几何/地面模型，不保存运动授权')
        except Exception as error:self.failure('保存⑧速度',str(error))

    def append(self,text):
        super().append(text)
        self.log_line.emit(text)

    def _speed_source_text(self):
        program=self.service.program
        if program is None:return '未加载有效执行程序（无文件速度值）'
        if 'max_speed_percent' in program:return f'文件历史速度={program["max_speed_percent"]}%（不参与本次限速）'
        return '文件无历史速度字段（不采用缺省限速）'

    def _capture_worker_failure(self,name,details):
        if not hasattr(self,'_worker_errors'):self._worker_errors={}
        self._worker_errors[name]=details

    def _diagnostic(self,event,action,*,reason=None,exception=None,dispatch='not_dispatched',trigger=None):
        # Logging is cached-only and best effort. It must never block emergency stop/error handling.
        try:
            record=diagnostics.build_record(self,event,action,reason=reason,exception=exception,
                dispatch=dispatch,trigger=trigger)
            text=diagnostics.format_record(record)
            try:
                plain,structured=diagnostics.persist(getattr(self.service,'data_root',self.config_path.parent),record)
                text+='\n日志文件：'+str(plain)+'；'+str(structured)
            except Exception as error:text+='\n日志落盘失败（界面与终端仍保留）：'+type(error).__name__+': '+str(error)
        except Exception as error:
            text=f'[{event}] {action}：{reason or ""}\n诊断快照失败：{type(error).__name__}: {error}\n异常：{exception}'
        self.append(text)
        try:print(text,flush=True)
        except (OSError,UnicodeError):pass

    def explain_execution(self,action='执行',trigger='手动打印原因'):
        self._diagnostic('READ_ONLY_GATE_REPORT',action,trigger=trigger)

    def failure(self,name,error):
        if hasattr(self,'compact'):
            if name in ('执行','执行配置'):
                self.compact.canfd_observe.report.failed()
            elif name=='真实力控擦拭':
                self.compact.force_controls.visual_report.failed()
        if name == CONTACT_IK_ACTION:
            getattr(self, '_worker_errors', {}).pop(name, None)
            self.compact.force_controls.status.setText(str(error))
            self.append(name+'：'+str(error))
            return
        if name in ('执行','停止','真实力控擦拭','接触段首点定位') and hasattr(self,'compact'):self.compact.live_view.end_run('failed')
        if name=='接触段首点定位' and hasattr(self,'compact'):
            self.compact.force_controls.status.setText('首点定位失败：'+str(error)+'；未启动力控，详情见⑧日志。')
        details=getattr(self,'_worker_errors',{}).pop(name,None)
        if details is None:
            trace=traceback.format_exc()
            details={'message':str(error),'traceback':trace if trace.strip()!='NoneType: None' else None,
                     'source':'synchronous_or_guard'}
        self._diagnostic('OPERATION_FAILED',name,reason=str(error),exception=details,
            dispatch='worker_or_synchronous_operation_check_motion_journal' if details.get('source')!='synchronous_or_guard' else 'not_dispatched')
        super().failure(name,str(error) or type(error).__name__)

    def execute(self):
        pending_execution=getattr(self,'pending_execution',None)
        if self.service.program is None and pending_execution is not None and pending_execution():
            return
        if not self.confirm.isChecked():
            self.explain_execution(trigger='执行未授权');return
        if hasattr(self,'compact') and self.compact.direct_mode:
            if self.normal_busy:
                self.explain_execution(trigger='任务未结束，不能重复执行');return
            identified=self.identity_confirm.isChecked()
            if not identified:
                self.explain_execution(trigger='现场设备反馈未确认');return
            self.confirm.setChecked(False)
            self._submit_checked_execution(identified,self.service.stop_epoch)
            return
        self._diagnostic('MOTION_ACTION_REQUESTED','执行',trigger='点击执行，消耗单次授权之前')
        super().execute()

    def _submit_checked_execution(self,identified,stop_epoch):
        try:
            self.configure()
            options=self.compact.canfd_observe.options() if hasattr(self,'compact') else {}
        except Exception as error:self.failure('执行配置',str(error));return
        selection=self.service.execution_selection
        self._diagnostic('MOTION_ACTION_REQUESTED','执行',trigger='点击执行：先自动预检，通过后运动')
        self.submit('执行',lambda:self.service.execute_checked(
            operator_confirmed=True,controller_identity_confirmed=identified,expected_selection=selection,
            expected_stop_epoch=stop_epoch,on_point=lambda phase,index,state:self.point_signal.emit(phase,index,state),
            **options))

    def precheck(self):
        if self.service.start_return is not None:
            self.explain_execution('预检',trigger='已有回起点计划时点击预检')
        super().precheck()

    def success(self,name,data):
        if hasattr(self,'compact'):
            if name=='执行':
                self.compact.canfd_observe.report.result(data.get('connected_summary'))
            elif name=='真实力控擦拭':
                self.compact.force_controls.visual_report.result(data)
        if name == CONTACT_IK_ACTION:
            self.compact.force_controls.rebuild_result = data
            return
        if name=='接触段首点定位':
            self.compact.live_view.end_run('completed')
            self.append('接触段首点定位完成：'+json.dumps(data,ensure_ascii=False,indent=2))
            split=data.get('entry_strategy')=='split_movej'
            self._diagnostic('OPERATION_COMPLETED',name,dispatch='split_movej_contact_entry_completed' if split
                else 'single_movej_contact_entry_completed')
            error=data['last_feedback']
            self.progress.setText(('分步进场完成。' if split else '')+f'已到“{data["phase_name"]}”首点关节目标。'
                f'控制器TCP偏差 {error["tcp_position_error_mm"]:.3f} mm / {error["tcp_angle_error_deg"]:.3f}°。')
            self.compact.force_controls.status.setText(
                '擦拭启动时按当前轨迹偏离设置检查刷头位置。首点定位报告 '+data['report_path'])
            return
        if name=='真实力控擦拭':
            if 'sequence' in data:
                self.compact.live_view.end_run('completed')
                self.append('多段力控完成：'+json.dumps(data,ensure_ascii=False,indent=2))
                self._diagnostic('OPERATION_COMPLETED',name,dispatch='force_sequence_completed')
                count=sum(role=='contact' for _,role in data['sequence'])
                self.progress.setText(f'已完成 {count} 个接触段，每段结束后已退出力控。')
                self.compact.force_controls.status.setText('多段报告：'+data['report_path'])
                return
            endpoint_skipped=data.get('endpoint_position_check_enabled') is False
            self.compact.live_view.end_run('stopped' if endpoint_skipped else 'completed')
            self.append('真实力控擦拭结束：'+json.dumps(data,ensure_ascii=False,indent=2))
            self._diagnostic('OPERATION_COMPLETED',name,
                dispatch='force_control_stopped_after_settling' if endpoint_skipped else 'force_control_stopped_after_completion')
            self.progress.setText('关节参考已发完，机械臂已停稳并退出力位混合。末点位置验收关闭。'
                if endpoint_skipped else '选定接触段执行完成，已退出力位混合；请检查⑦实测力曲线与报告。')
            self.compact.force_controls.status.setText('报告：'+data['report_path'])
            return
        if name=='连续曲线规划':
            self.append('连续曲线规划完成（未运动）：'+json.dumps(data,ensure_ascii=False,indent=2))
            if data.get('interpolate_points') is False:
                text=(f'{data["original_points"]} 个原始点 / {data["duration_s"]:.3f}s，固定周期动态检查通过。'
                    '执行前仍须检查实际进场和模型路径。')
            else:text=(f'保留{data["original_points"]}点 / {data["duration_s"]:.1f}s；'
                f'{data["interior_nonstationary_knots"]}个中间点带速度通过，'
                f'{data["interior_stationary_knots"]}个中间点需停稳；'+
                ('内部曲线未逐样本检查；每次重新计算，不读写缓存。'
                 if data.get('curve_geometry_checked') is False else '新曲线采样检查已通过。'))
            if 'planned_tcp_speed' in data:
                self.compact.show_canfd_speed_preview(data)
            self.progress.setText(text)
            if hasattr(self,'compact'):
                self.compact.timing_note.setText(text);self.compact.timing_note.setToolTip(data['plan_path'])
            return
        if name=='时间规划':
            self.append('时间规划完成（不运动）：'+json.dumps(data,ensure_ascii=False,indent=2))
            self.progress.setText(f'时间规划已保存：{data["points"]}点，预计{data["duration_s"]:.1f}s；'
                '各点速度/加速度为0；原关节文件和执行方式未改变。')
            if hasattr(self,'compact'):
                self.compact.timing_note.setText(f'{data["points"]}点 / {data["duration_s"]:.1f}s；只改时间，尚未透传执行。')
                self.compact.timing_note.setToolTip(data['plan_path'])
            return
        if name in ('执行','停止') and hasattr(self,'compact'):self.compact.live_view.end_run('completed' if name=='执行' else 'stopped')
        if name=='状态刷新':
            self.show_joints(data)
            text=json.dumps(data,ensure_ascii=False,indent=2)
            if text!=self.state_text.toPlainText():self.state_text.setPlainText(text)
            self._active_frame(data);return
        self._diagnostic('OPERATION_COMPLETED',name,
            dispatch='worker_completed_check_motion_journal' if name in ('执行','回起点','停止') else 'no_motion_action')
        super().success(name,data)
        if name=='执行' and data.get('phase_index') is not None:
            self.progress.setText(f'第 {data["phase_index"]+1} 段（{data["phase_name"]}）已到末点停稳。')
        if name=='按配置更新':
            if data.get('matched_reviewed_program'):
                self.import_path(data['matched_reviewed_program'])
                self.progress.setText('当前配置的45点位姿/逆解/审核程序已更新并导入；未运动。请重新核对身份、回起点并预检。')
            else:
                self.progress.setText(f'配置后位姿已导出，IK {data.get("ik_points",0)}/45；候选仍需完整审核，未自动授权运动。')
            summary={key:value for key,value in data.items() if key!='actual_ik_poses'}
            self.append(json.dumps(summary,ensure_ascii=False,indent=2));self._update_pose_preview()
        if name in ['执行','回起点','断开'] and hasattr(self,'operator_opt_in'):self.operator_opt_in.setChecked(False)
        if name in ['连接','读取']:
            self._active_frame(data)
            if self.service.client is not None:self.service.client.motion_feedback=self.moving_feedback.emit
        if name in ['回起点','规划回起点']:self._active_frame(data['snapshot'])

    def _active_frame(self,data):
        if not hasattr(self,'active_tcp'):return
        frame=data.get('tool_frame',{});p=frame.get('pose')
        if isinstance(p,list) and len(p)==6:
            values=[v*1000 for v in p[:3]]+[math.degrees(v) for v in p[3:]]
            self.active_tcp.setText('控制器活动工具帧 '+str(frame.get('name',''))+'（mm/°）：'+str([round(v,3) for v in values])+
                '。控制器记录负载='+str(frame.get('payload','未返回'))+' kg（实物负载未测量，未改写）。刷头TCP已在轨迹中补偿，不重复设置。')

    def on_point(self,phase,index,state):
        if hasattr(self,'compact'):self.compact.live_view.mark_reached(phase,index)
        self._last_motion_point={'phase':phase,'point_index_zero_based':index,'state':state}
        super().on_point(phase,index,state)
        self.show_joints({'state':state})
        self.progress.setText(f'{phase} · 第{index+1}个关节点：控制器反馈到位（请现场核对本体）')
        program=self.service.program
        if program and program.get('execution_profile')=='keypoint_movej_stop.v1':
            offset=0
            for item in program['phases']:
                if item['name']==phase:break
                offset+=len(item['waypoints_deg'])
            target=next((p['point_id'] for p in program['original_targets'] if p['command_index']==offset+index),None)
            label=f'关键点{target}/45' if target else '必要转场/返回'
            self.progress.setText(f'{label}：控制器反馈到位（请现场核对本体），未逐个执行密集检查采样')

    def submit(self,name,operation,stop=False):
        if self.normal_busy and not stop:
            self._diagnostic('BLOCKED_BEFORE_DISPATCH',name,reason='另一任务仍在执行，此次未派发',trigger='submit')
            return None
        if not stop and hasattr(self,'operation_guard'):
            reason=self.operation_guard()
            if reason:
                self.failure(name,reason);return None
        if not hasattr(self,'_diagnostic_attempt_ids'):self._diagnostic_attempt_ids={}
        self._diagnostic_attempt_ids[name]=uuid.uuid4().hex
        if name in ('执行','回起点'):
            self._last_motion_point=None;self._last_motion_feedback=None;self._last_entry_audit=None
        self._diagnostic('OPERATION_SUBMITTED',name,dispatch='worker_pending',trigger='submit')
        if name=='执行' and hasattr(self,'compact'):
            self.compact.live_view.begin_run()
            self.compact.canfd_observe.begin()
        result=super().submit(name,operation,stop)
        if name=='执行':
            index=self.service.execution_phase_index
            target='首点' if index is None else f'第 {index+1} 段首点'
            cfg=self.service.config
            scope=('进场两端' if cfg.execution_mode=='canfd_stream' and not cfg.canfd_sample_startup_geometry
                   else f'当前→{target}的进场路径')
            self.progress.setText(f'正在核对轨迹文件、设备状态及{scope}；完成检查前不运动。')
        self.activity_changed.emit()
        return result

    def submit_contact_ik(self, operation):
        # The offline worker uses the same job lifecycle. The motion connection guard
        # belongs to submit(), which is used for controller-facing operations.
        if self.normal_busy or self.service.busy or (hasattr(self, 'peer_busy') and self.peer_busy()):
            return None
        worker = super().submit(CONTACT_IK_ACTION, operation)
        self.activity_changed.emit()
        return worker

    def finished(self,thread,worker,stop):
        super().finished(thread,worker,stop)
        if worker.name=='执行' and hasattr(self,'compact'):
            self.compact.canfd_observe.finish()
        if worker.name == CONTACT_IK_ACTION:
            self.compact.force_controls.finish_rebuild()
        self.activity_changed.emit()


class TrajectoryPanel(QtWidgets.QWidget):
    def __init__(self,host):
        super().__init__(host);self.host=host
        root=Path(config.ROOT_DIR)/'motion_data'
        self.data_root=root
        self.pending_ik=None
        cfg=HardwareConfig.load(root/'config.json')
        from cleanbot_hardware.shared_connection import SharedConnectionClient
        self.service=BoardService(cfg,root,self.can_acquire,
            client_factory=lambda values:SharedConnectionClient(values,self.host.client,self.host._robot_info))
        # Start empty: only the program explicitly sent from ⑥/imported now may run.
        # Never silently select a historical 45-point program after restarting.
        program=None
        self.window=BoardWindow(root/'config.json',program,service=self.service)
        self.window.operation_guard=self.can_acquire
        self.window.pending_execution=self.execute_ik_preview
        self.window.peer_busy=lambda:getattr(self.host,'force_panel',None) is not None and self.host.force_panel.owns_controller
        self.window.active_restrictions_guard=self.restriction_program_guard
        self.window.diagnostics_context_provider=lambda:{'host_state':getattr(self.host,'_state',{}),
            'robot_info':getattr(self.host,'_robot_info',{}),'source':'cached_host_feedback_only'}
        self.window.point_signal.connect(self.window.on_point)
        self.window.log_line.connect(lambda text:self.host.log('INFO','⑧ '+text))
        self.window.geometry_imported.connect(self.route_geometry)
        self.window.import_started.connect(self.clear_pending_ik)
        self.window.activity_changed.connect(self.host._sync_trajectory_ownership)
        self.window.setParent(self)
        self.window.hide()
        body=self.window.takeCentralWidget()
        outer=QtWidgets.QVBoxLayout(self);outer.setContentsMargins(0,0,0,0)
        notice=QtWidgets.QLabel(
            '⑧ 真机执行：与①②④共享同一个SDK连接，无需重新连接；运动/规划时其他运动入口互锁。\n'
            '几何文件可送入⑥编辑/离线IK，但不能冒充已审核运动程序。'
            '板端回起点使用官方离线自碰撞算法+工具包络+地面界限检查，不提供OMPL绕障。')
        notice.setWordWrap(True);notice.setStyleSheet('background:#fff0da;color:#672700;padding:8px')
        outer.addWidget(notice);outer.addWidget(body)
        self.window.check_btn.setText('45点轨迹预检（回起点后，不运动）')
        self.window.connect_btn.clicked.disconnect()
        self.window.connect_btn.setText('到①连接（所有页面共用）')
        self.window.connect_btn.clicked.connect(lambda:self.host.tabs.setCurrentIndex(0))
        self.window.disconnect_btn.hide()
        self.window.stop_btn.clicked.disconnect()
        self.window.stop_btn.clicked.connect(self.request_stop)
        self.window.ip.setReadOnly(True);self.window.port.setReadOnly(True)
        self.geometry_notice=QtWidgets.QLabel('⑥的新轨迹可送到这里查看类型与审核状态；默认不运动。')
        self.geometry_notice.setWordWrap(True);outer.insertWidget(1,self.geometry_notice)
        self.ik_btn=QtWidgets.QPushButton('对⑥几何轨迹做离线IK / 自碰撞 / 地面诊断（不运动）')
        outer.insertWidget(2,self.ik_btn);self.ik_btn.clicked.connect(self.audit_pending)
        self.ik_btn.setEnabled(False);self._ik_worker=None
        self._shared_arm=None
        # Compact presentation reuses the original operations and service gates, not a second executor.
        from ui.panels.compact_execution import CompactExecution
        outer.removeWidget(body);outer.removeWidget(self.ik_btn);self.ik_btn.hide()
        notice.setText('⑧ 真机执行 · 复用①连接。确认后检查当前姿态→首点，再执行原关节轨迹；无需先回旧种子。启动/导入/改速不运动。')
        self.compact=CompactExecution(self,body);outer.addWidget(self.compact)
        self.geometry_notice.hide()

    @property
    def owns_controller(self):
        return self.window.normal_busy or self.service.busy

    def can_acquire(self):
        if getattr(self.host,'force_panel',None) is not None and self.host.force_panel.owns_controller:return '⑦力控任务尚未结束'
        if not self.host.client.connected:return '请先在①连接机械臂，⑧复用连接，不另建连接'
        if self.host._robot_pending:return '①页机械臂命令尚未结束，请等待后再连接⑥'
        if self.host._dragging:return '请先停止拖动示教'
        for name in ['_capture_worker','_stitch_worker']:
            worker=getattr(self.host,name,None)
            if worker is not None and worker.isRunning():return '采集/拼接任务尚未结束，请先停止并等待收尾'
        return self.restriction_program_guard(self.service.program)

    def restriction_program_guard(self,program):
        """Do not execute an older bundle behind newly authored active restrictions."""
        if program is None:return ''
        author=getattr(self.host,'authoring_panel',None)
        if author is None:return ''
        from cleanbot_hardware.restriction_points import normalize_config,empty_config,config_digest,active_config
        try:
            current=normalize_config(author.editor.doc.metadata.get('restriction_config',empty_config()))
            if active_config(current):
                frozen=normalize_config(program.get('restriction_config',empty_config()))
                if config_digest(current)!=config_digest(frozen):
                    return '当前⑥限制点与此关节程序不一致；不能执行旧限制配置。请在⑥重新检查并送⑧。'
        except Exception as error:return '当前限制点配置无效：'+str(error)
        return ''

    def sync_connection(self):
        """Event driven from the host's connect/disconnect result; no SDK I/O here."""
        owner=self.host.client
        arm=owner._arm if owner.connected else None
        if arm is self._shared_arm:return
        self.service.invalidate();self.window.confirm.setChecked(False);self.window.identity_confirm.setChecked(False)
        if self.service.client is not None:self.service.client.disconnect()
        self.service.client=None;self._shared_arm=arm
        self.compact.live_view.set_connected(False)
        if arm is not None:
            ip,port=owner.address.rsplit(':',1)
            self.service.config=replace(self.service.config,ip=ip,port=int(port),allow_motion=False)
            from cleanbot_hardware.shared_connection import SharedConnectionClient
            client=SharedConnectionClient(self.service.config,owner,self.host._robot_info)
            try:client.connect()
            except Exception as error:
                self.window.failure('共享连接校验',str(error));self.window.update_buttons();return
            self.service.client=client
            client.motion_feedback=self.window.moving_feedback.emit
            client.entry_audit_feedback=self.window.entry_feedback.emit
            self.compact.live_view.set_connected(True)
            for widget,value in ((self.window.ip,ip),(self.window.port,int(port))):
                old=widget.blockSignals(True)
                if isinstance(widget,QtWidgets.QLineEdit):widget.setText(value)
                else:widget.setValue(value)
                widget.blockSignals(old)
        self.window.update_buttons()

    def update_feedback(self,state):
        if self.service.client is not None:self.window.show_joints({'state':state})

    def feedback_failed(self,message):
        self.compact.live_view.feedback_failed(message)

    def route_geometry(self,path):
        if self.owns_controller:
            self.window.failure('导入','任务未结束，不能替换轨迹');return
        # Loading geometry must also revoke the old executable program.
        self.service.path=self.service.program=self.service.digest=None;self.service.invalidate()
        self.window.confirm.setChecked(False);self.window.identity_confirm.setChecked(False)
        self.window.update_buttons()
        self.host.authoring_panel.import_path(path);self.host.tabs.setCurrentIndex(5)

    def receive_ik_preview(self,path,report,signature):
        if self.owns_controller or self.window.peer_busy():
            raise ValueError('⑧任务未结束，不能替换轨迹')
        from cleanbot_hardware.editor_program import _phases,digest
        settings=report['settings']
        view=dict(phases=_phases(report['rows']),tool_tcp_mm_deg=settings['tool_tcp_mm_deg'],
                  tool_geometry_mm=settings['tool_geometry_mm'],restriction_config=report['restriction_config'])
        report_digest=digest(path)
        self.service.clear_program()
        self.pending_geometry=None
        self.pending_ik=dict(path=Path(path),report_sha256=report_digest,signature=signature,view=view,points=report['points'],
                             cloud_bound=bool((report.get('point_cloud_check') or {}).get('asset_sha256')),
                             result_path=Path(path),worker=None,skip_sampled_path=False)
        w=self.window
        for check in (w.confirm,w.station_confirm,w.identity_confirm,w.air_confirm):
            check.setChecked(False)
        w.path.setText(str(path))
        w.summary.clear()
        w.scope_label.setText('当前是⑥逐点逆解预览')
        w.start_label.setText('路径待检查')
        w.progress.setText('已收到逐点关节解。完整路径检查由手动启动，也可为本轨迹关闭。')
        w.update_buttons()

    def clear_pending_ik(self):
        if self.pending_ik is None:
            return
        self.pending_ik=None
        if self.service.program is None:
            self.window.path.clear()
            self.window.scope_label.setText('请重新导入轨迹或从⑥发送')
            self.window.start_label.setText('轨迹起点（°）：未加载程序')
            self.window.progress.setText('预览已清除。')
        self.window.update_buttons()

    def receive_geometry(self,path):
        from calib.trajectory_document import load_geometry_document
        doc=load_geometry_document(path)
        if self.owns_controller:raise ValueError('⑧任务未结束，不能替换轨迹')
        self.clear_pending_ik()
        self.pending_geometry=Path(path)
        count=sum(len(s.xyz) for s in doc.segments)
        # Invalidate the old program: it must not run after a new geometric path is selected.
        self.service.path=self.service.program=self.service.digest=None;self.service.invalidate()
        self.window.confirm.setChecked(False);self.window.identity_confirm.setChecked(False)
        self.window.path.setText(str(path));self.window.summary.setPlainText(json.dumps({
            'type':'笛卡尔法兰几何轨迹','points':count,'frame':doc.frame,'TCP':'已反算，勿重复补偿',
            'execution_ready':False,'next':'⑥可编辑与保存；新轨迹须逆解及完整路径审核，⑧只执行审核后的关节程序'},
            ensure_ascii=False,indent=2))
        self.geometry_notice.setText('已接收⑥几何轨迹：'+str(path)+'；旧程序授权已清除，尚未下发。')
        self.window.progress.setText('几何轨迹已收到；请先运行官方逆解/路径诊断。未发送运动。')
        self.window.plan_start_btn.hide();self.window.move_start_btn.hide()
        self.ik_btn.setEnabled(True)
        self.window.update_buttons()

    def audit_pending(self):
        if self.owns_controller:return
        authoring=self.host.authoring_panel
        if self.pending_ik is not None:
            if self.pending_ik['skip_sampled_path']:
                try:self._load_without_sampled_path(self.pending_ik)
                except (OSError,ValueError,RuntimeError) as error:self.window.progress.setText(str(error))
            else:
                self._check_pending_ik(authoring)
            return
        if not any(len(s.xyz) for s in authoring.editor.doc.segments) and getattr(self,'pending_geometry',None):
            authoring.import_path(self.pending_geometry)
        self.host.tabs.setCurrentIndex(5);authoring.ik_toggle.setChecked(True)
        authoring.ik_panel.sync_document()
        self.geometry_notice.setText('逆解与点级容差已移至⑥；⑧不再计算或自动移动。')

    def can_skip_sampled_path(self):
        pending=self.pending_ik
        if pending is None:return False
        ik=self.host.authoring_panel.ik_panel
        result=ik.result or {}
        return (result.get('verification_mode')=='point_only'
                and result.get('check_scope',{}).get('ground_checked') is True
                and result['continuous_validation']['max_segment_step_deg']==ik.max_segment_step.value())

    def set_skip_sampled_path(self,checked):
        if self.pending_ik is None or self.owns_controller:return
        self.pending_ik['skip_sampled_path']=bool(checked and self.can_skip_sampled_path())
        self.window.progress.setText('本轨迹已关闭完整路径检查。' if self.pending_ik['skip_sampled_path']
                                     else '完整路径检查等待手动启动。')
        self.window.invalidate()

    def execute_ik_preview(self):
        pending=self.pending_ik
        if pending is None:return False
        w=self.window
        if not pending['skip_sampled_path'] or not self.can_skip_sampled_path():
            w.progress.setText('可手动检查路径，或为本轨迹关闭完整路径检查。')
            return True
        reason=self.can_acquire()
        if (reason or self.owns_controller or self.service.client is None or self.compact._request_blocked
                or not all(check.isChecked() for check in (w.confirm,w.identity_confirm,w.station_confirm))):
            w.progress.setText(reason or '请确认设备、路径净空及本次运动授权')
            return True
        client,epoch=self.service.client,self.service.stop_epoch
        w.confirm.setChecked(False)
        try:
            self._load_without_sampled_path(pending)
            if (self.service.client is client and self.service.stop_epoch==epoch
                    and self.host.tabs.currentIndex()==7 and not self.can_acquire()):
                w._submit_checked_execution(True,epoch)
        except (OSError,ValueError,RuntimeError) as error:
            w.progress.setText(str(error))
            w.update_buttons()
        return True

    def _load_without_sampled_path(self,pending):
        from cleanbot_hardware.editor_program import digest,export
        ik=self.host.authoring_panel.ik_panel
        if (self.pending_ik is not pending or not pending['skip_sampled_path'] or not self.can_skip_sampled_path()
                or ik._result_signature!=pending['signature'] or ik.signature()!=pending['signature']
                or ik.report_path!=pending['path'] or digest(pending['path'])!=pending['report_sha256']):
            raise ValueError('⑥轨迹或逐点逆解结果已更新，请重新送⑧')
        path=export(pending['path'],self.data_root,skip_sampled_path=True)
        with self.compact.canfd_observe.loading_preview(pending['report_sha256']):
            self.window.import_path(path)
        if self.service.path!=path.resolve() or self.service.program['phases']!=pending['view']['phases']:
            raise ValueError('⑧未成功加载本次关节轨迹，请查看日志')
        self.window.progress.setText('已加载关节程序。本轨迹的完整路径检查已关闭。')

    def _check_pending_ik(self,authoring):
        pending=self.pending_ik
        ik=authoring.ik_panel
        try:
            if self.window.peer_busy():
                raise ValueError('⑦任务未结束，请等待后再检查路径')
            if (ik._result_signature!=pending['signature'] or ik.signature()!=pending['signature']
                    or ik.report_path!=pending['result_path']):
                raise ValueError('⑥轨迹或逆解结果已更新，请重新送⑧')
            def started(worker):
                pending['worker']=worker
                self.window.progress.setText('正在离线检查当前关节路径…')
                worker.progress.connect(self._pending_ik_progress)
                worker.finished.connect(lambda:self._finish_ik_preview_check(authoring,pending))
                self.window.update_buttons()
            if ik.result.get('geometric_checks_passed'):
                if ik.result.get('point_cloud_review',{}).get('status') in ('pending','failed'):
                    ik.start_cloud_check(on_started=started)
                else:
                    self._load_checked_preview(authoring)
                    return
            else:
                ik.start_path_test(on_started=started)
            if pending['worker'] is None:
                raise ValueError(ik.status.text())
        except (OSError,ValueError) as error:
            self.window.progress.setText(str(error))
            self.window.update_buttons()

    @QtCore.pyqtSlot(int,str)
    def _pending_ik_progress(self,_percent,message):
        if self.pending_ik is not None:self.window.progress.setText(message)

    def _finish_ik_preview_check(self,authoring,pending):
        if self.pending_ik is not pending:
            return
        pending['worker']=None
        ik=authoring.ik_panel
        if ik.report_path==pending['result_path'] or ik._result_signature!=pending['signature']:
            self.window.progress.setText(ik.status.text())
            self.window.update_buttons()
            return
        pending['result_path']=ik.report_path
        if ik.result['failures']:
            first=ik.result['failures'][0]
            self.window.progress.setText(f'路径未通过。第{first["segment"]+1}段第{first["index"]+1}点，{first["reason"]}')
        elif ik.result.get('point_cloud_review',{}).get('status')=='failed':
            collision=ik.result['point_cloud_review']['failure']
            self.window.progress.setText(f'配准点云检查未通过。第{collision["segment"]+1}段第{collision["index"]+1}点，{collision["reason"]}')
        elif ik.result.get('point_cloud_review',{}).get('status')=='pending':
            self.window.progress.setText('连线和插值已通过。按当前配置，点“检查配准点云并加载”继续。')
        else:
            self._load_checked_preview(authoring)
        self.window.update_buttons()

    def _load_checked_preview(self,authoring):
        from cleanbot_hardware.editor_program import digest
        try:report_sha256=digest(authoring.ik_panel.report_path)
        except (OSError,TypeError,ValueError):report_sha256=None
        with self.compact.canfd_observe.loading_preview(report_sha256):
            authoring.send()
        if self.service.program is None:
            self.window.progress.setText(authoring.note.text())
        else:
            self.window.progress.setText('路径检查通过，已加载关节程序。请在执行前核对现场。')

    def _audit_finished(self):
        worker=self._ik_worker;self._ik_worker=None
        self.window.normal_busy=False;self.window.update_buttons();self.host._sync_trajectory_ownership()
        self.ik_btn.setEnabled(True)
        if worker is not None:worker.deleteLater()

    def request_stop(self):
        authoring=getattr(self.host,'authoring_panel',None)
        if authoring is not None and authoring.ik_panel.worker is not None:
            authoring.ik_panel.cancel();return
        if self._ik_worker is not None:
            self._ik_worker.requestInterruption()
            self.geometry_notice.setText('正在取消离线诊断；本任务未发送运动命令。')
            return
        if self.service.client is not None:
            self.window.submit('停止',self.service.stop,stop=True)
        else:
            self.service.run_cancel.set();self.service.invalidate()
            self.host.log('WARN','⑥ 未连接：已取消待处理任务，未发送运动命令')

    def shutdown(self):
        authoring=getattr(self.host,'authoring_panel',None)
        if authoring is not None and not authoring.ik_panel.shutdown():
            self.host.log('WARN','⑥逆解尚未结束，已请求取消，请稍后关闭');return False
        # A stopped offline worker may still have its queued UI cleanup pending.
        if authoring is not None and authoring.ik_panel.worker is not None:
            authoring.ik_panel.finished()
        if self._ik_worker is not None:
            self._ik_worker.requestInterruption();self._ik_worker.wait()
        if self.window.normal_busy or self.service.busy or self.window.jobs:
            self.host.log('WARN','⑥任务尚未结束，先停止并等待；关闭窗口不等于急停')
            return False
        self.service.disconnect();return True
