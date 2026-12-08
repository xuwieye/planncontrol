"""⑥ editor-integrated bounded official IK. No automatic connection or motion."""
import copy
import hashlib
import json
from pathlib import Path
import time
import uuid
import numpy as np
from scipy.spatial.transform import Rotation
from PyQt5 import QtCore,QtWidgets
from calib import ik_constraints as bounds
from calib import joint_preference as joints
from calib import trajectory_document as td
from cleanbot_hardware.rxr75_singularity import (MAX_SEGMENT_STEP_DEG, MIN_CONFIGURED_STEP_DEG,
    MAX_CONFIGURED_STEP_DEG, validate_max_segment_step_deg)
from ui.widgets.section import ScrollPage
from ui.widgets.ik_result_table import IKResultModel
from calib.ik_preferences import Preferences,spec_digest,SCHEMA as PREFERENCES_SCHEMA
import config


def _tolerance_grid():
    grid=QtWidgets.QGridLayout()
    for column,label in enumerate(('偏差','下界','上界')):
        grid.addWidget(QtWidgets.QLabel(label),0,column)
    fields=[]
    for i,label in enumerate(('ΔX mm','ΔY mm','ΔZ mm','ΔRX °','ΔRY °','ΔRZ °'),1):
        grid.addWidget(QtWidgets.QLabel(label),i,0)
        maximum=1e6 if i<=3 else bounds.ANGLE_LIMIT_DEG
        pair=[]
        for column in (1,2):
            field=QtWidgets.QDoubleSpinBox();field.setDecimals(3);field.setRange(-maximum,maximum)
            grid.addWidget(field,i,column);pair.append(field)
        fields.append(pair)
    return grid,fields


def _tolerance_values(tolerance):
    return (tolerance['xyz_min_mm']+tolerance['rpy_min_deg'],
        tolerance['xyz_max_mm']+tolerance['rpy_max_deg'])


def _show_tolerance(fields,tolerance):
    low,high=_tolerance_values(tolerance)
    for pair,a,b in zip(fields,low,high):
        pair[0].setValue(a);pair[1].setValue(b)


def _read_tolerance(fields,*,original=None,displayed=None):
    low=[pair[0].value() for pair in fields];high=[pair[1].value() for pair in fields]
    if original is not None:
        # Older geometry files can store more precision than the editor shows.
        for current,before,exact in zip((low,high),zip(*displayed),_tolerance_values(original)):
            for i,value in enumerate(before):
                if current[i]==value:current[i]=exact[i]
    return bounds.validate_tolerance({'xyz_min_mm':low[:3],'xyz_max_mm':high[:3],
        'rpy_min_deg':low[3:],'rpy_max_deg':high[3:]})


def _edit_point_tolerance(parent,point_label,description,previous):
    dialog=QtWidgets.QDialog(parent);dialog.setWindowTitle(point_label+'容差')
    layout=QtWidgets.QVBoxLayout(dialog)
    label=QtWidgets.QLabel(description);label.setWordWrap(True);layout.addWidget(label)
    grid,fields=_tolerance_grid();_show_tolerance(fields,previous);layout.addLayout(grid)
    displayed=[tuple(field.value() for field in pair) for pair in fields]
    error_label=QtWidgets.QLabel();error_label.setWordWrap(True);layout.addWidget(error_label)
    buttons=QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
    buttons.addButton('应用并重解',QtWidgets.QDialogButtonBox.AcceptRole);layout.addWidget(buttons)
    edited=None

    def accept():
        nonlocal edited
        try:edited=_read_tolerance(fields,original=previous,displayed=displayed)
        except ValueError as error:error_label.setText(str(error));return
        dialog.accept()

    buttons.accepted.connect(accept);buttons.rejected.connect(dialog.reject)
    try:return edited if dialog.exec_()==QtWidgets.QDialog.Accepted else None
    finally:dialog.deleteLater()


class TrajectoryIKPanel(QtWidgets.QWidget):
    def __init__(self,authoring):
        super().__init__(authoring);self.authoring=authoring;self.host=authoring.host
        self.worker=None;self.result=None;self._loading=False;self._last_key=None;self._last_doc=None;self._seed_source='manual_joint_reference'
        self._result_signature=None;self._run_signature=None;self.report_path=None
        self._result_document=None;self._result_geometry=None;self._selected_result_row=-1
        self._last_passing_candidates=None
        self._pose_retry=None
        self._limit_dirty=False;self._last_spec_key=None
        self._pending_geometry_revocation=False;self._revocation_window=None;self._failed_cloud_report=None
        self.preferences=Preferences(config.ROOT_DIR/'motion_data')
        self._preference_error='';self._baseline_spec_digest=None;self._persistence_key=None
        try:self._defaults=self.preferences.defaults()
        except Exception as error:
            self._preference_error=str(error)
            self._defaults={'tolerance':copy.deepcopy(bounds.ZERO),'scope':'all','position_reference':'flange',
                'budget':None,'multiple_seeds':True,'max_segment_step_deg':MAX_SEGMENT_STEP_DEG,
                'joint_preference':joints.validate()}
        self.setMinimumWidth(410)
        outer=QtWidgets.QVBoxLayout(self);outer.setContentsMargins(2,0,0,0)
        content=QtWidgets.QWidget();layout=QtWidgets.QVBoxLayout(content)
        self.scroll=ScrollPage(content);outer.addWidget(self.scroll)
        title=QtWidgets.QLabel('⑥ 轨迹逆解 / 点级容差（仅计算）');layout.addWidget(title)
        note=QtWidgets.QLabel('XYZ为相对名义点的Base轴偏移(mm)；角度为相对名义法兰的局部增量(°)。输入自动记忆，应用后按当前轨迹保存。\n'
            '角度可填−180°～+180°；R候选=R名义·Rz(ΔRZ)·Ry(ΔRY)·Rx(ΔRX)。不是实机定位精度。')
        note.setWordWrap(True);layout.addWidget(note)
        self.point_label=QtWidgets.QLabel('请在左侧选点');layout.addWidget(self.point_label)
        self.position_reference=QtWidgets.QComboBox();self.position_reference.addItem('XYZ容差基准：法兰点（与编辑器一致）','flange')
        self.position_reference.addItem('XYZ容差基准：刷头TCP（倾斜时保持接触点）','tcp');layout.addWidget(self.position_reference)
        self.position_reference.currentIndexChanged.connect(self.position_reference_changed)
        grid,self.limit_fields=_tolerance_grid()
        for pair in self.limit_fields:
            for field in pair:field.valueChanged.connect(self.limits_edited)
        layout.addLayout(grid)
        applyrow=QtWidgets.QHBoxLayout();self.scope=QtWidgets.QComboBox()
        for label,value in (('选中点','selected'),('当前段','segment'),('全部点','all')):self.scope.addItem(label,value)
        self.apply_limits_btn=QtWidgets.QPushButton('应用容差');self.apply_limits_btn.clicked.connect(self.apply_limits)
        applyrow.addWidget(self.scope);applyrow.addWidget(self.apply_limits_btn);layout.addLayout(applyrow)
        self.persistence_note=QtWidgets.QLabel('输入自动保存；已应用的逐点范围仅恢复到同一几何。新轨迹须点击“应用容差”。')
        self.persistence_note.setWordWrap(True);layout.addWidget(self.persistence_note)
        seedbox=QtWidgets.QGroupBox('第一点IK种子：J1～J7（deg），不是XYZ姿态')
        seedgrid=QtWidgets.QGridLayout(seedbox);self.seed_fields=[]
        for index in range(7):
            field=QtWidgets.QDoubleSpinBox();field.setRange(-10000,10000);field.setDecimals(3)
            seedgrid.addWidget(QtWidgets.QLabel(f'J{index+1}'),index//2,(index%2)*2)
            seedgrid.addWidget(field,index//2,(index%2)*2+1);self.seed_fields.append(field)
            field.valueChanged.connect(self.seed_changed)
        self.copy_seed_btn=QtWidgets.QPushButton('复制①已有反馈作为种子（不读取/移动设备）')
        self.copy_seed_btn.clicked.connect(self.copy_seed);seedgrid.addWidget(self.copy_seed_btn,4,0,1,4)
        self.zero_seed_btn=QtWidgets.QPushButton('种子一键清零（仅参考值，不运动）')
        self.zero_seed_btn.clicked.connect(self.zero_seed);seedgrid.addWidget(self.zero_seed_btn,5,0,1,4)
        self.seed_note=QtWidgets.QLabel('第一点用此J1～J7。后续点沿用上一成功求解的关节角，跨段继续。')
        self.seed_note.setWordWrap(True);seedgrid.addWidget(self.seed_note,6,0,1,4);layout.addWidget(seedbox)
        row=QtWidgets.QHBoxLayout();row.addWidget(QtWidgets.QLabel('每点最大IK调用数'))
        self.budget=QtWidgets.QSpinBox();self.budget.setRange(0,4096);self.budget.setSpecialValueText('不限（遍历有限候选）')
        self.budget.setValue(0);row.addWidget(self.budget);layout.addLayout(row)
        self.budget.setToolTip('0或留在“不限”：不按次数截断。每点找到通过解或遍历完有限候选/种子后继续下一点；不是保证所有点有解。仍可取消。1～4096为可选每点上限。')
        self.call_stats=QtWidgets.QLabel('完成后统计：单点最高调用数 / 有IK解的点最高调用数 / 累计调用数。')
        self.call_stats.setWordWrap(True);layout.addWidget(self.call_stats)
        self.multiple=QtWidgets.QCheckBox('尝试多个限位内参考种子（仅计算）');self.multiple.setChecked(True);layout.addWidget(self.multiple)
        self.multiple.toggled.connect(self.options_changed);self.budget.valueChanged.connect(self.options_changed)
        jointbox=QtWidgets.QGroupBox('关节运动偏好：J7 → J1');jointgrid=QtWidgets.QGridLayout(jointbox)
        self.joint_priority=QtWidgets.QCheckBox('末端优先，尽量保持J1接近输入种子');jointgrid.addWidget(self.joint_priority,0,0,1,4)
        self.joint_weights=[]
        for index in range(7):
            field=QtWidgets.QDoubleSpinBox();field.setRange(.001,1e8);field.setDecimals(3)
            jointgrid.addWidget(QtWidgets.QLabel(f'J{index+1}权重'),1+index//2,(index%2)*2)
            jointgrid.addWidget(field,1+index//2,(index%2)*2+1);self.joint_weights.append(field)
            field.valueChanged.connect(self.options_changed)
        self.j1_anchor=QtWidgets.QDoubleSpinBox();self.j1_anchor.setRange(0,1e4);self.j1_anchor.setDecimals(2)
        jointgrid.addWidget(QtWidgets.QLabel('J1回到种子偏好'),5,0);jointgrid.addWidget(self.j1_anchor,5,1)
        self.j1_band_enabled=QtWidgets.QCheckBox('J1偏移限于±');jointgrid.addWidget(self.j1_band_enabled,6,0)
        self.j1_band=QtWidgets.QDoubleSpinBox();self.j1_band.setRange(0,180);self.j1_band.setDecimals(3);self.j1_band.setSuffix('°')
        self.j1_band.setValue(5);jointgrid.addWidget(self.j1_band,6,1)
        jointnote=QtWidgets.QLabel('权重越大越不愿运动；默认4096/1024/256/64/16/4/1。\n'
            'J1默认软偏好；勾选偏移限制会减少可解范围，0°表示固定。各轴仍协调运动，不依次启动。\n'
            '含J7种子±15°探索及局部加权优化；只在所设位姿容差内选解，以官方IK/FK及路径复核，不保证全局最优。')
        jointnote.setWordWrap(True);jointgrid.addWidget(jointnote,7,0,1,4);layout.addWidget(jointbox)
        # Range-derived spinbox hints otherwise force the entire sidebar wider
        # than its viewport and horizontally crop the camera/obstacle form.
        for field in (*self.joint_weights,self.j1_anchor,self.j1_band):
            field.setMinimumWidth(70);field.setSizePolicy(QtWidgets.QSizePolicy.Ignored,QtWidgets.QSizePolicy.Fixed)
        for widget in (self.joint_priority,self.j1_band_enabled):widget.toggled.connect(self.options_changed)
        self.j1_anchor.valueChanged.connect(self.options_changed);self.j1_band.valueChanged.connect(self.options_changed)
        self.check_scope=QtWidgets.QComboBox()
        self.check_scope.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.check_scope.setMinimumContentsLength(16)
        self.check_scope.addItem('仅解空间分析：不检查地面（不作真机放行）',False)
        self.check_scope.addItem('模型路径检查：包含真实安装与地面（用于⑧交接）',True)
        self.check_scope.currentIndexChanged.connect(self.options_changed);layout.addWidget(self.check_scope)
        self.model_note=QtWidgets.QLabel('TCP直接取⑤⑥几何文件；地面模型在⑥“工作空间 / 失败点”设置，不再取⑧重复配置。');self.model_note.setWordWrap(True);layout.addWidget(self.model_note)
        from ui.panels.restriction_points_panel import RestrictionPointsPanel
        self.restrictions=RestrictionPointsPanel(self);layout.addWidget(self.restrictions)
        row=QtWidgets.QHBoxLayout()
        self.continuous_btn=QtWidgets.QPushButton('逐点连续逆解')
        self.continuous_btn.setToolTip('沿用上一通过点的关节解，逐点求解、核对位姿和碰撞；碰撞时自动尝试其他关节解。')
        self.continuous_btn.clicked.connect(self.start_continuous)
        self.cancel_btn=QtWidgets.QPushButton('取消计算');self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel)
        row.addWidget(self.continuous_btn);row.addWidget(self.cancel_btn);layout.addLayout(row)
        self.registration_reuse_btn=QtWidgets.QPushButton('用首轮报告快速逆解')
        self.registration_reuse_btn.setToolTip('选择首轮⑥的IK报告，以对应点的关节角为种子，按当前轨迹的配准与TCP并行求解。')
        self.registration_reuse_btn.clicked.connect(self.start_registration_reuse)
        layout.addWidget(self.registration_reuse_btn)
        step_row=QtWidgets.QHBoxLayout();step_row.addWidget(QtWidgets.QLabel('路径测试的段内关节步差上限'))
        self.max_segment_step=QtWidgets.QDoubleSpinBox();self.max_segment_step.setDecimals(2)
        self.max_segment_step.setRange(MIN_CONFIGURED_STEP_DEG,MAX_CONFIGURED_STEP_DEG)
        self.max_segment_step.setSuffix('°')
        self.max_segment_step.setToolTip('路径测试及其失败点重解使用的段内关节步差上限。默认15°。')
        self.max_segment_step.valueChanged.connect(self.test_options_changed)
        step_row.addWidget(self.max_segment_step);layout.addLayout(step_row)
        test_row=QtWidgets.QHBoxLayout()
        self.path_test_btn=QtWidgets.QPushButton('用当前解做路径测试')
        self.path_test_btn.setToolTip('使用当前关节解检查端点、相邻连线和参考插值曲线。')
        self.path_test_btn.setEnabled(False)
        self.path_test_btn.clicked.connect(self.start_path_test);test_row.addWidget(self.path_test_btn)
        self.solve_btn=QtWidgets.QPushButton('普通IK路径诊断')
        self.solve_btn.setToolTip('用官方IK重新搜索候选并检查相邻路径。')
        self.solve_btn.clicked.connect(self.start);test_row.addWidget(self.solve_btn);layout.addLayout(test_row)
        self.optimize_path_btn=QtWidgets.QPushButton('为碰撞 / 失败路径重新选解')
        self.optimize_path_btn.setToolTip('复核现有候选，给未通过的点或连线尝试其他姿态，再检查整条路径。')
        self.optimize_path_btn.setEnabled(False)
        self.optimize_path_btn.clicked.connect(self.start_path_optimization)
        layout.addWidget(self.optimize_path_btn)
        self.ik_elapsed=QtWidgets.QLabel('逆解用时：—')
        layout.addWidget(self.ik_elapsed)
        self.ik_timing=QtWidgets.QLabel()
        self.ik_timing.setWordWrap(True);layout.addWidget(self.ik_timing)
        self._timed_activity='逆解'
        self._ik_clock=QtCore.QElapsedTimer()
        self._ik_timer=QtCore.QTimer(self)
        self._ik_timer.setInterval(250);self._ik_timer.timeout.connect(self._update_ik_elapsed)
        cloud_row=QtWidgets.QHBoxLayout()
        self.cloud_mode=QtWidgets.QComboBox()
        self.cloud_mode.addItem('点云避碰：逐点求解和路径测试时检查','automatic')
        self.cloud_mode.addItem('点云避碰：单独手动检查','manual')
        self.cloud_mode.addItem('关闭配准点云避碰','disabled')
        self.cloud_mode.setToolTip('点云避碰检查机械臂连杆（含基座）和已启用的法兰相机与配准参考云的距离。')
        self.cloud_mode.currentIndexChanged.connect(self.options_changed)
        self.cloud_check_btn=QtWidgets.QPushButton('检查配准点云')
        self.cloud_check_btn.setToolTip('检查现有关节解、相邻过渡及参考插值，不重新逆解、不运动。')
        self.cloud_check_btn.setEnabled(False)
        self.cloud_check_btn.clicked.connect(self.start_cloud_check)
        cloud_row.addWidget(self.cloud_mode);cloud_row.addWidget(self.cloud_check_btn);layout.addLayout(cloud_row)
        self.status=QtWidgets.QLabel('未计算；种子用于选解，不会自动移动到种子姿态。');self.status.setWordWrap(True);layout.addWidget(self.status)
        self.results=QtWidgets.QTableView()
        self.result_model=IKResultModel(self.results);self.results.setModel(self.result_model)
        self.results.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers);self.results.setMinimumHeight(180)
        # ResizeToContents on every setItem was repeatedly measuring 1361 x 6
        # cells (especially a second run with old contents) on the GUI thread.
        # Lazy cells + explicit/user-adjustable widths keep refresh bounded.
        header=self.results.horizontalHeader();header.setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
        header.setStretchLastSection(False);header.setSectionResizeMode(5,QtWidgets.QHeaderView.Stretch)
        for column,width in enumerate((76,62,74,145,165,280,85)):self.results.setColumnWidth(column,width)
        vertical=self.results.verticalHeader();vertical.setSectionResizeMode(QtWidgets.QHeaderView.Fixed);vertical.setDefaultSectionSize(28)
        self.results.setWordWrap(False);self.results.setTextElideMode(QtCore.Qt.ElideRight)
        self.results.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.results.selectionModel().currentChanged.connect(
            lambda index,_previous:self.select_result(index.row(),index.column()))
        layout.addWidget(self.results)
        self.failure_hint=QtWidgets.QLabel('选择未通过的连续重解结果，查看对应的步骤。')
        self.failure_hint.setWordWrap(True);layout.addWidget(self.failure_hint)
        recovery=QtWidgets.QHBoxLayout()
        self.locate_predecessor_btn=QtWidgets.QPushButton('定位前置失败点')
        self.locate_predecessor_btn.setEnabled(False)
        self.locate_predecessor_btn.clicked.connect(self.locate_predecessor)
        self.retry_btn=QtWidgets.QPushButton('二次重解失败点（不运动）')
        self.retry_btn.setEnabled(False);self.retry_btn.clicked.connect(self.retry_failure)
        recovery.addWidget(self.locate_predecessor_btn);recovery.addWidget(self.retry_btn);layout.addLayout(recovery)
        self.retry_limits_btn=QtWidgets.QPushButton('修改该点容差并重解（不运动）')
        self.retry_limits_btn.setEnabled(False)
        self.retry_limits_btn.clicked.connect(self.retry_failure_with_limits);layout.addWidget(self.retry_limits_btn)
        self.retry_step_btn=QtWidgets.QPushButton('设置该点步差上限并重解（不运动）')
        self.retry_step_btn.setEnabled(False)
        self.retry_step_btn.clicked.connect(self.retry_with_point_step);layout.addWidget(self.retry_step_btn)
        drag_row=QtWidgets.QHBoxLayout()
        self.drag_failure_position_btn=QtWidgets.QPushButton('拖动失败点位置')
        self.drag_failure_orientation_btn=QtWidgets.QPushButton('拖动失败点姿态')
        for button,mode in ((self.drag_failure_position_btn,'translate'),(self.drag_failure_orientation_btn,'rotate')):
            button.setEnabled(False);drag_row.addWidget(button)
            button.clicked.connect(lambda _checked,mode=mode:self.focus_failure_pose(mode))
        layout.addLayout(drag_row)
        self.local_pose_retry_btn=QtWidgets.QPushButton('局部重逆解（不运动）')
        self.local_pose_retry_btn.setEnabled(False)
        self.local_pose_retry_btn.clicked.connect(self.retry_edited_pose);layout.addWidget(self.local_pose_retry_btn)
        self.authoring.editor.mode.currentIndexChanged.connect(self._refresh_retry_controls)
        self.apply_result_btn=QtWidgets.QPushButton('将当前候选应用为几何预览（不运动）')
        self.apply_result_btn.setEnabled(False);self.apply_result_btn.clicked.connect(self.apply_result);layout.addWidget(self.apply_result_btn)
        self.details=QtWidgets.QPlainTextEdit();self.details.setReadOnly(True);self.details.setMaximumHeight(125);layout.addWidget(self.details)
        layout.addStretch(1)
        self._input_save_timer=QtCore.QTimer(self);self._input_save_timer.setSingleShot(True)
        self._input_save_timer.setInterval(350);self._input_save_timer.timeout.connect(self._save_defaults)
        self.scope.currentIndexChanged.connect(self._queue_defaults_save)
        for pair in self.limit_fields:
            for field in pair:field.editingFinished.connect(self._save_defaults)
        self._loading=True
        _show_tolerance(self.limit_fields,self._defaults['tolerance'])
        self.scope.setCurrentIndex(self.scope.findData(self._defaults['scope']))
        self.budget.setValue(self._defaults['budget'] or 0);self.multiple.setChecked(self._defaults['multiple_seeds'])
        self.max_segment_step.setValue(self._defaults['max_segment_step_deg'])
        self._load_joint_preference(self._defaults['joint_preference'])
        self.cloud_mode.setCurrentIndex(self.cloud_mode.findData(self._defaults.get('point_cloud_mode','automatic')))
        self._loading=False
        if self._preference_error:self.persistence_note.setText('输入偏好读取失败，使用初始值：'+self._preference_error)

    def log(self,level,text):self.host.log(level,'⑥ IK '+text)

    def _doc(self):return self.authoring.editor.doc

    def _budget_value(self):return bounds.validate_budget(self.budget.value() or None)

    def _joint_preference(self):
        return joints.validate({'enabled':self.joint_priority.isChecked(),'weights':[w.value() for w in self.joint_weights],
            'j1_anchor_weight':self.j1_anchor.value(),'j1_max_deviation_deg':self.j1_band.value() if self.j1_band_enabled.isChecked() else None})

    def _load_joint_preference(self,value):
        value=joints.validate(value);self.joint_priority.setChecked(value['enabled'])
        for field,weight in zip(self.joint_weights,value['weights']):field.setValue(weight)
        self.j1_anchor.setValue(value['j1_anchor_weight']);self.j1_band_enabled.setChecked(value['j1_max_deviation_deg'] is not None)
        if value['j1_max_deviation_deg'] is not None:self.j1_band.setValue(value['j1_max_deviation_deg'])

    def _queue_defaults_save(self,*_):
        if not self._loading and hasattr(self,'_input_save_timer'):self._input_save_timer.start()

    def _save_defaults(self):
        if self._loading:return
        try:
            data={'schema':PREFERENCES_SCHEMA,'tolerance':self._limits(),'scope':self.scope.currentData(),
                'position_reference':self.position_reference.currentData(),'budget':self._budget_value(),
                'multiple_seeds':self.multiple.isChecked(),'joint_preference':self._joint_preference(),
                'point_cloud_mode':self.cloud_mode.currentData(),
                'max_segment_step_deg':self.max_segment_step.value()}
            self.preferences.save_defaults(data);self._defaults=data
            self.persistence_note.setText('输入已自动保存；逐点范围需点击“应用容差”，仅恢复到同一几何。')
        except Exception as error:self.persistence_note.setText('本次输入尚未保存：'+str(error))

    def _save_constraints(self,spec):
        if self._persistence_key!=spec['nominal_geometry_sha256'] or self._baseline_spec_digest is None:
            self._persistence_key=spec['nominal_geometry_sha256'];self._baseline_spec_digest=spec_digest(spec)
        self.preferences.save_constraints(self._persistence_key,self._baseline_spec_digest,spec)

    def _spec(self):
        spec,reset=bounds.spec_for(self._doc())
        self._doc().metadata['ik_constraints']=copy.deepcopy(spec)
        if reset:self.log('WARN','名义轨迹或点序已变更，旧点级容差已重置为0，避免套错点；请重新设置。')
        return spec

    def _revoke_changed_geometry_program(self,execution,reason=None):
        """A changed canonical path must not leave an executable old path behind."""
        if execution is None:return
        if execution.owns_controller:
            # Do not replace objects used by a running worker. The existing
            # activity_changed completion signal revokes them before the next
            # GUI action can start another run of the obsolete file.
            self._pending_geometry_revocation=True
            return
        self._pending_geometry_revocation=False
        service=execution.service
        if service.program is None and service.path is None:return
        service.clear_program()
        w=execution.window;w.path.clear();w.summary.clear()
        w.scope_label.setText(reason or '⑥几何轨迹已改变；旧⑧关节程序已清除，请重新逆解并送⑧')
        w.start_label.setText('轨迹起点（°）：尚无当前几何的关节程序')
        w.confirm.setChecked(False);w.identity_confirm.setChecked(False)
        w.station_confirm.setChecked(False);w.air_confirm.setChecked(False)
        w.progress.setText(reason or '⑥几何轨迹的XYZ/姿态/点序或坐标系已改变；未运动。旧程序已清除，请重新检查并送⑧。')
        # update_buttons also reconfigures the read-only viewer with no program,
        # removing old file targets without inventing or refreshing actual pose.
        w.update_buttons()

    def _finish_pending_geometry_revocation(self):
        if not self._pending_geometry_revocation:return
        execution=getattr(self.host,'trajectory_panel',None)
        if execution is not None and not execution.owns_controller:
            self._revoke_changed_geometry_program(execution)

    def _observe_execution_completion(self,execution):
        if execution is None or execution.window is self._revocation_window:return
        self._revocation_window=execution.window
        execution.window.activity_changed.connect(self._finish_pending_geometry_revocation)

    def _execution_inputs_changed(self):
        """Keep an explicitly imported file, but revoke one-run authorization.

        Tolerances/seeds/search settings do not rewrite that immutable file.
        The operator must be told that new ⑥ settings are not in its old result.
        """
        execution=getattr(self.host,'trajectory_panel',None)
        if execution is None or execution.owns_controller or execution.service.program is None:return
        execution.service.invalidate();w=execution.window;w.confirm.setChecked(False)
        w.progress.setText('⑥容差/参考种子/检查选项已改变，尚未进入⑧当前文件；本次授权已取消。'
            '如需使用新设置，请在⑥重新检查并送⑧；当前仍是明确导入的旧关节文件。')
        w.update_buttons()

    def _clear_pose_retry(self):
        if self._pose_retry is not None:
            self._pose_retry=None
            self.authoring.editor.clear_failed_pose_focus()

    def _is_focused_pose_edit(self,doc):
        active=self._pose_retry
        event=self.authoring.editor.failed_pose_edit
        if (active is None or not event or event['document'] is not doc or active['document'] is not doc
                or (event['segment'],event['index'])!=active['target']):
            return False
        sid,index=active['target']
        return (sid<len(doc.segments) and index<len(doc.segments[sid].xyz)
            and bounds.geometry_key(doc,exclude_point=active['target'])==active['other_points_key'])

    def sync_document(self):
        if self._loading:return
        try:
            doc=self._doc();key=bounds.geometry_key(doc)
            execution=getattr(self.host,'trajectory_panel',None)
            self._observe_execution_completion(execution)
            self._finish_pending_geometry_revocation()
            geometry_changed=self._last_key is not None and key!=self._last_key
            editing_same_document=doc is self._last_doc
            document_changed=not editing_same_document
            focused_edit=geometry_changed and editing_same_document and self._is_focused_pose_edit(doc)
            previous_reference=self.position_reference.currentData()
            if geometry_changed:
                self._revoke_changed_geometry_program(execution)
            if document_changed or (geometry_changed and not focused_edit):
                self._clear_pose_retry()
            if key!=self._last_key or doc is not self._last_doc:
                if self._input_save_timer.isActive():self._input_save_timer.stop();self._save_defaults()
                self._last_key=key;self._last_doc=doc;self.invalidate_result()
                self._sync_geometry_constraints(doc,key,previous_reference,geometry_changed and editing_same_document,
                    focused_edit)
                stored=doc.metadata.get('ik_seed_settings')
                if stored:
                    values=bounds.vector(stored.get('joint_deg'),7,'保存的种子')
                    step_limit=validate_max_segment_step_deg(stored.get('max_segment_step_deg',
                        self._defaults['max_segment_step_deg']))
                    self._loading=True
                    for field,value in zip(self.seed_fields,values):field.setValue(float(value))
                    self.budget.setValue(bounds.validate_budget(stored.get('budget',64)) or 0)
                    self.multiple.setChecked(bool(stored.get('multiple_seeds',True)))
                    self.max_segment_step.setValue(step_limit)
                    self.check_scope.setCurrentIndex(self.check_scope.findData(bool(stored.get('check_ground',False))))
                    self._load_joint_preference(stored.get('joint_preference',self._defaults['joint_preference']))
                    self._seed_source='saved_manual_reference_not_live_feedback';self._loading=False
                    self.seed_note.setText('已载入保存的关节种子（不是新的实机反馈）。')
                execution=getattr(self.host,'trajectory_panel',None)
                if execution is not None and not execution.owns_controller:
                    execution.service.invalidate();execution.window.confirm.setChecked(False);execution.window.update_buttons()
            spec=self._spec();editor=self.authoring.editor
            spec_key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
            if spec_key!=self._last_spec_key:
                self.invalidate_result();self._last_spec_key=spec_key
            sid,index=editor.active,editor.selected
            self.point_label.setText(f'段{sid+1} / 点{index+1}' if index>=0 else f'当前段{sid+1}；尚未选中点')
            tolerance=spec['points'].get(f'{sid}:{index}',spec['default'])
            preset=False
            if index<0:
                if spec['points'] or spec['default']!=bounds.ZERO:
                    tolerance=spec['points'].get(f'{sid}:0',spec['default'])
                elif self._defaults['tolerance']!=bounds.ZERO:
                    tolerance=self._defaults['tolerance'];preset=True
            if self._limit_dirty:
                self.log('WARN','选点/刷新前的容差输入尚未应用，已恢复所选点的已保存范围；请设置后点击“应用容差”。')
            self._loading=True
            self.position_reference.setCurrentIndex(self.position_reference.findData(
                self._defaults['position_reference'] if preset else spec['position_reference']))
            _show_tolerance(self.limit_fields,tolerance)
            self._limit_dirty=preset
            self._loading=False
            # Display-only toggles must not be undone by every selection/refresh.
            # Explicit IK reference changes still synchronize the view below.
            if document_changed:
                self.authoring.editor.set_pose_display_role(self.position_reference.currentData())
            self.restrictions.sync_document()
            if preset:self.persistence_note.setText('已载入上次输入范围；尚未应用到本轨迹，请选作用范围并点击“应用容差”。')
            if focused_edit:
                self.status.setText('已修改失败点位姿并保留逐点容差。可继续拖动，或点击「局部重逆解」。')
            self._refresh_retry_controls()
        except Exception as error:self._loading=False;self.status.setText('容差配置错误：'+str(error))

    def _sync_geometry_constraints(self,doc,key,previous_reference,same_doc_edit,focused_edit):
        if focused_edit:
            active=self._pose_retry
            counts=[len(s.xyz) for s in doc.segments]
            prior=bounds.validate_spec(doc.metadata['ik_constraints'],counts)
            baseline,_=bounds.spec_for(doc)
            baseline['position_reference']=prior['position_reference']
            prior['nominal_geometry_sha256']=key
            self._persistence_key=key
            returned_to_original=key==self._result_geometry
            self._baseline_spec_digest=active['original_cache_baseline'] if returned_to_original else spec_digest(baseline)
            doc.metadata['ik_constraints']=prior
            active['edited_geometry']=None if returned_to_original else key
            try:self._save_constraints(prior)
            except Exception as error:self.persistence_note.setText('本次轨迹的逐点容差尚未写入缓存：'+str(error))
            return
        spec=self._spec()
        if same_doc_edit:
            spec['position_reference']=previous_reference
            doc.metadata['ik_constraints']=copy.deepcopy(spec)
        self._persistence_key=key;self._baseline_spec_digest=spec_digest(spec)
        try:restored=self.preferences.constraints(key,self._baseline_spec_digest,[len(s.xyz) for s in doc.segments])
        except Exception as error:restored=None;self.persistence_note.setText('未恢复旧容差：'+str(error))
        if restored is not None:
            doc.metadata['ik_constraints']=restored;doc.dirty=True
            self.persistence_note.setText('已恢复同一几何的已应用容差；未修改XYZ/姿态，不继承逆解或执行许可。')

    def invalidate_result(self,*,keep_point_solutions=False):
        execution=getattr(self.host,'trajectory_panel',None)
        if execution is not None:execution.clear_pending_ik()
        if (keep_point_solutions and self._result_signature and self.result
                and self.result.get('verification_mode')=='point_only'):
            self._result_signature=self.signature()
            return
        self._result_signature=None;self.apply_result_btn.setEnabled(False);self.cloud_check_btn.setEnabled(False)
        self.path_test_btn.setEnabled(False)
        if self.result is not None:self.status.setText('旧逆解结果已失效；参数/轨迹改变后请重新计算。')
        self._refresh_retry_controls()

    def limits_edited(self,*_):
        if self._loading:return
        self._limit_dirty=True;self.invalidate_result()
        self._execution_inputs_changed()
        self.status.setText('当前容差输入尚未应用；请选择作用范围并点击“应用容差”，再逆解。')
        self._queue_defaults_save()

    def _limits(self):
        return _read_tolerance(self.limit_fields)

    def _commit_constraints(self,spec):
        self._save_constraints(spec)
        doc=self._doc();doc.checkpoint()
        doc.metadata['ik_constraints']=spec;doc.dirty=True
        self.invalidate_result();self._execution_inputs_changed()
        self._last_spec_key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
        self._limit_dirty=False

    def apply_limits(self):
        try:
            if self.worker is not None:return
            limits=self._limits();editor=self.authoring.editor;doc=self._doc();spec=self._spec();scope=self.scope.currentData()
            if scope=='all':ids=[(sid,i) for sid,s in enumerate(doc.segments) for i in range(len(s.xyz))]
            elif scope=='segment':ids=[(editor.active,i) for i in range(len(doc.segments[editor.active].xyz))]
            else:
                ids=[(editor.active,i.row()) for i in editor.table.selectionModel().selectedRows()]
                if not ids:raise ValueError('请先在编辑器选中轨迹点')
            spec['position_reference']=self.position_reference.currentData()
            for sid,index in ids:spec['points'][f'{sid}:{index}']=copy.deepcopy(limits)
            self._commit_constraints(spec);self._save_defaults()
            self.status.setText(f'已设置并自动保存{len(ids)}点容差；不自动修改名义轨迹。');self.log('INFO',self.status.text())
        except Exception as error:self.fail(str(error))

    def position_reference_changed(self):
        if self._loading or self.worker is not None:return
        try:
            spec=self._spec();self._doc().checkpoint();spec['position_reference']=self.position_reference.currentData()
            self._doc().metadata['ik_constraints']=spec;self._doc().dirty=True;self.invalidate_result()
            self._execution_inputs_changed()
            self._last_spec_key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
            self._save_constraints(spec);self._queue_defaults_save()
            self.authoring.editor.set_pose_display_role(self.position_reference.currentData())
            if hasattr(self.authoring,'workspace_panel'):
                role=self.authoring.workspace_panel.role
                role.setCurrentIndex(role.findData(self.position_reference.currentData()))
            self.log('INFO','XYZ容差基准已切换为'+spec['position_reference']+'；现有数值按新基准解释，请核对。')
        except Exception as error:self.fail(str(error))

    def seed_changed(self):
        if self._loading:return
        self._seed_source='manual_joint_reference';self.seed_note.setText('第一点用此参考关节角；后续点沿用上一通过单点检查的J1～J7。不是实机起点证明。')
        self.options_changed()

    def test_options_changed(self,*_):
        self.options_changed(keep_point_solutions=True)

    def options_changed(self,*_,save_defaults=True,keep_point_solutions=False):
        if self._loading:return
        self.invalidate_result(keep_point_solutions=keep_point_solutions)
        self._execution_inputs_changed()
        self._doc().metadata['ik_seed_settings']={'joint_deg':[w.value() for w in self.seed_fields],
            'source':self._seed_source,'budget':self._budget_value(),'multiple_seeds':self.multiple.isChecked(),
            'check_ground':self.check_scope.currentData(),'joint_preference':self._joint_preference(),
            'max_segment_step_deg':self.max_segment_step.value()}
        self._doc().dirty=True
        if save_defaults:self._queue_defaults_save()
        if hasattr(self.authoring,'workspace_panel'):self.authoring.workspace_panel.refresh()

    def copy_seed(self):
        try:
            values=bounds.vector(getattr(self.host,'_state',{}).get('joint'),7,'①已有反馈')
            self._loading=True
            for field,value in zip(self.seed_fields,values):field.setValue(float(value))
            self._loading=False;self._seed_source='copied_cached_controller_feedback_not_fresh_hardware_read'
            self.seed_note.setText('第一点已复制缓存关节角；后续点沿用上一通过单点检查的J1～J7。未额外读取，不保证缓存仍为当前姿态。')
            self.options_changed()
        except Exception as error:self._loading=False;self.fail(str(error))

    def zero_seed(self):
        if self.worker is not None:return
        self._loading=True
        try:
            for field in self.seed_fields:field.setValue(0)
        finally:self._loading=False
        self._seed_source='explicit_zero_joint_reference'
        self.seed_note.setText('第一点J1～J7参考种子已清零；后续点沿用上一通过单点检查的关节角。未读取设备，不会让机械臂回零。')
        self.options_changed()

    def signature(self):
        from cleanbot_hardware.restriction_points import normalize_config,empty_config
        data={'geometry':bounds.geometry_key(self._doc()),'constraints':self._spec(),
            'restriction_config':normalize_config(self._doc().metadata.get('restriction_config',empty_config())),
            'seed':[w.value() for w in self.seed_fields],'budget':self._budget_value(),
            'multiple_seeds':self.multiple.isChecked(),'check_ground':self.check_scope.currentData(),
            'joint_preference':self._joint_preference(),'settings':self.authoring.ik_settings(),
            'point_cloud_mode':self.cloud_mode.currentData(),
            'max_segment_step_deg':self.max_segment_step.value()}
        template=self._doc().metadata.get('geometry_template',{})
        data['reference_cloud_binding']=[template.get(k) for k in
            ('reference_cloud','base_position_compensation','T_base_from_reference')]
        data['reference_cloud_unit']=template.get('input_unit_normalization',{}).get(
            'original_loaded_files',{}).get('reference')
        if self.check_scope.currentData() is False:data['settings'].pop('base_installation_pose_mm_deg',None)
        return hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest()

    def start_continuous(self):
        from cleanbot_hardware.editor_program import CONTINUOUS_IK_MODE
        self.start(solve_mode=CONTINUOUS_IK_MODE,point_only=True,candidate_rows=self._current_candidates())

    def _current_candidates(self, *, latest=False):
        if not latest and self._last_passing_candidates is not None:
            geometry,rows=self._last_passing_candidates
            if geometry==bounds.geometry_key(self._doc()):
                return rows
        if self.result and self._same_result_geometry():
            return self.result['rows']
        return None

    def start_path_optimization(self):
        if self.worker is not None:
            return
        candidates=self._current_candidates(latest=True)
        if candidates is not None:
            from cleanbot_hardware.editor_program import CONTINUOUS_IK_MODE
            self.start(solve_mode=CONTINUOUS_IK_MODE,candidate_rows=candidates,optimize_path=True)

    def start_registration_reuse(self):
        if self.worker is not None:
            return
        from cleanbot_hardware.editor_program import CONTINUOUS_IK_MODE
        initial = str(self.report_path or self.authoring.reference.edit_output.text().strip())
        path,_ = QtWidgets.QFileDialog.getOpenFileName(
            self,'选择首轮⑥逆解报告',initial,'IK 报告 (ik_report.json);;JSON (*.json)')
        if path:
            self.start(solve_mode=CONTINUOUS_IK_MODE,point_only=True,registration_seed_report=Path(path))

    def _can_test_path(self):
        return bool(self.worker is None and self._result_signature and self.result
                    and 'continuous_validation' in self.result and self._point_solutions_available())

    def _point_solutions_available(self):
        return bool(self.result and self.result['points']>0
                    and self.result['ik_points']==self.result['points']
                    and (self.result.get('verification_mode')!='point_only'
                         or self.result['point_checked_points']==self.result['points']))

    def _can_apply_result(self):
        if not self._result_signature or not self.result:
            return False
        if self.result.get('verification_mode') in ('point_only','existing_solutions'):
            return self._point_solutions_available()
        return (self.result['geometric_checks_passed']
                and self.result.get('point_cloud_review',{}).get('status') not in ('pending','failed'))

    def start_path_test(self, *, on_started=None):
        if not self._can_test_path():return
        if self._result_signature!=self.signature():
            self.fail('轨迹或参数已变化，请先逐点求解。')
            return
        from cleanbot_hardware.editor_program import CONTINUOUS_IK_MODE
        self.start(solve_mode=CONTINUOUS_IK_MODE,verify_rows=self.result['rows'],on_started=on_started)

    def _require_offline_job(self):
        execution=self.host.trajectory_panel
        if execution.owns_controller:raise ValueError('已有运动/规划任务，先等待结束')
        if getattr(self.host,'_robot_pending',False) or getattr(self.host,'_dragging',False):raise ValueError('请先结束机械臂命令/拖动示教')
        for name in ('_capture_worker','_stitch_worker','_reference_worker'):
            w=getattr(self.host,name,None)
            if w is not None and w.isRunning():raise ValueError('采集/拼接/配准任务未结束')
        if self.authoring.stale:raise ValueError('配准或生成参数已改变，请先重新生成法兰轨迹')
        if self._limit_dirty:raise ValueError('当前容差输入尚未应用，请先点击“应用容差”')
        return execution

    def _can_check_cloud(self):
        from calib.manual_cloud_review import ready
        return bool(self.cloud_mode.currentData()!='disabled' and not self.worker
            and self.result and self._result_signature and self.report_path
            and self._doc().metadata.get('geometry_template',{}).get('reference_cloud')
            and ready(self.result))

    def _start_worker(self,job,on_result,on_failure,status,execution,*,timed_activity=None,on_started=None):
        from calib.reference_worker import ReferenceWorker
        worker=ReferenceWorker(job,parent=self);self.worker=worker
        worker.progress.connect(self._on_progress)
        worker.failed.connect(on_failure);worker.result.connect(on_result)
        worker.finished.connect(lambda:self.finished(worker))
        self.authoring.pages.setEnabled(False);self.solve_btn.setEnabled(False);self.continuous_btn.setEnabled(False)
        self.registration_reuse_btn.setEnabled(False)
        self.optimize_path_btn.setEnabled(False)
        self.path_test_btn.setEnabled(False)
        self.cloud_check_btn.setEnabled(False);self.apply_result_btn.setEnabled(False)
        self._refresh_retry_controls()
        self.cancel_btn.setEnabled(True)
        self._set_authoring_enabled(False);self._set_inputs_enabled(False)
        execution.window.normal_busy=True;execution.window.update_buttons();self.host._sync_trajectory_ownership()
        self.status.setText(status)
        if timed_activity:
            self._timed_activity=timed_activity
            self.ik_timing.clear()
            self._ik_clock.start()
            self._update_ik_elapsed()
            self._ik_timer.start()
        if on_started is not None:on_started(worker)
        worker.start()

    def _update_ik_elapsed(self):
        if self._ik_clock.isValid():
            self.ik_elapsed.setText(f'{self._timed_activity}用时：{self._ik_clock.elapsed()/1000:.2f} 秒（计算中）')

    def _finish_ik_elapsed(self,seconds=None):
        if not self._ik_clock.isValid():return
        self._ik_timer.stop()
        if seconds is None:seconds=self._ik_clock.elapsed()/1000
        self._ik_clock.invalidate()
        self.ik_elapsed.setText(f'最近一次{self._timed_activity}用时：{seconds:.2f} 秒')

    def start_cloud_check(self, *, on_started=None):
        if not self._can_check_cloud():return
        try:
            execution=self._require_offline_job()
            self._run_signature=self.signature()
            if self._run_signature!=self._result_signature:raise ValueError('轨迹或参数已修改，请先重新逆解')
            base=self.report_path
            directory=base.parent.parent/('cloud_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
            directory.mkdir()
            output=directory/'ik_report.json'
            from calib.manual_cloud_review import review
            def job(progress,log):
                return review(base,execution.data_root,output,progress=progress,
                    cancel=lambda:self.worker is None or self.worker.isInterruptionRequested())
            def done(result):
                if self.worker is None or self.worker.isInterruptionRequested():return
                if result['point_cloud_review']['status']=='failed':
                    self._failed_cloud_report=result['point_cloud_review']['source_report_sha256']
                self.report_path=output
                self.solved(result)
            def failed(message):
                self.status.setText('配准点云避碰未完成：'+message)
                self.log('ERROR',self.status.text())
            self._start_worker(job,done,failed,'正在复核当前关节解与配准点云；不重新逆解、不运动。',execution,
                               on_started=on_started)
        except Exception as error:
            self.status.setText('配准点云避碰未启动：'+str(error))
            if self.worker is not None and not self.worker.isRunning():self.finished()

    def start(self,_clicked=False,*,solve_mode=None,retry_target=None,reuse_rows=None,
              point_only=False,verify_rows=None,registration_seed_report=None,candidate_rows=None,
              optimize_path=False,on_started=None):
        if self.worker is not None:return
        try:
            execution=self._require_offline_job()
            self._spec();seed=[w.value() for w in self.seed_fields]
            if verify_rows is None:self.options_changed(save_defaults=retry_target is None)
            self._run_signature=self.signature();settings=copy.deepcopy(self.authoring.ik_settings())
            check_ground=self.check_scope.currentData()
            cloud_mode=self.cloud_mode.currentData()
            cloud_note={'manual':'可手动测试机械臂和已启用的法兰相机与参考云的距离。',
                        'disabled':'配准点云避碰已关闭；其余检查按原设置执行。',
                        'automatic':'自动检查机械臂和已启用的法兰相机与参考云的距离。'}[cloud_mode]
            if point_only:
                model_note='逐点核对位姿、限位和碰撞，碰撞时换解。相邻连线和插值在路径测试中复核。'
            else:
                model_note=('模型路径测试，Base 在世界系的安装位姿（mm/°）='+str(settings['base_installation_pose_mm_deg'])
                    if check_ground else '解空间路径诊断包含关节限位、自碰撞和工具碰撞。')
            if self._doc().metadata.get('geometry_template',{}).get('reference_cloud'):
                model_note+='\n'+cloud_note
            self.model_note.setText(model_note+'\nTCP（mm/°）='+str(settings['tool_tcp_mm_deg']))
            root_value=self.authoring.reference.edit_output.text().strip()
            root=Path(root_value or (self.authoring.last_saved.parent if self.authoring.last_saved else execution.data_root/'generated'))
            run=root/'ik_runs'/(time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]);run.mkdir(parents=True)
            snapshot=td.save_geometry(self._doc(),run/'nominal_geometry.json');output=run/'ik_report.json'
            options={'budget':self._budget_value(),'multiple_seeds':self.multiple.isChecked(),'seed_source':self._seed_source,
                'check_ground':check_ground,'joint_preference':self._joint_preference(),
                'point_cloud_mode':cloud_mode}
            if solve_mode is not None:
                options['solve_mode']=solve_mode
                options['max_segment_step_deg']=self.max_segment_step.value()
            if retry_target is not None:options['retry_target']=retry_target
            if point_only:options['point_only']=True
            if optimize_path:options['optimize_path']=True
            rows_to_use={}
            if reuse_rows is not None:rows_to_use['reuse_rows']=reuse_rows
            if verify_rows is not None:rows_to_use['verify_rows']=verify_rows
            if registration_seed_report is not None:rows_to_use['registration_seed_report']=registration_seed_report
            if candidate_rows is not None:rows_to_use['candidate_rows']=candidate_rows
            from calib.geometry_ik_audit import audit_geometry
            def job(progress,log):
                return audit_geometry(snapshot,execution.data_root,settings,seed,output,progress=progress,
                    cancel=lambda:self.worker is None or self.worker.isInterruptionRequested(),options=options,
                    **rows_to_use)
            def done(result):
                if self.worker is None or self.worker.isInterruptionRequested():return
                self.report_path=output
                self.solved(result)
            def test_failed(message):
                if '已取消' in message or (self.worker is not None and self.worker.isInterruptionRequested()):
                    self.status.setText('路径测试已取消，保留原关节解。')
                    self.log('INFO',self.status.text())
                else:
                    self.status.setText('路径测试未完成：'+message)
                    self.log('ERROR',self.status.text())
            if verify_rows is None:self.report_path=output
            if verify_rows is not None:status='正在测试现有关节解的端点、连线与插值路径。'
            elif registration_seed_report is not None:status='正在绑定首轮关节解和当前配准轨迹。'
            elif optimize_path:status='正在复核原关节解并为失败路径搜索候选姿态。'
            elif point_only:status='正在逐点连续逆解并检查单点碰撞。'
            else:status='正在离线计算与测试路径。'
            if retry_target is not None:
                sid,index=retry_target
                title='局部重逆解' if reuse_rows is not None else '二次重解'
                status=f'正在{title}第{sid+1}段第{index+1}点及邻近点。'
                if not point_only:status+='完成后复核整条轨迹。'
            self._start_worker(job,done,test_failed if verify_rows is not None else self.fail,status,execution,
                timed_activity='路径重新选解' if optimize_path else '路径测试' if verify_rows is not None else
                    '配准复用逆解' if registration_seed_report is not None else '逆解',on_started=on_started)
        except Exception as error:
            self.fail(str(error))
            if self.worker is not None and not self.worker.isRunning():self.finished()

    def _set_authoring_enabled(self,value):
        a=self.authoring
        for w in (a.open_btn,a.save_btn,a.send_btn,a.draw_btn,a.generate_btn,a.trace_btn,a.settings_btn,a.workspace_btn,a.convert_base_btn,a.ik_toggle,a.display_role):w.setEnabled(value)

    def _set_inputs_enabled(self,value):
        self.restrictions.set_inputs_enabled(value)
        for widget in [self.position_reference,self.scope,self.apply_limits_btn,self.copy_seed_btn,self.zero_seed_btn,self.budget,self.multiple,self.check_scope,self.cloud_mode,self.max_segment_step,*self.seed_fields,
                       self.joint_priority,self.j1_anchor,self.j1_band,self.j1_band_enabled,*self.joint_weights,
                       *[field for pair in self.limit_fields for field in pair]]:widget.setEnabled(value)

    def solved(self,result):
        try:
            if self.worker is None or self.worker.isInterruptionRequested():return
            if self.signature()!=self._run_signature:raise ValueError('计算期间轨迹/容差/模型配置已变化，结果作废，请重算')
            self._clear_pose_retry()
            self.result=result;self._result_signature=self._run_signature
            self._result_document=self._doc();self._result_geometry=bounds.geometry_key(self._result_document)
            if result.get('point_checked_points') == result.get('points'):
                self._last_passing_candidates=(self._result_geometry,result['rows'])
            self._selected_result_row=-1
            mode=result.get('verification_mode')
            point_only=mode=='point_only'
            self.result_model.set_rows(result['rows'],point_only=point_only)
            statistics=result.get('ik_call_statistics') or bounds.call_statistics(result['rows'])
            locations=statistics['max_locations'];where=(f'段{locations[0]["segment"]+1}/点{locations[0]["index"]+1}' if locations else '—')
            self.call_stats.setText(f'单点最高{statistics["max_per_point"]}次（{where}'+(f'等{len(locations)}点' if len(locations)>1 else '')+
                f'）；有IK解的点最高{statistics["max_successful_point"]}次；累计{statistics["total"]}次。')
            scope='解空间（地面未检查；不作真机放行）' if result.get('check_scope',{}).get('kinematics_only') else '模型路径'
            continuous=result.get('continuous_validation')
            if continuous is not None:
                self.call_stats.setText(f'局部求解评估 {result["solver_evaluations"]} 次；官方备用IK调用 {statistics["total"]} 次。')
                registration=result.get('registration_warm_start')
                selection=result.get('candidate_selection')
                title='配准复用逆解' if registration else '逐点连续逆解' if point_only else '现有关节解路径测试' if mode=='existing_solutions' else f'{scope}：连续重解'
                if selection and selection['path_optimized']:title='路径重新选解'
                text=f'{title} {result["ik_points"]}/{result["points"]} 点'
                if point_only:
                    text+=f'；单点检查通过 {result["point_checked_points"]}/{result["points"]} 点'
                    if registration:
                        text+=f'；并行换算通过 {registration["mapped_points"]} 点，常规重解 {registration["fallback_points"]} 点'
                        if registration.get('tcp_changed'):text+='；已按当前TCP换算'
                    if recovered:=result.get('endpoint_recovered_points'):
                        text+=f'；自动换解后通过 {recovered} 点'
                else:text+=f'；段内步差上限 {continuous["max_segment_step_deg"]:g}°'
                if selection:
                    text+=f'；复核保留 {selection["retained_points"]} 点，姿态搜索通过 {selection["searched_points"]} 点'
                if retry:=result.get('secondary_retry'):
                    target=retry['target']
                    local='reused_points' in retry
                    title='局部重逆解' if local else '二次重解'
                    text+=f'；已{title}第{target["segment"]+1}段第{target["index"]+1}点及邻近点'
                    if local:text+=f'；复核复用 {retry["reused_points"]} 点，重新计算 {retry["resolved_points"]} 点'
                if point_only and not result['failures']:
                    text+='。可应用候选，或用当前解做路径测试。'
                elif continuous['passed']:
                    text+=f'；无未解点；奇异与插值检查通过，J4 距 0° 最近 {continuous["closest_j4_deg"]:.2f}°。'
                else:
                    first=result['failures'][0] if result['failures'] else None
                    text+=f'。未通过 {len(result["failures"])} 点。'
                    if first:text+=f' 首处：第{first["segment"]+1}段第{first["index"]+1}点，{first["reason"]}。'
                text+=f' 报告：{self.report_path}'
            else:
                text=f'{scope}：IK {result["ik_points"]}/{result["points"]}；单点最高调用{statistics["max_per_point"]}次；累计{statistics["total"]}次；限位/碰撞/连线未通过{len(result["failures"])}处；报告：{self.report_path}'
            cloud=result.get('point_cloud_check')
            if cloud:
                text+=f'；配准参考云 {cloud["points"]:,} 点，已检查 {cloud["checked_states"]:,} 个姿态。'
                cloud_hit=next((r for r in result['rows'] if r.get('check_detail',{}).get('kind')=='point_cloud_collision'),None)
                if cloud_hit and not continuous:
                    text+=f' 首处点云冲突：第{cloud_hit["segment"]+1}段第{cloud_hit["index"]+1}点，{cloud_hit["reason"]}。'
            review=result.get('point_cloud_review',{})
            if review.get('status')=='pending':
                text+='；配准点云待手动检查，不能送⑧。'
            elif review.get('status')=='failed':
                hit=review['failure']
                text+=f'；点云检查未通过：第{hit["segment"]+1}段第{hit["index"]+1}点，{hit["reason"]}。'
            elif review.get('status')=='passed':
                text+='；手动点云复核通过。'
            elif review.get('status')=='disabled':
                text+='；配准点云避碰已关闭。'
            self.status.setText(text);self.log('INFO',text)
            motion=result.get('joint_motion_statistics')
            if motion:
                text+='\n各轴累计运动(°)：'+str([round(v,2) for v in motion['total_travel_deg']])+f'；J1相对种子最大偏移{motion["j1_max_deviation_from_seed_deg"]:.3f}°'
                self.status.setText(text)
            self.details.setPlainText(json.dumps({'seed':result.get('input_seed_joint_deg',result['seed_joint_deg']),
                'seed_source':result['seed_source'],'continuous_validation':continuous,
                'registration_warm_start':result.get('registration_warm_start'),
                'candidate_selection':result.get('candidate_selection'),
                'joint_motion_statistics':motion,'point_cloud_check':cloud,'point_cloud_review':review,
                'ik_call_statistics':statistics,'timing':result.get('timing'),
                'secondary_retry':result.get('secondary_retry'),
                'failures':result['failures'],'next':result['next']},ensure_ascii=False,indent=2))
            timing=result.get('timing') or {}
            self._finish_ik_elapsed(timing.get('audit_wall_seconds'))
            labels={'preparation_seconds':'输入准备','candidate_generation':'候选生成',
                'registration_parallel_solve':'配准复用并行求解',
                'local_point_solve':'本地逐点求解','official_ik':'官方IK','official_fk':'正解核对',
                'redundancy_refinement':'关节偏好优化','endpoint_checks':'单点碰撞与限位' if point_only else '端点检查',
                'edge_checks':'连线检查',
                'reference_curve_build':'生成插值曲线','reference_curve_checks':'插值曲线检查',
                'finalization_seconds':'整理报告','manual_cloud_seconds':'手动点云复核'}
            phases={**timing,**timing.get('phase_seconds',{})}
            if 'elapsed_s' in review:phases['manual_cloud_seconds']=review['elapsed_s']
            self.ik_timing.setText(' / '.join(f'{label} {phases[key]:.2f} 秒'
                                            for key,label in labels.items() if key in phases))
            if timing:self.log('INFO','⑥ 求解耗时统计：'+json.dumps(timing,ensure_ascii=False))
            self._refresh_retry_controls()
            self.authoring.workspace_panel.refresh()
        except Exception as error:self.fail(str(error))

    def _same_result_geometry(self):
        return (self._result_document is self._last_doc and self._last_doc is self._doc()
                and self._result_geometry==self._last_key)

    def _selected_failure(self):
        row=self._selected_result_row
        if (not self.result or 'continuous_validation' not in self.result
                or not self._same_result_geometry() or not 0<=row<len(self.result['rows'])):
            return None,None
        items=self.result['rows'];item=items[row]
        if self.result.get('verification_mode')=='point_only':
            return (None if item['point_checked'] else item),None
        if item['edge_checked']:return None,None
        detail=item.get('check_detail') or {}
        if row and (detail.get('kind')=='missing_predecessor'
                or item.get('reason')=='上一点未通过，不能跨过该点确认相邻连线'):
            preceding=items[row-1]
            if not preceding.get('point_checked'):
                return item,preceding
        return item,None

    def _selected_step_row(self):
        row=self._selected_result_row
        if (not self.result or 'continuous_validation' not in self.result
                or not self._same_result_geometry() or not 0<=row<len(self.result['rows'])):
            return None
        item=self.result['rows'][row]
        if self.result.get('verification_mode')=='point_only':return None
        key=f'{item["segment"]}:{item["index"]}'
        overrides=self._doc().metadata.get('ik_constraints',{}).get('max_segment_step_deg_by_point',{})
        if item['index']>0 and (key in overrides or not item['edge_checked']):
            return item
        return None

    def _refresh_retry_controls(self):
        item,preceding=self._selected_failure()
        idle=self.worker is None
        self.optimize_path_btn.setEnabled(idle and self.result is not None and self._same_result_geometry())
        pose=self._pose_retry
        self.locate_predecessor_btn.setEnabled(preceding is not None and idle)
        self.retry_btn.setEnabled(item is not None and idle)
        self.retry_limits_btn.setEnabled(item is not None and idle)
        step_row=self._selected_step_row()
        self.retry_step_btn.setEnabled(step_row is not None and idle)
        self.drag_failure_position_btn.setEnabled(idle and (item is not None or pose is not None))
        self.drag_failure_orientation_btn.setEnabled(idle and (item is not None or pose is not None))
        self.local_pose_retry_btn.setEnabled(idle and pose is not None and pose['edited_geometry'] is not None)
        if pose is not None:
            sid,index=pose['target']
            text=f'编辑目标为第{sid+1}段第{index+1}点。'
            if self.authoring.editor.mode.currentData() in ('translate','rotate'):
                text+='左键按住该点拖动，松开应用。'
            if pose['edited_geometry'] is not None:text+='已修改，可局部重逆解。'
        elif item is None:
            text='选择未通过的连续重解结果，查看对应的步骤。'
        elif preceding is not None:
            text=(f'当前连线等待第{preceding["segment"]+1}段第{preceding["index"]+1}点通过。'
                  '二次重解会从该前置失败点及其邻近点着手。')
        else:
            detail=item.get('check_detail') or {}
            text=(f'J{detail["joint"]} 步差 {detail["step_deg"]:.2f}°，本次上限 {detail["maximum_deg"]:g}°。'
                  '可单独设置进入该点的步差上限。' if detail.get('kind')=='continuity_joint_step'
                  else str(item.get('reason','当前点未通过')))
        if step_row is not None:
            key=f'{step_row["segment"]}:{step_row["index"]}'
            mode=self._doc().metadata['ik_constraints'].get('max_segment_step_deg_by_point',{}).get(key)
            if mode is not None:text+=f' 该入边当前单独使用 {mode:g}°。'
        self.failure_hint.setText(text)

    def locate_predecessor(self):
        _,preceding=self._selected_failure()
        if self.worker is None and preceding is not None:
            self.results.setCurrentIndex(self.result_model.index(self._selected_result_row-1,0))
            self.results.scrollTo(self.results.currentIndex())

    def retry_failure(self):
        item,preceding=self._selected_failure()
        if self.worker is not None or item is None:return
        if self._result_geometry!=bounds.geometry_key(self._doc()):
            self.fail('名义轨迹已改变，请重新连续重解后定位失败点')
            return
        target=preceding or item
        from cleanbot_hardware.editor_program import CONTINUOUS_IK_MODE
        self.start(solve_mode=CONTINUOUS_IK_MODE,retry_target=(target['segment'],target['index']),
                   point_only=self.result.get('verification_mode')=='point_only')

    def retry_failure_with_limits(self):
        item,preceding=self._selected_failure()
        if self.worker is not None or item is None:return
        report=self.result;document=self._doc();geometry=self._result_geometry
        target=preceding or item;sid,index=target['segment'],target['index']
        point_key=f'{sid}:{index}'
        try:
            self._require_offline_job()
            if geometry!=bounds.geometry_key(document):
                raise ValueError('名义轨迹已改变，请重新连续重解后定位失败点')
            spec=self._spec();basis=spec['position_reference']
            previous=spec['points'].get(point_key,spec['default'])
            point_label=f'第{sid+1}段第{index+1}点'
            description=f'仅修改{point_label}。'
            if preceding is not None:
                description+=f'所选第{item["segment"]+1}段第{item["index"]+1}点需要此点先通过。'
            description+='\nXYZ 基准为'+('刷头 TCP' if basis=='tcp' else '法兰点')+'。'
            edited=_edit_point_tolerance(self,point_label,description,previous)
            if edited is None:return
            self._require_offline_job()
            if self.result is not report or self._doc() is not document or geometry!=bounds.geometry_key(document):
                raise ValueError('轨迹或结果已变化，请重新选择失败点')
            spec=self._spec()
            if spec['position_reference']!=basis or spec['points'].get(point_key,spec['default'])!=previous:
                raise ValueError('该点容差已变化，请重新选择失败点')
            if self._input_save_timer.isActive():
                self._input_save_timer.stop();self._save_defaults()
            spec['points'][point_key]=edited
            self._commit_constraints(spec)
            self.authoring.editor.select_from_view(sid,index)
            self.log('INFO',f'已保存{point_label}容差，开始重解。')
            from cleanbot_hardware.editor_program import CONTINUOUS_IK_MODE
            self.start(solve_mode=CONTINUOUS_IK_MODE,retry_target=(sid,index),
                       point_only=report.get('verification_mode')=='point_only')
        except Exception as error:self.fail(str(error))

    def retry_with_point_step(self):
        item=self._selected_step_row()
        if self.worker is not None or item is None:return
        report=self.result;document=self._doc();geometry=self._result_geometry
        sid,index=item['segment'],item['index'];key=f'{sid}:{index}'
        try:
            self._require_offline_job()
            if geometry!=bounds.geometry_key(document):
                raise ValueError('名义轨迹已改变，请重新连续重解后选择入边')
            spec=self._spec();field='max_segment_step_deg_by_point'
            current=spec.get(field,{}).get(key)
            note=f'只调整第{sid+1}段第{index}点 → 第{index+1}点的关节步差上限。\n'
            detail=item.get('check_detail') or {}
            if detail.get('kind')=='continuity_joint_step':
                note+=f'本次 J{detail["joint"]} 步差 {detail["step_deg"]:.2f}°。\n'
            note+=f'输入 0 跟随全段上限（当前 {self.max_segment_step.value():g}°）。'
            value,accepted=QtWidgets.QInputDialog.getDouble(self,'该点入边步差上限（°）',note,
                current if current is not None else self.max_segment_step.value(),0.,MAX_CONFIGURED_STEP_DEG,2)
            if not accepted:return
            self._require_offline_job()
            if self.result is not report or self._doc() is not document or geometry!=bounds.geometry_key(document):
                raise ValueError('轨迹或结果已变化，请重新选择入边')
            spec=self._spec();overrides=spec.setdefault(field,{})
            if overrides.get(key)!=current:
                raise ValueError('该入边步差上限已变化，请重新选择')
            if value==0.:overrides.pop(key,None)
            else:overrides[key]=validate_max_segment_step_deg(value)
            if not overrides:spec.pop(field)
            self._commit_constraints(spec)
            from cleanbot_hardware.editor_program import CONTINUOUS_IK_MODE
            self.start(solve_mode=CONTINUOUS_IK_MODE,retry_target=(sid,index),reuse_rows=report['rows'])
        except Exception as error:self.fail(str(error))

    def focus_failure_pose(self,mode):
        if self.worker is not None:return
        try:
            self._require_offline_job()
            document=self._doc();active=self._pose_retry
            if active is None:
                item,preceding=self._selected_failure()
                if item is None:return
                if bounds.geometry_key(document)!=self._result_geometry:
                    raise ValueError('名义轨迹已改变，请重新连续重解后定位失败点')
                target=preceding or item
                point=(target['segment'],target['index'])
                active={'document':document,'target':point,'edited_geometry':None,
                    'original_cache_baseline':self._baseline_spec_digest,
                    'other_points_key':bounds.geometry_key(document,exclude_point=point)}
                self._pose_retry=active
            self.restrictions.pick_btn.setChecked(False)
            editor=self.authoring.editor
            self.authoring.pages.setCurrentWidget(editor)
            editor.focus_failed_pose(*active['target'],mode=mode)
            self._refresh_retry_controls()
        except Exception as error:
            self._clear_pose_retry();self.fail(str(error))

    def retry_edited_pose(self):
        active=self._pose_retry
        if self.worker is not None or active is None or active['edited_geometry'] is None:return
        document=self._doc()
        if (document is not active['document'] or bounds.geometry_key(document)!=active['edited_geometry']
                or bounds.geometry_key(document,exclude_point=active['target'])!=active['other_points_key']):
            self._clear_pose_retry()
            self.fail('其他点或轨迹结构已改变，请重新连续重解')
            return
        from cleanbot_hardware.editor_program import CONTINUOUS_IK_MODE
        self.start(solve_mode=CONTINUOUS_IK_MODE,retry_target=active['target'],
            reuse_rows=self.result['rows'],point_only=self.result.get('verification_mode')=='point_only')

    def select_result(self,row,_column):
        if row!=self._selected_result_row and self._pose_retry is not None and not self._pose_retry['edited_geometry']:
            self._clear_pose_retry()
        self._selected_result_row=row
        self._refresh_retry_controls()
        if not self.result or not 0<=row<len(self.result['rows']):return
        item=self.result['rows'][row]
        if self._same_result_geometry():
            self.authoring.editor.select_from_view(item['segment'],item['index'])
        cause=('单点检查未通过' if not item.get('point_checked') else '进入本点的相邻连线未通过') if not item.get('edge_checked') else '单点与相邻连线通过'
        if self.result.get('verification_mode')=='point_only':
            cause='单点检查通过' if item['point_checked'] else '单点检查未通过' if item['ik_ok'] else '逐点求解未找到候选'
        self.details.setPlainText(cause+'：'+item.get('reason','')+'\n'+json.dumps(item,ensure_ascii=False,indent=2))

    def apply_result(self):
        try:
            if self.worker is not None or not self._can_apply_result():raise ValueError('尚无可应用的完整候选')
            if self._result_signature!=self.signature():raise ValueError('名义轨迹/容差/种子/模型已改变，请重新逆解')
            if self.result.get('point_cloud_review',{}).get('status') in ('pending','failed'):
                raise ValueError('配准点云避碰尚未通过，请先检查')
            doc=self._doc();doc.checkpoint()
            for row in self.result['rows']:
                matrix=np.asarray(row['selected_T_base_from_flange']);segment=doc.segments[row['segment']];index=row['index']
                segment.xyz[index]=matrix[:3,3];segment.quat[index]=Rotation.from_matrix(matrix[:3,:3]).as_quat()
            doc.metadata['ik_candidate_applied']={'report':str(self.report_path),'hardware_authorized':False}
            doc.dirty=True;self.authoring.editor.refresh();self.invalidate_result()
            self.status.setText('候选已显式应用为几何预览；尚未授权执行。如名义轨迹发生变化，旧容差已重置0，请保存并重新检查。')
        except Exception as error:self.fail(str(error))

    def fail(self,text):self.invalidate_result();self.status.setText('逆解操作未完成：'+str(text));self.log('ERROR',self.status.text())

    def _on_progress(self,_percent,text):
        if self.worker is None or self.worker.isInterruptionRequested():return
        self.status.setText(text)

    def cancel(self):
        if self.worker is not None:
            self.worker.requestInterruption();self.cancel_btn.setEnabled(False)
            self.cancel_btn.setText('正在取消…')
            self.status.setText('正在取消离线计算；等待当前一次SDK调用返回，不再尝试后续候选。未发送运动命令。')

    def finished(self,expected=None):
        if self.worker is None or (expected is not None and expected is not self.worker):return
        worker=self.worker;self.worker=None
        self._finish_ik_elapsed()
        self.authoring.pages.setEnabled(True);self._set_inputs_enabled(True);self.solve_btn.setEnabled(True);self.continuous_btn.setEnabled(True);self.cancel_btn.setEnabled(False)
        self.registration_reuse_btn.setEnabled(True)
        self.cancel_btn.setText('取消计算')
        self._set_authoring_enabled(True)
        self._refresh_retry_controls()
        self.cloud_check_btn.setEnabled(self._can_check_cloud())
        self.path_test_btn.setEnabled(self._can_test_path())
        self.apply_result_btn.setEnabled(self._can_apply_result())
        execution=getattr(self.host,'trajectory_panel',None)
        if execution is not None:
            execution.window.normal_busy=False
            evidence=(execution.service.program or {}).get('evidence',{})
            if self._failed_cloud_report and evidence.get('report_sha256')==self._failed_cloud_report:
                self._revoke_changed_geometry_program(execution,'⑥复核发现点云碰撞，已清除对应的⑧程序；请调整后重新检查。')
            execution.window.update_buttons();self.host._sync_trajectory_ownership()
        self._failed_cloud_report=None
        if worker is not None:worker.deleteLater()

    def shutdown(self):
        if self._input_save_timer.isActive():self._input_save_timer.stop();self._save_defaults()
        if self.worker is not None:
            self.cancel()
            if not self.worker.wait(5000):return False
        return True
