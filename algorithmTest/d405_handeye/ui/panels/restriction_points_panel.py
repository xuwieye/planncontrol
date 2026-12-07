"""Base-frame forbidden regions and flange camera; no robot I/O."""
import copy
import json
from pathlib import Path
import numpy as np
from PyQt5 import QtCore,QtWidgets
from cleanbot_hardware.restriction_points import empty_config,normalize_config
from trajectory_editor.core import atomic_write


REGION_LISTS={'sphere':'points','box':'boxes','cylinder':'cylinders'}
REGION_TYPES={name:kind for kind,name in REGION_LISTS.items()}
REGION_LABELS={'points':'球','boxes':'箱','cylinders':'柱'}


class RestrictionPointsPanel(QtWidgets.QGroupBox):
    def __init__(self,ik):
        super().__init__('环境限制区域 / 法兰相机包络（随⑥轨迹保存）',ik)
        self.ik=ik;self.authoring=ik.authoring;self.config=empty_config();self._loading=False
        self._doc=None;self._key=None;self._selected=None
        self._region_preview_active=self._camera_preview_active=False
        layout=QtWidgets.QVBoxLayout(self)
        self.enabled=QtWidgets.QCheckBox('启用环境禁区（机械臂及末端附件避碰）');layout.addWidget(self.enabled)
        self.enabled.toggled.connect(self.enabled_changed)
        info=QtWidgets.QLabel('红色=启用禁区，青色=法兰相机，灰虚线=未启用，黄色虚线=未保存草稿。禁区使用当前Base坐标，相机使用法兰坐标。')
        info.setWordWrap(True);layout.addWidget(info)
        self.pages=QtWidgets.QTabWidget();layout.addWidget(self.pages)
        scene_page=QtWidgets.QWidget();layout=QtWidgets.QVBoxLayout(scene_page);self.pages.addTab(scene_page,'环境限制区域')
        self.kind=QtWidgets.QComboBox()
        self.kind.addItem('球形限制点','sphere')
        self.kind.addItem('长方体禁入区（可旋转）','box')
        self.kind.addItem('圆柱体禁入区（可旋转）','cylinder')
        layout.addWidget(self.kind);self.kind.currentIndexChanged.connect(self.shape_changed)
        grid=QtWidgets.QGridLayout();layout.addLayout(grid);self.xyz=[]
        for i,name in enumerate(('X mm','Y mm','Z mm')):
            field=QtWidgets.QDoubleSpinBox();field.setDecimals(3);field.setRange(-1e6,1e6)
            self.xyz.append(field);grid.addWidget(QtWidgets.QLabel(name),i,0);grid.addWidget(field,i,1)
        self.radius=QtWidgets.QDoubleSpinBox();self.radius.setDecimals(2);self.radius.setRange(.1,10000);self.radius.setValue(25)
        self.radius_label=QtWidgets.QLabel('禁区半径 mm')
        grid.addWidget(self.radius_label,3,0);grid.addWidget(self.radius,3,1)
        self.radius.setToolTip('初始25mm只是可编辑值，不是障碍物实测尺寸。半径必须大于0；接触边界也拒绝。')
        self.height=QtWidgets.QDoubleSpinBox();self.height.setDecimals(2);self.height.setRange(.1,1e6);self.height.setValue(100)
        self.height_label=QtWidgets.QLabel('圆柱全高 mm')
        grid.addWidget(self.height_label,4,0);grid.addWidget(self.height,4,1)
        self.cylinder_note=QtWidgets.QLabel('XYZ 为两端面之间的中心，圆柱轴为局部 Z，由下方角度旋转到当前 Base。')
        self.cylinder_note.setWordWrap(True)
        self.box_fields=QtWidgets.QWidget();boxform=QtWidgets.QGridLayout(self.box_fields);boxform.setContentsMargins(0,0,0,0)
        self.rotation_fields=QtWidgets.QWidget()
        rotation_form=QtWidgets.QGridLayout(self.rotation_fields);rotation_form.setContentsMargins(0,0,0,0)
        self.size=[];self.rpy=[]
        for i,name in enumerate(('X','Y','Z')):
            size=QtWidgets.QDoubleSpinBox();size.setDecimals(2);size.setRange(.1,1e6);size.setValue(100)
            angle=QtWidgets.QDoubleSpinBox();angle.setDecimals(2);angle.setRange(-3600,3600)
            boxform.addWidget(QtWidgets.QLabel(name+'全长 mm'),i,0);boxform.addWidget(size,i,1)
            rotation_form.addWidget(QtWidgets.QLabel('R'+name+' °'),0,i*2);rotation_form.addWidget(angle,0,i*2+1)
            self.size.append(size);self.rpy.append(angle)
        layout.addWidget(self.box_fields)
        layout.addWidget(self.cylinder_note)
        layout.addWidget(self.rotation_fields)
        self.clearance=QtWidgets.QDoubleSpinBox();self.clearance.setDecimals(2);self.clearance.setRange(0,1000)
        grid.addWidget(QtWidgets.QLabel('额外净空 mm'),5,0);grid.addWidget(self.clearance,5,1)
        self.clearance.valueChanged.connect(self.clearance_changed)
        self.point_enabled=QtWidgets.QCheckBox('该区域启用');self.point_enabled.setChecked(True);layout.addWidget(self.point_enabled)
        self.label=QtWidgets.QLineEdit();self.label.setPlaceholderText('区域名称（可选）');layout.addWidget(self.label)
        row=QtWidgets.QHBoxLayout();layout.addLayout(row)
        self.add_btn=QtWidgets.QPushButton('添加区域');self.update_btn=QtWidgets.QPushButton('更新选中')
        self.remove_btn=QtWidgets.QPushButton('删除选中');self.clear_btn=QtWidgets.QPushButton('清空环境禁区')
        for button in (self.add_btn,self.update_btn,self.remove_btn,self.clear_btn):row.addWidget(button)
        self.add_btn.clicked.connect(self.add_point);self.update_btn.clicked.connect(self.update_point)
        self.remove_btn.clicked.connect(self.remove_point);self.clear_btn.clicked.connect(self.clear_points)
        self.pick_btn=QtWidgets.QPushButton('从左侧点云拾取区域中心（一次）');self.pick_btn.setCheckable(True)
        self.pick_btn.toggled.connect(self.pick);layout.addWidget(self.pick_btn)
        self.pick_btn.setToolTip('点云必须已在当前Base坐标系。左击拾取当前形状的禁区中心，不会新增轨迹点。')
        self.table=QtWidgets.QTableWidget(0,4);self.table.setHorizontalHeaderLabels(['类型 / ID / 名称','中心XYZ mm','尺寸 mm','启用'])
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers);self.table.setWordWrap(False)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True);self.table.setMaximumHeight(155)
        for i,width in enumerate((110,180,75,55)):self.table.setColumnWidth(i,width)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.currentCellChanged.connect(lambda row,column,*_:self.select_row(row,column) if not self._loading else None)
        layout.addWidget(self.table)
        row=QtWidgets.QHBoxLayout();layout.addLayout(row)
        self.import_btn=QtWidgets.QPushButton('导入限制配置JSON');self.export_btn=QtWidgets.QPushButton('另存限制配置JSON')
        row.addWidget(self.import_btn);row.addWidget(self.export_btn)
        self.import_btn.clicked.connect(self.import_file);self.export_btn.clicked.connect(self.export_file)
        self.note=QtWidgets.QLabel('手动禁区配置随⑥轨迹保存，并冻结到检查报告和关节包。')
        self.note.setWordWrap(True);layout.addWidget(self.note)
        camera_page=QtWidgets.QWidget();camera_layout=QtWidgets.QVBoxLayout(camera_page);self.pages.addTab(camera_page,'法兰相机包络')
        camera_note=QtWidgets.QLabel('相机为附着法兰的长方体：中心XYZ和旋转相对零工具法兰，不是刷头TCP。默认模板采用已确认中心[73.48,0,24.5]mm，全长XYZ=[85,42,104]mm、旋转0°；必须点击保存才加入当前轨迹。相机自碰检查独立于环境总开关。')
        camera_note.setWordWrap(True);camera_layout.addWidget(camera_note)
        self.camera_enabled=QtWidgets.QCheckBox('启用相机包络（含非安装相邻连杆自碰检查）');camera_layout.addWidget(self.camera_enabled)
        camera_grid=QtWidgets.QGridLayout();camera_layout.addLayout(camera_grid)
        self.camera_center=[];self.camera_size=[];self.camera_rpy=[]
        camera_grid.setColumnStretch(0,0)
        for column in (1,2,3):camera_grid.setColumnStretch(column,1)
        for column,axis in enumerate('XYZ',start=1):camera_grid.addWidget(QtWidgets.QLabel(axis),0,column)
        for row,(name,values,defaults) in enumerate((('中心 mm',self.camera_center,(73.48,0,24.5)),
                ('全长 mm',self.camera_size,(85,42,104)),('旋转 °',self.camera_rpy,(0,0,0))),start=1):
            camera_grid.addWidget(QtWidgets.QLabel(name),row,0)
            for column,default in enumerate(defaults,start=1):
                field=QtWidgets.QDoubleSpinBox();field.setDecimals(3)
                field.setRange(.1 if row==2 else -1e6,1e6);field.setValue(default)
                field.setMinimumWidth(72);field.setSizePolicy(QtWidgets.QSizePolicy.Ignored,QtWidgets.QSizePolicy.Fixed)
                values.append(field);camera_grid.addWidget(field,row,column)
        self.camera_save=QtWidgets.QPushButton('保存相机包络到当前轨迹（使旧检查失效）');self.camera_save.clicked.connect(self.save_camera);camera_layout.addWidget(self.camera_save)
        self.camera_note=QtWidgets.QLabel('尚未保存相机包络；模板输入不会自动影响旧轨迹。');self.camera_note.setWordWrap(True);camera_layout.addWidget(self.camera_note)
        camera_layout.addStretch(1);self._entries=[];self.shape_changed()
        for field in (*self.xyz,self.radius,self.height,*self.size,*self.rpy):
            field.valueChanged.connect(self._region_preview_changed)
        self.point_enabled.toggled.connect(self._region_preview_changed)
        self.label.textChanged.connect(self._region_preview_changed)
        for field in (*self.camera_center,*self.camera_size,*self.camera_rpy):
            field.valueChanged.connect(self._camera_preview_changed)
        self.camera_enabled.toggled.connect(self._camera_preview_changed)
        self.pages.currentChanged.connect(self.update_previews)
        self.authoring.editor.restriction_point_picked.connect(self.picked)

    def shape_changed(self,*_):
        kind=self.kind.currentData()
        self.box_fields.setVisible(kind=='box')
        self.rotation_fields.setVisible(kind!='sphere')
        self.radius_label.setVisible(kind!='box');self.radius.setVisible(kind!='box')
        self.height_label.setVisible(kind=='cylinder');self.height.setVisible(kind=='cylinder')
        self.cylinder_note.setVisible(kind=='cylinder')
        if _:self._region_preview_changed()

    def _region_preview_changed(self,*_):
        if self._loading:return
        self._region_preview_active=True
        self.update_previews()

    def _camera_preview_changed(self,*_):
        if self._loading:return
        self._camera_preview_active=True
        self.update_previews()

    def _camera_values(self):
        return dict(enabled=self.camera_enabled.isChecked(),frame='flange',
                    center_mm=[f.value() for f in self.camera_center],size_mm=[f.value() for f in self.camera_size],
                    rpy_deg=[f.value() for f in self.camera_rpy])

    def _selected_region(self):
        if self._selected is None:return None
        kind,index=self._selected
        return self.config[kind][index]

    def update_previews(self,*_):
        if self._loading:return
        doc=self.authoring.editor.doc;region=camera=selected_id=None
        if doc.frame=='current_robot_base' and any(len(segment.xyz) for segment in doc.segments):
            selected=self._selected_region()
            if self.pages.currentIndex()==0:
                selected_id=selected['id'] if selected is not None else None
                if self._region_preview_active:
                    draft=self._values(selected_id or '')
                    if draft!=selected:region=draft
            else:
                draft=self._camera_values()
                saved=self.config.get('camera')
                if (self._camera_preview_active or saved is None) and draft!=saved:camera=draft
        arguments=dict(region=region,camera=camera,selected_id=selected_id,clearance_mm=self.config['clearance_mm'])
        self.authoring.editor.view.set_restriction_preview(**arguments)
        workspace=getattr(self.authoring,'workspace_panel',None)
        if workspace is not None:workspace.view.set_restriction_preview(**arguments)

    def save_camera(self):
        def operation():
            data=copy.deepcopy(self.config);data['camera']=self._camera_values()
            self._commit(data)
        self.run(operation)

    def _idle(self):
        execution=getattr(self.authoring.host,'trajectory_panel',None)
        return self.ik.worker is None and (execution is None or not execution.owns_controller)

    def _require_edit(self):
        doc=self.authoring.editor.doc
        if not self._idle():raise ValueError('已有计算或运动任务；不能修改限制点，请先取消/停止并等待结束')
        if doc.frame!='current_robot_base' or not any(len(s.xyz) for s in doc.segments):
            raise ValueError('先在⑥载入当前Base下的轨迹；限制点不得混用采图Base/world/相机坐标')

    def _commit(self,data):
        self._require_edit();data=normalize_config(data)
        doc=self.authoring.editor.doc;doc.checkpoint();doc.metadata['restriction_config']=copy.deepcopy(data);doc.dirty=True
        if 'geometry_template' in doc.metadata:doc.metadata['geometry_template']['restriction_config']=copy.deepcopy(data)
        self.ik.invalidate_result();self.authoring.last_saved=None
        execution=getattr(self.authoring.host,'trajectory_panel',None)
        if execution is not None:
            execution.service.clear_program()
            w=execution.window;w.path.clear();w.summary.clear();w.scope_label.setText('限制点已改变；旧⑧程序已清除，请在⑥重新检查')
            w.start_label.setText('尚无新的关节程序');w.confirm.setChecked(False);w.identity_confirm.setChecked(False)
            w.progress.setText('限制点已改变，未运动；请重新逆解/检查并送⑧。');w.update_buttons()
        self.sync_document();self.ik.status.setText('限制点已更新；旧检查/⑧程序失效。请保存轨迹并重新检查。')

    def run(self,operation):
        try:operation()
        except Exception as error:self.note.setText('限制点操作未完成：'+str(error));self.ik.log('ERROR',self.note.text())

    def _values(self,id):
        kind=self.kind.currentData()
        values={'id':id,'label':self.label.text().strip(),'center_mm':[w.value() for w in self.xyz],
                'enabled':self.point_enabled.isChecked()}
        if kind=='box':values['size_mm']=[w.value() for w in self.size]
        else:values['radius_mm']=self.radius.value()
        if kind!='sphere':values['rpy_deg']=[w.value() for w in self.rpy]
        if kind=='cylinder':values['height_mm']=self.height.value()
        return values

    @staticmethod
    def _regions(data):
        return [(key,index) for key in REGION_LISTS.values() for index in range(len(data.get(key,[])))]

    def add_point(self):
        def operation():
            data=copy.deepcopy(self.config);key=REGION_LISTS[self.kind.currentData()]
            ids={data[name][index]['id'] for name,index in self._regions(data)};number=1
            while 'R'+str(number) in ids:number+=1
            rows=data.setdefault(key,[])
            rows.append(self._values('R'+str(number)))
            if not ids:data['enabled']=True
            self._commit(data);self.select_row(self._entries.index((key,len(rows)-1)),0)
        self.run(operation)

    def update_point(self):
        def operation():
            if self._selected is None:raise ValueError('请先选中限制点')
            key,index=self._selected;wanted=REGION_LISTS[self.kind.currentData()]
            if key!=wanted:raise ValueError('选中区域类型不能直接更改；请添加新区域后删除旧区域')
            data=copy.deepcopy(self.config);data[key][index]=self._values(data[key][index]['id']);self._commit(data)
        self.run(operation)

    def remove_point(self):
        def operation():
            self._require_edit()
            if self._selected is None:raise ValueError('请先选中限制点')
            key,index=self._selected;data=copy.deepcopy(self.config);del data[key][index]
            if not self._regions(data):data['enabled']=False
            self._selected=None;self._region_preview_active=False;self._commit(data)
        self.run(operation)

    def clear_points(self):
        def operation():
            self._require_edit()
            data=empty_config()
            if 'camera' in self.config:data['camera']=copy.deepcopy(self.config['camera'])
            self._region_preview_active=False;self._commit(data)
            self.update_previews()
        self.run(operation)

    def enabled_changed(self,enabled):
        if self._loading:return
        def operation():
            data=copy.deepcopy(self.config);data['enabled']=enabled;self._commit(data)
        self.run(operation)

    def clearance_changed(self,value):
        if self._loading:return
        def operation():
            data=copy.deepcopy(self.config);data['clearance_mm']=value;self._commit(data)
        self.run(operation)

    def select_row(self,row,_column=0):
        if not 0<=row<len(self._entries):return
        key,index=self._entries[row];self._selected=(key,index);point=self.config[key][index]
        previous=self._loading;self._loading=True
        try:
            self.kind.setCurrentIndex(self.kind.findData(REGION_TYPES[key]))
            for field,value in zip(self.xyz,point['center_mm']):field.setValue(value)
            if key=='boxes':
                for field,value in zip(self.size,point['size_mm']):field.setValue(value)
            else:self.radius.setValue(point['radius_mm'])
            if key!='points':
                for field,value in zip(self.rpy,point['rpy_deg']):field.setValue(value)
            if key=='cylinders':self.height.setValue(point['height_mm'])
            self.label.setText(point['label']);self.point_enabled.setChecked(point['enabled'])
            self._region_preview_active=False
            blocked=self.table.blockSignals(True)
            try:self.table.setCurrentCell(row,0);self.table.selectRow(row)
            finally:self.table.blockSignals(blocked)
        finally:self._loading=previous
        self.update_previews()

    def pick(self,enabled):
        if self._loading:return
        try:
            if enabled:self._require_edit()
            self.authoring.editor.set_restriction_pick(enabled)
            if enabled:self.note.setText('在左侧当前Base点云上左击：添加当前所选禁区的中心，不会新增轨迹点。')
        except Exception as error:
            self.pick_btn.blockSignals(True);self.pick_btn.setChecked(False);self.pick_btn.blockSignals(False)
            self.note.setText(str(error))

    def picked(self,xyz_m):
        self.pick_btn.blockSignals(True);self.pick_btn.setChecked(False);self.pick_btn.blockSignals(False)
        point=np.asarray(xyz_m,float)
        if point.shape!=(3,) or not np.isfinite(point).all():self.note.setText('点云拾取坐标无效');return
        for field,value in zip(self.xyz,point*1000):field.setValue(float(value))
        self.add_point()

    def import_file(self,path=None):
        if isinstance(path,bool):path=None
        if not path:path,_=QtWidgets.QFileDialog.getOpenFileName(self,'导入当前Base限制点','', 'JSON (*.json)')
        if path:self.run(lambda:self._commit(normalize_config(json.loads(Path(path).read_text(encoding='utf-8-sig')))))

    def export_file(self,path=None):
        if isinstance(path,bool):path=None
        if not path:path,_=QtWidgets.QFileDialog.getSaveFileName(self,'保存当前Base限制点','restriction_points.json','JSON (*.json)')
        if path:self.run(lambda:atomic_write(path,json.dumps(self.config,ensure_ascii=False,indent=2)+'\n'))

    def sync_document(self):
        doc=self.authoring.editor.doc
        try:
            config=normalize_config(doc.metadata.get('restriction_config',empty_config()))
            key=(doc.frame,json.dumps(config,sort_keys=True))
            if doc is self._doc and key==self._key:return
            same_doc=doc is self._doc
            prior_selection=self._selected_region() if same_doc else None
            prior_camera=self.config.get('camera') if same_doc else None
            self._doc=doc;self._key=key;self.config=config;self._selected=None;self._loading=True
            self.enabled.setChecked(config['enabled']);self.clearance.setValue(config['clearance_mm'])
            self._entries=self._regions(config)
            if not same_doc:self._region_preview_active=False
            self.table.setRowCount(len(self._entries))
            current_row=-1
            for i,(kind,index) in enumerate(self._entries):
                p=config[kind][index]
                if prior_selection is not None and p['id']==prior_selection['id']:current_row=i
                dimensions=(f'R {p["radius_mm"]:g} / H {p["height_mm"]:g}' if kind=='cylinders'
                            else str(p.get('radius_mm',p.get('size_mm'))))
                for j,value in enumerate((REGION_LABELS[kind]+' '+p['id']+' '+p['label'],str(p['center_mm']),dimensions,'是' if p['enabled'] else '否')):
                    self.table.setItem(i,j,QtWidgets.QTableWidgetItem(value))
            if current_row>=0:
                kind,index=self._entries[current_row]
                if self._region_preview_active and config[kind][index]==prior_selection:self._selected=(kind,index)
                else:self.select_row(current_row)
            else:self.table.setCurrentCell(-1,-1)
            camera=config.get('camera')
            if not same_doc or camera!=prior_camera:
                self._camera_preview_active=False
                self.camera_enabled.setChecked(bool(camera and camera['enabled']))
                for fields,name,default in ((self.camera_center,'center_mm',(73.48,0,24.5)),
                        (self.camera_size,'size_mm',(85,42,104)),(self.camera_rpy,'rpy_deg',(0,0,0))):
                    for f,value in zip(fields,camera[name] if camera else default):f.setValue(value)
            self.camera_note.setText(('已保存相机包络：'+str(camera)+'；需要重新逆解/检查。') if camera else '尚未保存相机包络；模板输入不会自动影响旧轨迹。')
            overlay=config if doc.frame=='current_robot_base' else None
            self.authoring.editor.view.set_restriction_points(overlay)
            if hasattr(self.authoring,'workspace_panel'):self.authoring.workspace_panel.view.set_restriction_points(overlay)
            count=sum(config[k][i]['enabled'] for k,i in self._entries) if config['enabled'] else 0
            self.note.setText(f'共{len(self._entries)}个环境区域，启用{count}个；随⑥轨迹保存，修改后须重新逆解和检查。')
        except Exception as error:self.note.setText('限制点配置无效，不能开始检查：'+str(error))
        finally:self._loading=False
        self.update_previews()

    def set_inputs_enabled(self,enabled):
        for control in (self.enabled,self.clearance,self.point_enabled,self.label,*self.xyz,self.radius,self.height,self.kind,*self.size,*self.rpy,
                self.camera_enabled,*self.camera_center,*self.camera_size,*self.camera_rpy,self.camera_save,
                self.add_btn,self.update_btn,self.remove_btn,self.clear_btn,self.pick_btn,self.import_btn):control.setEnabled(enabled)
        if not enabled and self.pick_btn.isChecked():self.pick_btn.setChecked(False)
