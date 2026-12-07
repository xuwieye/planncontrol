"""Native, software-rendered ⑥ FK workspace / current path diagnostics. No robot I/O."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
from PyQt5 import QtCore,QtGui,QtWidgets
from trajectory_editor.view import EditorView
from trajectory_editor.core import Segment
from calib import trajectory_document as td
from cleanbot_hardware.offline_kinematics import Arm


class WorkspaceView(EditorView):
    def __init__(self,parent=None):
        super().__init__(parent);self.bad=[];self.chain=None;self.hide_reference_gizmo=True

    def paintEvent(self,event):
        super().paintEvent(event)
        painter=QtGui.QPainter(self);painter.setRenderHint(QtGui.QPainter.Antialiasing)
        origin=np.zeros(3)
        for i,color in enumerate(((239,95,95),(95,222,135),(95,160,255))):
            self._line(painter,origin,np.eye(3)[i]*.2,color,4)
            uv,_,valid=self.project([np.eye(3)[i]*.22])
            if valid[0]:painter.setPen(QtGui.QColor(*color));painter.drawText(QtCore.QPointF(*uv[0]),'Base '+'XYZ'[i])
        if self.chain is not None:
            for a,b in zip(self.chain[:-1],self.chain[1:]):self._line(painter,a,b,(235,240,250),5)
        if self.bad:
            uv,_,valid=self.project(self.bad)
            painter.setPen(QtGui.QPen(QtGui.QColor('#ff505c'),3))
            for p in uv[valid]:
                painter.drawLine(QtCore.QPointF(*(p-6)),QtCore.QPointF(*(p+6)))
                painter.drawLine(QtCore.QPointF(p[0]-6,p[1]+6),QtCore.QPointF(p[0]+6,p[1]-6))
        painter.end()


class TrajectoryWorkspace(QtWidgets.QWidget):
    def __init__(self,authoring):
        super().__init__(authoring);self.authoring=authoring;self.arm=None;self.samples=None;self._model_key=None;self._loading=False;self.historical=None
        layout=QtWidgets.QVBoxLayout(self);row=QtWidgets.QHBoxLayout();layout.addLayout(row)
        self.role=QtWidgets.QComboBox();self.role.addItem('法兰位置','flange');self.role.addItem('刷头TCP接触点','tcp')
        self.candidate=QtWidgets.QCheckBox('显示本次IK候选（未通过也标红）')
        self.refresh_btn=QtWidgets.QPushButton('刷新工作空间 / 当前轨迹')
        for w in (self.role,self.candidate,self.refresh_btn):row.addWidget(w)
        self.report_btn=QtWidgets.QPushButton('读取IK报告（只读）');self.report_btn.clicked.connect(self.read_report);row.addWidget(self.report_btn)
        presets=QtWidgets.QHBoxLayout();layout.addLayout(presets)
        for name,label in [('perspective','三维'),('top','XY'),('front','XZ'),('side','YZ')]:
            button=QtWidgets.QPushButton(label);button.clicked.connect(lambda _,n=name:self.view.preset(n));presets.addWidget(button)
        fit=QtWidgets.QPushButton('适应');fit.clicked.connect(lambda:self.view.fit_view());presets.addWidget(fit)
        self.summary=QtWidgets.QLabel('尚未载入模型；刷新只做本地FK采样，不连接机械臂。');self.summary.setWordWrap(True);layout.addWidget(self.summary)
        self.view=WorkspaceView();layout.addWidget(self.view,1)
        self.details=QtWidgets.QPlainTextEdit();self.details.setReadOnly(True);self.details.setMaximumHeight(135);layout.addWidget(self.details)
        self.view.point_selected.connect(self.select_point)
        self.refresh_btn.clicked.connect(self.refresh)
        self.role.currentIndexChanged.connect(self.refresh);self.candidate.toggled.connect(self.refresh)
        # One scene-model source in ⑥. It is not calibration or another coordinate compensation.
        group=QtWidgets.QGroupBox('⑥ 地面模型（仅碰撞诊断，不加到Base轨迹，不修改手眼/TCP）');self.scene_group=group;grid=QtWidgets.QGridLayout(group)
        self.mount=[];self._scene=None
        for i,name in enumerate(('X mm','Y mm','Z mm','RX °','RY °','RZ °')):
            field=QtWidgets.QDoubleSpinBox();field.setRange(-10000,10000);field.setDecimals(2)
            grid.addWidget(QtWidgets.QLabel(name),i//3,2*(i%3));grid.addWidget(field,i//3,2*(i%3)+1);self.mount.append(field)
            field.valueChanged.connect(self.model_changed)
        save=QtWidgets.QPushButton('保存本页地面模型');save.clicked.connect(self.save_scene);grid.addWidget(save,3,0,1,2)
        layout.addWidget(group)
        # Physical dimensions stay available even when floor checking is off.
        self.tool_group=QtWidgets.QGroupBox('⑥ 工具实体包络：直刷杆沿法兰+Z（TCP独立取⑤⑥轨迹）')
        tools=QtWidgets.QGridLayout(self.tool_group);self.tool_fields={};self._tool_doc=None;self._tool_key=None;self._tool_dirty=False;self._tool_error=None
        for i,(name,label) in enumerate((('shaft_diameter','刷杆直径 mm'),('head_diameter','刷头直径 mm'),('total_length','含刷头总长 mm'))):
            field=QtWidgets.QDoubleSpinBox();field.setRange(.001,10000);field.setDecimals(3)
            tools.addWidget(QtWidgets.QLabel(label),0,i*2);tools.addWidget(field,0,i*2+1);self.tool_fields[name]=field
            field.valueChanged.connect(self.tool_edited)
        self.tool_apply=QtWidgets.QPushButton('应用尺寸到当前轨迹');self.tool_apply.clicked.connect(self.apply_tool)
        tools.addWidget(self.tool_apply,1,0,1,2)
        self.tool_note=QtWidgets.QLabel();self.tool_note.setWordWrap(True);tools.addWidget(self.tool_note,1,2,1,4)
        hint=QtWidgets.QLabel('黄虚线即时预览尺寸草稿。点“应用尺寸”后才用于检查；刷头轴向长度按其直径建模。')
        hint.setWordWrap(True);tools.addWidget(hint,2,0,1,6);layout.addWidget(self.tool_group)
        self.authoring.editor.document_refreshed.connect(self.sync_tool)
        self.sync_tool()

    def _invalidate_tool_result(self):
        ik=self.authoring.ik_panel;ik.invalidate_result()
        ik._revoke_changed_geometry_program(getattr(self.authoring.host,'trajectory_panel',None))

    def sync_tool(self):
        doc=self.authoring.editor.doc
        try:tool=td.tool_geometry(doc)
        except Exception as error:
            self._tool_error=str(error);self.tool_note.setText('工具实体尺寸无效：'+str(error))
            self._show_tool_outline(None);return
        self._tool_error=None;key=tuple(tool.values())
        if doc is self._tool_doc and key==self._tool_key:return
        changed=self._tool_key is not None and key!=self._tool_key
        self._loading=True
        try:
            for name,field in self.tool_fields.items():field.setValue(tool[name])
            self._tool_doc=doc;self._tool_key=key;self._tool_dirty=False
            self.tool_note.setText('实体尺寸已从当前轨迹加载；修改尺寸不自动移动TCP/法兰轨迹。')
        finally:self._loading=False
        self._show_tool_outline(tool if any(len(s.xyz) for s in doc.segments) else None)
        if changed:self._invalidate_tool_result()

    def _show_tool_outline(self,tool,*,preview=None):
        self.authoring.editor.view.set_tool_body(tool,preview=preview)
        self.view.set_tool_body(tool,preview=preview)

    def _tool_inputs(self):
        from cleanbot_hardware.tool_model import normalize_tool
        return normalize_tool({name:field.value() for name,field in self.tool_fields.items()})

    def require_tool_applied(self):
        self.sync_tool()
        if self._tool_error:raise ValueError(self._tool_error)
        if self._tool_dirty:raise ValueError('工具实体尺寸尚未应用；请点击⑥工作空间页的“应用尺寸到当前轨迹”')

    def tool_edited(self):
        if self._loading:return
        self._tool_dirty=True;self._invalidate_tool_result()
        try:tool=td.tool_geometry(self.authoring.editor.doc)
        except ValueError:tool=None
        try:
            preview=self._tool_inputs()
            self.tool_note.setText('尺寸草稿尚未应用。')
        except ValueError as error:
            preview=None
            self.tool_note.setText('尺寸草稿无效：'+str(error))
        self._show_tool_outline(tool,preview=preview)

    def apply_tool(self):
        try:
            execution=self.authoring.host.trajectory_panel
            if execution.owns_controller:raise ValueError('⑧任务未结束，暂不能修改工具实体尺寸')
            doc=self.authoring.editor.doc;td.flange_parameters(doc)
            tool=self._tool_inputs()
            doc.checkpoint();doc.metadata['geometry_template'].setdefault('settings',{})['tool_geometry_mm']=tool
            self._tool_dirty=False;self.sync_tool();self._show_tool_outline(tool);self._invalidate_tool_result()
            self.authoring.editor.refresh();self.refresh()
            self.authoring.host.log('INFO','⑥ 已应用工具实体尺寸（mm）='+str(tool)+'；TCP/轨迹坐标未改写；请保存轨迹并重新逆解。')
        except Exception as error:self.authoring.error(error)

    def scene(self):
        if self._scene is None:
            from cleanbot_hardware import board_settings
            root=self.authoring.host.trajectory_panel.data_root
            values=board_settings.load(root/'operator_settings.json')
            path=root/'scene_model_settings.json'
            if path.exists():values['base_installation_pose_mm_deg']=json.loads(path.read_text(encoding='utf-8'))['base_installation_pose_mm_deg']
            self._scene=values;self._loading=True
            for w,v in zip(self.mount,values['base_installation_pose_mm_deg']):w.setValue(v)
            self._loading=False
        return list(self._scene['base_installation_pose_mm_deg'])

    def settings(self,*,allow_tool_draft=False):
        from cleanbot_hardware import board_settings
        if not allow_tool_draft:self.require_tool_applied()
        self.scene();values=dict(self._scene)
        doc=self.authoring.editor.doc;parameters=td.flange_parameters(doc);tcp=parameters['tcp_pose']
        values['tool_tcp_mm_deg']=[*(np.array(tcp[:3])*1000).tolist(),*np.rad2deg(tcp[3:]).tolist()]
        values['tool_geometry_mm']=parameters['tool_geometry_mm']
        values['base_installation_pose_mm_deg']=self.scene()
        # Speed is chosen on ⑧, not part of the offline IK identity.
        values.update(program_speed_percent=1,return_speed_percent=1,speed_limit_percent=100)
        d=np.asarray(parameters['T_capture_base_from_current_base'],float)
        values['measured_base_xyyaw_mm_deg']=[float(d[0,3]*1000),float(d[1,3]*1000),float(np.rad2deg(np.arctan2(d[1,0],d[0,0])))]
        if not self._tool_dirty:
            self.tool_note.setText('轨迹TCP（mm/°）='+str(values['tool_tcp_mm_deg'])+'；实体尺寸（mm）='+str(values['tool_geometry_mm']))
        return board_settings.validate(values)

    def model_changed(self):
        if self._loading or self._scene is None:return
        self._scene['base_installation_pose_mm_deg']=[w.value() for w in self.mount]
        self.authoring.ik_panel.invalidate_result()
        execution=getattr(self.authoring.host,'trajectory_panel',None)
        if execution and not execution.owns_controller:execution.service.invalidate();execution.window.update_buttons()
        self.refresh()

    def save_scene(self):
        try:
            from trajectory_editor.core import atomic_write
            root=self.authoring.host.trajectory_panel.data_root
            atomic_write(root/'scene_model_settings.json',json.dumps({'base_installation_pose_mm_deg':self.scene()},indent=2)+'\n')
            self.authoring.host.log('INFO','⑥ 已保存地面模型；未改变手眼/TCP/轨迹坐标/控制器，模型改变须重新逆解。')
        except Exception as error:self.authoring.error(error)

    def _load_model(self):
        from cleanbot_hardware.editor_program import model_hashes
        root=self.authoring.host.trajectory_panel.data_root;key=model_hashes(root)['physical_model.urdf']
        if key==self._model_key:return
        self.arm=Arm(root/'physical_model.urdf');self._model_key=key
        q=qmc.scale(qmc.Sobol(7,scramble=True,seed=20261028).random_base2(13),self.arm.limits[:,0],self.arm.limits[:,1])
        matrices=np.tile(np.eye(4),(len(q),1,1))
        for i,(origin,axis,active) in enumerate(self.arm.steps):
            matrices=matrices@origin
            if active:
                rotate=np.tile(np.eye(4),(len(q),1,1));rotate[:,:3,:3]=Rotation.from_rotvec(q[:,i,None]*axis).as_matrix();matrices=matrices@rotate
        self.samples=matrices

    def read_report(self,path=None):
        if isinstance(path,bool):path=None
        if not path:
            path,_=QtWidgets.QFileDialog.getOpenFileName(self,'查看既有IK报告（不授权、不运动）',self.authoring.reference.edit_output.text(),'JSON (*.json)')
        if not path:return
        try:
            from cleanbot_hardware.editor_program import digest
            from calib.ik_constraints import geometry_key
            path=Path(path);report=json.loads(path.read_text(encoding='utf-8'))
            if report.get('schema')!='cleanbot.authored_geometry_ik_audit.v2':raise ValueError('不是⑥IK报告')
            source=path.parent/'nominal_geometry.json'
            if digest(source)!=report['source_sha256']:raise ValueError('报告与同目录名义几何文件不匹配')
            if not any(len(s.xyz) for s in self.authoring.editor.doc.segments):self.authoring.import_path(source)
            if geometry_key(td.load_geometry_document(source))!=geometry_key(self.authoring.editor.doc):raise ValueError('报告不是当前编辑轨迹；请先在⑥导入同目录nominal_geometry.json')
            self.historical=report;self.candidate.setChecked(True);self.refresh()
        except Exception as error:self.authoring.error(error)

    def refresh(self):
        try:
            doc=self.authoring.editor.doc;ik=self.authoring.ik_panel
            self._refresh_ground(doc,ik)
            if not self.isVisible():return
            self._load_model();settings=self.settings(allow_tool_draft=True)
            from cleanbot_hardware.restriction_points import empty_config
            self.view.set_restriction_points(doc.metadata.get('restriction_config',empty_config())
                if doc.frame=='current_robot_base' else None)
            tcp=np.eye(4);p=settings['tool_tcp_mm_deg'];tcp[:3,3]=np.array(p[:3])/1000;tcp[:3,:3]=Rotation.from_euler('xyz',p[3:],degrees=True).as_matrix()
            is_tcp=self.role.currentData()=='tcp';matrices=self.samples@tcp if is_tcp else self.samples
            first=not len(self.view.points);self.view.set_cloud(matrices[:,:3,3],fit=False)
            fresh=not self._tool_dirty and ik.result is not None and ik._result_signature is not None and ik._result_signature==ik.signature()
            self.scene_group.setVisible(ik.check_scope.currentData() is True)
            from calib.ik_constraints import geometry_key
            report=ik.result if fresh else self.historical
            if report and report.get('constraints',{}).get('nominal_geometry_sha256')!=geometry_key(doc):report=None
            if report and (report.get('settings',{}).get('tool_geometry_mm')!=settings['tool_geometry_mm'] or
                    not np.allclose(report.get('settings',{}).get('tool_tcp_mm_deg',[]),settings['tool_tcp_mm_deg'])):report=None
            rows={(r['segment'],r['index']):r for r in report['rows']} if report else {}
            segments=[];bad=[];selected=(self.authoring.editor.active,self.authoring.editor.selected);selected_row=rows.get(selected)
            for sid,s in enumerate(doc.segments):
                positions=[];quats=[]
                for index,(xyz,quat) in enumerate(zip(s.xyz,s.quat)):
                    t=np.eye(4);t[:3,3]=xyz;t[:3,:3]=Rotation.from_quat(quat).as_matrix();r=rows.get((sid,index))
                    if self.candidate.isChecked() and r and r.get('selected_T_base_from_flange') is not None:t=np.array(r['selected_T_base_from_flange'])
                    if is_tcp:t=t@tcp
                    positions.append(t[:3,3]);quats.append(Rotation.from_matrix(t[:3,:3]).as_quat())
                    if r and not r.get('edge_checked'):bad.append(t[:3,3])
                segments.append(Segment(np.asarray(positions).reshape(-1,3),np.asarray(quats).reshape(-1,4),s.name))
            self.view.set_segments(segments,selected);self.view.bad=bad;self.view.chain=None
            attachment_pose=None
            if 0<=selected[0]<len(doc.segments) and 0<=selected[1]<len(doc.segments[selected[0]].xyz):
                segment=doc.segments[selected[0]];attachment_pose=np.eye(4)
                attachment_pose[:3,3]=segment.xyz[selected[1]]
                attachment_pose[:3,:3]=Rotation.from_quat(segment.quat[selected[1]]).as_matrix()
            if self.candidate.isChecked() and selected_row and selected_row.get('selected_T_base_from_flange') is not None:
                attachment_pose=np.asarray(selected_row['selected_T_base_from_flange'])
            self.view.set_flange_pose(attachment_pose)
            q=selected_row.get('joint_deg') if selected_row else (report.get('seed_joint_deg') if report else None)
            if q is not None:
                t=np.eye(4);chain=[t[:3,3].copy()]
                for i,(origin,axis,active) in enumerate(self.arm.steps):
                    t=t@origin
                    if active:
                        rot=np.eye(4);rot[:3,:3]=Rotation.from_rotvec(axis*np.deg2rad(q[i])).as_matrix();t=t@rot
                    chain.append(t[:3,3].copy())
                chain.append((t@tcp)[:3,3]);self.view.chain=np.array(chain)
                if self.candidate.isChecked() and selected_row and selected_row.get('joint_deg') is not None:
                    self.view.set_flange_pose(t)
            if first:self.view.fit_view()
            self.view.update()
            status=((('本次有效检查：' if fresh else '历史报告（仅查看，不用于执行）：')+f'IK {report["ik_points"]}/{report["points"]}；模型路径问题{len(report["failures"])}处，红叉标记；报告中 Base 在世界系的安装位姿='+str(report.get('settings',{}).get('base_installation_pose_mm_deg'))) if report else '尚无当前有效IK检查；历史结果不作为当前结论')
            selected_scope='仅解空间：地面/周围环境不参与，不作真机放行。' if ik.check_scope.currentData() is False else '模型路径模式：灰网格为world地面。'
            report_scope=('报告范围：地面未检查。' if report and report.get('check_scope',{}).get('ground_checked') is False else '')
            self.summary.setText('当前Base坐标系 · 8192组URDF关节采样的FK位置云（不是全姿态可达保证，未筛碰撞）\n'+selected_scope+report_scope+'\n'+status+'。彩线为轨迹，白线为种子/所选解连杆。')
            if selected_row:
                r=selected_row;n=np.array(r['nominal_T_base_from_flange']);c=r.get('selected_T_base_from_flange')
                offset=float(np.linalg.norm((np.array(c)@tcp)[:3,3]-(n@tcp)[:3,3])*1000) if c is not None else None
                text=(f'段{selected[0]+1} / 点{selected[1]+1} · IK={r.get("ik_ok")} · 端点={r.get("point_checked")} · 连线={r.get("edge_checked")}\n'
                    +'原因：'+r.get('reason','模型检查通过（非完整现场/动力学安全证明）')+'\n'
                    +'名义法兰XYZ mm='+str((n[:3,3]*1000).round(3).tolist())+'；名义TCP XYZ mm='+str(((n@tcp)[:3,3]*1000).round(3).tolist())+'\n'
                    +'所选解J1～J7 °='+str(r.get('joint_deg'))+'；候选TCP相对名义位移mm='+str(offset)+'\n'
                    +'容许目标偏差='+str(r.get('tolerance'))+'；候选偏差='+str(r.get('offset_xyz_mm_rpy_deg'))+'\n'
                    +'分支拒绝原因='+str(r.get('rejection_counts',{})))
            else:text='点击轨迹点查看IK/限位/碰撞/地面失败原因。\n'
            text+='\nURDF关节范围°='+str(np.rad2deg(self.arm.limits).round(3).tolist())+'\n法兰容差倾斜会改变长工具TCP；固定接触点请选IK的TCP基准。显示不修改轨迹。'
            self.details.setPlainText(text)
        except Exception as error:self.summary.setText('工作空间暂不可用：'+str(error))

    def _refresh_ground(self,doc,ik):
        lines=None
        if doc.frame=='current_robot_base' and ik.check_scope.currentData() is True:
            mount=self.scene()
            world_from_base=Rotation.from_euler('xyz',mount[3:],degrees=True)
            coordinates=np.linspace(-1,1,9)
            world_lines=[([v,-1,0],[v,1,0]) for v in coordinates]+[([-1,v,0],[1,v,0]) for v in coordinates]
            world=np.asarray(world_lines).reshape(-1,3)
            lines=world_from_base.inv().apply(world-np.asarray(mount[:3])/1000).reshape(-1,2,3)
        self.authoring.editor.view.set_ground_grid(lines)
        self.view.set_ground_grid(lines)

    def select_point(self,sid,index):
        self.authoring.editor.select_from_view(sid,index);self.refresh()

    def showEvent(self,event):
        super().showEvent(event);QtCore.QTimer.singleShot(0,self.refresh)
