"""⑥ offline path editing/saving, connected to ④/⑤ and routed safely to ⑧."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from PyQt5 import QtCore, QtWidgets
import config
from calib import reference_registration as reference
from calib import trajectory_document as td
from trajectory_editor.core import (Document, Segment, default_quaternions, frames_from_z,
    resample, rpy_degrees, smooth_orientations)
from trajectory_editor.pose_display import canonical_segment, display_segment, tool_matrix
from trajectory_editor.gui import TrajectoryEditor
from ui.widgets.section import ScrollPage


class FlangeEditor(TrajectoryEditor):
    document_refreshed=QtCore.pyqtSignal()
    restriction_point_picked=QtCore.pyqtSignal(object)

    def __init__(self,*args,**kwargs):
        # Set before TrajectoryEditor.__init__ invokes the overridden refresh.
        self.pose_display_role='flange'
        self._restriction_pick=False;self._mode_before_restriction=None
        self._failed_pose_focus=None
        self.failed_pose_edit=None
        super().__init__(*args,**kwargs)
        self.pose_role_note=QtWidgets.QLabel(self)
        self.pose_role_note.setWordWrap(True)
        self.layout().insertWidget(2,self.pose_role_note)
        self.transition_btn=QtWidgets.QPushButton('在当前段后添加衔接点',self)
        self.transition_btn.setToolTip('选一个参考位姿，复制到紧接当前段的新段，再编辑新点的XYZ和姿态。')
        self.transition_btn.clicked.connect(lambda:self.run(self.add_transition_point))
        segment_layout=self.segment_combo.parentWidget().layout()
        section_order=QtWidgets.QHBoxLayout()
        self.segment_up=self._button('整段上移',lambda:self.move_segment(-1),section_order)
        self.segment_down=self._button('整段下移',lambda:self.move_segment(1),section_order)
        segment_layout.insertLayout(2,section_order)
        segment_layout.insertWidget(3,self.transition_btn)
        self._update_segment_order_buttons()
        self._update_role_labels()

    def set_restriction_pick(self,enabled):
        """One-shot raw Base-cloud pick, never a trajectory/TCP point addition."""
        enabled=bool(enabled)
        if enabled==self._restriction_pick:return
        if enabled:self.clear_failed_pose_focus()
        self._restriction_pick=enabled
        if enabled:
            self._mode_before_restriction=self.mode.currentData()
            self.mode.setCurrentIndex(self.mode.findData('add'))
            self.message('限制点拾取：左击当前Base点云；只设置限制点，不新增轨迹点。')
        else:
            previous=self._mode_before_restriction or 'orbit'
            self._mode_before_restriction=None
            self.mode.setCurrentIndex(max(0,self.mode.findData(previous)))

    def focus_failed_pose(self,sid,index,*,mode='rotate'):
        """Select one failed point for viewport position or attitude editing."""
        if mode not in ('translate','rotate'):
            raise ValueError('失败点拖动方式必须为点位或姿态')
        if (type(sid) is not int or type(index) is not int or not 0<=sid<len(self.doc.segments)
                or not 0<=index<len(self.doc.segments[sid].xyz)):
            raise ValueError('失败点已不在当前轨迹中')
        self.set_restriction_pick(False)
        focus=(self.doc,self.doc.frame,sid,index)
        self._failed_pose_focus=focus
        try:self.select_from_view(sid,index)
        except Exception:
            if self._failed_pose_focus is focus:self.clear_failed_pose_focus()
            raise
        if self._failed_pose_focus is not focus:return
        self.mode.setCurrentIndex(self.mode.findData(mode))
        self.table.scrollToItem(self.table.item(index,0))
        self.view.setFocus()

    def clear_failed_pose_focus(self):
        if self._failed_pose_focus is None:return
        self._failed_pose_focus=None
        if self.mode.currentData() in ('translate','rotate','move'):
            self.mode.setCurrentIndex(self.mode.findData('orbit'))

    def _focused_point(self):
        focus=self._failed_pose_focus
        if focus is not None and focus[0] is self.doc and focus[1]==self.doc.frame:
            return focus[2:]
        return None

    def select_from_view(self,sid,index):
        focus=self._focused_point()
        if self.sender() is self.view and focus is not None and (sid,index)!=focus:
            self.message(f'当前只拖动第 {focus[0]+1} 段第 {focus[1]+1} 点。')
            return
        super().select_from_view(sid,index)

    def _require_focused_point(self,sid,index):
        focus=self._focused_point()
        if focus is not None and (sid,index)!=focus:
            raise ValueError(f'当前只允许拖动第 {focus[0]+1} 段第 {focus[1]+1} 点')

    def _refresh_viewport_edit(self,sid,index,mode):
        if (sid,index)!=self._focused_point():
            self.refresh()
            return
        # document_refreshed is synchronous. Expose provenance only for this
        # single point mutation, so unrelated snapshots cannot reuse it.
        previous=self.failed_pose_edit
        self.failed_pose_edit=dict(document=self.doc,segment=sid,index=index,mode=mode,role=self.pose_display_role)
        try:self.refresh()
        finally:self.failed_pose_edit=previous

    def set_pose_display_role(self,role):
        """Change view/edit role, not the canonical geometry or its saved poses.

        Public entry point used by ⑥'s XYZ tolerance-reference selector. TCP edits
        are always converted back with F = T_base_TCP @ inverse(T_flange_TCP).
        """
        if role not in ('tcp','flange'):raise ValueError('显示角色必须为 tcp 或 flange')
        if role=='tcp' and any(len(s.xyz) for s in self.doc.segments):tool_matrix(self.doc)
        if role==self.pose_display_role:return
        self.pose_display_role=role
        self.refresh()

    def _update_role_labels(self):
        tcp=self.pose_display_role=='tcp';name='刷头TCP' if tcp else '法兰'
        frame_name={'current_robot_base':'当前 Base','capture_robot_base':'采图 Base'}.get(self.doc.frame,self.doc.frame)
        self.view.coordinate_frame_name=frame_name
        self.table.setHorizontalHeaderLabels(['#',name+' X mm','Y mm','Z mm','RX °','RY °','RZ °',name+' Z'])
        self.btn_apply_pose.setText('更新当前'+name+'点 XYZ + 姿态')
        self.btn_apply_rotation.setText('将 RX/RY/RZ 赋给选中'+name+'点')
        for group in self.findChildren(QtWidgets.QGroupBox):
            if group.title().startswith('②'):group.setTitle('② '+name+'点位 / 姿态（'+frame_name+'）')
        if hasattr(self,'pose_role_note'):
            self.pose_role_note.setText(('当前三维曲线、点表、XYZ/姿态输入及姿态轴：'+name+'。'
                '切换仅改变显示/编辑基准，原法兰轨迹不变；保存/逆解仍只使用零工具法兰。'
                + (' TCP编辑后按工程内法兰→TCP矩阵反算，不重复补偿。' if tcp else '')))

    def _display_segments(self):
        return [display_segment(self.doc,s,self.pose_display_role) for s in self.doc.segments]

    def _display_segment(self,sid=None):
        return display_segment(self.doc,self.doc.segments[self.active if sid is None else sid],self.pose_display_role)

    def _canonical(self,segment):
        return canonical_segment(self.doc,segment,self.pose_display_role)

    def apply_to_parent(self):
        self.message('编辑已保留在⑥。请使用上方“保存法兰JSON/CSV”或“保存并送⑧预检”；不会自动执行。')

    def refresh(self):
        # Failed role projection/import must not leave every later edit ignored.
        # The inner refresh deliberately drops _updating before selection slots;
        # this outer guard also covers failures before the table's own finally.
        previous=getattr(self,'_updating',False)
        try:return self._refresh_display()
        finally:self._updating=previous

    def _refresh_display(self):
        # Never temporarily replace self.doc with a TCP document: downstream
        # synchronous document_refreshed subscribers must only see flange poses.
        self._updating=True
        if self._failed_pose_focus is not None and self._focused_point() is None:
            self.clear_failed_pose_focus()
        if not self.doc.segments:self.doc.segments=[Segment()]
        self.active=max(0,min(self.active,len(self.doc.segments)-1))
        self.segment_combo.clear()
        for i,s in enumerate(self.doc.segments):self.segment_combo.addItem(f'{i+1}. {s.name}（{len(s.xyz)} 点）')
        self.segment_combo.setCurrentIndex(self.active);self.frame.setText(self.doc.frame)
        if hasattr(self,'segment_up'):self._update_segment_order_buttons()
        segments=self._display_segments();segment=segments[self.active]
        self.selected=min(self.selected,len(segment.xyz)-1)
        signals=self.table.blockSignals(True);updates=self.table.updatesEnabled();self.table.setUpdatesEnabled(False)
        try:
            self.table.setRowCount(len(segment.xyz))
            angles=rpy_degrees(segment.quat) if len(segment.xyz) else []
            matrices=Rotation.from_quat(segment.quat).as_matrix() if len(segment.xyz) else []
            for i,(p,angle) in enumerate(zip(segment.xyz,angles)):
                values=[str(i+1),*[f'{x:.3f}' for x in p*1000],*[f'{x:.3f}' for x in angle],
                        ','.join(f'{v:+.2f}' for v in matrices[i,:,2])]
                for col,value in enumerate(values):
                    item=QtWidgets.QTableWidgetItem(value)
                    if col in (0,7):item.setFlags(item.flags() & ~QtCore.Qt.ItemIsEditable)
                    self.table.setItem(i,col,item)
            if self.selected>=0:
                select=QtCore.QItemSelectionModel.ClearAndSelect | QtCore.QItemSelectionModel.Rows
                self.table.setCurrentCell(self.selected,0,select)
            else:
                self.table.clearSelection();self.table.setCurrentCell(-1,-1)
        finally:
            self.table.setUpdatesEnabled(updates);self.table.blockSignals(signals);self._updating=False
        self._update_role_labels();self._sync_selected_pose(segments)
        self.cloud_label.setText(f'点云：{self.doc.cloud_path or "内存/尚未加载"} · {len(self.view.points):,} 点 · '
            +(f'{len(self.view.faces):,} 三角面 · ' if self.view.faces is not None else '')
            +f'导入单位 {self.doc.cloud_unit} · 轨迹系 {self.doc.frame}'
            +(' · 工程有未保存修改' if self.doc.dirty else ''))
        self.document_refreshed.emit()

    def selection_changed(self):
        if self._updating:return
        self._sync_selected_pose(self._display_segments())
        self.document_refreshed.emit()

    def _sync_selected_pose(self,segments):
        rows=sorted({idx.row() for idx in self.table.selectionModel().selectedRows()})
        self.selected=(self.table.currentRow() if self.table.currentRow() in rows else rows[0]) if rows else -1
        segment=segments[self.active]
        selected=0<=self.selected<len(segment.xyz)
        values=[*(segment.xyz[self.selected]*1000),*rpy_degrees(segment.quat[self.selected])] if selected else [None]*6
        for spin,value in zip(self.pose_spins,values):
            old=spin.blockSignals(True)
            try:
                spin.setSpecialValueText('' if selected else '未选点')
                spin.setValue(value if selected else spin.minimum())
                spin.setEnabled(selected)
            finally:spin.blockSignals(old)
        self.btn_apply_pose.setEnabled(selected);self.btn_apply_rotation.setEnabled(selected)
        self.view.set_segments(segments,(self.active,self.selected))
        flange=display_to_flange=None
        if selected:
            canonical=self.doc.segments[self.active]
            flange=np.eye(4)
            flange[:3,3]=canonical.xyz[self.selected]
            flange[:3,:3]=Rotation.from_quat(canonical.quat[self.selected]).as_matrix()
            display_to_flange=(np.linalg.inv(tool_matrix(self.doc)) if self.pose_display_role=='tcp' else np.eye(4))
        self.view.set_flange_pose(flange,display_to_flange=display_to_flange)

    def _store_display_point(self,sid,index,point,quat):
        # Conversion/validation occurs before checkpoint or mutation.
        converted=self._canonical(Segment(np.asarray(point).reshape(1,3),np.asarray(quat).reshape(1,4)))
        self.doc.checkpoint();seg=self.doc.segments[sid]
        seg.xyz[index]=converted.xyz[0];seg.quat[index]=converted.quat[0]
        self.active,self.selected=sid,index

    def cell_changed(self,row,col):
        if self._updating or col not in range(1,7):return
        def commit():
            values=np.asarray([float(self.table.item(row,c).text()) for c in range(1,7)])
            if not np.isfinite(values).all():raise ValueError('必须输入有限数字')
            self._store_display_point(self.active,row,values[:3]/1000,
                Rotation.from_euler('xyz',values[3:],degrees=True).as_quat())
        self.run(commit);self.refresh()

    def apply_pose(self):
        if self.selected<0:return
        values=np.asarray([s.value() for s in self.pose_spins])
        self._store_display_point(self.active,self.selected,values[:3]/1000,
            Rotation.from_euler('xyz',values[3:],degrees=True).as_quat())
        self.refresh()

    def apply_rotation(self):
        rows=[idx.row() for idx in self.table.selectionModel().selectedRows()]
        if not rows:return
        displayed=self._display_segment()
        displayed.quat[rows]=Rotation.from_euler('xyz',[s.value() for s in self.pose_spins[3:]],degrees=True).as_quat()
        converted=self._canonical(displayed)
        self.doc.checkpoint();self.doc.segments[self.active]=converted;self.refresh()

    def add_point(self,p):
        if self._restriction_pick:
            point=np.asarray(p,dtype=float)
            if point.shape!=(3,) or not np.isfinite(point).all():raise ValueError('限制点必须是当前Base下的有限XYZ')
            self.set_restriction_pick(False)
            self.restriction_point_picked.emit(point.copy())
            return
        displayed=self._display_segment()
        quat=displayed.quat[-1] if len(displayed.xyz) else default_quaternions(1)[0]
        converted=self._canonical(Segment(np.asarray(p).reshape(1,3),quat.reshape(1,4)))
        self.doc.checkpoint();seg=self.doc.segments[self.active]
        seg.xyz=np.vstack([seg.xyz,converted.xyz]);seg.quat=np.vstack([seg.quat,converted.quat])
        self.selected=len(seg.xyz)-1;self.refresh()

    def insert_point(self):
        displayed=self._display_segment();i=self.selected
        if i<0 or i>=len(displayed.xyz)-1:raise ValueError('请选择非末尾点；将向下一点之间插入中点')
        point=(displayed.xyz[i]+displayed.xyz[i+1])/2
        quat=Slerp([0,1],Rotation.from_quat(displayed.quat[i:i+2]))([.5]).as_quat()[0]
        converted=self._canonical(Segment(point.reshape(1,3),quat.reshape(1,4)))
        seg=self.doc.segments[self.active];self.doc.checkpoint()
        self.doc.segments[self.active]=Segment(np.insert(seg.xyz,i+1,converted.xyz[0],axis=0),
            np.insert(seg.quat,i+1,converted.quat[0],axis=0),seg.name)
        self.selected=i+1;self.refresh()

    def add_transition_point(self):
        from calib.ik_constraints import spec_for
        if self.doc.frame!='current_robot_base' or self.selected<0:
            raise ValueError('请先选择当前Base轨迹中的参考点')
        self._require_focused_point(self.active,self.selected)
        source=self.doc.segments[self.active]
        insert_at=self.active+1
        spec,_=spec_for(self.doc)
        segment=Segment(source.xyz[self.selected:self.selected+1].copy(),
                        source.quat[self.selected:self.selected+1].copy(),'衔接段')
        self.doc.checkpoint()
        self.doc.segments.insert(insert_at,segment)
        self._remap_segment_constraints(spec,lambda sid,index,_edge:(sid+(sid>=insert_at),index))
        self.active,self.selected=insert_at,0
        self.refresh()
        self.message('衔接点已复制到新段。请调整位置和姿态，重新逆解后在⑧指定为无力控衔接段。')

    def _update_segment_order_buttons(self):
        self.segment_up.setEnabled(self.active>0)
        self.segment_down.setEnabled(self.active+1<len(self.doc.segments))

    def _remap_segment_constraints(self,spec,remap):
        from calib.ik_constraints import geometry_key
        for field in ('points','max_segment_step_deg_by_point'):
            if field not in spec:continue
            mapped={}
            for key,value in spec[field].items():
                sid,index=map(int,key.split(':'))
                sid,index=remap(sid,index,field=='max_segment_step_deg_by_point')
                mapped[f'{sid}:{index}']=value
            spec[field]=mapped
        spec.update(nominal_geometry_sha256=geometry_key(self.doc),
                    point_counts=[len(s.xyz) for s in self.doc.segments])
        self.doc.metadata['ik_constraints']=spec

    def move_segment(self,direction):
        from calib.ik_constraints import spec_for
        source=self.active
        target=source+direction
        if not 0<=target<len(self.doc.segments):return
        spec,_=spec_for(self.doc)
        self.doc.checkpoint()
        segments=self.doc.segments
        segments[source],segments[target]=segments[target],segments[source]
        segment_map={source:target,target:source}
        self._remap_segment_constraints(spec,lambda sid,index,_edge:(segment_map.get(sid,sid),index))
        self.active=target
        self.refresh()
        self.message('段顺序已更新。按此顺序重新逆解并送⑧。')

    def reverse_segment(self):
        from calib.ik_constraints import spec_for
        sid=self.active
        segment=self.doc.segments[sid]
        count=len(segment.xyz)
        if count<2:return
        spec,_=spec_for(self.doc)
        self.doc.checkpoint()
        radius=None if segment.radius_m is None else segment.radius_m[::-1].copy()
        self.doc.segments[sid]=Segment(segment.xyz[::-1].copy(),segment.quat[::-1].copy(),segment.name,radius)
        self._remap_segment_constraints(spec,lambda s,i,edge:(s,count-i if edge else count-1-i) if s==sid else (s,i))
        if self.selected>=0:self.selected=count-1-self.selected
        self.refresh()
        self.message('当前段首尾已互换。按反转后的点序重新逆解并送⑧。')

    def move_point(self,sid,i,p):
        self._require_focused_point(sid,i)
        point=np.asarray(p,dtype=float)
        if point.shape!=(3,) or not np.isfinite(point).all():raise ValueError('轨迹点位置必须是有限的 XYZ')
        segment=self.doc.segments[sid]
        current=segment.xyz[i]
        if self.pose_display_role=='tcp':
            # Pure translation is the same displacement in Base for TCP and flange.
            # Preserve the original canonical quaternion exactly.
            current=current+Rotation.from_quat(segment.quat[i]).apply(tool_matrix(self.doc)[:3,3])
        delta=point-current
        if np.linalg.norm(delta)<1e-9:return
        self.doc.checkpoint()
        segment.xyz[i]+=delta
        self.active,self.selected=sid,i
        self._refresh_viewport_edit(sid,i,'translate')
        self.message(f'已移动第 {sid+1} 段第 {i+1} 点 {np.linalg.norm(delta)*1000:.2f} mm。需重新逆解后再送⑧。')

    def rotate_point(self,sid,i,q):
        self._require_focused_point(sid,i)
        displayed=self._display_segment(sid)
        self._store_display_point(sid,i,displayed.xyz[i],q)
        self._refresh_viewport_edit(sid,i,'rotate')

    def process_curve(self,smooth):
        result,report=resample(self._display_segment(),self.step.value()/1000,
            self.strength.value() if smooth else 0,self.surface() if self.snap.isChecked() else None,
            self.max_snap.value()/1000)
        if report['max_path_deviation_mm']>self.max_deviation.value():
            raise ValueError(f'圆滑偏移 {report["max_path_deviation_mm"]:.2f} mm 超过上限；原轨迹保留')
        converted=self._canonical(result);self.doc.checkpoint()
        self.doc.segments[self.active]=converted;self.selected=-1;self.refresh()
        self.message(f'{report["points_before"]} → {report["points_after"]} 点；'
            f'按当前{"刷头TCP" if self.pose_display_role=="tcp" else "法兰"}曲线操作；'
            f'最大路径偏移 {report["max_path_deviation_mm"]:.2f} mm；'
            f'最大贴面位移 {report["max_projection_mm"]:.2f} mm。尚未做 IK/碰撞检查。')

    def generate_orientation(self):
        displayed=self._display_segment()
        if not len(displayed.xyz):return
        mode=self.orientation.currentIndex()
        if mode<2:normals=np.tile([0.,0.,-1 if mode==0 else 1],(len(displayed.xyz),1))
        else:
            _,normals=self.surface().project(displayed.xyz,self.max_snap.value()/1000)
            for i,n in enumerate(normals):
                if (i==0 and n[2]<0) or (i>0 and np.dot(n,normals[i-1])<0):normals[i]*=-1
            if mode==3:normals*=-1
        displayed.quat=frames_from_z(displayed.xyz,normals);converted=self._canonical(displayed)
        self.doc.checkpoint();self.doc.segments[self.active]=converted;self.refresh()
        self.message('已生成当前'+('刷头TCP' if self.pose_display_role=='tcp' else '法兰')+'姿态；点位保持在当前显示角色，需重新IK/路径检查。')

    def smooth_rotation(self):
        converted=self._canonical(smooth_orientations(self._display_segment()))
        self.doc.checkpoint();self.doc.segments[self.active]=converted;self.refresh()
        self.message('已按当前'+('刷头TCP' if self.pose_display_role=='tcp' else '法兰')+'角色平滑姿态，保持该角色XYZ；需重新IK/路径检查。')


class AuthoringPanel(QtWidgets.QWidget):
    def __init__(self,host,reference_panel):
        super().__init__(host)
        self.host=host;self.reference=reference_panel;self.last_saved=None;self.stale=False
        self._generation=None
        layout=QtWidgets.QVBoxLayout(self)
        banner=QtWidgets.QLabel('⑥ 轨迹编辑 / 逆解：位置/姿态、圆滑、点级容差、分段与保存；本页不运动。')
        banner.setWordWrap(True);layout.addWidget(banner)
        row=QtWidgets.QHBoxLayout()
        self.open_btn=QtWidgets.QPushButton('导入轨迹…')
        self.save_btn=QtWidgets.QPushButton('保存轨迹…')
        self.send_btn=QtWidgets.QPushButton('送到⑧')
        self.send_btn.setToolTip('将当前关节解送⑧。仅完成逐点逆解时，可以先送⑧预览，再从⑧检查路径。')
        for w in (self.open_btn,self.save_btn,self.send_btn):row.addWidget(w)
        self.draw_btn=QtWidgets.QPushButton('在原始数采表面绘制')
        self.rebase_btn=QtWidgets.QPushButton('按当前⑤配准更新轨迹坐标')
        self.rebase_btn.setToolTip('保持数采云上的TCP位置/姿态及编辑结果，用当前配准替换旧配准；需重新逆解。')
        self.rebase_btn.clicked.connect(self.rebase_registration)
        self.generate_btn=QtWidgets.QPushButton('生成法兰轨迹')
        self.trace_btn=QtWidgets.QPushButton('坐标转换详情')
        self.ik_toggle=QtWidgets.QPushButton('逆解 / 点级容差');self.ik_toggle.setCheckable(True)
        self.settings_btn=QtWidgets.QPushButton('展开生成参数')
        self.settings_btn.setCheckable(True)
        self.workspace_btn=QtWidgets.QPushButton('工作空间 / 失败点');self.workspace_btn.setCheckable(True)
        for w in (self.draw_btn,self.generate_btn,self.trace_btn,self.ik_toggle,self.settings_btn,self.workspace_btn):row.addWidget(w)
        layout.addLayout(row)
        self.note=QtWidgets.QLabel('先在⑤配准，或导入已生成的法兰几何文件。');self.note.setWordWrap(True);layout.addWidget(self.note)
        self.pages=QtWidgets.QTabWidget();self.pages.tabBar().hide()
        self.workspace=QtWidgets.QSplitter(QtCore.Qt.Horizontal);self.workspace.addWidget(self.pages);layout.addWidget(self.workspace,1)
        parameters=QtWidgets.QWidget();columns=QtWidgets.QHBoxLayout(parameters)
        left=QtWidgets.QWidget();left.setMaximumWidth(470);box=QtWidgets.QVBoxLayout(left)
        r=reference_panel
        # Reparent the existing controls, keeping their signals and saved preferences intact.
        for card in (r._tcp_card,r._base_card,r._trajectory_card):box.addWidget(card)
        oldrow=r.edit_poly.parentWidget()
        oldlabel=r._files.form.labelForField(oldrow)
        if oldlabel is not None:oldlabel.hide()
        oldrow.hide()
        polyrow=QtWidgets.QWidget();polybox=QtWidgets.QHBoxLayout(polyrow)
        polybox.addWidget(QtWidgets.QLabel('数采轨迹'));polybox.addWidget(r.edit_poly)
        box.insertWidget(0,polyrow)
        self.import_poly_btn=QtWidgets.QPushButton('读取上方轨迹（POLY / TCP JSON）')
        box.insertWidget(1,self.import_poly_btn)
        box.addStretch(1);columns.addWidget(ScrollPage(left),1)
        helpbox=QtWidgets.QVBoxLayout();columns.addLayout(helpbox,1)
        self.edit_ref_btn=QtWidgets.QPushButton('在原始数采表面绘制 / 圆滑 / 编辑TCP姿态')
        self.edit_ref_btn.clicked.connect(r._open_surface_editor);helpbox.addWidget(self.edit_ref_btn)
        self.load_4_btn=QtWidgets.QPushButton('将④最新拼接云填入⑤（随后加载/配准）')
        self.load_4_btn.clicked.connect(lambda:self.editor.run(self.use_latest_stitch));helpbox.addWidget(self.load_4_btn)
        explanation=QtWidgets.QLabel('参数仅影响轨迹生成。TCP默认+Z373mm；未实际移动底盘时关闭位移补偿。'
            '\n含逐点姿态时，可在轨迹姿态中沿用原始 TCP Z，或保留完整姿态。'
            '\n已导入的法兰文件不会重复减去TCP；参数改变后请重新生成。')
        explanation.setWordWrap(True);helpbox.addWidget(explanation);helpbox.addStretch()
        self.pages.addTab(parameters,'A. 数采轨迹 / TCP / 实际Base补偿')
        self.editor=FlangeEditor(self,document=Document(frame='current_robot_base',pose_role='zero_tool_flange'),embedded=True)
        self.editor.setWindowFlags(QtCore.Qt.Widget)
        self.pages.addTab(self.editor,'B. 法兰轨迹三维编辑 / 圆滑 / 保存')
        self.display_role=QtWidgets.QComboBox()
        self.display_role.addItem('显示/编辑：刷头TCP（接触轨迹）','tcp')
        self.display_role.addItem('显示/编辑：法兰原点','flange')
        role_row=QtWidgets.QHBoxLayout();role_row.addWidget(self.display_role)
        self.original_pose_btn=QtWidgets.QPushButton('查看导入原姿态')
        self.original_pose_btn.setEnabled(False)
        self.original_pose_btn.clicked.connect(self._show_original_pose_page)
        role_row.addWidget(self.rebase_btn);role_row.addWidget(self.original_pose_btn)
        role_row.addStretch(1);layout.insertLayout(3,role_row)
        self.display_role.currentIndexChanged.connect(self._display_role_changed)
        self.editor.document_refreshed.connect(self._sync_display_role)
        from ui.panels.trajectory_ik_panel import TrajectoryIKPanel
        self.ik_panel=TrajectoryIKPanel(self);self.workspace.addWidget(self.ik_panel)
        self.workspace.setStretchFactor(0,3);self.workspace.setStretchFactor(1,2)
        self.ik_panel.hide();self.ik_toggle.toggled.connect(self._toggle_ik)
        self.editor.document_refreshed.connect(self.ik_panel.sync_document)
        from ui.panels.trajectory_workspace import TrajectoryWorkspace
        self.workspace_panel=TrajectoryWorkspace(self);self.pages.addTab(self.workspace_panel,'C. 工作空间与轨迹')
        from ui.widgets.cloud_view import CloudView
        self.reference_preview=CloudView(self)
        self.preview_page=QtWidgets.QWidget(self)
        preview_layout=QtWidgets.QVBoxLayout(self.preview_page)
        preview_layout.setContentsMargins(0,0,0,0)
        controls=QtWidgets.QHBoxLayout()
        self.source_segment=QtWidgets.QComboBox(self.preview_page)
        self.source_segment.setMaximumWidth(350)
        self.source_point=QtWidgets.QSpinBox(self.preview_page)
        self.source_pose=QtWidgets.QLabel(self.preview_page)
        self.source_pose.setWordWrap(True)
        for label,widget in (('原段',self.source_segment),('原点',self.source_point)):
            controls.addWidget(QtWidgets.QLabel(label))
            controls.addWidget(widget)
        controls.addStretch(1)
        preview_layout.addLayout(controls)
        preview_layout.addWidget(self.source_pose)
        preview_layout.addWidget(self.reference_preview,1)
        self._source_frames=[]
        self.source_segment.currentIndexChanged.connect(self._source_segment_changed)
        self.source_point.valueChanged.connect(self._show_original_tcp_pose)
        self.pages.addTab(self.preview_page,'D. 配套参考云 / 原始TCP轨迹')
        self.editor.document_refreshed.connect(self.workspace_panel.refresh)
        self.workspace_btn.toggled.connect(lambda checked:self.pages.setCurrentIndex(2 if checked else 1))
        self.editor.banner.hide()
        for i in range(self.editor.file_toolbar.count()):
            widget=self.editor.file_toolbar.itemAt(i).widget()
            if widget is not None:widget.hide()
        for group in self.editor.findChildren(QtWidgets.QGroupBox):
            if group.title().startswith('④'):group.hide()
        self.draw_btn.clicked.connect(r._open_surface_editor)
        self.generate_btn.clicked.connect(r.btn_generate.click)
        self.trace_btn.clicked.connect(self.show_coordinate_trace)
        self.settings_btn.toggled.connect(lambda checked:self.pages.setCurrentIndex(0 if checked else 1))
        self.pages.currentChanged.connect(self._page_changed)
        self.pages.setCurrentIndex(1)
        self.convert_base_btn=QtWidgets.QPushButton('将导入的“采图Base”法兰按A页实际位移转换到当前Base（仅一次）')
        layout.insertWidget(3,self.convert_base_btn)
        self.convert_base_btn.clicked.connect(self.convert_capture)
        self.convert_base_btn.hide()
        self.open_btn.clicked.connect(self.choose)
        self.save_btn.clicked.connect(lambda:self.save_geometry(True))
        self.send_btn.clicked.connect(self.send)
        self.import_poly_btn.clicked.connect(self.import_poly)
        r.trajectory_parameters_changed.connect(self.invalidate)

    def _toggle_ik(self,visible):
        self.ik_panel.setVisible(visible)
        if visible:
            self.ik_panel.sync_document()
            self.workspace.setSizes([max(820,self.workspace.width()-450),450])
            self.ik_panel.scroll.verticalScrollBar().setValue(0)

    def _page_changed(self,index):
        old=self.settings_btn.blockSignals(True)
        self.settings_btn.setChecked(index==0)
        self.settings_btn.setText('收起生成参数' if index==0 else '展开生成参数')
        self.settings_btn.blockSignals(old)
        if hasattr(self,'workspace_btn'):
            old=self.workspace_btn.blockSignals(True);self.workspace_btn.setChecked(index==2);self.workspace_btn.blockSignals(old)
        if index==2:self.workspace_panel.refresh()

    def ik_settings(self):
        """Single geometry/model source on ⑥; independent of execution-page speed/settings."""
        return self.workspace_panel.settings()

    def use_latest_stitch(self):
        path=reference.discover_latest_merged()
        if path is None:raise ValueError('④尚无落盘的整批merged.npz；请先在④拼接并保存')
        self.reference.edit_source.setText(str(path));self.host.tabs.setCurrentIndex(4)
        self.note.setText('已填入④最新拼接云。请在⑤加载并配准，新的采图会关闭旧底盘补偿。')

    def invalidate(self):
        self.stale=True
        if hasattr(self,'ik_panel'):self.ik_panel.invalidate_result()
        self.note.setText('配准/生成参数已变化，旧法兰预览不能直接送审；请重新生成。')
        execution=getattr(self.host,'trajectory_panel',None)
        if execution is not None and not execution.owns_controller:
            execution.service.invalidate();execution.window.confirm.setChecked(False)
            execution.window.identity_confirm.setChecked(False);execution.window.update_buttons()

    def set_loaded(self,data):
        self.invalidate()
        if data.get('trajectory') is not None:
            self._preview_reference_path(data)

    def _preview_reference_path(self,data):
        target=data['reference'];paths=data['trajectory']['segments']
        self._set_reference_preview_cloud(target)
        self.reference_preview.set_paths(paths)
        count=sum(len(p) for p in paths)
        trajectory=data['trajectory'];rotations=trajectory.get('quaternions')
        self._source_frames=[]
        if rotations is not None:
            for points,quats in zip(paths,rotations):
                frames=np.repeat(np.eye(4)[None],len(points),axis=0)
                frames[:,:3,3]=points
                if len(points):frames[:,:3,:3]=Rotation.from_quat(quats).as_matrix()
                self._source_frames.append(frames)
        names=trajectory.get('segment_names') or [f'段{i+1}' for i in range(len(paths))]
        old=self.source_segment.blockSignals(True)
        self.source_segment.clear()
        for i,(name,points) in enumerate(zip(names,paths),1):
            self.source_segment.addItem(f'{i}. {name}（{len(points)}点）')
        self.source_segment.blockSignals(old)
        self.original_pose_btn.setEnabled(bool(paths))
        self._source_segment_changed()
        self.pages.setCurrentWidget(self.preview_page)
        pose_hint=('已默认选“保留完整 TCP 姿态”；上方可按段/点核对原始 XYZ 和姿态。'
                   if rotations is not None else '本文件只有XYZ，无法沿用原始Z方向。')
        self.note.setText(f'已导入{count}点/{len(paths)}段，原始TCP轨迹与配套云同坐标：{target["path"]}。'
            '原始XYZ未改变；'+pose_hint+' ⑤配准完成后点击“生成法兰轨迹”。')

    def _show_original_pose_page(self):
        if self.original_pose_btn.isEnabled():self.pages.setCurrentWidget(self.preview_page)

    def _source_segment_changed(self,*_):
        index=self.source_segment.currentIndex()
        size=len(self._source_frames[index]) if 0<=index<len(self._source_frames) else 0
        old=self.source_point.blockSignals(True)
        self.source_point.setRange(1,max(1,size));self.source_point.setValue(1)
        self.source_point.setEnabled(size>0)
        self.source_point.blockSignals(old)
        self._show_original_tcp_pose()

    def _show_original_tcp_pose(self,*_):
        sid=self.source_segment.currentIndex();index=self.source_point.value()-1
        if not (0<=sid<len(self._source_frames) and 0<=index<len(self._source_frames[sid])):
            self.reference_preview.set_frames(None)
            self.source_pose.setText('原始参考云坐标 · 只有 XYZ')
            return
        pose=self._source_frames[sid][index]
        self.reference_preview.set_frames([pose])
        xyz=', '.join(f'{v:.3f}' for v in pose[:3,3]*1000)
        rpy=', '.join(f'{v:.3f}' for v in rpy_degrees(Rotation.from_matrix(pose[:3,:3]).as_quat()))
        z=', '.join(f'{v:+.3f}' for v in pose[:3,2])
        self.source_pose.setText(f'参考云坐标 · 原始刷头 TCP  XYZ: [{xyz}] mm  '
            f'RX/RY/RZ: [{rpy}]°  +Z: [{z}]')

    def set_registration(self,result):
        self.invalidate()
        data=self.host._reference_data
        if data and data.get('trajectory') is not None:
            self._set_reference_preview_cloud(data['reference'],result)

    def _set_reference_preview_cloud(self,target,registration=None):
        points,rgb=reference.registration_reference_view(target,registration)
        note=('配准用采样基准' if points is not target['xyz'] else '原始配套参考云')
        self.reference_preview.set_cloud(points,rgb,fit=True,note=note,frame='reference')

    def _sync_display_role(self):
        old=self.display_role.blockSignals(True)
        self.display_role.setCurrentIndex(self.display_role.findData(self.editor.pose_display_role))
        self.display_role.blockSignals(old)

    def _display_role_changed(self):
        try:self.editor.set_pose_display_role(self.display_role.currentData())
        except Exception as error:self._sync_display_role();self.error(error)

    def rebase_registration(self):
        try:
            registration=self.host._reference_registration
            if registration is None:raise ValueError('请先在⑤用本次Base系源云完成配准')
            if self.host._reference_data is None:raise ValueError('请先在⑤加载对应基准云')
            from calib.reference_registration import require_base_source
            source=self.host._reference_data['source']
            require_base_source(source)
            data=dict(registration,source_path=source.get('path',''))
            doc=td.rebase_registration(self.editor.doc,data,
                reference_path=self.reference.edit_reference.text().strip())
            display_role=self.editor.pose_display_role
            self.editor.doc=doc;self.editor._surface=None
            self._set_document_cloud()
            self.editor.refresh();self.editor.view.fit_view()
            self.editor.set_pose_display_role(display_role)
            self.ik_panel.invalidate_result();self.stale=False;self.last_saved=None
            self.note.setText('已按当前⑤配准更新轨迹，沿用该轨迹原有的 Base 位移补偿。'
                '如果修改了 A 页站位，请重新生成法兰轨迹。')
        except Exception as error:self.error(error)

    def _set_document_cloud(self):
        doc=self.editor.doc;data=self.host._reference_data or {}
        target=data.get('reference') or {}
        template=doc.metadata.get('geometry_template') or {}
        if ('xyz' not in target or not target.get('path') or not template.get('reference_cloud') or
                Path(target['path']).resolve()!=Path(template['reference_cloud']).resolve()):
            self.editor.view.set_cloud(np.empty((0,3)));return
        comp=template.get('base_position_compensation') or {}
        name='T_capture_base_from_reference' if doc.frame=='capture_robot_base' else 'T_current_base_from_reference'
        matrix=comp.get(name,template.get('T_capture_base_from_reference' if doc.frame=='capture_robot_base' else 'T_base_from_reference'))
        if matrix is None:self.editor.view.set_cloud(np.empty((0,3)));return
        points,rgb=reference.registration_reference_view(target,self.host._reference_registration)
        self.editor.view.set_cloud(reference.transform_points(points,reference.validate_rigid_matrix(matrix)),rgb)

    def set_generated(self,result):
        r=self.reference
        self.editor.doc=td.from_result(result,self.host._reference_registration,
            reference_path=r.edit_reference.text().strip(),source_path=r.edit_source.text().strip())
        from calib.coordinate_trace import input_summary
        self.editor.doc.metadata['geometry_template']['input_unit_normalization']={
            'original_loaded_files':input_summary(self.host._reference_data),
            'current_editor_xyz_unit':'m','note':'编辑/重采样后的点已在米制数采系；文件单位记录不是再次缩放指令。'}
        matrix=np.asarray(result['base_position_compensation']['T_current_base_from_reference'])
        points,rgb=reference.registration_reference_view(self.host._reference_data['reference'],
            self.host._reference_registration)
        self.editor.view.set_cloud(reference.transform_points(points,matrix),rgb)
        self.editor.active=0;self.editor.selected=0;self.editor._surface=None
        # Load the new document and its IK settings before applying the
        # generated view's TCP default. The IK position reference stays unchanged.
        self.editor.refresh()
        self.editor.set_pose_display_role('tcp')
        self.editor.view.fit_view()
        self.stale=False;self.last_saved=None
        self.convert_base_btn.hide()
        self.pages.setCurrentIndex(1)
        pose_hint={'original_tcp_z':'；已沿用原始 TCP Z 轴','edited_tcp':'；已保留完整 TCP 姿态'}.get(
            result['orientation_mode'],'')
        from calib.coordinate_trace import base_position_note,format_trace
        self.note.setText(f'已生成{result["count"]}个法兰位姿{pose_hint}，当前显示刷头TCP。'
            +base_position_note(self.editor.doc.frame,result['base_position_compensation']))
        self.host.log('INFO','⑥ '+format_trace(td.flange_payload(self.editor.doc)['coordinate_trace']))

    def show_coordinate_trace(self):
        try:
            from calib.coordinate_trace import format_trace
            report=td.flange_payload(self.editor.doc)['coordinate_trace']
            text=format_trace(report,include_points=True)
            self.host.log('INFO','⑥ '+format_trace(report))
            dialog=QtWidgets.QDialog(self);dialog.setWindowTitle('⑥ 最终轨迹坐标转换详情（不运动）');dialog.resize(1000,760)
            layout=QtWidgets.QVBoxLayout(dialog);view=QtWidgets.QPlainTextEdit();view.setReadOnly(True);view.setPlainText(text)
            layout.addWidget(view);close=QtWidgets.QPushButton('关闭');close.clicked.connect(dialog.accept);layout.addWidget(close)
            dialog.exec_()
        except Exception as error:self.error(error)

    def import_poly(self):
        try:
            self._import_reference_trajectory(self.reference.edit_poly.text().strip())
        except Exception as error:self.error(error)

    def _relink_tcp_project(self,path,error):
        cloud,_=QtWidgets.QFileDialog.getOpenFileName(self,
            '选择与工程原坐标一致的参考云',str(Path(path).resolve().parent),
            '参考点云 (*.xyz *.ply *.npz);;所有文件 (*)')
        if not cloud:return None
        if error.expected_sha256 is None:
            accepted=QtWidgets.QMessageBox.question(self,'确认 TCP 工程的原配套参考云',
                f'原工程记录：{error.declared_path}\n选中的参考云：{cloud}\n'
                '原工程没有保存参考云校验值。请确认这是同一份参考云，且点位坐标与单位一致。',
                QtWidgets.QMessageBox.Yes|QtWidgets.QMessageBox.Cancel,QtWidgets.QMessageBox.Cancel)
            if accepted!=QtWidgets.QMessageBox.Yes:return None
        source=Path(path).resolve()
        proposed=source.with_name(source.stem+'_bound.json')
        output,_=QtWidgets.QFileDialog.getSaveFileName(self,'另存重新绑定的 TCP 工程',
            str(proposed),'TCP 工程 (*.json)',options=QtWidgets.QFileDialog.DontConfirmOverwrite)
        if not output:return None
        output=Path(output)
        if output.suffix.lower()!='.json':output=output.with_suffix('.json')
        result=reference.relink_reference_tcp_project(path,cloud,output,confirm_unhashed=error.expected_sha256 is None)
        self.host.log('INFO','⑥ 已另存参考云绑定后的 TCP 工程：'+str(output))
        return result

    def _import_reference_trajectory(self,path):
        from trajectory_editor.poly_binding import read_binding,require_reference_tcp,same_reference
        worker=getattr(self.host,'_reference_worker',None)
        if worker is not None and worker.isRunning():
            raise ValueError('⑤加载/配准尚未结束，请等待后再导入轨迹')
        if not path:raise ValueError('请选择数采轨迹文件')
        r=self.reference
        previous=r.edit_reference.text().strip()
        expected=previous
        reference_unit=r.combo_reference_unit.currentData()
        project=Path(path).suffix.lower()=='.json'
        binding=None
        if project:
            try:
                data=reference.load_reference_tcp_project(path,fallback_reference=previous)
            except reference.UnresolvedTCPReferenceError as error:
                data=self._relink_tcp_project(path,error)
                if data is None:return
                path=data['path']
            if data['reference_cloud']:
                expected=data['reference_cloud'];reference_unit=data['reference_unit']
            if not expected:raise ValueError('请先选择对应的数采参考云')
        else:
            binding=read_binding(path)
            if binding is not None:
                require_reference_tcp(binding)
                if not same_reference(binding,previous):expected=binding['reference_cloud']
                reference_unit=binding['reference_unit']
            data=reference.load_reference_poly(path,expected,unit=reference_unit)
        changed=Path(expected).resolve()!=Path(previous).resolve()
        loaded=self.host._reference_data
        target=(loaded or {}).get('reference') or {}
        source=(loaded or {}).get('source') or {}
        src=r.edit_source.text().strip()
        needs_load=(not target.get('path') or Path(target['path']).resolve()!=Path(expected).resolve()
                    or not source.get('path') or Path(source['path']).resolve()!=Path(src).resolve())
        if reference_unit in ('m','mm'):
            scale=.001 if reference_unit=='mm' else 1.
            needs_load=needs_load or target.get('scale',scale)!=scale
        expected_sha=(binding or {}).get('reference_sha256') or data.get('reference_cloud_sha256')
        if expected_sha and target.get('sha256'):
            needs_load=needs_load or target['sha256']!=expected_sha
        if needs_load and not src:
            latest=reference.discover_latest_merged()
            if not latest:raise ValueError('请先在④保存Base拼接云，或在⑤选择D405源云；轨迹需和对应参考云一起载入')
            r.edit_source.setText(str(latest))
        # Validate the pose file before changing the reference selection or old trajectory.
        r.edit_poly.setText(str(path))
        if changed:
            r._invalidate_registration_preview()
            self.host._invalidate_reference_registration()
            r.set_reference_trajectory(None)
            r.edit_reference.setText(expected)
            r.edit_output.setText(str(Path(path).resolve().parent/'registration'))
            r.edit_manual_config.setText(str(Path(path).resolve().parent/'manual_alignment.json'))
            for spin in r.manual_spins:
                old=spin.blockSignals(True);spin.setValue(0);spin.blockSignals(old)
            r.chk_manual_alignment.setChecked(False)
            r.lbl_manual.setText('参考云已切换，旧手动初值未复用；请对当前参考云重新配准。')
        r.combo_reference_unit.setCurrentIndex(r.combo_reference_unit.findData(reference_unit))
        if needs_load:
            self.invalidate()
            params=r.params();params['load_reference_trajectory']=True
            self.host._do_reference_load(params)
            return
        r.set_reference_trajectory(data)
        r.spin_resample.setValue(0)
        loaded['trajectory']=data
        r._trajectory_parameters_changed()
        r.combo_view.setCurrentIndex(r.combo_view.findData('reference'))
        r._refresh_view()
        self._preview_reference_path(loaded)
        note='；已加载逐点姿态' if data.get('quaternions') is not None else '；只有XYZ'
        if not project and binding is None:note+='；旧POLY无坐标说明，按当前⑤参考云解释'
        self.host.log('INFO','⑥ 轨迹导入：'+str(path)+'；参考云='+expected+note)

    def choose(self):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'导入几何轨迹（不是直接运动）','',
                                                  '轨迹 (*.json *.poly);;所有文件 (*)')
        if path:self.import_path(path)

    def import_path(self,path):
        try:
            if Path(path).suffix.lower()=='.poly':
                self._import_reference_trajectory(path);return
            data=td.read_json(path);kind=td.classify(data)
            if kind=='joint_program':
                self.host.trajectory_panel.window.import_path(path);self.host.tabs.setCurrentIndex(7);return
            if kind=='tcp_project':
                self._import_reference_trajectory(path);return
            if kind=='legacy_flange_geometry':
                labels=['采图Base（尚未补偿采图后的移动）','当前Base（文件已经补偿实际移动）']
                selected,ok=QtWidgets.QInputDialog.getItem(self,'旧版轨迹缺少坐标标签',
                    '该旧文件有法兰矩阵和TCP，但没有Base标签。请核对来源后选择；不自动猜测，不运动：',labels,0,False)
                if not ok:return
                doc=td.import_legacy(data,'capture_robot_base' if selected==labels[0] else 'current_robot_base')
            else:doc=td.load_geometry_document(path)
            # Validate before replacing the existing document or clearing its
            # cloud. A missing TCP must be an atomic failed import when the
            # current display role is TCP, not a half-installed broken editor.
            if self.editor.pose_display_role=='tcp' and any(len(s.xyz) for s in doc.segments):
                tool_matrix(doc)
            self.editor.doc=doc;self.editor.active=0;self.editor.selected=-1;self.editor._surface=None
            self.convert_base_btn.setVisible(doc.frame=='capture_robot_base')
            # Use this document's own transform, never today's registration for old targets.
            self._set_document_cloud()
            self.editor.refresh();self.editor.view.fit_view();self.stale=False;self.last_saved=None
            self.pages.setCurrentIndex(1)
            from calib.coordinate_trace import base_position_note
            base_summary=base_position_note(doc.frame,doc.metadata['geometry_template'].get('base_position_compensation') or {})
            self.note.setText('已导入法兰几何轨迹。'+base_summary)
            current=self.host._reference_registration
            if current is not None:
                saved=doc.metadata['geometry_template'].get('T_capture_base_from_reference')
                if saved is not None and not np.allclose(saved,current['T_base_from_reference'],atol=1e-8):
                    self.note.setText('该轨迹沿用文件中的配准。可按当前⑤配准更新轨迹坐标，再重新逆解。'+base_summary)
        except Exception as e:self.error(e)

    def convert_capture(self):
        try:
            settings=reference.TrajectorySettings.from_params(self.reference.params())
            self.editor.doc=td.capture_to_current(self.editor.doc,settings)
            self.editor.refresh();self.editor.view.set_cloud(np.empty((0,3)))
            self.convert_base_btn.hide()
            self.stale=False;self.last_saved=None
            self.note.setText('采图Base→当前Base已按实际位移逆变换一次；没有改变TCP，没有加world高度，也没有重用关节审核。')
        except Exception as error:self.error(error)

    def save_geometry(self,choose=False):
        execution=getattr(self.host,'trajectory_panel',None)
        if execution is not None and execution.owns_controller:
            self.error('⑧任务未结束，暂不能覆盖几何文件；请等待或停止任务');return None
        if self.stale:
            self.error('参数已变化，请重新生成，不能把旧结果当成新配置导出');return None
        if self.ik_panel._limit_dirty:
            self.error('IK容差输入尚未应用，请先点击“应用容差”，再保存轨迹');return None
        try:
            self.workspace_panel.require_tool_applied()
            root=Path(self.reference.edit_output.text().strip() or config.REFERENCE_OUTPUT_ROOT)
            path=root/'flange_trajectory_edited.json'
            if choose:
                selected,_=QtWidgets.QFileDialog.getSaveFileName(self,'保存法兰几何JSON（非运动程序）',str(self.last_saved or path),'JSON (*.json)')
                if not selected:return None
                path=Path(selected)
                if path.suffix.lower()!='.json':path=path.with_suffix('.json')
            saved=td.save_geometry(self.editor.doc,path)
            # Export the editable project too; it retains quaternion orientation and source metadata.
            self.editor.doc.save(saved.with_name(saved.stem+'_project.json'))
            self.editor.doc.export(saved.parent/(saved.stem+'_csv'))
            self.last_saved=saved;self.note.setText('已保存：'+str(saved)+'；同时保存工程与CSV，覆盖前自动备份。')
            self.host.log('INFO','⑥ 坐标转换逐点报告：'+str(saved.with_name(saved.stem+'_coordinate_trace.json'))+
                '；'+str(saved.with_name(saved.stem+'_coordinate_trace.txt')))
            return saved
        except Exception as e:self.error(e);return None

    def send(self):
        if self.host.trajectory_panel.owns_controller:
            self.error('⑧任务未结束，不能替换轨迹');return
        try:
            ik=self.ik_panel
            if self.stale or ik._limit_dirty or ik.worker is not None:raise ValueError('⑥尚有未生成/未应用参数或逆解任务')
            if not ik.result or ik._result_signature!=ik.signature():
                raise ValueError('请先在⑥完成当前轨迹的逆解')
            if ik.result.get('verification_mode')=='point_only':
                if not ik._point_solutions_available():
                    raise ValueError('请先处理未通过单点检查的轨迹点')
                self.host.trajectory_panel.receive_ik_preview(ik.report_path,ik.result,ik._result_signature)
                self.note.setText(f'已送⑧预览 {ik.result["points"]} 个关节点。可在⑧完成路径检查并加载。')
                self.host.log('INFO','⑥→⑧ '+self.note.text())
                self.host.tabs.setCurrentIndex(7)
                return
            if not ik.result['geometric_checks_passed']:
                raise ValueError('本次逆解/路径检查未全部通过，请在⑥查看失败段和点；未送⑧')
            from cleanbot_hardware.editor_program import export
            path=export(ik.report_path,self.host.trajectory_panel.data_root)
            self.host.trajectory_panel.window.import_path(path)
            if self.host.trajectory_panel.service.path!=path.resolve():raise ValueError('⑧未成功导入；请查看详细日志')
            self.host.trajectory_panel.pending_geometry=None
            self.host.trajectory_panel.compact.sync()
            self.note.setText('已将⑥原顺序关节解送⑧：'+str(path)+'；不再补偿安装/TCP，不自动连接或运动。')
            self.host.log('INFO','⑥→⑧ '+self.note.text());self.host.tabs.setCurrentIndex(7)
        except Exception as error:self.error(error)

    def error(self,error):
        self.note.setText('轨迹操作未完成：'+str(error));self.host.log('ERROR',self.note.text())
