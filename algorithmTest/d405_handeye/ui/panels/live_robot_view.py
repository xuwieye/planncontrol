"""⑧ read-only actual feedback and checked file target poses."""
from pathlib import Path
import numpy as np
from PyQt5 import QtCore,QtGui,QtWidgets
from scipy.spatial.transform import Rotation
from trajectory_editor.core import rpy_degrees
from trajectory_editor.view import EditorView
from trajectory_editor import render
from cleanbot_hardware.feedback_view import FeedbackCache,LiveModel
from cleanbot_hardware.alarms import alarm_text
from utils.transforms import pose_to_matrix


class LiveArmCanvas(EditorView):
    TARGET_AXIS_COLORS=((239,95,95),(95,222,135),(95,160,255))

    def __init__(self,parent=None):
        super().__init__(parent);self.setMinimumSize(440,360)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding,QtWidgets.QSizePolicy.Expanding)
        self.pose_geometry=None;self.live=False;self.trail=[];self.message='等待控制器实际反馈'
        self.targets=[];self.active_target=None;self.last_reached_target=None
        self.reached=set();self.run_status='idle';self.show_targets=True
        self.inspection_id=0;self.show_target_poses=True;self.planned_tool=None
        self.last_label_rects=[]
        self.camera.target=np.array([0.,0.,.3]);self.camera.distance=1.9;self._fitted=False
        self._scene_image=None;self._scene_key=None;self.scene_render_count=0
        self._static_layers={};self.layer_render_count={'background':0,'overlay':0};self.cad_render_count=0

    def sizeHint(self):
        return QtCore.QSize(960,560)

    def visual_signature(self):
        camera=self.camera
        return (self.width(),self.height(),float(self.devicePixelRatioF()),
            tuple(camera.target),camera.yaw_deg,camera.pitch_deg,camera.distance,camera.fov_deg,
            id(self.pose_geometry),self.live,self.message,id(self.trail),len(self.trail),
            id(self.targets),len(self.targets),self.active_target,self.last_reached_target,frozenset(self.reached),self.show_targets,
            self.inspection_id,self.show_target_poses,
            id(self.restriction_spheres),id(self.restriction_boxes),id(self.restriction_cylinders),id(self.camera_box))

    def _camera_signature(self):
        camera=self.camera
        return (self.width(),self.height(),float(self.devicePixelRatioF()),tuple(camera.target),
            camera.yaw_deg,camera.pitch_deg,camera.distance,camera.fov_deg)

    def invalidate(self):
        self._scene_key=None
        if hasattr(self,'_static_layers'):self._static_layers.clear()
        super().invalidate()

    def _draw_cached_layer(self,painter,name,key,draw):
        cached=self._static_layers.get(name)
        if cached is None or cached[0]!=key:
            ratio=float(self.devicePixelRatioF())
            image=QtGui.QImage(max(1,round(self.width()*ratio)),max(1,round(self.height()*ratio)),
                QtGui.QImage.Format_ARGB32_Premultiplied)
            image.setDevicePixelRatio(ratio);image.fill(0)
            layer=QtGui.QPainter(image)
            try:draw(layer)
            finally:layer.end()
            self._static_layers[name]=(key,image)
            if name=='cad':self.cad_render_count+=1
            else:self.layer_render_count[name]+=1
        painter.drawImage(0,0,self._static_layers[name][1])

    def fit_view(self):
        arrays=[np.eye(3)*.2,np.zeros((1,3))]
        if self.pose_geometry is not None:arrays.append(self.pose_geometry['triangles'].reshape(-1,3))
        if self.targets:arrays.append(np.asarray([p['xyz'] for p in self.targets]))
        arrays.extend(np.vstack([sphere['center_m']+np.eye(3)*sphere['radius_m'],
            sphere['center_m']-np.eye(3)*sphere['radius_m']]) for sphere in self.restriction_spheres)
        arrays.extend(box['vertices'] for box in self.restriction_boxes)
        arrays.extend(cylinder['vertices'] for cylinder in self.restriction_cylinders)
        if self.camera_box is not None:arrays.append(self.camera_box['vertices'])
        if self.show_targets and self.show_target_poses:
            target=self.inspected_target()
            planned_camera=self._planned_camera_box(target)
            if planned_camera is not None:arrays.append(planned_camera['vertices'])
            tool_wire=self._planned_tool_wire(target)
            if tool_wire:arrays.append(np.asarray([(a,b) for a,b,_ in tool_wire]).reshape(-1,3))
        if len(arrays)>2:
            self.camera=render.fit_camera(np.concatenate(arrays),percentiles=(0,100),margin=1.3)
            self._fitted=True
        self.invalidate()

    def inspected_target(self):
        if not self.targets:return None
        if 0<self.inspection_id<=len(self.targets):return self.targets[self.inspection_id-1]
        follow=self.active_target or self.last_reached_target
        if follow is not None:
            for point in self.targets:
                if follow==(point['phase'],point['index']):return point
        return self.targets[0]

    def _planned_camera_box(self,point):
        config=(self.restriction_config or {}).get('camera')
        pose=point.get('flange_pose') if point is not None else None
        if config is None or pose is None:return None
        return dict(id=f'P{point["id"]}',label='计划法兰相机包络',active=config['enabled'],
            vertices=self.box_vertices(config['center_mm'],config['size_mm'],config['rpy_deg'],parent=pose))

    def _planned_tool_wire(self,point):
        pose=point.get('flange_pose') if point is not None else None
        if self.planned_tool is None or pose is None:return ()
        return self.tool_body_wire(self.planned_tool,pose)

    def paintEvent(self,event):
        signature=self.visual_signature()
        if self._scene_image is None or signature!=self._scene_key:
            # Static feedback/status refreshes must not redraw thousands of CAD
            # triangles. The cache key also covers camera/size/progress/spheres.
            ratio=float(self.devicePixelRatioF())
            image=QtGui.QImage(max(1,round(self.width()*ratio)),max(1,round(self.height()*ratio)),
                QtGui.QImage.Format_ARGB32_Premultiplied)
            image.setDevicePixelRatio(ratio)
            painter=QtGui.QPainter(image)
            try:self._draw_scene(painter)
            finally:painter.end()
            self._scene_image=image;self._scene_key=signature;self.scene_render_count+=1
        painter=QtGui.QPainter(self)
        painter.drawImage(0,0,self._scene_image);painter.end()

    def _draw_scene(self,painter):
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        self._draw_cached_layer(painter,'background',self._camera_signature(),self._draw_background)
        cad_key=(self._camera_signature(),id(self.pose_geometry),self.live,id(self.trail),len(self.trail),id(self.camera_box))
        self._draw_cached_layer(painter,'cad',cad_key,self._draw_cad)
        # A changed progress dot does not bypass the CAD display budget.
        overlay_key=(self._camera_signature(),id(self.targets),len(self.targets),self.show_targets,
            self.active_target,self.last_reached_target,frozenset(self.reached),self.inspection_id,self.show_target_poses,
            id(self.restriction_spheres),id(self.restriction_boxes),id(self.restriction_cylinders),self.live,self.message)
        self._draw_cached_layer(painter,'overlay',overlay_key,self._draw_overlay)

    def _draw_cad(self,painter):
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        geometry=self.pose_geometry
        if geometry is not None:
            tri=geometry['triangles'];uv,z,ok=self.project(tri.reshape(-1,3));uv=uv.reshape(-1,3,2)
            valid=np.all(ok.reshape(-1,3),axis=1);order=np.flatnonzero(valid)
            order=order[np.argsort(-z.reshape(-1,3)[order].mean(axis=1))]
            normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);light=np.array([.3,-.6,.8]);light/=np.linalg.norm(light)
            shade=.35+.65*np.abs(normals@light/np.maximum(np.linalg.norm(normals,axis=1),1e-12))
            colors=geometry['colors'] if self.live else np.full_like(geometry['colors'],105)
            colors=np.clip(colors*shade[:,None],0,255).astype(int)
            painter.setPen(QtCore.Qt.NoPen)
            for i in order:
                painter.setBrush(QtGui.QColor(*colors[i].tolist()))
                painter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(*p) for p in uv[i]]))
            if len(self.trail)>1:
                points,_,valid=self.project(np.asarray(self.trail))
                painter.setPen(QtGui.QPen(QtGui.QColor(190,118,245) if self.live else QtGui.QColor(85,85,95),2))
                if valid.all():painter.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(*p) for p in points]))
                else:
                    for index in np.flatnonzero(valid[:-1]&valid[1:]):
                        painter.drawLine(QtCore.QPointF(*points[index]),QtCore.QPointF(*points[index+1]))
            for transform,label,size in ((geometry['flange'],'Flange',.07),(geometry['tcp'],'TCP',.085)):
                for i,color in enumerate(((239,95,95),(95,222,135),(95,160,255))):
                    self._line(painter,transform[:3,3],transform[:3,3]+transform[:3,i]*size,color if self.live else (115,115,115),2)
                xy,_,valid=self.project([transform[:3,3]])
                if valid[0]:
                    painter.setPen(QtGui.QColor('#ffffff' if self.live else '#8b96a4'))
                    painter.drawText(QtCore.QPointF(xy[0,0]+8,xy[0,1]-8),label)
        if self.camera_box is not None:
            color='#42dce8' if self.live and self.camera_box['active'] else '#87929e'
            self._draw_box(painter,self.camera_box,QtGui.QColor(color))

    def _draw_background(self,painter):
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.fillRect(self.rect(),QtGui.QColor('#101a27'))
        for value in np.linspace(-.6,.6,9):
            self._line(painter,[value,-.6,0],[value,.6,0],(43,59,75),1)
            self._line(painter,[-.6,value,0],[.6,value,0],(43,59,75),1)

    def _draw_overlay(self,painter):
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        self.last_label_rects=[]
        # Goal poses come from the file's joint targets. Lines show order.
        inspected=self.inspected_target()
        if self.targets and self.show_targets:
            positions=np.asarray([p['xyz'] for p in self.targets]);uv,_,valid=self.project(positions)
            for i in range(1,len(self.targets)):
                if not (valid[i-1] and valid[i]):continue
                pen=QtGui.QPen(QtGui.QColor('#bca857'),1)
                if self.targets[i-1]['phase']!=self.targets[i]['phase']:pen.setStyle(QtCore.Qt.DashLine)
                painter.setPen(pen);painter.drawLine(QtCore.QPointF(*uv[i-1]),QtCore.QPointF(*uv[i]))
            stride=max(1,int(np.ceil(len(self.targets)/45)))
            if self.show_target_poses:
                self._draw_target_frames(painter,inspected,stride)
            labels=[]
            for i,point in enumerate(self.targets):
                if not valid[i]:continue
                key=(point['phase'],point['index']);active=key==self.active_target
                color='#44dbe4' if active else '#64de95' if key in self.reached else '#ffd25b'
                painter.setPen(QtGui.QPen(QtGui.QColor('#101a27'),1));painter.setBrush(QtGui.QColor(color))
                painter.drawEllipse(QtCore.QPointF(*uv[i]),5 if active else 3.5,5 if active else 3.5)
                if active:
                    painter.setBrush(QtCore.Qt.NoBrush);painter.setPen(QtGui.QPen(QtGui.QColor('#44dbe4'),2))
                    painter.drawEllipse(QtCore.QPointF(*uv[i]),9,9)
                if point is inspected and not active and self.show_target_poses:
                    painter.setBrush(QtCore.Qt.NoBrush);painter.setPen(QtGui.QPen(QtGui.QColor('#cfadff'),2))
                    painter.drawEllipse(QtCore.QPointF(*uv[i]),7,7)
                if i%stride==0 or active or point is inspected or i==len(self.targets)-1:
                    labels.append((not active and point is not inspected,i not in (0,len(self.targets)-1),i,color))
            # Prioritize the active/endpoint labels; never stack unreadable IDs.
            metrics=painter.fontMetrics();bounds=QtCore.QRectF(4,28,self.width()-8,self.height()-56)
            for _,__,i,color in sorted(labels):
                text='P'+str(self.targets[i]['id']);width=metrics.horizontalAdvance(text);height=metrics.height()
                for dx,dy in ((8,-7),(8,18),(-width-8,-7),(-width-8,18),(8,-25),(8,36),(-width-8,-25),(-width-8,36)):
                    x,y=uv[i]+[dx,dy];rect=QtCore.QRectF(x-2,y-metrics.ascent()-1,width+4,height+2)
                    if not bounds.contains(rect) or any(rect.intersects(other) for other in self.last_label_rects):continue
                    self.last_label_rects.append(rect);painter.setPen(QtGui.QColor(color))
                    if abs(dy)>18:painter.drawLine(QtCore.QPointF(*uv[i]),QtCore.QPointF(x+(width if dx<0 else 0),y-4))
                    painter.drawText(QtCore.QPointF(x,y),text);break
        for i,color in enumerate(((239,95,95),(95,222,135),(95,160,255))):
            self._line(painter,np.zeros(3),np.eye(3)[i]*.16,color,3)
            xy,_,valid=self.project([np.eye(3)[i]*.18])
            if valid[0]:painter.setPen(QtGui.QColor(*color));painter.drawText(QtCore.QPointF(*xy[0]),'Base '+'XYZ'[i])
        painter.setPen(QtGui.QColor('#a9bacb'));painter.drawText(12,20,'左/中键旋转 · 右键平移 · 滚轮缩放 · 双击适应')
        painter.drawText(12,self.height()-12,'当前Base坐标系（Z向上）；XY网格不是地面 · 简化模型只用于显示')
        if not self.live:
            painter.fillRect(10,34,self.width()-20,30,QtGui.QColor(32,41,53,220))
            painter.setPen(QtGui.QColor('#ffd08a'));painter.drawText(20,55,self.message)
        self._draw_restriction_points(painter,show_camera=False)
        if self.show_targets and self.show_target_poses:
            self._draw_planned_tool(painter,inspected)
            camera_box=self._planned_camera_box(inspected)
            if camera_box is not None:
                self._draw_box(painter,camera_box,QtGui.QColor('#cfadff' if camera_box['active'] else '#87929e'))

    def _draw_planned_tool(self,painter,point):
        wire=self._planned_tool_wire(point)
        if not wire:return
        vertices=np.asarray([(a,b) for a,b,_ in wire])
        uv,_,valid=self.project(vertices.reshape(-1,3));uv=uv.reshape(-1,2,2);valid=valid.reshape(-1,2)
        for i in np.flatnonzero(valid.all(axis=1)):
            color=wire[i][2]
            painter.setPen(QtGui.QPen(QtGui.QColor(*color,180),1,QtCore.Qt.DashLine))
            painter.drawLine(QtCore.QPointF(*uv[i,0]),QtCore.QPointF(*uv[i,1]))

    def _draw_target_frames(self,painter,inspected,stride):
        points=[point for index,point in enumerate(self.targets)
                if (index%stride==0 or index==len(self.targets)-1 or point is inspected)
                and point.get('pose') is not None]
        if not points:return
        poses=np.asarray([point['pose'] for point in points])
        origins=poses[:,:3,3]
        chosen=np.array([point is inspected for point in points])
        lengths=np.where(chosen,.052,.022)
        tips=origins[:,None,:]+poses[:,:3,:3].transpose(0,2,1)*lengths[:,None,None]
        vertices=np.concatenate([origins[:,None,:],tips],axis=1)
        uv,_,valid=self.project(vertices.reshape(-1,3));uv=uv.reshape(-1,4,2);valid=valid.reshape(-1,4)
        for axis,color in enumerate(self.TARGET_AXIS_COLORS,1):
            for highlight in (False,True):
                painter.setPen(QtGui.QPen(QtGui.QColor(*color,255 if highlight else 130),3 if highlight else 1))
                for i in np.flatnonzero(valid[:,0]&valid[:,axis]&(chosen==highlight)):
                    painter.drawLine(QtCore.QPointF(*uv[i,0]),QtCore.QPointF(*uv[i,axis]))


class LiveRobotView(QtWidgets.QGroupBox):
    tcp_speed_changed=QtCore.pyqtSignal(str)
    detach_requested=QtCore.pyqtSignal()

    def __init__(self,data_root,settings,parent=None):
        super().__init__('真机反馈 / 文件轨迹位姿 · 只读三维模型',parent)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding,QtWidgets.QSizePolicy.Expanding)
        self.cache=FeedbackCache();self.data_root=Path(data_root);self.model=None;self._model_path=None
        self._requested=None;self._rendered=None;self._model_error='';self._last_tcp=None
        self._program_key=None;self._program=None;self._alarm=''
        self._target_map={};self._published_signature=None
        self._tcp_speed_sample=None;self._tcp_speed_text=''
        self._last_publish_time=None;self.pose_sample_time=None
        layout=QtWidgets.QVBoxLayout(self);row=QtWidgets.QHBoxLayout();layout.addLayout(row)
        self.status=QtWidgets.QLabel('未连接 · 不显示预设姿态');row.addWidget(self.status,1)
        for name,label in (('perspective','三维'),('top','俯视'),('front','前视'),('side','侧视')):
            button=QtWidgets.QPushButton(label);button.clicked.connect(lambda _,n=name:self.canvas.preset(n));row.addWidget(button)
        self.fit_btn=QtWidgets.QPushButton('适应');self.fit_btn.clicked.connect(lambda:self.canvas.fit_view());row.addWidget(self.fit_btn)
        self.clear_btn=QtWidgets.QPushButton('清除显示轨迹');self.clear_btn.clicked.connect(self.clear_trail);row.addWidget(self.clear_btn)
        self.clear_btn.setToolTip('清空紫色关节正解TCP轨迹。')
        self.expand_btn=QtWidgets.QPushButton('独立大窗 / 最大化');row.addWidget(self.expand_btn)
        self.expand_btn.setToolTip('把同一只读三维窗口移到非模态大窗，保留反馈和相机；不新建连接、不运动。Esc/关闭返回⑧。')
        self.expand_btn.clicked.connect(self.detach_requested)
        options=QtWidgets.QHBoxLayout();layout.addLayout(options)
        self.show_points=QtWidgets.QCheckBox('显示文件目标点 / 编号 / 顺序线');self.show_points.setChecked(True)
        options.addWidget(self.show_points)
        self.point_role=QtWidgets.QComboBox();self.point_role.addItem('TCP轨迹点','tcp');self.point_role.addItem('法兰轨迹点','flange')
        options.addWidget(self.point_role);options.addStretch(1)
        options.addWidget(QtWidgets.QLabel('仅三维显示'))
        self.render_mode=QtWidgets.QComboBox()
        self.render_mode.addItem('省CPU：显示≤4Hz（默认）',4)
        self.render_mode.addItem('流畅：显示≤10Hz',10)
        self.render_mode.setToolTip('仅限制CAD几何发布频率；实际反馈接收、1秒超时判断和运动控制频率不变。不修改关节角、不读取设备。')
        options.addWidget(self.render_mode)
        self.legend=QtWidgets.QLabel('黄色=目标 · 青圈=当前/最后目标 · 绿色=反馈到位 · 紫线=关节正解TCP轨迹')
        self.legend.setWordWrap(True);layout.addWidget(self.legend)
        pose_options=QtWidgets.QHBoxLayout();layout.addLayout(pose_options)
        self.show_target_poses=QtWidgets.QCheckBox('显示目标姿态轴和包络');self.show_target_poses.setChecked(True)
        self.show_target_poses.setToolTip('红 X · 绿 Y · 蓝 Z；密集轨迹抽样显示，所查看点始终显示。虚线刷具与紫色相机框对应所查看的文件点。')
        self.show_target_poses.toggled.connect(self._show_target_poses)
        pose_options.addWidget(self.show_target_poses)
        pose_options.addWidget(QtWidgets.QLabel('查看文件点'))
        self.inspect_point=QtWidgets.QSpinBox();self.inspect_point.setRange(0,0)
        self.inspect_point.setSpecialValueText('跟随目标')
        self.inspect_point.setToolTip('输入编号或用上下键选择任一文件点。跟随模式在未执行时显示 P1。')
        self.inspect_point.valueChanged.connect(self._inspect_point)
        pose_options.addWidget(self.inspect_point);pose_options.addStretch(1)
        self.motion_note=QtWidgets.QLabel();self.motion_note.setWordWrap(True);self.motion_note.hide();layout.addWidget(self.motion_note)
        self.alarm_note=QtWidgets.QLabel();self.alarm_note.setWordWrap(True);self.alarm_note.setStyleSheet('color:#b51621');self.alarm_note.hide();layout.addWidget(self.alarm_note)
        self.canvas=LiveArmCanvas();layout.addWidget(self.canvas,1)
        self.show_points.toggled.connect(self._show_points)
        self.point_role.currentIndexChanged.connect(self._rebuild_targets)
        self.target_note=QtWidgets.QLabel('尚未导入关节程序');self.target_note.setWordWrap(True);layout.addWidget(self.target_note)
        self.target_pose_note=QtWidgets.QLabel();self.target_pose_note.setWordWrap(True)
        self.target_pose_note.setFixedHeight(self.target_pose_note.fontMetrics().lineSpacing()*2+4)
        layout.addWidget(self.target_pose_note)
        self.details=QtWidgets.QLabel('只有带采样时间的实际关节反馈才更新姿态；计划目标不驱动模型。')
        self.details.setWordWrap(True)
        # Varying XYZ digit widths can change QLabel's wrapped height and resize the canvas.
        self.details.setFixedHeight(self.details.fontMetrics().lineSpacing()*4+4)
        layout.addWidget(self.details)
        self.pose_note=QtWidgets.QLabel('显示≤4Hz，控制/反馈频率不变；尚无已显示姿态样本。')
        self.pose_note.setWordWrap(True)
        # Pending/not-pending text must not alternately resize the canvas and
        # invalidate cached meshes at the unchanged 10Hz feedback rate.
        self.pose_note.setFixedHeight(self.pose_note.fontMetrics().lineSpacing()*2+4)
        layout.addWidget(self.pose_note)
        self.render_mode.currentIndexChanged.connect(self._render_policy_changed)
        self.timer=QtCore.QTimer(self);self.timer.setInterval(100);self.timer.timeout.connect(self.refresh);self.timer.start()
        self.configure(None,None,settings)

    def configure(self,path,program,settings,program_digest=None):
        root=Path(path).parent/'models' if program and program.get('schema')=='cleanbot.editor_joint_program.v1' else self.data_root
        tcp=list(program['tool_tcp_mm_deg'] if program else settings['tool_tcp_mm_deg'])
        tool=dict(program['tool_geometry_mm'] if program else settings['tool_geometry_mm'])
        key=(str(root/'physical_model.urdf'),tuple(tcp),tuple(sorted(tool.items())))
        program_key=(str(path),program_digest or id(program)) if program else None
        if key==self._requested and program_key==self._program_key:return
        self._program_key=program_key;self._program=program
        self.canvas.set_restriction_points(program.get('restriction_config') if program else None)
        self.canvas.planned_tool=tool if program else None
        self._requested=key;self._rendered=None;self._last_publish_time=None;self.tcp=tcp;self.tool=tool;self.clear_trail()
        self._tcp_matrix=pose_to_matrix([*(np.asarray(tcp[:3])/1000),*np.deg2rad(tcp[3:])])
        self._clear_tcp_speed()
        try:
            if key[0]!=self._model_path:
                self.model=LiveModel(key[0]);self._model_path=key[0]
            self._model_error=''
        except Exception as error:
            self.model=None;self._model_path=None;self.canvas.pose_geometry=None
            self._model_error='显示模型不可用：'+str(error)
        self.canvas.active_target=None;self.canvas.last_reached_target=None
        self.canvas.reached=set();self.canvas.run_status='idle'
        with QtCore.QSignalBlocker(self.inspect_point):self.inspect_point.setValue(0)
        self.canvas.inspection_id=0
        self._rebuild_targets()
        self.canvas._fitted=False
        if (self.canvas.targets or self.canvas.restriction_boxes or self.canvas.restriction_spheres
                or self.canvas.restriction_cylinders):
            self.canvas.fit_view()

    def _show_points(self,enabled):
        self.canvas.show_targets=enabled;self.canvas.update()

    def _show_target_poses(self,enabled):
        self.canvas.show_target_poses=enabled;self.canvas.update()

    def _inspect_point(self,number):
        self.canvas.inspection_id=number
        self._update_target_pose_note()
        self.canvas.update()

    def _rebuild_targets(self,*_):
        try:
            self.canvas.targets=self.model.planned_points(self._program,self.tcp,self.point_role.currentData()) if self.model and self._program else []
            count=len(self.canvas.targets);self.target_note.setText(f'文件目标点：{count}；仅显示，不修改关节角、不重新逆解、不叠加补偿。' if count else '尚未导入有效关节程序')
        except Exception as error:
            self.canvas.targets=[];self.target_note.setText('目标点显示失败：'+str(error))
        self._target_map={(p['phase'],p['index']):p for p in self.canvas.targets}
        with QtCore.QSignalBlocker(self.inspect_point):
            self.inspect_point.setMaximum(len(self.canvas.targets))
        self.canvas.inspection_id=self.inspect_point.value()
        self.inspect_point.setEnabled(bool(self.canvas.targets))
        self._update_target_pose_note()
        self.canvas.update()

    def _update_target_pose_note(self):
        point=self.canvas.inspected_target()
        pose=point.get('pose') if point is not None else None
        parts=[]
        if pose is not None:
            xyz=', '.join(f'{value:.2f}' for value in pose[:3,3]*1000)
            rpy=', '.join(f'{value:.2f}' for value in rpy_degrees(Rotation.from_matrix(pose[:3,:3]).as_quat()))
            parts.append(f'P{point["id"]} · 当前Base · {self.point_role.currentText()} XYZ [{xyz}] mm · RPY [{rpy}]°')
        boxes=self.canvas.restriction_boxes
        if boxes:
            parts.append(f'⑥环境框 {len(boxes)} 个（启用 {sum(box["active"] for box in boxes)} 个）')
        cylinders=self.canvas.restriction_cylinders
        if cylinders:
            parts.append(f'⑥圆柱禁区 {len(cylinders)} 个（启用 {sum(row["active"] for row in cylinders)} 个）')
        text=' · '.join(parts)
        self._text(self.target_pose_note,text)
        if self.target_pose_note.isHidden()==bool(text):self.target_pose_note.setVisible(bool(text))

    def begin_run(self):
        self._clear_tcp_speed()
        self.canvas.active_target=None;self.canvas.last_reached_target=None
        self.canvas.reached=set();self.canvas.run_status='running'

    def end_run(self,status):
        self._clear_tcp_speed()
        self.canvas.run_status=status;self.canvas.update()

    def mark_reached(self,phase,index):
        key=(phase,index)
        if self.canvas.run_status=='running' and key in self._target_map:
            self.canvas.reached.add(key)
            self.canvas.last_reached_target=key
            if self.canvas.active_target==key:self.canvas.active_target=None
            self.canvas.update()

    def set_connected(self,connected):
        if self.cache.connected!=bool(connected):
            self._alarm=''
            self._clear_tcp_speed()
        self.cache.set_connected(connected);self._rendered=None;self.refresh()

    def accept_state(self,state,source='共享状态反馈'):
        accepted=self.cache.accept(state,source)
        if accepted:
            codes=state.get('alarm')
            if codes is None:
                errors=state.get('err');codes=errors.get('err',[]) if isinstance(errors,dict) else []
            self._alarm=alarm_text(codes if isinstance(codes,(list,tuple)) else [codes])
            progress=state.get('motion_progress',{})
            if (self._program and self.model and self.canvas.run_status=='running'
                    and progress.get('execution_mode')=='canfd_stream'
                    and progress.get('stage') in ('streaming','confirming_endpoint')
                    and progress.get('sent_samples',0)>0
                    and state.get('feedback_source') in ('controller_udp','controller_udp_native')):
                speeds=state.get('joint_speed_deg_s')
                if (isinstance(speeds,(list,tuple)) and len(speeds)==7
                        and all(type(value) in (int,float) and np.isfinite(value) for value in speeds)):
                    self._tcp_speed_sample=(self.cache.sample_time,self.cache.q,speeds)
                else:self._clear_tcp_speed()
            if self.canvas.run_status=='running' and progress:
                key=(progress.get('phase'),progress.get('index'))
                if key not in self.canvas.reached and key in self._target_map:self.canvas.active_target=key
        return accepted

    def feedback_failed(self,message):
        self.cache.error='反馈读取失败：'+str(message)
        self._clear_tcp_speed()

    def _show_tcp_speed(self,text):
        if self._tcp_speed_text!=text:
            self._tcp_speed_text=text
            self.tcp_speed_changed.emit(text)

    def _clear_tcp_speed(self):
        self._tcp_speed_sample=None
        self._show_tcp_speed('')

    def _render_policy_changed(self,*_):
        # This is a display budget, never a controller/feedback polling setting.
        self._last_publish_time=None;self.refresh()

    def clear_trail(self):
        if hasattr(self,'canvas'):self.canvas.trail=[];self.canvas.update()
        self._last_tcp=None

    @staticmethod
    def _text(label,text):
        if label.text()!=text:label.setText(text)

    def refresh(self):
        status,age=self.cache.status()
        if self._tcp_speed_sample is not None:
            stamp,q,speeds=self._tcp_speed_sample
            if status=='live' and self.cache.clock()-stamp<=.25 and self.model:
                speed=self.model.tcp_linear_speed(q,speeds,self._tcp_matrix)
                self._show_tcp_speed(f'{speed:.1f} mm/s')
            else:self._clear_tcp_speed()
        if not self.isVisible():return
        live=status=='live' and self.model is not None
        labels={'live':'实际反馈同步中','stale':'反馈超时 · 灰色为最后姿态，不代表当前姿态',
            'waiting':'已连接 · 等待新的实际反馈','disconnected':'未连接 · 不代表当前姿态',
            'failed':'反馈读取失败 · 灰色姿态已失效'}
        message=self._model_error or (self.cache.error if status=='failed' else labels[status])
        self._text(self.status,message+(f' · 采样距今{age:.1f}s' if age is not None else ''))
        style='color:#16743b' if live else 'color:#a35b00'
        if self.status.styleSheet()!=style:self.status.setStyleSheet(style)
        self._text(self.alarm_note,('当前控制器报警：' if live else '最后反馈中的报警（非实时）：')+self._alarm)
        if self.alarm_note.isHidden()==bool(self._alarm):self.alarm_note.setVisible(bool(self._alarm))
        if self.canvas.targets:
            active=self._target_map.get(self.canvas.active_target)
            run_label={'idle':'未执行','running':'执行中','failed':'失败','completed':'完成','stopped':'已停止'}.get(self.canvas.run_status,self.canvas.run_status)
            self._text(self.target_note,f'文件{len(self.canvas.targets)}个{self.point_role.currentText()} · 反馈到位{len(self.canvas.reached)}个 · {run_label}'
                +(f' · 当前/最后目标P{active["id"]}（{active["phase"]} / {active["index"]+1}）' if active else '')+'；顺序线不是实际MoveJ TCP曲线。')
        if self.canvas.inspection_id==0:self._update_target_pose_note()
        self.canvas.live=live;self.canvas.message=message
        # A fresh sample with identical actual q renews freshness, not geometry.
        # Do not quantize joints or extend the feedback timeout to fake a live view.
        key=(self._requested,None if self.cache.q is None else tuple(self.cache.q))
        now=self.cache.clock();interval=1./float(self.render_mode.currentData())
        due=(self._last_publish_time is None or now-self._last_publish_time>=interval-1e-9)
        if (self.model is not None and self.cache.q is not None and key!=self._rendered
                and (self._rendered is None or due)):
            try:
                geometry=self.model.geometry(self.cache.q,self.tcp,self.tool);self.canvas.pose_geometry=geometry
                self.canvas.set_flange_pose(geometry['flange'])
                self._last_publish_time=now
                # The displayed mesh belongs to this exact actual sample. Newer
                # accepted but not yet published q must not renew its timestamp.
                if self.cache.sample_time is not None:self.pose_sample_time=self.cache.sample_time
                tip=geometry['tcp'][:3,3]
                if live and (self._last_tcp is None or np.linalg.norm(tip-self._last_tcp)>.0005):
                    self.canvas.trail.append(tip.copy());self.canvas.trail=self.canvas.trail[-300:];self._last_tcp=tip.copy()
                flange=np.round(geometry['flange'][:3,3]*1000,2).tolist();tcp=np.round(tip*1000,2).tolist()
                self._text(self.details,f'由实际J1～J7做URDF正解 · 法兰XYZ={flange} mm · TCP XYZ={tcp} mm\n'
                    +f'TCP法兰偏置={self.tcp}（mm/°）；刷杆Ø{self.tool["shaft_diameter"]} / 刷头Ø{self.tool["head_diameter"]} / 总长{self.tool["total_length"]} mm。')
                self._rendered=key
                if not self.canvas._fitted:self.canvas.fit_view()
            except Exception as error:
                self._model_error='姿态显示失败：'+str(error);self.canvas.pose_geometry=None;self.canvas.live=False;self.canvas.set_flange_pose(None)
        pose_age=None if self.pose_sample_time is None else max(0.,now-self.pose_sample_time)
        self._text(self.pose_note,f'仅三维显示≤{self.render_mode.currentData()}Hz，控制/反馈频率不变 · '
            +(f'显示姿态所用样本距今{pose_age:.1f}s' if pose_age is not None else '尚无已显示姿态样本')
            +(' · 已收到更新角度，等待下一显示帧' if self.cache.q is not None and key!=self._rendered else ' · 相同角度可复用几何'))
        signature=self.canvas.visual_signature()
        if signature!=self._published_signature:
            self._published_signature=signature;self.canvas.update()
