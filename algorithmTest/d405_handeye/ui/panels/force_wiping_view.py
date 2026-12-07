"""Real telemetry panel plus an explicitly labelled original TCP reference."""
import numpy as np
from PyQt5 import QtCore,QtGui,QtWidgets
from trajectory_editor.view import EditorView
from trajectory_editor import render
from cleanbot_hardware.force_wiping import WipingSettings
from ui.panels.real_force_panel import RealForcePanel

YELLOW=(255,208,90);GREEN=(92,225,160);RED=(246,123,116);CYAN=(100,204,246)


class WipingCanvas(EditorView):
    def __init__(self,parent=None):
        super().__init__(parent);self.setMinimumSize(520,310)
        self.index=0;self.reference_payload=None;self.reference_points=[]

    def fit_view(self):
        if self.reference_payload is not None and self.reference_points:
            points=np.array([p[2][:3,3] for p in self.reference_points])
            matrices=np.asarray([p[2] for p in self.reference_points])
            flanges=matrices@self.inverse_tool
            points=np.vstack([points,flanges[:,:3,3],points+.05,points-.05])
        else:points=np.array([[-.12,-.06,0],[.12,.06,.13]])
        self.camera=render.fit_camera(points,percentiles=(0,100),margin=1.25);self.invalidate()

    def set_reference(self,payload):
        from scipy.spatial.transform import Rotation
        values=payload['tool_tcp_mm_deg'];tool=np.eye(4);tool[:3,3]=np.asarray(values[:3])/1000.
        tool[:3,:3]=Rotation.from_euler('xyz',values[3:],degrees=True).as_matrix();self.inverse_tool=np.linalg.inv(tool)
        self.reference_payload=payload;self.index=0;self.reference_points=[]
        for sid,phase in enumerate(payload['phases']):
            for index,matrix in enumerate(phase['tcp_matrices']):
                self.reference_points.append((sid,index,np.asarray(matrix,float)))
        self.fit_view()

    def _flange(self,tcp):
        return tcp@self.inverse_tool

    def polyline(self,painter,points,color,width=1,style=QtCore.Qt.SolidLine):
        uv,_,valid=self.project(points);pen=QtGui.QPen(QtGui.QColor(*color),width);pen.setStyle(style)
        painter.setPen(pen)
        if valid.all():painter.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(*p) for p in uv]))
        else:
            for i in np.flatnonzero(valid[:-1]&valid[1:]):
                painter.drawLine(QtCore.QPointF(*uv[i]),QtCore.QPointF(*uv[i+1]))

    def arrow(self,painter,start,vector,color,label=''):
        end=np.asarray(start)+vector;uv,_,valid=self.project([start,end])
        if not valid.all():return
        painter.setPen(QtGui.QPen(QtGui.QColor(*color),2));a,b=map(lambda p:QtCore.QPointF(*p),uv)
        painter.drawLine(a,b);delta=uv[1]-uv[0];length=np.linalg.norm(delta)
        if length>1:
            v=delta/length;w=np.array([-v[1],v[0]])
            for sign in (-1,1):painter.drawLine(b,QtCore.QPointF(*(uv[1]-v*10+sign*w*4)))
        if label:painter.drawText(b+QtCore.QPointF(6,-6),label)

    def brush(self,painter,tcp,flange,diameter_m,color):
        self._line(painter,flange[:3,3],tcp[:3,3],color,7)
        angles=np.linspace(0,2*np.pi,33)
        ring=tcp[:3,3]+np.cos(angles)[:,None]*tcp[:3,0]*diameter_m/2+np.sin(angles)[:,None]*tcp[:3,1]*diameter_m/2
        self.polyline(painter,ring,color,3)
        for axis,c in enumerate(((239,95,95),(95,222,135),(95,160,255))):
            self._line(painter,tcp[:3,3],tcp[:3,3]+tcp[:3,axis]*.028,c,2)

    def paintEvent(self,event):
        p=QtGui.QPainter(self);p.fillRect(self.rect(),QtGui.QColor('#101a27'))
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        if self.reference_payload is not None and self.reference_points:
            payload=self.reference_payload;offset=0
            for phase in payload['phases']:
                matrices=np.asarray(phase['tcp_matrices']);xyz=matrices[:,:3,3]
                color=GREEN if phase['contact'] else (132,145,163)
                self.polyline(p,xyz,color,2)
                for matrix in (matrices[::max(1,len(matrices)//24)] if phase['contact'] else []):
                    direction=matrix[:3,2]*payload['settings']['tool_z_sign']
                    self.arrow(p,matrix[:3,3],direction*.028,YELLOW)
                offset+=len(matrices)
            sid,index,tcp=self.reference_points[self.index];phase=payload['phases'][sid]
            self.brush(p,tcp,self._flange(tcp),payload['tool_geometry_mm']['head_diameter']/1000.,CYAN)
            direction=tcp[:3,2]*payload['settings']['tool_z_sign']
            if phase['contact']:
                settings=WipingSettings(**payload['settings'])
                self.arrow(p,tcp[:3,3],direction*.06,YELLOW,f'SDK {settings.tool_z_sign*settings.target_force_n:+g}N')
                reaction=tcp[:3,2]*settings.effective_measured_force_z_sign
                self.arrow(p,tcp[:3,3],reaction*.043,RED,f'反力Fz {settings.expected_measured_force_z():+g}N')
            p.setPen(QtGui.QColor('#d5e1ed'));p.drawText(12,22,'当前Base · ⑤⑥原轨迹正解参考 · 不是力补偿后的实际路径')
            p.drawText(12,self.height()-12,'绿色：接触段   灰色：非接触段   黄色：SDK施压力   红色：期望反力（均非实测）')
        else:
            p.setPen(QtGui.QColor('#d5e1ed'));p.drawText(20,50,'生成擦拭准备方案后显示当前轨迹、工具与期望力方向。')
        p.end()


class WipingVisualization(QtWidgets.QWidget):
    def __init__(self,dialog):
        super().__init__(dialog);self.settings=WipingSettings();self._payload=None
        layout=QtWidgets.QVBoxLayout(self);layout.setContentsMargins(0,0,0,0)
        self.tabs=QtWidgets.QTabWidget();layout.addWidget(self.tabs,1)
        self.real_panel=RealForcePanel(dialog)
        self.tabs.addTab(self.real_panel,'真实六维力 / 补偿验证')
        reference_page=QtWidgets.QWidget();ref=QtWidgets.QVBoxLayout(reference_page)
        note=QtWidgets.QLabel('生成方案后自动载入当前轨迹。拖动进度可查看原TCP、工具姿态与期望力；这里没有生成力控修正后的关节角。')
        note.setWordWrap(True);ref.addWidget(note)
        row=QtWidgets.QHBoxLayout();ref.addLayout(row)
        for name,label in (('perspective','三维'),('top','俯视'),('front','前视')):
            button=QtWidgets.QPushButton(label);button.clicked.connect(lambda _,n=name:self.reference_canvas.preset(n));row.addWidget(button)
        button=QtWidgets.QPushButton('适应');button.clicked.connect(lambda:self.reference_canvas.fit_view());row.addWidget(button)
        self.reference_canvas=WipingCanvas();ref.addWidget(self.reference_canvas,1)
        self.reference_slider=QtWidgets.QSlider(QtCore.Qt.Horizontal);self.reference_slider.setEnabled(False)
        ref.addWidget(self.reference_slider);self.reference_metrics=QtWidgets.QLabel('尚未生成当前轨迹预览；实测力数据：无')
        self.reference_metrics.setWordWrap(True);ref.addWidget(self.reference_metrics)
        self.tabs.addTab(reference_page,'当前轨迹 / 工具Z')
        self.reference_slider.valueChanged.connect(self.seek_reference)

    def set_settings(self,settings):
        settings.validate();self.settings=settings

    def set_reference(self,payload):
        self._payload=payload;self.reference_canvas.set_reference(payload)
        self.reference_slider.setRange(0,max(0,len(self.reference_canvas.reference_points)-1))
        self.reference_slider.setEnabled(bool(self.reference_canvas.reference_points));self.reference_slider.setValue(0)
        self.seek_reference(0);self.tabs.setCurrentIndex(1)

    def clear_reference(self,message):
        self._payload=None;self.reference_canvas.reference_payload=None;self.reference_canvas.reference_points=[]
        self.reference_canvas.update();self.reference_slider.setEnabled(False);self.reference_metrics.setText(message)

    def seek_reference(self,index):
        self.reference_canvas.index=index;self.reference_canvas.update()
        points=self.reference_canvas.reference_points
        if not points:return
        sid,pid,tcp=points[index];phase=self._payload['phases'][sid];position=tcp[:3,3]*1000
        self.reference_metrics.setText(f'{phase["name"]} · 点{pid+1} / 总序{index+1} · '
            f'{"接触段（待验证）" if phase["contact"] else "非接触段"}\n'
            f'刷头TCP XYZ [{position[0]:.1f}, {position[1]:.1f}, {position[2]:.1f}] mm · 实测力：无')
