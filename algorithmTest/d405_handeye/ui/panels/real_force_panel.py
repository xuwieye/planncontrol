"""Real six-axis telemetry and recorded compensation verification, no motion UI."""
from collections import deque
import time
import numpy as np
from PyQt5 import QtCore,QtGui,QtWidgets
from cleanbot_hardware.force_commissioning import FIELDS,ROADMAP,Thresholds


class WrenchPlot(QtWidgets.QWidget):
    def __init__(self,parent=None):
        super().__init__(parent);self.setMinimumHeight(200);self.rows=deque(maxlen=7200)
        self.field='force_data'

    def paintEvent(self,event):
        p=QtGui.QPainter(self);p.fillRect(self.rect(),QtGui.QColor('#f5f7fa'))
        rows=[r for r in self.rows if self.field in r.get('force',{})]
        if not rows:
            p.setPen(QtGui.QColor('#4a5869'));p.drawText(20,35,'尚无真实六维力数据；不会生成演示曲线或填零。');p.end();return
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        times=np.array([r['response_monotonic_s'] for r in rows]);times-=times[0]
        data=np.array([r['force'][self.field] for r in rows]);maximum=max(1.,times[-1])
        colors=('#b24b43','#297e52','#326db2')
        for part,title,unit in ((0,'Fx / Fy / Fz','N'),(1,'Mx / My / Mz','Nm')):
            box=QtCore.QRectF(56,24+part*self.height()/2,self.width()-78,self.height()/2-52)
            y=data[:,part*3:part*3+3];span=max(.01,float(np.ptp(y)))
            lo=float(y.min())-span*.15;hi=float(y.max())+span*.15
            execution=self.rows[-1].get('execution',{})
            target=execution.get('expected_measured_force_z_n',execution.get('desired_tool_z_force_n'))
            if part==0 and self.field=='tool_zero_force_data' and target is not None:
                lo=min(lo,target-span*.15);hi=max(hi,target+span*.15)
            def xy(t,v):return QtCore.QPointF(box.left()+t/maximum*box.width(),box.bottom()-(v-lo)/(hi-lo)*box.height())
            p.setPen(QtGui.QColor('#4a5869'));p.drawText(8,int(box.top()-6),title+' / '+unit);p.drawRect(box)
            p.drawText(4,int(box.top()+6),f'{hi:.2f}');p.drawText(4,int(box.bottom()),f'{lo:.2f}')
            p.drawText(int(box.left()),int(box.bottom()+16),'0');p.drawText(int(box.right()-55),int(box.bottom()+16),f'{maximum:.1f} s')
            p.save();p.setClipRect(box)
            if part==0 and self.field=='tool_zero_force_data' and target is not None:
                p.setPen(QtGui.QPen(QtGui.QColor('#9a6a00'),1.5,QtCore.Qt.DashLine))
                p.drawLine(xy(0,target),xy(maximum,target))
            step=max(1,len(times)//1000);indices=list(range(0,len(times),step))
            if indices[-1]!=len(times)-1:indices.append(len(times)-1)
            for axis,color in enumerate(colors):
                p.setPen(QtGui.QPen(QtGui.QColor(color),1.8))
                p.drawPolyline(QtGui.QPolygonF([xy(times[i],y[i,axis]) for i in indices]))
            p.restore()
        p.end()


class RealForcePanel(QtWidgets.QWidget):
    def __init__(self,dialog):
        super().__init__();self.dialog=dialog;self.window=dialog.window;self.latest=None;self.last_capture=None;self.collecting=False
        self.import_dialog=None;self._import_paths=[]
        layout=QtWidgets.QVBoxLayout(self);layout.setContentsMargins(0,0,0,0)
        note=QtWidgets.QLabel('真实数据：复用①的SDK句柄。这里只读六维力与关节，不启动力控、不清零、不标定、不移动。控制器已有标定状态以示教器和⑦保存的来源报告为准；本页用于可选的多姿态补偿效果诊断。')
        note.setWordWrap(True);layout.addWidget(note)
        guide=QtWidgets.QLabel('使用：①连接 → 刷头悬空且机械臂停稳 → 采集10秒 → 手动换倾斜姿态再采集，至少3份 → 验证补偿。此页不执行标定；左侧5N和轨迹参数不参与只读采集。')
        guide.setWordWrap(True);layout.addWidget(guide)
        roadmap_toggle=QtWidgets.QToolButton();roadmap_toggle.setText('展开七阶段开发 / 验收');roadmap_toggle.setCheckable(True)
        layout.addWidget(roadmap_toggle)
        self.roadmap=QtWidgets.QTreeWidget();self.roadmap.setHeaderLabels(['阶段','软件 / 现场状态','通过条件'])
        for i,(name,development,acceptance) in enumerate(ROADMAP):
            state='只读采集已接入，待实测验收' if i==0 else '残余量验证已接入，标定未完成' if i==1 else '待开发与现场测试'
            item=QtWidgets.QTreeWidgetItem([f'{i+1}. {name}',state,acceptance]);item.setToolTip(1,development);self.roadmap.addTopLevelItem(item)
        self.roadmap.setMaximumHeight(220);self.roadmap.hide();layout.addWidget(self.roadmap)
        roadmap_toggle.toggled.connect(self.roadmap.setVisible)
        options=QtWidgets.QHBoxLayout();layout.addLayout(options)
        options.addWidget(QtWidgets.QLabel('采集时长'))
        self.duration=QtWidgets.QSpinBox();self.duration.setRange(4,600);self.duration.setValue(10);self.duration.setSuffix(' s');options.addWidget(self.duration)
        options.addWidget(QtWidgets.QLabel('诊断轮询'))
        self.frequency=QtWidgets.QComboBox()
        for hz in (5,10,20):self.frequency.addItem(f'{hz} Hz',hz)
        self.frequency.setCurrentIndex(1);options.addWidget(self.frequency)
        self.pose_label=QtWidgets.QLineEdit('空载姿态1');self.pose_label.setPlaceholderText('本次姿态标签');options.addWidget(self.pose_label,1)
        self.start_btn=QtWidgets.QPushButton('开始真实只读采集');self.start_btn.clicked.connect(self.start);options.addWidget(self.start_btn)
        self.stop_btn=QtWidgets.QPushButton('停止采集');self.stop_btn.clicked.connect(self.cancel);self.stop_btn.setEnabled(False);options.addWidget(self.stop_btn)
        self.no_contact=QtWidgets.QCheckBox('本次空载、无接触且静止（补偿验证必须如实声明）');layout.addWidget(self.no_contact)
        channels=QtWidgets.QHBoxLayout();layout.addLayout(channels)
        self.field=QtWidgets.QComboBox()
        for label,name in (('传感器原始六轴','force_data'),('传感器坐标系外力','zero_force_data'),
            ('当前工作坐标系外力','work_zero_force_data'),('当前活动工具坐标系外力','tool_zero_force_data')):
            self.field.addItem(label,name)
        channels.addWidget(self.field)
        legend=QtWidgets.QLabel('红=X，绿=Y，蓝=Z；上图N，下图Nm；横轴为主机接收时间')
        legend.setWordWrap(True);channels.addWidget(legend,1)
        self.plot=WrenchPlot();layout.addWidget(self.plot,1);self.field.currentIndexChanged.connect(self.channel_changed)
        self.values=QtWidgets.QLabel('Fx / Fy / Fz / Mx / My / Mz：尚无真实样本');self.values.setWordWrap(True);layout.addWidget(self.values)
        self.timing=QtWidgets.QLabel('时间戳：主机请求/响应单调时钟；接口不提供传感器采样时间戳。不是硬件同步反馈。')
        self.timing.setWordWrap(True);layout.addWidget(self.timing)
        self.quality=QtWidgets.QLabel('未采集；阶段1、2均未验收。');self.quality.setWordWrap(True);layout.addWidget(self.quality)
        self.frames=QtWidgets.QLabel('活动工具/工作帧：采集前后由控制器只读返回；⑤⑥刷头TCP不写入控制器。')
        self.frames.setWordWrap(True);layout.addWidget(self.frames)
        threshold_toggle=QtWidgets.QToolButton();threshold_toggle.setText('诊断阈值（草案，可调整；不代表额定精度）');threshold_toggle.setCheckable(True);layout.addWidget(threshold_toggle)
        thresholds=QtWidgets.QWidget();grid=QtWidgets.QGridLayout(thresholds);self.threshold_fields={}
        names=(('noise_force_n','力噪声标准差 N'),('noise_torque_nm','力矩噪声标准差 Nm'),
            ('jump_force_n','逐轴力跳变 N'),('jump_torque_nm','逐轴力矩跳变 Nm'),
            ('residual_force_n','空载残余力范数 N'),('residual_torque_nm','空载残余力矩范数 Nm'),
            ('max_read_latency_s','最大读取延迟 s'),('max_gap_s','最大接收间隔 s'))
        defaults=Thresholds()
        for i,(name,label) in enumerate(names):
            spin=QtWidgets.QDoubleSpinBox();spin.setDecimals(4);spin.setRange(.0001,10000.);spin.setValue(getattr(defaults,name))
            self.threshold_fields[name]=spin;grid.addWidget(QtWidgets.QLabel(label),i//2,(i%2)*2);grid.addWidget(spin,i//2,(i%2)*2+1)
        thresholds.hide();layout.addWidget(thresholds);threshold_toggle.toggled.connect(thresholds.setVisible)
        actions=QtWidgets.QHBoxLayout();layout.addLayout(actions)
        self.verify_btn=QtWidgets.QPushButton('选择采集目录 / 跨文件夹勾选≥3份 / 验证补偿');self.verify_btn.clicked.connect(self.verify);actions.addWidget(self.verify_btn)
        self.result=QtWidgets.QLabel('采集保存到 motion_data/force_commissioning/；不读取或生成计算缓存。')
        self.result.setWordWrap(True);layout.addWidget(self.result)
        self.window.real_force_sample.connect(self.accept_sample)
        self.age_timer=QtCore.QTimer(self);self.age_timer.setInterval(250);self.age_timer.timeout.connect(self.refresh_age);self.age_timer.start()

    def thresholds(self):return Thresholds(**{k:w.value() for k,w in self.threshold_fields.items()})

    def start(self):
        w=self.window
        if w.normal_busy or w.service.busy:return
        if w.service.client is None:self.result.setText('先在①连接六维力机械臂；此页不新建连接。');return
        self.plot.rows.clear();self.plot.update();self.latest=None
        self.values.setText('等待本次真实六维力样本；上次曲线已清除。')
        self.quality.setText('采集进行中；阶段1、2均未验收。')
        duration=self.duration.value();frequency=self.frequency.currentData();label=self.pose_label.text();contact=self.no_contact.isChecked();thresholds=self.thresholds()
        worker=w.submit('真实六维力采集',lambda:w.service.capture_real_force(duration_s=duration,frequency_hz=frequency,
            pose_label=label,no_contact_confirmed=contact,thresholds=thresholds,on_sample=w.real_force_sample.emit))
        if worker is not None:
            self.collecting=True
            self.start_btn.setEnabled(False);self.stop_btn.setEnabled(True);self.verify_btn.setEnabled(False)
            self.result.setText('正在读取真实六维力；不发送清零、标定、力控或运动命令。')

    def cancel(self):self.window.service.cancel_force_capture();self.result.setText('已请求停止只读采集，等待本次SDK读取返回；未发送运动停止命令。')

    @QtCore.pyqtSlot(object)
    def accept_sample(self,sample):
        self.latest=sample;self.plot.rows.append(sample);self.plot.update();self.channel_changed()
        if sample.get('source')=='controller_udp_force':
            self.timing.setText(f'真实力位UDP样本#{sample["sequence"]} · 内核接收后年龄{sample["read_latency_s"]*1000:.1f}ms；同报文含力与位姿，未声称传感器硬同步。')
        else:self.timing.setText(f'真实样本#{sample["sequence"]} · 读取延迟 {sample["read_latency_s"]*1000:.1f}ms · '
            f'力/关节响应时间差 {sample["force_state_skew_s"]*1000:.1f}ms；时间来自主机，不是传感器采样时刻。')
        self.window.accept_feedback(sample['state'])
        if sample.get('execution'):
            e=sample['execution']
            def force_text(value):return '未知' if value is None else f'{value:+.2f}N'
            wrench=sample.get('force',{}).get('tool_zero_force_data')
            raw_z=wrench[2] if wrench is not None and len(wrench)==6 else None
            target=e.get('expected_measured_force_z_n',e.get('desired_tool_z_force_n'))
            self.quality.setText(f'真实力控 · {e["phase"]} · SDK命令力 {force_text(e.get("desired_tool_z_force_n"))} · '
                f'期望实测Fz {force_text(target)} · 原始工具Fz {force_text(raw_z)} · '
                f'归一接触压力 {force_text(e.get("measured_signed_tool_z_force_n"))} · '
                f'接触={e.get("contact_detected")}；虚线为期望实测Fz，不是实测。')

    def channel_changed(self,*_):
        self.plot.field=self.field.currentData();self.plot.update()
        if self.latest is None:return
        values=self.latest['force'].get(self.plot.field)
        if values is None:
            self.values.setText('当前力位UDP流仅提供工具坐标补偿外力；此通道未采集，请选择工具坐标外力。');return
        self.values.setText('真实 '+self.field.currentText()+'：\n'+
            '  '.join(f'{name}={value:+.3f}{"N" if i<3 else "Nm"}' for i,(name,value) in enumerate(zip(('Fx','Fy','Fz','Mx','My','Mz'),values))))

    def refresh_age(self):
        if self.latest is None:return
        age=time.monotonic()-self.latest['response_monotonic_s']
        label='正在采集' if self.window.service.capturing_force else '历史最后样本（采集已结束）'
        self.values.setToolTip(f'{label}，样本年龄{age:.2f}s；不作控制反馈')

    def completed(self,data):
        self.collecting=False
        self.start_btn.setEnabled(True);self.stop_btn.setEnabled(False);self.verify_btn.setEnabled(True);self.last_capture=data
        if 'quality' in data:
            context=data['header']['context'];tool=context['tool_frame'];work=context['work_frame']
            self.frames.setText('控制器活动工具 '+str(tool.get('name',''))+'，位姿(m/rad)='+str(tool.get('pose'))+
                '，负载(kg)='+str(tool.get('payload','未返回'))+'；工作帧='+str(work.get('name',''))+
                '。刷头TCP是否一致、重量/重心补偿是否完成，仍须核对。')
            q=data['quality'];self.quality.setText(f'真实样本 {q["sample_count"]}；'+
                ('满足本次诊断阈值' if q.get('observed_thresholds_passed') else '本次诊断条件未全部满足')+
                '；阶段1/2未自动验收。\n未满足项：'+str([k for k,v in q.get('checks',{}).items() if not v]))
            self.roadmap.topLevelItem(0).setText(1,'已有实测记录；待人工验收')
        else:
            self.quality.setText('多姿态补偿记录验证：'+('满足本次数据质量/残余量/姿态覆盖阈值' if data['observed_validation_passed'] else '本次数据完整性/质量、残余量或姿态覆盖未全部满足')+
                f'；已读取{len(data["poses"])}份，其中{data.get("incomplete_record_count",0)}份缺采集结束确认，仅可分析。未写入标定参数，阶段2尚未验收。')
            self.roadmap.topLevelItem(1).setText(1,'已有残余量验证；标定待确认')
        self.result.setText('真实记录 / 报告：'+data['report_path'])

    def failed(self,error):
        self.collecting=False
        self.start_btn.setEnabled(True);self.stop_btn.setEnabled(False);self.verify_btn.setEnabled(True)
        self.result.setText('真实采集/验证失败：'+error)
        self.quality.setText('读取/验证未完成，不代表标定失败；查看下方具体原因和报告。')
        if self.latest is None:self.values.setText('本次没有获得有效真实样本；请按下方原因处理后重新采集。')

    def verify(self):
        w=self.window
        if w.normal_busy or w.service.busy:return
        from .force_record_dialog import ForceRecordDialog
        dialog=ForceRecordDialog(self,w.service.data_root/'force_commissioning',self._import_paths)
        self.import_dialog=dialog
        try:
            accepted=dialog.exec_()==QtWidgets.QDialog.Accepted
            self._import_paths=list(dialog.entries)
            paths=dialog.selected_paths() if accepted else []
        finally:self.import_dialog=None;dialog.deleteLater()
        if not paths or w.normal_busy or w.service.busy:return
        thresholds=self.thresholds()
        if w.submit('真实补偿验证',lambda:w.service.verify_force_compensation(paths,thresholds)) is not None:
            self.start_btn.setEnabled(False);self.verify_btn.setEnabled(False)

    def close_import(self):
        return self.import_dialog is None or self.import_dialog.cancel_scan_and_close()
