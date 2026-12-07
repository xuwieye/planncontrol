"""Native Qt motion GUI. Only separately reviewed hardware programs can run."""
import argparse
from dataclasses import asdict,replace
import json
from pathlib import Path
import sys
import time
import traceback

from PyQt5 import QtCore, QtWidgets

from .client import HardwareConfig
from .gui_service import GuiService


class Worker(QtCore.QObject):
    finished = QtCore.pyqtSignal(str, object)
    failed = QtCore.pyqtSignal(str, str)
    point = QtCore.pyqtSignal(str, int, object)
    failed_detail = QtCore.pyqtSignal(str, object)

    def __init__(self, name, operation):
        super().__init__()
        self.name, self.operation = name, operation

    @QtCore.pyqtSlot()
    def run(self):
        try:
            self.finished.emit(self.name, self.operation())
        except Exception as exc:
            self.failed_detail.emit(self.name,{'exception_type':type(exc).__name__,
                'exception_module':type(exc).__module__,'message':str(exc),
                'code':getattr(exc,'code',None),'errno':getattr(exc,'errno',None),
                'traceback':traceback.format_exc()})
            self.failed.emit(self.name, str(exc))


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, config_path, initial_program=None, service=None):
        super().__init__()
        self.config_path = Path(config_path).resolve()
        cfg = HardwareConfig.load(self.config_path)
        self.service = service or GuiService(cfg)
        self.jobs = []
        self.normal_busy = False
        self.setWindowTitle('CleanBot r4.1 · 真机轨迹导入与执行（非仿真）')
        self.resize(1120, 1000)
        body = QtWidgets.QWidget(); self.setCentralWidget(body)
        layout = QtWidgets.QVBoxLayout(body)
        warning = QtWidgets.QLabel(
            '直接控制真机 192.168.200.1:8080 · 启动不连接、不上电、不运动\n'
            '仅接受完成避碰与现场审核的独立程序；PREVIEW、检查失败与原始45点文件拒绝下发。')
        warning.setWordWrap(True); warning.setStyleSheet('background:#fff0da;color:#672700;padding:12px')
        layout.addWidget(warning)
        box = QtWidgets.QGroupBox('1. 连接与实际状态'); row = QtWidgets.QGridLayout(box)
        self.ip = QtWidgets.QLineEdit(cfg.ip)
        self.port = QtWidgets.QSpinBox();self.port.setRange(1,65535);self.port.setValue(cfg.port)
        self.connect_btn = QtWidgets.QPushButton('连接（只读）')
        self.read_btn = QtWidgets.QPushButton('读取当前状态')
        self.disconnect_btn = QtWidgets.QPushButton('断开')
        for col,w in enumerate([self.ip,self.port,self.connect_btn,self.read_btn,self.disconnect_btn]):
            row.addWidget(w,0,col)
        self.joint_label=QtWidgets.QLabel('当前关节角（°）：未读取');self.joint_label.setWordWrap(True)
        row.addWidget(self.joint_label,1,0,1,5)
        self.state_text = QtWidgets.QPlainTextEdit();self.state_text.setReadOnly(True)
        self.state_text.setMaximumHeight(90);row.addWidget(self.state_text,2,0,1,5)
        layout.addWidget(box)
        box = QtWidgets.QGroupBox('2. 导入并核对完整关节程序'); row = QtWidgets.QVBoxLayout(box)
        select = QtWidgets.QHBoxLayout()
        self.path = QtWidgets.QLineEdit();self.path.setReadOnly(True)
        self.import_btn = QtWidgets.QPushButton('选择并导入 JSON')
        select.addWidget(self.path,1);select.addWidget(self.import_btn);row.addLayout(select)
        self.summary = QtWidgets.QPlainTextEdit();self.summary.setReadOnly(True)
        self.summary.setMaximumHeight(115);row.addWidget(self.summary)
        self.scope_label=QtWidgets.QLabel('尚未导入可执行程序');self.scope_label.setWordWrap(True)
        self.scope_label.setStyleSheet('font-weight:bold;color:#713900');row.addWidget(self.scope_label)
        self.start_label=QtWidgets.QLabel('轨迹起点（°）：未导入');self.start_label.setWordWrap(True)
        row.addWidget(self.start_label)
        layout.addWidget(box)
        box = QtWidgets.QGroupBox('3. 实测站位与低速执行'); row = QtWidgets.QGridLayout(box)
        self.base = []
        for i,(name,value) in enumerate(zip(['ΔX (mm)','ΔY (mm)','Δyaw (°)'],cfg.measured_base_xyyaw_mm_deg or [0,0,0])):
            field=QtWidgets.QDoubleSpinBox();field.setRange(-10000,10000);field.setDecimals(3);field.setValue(value)
            row.addWidget(QtWidgets.QLabel(name),0,2*i);row.addWidget(field,0,2*i+1);self.base.append(field)
        self.speed=QtWidgets.QSpinBox();self.speed.setRange(1,100);self.speed.setValue(cfg.speed_percent)
        self.speed_label=QtWidgets.QLabel('API速度 %（1–100）')
        row.addWidget(self.speed_label,1,0);row.addWidget(self.speed,1,1)
        self.station_confirm=QtWidgets.QCheckBox('以上是当前实测站位；工具直径/总长、TCP和完整路径已核对')
        row.addWidget(self.station_confirm,1,2,1,4)
        self.air_confirm=QtWidgets.QCheckBox('仅空载：现场无马桶；已检查底盘/支架/相机支架/线缆不在轨迹内；不用于接触刷洗')
        self.air_confirm.setVisible(False)
        row.addWidget(self.air_confirm,2,0,1,6)
        self.identity_confirm=QtWidgets.QCheckBox('现场示教器IP/型号已核对，7轴当前角度与上方只读反馈逐轴一致（不是RViz）')
        row.addWidget(self.identity_confirm,3,0,1,6)
        self.plan_start_btn=QtWidgets.QPushButton('规划回起点（不运动）')
        self.move_start_btn=QtWidgets.QPushButton('低速移动到起点（固定1%）')
        self.plan_start_btn.setVisible(False);self.move_start_btn.setVisible(False)
        row.addWidget(self.plan_start_btn,4,0,1,3);row.addWidget(self.move_start_btn,4,3,1,3)
        self.check_btn=QtWidgets.QPushButton('45点轨迹预检（先回起点，不运动）')
        self.save_btn=QtWidgets.QPushButton('保存本次配置（默认仍只读）')
        row.addWidget(self.check_btn,5,0,1,3);row.addWidget(self.save_btn,5,3,1,3)
        self.confirm=QtWidgets.QCheckBox('允许本次选定动作：已核对完整路径及现场净空，物理急停可触达（一次授权）')
        row.addWidget(self.confirm,6,0,1,6)
        self.execute_btn=QtWidgets.QPushButton('执行完整轨迹')
        self.stop_btn=QtWidgets.QPushButton('立即停止运动（保持动力）')
        self.stop_btn.setStyleSheet('background:#b51621;color:white;font-size:18px;padding:10px')
        self.stop_btn.setMinimumHeight(48)
        self.execute_btn.setMinimumHeight(40)
        row.addWidget(self.execute_btn,7,0,1,3);row.addWidget(self.stop_btn,7,3,1,3)
        self.progress=QtWidgets.QLabel('未执行；关闭窗口不等于急停')
        self.progress.setWordWrap(True)
        row.addWidget(self.progress,8,0,1,6);layout.addWidget(box)
        self.log=QtWidgets.QPlainTextEdit();self.log.setReadOnly(True);layout.addWidget(self.log,1)
        self.connect_btn.clicked.connect(self.connect_arm)
        self.read_btn.clicked.connect(lambda:self.submit('读取',self.service.snapshot))
        self.disconnect_btn.clicked.connect(lambda:self.submit('断开',self.service.disconnect))
        self.import_btn.clicked.connect(self.choose)
        self.check_btn.clicked.connect(self.precheck)
        self.save_btn.clicked.connect(self.save)
        self.execute_btn.clicked.connect(self.execute)
        self.plan_start_btn.clicked.connect(self.plan_start_return)
        self.move_start_btn.clicked.connect(self.execute_start_return)
        self.stop_btn.clicked.connect(lambda:self.submit('停止',self.service.stop,stop=True))
        self.confirm.toggled.connect(self.update_buttons)
        self.identity_confirm.toggled.connect(self.update_buttons)
        self.station_confirm.toggled.connect(self.invalidate)
        self.air_confirm.toggled.connect(self.invalidate)
        for field in self.base+[self.speed,self.port]:field.valueChanged.connect(self.invalidate)
        self.ip.textChanged.connect(self.invalidate)
        self.update_buttons()
        if initial_program:self.import_path(initial_program)

    def append(self,text):self.log.appendPlainText(time.strftime('%H:%M:%S')+' '+text)

    def invalidate(self,*_):
        had_plan=self.service.start_return is not None
        self.service.invalidate()
        self.confirm.setChecked(False)
        self.identity_confirm.setChecked(False)
        if had_plan:
            self.progress.setText('参数或现场条件已修改，回起点计划已失效；请重新点击“规划回起点”。')
            self.append('回起点计划已失效：参数或现场条件发生变化；未下发运动。')
        self.update_buttons()

    def configure(self):
        self.service.configure(ip=self.ip.text().strip(),port=self.port.value(),
            speed_percent=self.speed.value(),base_xyyaw_mm_deg=[w.value() for w in self.base],
            air_run_confirmed=self.air_confirm.isChecked())

    def update_buttons(self,*_):
        connected=self.service.client is not None;idle=not self.normal_busy
        self.connect_btn.setEnabled(idle and not connected)
        self.disconnect_btn.setEnabled(idle and connected)
        self.read_btn.setEnabled(idle and connected)
        self.import_btn.setEnabled(idle)
        air_ok=not (self.service.program and self.service.program.get('schema')=='cleanbot.hardware_air_run.v1') or self.air_confirm.isChecked()
        ready=idle and connected and self.service.path is not None and self.station_confirm.isChecked() and air_ok
        has_return=self.service.start_return is not None
        self.check_btn.setEnabled(ready and not has_return)
        self.check_btn.setToolTip('已有回起点计划，请先执行低速回起点；到位后再预检45点。' if has_return else
                                 '检查完整45点程序的原审核起点；本按钮不会规划或移动到起点。')
        identified=self.identity_confirm.isChecked()
        self.plan_start_btn.setEnabled(ready)
        self.move_start_btn.setEnabled(ready and self.service.start_return is not None and identified and self.confirm.isChecked())
        if not has_return:
            self.move_start_btn.setToolTip('尚无有效回起点计划；请先点击“规划回起点（不运动）”。')
        elif not identified:
            self.move_start_btn.setToolTip('请先在现场官方示教器逐轴核对7轴当前角度，再勾选一致确认。')
        elif not self.confirm.isChecked():
            self.move_start_btn.setToolTip('请勾选本次运动授权。')
        else:self.move_start_btn.setToolTip('仅以1%回起点；执行前重新校验实际姿态和文件，到位即停。')
        self.execute_btn.setEnabled(ready and self.service.prechecked and identified and self.confirm.isChecked())
        self.stop_btn.setEnabled(connected)
        self.save_btn.setEnabled(idle)
        for w in [self.ip,self.port,self.speed,self.station_confirm,self.air_confirm,self.identity_confirm,self.confirm]+self.base:w.setEnabled(idle)

    def submit(self,name,operation,stop=False):
        if self.normal_busy and not stop:return
        thread=QtCore.QThread(self);worker=Worker(name,operation);worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self.success);worker.failed.connect(self.failure)
        if hasattr(self,'_capture_worker_failure'):
            worker.failed_detail.connect(self._capture_worker_failure)
        worker.finished.connect(thread.quit);worker.failed.connect(thread.quit)
        worker.point.connect(self.on_point)
        thread.finished.connect(lambda:self.finished(thread,worker,stop))
        self.jobs.append((thread,worker))
        if not stop:self.normal_busy=True
        self.update_buttons();thread.start()
        return worker

    def finished(self,thread,worker,stop):
        self.jobs.remove((thread,worker));thread.deleteLater()
        if not stop:self.normal_busy=False
        self.update_buttons()

    def success(self,name,data):
        if name in ['连接','读取']:
            self.state_text.setPlainText(json.dumps(data,ensure_ascii=False,indent=2))
            self.show_joints(data)
        if name=='执行':self.progress.setText('完整轨迹已到位结束；未自动返回其他姿态')
        if name in ['连接','断开']:self.identity_confirm.setChecked(False)
        if name in ['断开','停止']:
            self.confirm.setChecked(False)
            self.progress.setText(name+'完成；原回起点计划和执行授权已失效，需要重新规划/预检。')
        if name=='规划回起点':
            self.confirm.setChecked(False);self.identity_confirm.setChecked(False)
            self.state_text.setPlainText(json.dumps(data['snapshot'],ensure_ascii=False,indent=2))
            self.show_joints(data['snapshot'])
            self.progress.setText('回起点计划有效：核对现场示教器并勾选两项确认后，直接点“低速移动到起点”；不要先做45点预检。')
            self.append(json.dumps(data,ensure_ascii=False,indent=2))
        if name=='回起点':
            self.identity_confirm.setChecked(False)
            self.state_text.setPlainText(json.dumps(data['snapshot'],ensure_ascii=False,indent=2))
            self.show_joints(data['snapshot'])
            self.progress.setText('已回到审核起点并停住；未启动45点。请重新只读预检，再单独授权执行。')
        self.append(name+'完成'+('（无运动）' if name in ['连接','读取','预检','规划回起点'] else ''))

    def show_joints(self,data):
        q=data.get('state',{}).get('joint',[])
        self.joint_label.setText('当前关节角（°）：'+'  '.join(f'J{i+1}={v:.3f}' for i,v in enumerate(q)))

    def failure(self,name,error):
        self.service.invalidate();self.confirm.setChecked(False)
        self.progress.setText(name+'失败，执行授权/回起点计划已失效：'+error.splitlines()[0][:180])
        self.append(name+'失败：'+error)

    def connect_arm(self):
        try:self.configure()
        except Exception as exc:self.failure('配置',str(exc));return
        self.submit('连接',self.service.connect)

    def choose(self):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'导入独立审核程序',str(self.config_path.parent),'JSON (*.json)')
        if path:self.import_path(path)

    def import_path(self,path):
        self.confirm.setChecked(False);self.identity_confirm.setChecked(False);self.path.setText(str(path))
        self.air_confirm.setChecked(False)
        try:
            summary=self.service.import_program(path)
            self.air_confirm.setVisible(summary['air_run_only'])
            return_supported=summary['air_run_only'] and not self.service.program.get('movement_kind')
            self.plan_start_btn.setVisible(return_supported);self.move_start_btn.setVisible(return_supported)
            self.speed.setMaximum(100)
            self.speed_label.setText('API速度 %（1–100，直接采用页面设置）')
            self.scope_label.setText(summary['display_name'])
            self.start_label.setText('轨迹起点（°）：'+'  '.join(f'J{i+1}={v:.3f}' for i,v in enumerate(summary['start_joint_deg'])))
            self.execute_btn.setText('执行45点空载回放' if return_supported else summary['display_name'])
            self.summary.setPlainText(json.dumps(summary,ensure_ascii=False,indent=2))
            self.append('已离线导入；未连接、未运动。核对审核信息后再预检。')
        except Exception as exc:
            self.air_confirm.setVisible(False)
            self.plan_start_btn.setVisible(False);self.move_start_btn.setVisible(False)
            self.scope_label.setText('此文件未通过真机执行要求；不能下发')
            self.start_label.setText('轨迹起点（°）：文件无效')
            self.execute_btn.setText('执行已导入轨迹')
            details='拒绝真机导入：'+str(exc)
            try:
                candidate=json.loads(Path(path).read_text(encoding='utf-8-sig'))
                if candidate.get('schema')=='cleanbot.trajectory_repair_audit.v1':
                    details+='\n\n候选/诊断文件可查看，但不能执行：\n'+json.dumps({
                        '状态':candidate['status'],
                        '保留的原接触点':candidate['original_point_count'],
                        '未通过点（段/点从1开始）':candidate['unresolved_points'],
                        '说明':candidate['limitations'],
                        '实测工具':candidate['tool_geometry_mm'],
                        '站位':candidate['base_xyyaw_mm_deg']},ensure_ascii=False,indent=2)
            except (OSError,ValueError,KeyError,TypeError):pass
            self.summary.setPlainText(details)
            if hasattr(self,'_capture_worker_failure'):
                self._capture_worker_failure('导入',{'exception_type':type(exc).__name__,
                    'message':str(exc),'traceback':traceback.format_exc()})
                self._diagnostic('IMPORT_FAILED','导入',reason=str(exc),
                    exception=self._worker_errors.pop('导入'),trigger=str(path))
            self.append('导入失败：'+str(exc))
        self.update_buttons()

    def precheck(self):
        # This button checks the FULL program's original start, not the separate
        # recovery program. Do not discard a valid recovery plan by checking the
        # intentionally different full-program start before returning to it.
        if self.service.start_return is not None:
            self.progress.setText('已有有效回起点计划：请直接授权并低速回起点；到位后再做45点预检。')
            self.append('未执行45点预检：请先低速回起点。回起点计划保留；未下发运动。')
            self.update_buttons();return
        try:self.configure()
        except Exception as exc:self.failure('配置',str(exc));return
        self.submit('预检',self.service.precheck)

    def execute(self):
        # A UI checkbox authorizes ONE run, not a persistent motion-enabled file.
        confirmed=self.confirm.isChecked();identified=self.identity_confirm.isChecked();self.confirm.setChecked(False)
        if not confirmed:return
        self.progress.setText('正在执行；请监控现场。软件停止不替代物理急停。')
        def operation():
            return self.service.execute(operator_confirmed=True,
                controller_identity_confirmed=identified,
                on_point=lambda phase,index,state:self.point_signal.emit(phase,index,state))
        # A QObject signal belongs to the window, so worker progress is queued.
        self.submit('执行',operation)

    def plan_start_return(self):
        self.confirm.setChecked(False)
        try:self.configure()
        except Exception as exc:self.failure('配置',str(exc));return
        self.progress.setText('正在独立模型中规划回起点；不下发真机运动。')
        self.submit('规划回起点',self.service.plan_start_return)

    def execute_start_return(self):
        confirmed=self.confirm.isChecked();identified=self.identity_confirm.isChecked()
        self.confirm.setChecked(False)
        if not confirmed or not identified:return
        self.progress.setText('低速回起点中（1%）；到位即停，不自动执行45点。')
        def operation():
            result=self.service.execute_start_return(operator_confirmed=True,
                controller_identity_confirmed=identified,
                on_point=lambda phase,index,state:self.point_signal.emit(phase,index,state))
            result['snapshot']=self.service.snapshot()
            return result
        self.submit('回起点',operation)

    point_signal=QtCore.pyqtSignal(str,int,object)

    def on_point(self,phase,index,state):
        self.progress.setText(f'{phase} · 第 {index+1} 个关节点已到位')

    def save(self):
        try:
            had_plan=self.service.start_return is not None
            self.configure()
            path,_=QtWidgets.QFileDialog.getSaveFileName(self,'另存为只读配置',str(self.config_path.parent/'gui_config.json'),'JSON (*.json)')
            if path:
                saved=replace(self.service.config,allow_motion=False,air_run_confirmed=False)
                Path(path).write_text(json.dumps(asdict(saved),ensure_ascii=False,indent=2),encoding='utf-8')
                self.append('已保存 '+path+'；allow_motion=false，GUI仍逐次确认运动')
                if had_plan and self.service.start_return is not None:
                    self.append('配置未变化，本次回起点计划保留。')
        except Exception as exc:self.failure('保存',str(exc))

    def closeEvent(self,event):
        if self.normal_busy or self.service.busy:
            self.append('任务未结束，拒绝关闭；请先停止并等待结束。紧急情况按物理急停。')
            event.ignore();return
        try:self.service.disconnect()
        except Exception as exc:self.append('断开失败：'+str(exc));event.ignore();return
        event.accept()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='config.json',type=Path)
    parser.add_argument('--program',type=Path)
    args=parser.parse_args(argv)
    app=QtWidgets.QApplication(sys.argv[:1]);app.setApplicationName('CleanBot Hardware')
    window=MainWindow(args.config,args.program)
    window.point_signal.connect(window.on_point)
    window.show();return app.exec_()


if __name__=='__main__':raise SystemExit(main())
