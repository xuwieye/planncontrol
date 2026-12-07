"""Standalone force module, borrowing ① without a second SDK connection."""
import copy,json,threading,traceback
from dataclasses import replace
from pathlib import Path
from PyQt5 import QtCore,QtWidgets
import config
from cleanbot_hardware.client import HardwareConfig
from cleanbot_hardware.gui_service import GuiService
from cleanbot_hardware.shared_connection import SharedConnectionClient


class ForceService(GuiService):
    def __init__(self,config):
        super().__init__(config);self.force_cancel=threading.Event();self.force_action=None

    def stop_force_task(self):
        self.force_cancel.set();self.cancel_force_capture()
        if self.force_action in ('calibration','wiping') and self.client is not None:
            methods=('rm_stop_set_force_sensor','rm_set_arm_stop') if self.force_action=='calibration' else ('rm_stop_force_position','rm_set_arm_stop')
            from cleanbot_hardware.client import check,RobotError
            errors=[]
            for name in methods:
                try:
                    with self.client.lock:check(getattr(self.client.require(),name)(),name)
                except Exception as error:errors.append(str(error))
            if errors:raise RobotError('; '.join(errors))
        return {'stopped_or_cancel_requested':True}


class ForceTaskThread(QtCore.QThread):
    """Run Python work without a QObject owned/deleted by the worker thread.

    PyQt's worker.deleteLater can hold Qt's connection mutex while acquiring
    the GIL in disconnectNotify. The GUI can simultaneously hold the GIL and
    emit a scrollbar signal while appending a result, deadlocking both threads.
    This QThread object stays in the GUI thread and is deleted there after run.
    """
    succeeded=QtCore.pyqtSignal(str,object)
    failed=QtCore.pyqtSignal(str,str)
    failed_detail=QtCore.pyqtSignal(str,object)

    def __init__(self,name,operation,*,stop=False,parent=None):
        super().__init__(parent);self.name=name;self.operation=operation;self.stop_task=stop
        self.setObjectName('ForceTask:'+name)

    def run(self):
        try:result=self.operation()
        except Exception as error:
            self.failed_detail.emit(self.name,dict(exception_type=type(error).__name__,
                exception_module=type(error).__module__,message=str(error),
                code=getattr(error,'code',None),errno=getattr(error,'errno',None),traceback=traceback.format_exc()))
            self.failed.emit(self.name,str(error))
        else:self.succeeded.emit(self.name,result)


class ForceTaskController(QtCore.QObject):
    real_force_sample=QtCore.pyqtSignal(object)

    def __init__(self,panel):
        super().__init__(panel);self.panel=panel;self.host=panel.host;self.normal_busy=False;self.jobs=[]
        root=Path(config.ROOT_DIR)/'motion_data'
        self.service=ForceService(HardwareConfig.load(root/'config.json'))
        self.service.data_root=root
        self.service.settings=copy.deepcopy(self.host.trajectory_panel.service.settings)
        self._shared_arm=None
        self.callbacks={}

    def invalidate(self):self.service.invalidate()

    def accept_feedback(self,state):
        self.host.trajectory_panel.update_feedback(state)

    def submit(self,name,operation,callback=None,action=None,stop=False):
        if (self.normal_busy or self.jobs) and not stop:return None
        if not stop and name not in ('真实补偿验证','擦拭准备','辨识工具重量重心'):
            reason=self.panel.can_acquire()
            if reason:self.failure(name,reason);return None
        if not stop:self.service.force_cancel.clear();self.service.force_action=action
        self.callbacks[name]=callback
        thread=ForceTaskThread(name,operation,stop=stop,parent=self)
        thread.succeeded.connect(self.success,QtCore.Qt.QueuedConnection)
        thread.failed.connect(self.failure,QtCore.Qt.QueuedConnection)
        thread.failed_detail.connect(self.failure_detail,QtCore.Qt.QueuedConnection)
        thread.finished.connect(self.finished,QtCore.Qt.QueuedConnection)
        self.jobs.append(thread)
        if not stop:self.normal_busy=True
        self.host.log('INFO','⑦ '+name+'开始')
        self.host._sync_trajectory_ownership();thread.start();return thread

    @QtCore.pyqtSlot()
    def finished(self):
        thread=self.sender()
        if thread not in self.jobs:return
        self.jobs.remove(thread)
        if not thread.stop_task:self.normal_busy=False;self.service.force_action=None
        thread.operation=None;thread.deleteLater()
        self.panel.sync_source();self.host._sync_trajectory_ownership()

    @QtCore.pyqtSlot(str,object)
    def failure_detail(self,name,data):
        try:
            from cleanbot_hardware.force_calibration import archive
            path=archive(self.service.data_root,'task_failed',dict(operation=name,exception=data))
            self.panel.log.appendPlainText('详细失败日志：'+path)
        except Exception as error:self.panel.log.appendPlainText('失败日志保存失败：'+str(error))
        self.host.log('ERROR','⑦ '+name+'详细原因：'+json.dumps(data,ensure_ascii=False))

    @QtCore.pyqtSlot(str,str)
    def failure(self,name,error):
        self.callbacks.pop(name,None)
        self.panel.content.status.setText(name+'失败：'+str(error))
        self.panel.content.visual.real_panel.failed(str(error))
        self.panel.log.appendPlainText(name+'失败：'+str(error))
        self.host.log('ERROR','⑦ '+name+'失败：'+str(error))

    @QtCore.pyqtSlot(str,object)
    def success(self,name,data):
        callback=self.callbacks.pop(name,None)
        if name=='擦拭准备':
            data=dict(data);preview=data.pop('visualization',None)
            text='擦拭准备方案已保存（不可执行）：'+data['path']
            self.panel.content.status.setText(text)
            if preview is not None:self.panel.content.accept_preview(preview)
        elif name in ('真实六维力采集','真实补偿验证'):
            self.panel.content.visual.real_panel.completed(data)
            text=name+'完成：'+data['report_path']
            if name=='真实补偿验证':self.panel.calibration.accept_validation(data)
        else:text=name+'完成（详情见报告）'
        if callback is not None:
            try:callback(data)
            except Exception as error:self.failure(name,'结果显示失败：'+str(error));return
        self.panel.log.appendPlainText(text+'\n'+json.dumps(data,ensure_ascii=False,indent=2))
        self.host.log('INFO','⑦ '+text)

    def sync_connection(self):
        owner=self.host.client;arm=owner._arm if owner.connected else None
        if arm is self._shared_arm:return
        if self.service.client is not None:self.service.client.disconnect()
        self.service.client=None;self._shared_arm=arm
        if arm is not None:
            ip,port=owner.address.rsplit(':',1)
            self.service.config=replace(self.service.config,ip=ip,port=int(port),allow_motion=False)
            client=SharedConnectionClient(self.service.config,owner,self.host._robot_info)
            try:client.connect()
            except Exception as error:self.failure('共享连接校验',error);return
            self.service.client=client


class ForceControlPanel(QtWidgets.QWidget):
    def __init__(self,host):
        super().__init__(host);self.host=host;self.panel=self
        self.window=ForceTaskController(self);self.service=self.window.service
        layout=QtWidgets.QVBoxLayout(self);layout.setContentsMargins(4,4,4,4)
        notice=QtWidgets.QLabel('⑦ 力控与传感器标定 · 复用①连接；真实六维力采集、标定补偿、轨迹参考集中在本页。⑧负责真机执行。')
        notice.setWordWrap(True);layout.addWidget(notice)
        self.stop_btn=QtWidgets.QPushButton('停止当前标定 / 力控 / 采集')
        self.stop_btn.clicked.connect(self.request_stop);layout.addWidget(self.stop_btn)
        from .force_wiping_dialog import ForceWipingPanel
        self.content=ForceWipingPanel(self);layout.addWidget(self.content,1)
        from .force_calibration_panel import ForceCalibrationPanel
        self.calibration=ForceCalibrationPanel(self)
        self.content.visual.tabs.addTab(self.calibration,'真实标定 / 工具重力补偿配置')
        self.content.visual.tabs.setCurrentIndex(2)
        self.log=QtWidgets.QPlainTextEdit();self.log.setReadOnly(True);self.log.setMaximumHeight(110)
        self.log.setPlaceholderText('⑦力控任务与结果日志');layout.addWidget(self.log)
        host.trajectory_panel.window.program_changed.connect(self.sync_source)
        self._source_identity=None;self.sync_source()
        QtCore.QTimer.singleShot(0,self.refresh)

    @property
    def owns_controller(self):return self.window.normal_busy or self.service.busy or bool(self.window.jobs)

    def can_acquire(self):
        if self.host.trajectory_panel.owns_controller:return '⑧真机执行/规划任务尚未结束'
        if not self.host.client.connected:return '请先在①连接机械臂；⑦不新建连接'
        if self.host._robot_pending:return '①机械臂命令尚未结束'
        if self.host._dragging:return '请先停止拖动示教'
        for name in ('_capture_worker','_stitch_worker'):
            worker=getattr(self.host,name,None)
            if worker is not None and worker.isRunning():return '采集/拼接任务尚未结束'
        return ''

    def sync_source(self):
        source=self.host.trajectory_panel.service;identity=(source.path,source.digest)
        if identity==self._source_identity:return
        self.content.visual.clear_reference('源轨迹已改变；旧力控方案已失效，请重新生成。')
        self.content.export_btn.setEnabled(False)
        if self.owns_controller:return
        self._source_identity=identity
        self.service.path,self.service.digest=source.path,source.digest
        self.service.program=copy.deepcopy(source.program)
        self.service.settings=copy.deepcopy(source.settings)
        self.service.invalidate();self.content.sync_source()
        if hasattr(self,'calibration'):self.calibration.sync_source()

    def sync_connection(self):self.window.sync_connection();self.refresh()

    def refresh(self):
        real=self.content.visual.real_panel
        idle=not self.owns_controller
        real.start_btn.setEnabled(idle and not self.can_acquire() and self.service.client is not None)
        real.verify_btn.setEnabled(idle)
        real.stop_btn.setEnabled(real.collecting)
        self.content.export_btn.setEnabled(idle and self.service.program is not None and
            self.service.program.get('schema')=='cleanbot.editor_joint_program.v1')
        self.calibration.refresh()
        for w in (self.content.force,self.content.sign,self.content.measured_sign,self.content.adaptive,self.content.axis_profile,self.content.normal_speed,
                  self.content.angular_speed,self.content.phases):w.setEnabled(not self.host.controller_owned)
        self.content.refresh_mode_controls()
        self.stop_btn.setEnabled(self.owns_controller or self.host.trajectory_panel.owns_controller)

    def request_stop(self):
        if self.host.trajectory_panel.owns_controller:
            self.host.trajectory_panel.request_stop();return
        self.service.force_cancel.set();self.service.cancel_force_capture()
        if self.service.force_action in ('calibration','wiping'):
            self.window.submit('停止力控/标定',self.service.stop_force_task,stop=True)
        self.host.log('INFO','⑦已请求停止当前任务；等待SDK返回')

    def shutdown(self):
        if not self.content.visual.real_panel.close_import():return False
        if self.service.capturing_force:
            self.request_stop();return False
        if self.owns_controller or self.window.jobs:
            self.host.log('INFO','⑦后台任务未结束，请等待后关闭');return False
        # The host may still refuse closure because another module is busy.
        # Keep the borrowed reference valid until the host closes its owner.
        return True
