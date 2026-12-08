"""Full seven-page application under offscreen Qt with all hardware connections forbidden."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch
os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'d405_handeye'))
sys.path.insert(0,str(ROOT/'tests'))
from PyQt5 import QtCore,QtGui,QtWidgets
from PyQt5.QtCore import QPoint,QPointF,Qt
import config
from cleanbot_hardware.client import HardwareConfig
from dataclasses import asdict
from test_workflow import generated
from calib import trajectory_document as td
import numpy as np

app=QtWidgets.QApplication([])
if sys.platform=='win32':QtGui.QFontDatabase.addApplicationFont('C:/Windows/Fonts/msyh.ttc')
app.setFont(QtGui.QFont('Microsoft YaHei' if sys.platform=='win32' else 'Sans Serif',9))

def forbidden(*_a,**_kw):raise AssertionError('GUI test must never connect/power/move/open camera')
from robot.arm_client import ArmClient
for name in ('connect','power_on','power_off','movej','movel','movej_p'):setattr(ArmClient,name,forbidden)
from camera.local_d405 import LocalD405,LiveStream
for cls in (LocalD405,LiveStream):
    for name in ('open','start','grab'):
        if hasattr(cls,name):setattr(cls,name,forbidden)

with tempfile.TemporaryDirectory() as temp:
    root=Path(temp);original_root=config.ROOT_DIR
    os.environ['CLEANBOT_DIAGNOSTICS_ROOT']=str(root/'diagnostics')
    for name in dir(config):
        value=getattr(config,name)
        if isinstance(value,Path) and value.is_relative_to(original_root):
            setattr(config,name,root/value.relative_to(original_root))
    (root/'motion_data').mkdir()
    (root/'motion_data/config.json').write_text(json.dumps(asdict(HardwareConfig())))
    QtCore.QSettings.setDefaultFormat(QtCore.QSettings.IniFormat)
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat,QtCore.QSettings.UserScope,str(root/'settings'))
    from ui.main_window import MainWindow
    window=MainWindow();window.resize(1600,1050);window.show();app.processEvents()
    assert window.tabs.count()==7
    assert '⑤ 基准配准'==window.tabs.tabText(4)
    assert '⑥' in window.tabs.tabText(5) and '⑦' in window.tabs.tabText(6)
    assert not window.client.connected and window.trajectory_panel.service.client is None
    assert window.authoring_panel.pages.currentIndex()==1
    assert not window.authoring_panel.settings_btn.isChecked()
    assert not window.authoring_panel.pages.tabBar().isVisible()
    assert not window.trajectory_panel.compact.details.isVisible()
    # Even focused numeric controls and comboboxes must ignore wheel value changes.
    for w in (window.reference_panel.tcp_spins[2],window.trajectory_panel.window.speed,
              window.reference_panel.combo_orientation):
        w.setFocus();before=w.value() if hasattr(w,'value') else w.currentIndex()
        e=QtGui.QWheelEvent(QPointF(5,5),QPointF(5,5),QPoint(),QPoint(0,120),Qt.NoButton,Qt.NoModifier,
                            Qt.NoScrollPhase,False)
        app.sendEvent(w,e)
        after=w.value() if hasattr(w,'value') else w.currentIndex()
        assert before==after
    result,doc=generated()
    window._reference_registration={'T_base_from_reference':np.eye(4)}
    window._reference_data={'reference':{'xyz':np.array([[0,0,0],[1,0,0],[0,1,0]])}}
    window.authoring_panel.set_generated(result)
    def close_trace():
        dialog=QtWidgets.QApplication.activeModalWidget()
        assert dialog is not None
        assert 'T_flange_from_TCP' in dialog.findChild(QtWidgets.QPlainTextEdit).toPlainText()
        dialog.accept()
    QtCore.QTimer.singleShot(0,close_trace)
    window.authoring_panel.trace_btn.click()
    window.reference_panel.edit_output.setText(str(root/'export'))
    window.authoring_panel.editor.doc.checkpoint()
    window.authoring_panel.editor.doc.segments[0].xyz[1,0]+=.003
    window.authoring_panel.editor.refresh()
    path=window.authoring_panel.save_geometry()
    assert path and td.classify(td.read_json(path))=='flange_geometry'
    window.trajectory_panel.window.import_path(path)
    assert window.tabs.currentIndex()==5,'geometric imports must route to editor, not execute'
    assert window.trajectory_panel.service.program is None
    window.trajectory_panel.receive_geometry(path)
    assert not window.trajectory_panel.window.execute_btn.isEnabled()
    assert not window.trajectory_panel.window.plan_start_btn.isEnabled()
    window.trajectory_panel.compact.requested_speed.setValue(100)
    assert window.trajectory_panel.compact.requested_speed.value()==100
    assert not window.trajectory_panel.window.execute_btn.isEnabled(),'UI request must not bypass the execution policy'
    assert window.trajectory_panel.service.config.speed_percent==100,'API speed is applied exactly; no extra cap'
    window.trajectory_panel.compact.requested_speed.setValue(window.trajectory_panel.window.speed.value())
    # Idle feedback must not launch jobs or toggle all widgets every second.
    assert not hasattr(window.trajectory_panel,'_poll')
    for _ in range(30):
        window.trajectory_panel.update_feedback({'joint':[0]*7});window._sync_trajectory_ownership();app.processEvents()
    assert window.trajectory_panel.window.jobs==[]
    assert window.connection_panel.isEnabled()
    # Borrowing a shared handle must not lock calibration pages while idle.
    import threading
    class FakeSDK:
        def rm_create_robot_arm(self,*_):raise AssertionError('must not reconnect')
        def rm_delete_robot_arm(self):raise AssertionError('borrower must not disconnect SDK')
    window.client._arm=FakeSDK();window.client._address='192.168.200.1:8080'
    window._robot_info={'arm_dof':7,'arm_model':'RXR75II','force_type':'6FB'}
    window.trajectory_panel.sync_connection()
    assert window.trajectory_panel.service.client.arm is window.client._arm
    assert not window.trajectory_panel.owns_controller
    window._sync_trajectory_ownership();assert window.connection_panel.isEnabled()
    window.trajectory_panel.compact.confirm.setChecked(True)
    assert window.trajectory_panel.window.confirm.isChecked()
    assert window.trajectory_panel.window.identity_confirm.isChecked()
    assert window.trajectory_panel.window.station_confirm.isChecked()
    assert not window.trajectory_panel.service.prechecked,'one UI acknowledgement is not a precheck'
    assert all(not field.isVisible() for field in window.trajectory_panel.window.base),'duplicate Base fields must be hidden'
    window.trajectory_panel.service.prechecked=True
    window.trajectory_panel.window.confirm.setChecked(False)
    assert not window.trajectory_panel.compact.confirm.isChecked()
    assert window.trajectory_panel.service.prechecked,'consuming a run acknowledgement must not re-trigger parameter invalidation'
    window.trajectory_panel.service.invalidate()
    # Detailed reports are read-only, untruncated, and available while execution is disabled.
    board=window.trajectory_panel.window
    before=board.service.config
    board.compact.reasons_btn.click();board.compact.reasons_btn.click()
    assert board.service.config==before
    logs=list((root/'diagnostics').glob('*.jsonl'));assert logs
    records=[json.loads(line) for line in logs[0].read_text(encoding='utf-8').splitlines()]
    assert len([r for r in records if r['event']=='READ_ONLY_GATE_REPORT'])>=2
    assert records[-1]['context']['program_cap_source']=='no_program_loaded'
    assert records[-1]['context']['program_cap_percent'] is None
    # A disk failure must not replace/break GUI error handling or revoke state by itself.
    with patch('cleanbot_hardware.execution_diagnostics.persist',side_effect=OSError('simulated disk full')):
        board.explain_execution()
    assert '日志落盘失败' in board.log.toPlainText()
    assert board.service.config==before
    # Real QThread signal delivery preserves errno/type/full traceback, without hardware I/O.
    def simulated_failure():raise OSError(16,'simulated SDK resource busy')
    board.submit('诊断离线测试',simulated_failure)
    deadline=time.monotonic()+5
    while board.jobs and time.monotonic()<deadline:
        app.processEvents();time.sleep(.01)
    assert not board.jobs
    records=[json.loads(line) for line in logs[0].read_text(encoding='utf-8').splitlines()]
    error=next(r for r in records if r['event']=='OPERATION_FAILED' and r['action']=='诊断离线测试')
    assert error['exception']['errno']==16,error
    assert error['exception']['exception_type']=='OSError'
    assert 'simulated_failure' in error['exception']['traceback']
    assert 'simulated SDK resource busy' in board.compact._log.toPlainText()
    window.trajectory_panel.service.disconnect()
    window.client._arm=None;window.client._address=''
    window.tabs.setCurrentIndex(5);app.processEvents()
    assert window.grab().save(str(ROOT/'workflow_gui.png'))
    window.tabs.setCurrentIndex(6);app.processEvents()
    assert window.grab().save(str(ROOT/'execution_gui.png'))
    window.close();app.processEvents()
    assert not window.motion_worker.isRunning()
    from ui.lifecycle import dispose_closed_window
    dispose_closed_window(app,window)
print('7 tabs, wheel protection, geometry routing, idle stability, full diagnostics/worker traceback/disk failure, shutdown: PASS; no hardware I/O')
