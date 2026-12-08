"""⑦ configurable blend/click/persistence with mocked queue; no device I/O."""
from dataclasses import asdict
import json,os,shutil,socket,sys,tempfile,time
from pathlib import Path
os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from test_connected_exact import bundle,QueueSDK
from cleanbot_hardware.client import HardwareConfig
from robot.arm_client import ArmClient
from PyQt5 import QtCore,QtGui,QtWidgets
import config

def forbidden(*a,**kw):raise AssertionError('Connected GUI test must not access real devices')
socket.create_connection=forbidden
for method in ('connect','get_state','power_on','power_off','movej','movel','movej_p'):
    setattr(ArmClient,method,forbidden)
app=QtWidgets.QApplication([])
if sys.platform=='win32':
    QtGui.QFontDatabase.addApplicationFont('C:/Windows/Fonts/msyh.ttc')
    app.setFont(QtGui.QFont('Microsoft YaHei',9))
with tempfile.TemporaryDirectory() as temp:
    root=Path(temp);fixture=root/'fixture';fixture.mkdir();path,seed=bundle(fixture)
    shutil.copytree(fixture/'data',root/'motion_data')
    (root/'motion_data/config.json').write_text(json.dumps(asdict(HardwareConfig(poll_s=.001))))
    original=config.ROOT_DIR;os.environ['CLEANBOT_DIAGNOSTICS_ROOT']=str(root/'logs')
    for name in dir(config):
        value=getattr(config,name)
        if isinstance(value,Path) and value.is_relative_to(original):setattr(config,name,root/value.relative_to(original))
    QtCore.QSettings.setDefaultFormat(QtCore.QSettings.IniFormat)
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat,QtCore.QSettings.UserScope,str(root/'settings'))
    from ui.main_window import MainWindow
    window=MainWindow();window.resize(1800,1200);window.show();window.tabs.setCurrentIndex(6);app.processEvents()
    panel=window.trajectory_panel;w=panel.window;ui=panel.compact
    assert panel.service.client is None and not panel.service.program
    assert ui.blend_percent.value()==0 and not ui.blend_percent.isEnabled()
    assert ui.lookahead.value()==0 and not ui.lookahead.isEnabled()
    w.import_path(path);sdk=QueueSDK();sdk.q=seed.copy()
    sdk.rm_create_robot_arm=sdk.rm_delete_robot_arm=forbidden
    window.client._arm=sdk;window.client._address='192.168.200.1:8080'
    window._robot_info={'arm_dof':7,'arm_model':'RXR75II','force_type':'6FB'}
    panel.sync_connection();app.processEvents()
    ui.confirm.setChecked(True)
    ui.motion_mode.setCurrentIndex(ui.motion_mode.findData('connected_exact'));app.processEvents()
    assert panel.service.config.execution_mode=='connected_exact'
    assert ui.blend_percent.isEnabled()
    assert ui.lookahead.isEnabled()
    assert not ui.confirm.isChecked() and not sdk.calls
    assert ui.live_view.motion_note.isVisible() and '未逐点实测' in ui.live_view.motion_note.text()
    ui.requested_speed.setValue(30);ui.confirm.setChecked(True);app.processEvents()
    w.execute_btn.click();app.processEvents()
    assert w.normal_busy and not ui.motion_mode.isEnabled() and not ui.confirm.isChecked()
    deadline=time.monotonic()+12
    while w.jobs and time.monotonic()<deadline:app.processEvents();time.sleep(.005)
    assert not w.jobs,'Connected-mode worker did not finish'
    expected=[q for phase in panel.service.program['phases'] for q in phase['waypoints_deg']]
    assert [move[0] for move in sdk.moves]==expected
    assert all(move[1]==30 and move[2]==0 for move in sdk.moves)
    assert [move[3] for move in sdk.moves]==[0,1,1,1,1,0,0,1,0]
    assert ui.live_view.canvas.reached=={('segment_1',0),('segment_1',5),('segment_2',0),('segment_2',2)}
    assert not w.execute_btn.isEnabled() and not panel.service.config.allow_motion
    assert not ui.confirm.isChecked() and not panel.service.client._connection_queue_pending
    # Editing r changes no SDK state, revokes this run's confirmation, survives
    # reopening, and is routed only to connected interior commands.
    calls_before=len(sdk.calls);ui.confirm.setChecked(True);ui.blend_percent.setValue(25);app.processEvents()
    assert not ui.confirm.isChecked() and len(sdk.calls)==calls_before
    assert panel.service.config.blend_percent==25 and '略过' in ui.motion_note.text()
    ui.blend_percent.setFocus()
    wheel=QtGui.QWheelEvent(QtCore.QPointF(4,4),QtCore.QPointF(4,4),QtCore.QPoint(),QtCore.QPoint(0,120),
        QtCore.Qt.NoButton,QtCore.Qt.NoModifier,QtCore.Qt.NoScrollPhase,False)
    app.sendEvent(ui.blend_percent,wheel);assert ui.blend_percent.value()==25
    sdk.moves.clear();ui.confirm.setChecked(True);w.execute_btn.click();app.processEvents()
    assert not ui.blend_percent.isEnabled()
    deadline=time.monotonic()+12
    while w.jobs and time.monotonic()<deadline:app.processEvents();time.sleep(.005)
    assert not w.jobs and [m[0] for m in sdk.moves]==expected
    assert [m[2] for m in sdk.moves]==[0,25,25,25,25,0,0,25,0]
    assert panel.service.client.last_connected_summary['blend_r']==25
    assert '交融r申请=25%' in ui._log.toPlainText()
    calls_before=len(sdk.calls);ui.confirm.setChecked(True);ui.lookahead.setValue(5.5);app.processEvents()
    assert not ui.confirm.isChecked() and len(sdk.calls)==calls_before
    assert panel.service.config.lookahead_s==5.5
    ui.lookahead.setFocus()
    wheel=QtGui.QWheelEvent(QtCore.QPointF(4,4),QtCore.QPointF(4,4),QtCore.QPoint(),QtCore.QPoint(0,120),
        QtCore.Qt.NoButton,QtCore.Qt.NoModifier,QtCore.Qt.NoScrollPhase,False)
    app.sendEvent(ui.lookahead,wheel);assert ui.lookahead.value()==5.5
    sdk.moves.clear();ui.confirm.setChecked(True);w.execute_btn.click();app.processEvents()
    assert not ui.lookahead.isEnabled()
    deadline=time.monotonic()+12
    while w.jobs and time.monotonic()<deadline:app.processEvents();time.sleep(.005)
    assert not w.jobs and [m[0] for m in sdk.moves]==expected
    assert panel.service.client.last_connected_summary['lookahead_requested_s']==5.5
    assert '预规划窗口：5.5s' in ui._log.toPlainText()
    ui.execution_preferences.sync()
    assert ui.execution_preferences.value('execution/blend_percent',type=int)==25, (
        ui.execution_preferences.value('execution/blend_percent'),ui.execution_preferences.status(),
        ui.execution_preferences.fileName())
    app.processEvents();assert window.grab().save(str(ROOT/'connected_exact_gui.png'))
    window.client._arm=None;panel.sync_connection();window.close();app.processEvents()
    from ui.lifecycle import dispose_closed_window
    dispose_closed_window(app,window)
    reopened=MainWindow();reopened.show();app.processEvents()
    assert reopened.trajectory_panel.compact.blend_percent.value()==25, (
        reopened.trajectory_panel.compact.blend_percent.value(),
        reopened.trajectory_panel.compact.execution_preferences.value('execution/blend_percent'),
        reopened.trajectory_panel.compact.execution_preferences.fileName())
    assert reopened.trajectory_panel.service.config.blend_percent==25
    assert reopened.trajectory_panel.compact.lookahead.value()==5.5
    assert reopened.trajectory_panel.service.config.lookahead_s==5.5
    assert reopened.trajectory_panel.service.client is None and reopened.trajectory_panel.service.program is None
    reopened.close();app.processEvents();dispose_closed_window(app,reopened)
print('Connected GUI: r0 compatibility, configurable r passed to interior commands only, original targets, no I/O on edit, authorization revoked, wheel blocked, preference restored, endpoint verification: PASS')
