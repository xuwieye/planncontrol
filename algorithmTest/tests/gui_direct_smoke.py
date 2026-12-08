"""Simplified ⑦ click path with a mock SDK. No actual device/camera connection."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import time
from unittest.mock import patch
os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from test_editor_handoff import fixture
from test_connected_exact import bundle as multi_bundle
from test_api_speed_and_trace import SDK,program as legacy_fixture
from test_runtime_entry import EntryBackend
from cleanbot_hardware.editor_program import export
from cleanbot_hardware.client import HardwareConfig
from PyQt5 import QtCore,QtGui,QtWidgets
import config
from robot.arm_client import ArmClient
def forbidden(*_a,**_kw):raise AssertionError('Real connection/power/motion forbidden in GUI test')
socket.create_connection=forbidden
for name in ('connect','power_on','power_off','movej','movel','movej_p'):setattr(ArmClient,name,forbidden)
app=QtWidgets.QApplication([])
if sys.platform=='win32':QtGui.QFontDatabase.addApplicationFont('C:/Windows/Fonts/msyh.ttc')
app.setFont(QtGui.QFont('Microsoft YaHei' if sys.platform=='win32' else 'Sans Serif',9))

def wait_idle(w):
    deadline=time.monotonic()+8
    while w.jobs and time.monotonic()<deadline:app.processEvents();time.sleep(.01)
    assert not w.jobs,'GUI workers did not finish'

with tempfile.TemporaryDirectory() as temp:
    root=Path(temp);data,report_path,report=fixture(root);bundle=export(report_path,data)
    shutil.copytree(data,root/'motion_data')
    (root/'motion_data/config.json').write_text(json.dumps(asdict(HardwareConfig(poll_s=.001))))
    # Even when an old valid test file exists, startup must not load/select it.
    (root/'motion_data/air_run_45_keypoints.json').write_text(json.dumps(legacy_fixture()))
    os.environ['CLEANBOT_DIAGNOSTICS_ROOT']=str(root/'logs');original=config.ROOT_DIR
    for name in dir(config):
        value=getattr(config,name)
        if isinstance(value,Path) and value.is_relative_to(original):setattr(config,name,root/value.relative_to(original))
    QtCore.QSettings.setDefaultFormat(QtCore.QSettings.IniFormat)
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat,QtCore.QSettings.UserScope,str(root/'settings'))
    from ui.main_window import MainWindow
    window=MainWindow();window.resize(1600,1000);window.show();window.tabs.setCurrentIndex(6);app.processEvents()
    panel=window.trajectory_panel;w=panel.window;ui=panel.compact
    assert panel.service.program is None
    assert not any(b.isVisible() for b in (ui.details_btn,ui.details,ui.prepare_btn,ui.reasons_btn,ui.parameters,w.keypoints_btn,w.dense_btn,w.operator_btn))
    ui._details(True);assert not ui.details.isVisible()
    # Reproduce the screenshot: selecting the report resolves its exact bundle,
    # not a generic raw-program refusal and never a motion/precheck request.
    original_report=report_path.read_bytes();original_bundle=bundle.read_bytes()
    w.import_path(report_path);ui.requested_speed.setValue(30);app.processEvents()
    assert panel.service.path==bundle.resolve() and w.path.text()==str(bundle.resolve())
    assert report_path.read_bytes()==original_report and bundle.read_bytes()==original_bundle
    assert '已识别IK报告' in ui._log.toPlainText()
    assert panel.service.program and not w.execute_btn.isEnabled()
    sdk=SDK();sdk.q=report['seed_joint_deg'].copy()
    sdk.rm_get_joint_degree=lambda:(0,sdk.q.copy())
    sdk.rm_get_joint_max_speed=lambda:(0,[100]*7);sdk.rm_get_joint_max_acc=lambda:(0,[100]*7)
    sdk.rm_create_robot_arm=sdk.rm_delete_robot_arm=forbidden
    window.client._arm=sdk;window.client._address='192.168.200.1:8080'
    window._robot_info={'arm_dof':7,'arm_model':'RXR75II','force_type':'6FB'}
    panel.sync_connection();app.processEvents()
    assert not sdk.calls,'import, speed editing and borrowing a handle must not move'
    ui.confirm.setChecked(True);app.processEvents()
    assert w.execute_btn.isEnabled() and not panel.service.prechecked
    w.execute_btn.click();app.processEvents()
    assert w.normal_busy and not ui.confirm.isChecked()
    assert w.stop_btn.isEnabled() and not ui.requested_speed.isEnabled()
    wait_idle(w)
    moves=[c for c in sdk.calls if c[0]!='stop']
    assert [c[0] for c in moves]==[r['joint_deg'] for r in report['rows']]
    assert all(c[1]==30 for c in moves) and not panel.service.prechecked
    assert not w.execute_btn.isEnabled() and not ui.confirm.isChecked()
    # Speed changes revoke authorization. A fresh click runs fresh preflight.
    ui.confirm.setChecked(True);ui.requested_speed.setValue(25);app.processEvents()
    assert not ui.confirm.isChecked() and not w.execute_btn.isEnabled()
    # A changed start is not rejected just for differing from the old seed:
    # audit current->first and preserve all original targets. Mock backend only.
    sdk.q[0]+=5;backend=EntryBackend();ui.confirm.setChecked(True)
    with patch('calib.geometry_ik_audit.OfficialBackend',return_value=backend):
        w.execute_btn.click();wait_idle(w)
    moves=[c for c in sdk.calls if c[0]!='stop']
    assert len(moves)==2*len(report['rows']) and len(backend.edges)==1
    assert '当前姿态→首点进场检查' in ui._log.toPlainText()
    assert not ui.confirm.isChecked()
    # A rejected new entry remains stopped, with the actual model failure logged.
    sdk.q[0]+=5;backend=EntryBackend();backend.failure='mock entry tool collision'
    ui.confirm.setChecked(True)
    with patch('calib.geometry_ik_audit.OfficialBackend',return_value=backend):
        w.execute_btn.click();wait_idle(w)
    assert len([c for c in sdk.calls if c[0]!='stop'])==len(moves)
    assert 'mock entry tool collision' in ui._log.toPlainText() and not ui.confirm.isChecked()
    # A failed report import revokes the old program instead of leaving stale
    # executable targets/authorization behind an error message.
    ui.confirm.setChecked(True)
    failed=dict(report,geometric_checks_passed=False,failures=[{'reason':'mock failed edge'}])
    bad=root/'failed_report.json';bad.write_text(json.dumps(failed),encoding='utf-8')
    w.import_path(bad);app.processEvents()
    assert panel.service.program is None and panel.service.path is None
    assert not ui.confirm.isChecked() and not w.execute_btn.isEnabled()
    assert '检查未通过' in ui._log.toPlainText()
    assert len([c for c in sdk.calls if c[0]!='stop'])==len(moves)
    # Missing/malformed next imports must revoke a valid previous program too.
    w.import_path(report_path);ui.confirm.setChecked(True)
    w.import_path(root/'missing.json');app.processEvents()
    assert panel.service.program is None and not w.execute_btn.isEnabled() and not ui.confirm.isChecked()
    w.import_path(bundle.parent/'ik_report.json');app.processEvents()
    assert panel.service.path==bundle.resolve() and not ui.confirm.isChecked()
    assert not panel.service.prechecked and len([c for c in sdk.calls if c[0]!='stop'])==len(moves)
    # Keep ordinary single-phase selection separate from the force contact phase.
    alternate=root/'multi';alternate.mkdir();trajectory,seed=multi_bundle(alternate,counts=(4,3,2))
    w.import_path(trajectory);app.processEvents()
    normal=ui.execution_phase;force=ui.force_controls.phase
    assert normal.count()==4 and normal.currentIndex()==0 and force.count()==3
    force.setCurrentIndex(0);ui.confirm.setChecked(True);app.processEvents()
    normal.setCurrentIndex(normal.findData(1));app.processEvents()
    assert force.currentData()==0 and panel.service.execution_phase_index==1
    assert not ui.confirm.isChecked() and not w.execute_btn.isEnabled() and '第 2 段' in w.execute_btn.text()
    sdk.q=seed.copy();backend=EntryBackend();ui.confirm.setChecked(True);app.processEvents()
    with patch('calib.geometry_ik_audit.OfficialBackend',return_value=backend):
        w.execute_btn.click();assert not normal.isEnabled();wait_idle(w)
    phase=panel.service.program['phases'][1]
    selected_moves=[c[0] for c in sdk.calls if c[0]!='stop'][len(moves):]
    assert selected_moves==phase['waypoints_deg']
    assert backend.edges==[(seed,selected_moves[0])] and '第 2 段' in w.progress.text()
    w.import_path(trajectory);app.processEvents()
    assert normal.currentIndex()==0 and panel.service.execution_phase_index is None
    panel.service.disconnect();window.client._arm=None;window.client._address=''
    panel.sync_connection();w.progress.setText('离线界面验证：模拟设备已释放，未连接或驱动真实机械臂。')
    app.processEvents();assert window.grab().save(str(ROOT/'direct_execution_gui.png'))
    window.close();app.processEvents()
    from ui.lifecycle import dispose_closed_window
    dispose_closed_window(app,window)
print('Simplified ⑦: exact report/bundle import, failed import revokes old program, no implicit motion, one-click auto-preflight, exact mock MoveJ, single-use authorization, shutdown: PASS')
