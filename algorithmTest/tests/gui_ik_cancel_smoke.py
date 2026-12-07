"""Real mouse click cancels active IK while its page is reserved; no robot IO."""
from dataclasses import asdict
import json,os,shutil,sys,tempfile,threading,time
from pathlib import Path
from unittest.mock import patch
os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from PyQt5 import QtCore,QtWidgets,QtTest
import config
from cleanbot_hardware.client import HardwareConfig
from test_editor_handoff import fixture
from robot.arm_client import ArmClient

def forbidden(*a,**kw):raise AssertionError('Cancel UI test cannot connect or move')
for name in ('connect','power_on','power_off','movej','movel','movej_p','get_state'):setattr(ArmClient,name,forbidden)
app=QtWidgets.QApplication([])
with tempfile.TemporaryDirectory() as temp:
    root=Path(temp);models,report_path,report=fixture(root);shutil.copytree(models,root/'motion_data')
    (root/'motion_data/config.json').write_text(json.dumps(asdict(HardwareConfig())))
    os.environ['CLEANBOT_DIAGNOSTICS_ROOT']=str(root/'logs');original=config.ROOT_DIR
    for name in dir(config):
        value=getattr(config,name)
        if isinstance(value,Path) and value.is_relative_to(original):setattr(config,name,root/value.relative_to(original))
    QtCore.QSettings.setDefaultFormat(QtCore.QSettings.IniFormat)
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat,QtCore.QSettings.UserScope,str(root/'settings'))
    from ui.main_window import MainWindow
    window=MainWindow();window.resize(1600,1000);window.show();app.processEvents()
    author=window.authoring_panel;author.import_path(Path(report['source']));author.reference.edit_output.setText(str(root/'exports'))
    window.tabs.setCurrentIndex(5);author.ik_toggle.setChecked(True);app.processEvents();ik=author.ik_panel
    ticks=[];timer=QtCore.QTimer();timer.setInterval(15);timer.timeout.connect(lambda:ticks.append(time.monotonic()));timer.start()
    clicked_latencies=[]
    # Repeat to cover the cached ownership state and a second-run lifecycle.
    for repeat in range(2):
        entered=threading.Event();release=threading.Event()
        def blocked_offline_call(path,data_root,settings,seed,output,progress=None,cancel=None,options=None):
            entered.set()
            while not release.wait(.01):
                if cancel():
                    # A native SDK call already in flight cannot be forcibly killed.
                    # Keep it alive briefly to verify feedback is not overwritten.
                    progress(20,'queued old progress should not overwrite cancellation')
            if cancel():raise ValueError('离线逆解已取消，未发送运动')
            raise AssertionError('Mouse click did not request cancellation')
        with patch('calib.geometry_ik_audit.audit_geometry',side_effect=blocked_offline_call):
            ik.start();deadline=time.monotonic()+3
            while not entered.is_set() and time.monotonic()<deadline:app.processEvents();time.sleep(.005)
            assert entered.is_set() and ik.worker is not None
            window._sync_trajectory_ownership();app.processEvents()
            assert author.isEnabled() and ik.isEnabled() and ik.cancel_btn.isEnabled()
            assert not author.pages.isEnabled() and not author.open_btn.isEnabled()
            assert not author.display_role.isEnabled() and not author.ik_toggle.isEnabled()
            assert not window.connection_panel.isEnabled() and not window.capture_panel.isEnabled()
            assert not window.trajectory_panel.window.execute_btn.isEnabled()
            assert not ik.seed_fields[0].isEnabled() and not ik.solve_btn.isEnabled()
            ik.scroll.ensureWidgetVisible(ik.cancel_btn);app.processEvents()
            count=len(ticks);start=time.monotonic()
            QtTest.QTest.mouseClick(ik.cancel_btn,QtCore.Qt.LeftButton)
            assert ik.worker.isInterruptionRequested(), 'Actual button click was blocked by an ancestor'
            assert not ik.cancel_btn.isEnabled() and '正在取消' in ik.cancel_btn.text()
            until=time.monotonic()+.12
            while time.monotonic()<until:app.processEvents();time.sleep(.005)
            assert '正在取消' in ik.status.text() and len(ticks)>count
            release.set();deadline=time.monotonic()+3
            while ik.worker is not None and time.monotonic()<deadline:app.processEvents();time.sleep(.005)
            latency=time.monotonic()-start;clicked_latencies.append(latency)
            assert ik.worker is None and latency<1.
            assert not window.trajectory_panel.window.normal_busy
            assert author.pages.isEnabled() and author.open_btn.isEnabled() and author.display_role.isEnabled()
            assert ik.solve_btn.isEnabled() and not ik.cancel_btn.isEnabled()
            assert ik.cancel_btn.text()=='取消计算' and '已取消' in ik.status.text()
            assert window.connection_panel.isEnabled() and window.capture_panel.isEnabled()
            assert window.trajectory_panel.service.program is None and ik._result_signature is None
    # A real execution reservation still disables all of ⑥ when it is not the IK owner.
    window.trajectory_panel.window.normal_busy=True;window._sync_trajectory_ownership()
    assert not author.isEnabled()
    window.trajectory_panel.window.normal_busy=False;window._sync_trajectory_ownership();assert author.isEnabled()
    assert window.grab().save(str(ROOT/'ik_cancel_gui.png'))
    timer.stop();window.close();app.processEvents()
    from ui.lifecycle import dispose_closed_window
    dispose_closed_window(app,window)
print('Two real Cancel mouse clicks, queued-progress suppression, UI heartbeat/cleanup, editing and execution gates preserved: PASS',clicked_latencies)
