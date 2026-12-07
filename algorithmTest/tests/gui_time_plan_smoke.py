"""Native ⑦ time-plan action leaves current execution and all q unchanged."""
from dataclasses import asdict
import json,os,shutil,socket,sys,tempfile,time
from pathlib import Path
os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from test_connected_exact import bundle,QueueSDK
from cleanbot_hardware.client import HardwareConfig
from robot.arm_client import ArmClient
from PyQt5 import QtCore,QtWidgets
import config


def forbidden(*a,**kw):raise AssertionError('No physical device I/O permitted')
socket.create_connection=forbidden
for method in ('connect','get_state','power_on','power_off','movej','movel','movej_p'):
    setattr(ArmClient,method,forbidden)
app=QtWidgets.QApplication([])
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
    panel=window.trajectory_panel;w=panel.window;ui=panel.compact;w.import_path(path)
    raw=path.read_bytes();sdk=QueueSDK();sdk.q=seed.copy();window.client._arm=sdk
    window.client._address='192.168.200.1:8080';window._robot_info={'arm_dof':7,'arm_model':'RXR75II','force_type':'6FB'}
    panel.sync_connection();app.processEvents()
    ui.requested_speed.setValue(30);ui.confirm.setChecked(True);app.processEvents()
    assert ui.time_plan_btn.isEnabled()
    ui.time_plan_btn.click();app.processEvents()
    assert w.normal_busy and not ui.confirm.isChecked() and not ui.time_plan_btn.isEnabled()
    deadline=time.monotonic()+15
    while w.jobs and time.monotonic()<deadline:app.processEvents();time.sleep(.005)
    assert not w.jobs,'Time-planning job failed to finish'
    assert not sdk.moves and not sdk.calls,'Planning must not dispatch SDK writes'
    plans=list((root/'motion_data/time_plans').glob('*/timed_joint_plan.json'))
    assert len(plans)==1 and json.loads(plans[0].read_text())['phases']==w.service.program['phases']
    assert raw==path.read_bytes() and w.service.path==path.resolve()
    assert w.service.config.execution_mode=='stop_at_points' and not w.service.config.allow_motion
    assert '尚未透传' in ui.timing_note.text()
    assert window.grab().save(str(ROOT/'time_plan_gui.png'))
    window.client._arm=None;panel.sync_connection();window.close();app.processEvents()
    from ui.lifecycle import dispose_closed_window
    dispose_closed_window(app,window)
print('⑦ timing action: original q/order/file/mode retained; worker export only; no SDK writes/connection; authorization consumed: PASS')
