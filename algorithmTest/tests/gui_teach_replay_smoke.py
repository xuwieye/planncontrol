"""⑦ native program lifecycle, display and input controls; NO device I/O."""
from dataclasses import asdict
import json, os, shutil, socket, sys, tempfile, time
from pathlib import Path
from unittest.mock import patch
os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from test_teach_replay import TeachSDK as ProgramSDK,request,Backend
from cleanbot_hardware import continuous_curve_audit as ca
from test_connected_exact import bundle
from cleanbot_hardware.client import HardwareConfig
from cleanbot_hardware import controller_program as cp
from robot.arm_client import ArmClient
from PyQt5 import QtCore,QtGui,QtWidgets
import config

def forbidden(*a,**kw):raise AssertionError('Native program GUI tests must not access devices')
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
    panel=window.trajectory_panel;w=panel.window;ui=panel.compact
    w.import_path(path);sdk=ProgramSDK();sdk.q=seed.copy()
    sdk.rm_create_robot_arm=sdk.rm_delete_robot_arm=forbidden
    window.client._arm=sdk;window.client._address='192.168.200.1:8080'
    window._robot_info={'arm_dof':7,'arm_model':'RXR75II','force_type':'6FB'}
    panel.sync_connection();app.processEvents()
    ui.motion_mode.setCurrentIndex(ui.motion_mode.findData('teach_replay'));app.processEvents()
    assert panel.service.config.execution_mode=='teach_replay' and not ui.blend_percent.isEnabled()
    assert not ui.lookahead.isEnabled() and '不做5ms实时发点' in ui.lookahead_note.text()
    assert not (sdk.uploads or sdk.starts)
    ui.requested_speed.setValue(30);ui.blend_percent.setValue(25);app.processEvents()
    ui.blend_percent.setFocus()
    wheel=QtGui.QWheelEvent(QtCore.QPointF(4,4),QtCore.QPointF(4,4),QtCore.QPoint(),QtCore.QPoint(0,120),
        QtCore.Qt.NoButton,QtCore.Qt.NoModifier,QtCore.Qt.NoScrollPhase,False)
    app.sendEvent(ui.blend_percent,wheel);assert ui.blend_percent.value()==25
    assert '五次C2' in ui.motion_note.text()
    prepare=ca.prepare
    with patch.object(ca,'prepare',side_effect=lambda *a,**kw:prepare(*a,**kw,backend_factory=Backend)), patch.object(cp,'project_request',side_effect=request), patch.object(cp,'query_program_catalog',
            side_effect=lambda *a,**kw:list(sdk.saved.values())):
        ui.confirm.setChecked(True);w.execute_btn.click();app.processEvents()
        assert w.normal_busy and not ui.motion_mode.isEnabled() and not ui.blend_percent.isEnabled()
        deadline=time.monotonic()+15
        while w.jobs and time.monotonic()<deadline:app.processEvents();time.sleep(.005)
        assert not w.jobs,'Native whole-program worker did not finish'
    assert not sdk.moves and sdk.starts==[(100,100,0)]
    assert len(sdk.uploads)==1 and sdk.uploads[0].only_save==1
    assert sdk.uploads[0].project_type==1
    assert all('point' in json.loads(s) for s in sdk.uploads[0].payload.splitlines())
    assert ui.live_view.canvas.reached=={('segment_2',2)}
    assert not panel.service.client._connection_queue_pending
    assert not panel.service.config.allow_motion and not ui.confirm.isChecked()
    assert 'teach_replay' in ui._log.toPlainText()
    assert window.grab().save(str(ROOT/'teach_replay_gui.png'))
    window.client._arm=None;panel.sync_connection();window.close();app.processEvents()
    from ui.lifecycle import dispose_closed_window
    dispose_closed_window(app,window)
print('Whole-program GUI: explicit execution, save-only before start, one program, final feedback only, original q/order, disabled batch window, no wheel edits, shared handle: PASS')
