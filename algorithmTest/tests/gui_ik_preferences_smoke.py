"""GUI auto-save/reload, zero seed and unlimited mode; physical I/O forbidden."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import tempfile
import time
os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from PyQt5 import QtCore,QtGui,QtWidgets
from calib import ik_constraints as bounds
from calib import trajectory_document as td
from cleanbot_hardware.client import HardwareConfig
from test_workflow import generated
from robot.arm_client import ArmClient
import config

def forbidden(*a,**kw):raise AssertionError('Preferences/zeroing must not access hardware')
for name in ('connect','get_state','power_on','power_off','movej','movel','movej_p'):setattr(ArmClient,name,forbidden)
app=QtWidgets.QApplication([])
if sys.platform=='win32':QtGui.QFontDatabase.addApplicationFont('C:/Windows/Fonts/msyh.ttc')
app.setFont(QtGui.QFont('Microsoft YaHei' if sys.platform=='win32' else 'Sans Serif',9))
def pump(seconds=.45):
    until=time.monotonic()+seconds
    while time.monotonic()<until:app.processEvents();time.sleep(.005)
def close(window):
    window.close();app.processEvents()
    from ui.lifecycle import dispose_closed_window
    dispose_closed_window(app,window)

with tempfile.TemporaryDirectory() as temp:
    root=Path(temp);original=config.ROOT_DIR
    os.environ['CLEANBOT_DIAGNOSTICS_ROOT']=str(root/'logs')
    for name in dir(config):
        value=getattr(config,name)
        if isinstance(value,Path) and value.is_relative_to(original):setattr(config,name,root/value.relative_to(original))
    (root/'motion_data').mkdir();(root/'motion_data/config.json').write_text(json.dumps(asdict(HardwareConfig())))
    QtCore.QSettings.setDefaultFormat(QtCore.QSettings.IniFormat)
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat,QtCore.QSettings.UserScope,str(root/'settings'))
    _,doc=generated();source=td.save_geometry(doc,root/'original_geometry.json');raw=source.read_bytes()
    from ui.main_window import MainWindow
    def open_window(path):
        w=MainWindow();w.resize(1800,1100);w.show();w.authoring_panel.import_path(path)
        w.tabs.setCurrentIndex(5);w.authoring_panel.ik_toggle.setChecked(True);app.processEvents();return w
    w=open_window(source);ik=w.authoring_panel.ik_panel
    assert ik.joint_priority.isChecked() and [f.value() for f in ik.joint_weights]==[4096,1024,256,64,16,4,1]
    assert not ik.j1_band_enabled.isChecked()
    ik.j1_band_enabled.setChecked(True);ik.j1_band.setValue(7.5)
    ik.joint_weights[0].setValue(8000);pump()
    assert ik.preferences.defaults()['joint_preference']['j1_max_deviation_deg']==7.5
    old_signature=ik.signature();ik.j1_anchor.setValue(18)
    assert ik.signature()!=old_signature
    assert ik.budget.value()==0 and ik._budget_value() is None
    # Valid input is persisted before Apply, but not silently applied to targets.
    ik.limit_fields[5][0].setValue(-180);ik.limit_fields[5][1].setValue(180)
    pump();assert ik.preferences.defaults()['tolerance']['rpy_max_deg'][2]==180
    assert not ik._spec()['points'] and ik._limit_dirty
    ik.scope.setCurrentIndex(ik.scope.findData('all'));ik.apply_limits()
    assert all(x['rpy_min_deg'][2]==-180 for x in ik._spec()['points'].values())
    for i,field in enumerate(ik.seed_fields):field.setValue(i+1)
    ik._result_signature='old';ik.zero_seed_btn.click()
    assert [field.value() for field in ik.seed_fields]==[0]*7
    assert ik._seed_source=='explicit_zero_joint_reference' and ik._result_signature is None
    assert '未读取设备' in ik.seed_note.text()
    assert not w.client.connected and w.trajectory_panel.service.program is None
    pump();close(w)
    # Reopen the exact original input: applied ranges recover without rewriting it.
    w=open_window(source);author=w.authoring_panel;ik=author.ik_panel
    assert ik.j1_band.value()==7.5 and ik.joint_weights[0].value()==8000 and ik.j1_anchor.value()==18
    assert len(ik._spec()['points'])==3
    assert [field.value() for field in ik.limit_fields[5]]==[-180,180]
    assert not ik._limit_dirty and ik.result is None
    assert w.trajectory_panel.service.program is None
    # A geometrically different input uses only the remembered UI preset and
    # requires an explicit Apply. It does not inherit old per-point identities.
    _,newdoc=generated();newdoc.segments[0].xyz[0,0]+=.001
    other=td.save_geometry(newdoc,root/'different_geometry.json');author.import_path(other)
    assert ik._spec()['points']=={} and ik._limit_dirty
    assert [field.value() for field in ik.limit_fields[5]]==[-180,180]
    ik.start();assert ik.worker is None and '尚未应用' in ik.status.text()
    ik.apply_limits();assert len(ik._spec()['points'])==3
    # Explicitly saved file bounds win over a recovery cache from another revision.
    explicit=td.load_geometry_document(source);spec,_=bounds.spec_for(explicit)
    spec['default']['rpy_min_deg'][2]=-30;spec['default']['rpy_max_deg'][2]=30
    explicit.metadata['ik_constraints']=spec;file=td.save_geometry(explicit,root/'explicit_30.json')
    author.import_path(file)
    assert [field.value() for field in ik.limit_fields[5]]==[-30,30]
    valid=ik.preferences.path.read_bytes();ik.limit_fields[0][0].setValue(1);ik._save_defaults()
    assert ik.preferences.path.read_bytes()==valid and '尚未保存' in ik.persistence_note.text()
    ik.limit_fields[0][0].setValue(0)
    ik.budget.setValue(0);pump()
    ik.scroll.ensureWidgetVisible(ik.joint_priority);app.processEvents()
    assert w.grab().save(str(ROOT/'ik_preferences_gui.png'))
    assert source.read_bytes()==raw
    close(w)
print('GUI valid-input auto-save, exact-geometry restore, new-geometry preset only, zero seed, unlimited mode, zero hardware I/O: PASS')
