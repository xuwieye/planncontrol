"""Integrated ⑥ current-Base spheres, TCP selector and ⑦ stale-program revocation."""
from dataclasses import asdict
import copy,json,os
from pathlib import Path
import sys,tempfile
import numpy as np
os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from PyQt5 import QtCore,QtGui,QtWidgets
import config
from calib import trajectory_document as td
from cleanbot_hardware.client import HardwareConfig
from cleanbot_hardware.editor_program import export
from cleanbot_hardware.restriction_points import config_digest
from test_workflow import generated
from test_editor_handoff import fixture
from robot.arm_client import ArmClient

def forbidden(*a,**kw):raise AssertionError('Restrictions UI must not access hardware')
for name in ('connect','get_state','power_on','power_off','movej','movel','movej_p'):setattr(ArmClient,name,forbidden)
app=QtWidgets.QApplication([])
if sys.platform=='win32':QtGui.QFontDatabase.addApplicationFont('C:/Windows/Fonts/msyh.ttc')
with tempfile.TemporaryDirectory() as temp:
    root=Path(temp);original=config.ROOT_DIR
    os.environ['CLEANBOT_DIAGNOSTICS_ROOT']=str(root/'logs')
    for name in dir(config):
        value=getattr(config,name)
        if isinstance(value,Path) and value.is_relative_to(original):setattr(config,name,root/value.relative_to(original))
    (root/'motion_data').mkdir();(root/'motion_data/config.json').write_text(json.dumps(asdict(HardwareConfig())))
    QtCore.QSettings.setDefaultFormat(QtCore.QSettings.IniFormat)
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat,QtCore.QSettings.UserScope,str(root/'settings'))
    from ui.main_window import MainWindow
    window=MainWindow();window.resize(1900,1200);window.show();app.processEvents()
    author=window.authoring_panel;ik=author.ik_panel;r=ik.restrictions
    result,doc=generated();source=td.save_geometry(doc,root/'original.json');source_raw=source.read_bytes()
    author.import_path(source);author.reference.edit_output.setText(str(root/'export'))
    window.tabs.setCurrentIndex(5);author.ik_toggle.setChecked(True)
    nominal=author.editor.doc.segments[0].xyz.copy();angles=author.editor.doc.segments[0].quat.copy()
    ik.position_reference.setCurrentIndex(ik.position_reference.findData('tcp'));app.processEvents()
    assert author.editor.pose_display_role=='tcp'
    tcp=np.asarray([row['T_base_from_tool'] for row in td.flange_payload(author.editor.doc)['segments'][0]['poses']])
    np.testing.assert_allclose(author.editor.view.segments[0].xyz,tcp[:,:3,3])
    np.testing.assert_allclose(author.editor.doc.segments[0].xyz,nominal)
    assert '刷头TCP' in author.editor.table.horizontalHeaderItem(1).text()
    # An existing valid legacy/no-restriction program is revoked immediately.
    froot=root/'valid_bundle';froot.mkdir();models,report,_=fixture(froot)
    program=export(report,models);w=window.trajectory_panel.window;w.import_path(program)
    assert w.service.program is not None
    for field,value in zip(r.xyz,[600,200,400]):field.setValue(value)
    r.add_btn.click();assert len(r.config['points'])==1 and r.config['enabled']
    assert w.service.program is None and not w.execute_btn.isEnabled()
    assert ik.result is None or ik._result_signature is None
    np.testing.assert_allclose(author.editor.doc.segments[0].xyz,nominal)
    assert author.editor.view.restriction_config['points'][0]['center_mm']==[600,200,400]
    # Import cannot resurrect a program that ignores the active spheres.
    w.import_path(program);assert w.service.program is None and '限制' in w.summary.toPlainText()
    # Picking is in raw Base, even with TCP display. No trajectory point is added.
    count=len(author.editor.doc.segments[0].xyz);r.pick_btn.setChecked(True)
    author.editor.add_point(np.array([.7,.3,.5]));app.processEvents()
    assert len(author.editor.doc.segments[0].xyz)==count and len(r.config['points'])==2
    assert r.config['points'][-1]['center_mm']==[700,300,500]
    assert not r.pick_btn.isChecked()
    # Save/load geometry and project retains the exact frozen scene, no double TCP.
    snapshot=td.save_geometry(author.editor.doc,root/'with_spheres.json')
    restored=td.load_geometry_document(snapshot)
    assert config_digest(restored.metadata['restriction_config'])==config_digest(r.config)
    np.testing.assert_allclose(restored.segments[0].xyz,nominal)
    project=root/'project.json';author.editor.doc.save(project)
    from trajectory_editor.core import Document
    assert Document.load(project).metadata['restriction_config']==r.config
    # Individual disable is explicit and global disable makes a gray un-checked scene.
    r.select_row(0);r.point_enabled.setChecked(False);r.update_btn.click()
    assert not r.config['points'][0]['enabled']
    r.enabled.setChecked(False);assert not r.config['enabled']
    assert not window.trajectory_panel.restriction_program_guard(json.loads(program.read_text()))
    # Editing restrictions while execution/IK owns the task is rejected.
    old=copy.deepcopy(r.config);w.normal_busy=True;r.xyz[0].setValue(999);r.add_point()
    assert r.config==old and '任务' in r.note.text();w.normal_busy=False
    r.select_row(1);r.remove_btn.click();assert len(r.config['points'])==1
    r.export_file(root/'restriction_points.json');assert (root/'restriction_points.json').exists()
    r.clear_btn.click();assert r.config['points']==[]
    r.import_file(root/'restriction_points.json');assert len(r.config['points'])==1
    assert source.read_bytes()==source_raw
    np.testing.assert_allclose(author.editor.doc.segments[0].xyz,nominal)
    np.testing.assert_allclose(author.editor.doc.segments[0].quat,angles)
    ik.scroll.ensureWidgetVisible(r);app.processEvents()
    assert window.grab().save(str(ROOT/'restriction_points_gui.png'))
    window.close();app.processEvents()
    from ui.lifecycle import dispose_closed_window
    dispose_closed_window(app,window)
print('Integrated TCP display, restriction editing/pick/persistence, old-program revocation, busy guard, no hardware I/O: PASS')
