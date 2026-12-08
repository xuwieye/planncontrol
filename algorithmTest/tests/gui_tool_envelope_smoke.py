"""Native ⑥ variable body editing/persistence/revocation, no equipment IO."""
from dataclasses import asdict
import copy,json,os,shutil,sys,tempfile
from pathlib import Path
os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
import numpy as np
from PyQt5 import QtCore,QtGui,QtWidgets
import config
from calib import trajectory_document as td
from cleanbot_hardware.client import HardwareConfig
from cleanbot_hardware.editor_program import export
from robot.arm_client import ArmClient
from test_tool_envelope_binding import customize

def forbidden(*a,**kw):raise AssertionError('Tool editor must not connect or move')
for name in ('connect','get_state','power_on','power_off','movej','movel','movej_p'):setattr(ArmClient,name,forbidden)
app=QtWidgets.QApplication([])
with tempfile.TemporaryDirectory() as temp:
    root=Path(temp);fixture_root=root/'fixture';fixture_root.mkdir();models,report_path,report,_=customize(fixture_root)
    shutil.copytree(models,root/'motion_data');(root/'motion_data/config.json').write_text(json.dumps(asdict(HardwareConfig())))
    os.environ['CLEANBOT_DIAGNOSTICS_ROOT']=str(root/'logs')
    original=config.ROOT_DIR
    for name in dir(config):
        value=getattr(config,name)
        if isinstance(value,Path) and value.is_relative_to(original):setattr(config,name,root/value.relative_to(original))
    QtCore.QSettings.setDefaultFormat(QtCore.QSettings.IniFormat)
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat,QtCore.QSettings.UserScope,str(root/'settings'))
    from ui.main_window import MainWindow
    window=MainWindow();window.resize(1900,1200);window.show();app.processEvents()
    author=window.authoring_panel;author.import_path(Path(report['source']));author.reference.edit_output.setText(str(root/'exports'))
    window.tabs.setCurrentIndex(5);author.workspace_btn.setChecked(True);app.processEvents()
    view=author.workspace_panel;ik=author.ik_panel;doc=author.editor.doc
    assert view.tool_group.isVisible() and not view.scene_group.isVisible()
    assert view.tool_fields['total_length'].value()==250 and author.ik_settings()['tool_tcp_mm_deg'][2]==176.46
    author.editor.select_from_view(0,0);app.processEvents()
    editor_view=author.editor.view
    assert editor_view.tool_wire and view.view.tool_wire
    original_xyz=doc.segments[0].xyz.copy();original_quat=doc.segments[0].quat.copy();old_signature=ik.signature()
    program=export(report_path,models);window.trajectory_panel.window.import_path(program)
    assert window.trajectory_panel.service.program is not None
    view.tool_fields['total_length'].setValue(280)
    assert window.trajectory_panel.service.program is None and ik._result_signature is None
    assert td.tool_geometry(doc)['total_length']==250
    assert editor_view._draft_tool_body['total_length']==280 and view.view._draft_tool_body['total_length']==280
    normal=editor_view.flange_pose[:3,2];origin=editor_view.flange_pose[:3,3]
    assert abs(max((b-origin)@normal for _,b,_ in editor_view.tool_wire)-.25)<1e-12
    draft_wire=editor_view.tool_body_wire(editor_view._draft_tool_body,editor_view.flange_pose)
    assert abs(max((b-origin)@normal for _,b,_ in draft_wire)-.28)<1e-12
    try:author.ik_settings()
    except ValueError as error:assert '尚未应用' in str(error)
    else:raise AssertionError('IK cannot silently use stale physical dimensions')
    view.tool_apply.click();app.processEvents()
    assert td.tool_geometry(doc)['total_length']==280 and ik.signature()!=old_signature
    assert editor_view._draft_tool_body is None and view.view._draft_tool_body is None
    assert author.ik_settings()['tool_tcp_mm_deg'][2]==176.46
    np.testing.assert_allclose(doc.segments[0].xyz,original_xyz);np.testing.assert_allclose(doc.segments[0].quat,original_quat)
    author.editor.select_from_view(0,0);view.refresh();assert len(view.view.tool_wire)>0
    doc.undo();author.editor.refresh();assert view.tool_fields['total_length'].value()==250
    doc.redo();author.editor.refresh();assert view.tool_fields['total_length'].value()==280
    saved=author.save_geometry(False);assert saved is not None,author.note.text()
    author.import_path(saved);assert td.tool_geometry(author.editor.doc)['total_length']==280
    assert td.tool_geometry(td.load_geometry_document(saved.with_name(saved.stem+'_project.json')))['total_length']==280
    before=view.tool_fields['total_length'].value();view.tool_fields['total_length'].setFocus()
    wheel=QtGui.QWheelEvent(QtCore.QPointF(4,4),QtCore.QPointF(4,4),QtCore.QPoint(),QtCore.QPoint(0,120),
        QtCore.Qt.NoButton,QtCore.Qt.NoModifier,QtCore.Qt.NoScrollPhase,False)
    app.sendEvent(view.tool_fields['total_length'],wheel);assert view.tool_fields['total_length'].value()==before
    author.workspace_btn.setChecked(True);author.editor.select_from_view(0,0);view.refresh();app.processEvents()
    assert window.grab().save(str(ROOT/'tool_envelope_gui.png'))
    assert not window.client.connected
    window.close();app.processEvents()
    from ui.lifecycle import dispose_closed_window
    dispose_closed_window(app,window)
print('Native custom TCP/body edit, apply, save/reload, undo/redo, geometry revocation, body display and wheel guard: PASS; no robot IO')
