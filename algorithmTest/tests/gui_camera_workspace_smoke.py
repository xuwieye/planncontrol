"""Integrated attachment and editable Base OBBs; no robot IO or motion."""
from dataclasses import asdict
import copy,json,os
from pathlib import Path
import sys,tempfile
import numpy as np
os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from PyQt5 import QtCore,QtGui,QtWidgets
from scipy.spatial.transform import Rotation
import config
from calib import trajectory_document as td
from cleanbot_hardware.client import HardwareConfig
from cleanbot_hardware.editor_program import export
from cleanbot_hardware.restriction_points import config_digest
from test_workflow import generated
from test_editor_handoff import fixture
from robot.arm_client import ArmClient

def forbidden(*a,**kw):raise AssertionError('Camera/workspace UI cannot use hardware')
for name in ('connect','get_state','power_on','power_off','movej','movel','movej_p'):setattr(ArmClient,name,forbidden)
app=QtWidgets.QApplication([])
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
    _,doc=generated();source=td.save_geometry(doc,root/'original.json');raw=source.read_bytes()
    author.import_path(source);author.reference.edit_output.setText(str(root/'export'))
    window.tabs.setCurrentIndex(5);author.ik_toggle.setChecked(True)
    author.editor.select_from_view(0,0);app.processEvents()
    positions=author.editor.doc.segments[0].xyz.copy();quats=author.editor.doc.segments[0].quat.copy()
    assert 'camera' not in r.config and not r.camera_enabled.isChecked()
    assert [f.value() for f in r.camera_center]==[73.48,0,24.5]
    assert [f.value() for f in r.camera_size]==[85,42,104]
    froot=root/'valid_bundle';froot.mkdir();models,report,_=fixture(froot)
    program=export(report,models);w=window.trajectory_panel.window;w.import_path(program)
    assert w.service.program is not None
    r.pages.setCurrentIndex(1);r.camera_enabled.setChecked(True)
    view=author.editor.view
    r.camera_rpy[2].setValue(32)
    draft=view._camera_overlay(view._draft_camera,view.flange_pose,draft=True)
    assert draft['draft'] and 'camera' not in r.config and view.camera_box is None and w.service.program is not None
    attachment_rotation=Rotation.from_quat(quats[0])*Rotation.from_euler('z',32,degrees=True)
    np.testing.assert_allclose(np.ptp(attachment_rotation.inv().apply(draft['vertices']),axis=0),[.085,.042,.104])
    r.camera_rpy[2].setValue(0)
    r.camera_save.click();app.processEvents()
    assert r.config['camera']['enabled'] and w.service.program is None
    assert view._draft_camera is None
    assert ik._result_signature is None
    # Attachment stays flange-relative while the visible trajectory role is TCP.
    expected=positions[0]+Rotation.from_quat(quats[0]).apply(np.array([73.48,0,24.5])/1000)
    np.testing.assert_allclose(author.editor.view.camera_box['vertices'].mean(axis=0),expected)
    ik.position_reference.setCurrentIndex(ik.position_reference.findData('tcp'));app.processEvents()
    np.testing.assert_allclose(author.editor.view.camera_box['vertices'].mean(axis=0),expected)
    np.testing.assert_allclose(author.editor.doc.segments[0].xyz,positions)
    shown=author.editor._display_segment();dragged=shown.xyz[0]+[.02,-.01,.03]
    view._preview=(0,0,dragged,shown.quat[0])
    draft=view._camera_overlay(r.config['camera'],view.displayed_flange_pose())
    np.testing.assert_allclose(draft['vertices'].mean(axis=0),expected+dragged-shown.xyz[0])
    np.testing.assert_allclose(view.camera_box['vertices'].mean(axis=0),expected)
    view.cancel_drag()
    # Explicit Base OBB authoring, not a TCP/world transform.
    r.pages.setCurrentIndex(0)
    r.kind.setCurrentIndex(r.kind.findData('box'))
    for field,value in zip(r.xyz,[500,200,300]):field.setValue(value)
    for field,value in zip(r.size,[100,200,300]):field.setValue(value)
    for field,value in zip(r.rpy,[0,0,45]):field.setValue(value)
    r.label.setText('工作台边界')
    assert not view.restriction_boxes and not r.config.get('boxes')
    draft=view._draft_region
    np.testing.assert_allclose(draft['vertices'].mean(axis=0),[.5,.2,.3])
    np.testing.assert_allclose(np.ptp(Rotation.from_euler('z',-45,degrees=True).apply(draft['vertices']),axis=0),[.1,.2,.3])
    r.add_btn.click();app.processEvents()
    assert r.config['enabled'] and len(r.config['boxes'])==1
    box=r.config['boxes'][0];assert box['size_mm']==[100,200,300] and box['rpy_deg']==[0,0,45]
    np.testing.assert_allclose(author.editor.view.restriction_boxes[0]['vertices'].mean(axis=0),[.5,.2,.3])
    r.select_row(0)
    assert view._selected_restriction==box['id'] and view._draft_region is None
    r.size[0].setValue(120)
    assert r.config['boxes'][0]['size_mm'][0]==100 and view._draft_region['draft']
    r.update_btn.click()
    assert r.config['boxes'][0]['size_mm'][0]==120 and view._draft_region is None
    count=len(author.editor.doc.segments[0].xyz);r.pick_btn.setChecked(True)
    author.editor.add_point(np.array([.7,.3,.5]));app.processEvents()
    assert len(author.editor.doc.segments[0].xyz)==count and len(r.config['boxes'])==2
    assert r.config['boxes'][1]['center_mm']==[700,300,500]
    r.kind.setCurrentIndex(r.kind.findData('cylinder'))
    assert r.radius.isVisible() and r.height.isVisible() and r.rotation_fields.isVisible() and not r.box_fields.isVisible()
    for field,value in zip(r.xyz,[600,300,400]):field.setValue(value)
    for field,value in zip(r.rpy,[15,-35,25]):field.setValue(value)
    r.radius.setValue(70);r.height.setValue(240);r.label.setText('测试立柱')
    assert not r.config.get('cylinders') and not view.restriction_cylinders
    assert view._draft_region['shape']=='cylinder' and view._draft_region['height_mm']==240
    r.add_btn.click();app.processEvents()
    cylinder=r.config['cylinders'][0]
    assert cylinder['id']=='R3' and cylinder['rpy_deg']==[15,-35,25]
    assert cylinder['radius_mm']==70 and cylinder['height_mm']==240
    assert view._selected_restriction=='R3' and view._draft_region is None
    assert author.workspace_panel.view.restriction_cylinders[0]['id']=='R3'
    np.testing.assert_allclose(view.restriction_cylinders[0]['center_m'],[.6,.3,.4])
    r.height.setValue(280)
    assert view._draft_region['height_mm']==280 and r.config['cylinders'][0]['height_mm']==240
    r.update_btn.click();assert r.config['cylinders'][0]['height_mm']==280 and view._draft_region is None
    r.pick_btn.setChecked(True);author.editor.add_point(np.array([.5,.25,.45]))
    assert r.config['cylinders'][1]['id']=='R4' and r.config['cylinders'][1]['center_mm']==[500,250,450]
    assert len(author.editor.doc.segments[0].xyz)==count
    r.remove_btn.click();assert len(r.config['cylinders'])==1 and r.config['enabled']
    # Disabled zones are displayed, with no implied collision check; camera remains independent.
    r.enabled.setChecked(False);assert not r.config['enabled'] and r.config['camera']['enabled']
    assert not author.editor.view.restriction_boxes[0]['active'] and author.editor.view.camera_box['active']
    assert not view.restriction_cylinders[0]['active']
    r.enabled.setChecked(True)
    ik.check_scope.setCurrentIndex(ik.check_scope.findData(True))
    mount=author.workspace_panel.scene()
    world=(Rotation.from_euler('xyz',mount[3:],degrees=True).apply(view.ground.reshape(-1,3))
           +np.asarray(mount[:3])/1000)
    np.testing.assert_allclose(world[:,2],0,atol=1e-12)
    ik.check_scope.setCurrentIndex(ik.check_scope.findData(False));assert view.ground is None
    saved=td.save_geometry(author.editor.doc,root/'workspace_geometry.json')
    assert config_digest(td.load_geometry_document(saved).metadata['restriction_config'])==config_digest(r.config)
    r.export_file(root/'restrictions.json')
    r.clear_btn.click();assert not any(r.config.get(kind) for kind in ('points','boxes','cylinders')) and r.config['camera']['enabled']
    r.import_file(root/'restrictions.json');assert len(r.config['boxes'])==2 and len(r.config['cylinders'])==1
    before=copy.deepcopy(r.config);w.normal_busy=True;r.camera_save.click();assert r.config==before;w.normal_busy=False
    # All numeric editors retain values under scroll wheel.
    before=r.camera_center[0].value();r.camera_center[0].setFocus()
    wheel=QtGui.QWheelEvent(QtCore.QPointF(4,4),QtCore.QPointF(4,4),QtCore.QPoint(),QtCore.QPoint(0,120),
        QtCore.Qt.NoButton,QtCore.Qt.NoModifier,QtCore.Qt.NoScrollPhase,False)
    app.sendEvent(r.camera_center[0],wheel);assert r.camera_center[0].value()==before
    assert source.read_bytes()==raw
    np.testing.assert_allclose(author.editor.doc.segments[0].xyz,positions)
    np.testing.assert_allclose(author.editor.doc.segments[0].quat,quats)
    author.editor.view.fit_view();r.pages.setCurrentIndex(1);ik.scroll.ensureWidgetVisible(r);app.processEvents()
    assert window.grab().save(str(ROOT/'camera_workspace_gui.png'))
    # Eight-corner OBB fit covers every obstacle and camera vertex, not just centres.
    assert len(author.editor.view.restriction_boxes)==2
    assert author.editor.view.camera_box is not None
    window.close();app.processEvents()
    from ui.lifecycle import dispose_closed_window
    dispose_closed_window(app,window)
print('Camera attachment and live Base boxes/cylinders, picking, save/import, busy/wheel guard, no hardware IO: PASS')
