"""Mismatch import must switch paired cloud, invalidate old frame, and show raw points."""
from dataclasses import asdict
import copy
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
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
import numpy as np
from PyQt5 import QtCore,QtWidgets
from scipy.spatial.transform import Rotation
import config
from robot.arm_client import ArmClient
from cleanbot_hardware.client import HardwareConfig
from test_connected_exact import bundle
from trajectory_editor.core import Document,Segment
from trajectory_editor.gui import TrajectoryEditor
from trajectory_editor.poly_binding import read_binding
from calib import reference_registration as r


def forbidden(*args,**kwargs):raise AssertionError('No hardware I/O allowed')
socket.create_connection=forbidden
for name in ('connect','get_state','power_on','power_off','movej','movel','movej_p'):
    setattr(ArmClient,name,forbidden)
app=QtWidgets.QApplication([])
with tempfile.TemporaryDirectory() as temp:
    root=Path(temp);fixture=root/'fixture';fixture.mkdir();bundle(fixture)
    shutil.copytree(fixture/'data',root/'motion_data')
    (root/'motion_data/config.json').write_text(json.dumps(asdict(HardwareConfig())))
    original=config.ROOT_DIR
    for name in dir(config):
        value=getattr(config,name)
        if isinstance(value,Path) and value.is_relative_to(original):
            setattr(config,name,root/value.relative_to(original))
    os.environ['CLEANBOT_DIAGNOSTICS_ROOT']=str(root/'logs')
    QtCore.QSettings.setDefaultFormat(QtCore.QSettings.IniFormat)
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat,QtCore.QSettings.UserScope,str(root/'settings'))
    from ui.main_window import MainWindow
    w=MainWindow();w.resize(1800,1100);w.show()
    panel=w.reference_panel;author=w.authoring_panel
    points=np.array([[.714,.228,.973],[.72,.226,.972],[.73,.221,.970]])
    reference=root/'visual.xyz';np.savetxt(reference,points)
    survey=root/'survey.xyz';np.savetxt(survey,points+[1,-2,-1])
    source=root/'merged.npz';np.savez(source,xyz=points-[1,0,1])
    original=Rotation.from_euler('xyz',[[180,12,75],[173,9,-70],[160,22,13]],degrees=True)
    q=original.as_quat()
    doc=Document([Segment(points[:2],q[:2],'第一段',[.013,.021]),
                  Segment(points[2:],q[2:],'第二段',[.029])],
                 cloud_path=str(reference),frame='ply_file',default_radius_m=.034)
    doc.export(root/'editor');poly=root/'editor/trajectory.poly'
    old=r.pose_mm_deg_to_matrix([1000,-2300,40,180,0,90])
    panel.edit_source.setText(str(source));panel.edit_reference.setText(str(survey))
    initial=r.load_inputs(source,survey,reference_unit='m')
    w._reference_data=initial;panel.set_loaded(initial)
    w._reference_registration={'T_base_from_reference':old}
    panel._registration={'T_base_from_reference':old}
    for spin,value in zip(panel.manual_spins,[1000,-2300,0,180,0,90]):
        blocked=spin.blockSignals(True);spin.setValue(value);spin.blockSignals(blocked)
    panel.chk_manual_alignment.setChecked(True)
    def wait_worker():
        deadline=time.monotonic()+12
        while w._reference_worker is not None and time.monotonic()<deadline:
            app.processEvents();time.sleep(.01)
        app.processEvents()
        assert w._reference_worker is None,'reference worker did not finish'

    author.import_path(poly)
    wait_worker()
    assert panel.edit_reference.text()==str(reference)
    assert w._reference_registration is None and panel._registration is None
    assert not panel.chk_manual_alignment.isChecked()
    np.testing.assert_array_equal([s.value() for s in panel.manual_spins],np.zeros(6))
    assert Path(panel.edit_output.text())==root/'editor/registration'
    assert len(panel._paths_ref)==2
    np.testing.assert_allclose(np.concatenate(panel._paths_ref),points)
    np.testing.assert_allclose(author.reference_preview._points,points)
    np.testing.assert_allclose(np.concatenate(author.reference_preview._paths),points)
    np.testing.assert_allclose(np.concatenate(panel.cloud._paths),points)
    assert author.pages.currentWidget() is author.preview_page
    assert author.stale and not author.ik_panel._result_signature
    assert w.tabs.currentIndex()==5
    assert '原始XYZ未改变' in author.note.text()
    index=panel.combo_orientation.findData('original_tcp_z')
    assert panel.combo_orientation.model().item(index).isEnabled()
    assert panel.combo_orientation.currentData()=='edited_tcp'
    assert len(author.reference_preview._frames)==1
    np.testing.assert_allclose(author.reference_preview._frames[0,:3,:3],original.as_matrix()[0],atol=1e-12)
    author.source_segment.setCurrentIndex(1)
    np.testing.assert_allclose(author.reference_preview._frames[0,:3,:3],original.as_matrix()[2],atol=1e-12)
    assert '原始刷头 TCP' in author.source_pose.text()
    # The generated Base contact path must use NEW M exactly once.
    new=r.pose_mm_deg_to_matrix([-800,20,-900,20,35,-45])
    registration=dict(T_base_from_reference=new,T_reference_from_base=np.linalg.inv(new),
        reference_aligned=r.transform_points(points,new),metrics={})
    w._reference_registration=registration;panel.set_registration(registration)
    panel.combo_orientation.setCurrentIndex(index)
    author.generate_btn.click()
    wait_worker()
    result=w._reference_trajectory
    assert result is not None,panel.lbl_state.text()
    assert result['orientation_mode']=='original_tcp_z'
    actual=np.concatenate([author.editor._display_segment(i).xyz for i in range(2)])
    np.testing.assert_allclose(actual,r.transform_points(points,new),atol=1e-12)
    np.testing.assert_allclose(result['tool_matrices'][:,:3,2],
        original.as_matrix()[:,:,2]@new[:3,:3].T,atol=1e-12)
    assert not author.stale and '沿用原始' in author.note.text()
    # Direct TCP project import works even though the standalone editor labels it PLY.
    panel.spin_resample.setValue(2)
    panel.spin_standoff.setValue(5)
    author.import_path(root/'editor/tcp_poses.json')
    assert author.pages.currentWidget() is author.preview_page
    assert w._reference_registration is registration
    assert panel.combo_orientation.currentData()=='edited_tcp'
    assert panel.spin_resample.value()==0 and panel.spin_standoff.value()==0
    assert [len(s) for s in panel.params()['reference_quaternions']]==[2,1]
    author.generate_btn.click()
    wait_worker()
    preserved=w._reference_trajectory
    assert preserved['orientation_mode']=='edited_tcp'
    tcp=preserved['tool_matrices']
    np.testing.assert_allclose(tcp[:,:3,:3],new[:3,:3]@original.as_matrix(),atol=1e-12)
    np.testing.assert_allclose(tcp[:,:3,3],r.transform_points(points,new),atol=1e-12)
    author.original_pose_btn.click()
    assert author.pages.currentWidget() is author.preview_page
    author.source_point.setValue(2)
    np.testing.assert_allclose(author.reference_preview._frames[0,:3,:3],original.as_matrix()[1],atol=1e-12)
    # Tampered metadata must fail before mutating the current document/cloud/matrix.
    before=copy.deepcopy(author.editor.doc.payload())
    errors=[];author.error=lambda error:errors.append(str(error))
    poly.write_text('9 9 9\n');author.import_path(poly)
    assert errors and 'POLY已修改' in errors[-1]
    assert author.editor.doc.payload()==before
    assert w._reference_registration is registration
    # A position-only file must not inherit the previous trajectory's attitude.
    legacy=root/'legacy.poly';legacy.write_text('.71 .23 .97\n.72 .22 .96\n')
    author.import_path(legacy)
    assert panel.params()['reference_quaternions'] is None
    assert panel.combo_orientation.currentData()=='base_negative_z'
    assert not panel.combo_orientation.model().item(index).isEnabled()
    assert not len(author.reference_preview._frames) and '只有XYZ' in author.note.text()

    project=root/'editor/tcp_poses.json'
    moved=root/'migrated.json'
    migrated=json.loads(project.read_bytes())
    migrated.pop('reference_cloud_sha256')
    migrated['cloud_path']=r'..\missing\visual.xyz'
    moved.write_text(json.dumps(migrated,ensure_ascii=False),encoding='utf-8')
    original_bytes=moved.read_bytes()
    repaired=root/'migrated_bound.json'
    with patch.object(QtWidgets.QFileDialog,'getOpenFileName',return_value=(str(reference),'')), \
         patch.object(QtWidgets.QMessageBox,'question',return_value=QtWidgets.QMessageBox.Yes) as confirm, \
         patch.object(QtWidgets.QFileDialog,'getSaveFileName',return_value=(str(repaired),'')):
        author.import_path(moved)
    wait_worker()
    confirm.assert_called_once()
    assert moved.read_bytes()==original_bytes
    assert panel.edit_poly.text()==str(repaired) and repaired.is_file()
    assert w._reference_registration is registration
    assert panel._segment_names==['第一段','第二段']

    def edit_coverage(dialog):
        assert Path(dialog.doc.cloud_path)==reference,dialog.doc.cloud_path
        assert dialog.doc.default_radius_m==.034
        np.testing.assert_allclose(np.concatenate([s.radius_m for s in dialog.doc.segments]),[.013,.021,.029])
        dialog.change_segment(0)
        dialog.radius.setValue(17.)
        dialog.apply_radius(entire_segment=True)
        dialog.new_radius.setValue(36.)
        dialog.change_default_radius()
        return dialog.Accepted

    with patch.object(TrajectoryEditor,'exec_',edit_coverage):
        author.draw_btn.click()
    assert panel._coverage_default_radius==.036,panel.lbl_state.text()
    np.testing.assert_allclose(np.concatenate(panel._coverage_radii),[.017,.017,.029])
    np.testing.assert_allclose(np.concatenate(panel._editor_quaternions),q,atol=1e-12)
    def check_reopened(dialog):
        assert dialog.doc.default_radius_m==.036
        np.testing.assert_allclose(np.concatenate([s.radius_m for s in dialog.doc.segments]),[.017,.017,.029])
        return dialog.Rejected

    with patch.object(TrajectoryEditor,'exec_',check_reopened):
        author.draw_btn.click()
    assert '高级轨迹编辑失败' not in panel.lbl_state.text(),panel.lbl_state.text()
    w.close();app.processEvents()
    from ui.lifecycle import dispose_closed_window
    dispose_closed_window(app,w)
print('Bound POLY import, same-frame preview, fresh-registration mapping, no hardware I/O: PASS')
