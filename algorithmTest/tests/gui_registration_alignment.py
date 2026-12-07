"""Full application regression; all robot and camera I/O is forbidden."""
import copy
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'d405_handeye'), str(ROOT/'tests')]
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from scipy.spatial.transform import Rotation
import config
from robot.arm_client import ArmClient
from cleanbot_hardware.client import HardwareConfig
from test_connected_exact import bundle
from calib import reference_registration as r, trajectory_document as td
from trajectory_editor.core import Segment


def forbidden(*args, **kwargs): raise AssertionError('No hardware I/O allowed')


socket.create_connection = forbidden
for name in ('connect','get_state','power_on','power_off','movej','movel','movej_p'):
    setattr(ArmClient, name, forbidden)
app = QtWidgets.QApplication([])
with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    fixture = root/'fixture'; fixture.mkdir(); bundle(fixture)
    shutil.copytree(fixture/'data', root/'motion_data')
    (root/'motion_data/config.json').write_text(json.dumps(asdict(HardwareConfig())))
    original = config.ROOT_DIR
    for name in dir(config):
        value = getattr(config, name)
        if isinstance(value, Path) and value.is_relative_to(original):
            setattr(config, name, root/value.relative_to(original))
    os.environ['CLEANBOT_DIAGNOSTICS_ROOT'] = str(root/'logs')
    QtCore.QSettings.setDefaultFormat(QtCore.QSettings.IniFormat)
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat, QtCore.QSettings.UserScope, str(root/'settings'))
    from ui.main_window import MainWindow
    window = MainWindow(); window.resize(1900, 1180); window.show()
    panel = window.reference_panel; author = window.authoring_panel
    points = np.array([[1.,-2.,-.9], [1.1,-2.1,-.8], [1.2,-2.2,-.7]])
    a = r.pose_mm_deg_to_matrix([1200,-2300,0,180,0,90])
    c = r.pose_mm_deg_to_matrix([12,-8,5,2,3,-4]); m = np.linalg.inv(c @ a)
    base = r.transform_points(points, m)
    source = {'xyz':base, 'path':str(root/'merged.npz'), 'unit':'m', 'rgb':None}
    target = {'xyz':points, 'path':str(root/'reference.xyz'), 'unit':'m', 'rgb':None}
    data = {'source':source,'reference':target,'trajectory':{'segments':[points]}}
    registration = {'T_base_from_reference':m, 'T_reference_from_base':np.linalg.inv(m),
        'T_reference_from_base_manual':a, 'T_reference_correction':c, 'reference_aligned':base,
        'metrics':{'within_10mm':1.,'median_mm':0.,'p90_mm':0.}}
    panel.edit_source.setText(source['path']); panel.edit_reference.setText(target['path'])
    window._reference_data = data; panel.set_loaded(data)
    window._reference_registration = registration; panel.set_registration(registration)
    panel.manual_spins[0].setValue(1200); panel.manual_spins[1].setValue(-2300)
    panel.manual_spins[3].setValue(180); panel.manual_spins[5].setValue(90)
    panel._manual_preview()
    np.testing.assert_allclose(panel.cloud._paths[0],points)
    np.testing.assert_allclose(panel.cloud._points[-len(points):],points)
    from unittest.mock import patch
    from trajectory_editor.gui import TrajectoryEditor
    from trajectory_editor.core import Segment
    triangles=np.array([[0,1,2]])
    mesh_points=points.copy()
    mesh_points[1,2]+=.01
    target.update(xyz=mesh_points,triangles=triangles,scale=.001,unit='mm(auto)')
    author_path=points+np.array([0., .001, 0.])
    sampled=points[[0,2]].copy()
    window._reference_registration=sampled_registration=dict(registration,reference_points_used=sampled)
    panel.set_registration(sampled_registration)
    def draw(dialog):
        np.testing.assert_array_equal(dialog.view.points,mesh_points)
        np.testing.assert_array_equal(dialog.view.faces,triangles)
        assert dialog.view.mesh is not None and dialog.doc.cloud_unit=='mm'
        dialog.doc.segments=[Segment(author_path,radius_m=dialog.doc.default_radius_m)]
        return dialog.Accepted
    window.tabs.setCurrentIndex(5)
    with patch.object(TrajectoryEditor,'exec_',draw):
        panel._open_surface_editor()
    assert window.tabs.currentIndex()==4 and panel.combo_view.currentData()=='overlay'
    np.testing.assert_array_equal(panel._paths_ref[0],author_path)
    np.testing.assert_allclose(panel.cloud._paths[0],r.transform_points(author_path,m))
    np.testing.assert_allclose(panel.cloud._points[-len(sampled):],r.transform_points(sampled,m))
    result = r.build_flange_trajectory([author_path],sampled,m,settings=r.TrajectorySettings())
    author.set_generated(result)
    np.testing.assert_allclose(author.editor.view.points,r.transform_points(sampled,m))
    target.pop('triangles');target.pop('scale');target.update(xyz=points,unit='m')
    panel.set_loaded(data)
    window._reference_registration=registration
    panel.set_registration(registration)
    settings = r.TrajectorySettings.from_params({'tcp_pose':[0,0,373,0,0,0]})
    edited_settings = r.TrajectorySettings.from_params({
        'tcp_pose':[20,-15,373,14,-8,23],'orientation_mode':'edited_tcp'})
    edited = r.build_flange_trajectory([points],points,m,settings=edited_settings,
        reference_quaternions=[Rotation.from_euler('xyz',[[12,25,40],[-36,18,16],[71,-15,30]],degrees=True).as_quat()])
    editor = author.editor

    def shown_pose(expected,index):
        assert editor.selected==index and editor.view.selected==(0,index)
        assert editor.table.currentRow()==index
        fields=np.asarray([spin.value() for spin in editor.pose_spins])
        table=np.asarray([float(editor.table.item(index,c).text()) for c in range(1,7)])
        np.testing.assert_array_equal(fields,table)
        np.testing.assert_allclose(fields[:3],expected[:3,3]*1000,atol=.00051)
        np.testing.assert_allclose(Rotation.from_euler('xyz',fields[3:],degrees=True).as_matrix(),expected[:3,:3],atol=2e-5)
        view_pose=editor.view.segments[0];np.testing.assert_allclose(view_pose.xyz[index],expected[:3,3],atol=1e-12)
        np.testing.assert_allclose(Rotation.from_quat(view_pose.quat[index]).as_matrix(),expected[:3,:3],atol=1e-12)

    author.set_generated(edited)
    shown_pose(edited['tool_matrices'][0],0)
    editor.table.selectRow(2)
    shown_pose(edited['tool_matrices'][2],2)
    author.display_role.setCurrentIndex(author.display_role.findData('flange'))
    shown_pose(edited['flange_matrices'][2],2)
    editor.table.clearSelection()
    assert editor.selected==-1 and not editor.btn_apply_pose.isEnabled()
    assert all(not spin.isEnabled() and spin.text()=='未选点' for spin in editor.pose_spins)

    result = r.build_flange_trajectory([points],points,m,settings=settings)
    panel.set_trajectory(result); author.set_generated(result)
    shown_pose(result['tool_matrices'][0],0)
    np.testing.assert_allclose(panel.cloud._paths[0],base,atol=1e-12)
    assert author.editor.pose_display_role == 'tcp'
    np.testing.assert_allclose(author.editor._display_segment().xyz,base)
    np.testing.assert_allclose(author.editor.view.points,base)
    before = copy.deepcopy(author.editor.doc.payload())
    author.display_role.setCurrentIndex(author.display_role.findData('flange'))
    assert author.editor.pose_display_role=='flange'
    author.display_role.setCurrentIndex(author.display_role.findData('tcp'))
    assert author.editor.pose_display_role=='tcp'
    assert author.editor.doc.payload()==before, 'display switch must not change geometry or IK'
    displayed=author.editor._display_segment()
    author.editor._store_display_point(0,1,displayed.xyz[1],displayed.quat[1])
    author.editor.refresh()
    assert author.editor.pose_display_role=='tcp', 'TCP edits must keep the selected view'
    panel.combo_path_role.setCurrentIndex(panel.combo_path_role.findData('both'))
    assert len(panel.cloud._paths)==2
    np.testing.assert_allclose(panel.cloud._paths[0],base,atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(panel.cloud._paths[1]-panel.cloud._paths[0],axis=1),.373)
    # New registration carries both old edited targets and the background cloud.
    new = r.pose_mm_deg_to_matrix([-30,80,20,10,20,30]) @ m
    window._reference_registration = dict(registration,T_base_from_reference=new)
    author.rebase_btn.click()
    expected = r.transform_points(points,new)
    np.testing.assert_allclose(author.editor._display_segment().xyz,expected,atol=1e-12)
    np.testing.assert_allclose(author.editor.view.points,expected,atol=1e-12)
    assert not author.stale and not author.ik_panel._result_signature
    # An old file uses its own cloud transform and does not borrow the new one.
    saved = root/'old.json'; td.save_geometry(td.from_result(result,registration,
        reference_path=target['path'],source_path=source['path']),saved)
    author.import_path(saved)
    np.testing.assert_allclose(author.editor.view.points,base,atol=1e-12)
    assert '沿用文件中的配准' in author.note.text()
    # A changed manual initial guess cannot leave the old final registration live.
    panel.manual_spins[0].setValue(1300); panel._manual_changed()
    assert panel._registration is None and window._reference_registration is None
    assert panel._trajectory is None and author.stale
    wheel = QtGui.QWheelEvent(QtCore.QPointF(5,5),QtCore.QPointF(5,5),QtCore.QPoint(),QtCore.QPoint(0,120),
        QtCore.Qt.NoButton,QtCore.Qt.NoModifier,QtCore.Qt.NoScrollPhase,False)
    old_role = author.display_role.currentData();app.sendEvent(author.display_role,wheel)
    assert author.display_role.currentData()==old_role
    window.tabs.setCurrentIndex(5);app.processEvents();window.grab().save(str(ROOT/'registration_alignment_gui.png'))
    window.close();app.processEvents()
    from ui.lifecycle import dispose_closed_window
    dispose_closed_window(app,window)
print('Registration/TCP overlay, stale initial guess, old document rebase, no-wheel: PASS; hardware I/O=0')
