"""⑥ TCP/flange projection and editing, with no controller/network access."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from PyQt5 import QtCore,QtGui,QtTest,QtWidgets
from trajectory_editor.core import Document,Segment,resample
from trajectory_editor.pose_display import canonical_segment,display_segment,tool_matrix
from ui.panels.authoring_panel import FlangeEditor
from calib import trajectory_document as td
from test_workflow import generated


def fixture():
    return Document([Segment([[.10,.20,.40],[.12,.21,.42],[.15,.19,.39]],
        Rotation.from_euler('xyz',[[170,12,-25],[155,-8,30],[178,5,80]],degrees=True).as_quat())],
        frame='current_robot_base',pose_role='zero_tool_flange',metadata={
            'geometry_template':{'settings':{'tcp_pose':[.012,-.025,.373,.1,-.2,.3]}}})


def matrix(point,quat):
    value=np.eye(4);value[:3,:3]=Rotation.from_quat(quat).as_matrix();value[:3,3]=point
    return value


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.network=patch('socket.socket.connect',side_effect=AssertionError('TCP editor must not access network'))
        self.network.start();self.addCleanup(self.network.stop)
        self.editor=FlangeEditor(document=fixture(),embedded=True)
        self.addCleanup(self.dispose)

    def dispose(self):
        self.editor._accepted=True;self.editor.close();self.editor.deleteLater()
        QtWidgets.QApplication.sendPostedEvents(None,QtCore.QEvent.DeferredDelete);self.app.processEvents()

    def tcp(self):
        self.editor.set_pose_display_role('tcp');return self.editor._display_segment()

    def assert_segment_equal(self,a,b):
        np.testing.assert_allclose(a.xyz,b.xyz,atol=1e-12)
        np.testing.assert_allclose(Rotation.from_quat(a.quat).as_matrix(),
            Rotation.from_quat(b.quat).as_matrix(),atol=1e-12)

    def drag_view(self,axis=None):
        self.editor.resize(1120,820);self.editor.show();self.app.processEvents()
        self.editor.drag_points.setChecked(True)
        self.editor.translation_axis.setCurrentIndex(0 if axis is None else axis+1)
        view=self.editor.view
        view.camera.target=self.editor._display_segment().xyz[0].copy()
        view.camera.distance=.55
        view.preset('iso');self.app.processEvents()
        self.assertFalse(len(view.points))
        return view

    def pointer(self,view,kind,pos):
        btn,buttons={
            QtCore.QEvent.MouseButtonPress:(QtCore.Qt.LeftButton,QtCore.Qt.LeftButton),
            QtCore.QEvent.MouseMove:(QtCore.Qt.NoButton,QtCore.Qt.LeftButton),
            QtCore.QEvent.MouseButtonRelease:(QtCore.Qt.LeftButton,QtCore.Qt.NoButton),
        }[kind]
        event=QtGui.QMouseEvent(kind,QtCore.QPointF(*pos),btn,buttons,QtCore.Qt.NoModifier)
        self.app.sendEvent(view,event)

    def test_free_drag_stays_at_same_view_depth_and_commits_once(self):
        editor=self.editor;view=self.drag_view()
        original=editor.doc.segments[0].xyz.copy();quat=editor.doc.segments[0].quat.copy()
        start,depth,valid=view.project(original[:1]);self.assertTrue(valid[0])
        offset=np.array([27.,-19.])
        self.pointer(view,QtCore.QEvent.MouseButtonPress,start[0])
        for ratio in (.4,.8):
            self.pointer(view,QtCore.QEvent.MouseMove,start[0]+ratio*offset)
            self.assertIsNotNone(view._preview)
            self.assertFalse(editor.doc._undo)
            np.testing.assert_array_equal(editor.doc.segments[0].xyz,original)
        self.pointer(view,QtCore.QEvent.MouseButtonRelease,start[0]+offset)
        self.assertIsNone(view._preview)
        changed=editor.doc.segments[0].xyz.copy()
        projected,actual_depth,_=view.project(changed[:1])
        np.testing.assert_allclose(projected[0],start[0]+offset,atol=1e-9)
        np.testing.assert_allclose(actual_depth,depth,atol=1e-12)
        np.testing.assert_array_equal(changed[1:],original[1:])
        np.testing.assert_array_equal(editor.doc.segments[0].quat,quat)
        self.assertEqual(len(editor.doc._undo),1)
        self.assertEqual(editor.selected,0)
        np.testing.assert_allclose([float(editor.table.item(0,i).text()) for i in (1,2,3)],
                                   changed[0]*1000,atol=.00051)
        editor.undo();np.testing.assert_array_equal(editor.doc.segments[0].xyz,original)
        editor.redo();np.testing.assert_array_equal(editor.doc.segments[0].xyz,changed)

    def test_add_transition_between_segments_preserves_pose_and_point_limits(self):
        from calib.ik_constraints import spec_for, ZERO
        editor=self.editor
        original=editor.doc.segments[0]
        editor.doc.segments.append(Segment(original.xyz.copy(),original.quat.copy(),'另一段'))
        spec,_=spec_for(editor.doc)
        spec['points']['1:1']=copy.deepcopy(ZERO)
        spec['max_segment_step_deg_by_point']={'1:1':20.}
        editor.doc.metadata['ik_constraints']=spec
        editor.select_from_view(0,2)
        editor.transition_btn.click()
        self.assertEqual([len(s.xyz) for s in editor.doc.segments],[3,1,3])
        self.assertEqual((editor.active,editor.selected),(1,0))
        np.testing.assert_array_equal(editor.doc.segments[1].xyz,original.xyz[2:])
        result,_=spec_for(editor.doc)
        self.assertIn('2:1',result['points'])
        self.assertEqual(result['max_segment_step_deg_by_point'],{'2:1':20.})
        reopened=td.from_flange_payload(td.flange_payload(editor.doc))
        self.assertEqual(reopened.segments[1].name,'衔接段')
        editor.undo()
        self.assertEqual(len(editor.doc.segments),2)

    def test_axis_locked_tcp_drag_preserves_flange_attitude_and_other_coordinates(self):
        editor=self.editor;before=self.tcp()
        view=self.drag_view(2)
        raw=editor.doc.segments[0].xyz.copy();old_quat=editor.doc.segments[0].quat.copy()
        target=before.xyz[0]+[0,0,.034]
        pixels,_,valid=view.project([before.xyz[0],target]);self.assertTrue(valid.all())
        # A click need not land exactly on the centre: preserve the grab offset.
        offset=np.array([2.,-1.])
        self.pointer(view,QtCore.QEvent.MouseButtonPress,pixels[0]+offset)
        self.pointer(view,QtCore.QEvent.MouseMove,pixels[1]+offset)
        self.pointer(view,QtCore.QEvent.MouseButtonRelease,pixels[1]+offset)
        np.testing.assert_allclose(editor._display_segment().xyz[0],target,atol=1e-12)
        np.testing.assert_allclose(editor.doc.segments[0].xyz[0]-raw[0],[0,0,.034],atol=1e-12)
        np.testing.assert_array_equal(editor.doc.segments[0].quat,old_quat)

    def test_escape_click_and_view_axis_degeneracy_leave_geometry_unchanged(self):
        editor=self.editor;view=self.drag_view()
        original=editor.doc.payload()
        start=view.project(editor.doc.segments[0].xyz[:1])[0][0]
        self.pointer(view,QtCore.QEvent.MouseButtonPress,start)
        self.pointer(view,QtCore.QEvent.MouseButtonRelease,start)
        self.assertFalse(editor.doc._undo)
        self.pointer(view,QtCore.QEvent.MouseButtonPress,start)
        self.pointer(view,QtCore.QEvent.MouseMove,start+[25,16])
        self.assertIsNotNone(view._preview)
        QtTest.QTest.keyClick(view,QtCore.Qt.Key_Escape)
        self.pointer(view,QtCore.QEvent.MouseButtonRelease,start+[25,16])
        self.assertIsNone(view._preview)
        editor.translation_axis.setCurrentIndex(1)
        view.preset('side')
        start=view.project(editor.doc.segments[0].xyz[:1])[0][0]
        self.pointer(view,QtCore.QEvent.MouseButtonPress,start)
        self.pointer(view,QtCore.QEvent.MouseButtonRelease,start+[35,10])
        self.assertEqual(editor.doc.payload(),original)
        self.assertFalse(editor.doc._undo)

    def test_nonzero_tcp_translation_rotation_roundtrip_and_no_mutation(self):
        doc=self.editor.doc;original=copy.deepcopy(doc.payload());k=tool_matrix(doc)
        displayed=display_segment(doc,doc.segments[0],'tcp')
        for p,q,cp,cq in zip(doc.segments[0].xyz,doc.segments[0].quat,displayed.xyz,displayed.quat):
            np.testing.assert_allclose(matrix(cp,cq),matrix(p,q)@k,atol=1e-12)
        self.assert_segment_equal(canonical_segment(doc,displayed,'tcp'),doc.segments[0])
        self.assertEqual(doc.payload(),original)

    def test_authoring_axes_use_document_origin_after_pan_and_fit(self):
        editor=self.editor;view=editor.view
        view.resize(800,600)
        original=copy.deepcopy(editor.doc.payload())
        image=QtGui.QImage(800,600,QtGui.QImage.Format_ARGB32)
        painter=QtGui.QPainter(image)
        try:
            for target in ([0.,0.,0.],[3.,-2.,1.]):
                view.camera.target=np.asarray(target)
                with patch.object(view,'_line') as draw:
                    view._draw_coordinate_axes(painter)
                self.assertEqual(draw.call_count,3)
                for axis,call in enumerate(draw.call_args_list):
                    np.testing.assert_array_equal(call.args[1],np.zeros(3))
                    np.testing.assert_array_equal(call.args[2],np.eye(3)[axis]*.06)
            self.assertEqual(view.coordinate_frame_name,'当前 Base')
            view.set_cloud([[1.7,2.6,3.4]],fit=False)
            view.fit_view()
            uv,_,valid=view.project(np.vstack((np.zeros(3),np.eye(3)*.07)))
            self.assertTrue(valid.all())
            self.assertTrue(all(view.rect().contains(QtCore.QPointF(*point).toPoint()) for point in uv))
            self.assertEqual(editor.doc.payload(),original)
            editor.doc.frame='capture_robot_base';editor.refresh()
            self.assertEqual(view.coordinate_frame_name,'采图 Base')
            self.assertTrue(any('采图 Base' in widget.title() for widget in editor.findChildren(QtWidgets.QGroupBox)))
            editor.doc.frame='reference';editor.refresh()
            self.assertEqual(view.coordinate_frame_name,'reference')
        finally:painter.end()

    def test_switch_changes_table_inputs_axes_and_curve_without_geometry_dirty_or_history(self):
        editor=self.editor;editor.table.selectRow(1)
        original=json.dumps(editor.doc.payload(),sort_keys=True);undo=list(editor.doc._undo)
        expected=self.tcp()
        self.assertIn('刷头TCP',editor.table.horizontalHeaderItem(1).text())
        self.assertIn('刷头TCP',editor.pose_role_note.text())
        self.assert_segment_equal(editor.view.segments[0],expected)
        np.testing.assert_allclose([s.value() for s in editor.pose_spins[:3]],expected.xyz[1]*1000,atol=.00051)
        for i in range(3):
            np.testing.assert_allclose([float(editor.table.item(i,c).text()) for c in range(1,4)],
                expected.xyz[i]*1000,atol=.00051)
        editor.set_pose_display_role('flange');editor.set_pose_display_role('tcp')
        self.assertEqual(json.dumps(editor.doc.payload(),sort_keys=True),original)
        self.assertEqual(editor.doc._undo,undo);self.assertFalse(editor.doc.dirty)

    def test_tcp_apply_pose_inverse_not_double_compensation(self):
        editor=self.editor;self.tcp();editor.table.selectRow(0)
        values=[155,-25,92,125,-15,30]
        for field,value in zip(editor.pose_spins,values):field.setValue(value)
        target=matrix(np.array(values[:3])/1000,Rotation.from_euler('xyz',values[3:],degrees=True).as_quat())
        editor.apply_pose();actual=editor.doc.segments[0]
        np.testing.assert_allclose(matrix(actual.xyz[0],actual.quat[0]),target@np.linalg.inv(tool_matrix(editor.doc)),atol=1e-12)
        self.assertEqual(editor.doc.pose_role,'zero_tool_flange')
        np.testing.assert_allclose(editor.view.segments[0].xyz[0],target[:3,3],atol=1e-12)

    def test_table_edit_uses_tcp_and_canonical_metadata_remains_flange(self):
        editor=self.editor;before=self.tcp().xyz[0].copy()
        editor.table.item(0,1).setText('155.000')
        actual=editor._display_segment().xyz[0]
        self.assertAlmostEqual(actual[0],.155)
        np.testing.assert_allclose(actual[1:],np.round(before[1:]*1000,3)/1000,atol=1e-12)
        self.assertEqual(editor.doc.pose_role,'zero_tool_flange')

    def test_drag_rotation_keeps_tcp_point_and_changes_flange_origin(self):
        editor=self.editor;before=self.tcp();oldflange=editor.doc.segments[0].xyz[0].copy()
        quat=Rotation.from_euler('xyz',[130,45,-22],degrees=True).as_quat()
        editor.rotate_point(0,0,quat);after=editor._display_segment()
        np.testing.assert_allclose(after.xyz[0],before.xyz[0],atol=1e-12)
        np.testing.assert_allclose(Rotation.from_quat(after.quat[0]).as_matrix(),Rotation.from_quat(quat).as_matrix(),atol=1e-12)
        self.assertGreater(np.linalg.norm(editor.doc.segments[0].xyz[0]-oldflange),.01)

    def test_failed_point_focus_scopes_viewport_drags_and_reports_commit_identity(self):
        editor=self.editor;self.tcp();view=self.drag_view()
        events=[]
        editor.document_refreshed.connect(lambda:events.append(editor.failed_pose_edit))
        editor.focus_failed_pose(0,0,mode='translate')
        self.assertEqual((editor.active,editor.selected,view.mode),(0,0,'translate'))
        before=editor._display_segment()
        pixels,_,valid=view.project(before.xyz)
        self.assertTrue(valid.all())
        offset=np.array([12.,-8.])
        self.pointer(view,QtCore.QEvent.MouseButtonPress,pixels[1])
        self.pointer(view,QtCore.QEvent.MouseButtonRelease,pixels[1]+offset)
        self.assertEqual(editor.selected,0)
        self.assert_segment_equal(editor._display_segment(),before)
        self.assertFalse(any(events))

        self.pointer(view,QtCore.QEvent.MouseButtonPress,pixels[0])
        self.pointer(view,QtCore.QEvent.MouseButtonRelease,pixels[0]+offset)
        moved=editor._display_segment()
        self.assertGreater(np.linalg.norm(moved.xyz[0]-before.xyz[0]),.001)
        np.testing.assert_allclose(moved.xyz[1:],before.xyz[1:],atol=1e-12)
        np.testing.assert_allclose(moved.quat,before.quat,atol=1e-12)
        self.assertEqual(events[-1],dict(document=editor.doc,segment=0,index=0,mode='translate',role='tcp'))
        self.assertIsNone(editor.failed_pose_edit)

        editor.focus_failed_pose(0,0,mode='rotate')
        pixels,_,valid=view.project(moved.xyz)
        self.assertTrue(valid[0])
        self.pointer(view,QtCore.QEvent.MouseButtonPress,pixels[0])
        self.pointer(view,QtCore.QEvent.MouseButtonRelease,pixels[0]+[18.,0.])
        rotated=editor._display_segment()
        np.testing.assert_allclose(rotated.xyz,moved.xyz,atol=1e-12)
        np.testing.assert_allclose(rotated.quat[1:],moved.quat[1:],atol=1e-12)
        self.assertGreater((Rotation.from_quat(rotated.quat[0]).inv()*Rotation.from_quat(moved.quat[0])).magnitude(),.1)
        self.assertEqual(events[-1],dict(document=editor.doc,segment=0,index=0,mode='rotate',role='tcp'))
        self.assertIsNone(editor.failed_pose_edit)

        editor.clear_failed_pose_focus()
        self.assertEqual(view.mode,'orbit')
        editor.move_point(0,1,rotated.xyz[1]+[.01,0.,0.])
        self.assertIsNone(events[-1])

    def test_batch_rotation_preserves_each_selected_tcp_xyz(self):
        editor=self.editor;before=self.tcp()
        editor.table.selectRow(0)
        editor.table.selectionModel().select(editor.table.model().index(2,0),
            QtCore.QItemSelectionModel.Select|QtCore.QItemSelectionModel.Rows)
        for field,value in zip(editor.pose_spins[3:],[125,20,-30]):field.setValue(value)
        editor.apply_rotation();after=editor._display_segment()
        np.testing.assert_allclose(after.xyz,before.xyz,atol=1e-12)
        self.assert_segment_equal(Segment(after.xyz[1:2],after.quat[1:2]),Segment(before.xyz[1:2],before.quat[1:2]))
        for index in (0,2):np.testing.assert_allclose(Rotation.from_quat(after.quat[index]).as_matrix(),
            Rotation.from_euler('xyz',[125,20,-30],degrees=True).as_matrix(),atol=1e-12)

    def test_cloud_move_and_add_use_tcp_xyz(self):
        editor=self.editor;before=self.tcp();p=np.array([.15,.03,-.02])
        editor.move_point(0,0,p);after=editor._display_segment()
        np.testing.assert_allclose(after.xyz[0],p,atol=1e-12)
        np.testing.assert_allclose(Rotation.from_quat(after.quat[0]).as_matrix(),Rotation.from_quat(before.quat[0]).as_matrix(),atol=1e-12)
        editor.add_point(p+[.01,0,0]);after=editor._display_segment()
        np.testing.assert_allclose(after.xyz[-1],p+[.01,0,0],atol=1e-12)
        np.testing.assert_allclose(Rotation.from_quat(after.quat[-1]).as_matrix(),Rotation.from_quat(before.quat[-1]).as_matrix(),atol=1e-12)

    def test_insert_interpolates_displayed_tcp_not_flange(self):
        editor=self.editor;before=self.tcp();editor.table.selectRow(0);editor.insert_point()
        after=editor._display_segment()
        np.testing.assert_allclose(after.xyz[1],(before.xyz[0]+before.xyz[1])/2,atol=1e-12)
        expected=Slerp([0,1],Rotation.from_quat(before.quat[:2]))([.5]).as_matrix()[0]
        np.testing.assert_allclose(Rotation.from_quat(after.quat[1]).as_matrix(),expected,atol=1e-12)

    def test_resample_and_smooth_operate_on_displayed_tcp_curve(self):
        editor=self.editor;before=self.tcp();editor.snap.setChecked(False)
        editor.step.setValue(20);editor.max_deviation.setValue(1000)
        expected,_=resample(before,.02,editor.strength.value(),None,editor.max_snap.value()/1000)
        editor.process_curve(True);self.assert_segment_equal(editor._display_segment(),expected)

    def test_generate_and_smooth_orientation_preserve_tcp_positions(self):
        editor=self.editor;before=self.tcp();editor.orientation.setCurrentIndex(0)
        editor.generate_orientation();after=editor._display_segment()
        np.testing.assert_allclose(after.xyz,before.xyz,atol=1e-12)
        np.testing.assert_allclose(Rotation.from_quat(after.quat).as_matrix()[:,:,2],np.tile([0,0,-1],(3,1)),atol=1e-12)
        editor.rotate_point(0,1,Rotation.from_euler('xyz',[130,20,30],degrees=True).as_quat())
        xyz=editor._display_segment().xyz.copy();editor.smooth_rotation()
        np.testing.assert_allclose(editor._display_segment().xyz,xyz,atol=1e-12)

    def test_undo_redo_remain_canonical_and_role_is_not_an_edit(self):
        editor=self.editor;original=copy.deepcopy(editor.doc.payload());before=self.tcp()
        editor.move_point(0,0,before.xyz[0]+[.01,0,0]);edited=copy.deepcopy(editor.doc.payload())
        editor.set_pose_display_role('flange');editor.undo()
        self.assertEqual(editor.doc.payload(),original)
        editor.set_pose_display_role('tcp');editor.redo();self.assertEqual(editor.doc.payload(),edited)

    def test_save_while_displaying_tcp_exports_original_canonical_flange_once(self):
        editor=self.editor;_,editor.doc=generated();editor.refresh()
        before=td.flange_payload(editor.doc);editor.set_pose_display_role('tcp')
        with tempfile.TemporaryDirectory() as temp:
            path=td.save_geometry(editor.doc,Path(temp)/'saved.json')
            saved=json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(saved['target_frame'],'zero_tool_flange')
            self.assertTrue(saved['tcp_compensation_applied'])
            self.assertEqual(saved['segments'],before['segments'])
            self.assertAlmostEqual(saved['segments'][0]['poses'][0]['T_base_from_flange'][2][3],.403)
            self.assertAlmostEqual(saved['segments'][0]['poses'][0]['T_base_from_tool'][2][3],.03)

    def test_missing_tcp_definition_is_explicit_and_never_mutates(self):
        editor=self.editor;editor.doc.metadata={};before=copy.deepcopy(editor.doc.payload())
        with self.assertRaisesRegex(ValueError,'TCP'):editor.set_pose_display_role('tcp')
        self.assertEqual(editor.pose_display_role,'flange');self.assertEqual(editor.doc.payload(),before)
        with self.assertRaises(ValueError):editor.set_pose_display_role('tool')

    def test_restriction_pick_is_raw_base_cloud_xyz_no_tcp_conversion_or_trajectory_change(self):
        editor=self.editor;self.tcp();editor.mode.setCurrentIndex(editor.mode.findData('rotate'))
        original=copy.deepcopy(editor.doc.payload());received=[]
        editor.restriction_point_picked.connect(lambda p:received.append(p))
        editor.set_restriction_pick(True);self.assertEqual(editor.mode.currentData(),'add')
        point=np.array([.11,.22,.33]);editor.add_point(point)
        self.assertEqual(len(received),1);np.testing.assert_array_equal(received[0],point)
        self.assertEqual(editor.mode.currentData(),'rotate');self.assertFalse(editor._restriction_pick)
        self.assertEqual(editor.doc.payload(),original);self.assertFalse(editor.doc._undo)

    def test_pick_cancel_restores_mode_and_invalid_pick_keeps_document(self):
        editor=self.editor;original=copy.deepcopy(editor.doc.payload())
        editor.set_restriction_pick(True);editor.set_restriction_pick(False)
        self.assertEqual(editor.mode.currentData(),'orbit')
        editor.set_restriction_pick(True)
        with self.assertRaises(ValueError):editor.add_point([float('nan'),0,0])
        self.assertEqual(editor.doc.payload(),original)


if __name__=='__main__':unittest.main(verbosity=2)
