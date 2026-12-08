"""Display-only forbidden regions: current Base mm -> m, no TCP/world offset."""
import copy
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
import numpy as np
from scipy.spatial.transform import Rotation
from PyQt5 import QtCore,QtGui,QtWidgets
from trajectory_editor.core import Document,Segment
from trajectory_editor.pose_display import display_segment
from trajectory_editor.view import EditorView
from cleanbot_hardware.restriction_points import empty_config


def fixture(enabled=True):
    value=empty_config();value.update(enabled=enabled,clearance_mm=5.)
    value['points']=[{'id':'P1','label':'避开支架','center_mm':[125.,-250.,40.],
                     'radius_mm':15.,'enabled':True},
                    {'id':'P2','label':'备用点','center_mm':[-100.,20.,80.],
                     'radius_mm':25.,'enabled':False}]
    return value


class RecordingPainter:
    def __init__(self):self.lines=[];self.labels=[];self.ellipses=[];self.pen=None;self.pens=[]
    def save(self):pass
    def restore(self):pass
    def setRenderHint(self,*_):pass
    def setPen(self,pen):
        self.pen=pen;self.pens.append(pen)
    def setBrush(self,*_):pass
    def drawPolyline(self,polygon):self.lines.append(polygon)
    def drawLine(self,*line):self.lines.append(line)
    def drawEllipse(self,*ellipse):self.ellipses.append(ellipse)
    def drawText(self,*text):self.labels.append(text[-1])


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.network=patch('socket.socket.connect',side_effect=AssertionError('restriction viewport must not access network'))
        self.network.start();self.addCleanup(self.network.stop)
        self.view=EditorView();self.view.resize(800,600);self.addCleanup(self.dispose)

    def dispose(self):
        self.view.close();self.view.deleteLater()
        QtWidgets.QApplication.sendPostedEvents(None,QtCore.QEvent.DeferredDelete);self.app.processEvents()

    def record_overlay(self):
        painter=RecordingPainter();self.view.fit_view();self.view._draw_restriction_points(painter)
        return painter

    def test_empty_default_and_none_leave_no_overlay(self):
        self.assertEqual(self.view.restriction_spheres,[])
        painter=RecordingPainter();self.view._draw_restriction_points(painter)
        self.assertFalse(painter.lines or painter.labels)
        self.view.set_restriction_points(fixture());self.view.set_restriction_points(None)
        self.assertEqual(self.view.restriction_spheres,[])

    def test_effective_radius_mm_to_base_m_exactly_once(self):
        config=fixture();original=copy.deepcopy(config);self.view.set_restriction_points(config)
        first,second=self.view.restriction_spheres
        np.testing.assert_array_equal(first['center_m'],[.125,-.250,.040])
        self.assertAlmostEqual(first['radius_m'],.020);self.assertAlmostEqual(second['radius_m'],.030)
        self.assertEqual(first['rings'].shape,(3,49,3))
        for sphere in (first,second):
            distances=np.linalg.norm(sphere['rings']-sphere['center_m'],axis=2)
            np.testing.assert_allclose(distances,sphere['radius_m'],atol=1e-12)
        self.assertEqual(config,original)
        config['points'][0]['center_mm'][2]=900
        self.assertEqual(self.view.restriction_config,original)

    def test_three_red_great_circles_center_and_id_effective_radius_label(self):
        self.view.set_restriction_points(fixture());painter=self.record_overlay()
        self.assertEqual(len(painter.lines),6);self.assertEqual(len(painter.ellipses),2)
        self.assertTrue(any('P1' in text and 'R=20mm' in text for text in painter.labels))
        self.assertTrue(any('P2' in text and '未启用/不检查' in text for text in painter.labels))
        colors=[pen.color().name() for pen in painter.pens if isinstance(pen,QtGui.QPen)]
        self.assertIn('#ff5d66',colors);self.assertIn('#87929e',colors)

    def test_disabled_global_is_gray_and_not_checked_explicitly(self):
        self.view.set_restriction_points(fixture(False));painter=self.record_overlay()
        self.assertTrue(all(not point['active'] for point in self.view.restriction_spheres))
        self.assertTrue(any('总开关关闭' in text and '不参与检查' in text for text in painter.labels))
        colors=[pen.color().name() for pen in painter.pens if isinstance(pen,QtGui.QPen)]
        self.assertNotIn('#ff5d66',colors)

    def test_cylinder_nominal_and_clearance_preview_stay_in_current_base(self):
        row=dict(id='C1',label='支柱',center_mm=[250.,-100.,450.],enabled=True,
                 radius_mm=60.,height_mm=280.,rpy_deg=[32.,-15.,41.])
        config=empty_config()
        config.update(enabled=True,clearance_mm=8.,cylinders=[row])
        view=self.view
        view.set_restriction_points(config)
        saved=view.restriction_cylinders[0]
        rotation=Rotation.from_euler('xyz',row['rpy_deg'],degrees=True)
        for name,radius,half_height in (('rings',.060,.140),('clearance_rings',.068,.148)):
            local=rotation.inv().apply((saved[name]-saved['center_m']).reshape(-1,3)).reshape(2,49,3)
            np.testing.assert_allclose(np.linalg.norm(local[:,:,:2],axis=2),radius,atol=1e-12)
            np.testing.assert_allclose(local[0,:,2],-half_height,atol=1e-12)
            np.testing.assert_allclose(local[1,:,2],half_height,atol=1e-12)
        np.testing.assert_allclose(saved['center_m'],[.25,-.10,.45])

        preview=dict(row,radius_mm=80.)
        view.set_restriction_preview(region=preview,selected_id='C1',clearance_mm=8.)
        painter=self.record_overlay()
        self.assertTrue(any('C1' in text and 'R 60 / H 280' in text for text in painter.labels))
        self.assertTrue(any('草稿' in text and 'R 80 / H 280' in text for text in painter.labels))
        self.assertTrue(any(isinstance(pen,QtGui.QPen) and pen.style()==QtCore.Qt.DotLine for pen in painter.pens))
        self.assertEqual(view.restriction_config,config)
        self.assertEqual(saved['radius_mm'],60.)
        for vertices in (saved['vertices'],view._draft_region['vertices']):
            _,_,visible=view.project(vertices)
            self.assertTrue(visible.all())
        view.set_restriction_preview()
        view.set_restriction_points(dict(config,enabled=False))
        painter=self.record_overlay()
        self.assertFalse(view.restriction_cylinders[0]['active'])
        self.assertTrue(any('C1' in text and '未启用/不检查' in text for text in painter.labels))

    def test_no_second_tcp_or_world_900mm_transform(self):
        doc=Document([Segment([[.1,.2,.403]],Rotation.from_euler('x',180,degrees=True).as_quat().reshape(1,4))],
            frame='current_robot_base',pose_role='zero_tool_flange',metadata={
                'geometry_template':{'settings':{'tcp_pose':[0,0,.373,0,0,0]}}})
        tcp=display_segment(doc,doc.segments[0],'tcp')
        self.view.set_cloud(np.array([[.125,-.25,.04],[.1,.2,.03]]),fit=False)
        self.view.set_segments([tcp],(0,0));self.view.mode='rotate';before=doc.payload()
        cloud=self.view.points.copy();path=self.view.segments[0].xyz.copy()
        self.view.set_restriction_points(fixture());self.record_overlay()
        np.testing.assert_allclose(self.view.restriction_spheres[0]['center_m'],[.125,-.25,.04],atol=1e-12)
        np.testing.assert_array_equal(self.view.points,cloud);np.testing.assert_array_equal(self.view.segments[0].xyz,path)
        np.testing.assert_allclose(path,[[.1,.2,.03]],atol=1e-12)
        self.assertEqual(self.view.mode,'rotate');self.assertEqual(doc.payload(),before)

    def test_reject_wrong_frame_units_and_preserve_previous_valid_overlay(self):
        self.view.set_restriction_points(fixture());old=self.view.restriction_config
        for key,value in (('frame','world'),('units','m')):
            bad=fixture();bad[key]=value
            with self.assertRaises(ValueError):self.view.set_restriction_points(bad)
            self.assertEqual(self.view.restriction_config,old)

    def test_actual_qt_paint_and_fit_do_not_modify_overlay_coordinates(self):
        self.view.set_restriction_points(fixture());self.view.fit_view()
        before=[s['center_m'].copy() for s in self.view.restriction_spheres]
        self.view.show();self.app.processEvents();image=self.view.grab().toImage()
        self.assertFalse(image.isNull())
        for point,old in zip(self.view.restriction_spheres,before):np.testing.assert_array_equal(point['center_m'],old)
        for sphere in self.view.restriction_spheres:
            _,_,valid=self.view.project(sphere['rings'].reshape(-1,3));self.assertTrue(valid.all())


if __name__=='__main__':unittest.main(verbosity=2)
