"""TCP coverage is an editable preview, with independent geometry and export."""
import csv
from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory
import unittest

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'stage'))

import numpy as np
from PyQt5 import QtCore, QtWidgets
from scipy.spatial.transform import Rotation

from trajectory_editor.core import COVERAGE_MODEL, Document, Segment, resample, smooth_orientations
from trajectory_editor.coverage import disk_rings, preview_disks
from trajectory_editor.gui import TrajectoryEditor
from ui.panels.authoring_panel import FlangeEditor


def segment():
    return Segment([[0., 0., 0.], [.1, 0., 0.], [.2, 0., 0.]], radius_m=[.01,.02,.04])


class CoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_saved_and_bound_tcp_project_retains_radii_and_legacy_defaults(self):
        document = Document([segment()], default_radius_m=.031)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cloud = root/'surface.xyz'
            cloud.write_text('0 0 0\n', encoding='utf-8')
            document.cloud_path = str(cloud)
            document.save(root/'project.json')
            restored = Document.load(root/'project.json')
            self.assertEqual(restored.default_radius_m,.031)
            self.assertEqual(restored.cloud_path,str(cloud))
            self.assertEqual(restored.payload()['coverage_model'],COVERAGE_MODEL)
            np.testing.assert_array_equal(restored.segments[0].radius_m,[.01,.02,.04])
            exported = document.export(root/'out')
            with (exported/'tcp_poses.csv').open(encoding='utf-8') as stream:
                self.assertEqual([float(row['coverage_radius_mm']) for row in csv.DictReader(stream)], [10.,20.,40.])
            self.assertTrue((exported/'trajectory.poly.meta.json').is_file())
            np.testing.assert_array_equal(Document.load(exported/'tcp_poses.json').segments[0].radius_m,[.01,.02,.04])
        payload = document.payload()
        for name in ('coverage_model','default_coverage_radius_m'):
            payload.pop(name)
        payload['segments'][0].pop('coverage_radius_m')
        np.testing.assert_array_equal(Document.from_payload(payload).segments[0].radius_m,[.025]*3)
        payload['segments'][0]['coverage_radius_m'] = [.02,-.01,.02]
        with self.assertRaises(ValueError):
            Document.from_payload(payload)

    def test_resampling_orientation_and_coverage_projection(self):
        original = segment()
        updated,_ = resample(original,.05)
        np.testing.assert_allclose(updated.radius_m,[.01,.015,.02,.03,.04])
        np.testing.assert_array_equal(smooth_orientations(original).radius_m,original.radius_m)
        xyz,quats,radii,capped = preview_disks(original,max_disks=11)
        self.assertTrue(capped)
        np.testing.assert_allclose(xyz[[0,-1]],original.xyz[[0,-1]])
        np.testing.assert_allclose(radii[[0,-1]],original.radius_m[[0,-1]])
        q = Rotation.from_euler('y',90,degrees=True).as_quat()
        ring = disk_rings([[0.,0.,0.]],[q],[.025])[0]
        np.testing.assert_allclose(ring[:,0],0.,atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(ring,axis=1),.025,atol=1e-12)

    def test_embedded_radius_controls_and_preview_preserve_position_and_orientation(self):
        editor = TrajectoryEditor(document=Document([segment()]),embedded=True)
        self.addCleanup(editor.deleteLater)
        editor.resize(1300,900)
        editor.show()
        self.app.processEvents()
        self.assertTrue(editor.radius_group.isVisible())
        self.assertEqual(editor.table.columnCount(),9)
        original = editor.doc.segments[0]
        xyz,quat = original.xyz.copy(),original.quat.copy()
        editor.table.selectRow(0)
        editor.table.selectionModel().select(editor.table.model().index(2,0),
            QtCore.QItemSelectionModel.Select | QtCore.QItemSelectionModel.Rows)
        editor.radius.setValue(48)
        editor.btn_apply_radius.click()
        np.testing.assert_array_equal(original.radius_m,[.048,.02,.048])
        np.testing.assert_array_equal(original.xyz,xyz)
        np.testing.assert_array_equal(original.quat,quat)
        editor.undo()
        np.testing.assert_array_equal(editor.doc.segments[0].radius_m,[.01,.02,.04])
        editor.redo()
        editor.table.item(2,8).setText('35')
        self.assertEqual(editor.doc.segments[0].radius_m[2],.035)
        editor.select_from_view(0,0)
        editor.insert_point()
        np.testing.assert_allclose(editor.doc.segments[0].radius_m,[.048,.034,.02,.035])
        editor.reorder(1)
        editor.reverse_segment()
        np.testing.assert_allclose(editor.doc.segments[0].radius_m,[.035,.034,.02,.048])
        editor.new_radius.setValue(31)
        editor.new_radius.editingFinished.emit()
        editor.add_point([.25,.1,0.])
        self.assertEqual(editor.doc.segments[0].radius_m[-1],.031)
        editor.view.fit_view()
        editor.show_sweep.setChecked(True)
        enabled = editor.view.grab().toImage()
        enabled_bits = enabled.bits().asstring(enabled.byteCount())
        editor.show_coverage.setChecked(False)
        editor.show_sweep.setChecked(False)
        disabled = editor.view.grab().toImage()
        self.assertNotEqual(enabled_bits,disabled.bits().asstring(disabled.byteCount()))

    def test_flange_editor_no_coverage_fields_or_view(self):
        doc = Document([segment()],frame='current_robot_base',pose_role='zero_tool_flange')
        editor = FlangeEditor(document=doc,embedded=True)
        self.addCleanup(editor.deleteLater)
        self.assertTrue(editor.radius_group.isHidden())
        self.assertTrue(editor.coverage_controls.isHidden())
        self.assertFalse(editor.view.show_coverage or editor.view.show_sweep)
        self.assertEqual(editor.table.columnCount(),8)
        self.assertNotIn('default_coverage_radius_m',doc.payload())
        self.assertNotIn('coverage_radius_m',doc.payload()['segments'][0])


if __name__=='__main__':
    unittest.main(verbosity=2)
