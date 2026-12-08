"""⑥ edits revoke obsolete ⑦ files; projection/import remain canonical and offline."""
from dataclasses import asdict
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
import numpy as np
from PyQt5 import QtCore,QtGui,QtWidgets
import config
from calib import trajectory_document as td
from cleanbot_hardware.client import HardwareConfig
from cleanbot_hardware.editor_program import export
from robot.arm_client import ArmClient
from test_editor_handoff import fixture
from test_workflow import generated


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.original_paths={name:value for name in dir(config)
            if isinstance((value:=getattr(config,name)),Path)}
        old_root=config.ROOT_DIR
        for name,value in self.original_paths.items():
            if value.is_relative_to(old_root):setattr(config,name,self.root/value.relative_to(old_root))
        self.old_log=os.environ.get('CLEANBOT_DIAGNOSTICS_ROOT')
        os.environ['CLEANBOT_DIAGNOSTICS_ROOT']=str(self.root/'logs')
        (self.root/'motion_data').mkdir()
        (self.root/'motion_data/config.json').write_text(json.dumps(asdict(HardwareConfig())),encoding='utf-8')
        QtCore.QSettings.setDefaultFormat(QtCore.QSettings.IniFormat)
        QtCore.QSettings.setPath(QtCore.QSettings.IniFormat,QtCore.QSettings.UserScope,str(self.root/'settings'))
        self.patches=[]
        def forbidden(*a,**kw):raise AssertionError('Geometry revocation must not access a device')
        for name in ('connect','get_state','power_on','power_off','movej','movel','movej_p'):
            p=patch.object(ArmClient,name,side_effect=forbidden);p.start();self.patches.append(p)
        from ui.main_window import MainWindow
        self.window=MainWindow();self.window.show();self.app.processEvents()
        self.author=self.window.authoring_panel;self.ik=self.author.ik_panel
        _,doc=generated();self.source=td.save_geometry(doc,self.root/'original.json')
        self.author.import_path(self.source);self.app.processEvents()
        fixture_root=self.root/'bundle_source';fixture_root.mkdir()
        models,report,_=fixture(fixture_root);self.program_path=export(report,models)
        self.execution=self.window.trajectory_panel;self.w=self.execution.window
        self.w.import_path(self.program_path);self.app.processEvents()
        self.assertIsNotNone(self.w.service.program)

    def tearDown(self):
        self.w.normal_busy=False;self.w.service.busy=False
        self.window.close();self.app.processEvents()
        from ui.lifecycle import dispose_closed_window
        dispose_closed_window(self.app,self.window)
        for p in reversed(self.patches):p.stop()
        for name,value in self.original_paths.items():setattr(config,name,value)
        if self.old_log is None:os.environ.pop('CLEANBOT_DIAGNOSTICS_ROOT',None)
        else:os.environ['CLEANBOT_DIAGNOSTICS_ROOT']=self.old_log
        self.temp.cleanup()

    def assert_cleared(self):
        service=self.w.service
        self.assertIsNone(service.program);self.assertIsNone(service.path);self.assertIsNone(service.digest)
        self.assertFalse(service.prechecked or service.config.allow_motion)
        self.assertEqual(service.config.approved_program_sha256,'')
        self.assertFalse(self.w.path.text() or self.w.summary.toPlainText())
        self.assertFalse(self.w.confirm.isChecked() or self.w.identity_confirm.isChecked())
        self.assertFalse(self.w.execute_btn.isEnabled())
        self.assertFalse(self.execution.compact.live_view.canvas.targets)
        self.assertIn('几何',self.w.progress.text())

    def test_real_xyz_edit_clears_program_path_targets_and_authorization(self):
        self.w.service.prechecked=True;self.w.confirm.setChecked(True)
        raw=self.program_path.read_bytes()
        editor=self.author.editor
        self.window.tabs.setCurrentIndex(5);self.app.processEvents()
        editor.drag_points.setChecked(True)
        view=editor.view;view.camera.target=editor._display_segment().xyz[0].copy()
        view.camera.distance=.55;view.preset('iso')
        start=view.project(editor._display_segment().xyz[:1])[0][0]
        delta=np.array([32.,12.])
        for kind,point,button,buttons in (
                (QtCore.QEvent.MouseButtonPress,start,QtCore.Qt.LeftButton,QtCore.Qt.LeftButton),
                (QtCore.QEvent.MouseMove,start+delta,QtCore.Qt.NoButton,QtCore.Qt.LeftButton)):
            self.app.sendEvent(view,QtGui.QMouseEvent(kind,QtCore.QPointF(*point),button,buttons,QtCore.Qt.NoModifier))
        self.assertIsNotNone(view._preview)
        self.assertEqual(self.w.service.path,self.program_path.resolve())
        self.app.sendEvent(view,QtGui.QMouseEvent(QtCore.QEvent.MouseButtonRelease,QtCore.QPointF(*(start+delta)),
            QtCore.Qt.LeftButton,QtCore.Qt.NoButton,QtCore.Qt.NoModifier))
        self.assert_cleared()
        self.assertEqual(len(editor.doc._undo),1)
        self.assertEqual(self.program_path.read_bytes(),raw)

    def test_tcp_edit_writes_canonical_and_clears_obsolete_program(self):
        self.ik.position_reference.setCurrentIndex(self.ik.position_reference.findData('tcp'))
        displayed=self.author.editor._display_segment();target=displayed.xyz[0]+[.002,0,0]
        self.author.editor.move_point(0,0,target)
        np.testing.assert_allclose(self.author.editor._display_segment().xyz[0],target,atol=1e-12)
        self.assertEqual(self.author.editor.doc.pose_role,'zero_tool_flange')
        self.assert_cleared()

    def test_role_reference_seed_and_tolerance_changes_keep_explicit_file_but_revoke_confirm(self):
        original_program=self.w.service.program;original=td.flange_payload(self.author.editor.doc)['segments']
        self.w.service.prechecked=True;self.w.confirm.setChecked(True)
        self.ik.position_reference.setCurrentIndex(self.ik.position_reference.findData('tcp'))
        self.assertIs(self.w.service.program,original_program)
        self.assertEqual(td.flange_payload(self.author.editor.doc)['segments'],original)
        self.assertFalse(self.w.confirm.isChecked() or self.w.service.prechecked)
        self.assertIn('尚未进入⑧当前文件',self.w.progress.text())
        for operation in (lambda:self.ik.seed_fields[0].setValue(1),
                          lambda:self.ik.limit_fields[0][0].setValue(-1)):
            self.w.service.prechecked=True;self.w.confirm.setChecked(True);operation()
            self.assertIs(self.w.service.program,original_program)
            self.assertFalse(self.w.confirm.isChecked() or self.w.service.prechecked)

    def test_plain_display_switch_does_not_change_geometry_or_clear_file(self):
        from calib.ik_constraints import geometry_key
        original_program=self.w.service.program;before=geometry_key(self.author.editor.doc)
        self.author.editor.set_pose_display_role('tcp')
        self.author.editor.set_pose_display_role('flange')
        self.assertEqual(geometry_key(self.author.editor.doc),before)
        self.assertIs(self.w.service.program,original_program)

    def test_busy_edit_defers_revocation_until_same_thread_completion_signal(self):
        original_program=self.w.service.program;original_path=self.w.service.path
        self.w.normal_busy=True
        self.author.editor.move_point(0,0,self.author.editor._display_segment().xyz[0]+[.003,0,0])
        self.assertTrue(self.ik._pending_geometry_revocation)
        self.assertIs(self.w.service.program,original_program)
        self.assertEqual(self.w.service.path,original_path)
        self.w.activity_changed.emit()
        self.assertIs(self.w.service.program,original_program)
        self.w.normal_busy=False;self.w.activity_changed.emit()
        self.assertFalse(self.ik._pending_geometry_revocation)
        self.assert_cleared()

    def test_missing_tcp_import_in_tcp_view_is_atomic_and_valid_import_still_works(self):
        self.ik.position_reference.setCurrentIndex(self.ik.position_reference.findData('tcp'))
        doc=self.author.editor.doc;payload=copy.deepcopy(doc.payload());program=self.w.service.program
        bad=td.flange_payload(doc);bad['settings'].pop('tcp_pose')
        bad_path=self.root/'missing_tcp.json';bad_path.write_text(json.dumps(bad),encoding='utf-8')
        self.author.import_path(bad_path)
        self.assertIs(self.author.editor.doc,doc)
        self.assertEqual(self.author.editor.doc.payload(),payload)
        self.assertIs(self.w.service.program,program)
        self.assertFalse(self.author.editor._updating)
        self.assertIn('TCP',self.author.note.text())
        good=td.flange_payload(doc);good['segments'][0]['poses'][0].pop('pose_m_rad')
        good['segments'][0]['poses'][0]['T_base_from_flange'][0][3]+=.005
        good_path=self.root/'valid.json';good_path.write_text(json.dumps(good),encoding='utf-8')
        self.author.import_path(good_path)
        self.assertIsNot(self.author.editor.doc,doc)
        self.assertFalse(self.author.editor._updating)
        self.assert_cleared()

    def test_projection_error_always_restores_updating_guard(self):
        editor=self.author.editor
        with patch.object(editor,'_display_segments',side_effect=ValueError('bad TCP projection')):
            with self.assertRaisesRegex(ValueError,'bad TCP'):editor.refresh()
        self.assertFalse(editor._updating)
        editor.refresh();self.assertFalse(editor._updating)

    def test_legal_legacy_capture_import_keeps_explicit_frame_choice(self):
        legacy=td.flange_payload(self.author.editor.doc)
        for key in ('target_frame','base_frame','tcp_compensation_applied'):legacy.pop(key)
        path=self.root/'legacy.json';path.write_text(json.dumps(legacy),encoding='utf-8')
        self.assertEqual(td.classify(legacy),'legacy_flange_geometry')
        with patch.object(QtWidgets.QInputDialog,'getItem',return_value=('采图Base（尚未补偿采图后的移动）',True)):
            self.author.import_path(path)
        self.assertEqual(self.author.editor.doc.frame,'capture_robot_base')
        self.assertTrue(self.author.editor.doc.metadata['legacy_import'])
        self.assertFalse(self.author.editor._updating)
        self.assert_cleared()


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
