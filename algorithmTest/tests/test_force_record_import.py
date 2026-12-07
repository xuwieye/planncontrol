"""Cross-directory import UI: filesystem fixtures only, no SDK or robot socket."""
import json,os,socket,sys,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from PyQt5 import QtCore,QtWidgets
from cleanbot_hardware.force_record_import import describe,find_records
from ui.panels.force_record_dialog import ForceRecordDialog

def forbidden(*a,**kw):raise AssertionError('File import must not connect to a device')
socket.create_connection=forbidden
app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

def fixture(root,name,**changes):
    path=Path(root)/name/'force_capture.jsonl';path.parent.mkdir(parents=True)
    header=dict(event='header',schema='cleanbot.real_force_capture.v1',source='sdk_rm_get_force_data',
        pose_label=name,no_contact_confirmed=True,fixture='SYNTHETIC FILE PICKER TEST')
    terminal=dict(event='completed',cancelled=False,frames_unchanged=True)
    header.update(changes.pop('header',{}));terminal.update(changes)
    path.write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in (header,dict(event='sample'),terminal)),encoding='utf-8')
    (path.parent/'quality_report.json').write_text(json.dumps(dict(quality=dict(sample_count=100))),encoding='utf-8')
    return path

class Tests(unittest.TestCase):
    def setUp(self):self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.dialogs=[]
    def tearDown(self):
        for dialog in self.dialogs:
            dialog.reject();self.drain(dialog);dialog.deleteLater()
        app.sendPostedEvents(None,QtCore.QEvent.DeferredDelete);app.processEvents();self.temp.cleanup()
    def drain(self,dialog):
        deadline=time.monotonic()+5
        while dialog.worker is not None and time.monotonic()<deadline:app.processEvents();time.sleep(.002)
        self.assertIsNone(dialog.worker)
    def dialog(self):
        d=ForceRecordDialog(None,self.root);self.dialogs.append(d);d.show();app.processEvents();self.drain(d);return d
    def test_recursive_same_named_files_and_no_default_selection(self):
        paths=[fixture(self.root,'姿态'+str(i)) for i in range(3)]
        nested=fixture(self.root/'nested','姿态4')
        self.assertEqual(set(find_records(self.root)),set(paths+[nested]))
        d=self.dialog();self.assertEqual(len(d.entries),4);self.assertFalse(d.ok.isEnabled())
        self.assertEqual(d.selected_paths(),[])
        for p in paths[:2]:d.entries[str(p)][0].setCheckState(0,QtCore.Qt.Checked)
        self.assertFalse(d.ok.isEnabled())
        d.entries[str(paths[2])][0].setCheckState(0,QtCore.Qt.Checked)
        self.assertTrue(d.ok.isEnabled());self.assertEqual(set(d.selected_paths()),set(map(str,paths)))
        d.grab().save(str(ROOT/'force_record_import_gui.png'))
        d.accept();self.assertEqual(d.result(),QtWidgets.QDialog.Accepted)
    def test_multiple_folder_and_file_additions_deduplicate(self):
        first=fixture(self.root,'one');d=self.dialog()
        outside=Path(self.temp.name)/'outside'
        second=fixture(outside,'two');third=fixture(outside,'three')
        with patch.object(QtWidgets.QFileDialog,'getExistingDirectory',return_value=str(outside)):d.add_folder()
        self.drain(d)
        with patch.object(QtWidgets.QFileDialog,'getOpenFileNames',return_value=([str(first),str(second),str(third)],'')):d.add_files()
        self.drain(d);self.assertEqual(len(d.entries),3)
        d.check_all(True);self.assertEqual(len(d.selected_paths()),3)
        d.check_all(False);self.assertEqual(d.selected_paths(),[])
    def test_reopen_refreshes_new_records_and_remembers_external_files(self):
        first=fixture(self.root,'one');other_root=Path(self.temp.name)/'other'
        external=fixture(other_root,'external');latest=fixture(self.root,'new')
        d=ForceRecordDialog(None,self.root,paths=[str(first),str(external)])
        self.dialogs.append(d);d.show();app.processEvents();self.drain(d)
        self.assertEqual(set(d.entries),set(map(str,(first,external,latest))))
    def test_failed_cancelled_and_missing_declaration_are_explained(self):
        paths=[fixture(self.root,'bad',event='failed'),fixture(self.root,'cancel',cancelled=True),
               fixture(self.root,'contact',header=dict(no_contact_confirmed=False)),
               fixture(self.root,'frame',frames_unchanged=False)]
        d=self.dialog();d.check_all(True);self.assertEqual(d.selected_paths(),[])
        for p in paths:self.assertFalse(describe(p)['eligible']);self.assertTrue(describe(p)['status'])
        self.assertIn('采集失败',describe(paths[0])['status'])
    def test_missing_terminal_is_selectable_only_for_readonly_analysis(self):
        path=fixture(self.root,'partial',event='sample',source='sdk_rm_get_force_data',sequence=100)
        row=describe(path);self.assertTrue(row['eligible']);self.assertIn('仅可只读分析',row['status'])
        d=self.dialog();d.check_all(True);self.assertEqual(d.selected_paths(),[str(path)])
    def test_empty_wrong_file_and_truncated_tail_are_rejected(self):
        for i,text in enumerate(('', '{}', '{bad json', '[]\n[]')):
            p=self.root/(str(i)+'.jsonl');p.write_text(text)
            self.assertFalse(describe(p)['eligible'])
        p=self.root/'large.jsonl';p.write_text('x'*300000)
        self.assertIn('过大',describe(p)['status'])
    def test_cancel_scanning_defers_close_until_thread_finished(self):
        p=fixture(self.root,'one')
        def slow(*a):
            for i in range(30):time.sleep(.02);yield p
        with patch('ui.panels.force_record_dialog.find_records',side_effect=slow):
            d=ForceRecordDialog(None,self.root);self.dialogs.append(d);d.show();app.processEvents()
            self.assertIsNotNone(d.worker);self.assertFalse(d.cancel_scan_and_close())
            self.drain(d)
            self.assertEqual(d.result(),QtWidgets.QDialog.Rejected)
    def test_cancel_before_initial_scan_never_starts_thread(self):
        d=ForceRecordDialog(None,self.root);self.dialogs.append(d);d.reject();app.processEvents()
        self.assertIsNone(d.worker)

if __name__=='__main__':sys.argv=sys.argv[:1];unittest.main(verbosity=2)
