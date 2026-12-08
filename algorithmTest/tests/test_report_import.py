"""Report-to-program resolution: offline fixtures and optional existing real files only."""
import copy
import json
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from test_editor_handoff import fixture
from cleanbot_hardware import editor_program as ep
from cleanbot_hardware.client import load_program,RobotError,RealManClient,HardwareConfig
from cleanbot_hardware.gui_service import GuiService


def forbidden(*_a,**_kw):raise AssertionError('No connection, motion, or unexpected export permitted')


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.data,self.path,self.report=fixture(self.root)
        self.network=patch.object(socket,'create_connection',forbidden);self.network.start()
        self.connection=patch.object(RealManClient,'connect',forbidden);self.connection.start()
    def tearDown(self):
        self.network.stop();self.connection.stop();self.temp.cleanup()
    def write(self):self.path.write_text(json.dumps(self.report),encoding='utf-8')
    def test_reuses_exact_report_bundle_without_new_export(self):
        original=ep.export(self.path,self.data)
        with patch.object(ep,'export',forbidden):path,info=ep.resolve_report_program(self.path,self.data)
        self.assertEqual(path,original.resolve());self.assertEqual(info['resolution'],'existing_bound_program')
        self.assertEqual(info['report_sha256'],ep.digest(self.path));self.assertEqual(info['points'],2)
        self.assertFalse(info['physical_motion_sent'])
    def test_exports_full_report_only_when_no_bound_bundle_exists(self):
        path,info=ep.resolve_report_program(self.path,self.data);program,_=load_program(path)
        self.assertEqual(info['resolution'],'exported_checked_report')
        self.assertEqual(program['phases'][0]['waypoints_deg'],[r['joint_deg'] for r in self.report['rows']])
        self.assertFalse(program['hardware_authorized'])
    def test_portable_packaged_report_uses_sibling_bundle(self):
        original=ep.export(self.path,self.data);moved=self.root/'portable'
        shutil.copytree(original.parent,moved);self.path.unlink()
        (self.root/'nominal_geometry.json').unlink()
        with patch.object(ep,'export',forbidden):path,_=ep.resolve_report_program(moved/'ik_report.json',self.data)
        self.assertEqual(path,moved/'joint_program.json')
    def test_never_selects_unrelated_latest_program(self):
        original=ep.export(self.path,self.data)
        self.report['limitations'].append('A distinct checked report, not the old bytes');self.write()
        path,info=ep.resolve_report_program(self.path,self.data)
        self.assertNotEqual(path,original);self.assertEqual(info['resolution'],'exported_checked_report')
        program,_=load_program(path);self.assertEqual(program['evidence']['report_sha256'],ep.digest(self.path))
    def test_failed_or_partial_report_cannot_reuse_old_good_bundle(self):
        ep.export(self.path,self.data);original=copy.deepcopy(self.report)
        mutations=[{'geometric_checks_passed':False},{'failures':[{'reason':'edge failed'}]},
            {'ik_points':1},{'points':3},{'rows':self.report['rows'][:1]},
            {'controller_connected':True},{'physical_motion_sent':True}]
        for change in mutations:
            self.report={**copy.deepcopy(original),**change};self.write()
            with self.subTest(change=change),self.assertRaises(ValueError):ep.resolve_report_program(self.path,self.data)
        self.assertEqual(len(list(self.root.glob('execution_*'))),1)
    def test_solution_analysis_report_stays_nonexecutable(self):
        ep.export(self.path,self.data);self.report['check_scope']['kinematics_only']=True;self.write()
        with self.assertRaisesRegex(ValueError,'解空间分析'):ep.resolve_report_program(self.path,self.data)
    def test_changed_original_source_without_bundle_refuses_export(self):
        source=Path(self.report['source']);source.write_bytes(source.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'几何源'):ep.resolve_report_program(self.path,self.data)
    def test_mutated_bound_evidence_or_joint_targets_cannot_fallback_export(self):
        bundle=ep.export(self.path,self.data)
        for filename in ('nominal_geometry.json','models/physical_model.urdf','models/model_bounds.json','joint_program.json'):
            file=bundle.parent/filename;raw=file.read_bytes()
            if filename=='joint_program.json':
                value=json.loads(raw);value['phases'][0]['waypoints_deg'][0][0]+=.1
                file.write_text(json.dumps(value),encoding='utf-8')
            else:file.write_bytes(raw+b' ')
            with self.subTest(filename=filename),patch.object(ep,'export',forbidden),self.assertRaisesRegex(ValueError,'关联的关节程序校验失败'):
                ep.resolve_report_program(self.path,self.data)
            file.write_bytes(raw)
    def test_changed_active_models_refuse_reuse(self):
        ep.export(self.path,self.data);model=self.data/'physical_model.urdf';model.write_bytes(model.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'模型变化'):ep.resolve_report_program(self.path,self.data)
    def test_symlink_cannot_resolve_bundle_outside_report_run(self):
        bundle=ep.export(self.path,self.data);outside=self.root/'outside'
        shutil.move(str(bundle.parent),str(outside))
        run=self.root/'run';run.mkdir();selected=run/'ik_report.json';shutil.copy2(self.path,selected)
        try:(run/'execution_external').symlink_to(outside,target_is_directory=True)
        except OSError:self.skipTest('Symlink privilege unavailable')
        with self.assertRaisesRegex(ValueError,'越过当前检查目录'):ep.resolve_report_program(selected,self.data)
    def test_low_level_still_rejects_report_and_wrong_schema(self):
        with self.assertRaisesRegex(RobotError,'Not an approved'):load_program(self.path)
        self.report['schema']='unknown';self.write()
        with self.assertRaisesRegex(ValueError,'不是⑥'):ep.resolve_report_program(self.path,self.data)
    def test_clear_program_revokes_old_digest_and_permission_without_io(self):
        bundle=ep.export(self.path,self.data);service=GuiService(HardwareConfig())
        service.import_program(bundle);service.prechecked=True;service.start_return={'old':True}
        service.clear_program()
        self.assertIsNone(service.path);self.assertIsNone(service.program);self.assertIsNone(service.digest)
        self.assertIsNone(service.start_return);self.assertFalse(service.prechecked)
        self.assertFalse(service.config.allow_motion);self.assertEqual(service.config.approved_program_sha256,'')
        self.assertIsNone(service.client)
    def test_busy_program_cannot_be_replaced_or_cleared(self):
        bundle=ep.export(self.path,self.data);service=GuiService(HardwareConfig())
        service.import_program(bundle);service.busy=True
        with self.assertRaises(RobotError):service.clear_program()
        self.assertEqual(service.path,bundle.resolve())
    @unittest.skipUnless(len(sys.argv)>2,'Optional native existing report verification')
    def test_existing_orin_report_without_export_or_connection(self):
        from test_editor_handoff import MODELS
        real_report=Path(sys.argv[2]);before=ep.digest(real_report)
        with patch.object(ep,'export',forbidden):path,info=ep.resolve_report_program(real_report,MODELS)
        program,_=load_program(path)
        self.assertEqual(ep.digest(real_report),before)
        self.assertEqual(info['resolution'],'existing_bound_program')
        self.assertEqual(info['report_sha256'],program['evidence']['report_sha256'])
        self.assertEqual(info['points'],28)
        print('Existing Orin report -> exact checked 28-point bundle, no rewrite/connection/motion:',path)


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
