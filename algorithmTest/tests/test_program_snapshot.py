"""Immutable editor-bundle snapshots using tiny files and a fake full loader.

No SDK imports, robot sockets, kinematics or real user trajectory files are used.
The mocked full loader stands for the existing complete editor validation; every
subsequent verification must retain its bindings without calling that loader.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from cleanbot_hardware import program_snapshot as snapshot
from cleanbot_hardware.client import RobotError


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='offline_program_snapshot_')
        self.root=Path(self.temp.name)
        self.models=self.root/'models';self.models.mkdir()
        self.model=self.models/'physical_model.urdf'
        self.bounds=self.models/'model_bounds.json'
        self.geometry=self.root/'geometry.json'
        self.report_path=self.root/'ik_report.json'
        self.path=self.root/'joint_program.json'
        self.model.write_text('<robot name="offline_fixture"/>',encoding='utf-8')
        write_json(self.bounds,{'fixture_bounds':[1.,2.,3.]})
        write_json(self.geometry,{'schema':'offline.geometry.fixture','points':[[.1,.2,.3]]})
        self.report={
            'schema':'cleanbot.authored_geometry_ik_audit.v2',
            'source_sha256':sha(self.geometry),
            'model_sha256':{'physical_model.urdf':sha(self.model),'model_bounds.json':sha(self.bounds)},
            'settings':{'tool_tcp_mm_deg':[0.,0.,176.46,0.,0.,0.]},
            'rows':[{'segment':0,'index':0,'joint_deg':[1.,2.,3.,4.,5.,6.,7.],
                     'ik_ok':True,'point_checked':True,'edge_checked':True}],
            'geometric_checks_passed':True,'failures':[],
        }
        write_json(self.report_path,self.report)
        self.program={
            'schema':'cleanbot.editor_joint_program.v1',
            'execution_profile':'editor_checked_movej_stop.v1',
            'model':'RXR75II','purpose':'hardware_motion',
            'evidence':{
                'report':self.report_path.name,'report_sha256':sha(self.report_path),
                'geometry':self.geometry.name,'geometry_sha256':sha(self.geometry),
            },
            'expected_start_joint_deg':[0.]*7,
            'phases':[{'name':'selected_contact','waypoints_deg':[
                [1.,2.,3.,4.,5.,6.,7.],[1.1,2.1,3.1,4.1,5.1,6.1,7.1]]}],
        }
        write_json(self.path,self.program)
        self.original={path:path.read_bytes() for path in self.dependencies()}
        self.loader_patch=patch.object(snapshot,'load_program',side_effect=self.full_load)
        self.loader=self.loader_patch.start()

    def tearDown(self):
        self.loader_patch.stop();self.temp.cleanup()

    def dependencies(self):
        return (self.path,self.report_path,self.geometry,self.model,self.bounds)

    def full_load(self,path):
        """A fresh independent parse, just as a full validator returns."""
        return json.loads(Path(path).read_text(encoding='utf-8')),sha(path)

    def load(self,**kwargs):
        return snapshot.ValidatedEditorBundle.load(self.path,**kwargs)

    def restore(self):
        for path,raw in self.original.items():
            if path.is_symlink():path.unlink()
            path.write_bytes(raw)

    def link(self,path,target):
        try:path.symlink_to(target)
        except (OSError,NotImplementedError) as error:
            if isinstance(error,OSError) and getattr(error,'winerror',None) not in (None,1314):raise
            self.skipTest('This platform does not permit creating temporary symbolic links: '+str(error))

    def test_load_exposes_bound_program_digest_report_and_absolute_path(self):
        bundle=self.load()
        self.assertEqual(bundle.program,self.program)
        self.assertEqual(bundle.report,self.report)
        self.assertEqual(bundle.digest,sha(self.path))
        self.assertEqual(Path(bundle.path),self.path.resolve())
        self.assertEqual(self.loader.call_count,1)

    def test_repeated_verification_returns_same_snapshot_without_another_full_validation(self):
        bundle=self.load()
        self.loader.side_effect=AssertionError('Repeated full validation/FK is forbidden during snapshot verification')
        for _ in range(4):
            self.assertIs(bundle.verify(),bundle)
            self.assertIs(bundle.verify(program=copy.deepcopy(self.program),
                path=self.path,digest=sha(self.path)),bundle)
        self.assertEqual(self.loader.call_count,1)

    def test_each_bound_file_content_change_is_rejected(self):
        for path in self.dependencies():
            with self.subTest(dependency=path.relative_to(self.root)):
                bundle=self.load();path.write_bytes(path.read_bytes()+b' ')
                with self.assertRaises(RobotError):bundle.verify()
                self.restore()

    def test_same_size_content_change_with_original_mtime_is_rejected(self):
        for path in self.dependencies():
            with self.subTest(dependency=path.relative_to(self.root)):
                bundle=self.load();before=path.stat();raw=path.read_bytes()
                offset=next(i for i,value in enumerate(raw) if value not in (32,10,13,9))
                changed=bytearray(raw);changed[offset]=ord('X') if raw[offset]!=ord('X') else ord('Y')
                path.write_bytes(changed);os.utime(path,ns=(before.st_atime_ns,before.st_mtime_ns))
                self.assertEqual(path.stat().st_size,before.st_size)
                self.assertEqual(path.stat().st_mtime_ns,before.st_mtime_ns)
                with self.assertRaises(RobotError):bundle.verify()
                self.restore()

    def test_mtime_only_changes_do_not_require_full_validation(self):
        bundle=self.load()
        for path in self.dependencies():
            before=path.stat();os.utime(path,ns=(before.st_atime_ns,before.st_mtime_ns+1_000_000_000))
        self.assertIs(bundle.verify(),bundle)
        self.assertEqual(self.loader.call_count,1)

    def test_missing_bound_file_is_rejected(self):
        for path in self.dependencies():
            with self.subTest(dependency=path.relative_to(self.root)):
                bundle=self.load();path.unlink()
                with self.assertRaises(RobotError):bundle.verify()
                self.restore()

    def test_mutating_snapshot_phase_target_is_rejected_without_full_validation(self):
        bundle=self.load();bundle.program['phases'][0]['waypoints_deg'][0][6]+=10.
        with self.assertRaises(RobotError):bundle.verify()
        self.assertEqual(self.loader.call_count,1)

    def test_mutating_snapshot_evidence_is_rejected(self):
        bundle=self.load();bundle.program['evidence']['report_sha256']='0'*64
        with self.assertRaises(RobotError):bundle.verify()
        self.assertEqual(self.loader.call_count,1)

    def test_mutating_snapshot_report_row_is_rejected(self):
        bundle=self.load();bundle.report['rows'][0]['joint_deg'][0]+=5.
        with self.assertRaises(RobotError):bundle.verify()
        self.assertEqual(self.loader.call_count,1)

    def test_mutating_snapshot_report_model_binding_is_rejected(self):
        bundle=self.load();bundle.report['model_sha256']['physical_model.urdf']='f'*64
        with self.assertRaises(RobotError):bundle.verify()
        self.assertEqual(self.loader.call_count,1)

    def test_caller_program_mismatch_is_rejected(self):
        bundle=self.load();different=copy.deepcopy(self.program)
        different['phases'][0]['waypoints_deg'][1][0]+=.1
        with self.assertRaises(RobotError):bundle.verify(program=different)
        self.assertIs(bundle.verify(program=copy.deepcopy(self.program)),bundle)
        self.assertEqual(self.loader.call_count,1)

    def test_caller_digest_mismatch_is_rejected(self):
        bundle=self.load()
        for digest in ('0'*64,'','not-a-sha256'):
            with self.subTest(digest=digest),self.assertRaises(RobotError):bundle.verify(digest=digest)
        self.assertEqual(self.loader.call_count,1)

    def test_identical_program_at_different_path_is_not_the_bound_bundle(self):
        bundle=self.load();other=self.root/'other_joint_program.json'
        other.write_bytes(self.path.read_bytes())
        self.assertEqual(sha(other),bundle.digest)
        with self.assertRaises(RobotError):bundle.verify(path=other)
        self.assertEqual(self.loader.call_count,1)

    def test_each_dependency_changed_inside_full_loader_is_rejected(self):
        for changed in self.dependencies():
            with self.subTest(dependency=changed.relative_to(self.root)):
                def changed_during_validation(path):
                    program,digest=self.full_load(path)
                    changed.write_bytes(changed.read_bytes()+b' ')
                    return program,digest
                self.loader.side_effect=changed_during_validation
                with self.assertRaises(RobotError):self.load()
                self.restore()

    def test_fake_loader_cannot_return_an_unbound_memory_program(self):
        changed=copy.deepcopy(self.program);changed['phases'][0]['waypoints_deg'][0][0]+=20.
        self.loader.return_value=(changed,sha(self.path));self.loader.side_effect=None
        with self.assertRaises(RobotError):self.load()

    def test_cancel_before_load_never_runs_full_validator(self):
        with self.assertRaises(RobotError):self.load(cancel=lambda:True)
        self.loader.assert_not_called()

    def test_cancel_during_full_load_rejects_snapshot(self):
        stop=threading.Event()
        def cancelled_during_validation(path):
            result=self.full_load(path);stop.set();return result
        self.loader.side_effect=cancelled_during_validation
        with self.assertRaises(RobotError):self.load(cancel=stop.is_set)
        self.assertEqual(self.loader.call_count,1)

    def test_saved_cancel_callback_is_respected_by_verification(self):
        stop=threading.Event();bundle=self.load(cancel=stop.is_set)
        self.assertIs(bundle.verify(),bundle);stop.set()
        with self.assertRaises(RobotError):bundle.verify()
        self.assertEqual(self.loader.call_count,1)

    def test_cancel_during_file_read_aborts_hash_verification(self):
        stop=threading.Event();bundle=self.load(cancel=stop.is_set)
        original_read=Path.read_bytes
        def read_then_cancel(path):
            raw=original_read(path)
            if path==self.geometry:stop.set()
            return raw
        with patch.object(Path,'read_bytes',read_then_cancel),self.assertRaises(RobotError):bundle.verify()
        self.assertEqual(self.loader.call_count,1)

    def test_bad_evidence_or_model_hash_is_rejected_before_full_loader(self):
        for owner,key in (('evidence','report_sha256'),('evidence','geometry_sha256'),
                ('model','physical_model.urdf'),('model','model_bounds.json')):
            with self.subTest(owner=owner,key=key):
                program=copy.deepcopy(self.program)
                if owner=='evidence':program['evidence'][key]='0'*64
                else:
                    report=copy.deepcopy(self.report);report['model_sha256'][key]='0'*64
                    write_json(self.report_path,report)
                    program['evidence']['report_sha256']=sha(self.report_path)
                write_json(self.path,program);self.loader.reset_mock()
                with self.assertRaises(RobotError):self.load()
                self.loader.assert_not_called();self.restore()

    def test_resolved_file_redirect_is_rejected_even_if_bytes_are_identical(self):
        original_resolve=Path.resolve
        for path in self.dependencies():
            with self.subTest(dependency=path.relative_to(self.root)):
                bundle=self.load();alternate=path.with_name('redirected_'+path.name)
                alternate.write_bytes(path.read_bytes())
                def redirected_resolution(candidate,*args,**kwargs):
                    return alternate if candidate==path else original_resolve(candidate,*args,**kwargs)
                with patch.object(Path,'resolve',redirected_resolution),self.assertRaises(RobotError):bundle.verify()
                alternate.unlink()

    def test_main_report_geometry_and_models_symlink_redirect_even_with_identical_bytes_is_rejected(self):
        probe=self.root/'symbolic_link_capability_probe'
        self.link(probe,self.path);probe.unlink()
        for path in self.dependencies():
            with self.subTest(dependency=path.relative_to(self.root)):
                bundle=self.load();alternate=path.with_name('alternate_'+path.name)
                alternate.write_bytes(path.read_bytes());path.unlink()
                try:
                    self.link(path,alternate)
                    self.assertEqual(sha(path),hashlib.sha256(self.original[path]).hexdigest())
                    with self.assertRaises(RobotError):bundle.verify()
                finally:
                    self.restore();alternate.unlink()

    def test_in_memory_mutation_cannot_be_hidden_by_matching_caller_arguments(self):
        bundle=self.load();bundle.program['phases'][0]['name']='mutated'
        with self.assertRaises(RobotError):
            bundle.verify(program=copy.deepcopy(bundle.program),path=bundle.path,digest=bundle.digest)
        self.assertEqual(self.loader.call_count,1)

    def test_existing_real_offline_editor_fixture_loads_once_and_verifies_without_fk(self):
        from test_connected_exact import bundle as real_fixture
        from cleanbot_hardware.client import load_program as real_load_program
        from cleanbot_hardware import editor_program
        from cleanbot_hardware.offline_kinematics import Arm
        real_root=self.root/'real_editor_fixture';real_root.mkdir()
        path,_=real_fixture(real_root,counts=(2,1))
        self.loader_patch.stop()
        with patch.object(snapshot,'load_program',wraps=real_load_program) as loader,\
                patch('socket.socket',side_effect=AssertionError('An offline snapshot must not connect to any device')):
            validated=snapshot.ValidatedEditorBundle.load(path)
            self.assertEqual(len(validated.program['phases']),2)
            self.assertEqual(sum(len(phase['waypoints_deg']) for phase in validated.program['phases']),3)
            self.assertEqual(loader.call_count,1)
            with patch.object(editor_program,'validate',side_effect=AssertionError('No repeated editor full validation')),\
                    patch.object(Arm,'fk',side_effect=AssertionError('No repeated FK for freshness checks')):
                self.assertIs(validated.verify(),validated)
                self.assertIs(validated.verify(program=copy.deepcopy(validated.program),path=path,
                    digest=validated.digest),validated)
            self.assertEqual(loader.call_count,1)


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
