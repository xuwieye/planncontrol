"""Frozen restriction handoff tampering tests; no SDK connection or motion."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from test_editor_handoff import fixture
from cleanbot_hardware.editor_program import export,validate,digest
from cleanbot_hardware.restriction_points import RestrictionModel,empty_config,normalize_config,config_digest


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.data,self.report_path,self.report=fixture(self.root)
        self.source=Path(self.report['source'])

    def tearDown(self):self.temp.cleanup()

    def write_report(self):
        self.report_path.write_text(json.dumps(self.report),encoding='utf-8')

    def add_restrictions(self,config=None,source=True):
        if config is None:
            config=empty_config();config.update(enabled=True,clearance_mm=2.,points=[{
                'id':'far','label':'synthetic far sphere','center_mm':[5000.,5000.,5000.],
                'radius_mm':50.,'enabled':True}])
        config=normalize_config(config)
        if source:
            raw=json.loads(self.source.read_text(encoding='utf-8'));raw['restriction_config']=config
            self.source.write_text(json.dumps(raw),encoding='utf-8')
            self.report['source_sha256']=digest(self.source)
        self.report.update(restriction_config=config,restriction_config_sha256=config_digest(config),
            restriction_check=RestrictionModel(self.data,config,self.report['settings']['tool_geometry_mm']).summary())
        self.report['check_scope'].update(restriction_points_checked=self.report['restriction_check']['enabled'],
            point_cloud_collision_checked=False)
        if 'cylinders' in config:
            self.report['check_scope']['environment_cylinders_checked']=bool(
                self.report['restriction_check']['enabled_cylinder_count'])
        self.write_report()

    def bundle(self):
        path=export(self.report_path,self.data)
        return path,json.loads(path.read_text(encoding='utf-8'))

    def change_bound_report(self,path,program,mutate):
        report_path=path.parent/'ik_report.json'
        report=json.loads(report_path.read_text(encoding='utf-8'));mutate(report)
        report_path.write_text(json.dumps(report),encoding='utf-8')
        program['evidence']['report_sha256']=digest(report_path)

    def test_new_active_config_summary_hash_and_portable_bundle_bound(self):
        self.add_restrictions();path,program=self.bundle();report=validate(program,path)
        self.assertEqual(program['restriction_config'],self.report['restriction_config'])
        self.assertEqual(program['restriction_config_sha256'],config_digest(program['restriction_config']))
        self.assertEqual(program['restriction_check']['model_sha256'],report['model_sha256'])
        self.assertTrue(program['restriction_check']['enabled'])
        self.assertFalse(program['restriction_check']['point_cloud_checked'])
        self.assertFalse(program['hardware_authorized'])

    def test_enabled_cylinder_only_handoff_binds_shape_and_checked_scope(self):
        config=empty_config()
        config.update(enabled=True,cylinders=[{'id':'wall-cylinder','label':'synthetic cylinder',
            'enabled':True,'center_mm':[5000.,2000.,1000.],'rpy_deg':[0.,30.,0.],
            'radius_mm':45.,'height_mm':300.}])
        self.add_restrictions(config)
        path,original=self.bundle();report=validate(original,path)
        self.assertTrue(report['check_scope']['environment_cylinders_checked'])
        self.assertEqual(original['restriction_check']['enabled_cylinder_count'],1)
        raw=copy.deepcopy(original)
        raw['restriction_config']['cylinders'][0]['rpy_deg'][1]+=10
        raw['restriction_config_sha256']=config_digest(raw['restriction_config'])
        with self.assertRaisesRegex(ValueError,'限制点配置不一致'):validate(raw,path)
        self.change_bound_report(path,original,lambda value:value['check_scope'].pop('environment_cylinders_checked'))
        with self.assertRaisesRegex(ValueError,'圆柱禁区检查范围'):validate(original,path)

    def test_legacy_no_restriction_fields_stays_compatible(self):
        # Independent of whether the current fixture helper chooses new defaults.
        raw=json.loads(self.source.read_text(encoding='utf-8'));raw.pop('restriction_config',None)
        self.source.write_text(json.dumps(raw),encoding='utf-8')
        self.report['source_sha256']=digest(self.source)
        for key in ('restriction_config','restriction_config_sha256','restriction_check'):self.report.pop(key,None)
        self.write_report();path,program=self.bundle();validate(program,path)
        self.assertNotIn('restriction_config',program)

    def test_new_empty_audit_of_legacy_source_is_explicitly_bound(self):
        self.add_restrictions(empty_config(),source=False)
        path,program=self.bundle();validate(program,path)
        self.assertEqual(program['restriction_config'],empty_config())
        self.assertFalse(program['restriction_check']['enabled'])

    def test_source_active_config_cannot_use_old_report_or_lose_check(self):
        self.add_restrictions()
        for key in ('restriction_config','restriction_config_sha256','restriction_check'):
            with self.subTest(key=key):
                saved=self.report.pop(key);self.write_report()
                with self.assertRaisesRegex(ValueError,'限制点'):self.bundle()
                self.report[key]=saved
        self.report['check_scope']['restriction_points_checked']=False;self.write_report()
        with self.assertRaisesRegex(ValueError,'限制点检查范围'):self.bundle()

    def test_new_report_cannot_invent_nonempty_restrictions_missing_in_source(self):
        self.add_restrictions(source=False)
        with self.assertRaisesRegex(ValueError,'几何源未绑定'):self.bundle()

    def test_tamper_program_config_digest_enable_or_missing_fields_rejected(self):
        self.add_restrictions();path,original=self.bundle()
        for mode in ('missing_config','missing_digest','digest','center','enabled','radius','summary'):
            program=copy.deepcopy(original)
            if mode=='missing_config':program.pop('restriction_config')
            elif mode=='missing_digest':program.pop('restriction_config_sha256')
            elif mode=='digest':program['restriction_config_sha256']='0'*64
            elif mode=='summary':program['restriction_check']['world_mount_applied']=True
            else:
                if mode=='center':program['restriction_config']['points'][0]['center_mm'][0]+=1
                if mode=='enabled':program['restriction_config']['enabled']=False
                if mode=='radius':program['restriction_config']['points'][0]['radius_mm']+=1
                program['restriction_config_sha256']=config_digest(program['restriction_config'])
            with self.subTest(mode=mode),self.assertRaisesRegex(ValueError,'限制点'):validate(program,path)

    def test_tamper_report_scope_model_tool_and_point_cloud_claim_rejected(self):
        self.add_restrictions();path,original=self.bundle()
        bound=path.parent/'ik_report.json';report_raw=bound.read_bytes()
        for field,value in (('model_sha256',{}),('tool_sha256','0'*64),('config_sha256','0'*64),
                ('enabled_point_count',0),('frame','world'),('enabled',False),('point_cloud_checked',True)):
            bound.write_bytes(report_raw);program=copy.deepcopy(original)
            self.change_bound_report(path,program,lambda r:r['restriction_check'].__setitem__(field,value))
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,'限制点检查摘要'):validate(program,path)
        for mode in ('missing_scope','point_cloud','missing_point_cloud'):
            bound.write_bytes(report_raw);program=copy.deepcopy(original)
            def mutate(report):
                if mode=='missing_scope':report['check_scope'].pop('restriction_points_checked')
                elif mode=='point_cloud':report['check_scope']['point_cloud_collision_checked']=True
                else:report['check_scope'].pop('point_cloud_collision_checked')
            self.change_bound_report(path,program,mutate)
            expected='点云避碰报告' if mode=='point_cloud' else '限制点检查范围'
            with self.subTest(mode=mode),self.assertRaisesRegex(ValueError,expected):validate(program,path)

    def test_tamper_source_even_with_rehashed_evidence_does_not_discard_restrictions(self):
        self.add_restrictions();path,program=self.bundle()
        source=path.parent/'nominal_geometry.json';raw=json.loads(source.read_text(encoding='utf-8'))
        raw['restriction_config']['points'][0]['radius_mm']+=1
        source.write_text(json.dumps(raw),encoding='utf-8')
        program['evidence']['geometry_sha256']=digest(source)
        self.change_bound_report(path,program,lambda r:r.__setitem__('source_sha256',digest(source)))
        with self.assertRaisesRegex(ValueError,'限制点配置不一致'):validate(program,path)

    def test_disabled_nonempty_config_is_preserved_but_never_claims_checked(self):
        self.add_restrictions();config=copy.deepcopy(self.report['restriction_config']);config['enabled']=False
        self.add_restrictions(config);path,program=self.bundle();validate(program,path)
        self.assertFalse(program['restriction_check']['enabled'])
        self.assertEqual(program['restriction_check']['enabled_point_count'],0)
        self.assertEqual(len(program['restriction_config']['points']),1)
        self.assertFalse(self.report['check_scope']['restriction_points_checked'])


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
