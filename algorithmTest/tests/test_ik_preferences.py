"""Input persistence never changes geometry, grants permission, or crosses point identities."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from calib import ik_constraints as b
from calib.ik_preferences import Preferences,spec_digest
from test_workflow import generated


class Tests(unittest.TestCase):
    def test_defaults_start_unlimited_and_roundtrip_with_backup(self):
        with tempfile.TemporaryDirectory() as temp:
            prefs=Preferences(temp);data=prefs.defaults()
            self.assertIsNone(data['budget']);self.assertEqual(data['tolerance'],b.ZERO)
            prefs.save_defaults(data);data['tolerance']['rpy_min_deg'][2]=-180
            data['tolerance']['rpy_max_deg'][2]=180;prefs.save_defaults(data)
            self.assertEqual(Preferences(temp).defaults(),data)
            self.assertEqual(len(list(Path(temp).glob('*.bak'))),1)

    def test_cloud_mode_is_an_explicit_persisted_choice(self):
        with tempfile.TemporaryDirectory() as temp:
            prefs=Preferences(temp)
            data=prefs.defaults()
            self.assertEqual(data.pop('point_cloud_mode'),'automatic')
            prefs.path.write_text(json.dumps(data),encoding='utf-8')
            self.assertEqual(prefs.defaults()['point_cloud_mode'],'automatic')
            data['point_cloud_mode']='disabled'
            prefs.save_defaults(data)
            self.assertEqual(Preferences(temp).defaults()['point_cloud_mode'],'disabled')

    def test_adjacent_step_limit_persists_and_old_preferences_use_15(self):
        with tempfile.TemporaryDirectory() as temp:
            prefs=Preferences(temp);data=prefs.defaults()
            self.assertEqual(data.pop('max_segment_step_deg'),15.)
            prefs.path.write_text(json.dumps(data),encoding='utf-8')
            self.assertEqual(prefs.defaults()['max_segment_step_deg'],15.)
            data['max_segment_step_deg']=21.25
            prefs.save_defaults(data)
            self.assertEqual(Preferences(temp).defaults()['max_segment_step_deg'],21.25)
            for limit in (0,-1,361,True,'21',float('nan')):
                with self.assertRaises(ValueError):
                    prefs.save_defaults(dict(data,max_segment_step_deg=limit))
            self.assertEqual(Preferences(temp).defaults()['max_segment_step_deg'],21.25)

    def test_invalid_input_does_not_replace_last_valid_defaults(self):
        with tempfile.TemporaryDirectory() as temp:
            prefs=Preferences(temp);data=prefs.defaults();prefs.save_defaults(data);raw=prefs.path.read_bytes()
            invalid=copy.deepcopy(data);invalid['tolerance']['xyz_min_mm'][0]=1
            with self.assertRaises(ValueError):prefs.save_defaults(invalid)
            self.assertEqual(prefs.path.read_bytes(),raw)
            for budget in (True,0,4097,'unlimited'):
                invalid=copy.deepcopy(data);invalid['budget']=budget
                with self.assertRaises(ValueError):prefs.save_defaults(invalid)

    def test_same_geometry_and_baseline_recovers_exact_per_point_spec(self):
        _,doc=generated();baseline,_=b.spec_for(doc);key=b.geometry_key(doc);spec=copy.deepcopy(baseline)
        spec['points']['0:1']=copy.deepcopy(b.ZERO);spec['points']['0:1']['rpy_max_deg'][2]=180
        before=doc.payload()
        with tempfile.TemporaryDirectory() as temp:
            prefs=Preferences(temp);prefs.save_constraints(key,spec_digest(baseline),spec)
            self.assertEqual(prefs.constraints(key,spec_digest(baseline),[3]),spec)
            self.assertEqual(doc.payload(),before)

    def test_different_file_tolerances_or_geometry_never_inherits_old_mapping(self):
        _,doc=generated();baseline,_=b.spec_for(doc);key=b.geometry_key(doc)
        spec=copy.deepcopy(baseline);spec['default']['rpy_max_deg'][2]=180
        with tempfile.TemporaryDirectory() as temp:
            prefs=Preferences(temp);prefs.save_constraints(key,spec_digest(baseline),spec)
            explicit=copy.deepcopy(baseline);explicit['default']['rpy_max_deg'][2]=30
            self.assertIsNone(prefs.constraints(key,spec_digest(explicit),[3]))
            doc.segments[0].xyz[0,0]+=.001
            self.assertIsNone(prefs.constraints(b.geometry_key(doc),spec_digest(baseline),[3]))
            with self.assertRaises(ValueError):prefs.constraints(key,spec_digest(baseline),[2])
            with self.assertRaises(ValueError):prefs.constraints('../unsafe',spec_digest(baseline),[3])

    def test_corrupt_cache_is_not_a_silent_reset_or_approval(self):
        _,doc=generated();spec,_=b.spec_for(doc);key=b.geometry_key(doc)
        with tempfile.TemporaryDirectory() as temp:
            prefs=Preferences(temp);prefs.save_constraints(key,spec_digest(spec),spec)
            path=prefs._cache_path(key);data=json.loads(path.read_text());data['constraints']['nominal_geometry_sha256']='wrong'
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):prefs.constraints(key,spec_digest(spec),[3])


if __name__=='__main__':unittest.main(verbosity=2)
