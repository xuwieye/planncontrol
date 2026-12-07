"""Known-transform, leakage, quality, export and historical-file regression tests."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'d405_handeye'))
import numpy as np
from scipy.spatial.transform import Rotation
from calib.handeye_validation import (ValidationError, ValidationSettings, evaluate, error, inverse,
    rigid, motion_checks, export_report, read_calibration, validate_session)


def matrix(xyz, angles):
    out=np.eye(4);out[:3,:3]=Rotation.from_euler('xyz',angles,degrees=True).as_matrix();out[:3,3]=xyz
    return out

X=matrix([.03,.015,.05],[-10,5,25])
Y=matrix([.4,.2,.3],[170,15,30])

def session(n=9,start=100,board=Y,axes=True):
    rng=np.random.default_rng(10+start)
    rows=[]
    for i in range(n):
        F=matrix(rng.uniform(-.2,.2,3)+[.3,0,.4],rng.uniform(-40,40,3) if axes else [0,0,0])
        C=inverse(F@X)@board
        rows.append({'name':f'pose_{start+i:03d}','F':F,'C':C,'rms_px':.3,'corners':20,
                     'tokens':[f'capture:{start+i}']})
    return {'name':'synthetic','directory':'synthetic','observations':rows,'meta':{'camera':{'serial':'cam1'}},'skipped':[]}

def calibration():
    return {'X':X.tolist(),'Y':Y.tolist(),'session':'train','_result_path':'train/result.json'}

def provenance():
    return {'schema':'cleanbot.handeye.provenance.v1','camera_serial':'cam1',
            'observations':[{'name':f'pose_{i:03d}','tokens':[f'capture:{i}']} for i in range(10)]}

def independent(**kw):
    return ValidationSettings(mode='independent',board_static_confirmed=True,**kw)


class ValidationTests(unittest.TestCase):
    def test_perfect_independent(self):
        r=evaluate(calibration(),session(),independent(),provenance=provenance())
        self.assertEqual(r['verdict'],'PASS');self.assertEqual(r['evaluation_count'],6)
        self.assertEqual(r['anchor_count'],3);self.assertFalse(r['absolute_accuracy_verified'])
        self.assertLess(r['translation_mm']['max'],1e-9)

    def test_training_never_claims_independent_pass(self):
        r=evaluate(calibration(),session(),ValidationSettings(),provenance=provenance())
        self.assertEqual(r['verdict'],'SELF_CONSISTENT');self.assertFalse(r['independent'])

    def test_axxb_correct_direction(self):
        r=motion_checks(session()['observations'],X)
        self.assertLess(r['translation_mm']['max'],1e-9)
        self.assertLess(r['rotation_deg']['max'],1e-9)

    def test_inverse_x_fails(self):
        c=calibration();c['X']=inverse(X).tolist()
        r=evaluate(c,session(),independent(),provenance=provenance())
        self.assertEqual(r['verdict'],'FAIL')

    def test_wrong_translation_fails(self):
        c=calibration();c['X'][0][3]+=.2
        r=evaluate(c,session(),independent(),provenance=provenance())
        self.assertEqual(r['verdict'],'FAIL')

    def test_board_can_move_between_sessions_with_anchors(self):
        moved=matrix([.6,-.1,.5],[150,10,-20])
        r=evaluate(calibration(),session(board=moved),independent(),provenance=provenance())
        self.assertEqual(r['verdict'],'PASS')
        r=evaluate(calibration(),session(board=moved),independent(use_training_board=True),provenance=provenance())
        self.assertEqual(r['verdict'],'FAIL')

    def test_copied_training_names_not_independent(self):
        s=session(start=1,n=6)
        s['name']='renamed_copied_training_session'
        with self.assertRaises(ValidationError):evaluate(calibration(),s,independent(),provenance=provenance())

    def test_training_mixed_with_novel_excluded(self):
        s=session();s['observations']+=session(start=1,n=5)['observations']
        r=evaluate(calibration(),s,independent(),provenance=provenance())
        self.assertEqual(r['excluded_count'],5);self.assertEqual(r['evaluation_count'],6)

    def test_duplicate_validation_capture_excluded(self):
        s=session();duplicate=copy.deepcopy(s['observations'][4]);duplicate['name']='copy_900'
        s['observations'].append(duplicate)
        r=evaluate(calibration(),s,independent(),provenance=provenance())
        self.assertEqual(r['excluded_count'],1);self.assertEqual(r['evaluation_count'],6)

    def test_provenance_required(self):
        with self.assertRaises(ValidationError):evaluate(calibration(),session(),independent())

    def test_verification_identity_required(self):
        s=session();s['observations'][5]['tokens']=[]
        with self.assertRaises(ValidationError):evaluate(calibration(),s,independent(),provenance=provenance())

    def test_board_static_confirmation_required(self):
        with self.assertRaises(ValidationError):
            evaluate(calibration(),session(),ValidationSettings(mode='independent'),provenance=provenance())

    def test_weak_rotation_coverage_not_green(self):
        r=evaluate(calibration(),session(axes=False),independent(),provenance=provenance())
        self.assertEqual(r['verdict'],'LIMITED')

    def test_missing_rms_not_zero(self):
        s=session();s['observations'][5]['rms_px']=None
        r=evaluate(calibration(),s,independent(),provenance=provenance())
        self.assertEqual(r['verdict'],'INCOMPLETE')

    def test_bad_rms_marked(self):
        s=session();s['observations'][5]['rms_px']=4.
        r=evaluate(calibration(),s,independent(),provenance=provenance())
        self.assertEqual(r['verdict'],'FAIL');self.assertIn('pose_105',r['outlier_names'])

    def test_bad_anchor_not_ignored(self):
        s=session();s['observations'][0]['rms_px']=4.
        r=evaluate(calibration(),s,independent(),provenance=provenance())
        self.assertEqual(r['verdict'],'INCOMPLETE')

    def test_camera_mismatch(self):
        s=session();s['meta']['camera']['serial']='another_camera'
        r=evaluate(calibration(),s,independent(),provenance=provenance())
        self.assertEqual(r['verdict'],'FAIL')

    def test_reconstructed_provenance_not_definitive(self):
        p=provenance();p['reconstructed_from_current_files']=True
        r=evaluate(calibration(),session(),independent(),provenance=p)
        self.assertEqual(r['verdict'],'LIMITED')

    def test_invalid_samples_not_silently_accepted(self):
        s=session();s['skipped']=[{'name':'pose_bad','reason':'bad matrix'}]
        r=evaluate(calibration(),s,independent(),provenance=provenance())
        self.assertEqual(r['verdict'],'LIMITED')

    def test_matrix_structure_guards(self):
        for m in [np.zeros((4,4)),np.eye(3),np.eye(4)*np.nan]:
            with self.assertRaises(ValidationError):rigid(m)
        reflect=np.eye(4);reflect[0,0]=-1
        with self.assertRaises(ValidationError):rigid(reflect)

    def test_threshold_guards(self):
        for value in [0.,-1.,float('nan')]:
            with self.assertRaises(ValidationError):ValidationSettings(translation_mm=value).checked()

    def test_export_and_backup(self):
        r=evaluate(calibration(),session(),independent(),provenance=provenance())
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'report.json'
            files=export_report(r,p);export_report(r,p)
            self.assertTrue(all(f.is_file() for f in files));self.assertTrue(list(Path(tmp).glob('*.bak')))
            saved=json.loads(p.read_text(encoding='utf-8'))
            self.assertEqual(saved['evaluation_count'],6)

    def test_real_historical_session_consistency(self):
        directory=Path(r'C:\xwy\code\handeye_realsense\d405_handeye\calib_data\session_20260929_104954')
        if not directory.exists():self.skipTest('Windows historical dataset not present')
        r=validate_session(directory/'result.json',directory)
        self.assertEqual(r['verdict'],'SELF_CONSISTENT');self.assertEqual(r['evaluation_count'],20)
        self.assertAlmostEqual(r['translation_mm']['median'],.4836290484759692,places=8)

    def test_solver_records_immutable_training_provenance(self):
        from calib.solver import Observation, SessionData, SolverSettings, solve_session, save_result
        source=session(n=12,start=1)
        with tempfile.TemporaryDirectory() as tmp:
            data=SessionData(directory=Path(tmp),meta=source['meta'],observations=[
                Observation(index=i+1,F=row['F'],C=row['C'],rms_px=.3,corners=20)
                for i,row in enumerate(source['observations'])])
            settings=SolverSettings(methods=('park',),holdout=0,bootstrap=0,use_ba_as_main=False)
            result=solve_session(tmp,settings,session=data)
            mm,deg=error(X,result.X)
            self.assertLess(mm,1e-6);self.assertLess(deg,1e-6)
            path=save_result(result)
            payload=read_calibration(path)
            self.assertEqual(payload['provenance']['schema'],'cleanbot.handeye.provenance.v1')
            self.assertEqual(len(payload['provenance']['observations']),12)
            self.assertTrue(all(row['tokens'] for row in payload['provenance']['observations']))


if __name__=='__main__':unittest.main(verbosity=2)
