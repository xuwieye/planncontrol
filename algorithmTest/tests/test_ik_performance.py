"""Same candidate/IK/check sequence with per-run table reuse and phase timing."""
import copy,sys,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
import numpy as np
from calib import ik_constraints as bounds
from cleanbot_hardware.restriction_points import RestrictionModel,empty_config
from cleanbot_hardware.tool_model import DEFAULT_TOOL_GEOMETRY
from test_ik_constraints import fixture,Backend
MODELS=Path(sys.argv[1])


class Tests(unittest.TestCase):
    def test_identical_bounds_generated_once_and_result_sequence_unchanged(self):
        _,payload,spec=fixture();spec['default']=copy.deepcopy(bounds.ZERO)
        spec['default']['rpy_min_deg'][2]=-180;spec['default']['rpy_max_deg'][2]=180
        backend=Backend(accept=lambda t:False)
        with patch.object(bounds,'offsets',wraps=bounds.offsets) as generate:
            report=bounds.solve_points(payload,[0]*7,backend,spec,budget=None,multiple_seeds=False)
        self.assertEqual(generate.call_count,1);self.assertEqual([r['ik_calls'] for r in report['rows']],[9]*3)
        self.assertEqual(report['timing']['candidate_tables_generated'],1)
        self.assertEqual(report['timing']['candidate_table_reuse_points'],2)
        expected=bounds.offsets(spec['default'])
        for block in range(3):
            nominal=np.asarray(payload['segments'][0]['poses'][block]['T_base_from_flange'])
            for index,delta in enumerate(expected):
                target=bounds.candidate_matrix(nominal,np.eye(4),delta,'flange')
                np.testing.assert_allclose(backend.calls[block*9+index][1],target)
    def test_new_run_regenerates_tables_and_different_point_bounds_stay_separate(self):
        _,payload,spec=fixture();spec['points']['0:1']=dict(bounds.ZERO,xyz_min_mm=[-1,0,0],xyz_max_mm=[1,0,0])
        for repeat in range(2):
            with patch.object(bounds,'offsets',wraps=bounds.offsets) as generate:
                report=bounds.solve_points(payload,[0]*7,Backend(),spec,multiple_seeds=False)
            self.assertEqual(generate.call_count,2)
            self.assertEqual(report['timing']['candidate_table_reuse_points'],1)
    def test_timings_have_nonoverlapping_phases_and_total_with_no_permission_change(self):
        _,payload,spec=fixture();report=bounds.solve_points(payload,[0]*7,Backend(),spec,multiple_seeds=False)
        timing=report['timing'];self.assertTrue(report['geometric_checks_passed'])
        self.assertFalse(report['hardware_authorized'] or report['physical_motion_sent'])
        self.assertLessEqual(sum(timing['phase_seconds'].values()),timing['solve_wall_seconds']+1e-6)
        self.assertTrue(all(value>=0 for value in timing['phase_seconds'].values()))
        self.assertTrue(all(r['solve_seconds']>0 and r['phase_seconds']['official_ik']>0 for r in report['rows']))
    def test_inactive_restrictions_skip_fk_but_keep_input_validation(self):
        model=RestrictionModel(MODELS,empty_config(),DEFAULT_TOOL_GEOMETRY)
        with patch.object(model,'transforms',side_effect=AssertionError('Disabled restrictions must not calculate FK')):
            self.assertFalse(model.check([0]*7)['checked'])
            for bad in ([0]*6,[False]*7,[np.nan]*7):
                with self.assertRaises(ValueError):model.check(bad)
    def test_active_camera_and_obstacles_still_call_fk_and_check_collisions(self):
        from cleanbot_hardware.restriction_points import camera_template
        for config in (dict(empty_config(),enabled=True,points=[dict(id='base',label='base',enabled=True,
                center_mm=[0,0,0],radius_mm=20)]),dict(empty_config(),camera=dict(camera_template(),enabled=True))):
            model=RestrictionModel(MODELS,config,DEFAULT_TOOL_GEOMETRY)
            with patch.object(model,'transforms',wraps=model.transforms) as fk:
                try:model.check([0]*7)
                except ValueError:pass
                self.assertEqual(fk.call_count,1)


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
