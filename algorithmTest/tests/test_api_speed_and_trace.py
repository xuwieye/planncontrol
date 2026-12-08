"""Synthetic programs/mocked SDK only: no robot or camera connection."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
import numpy as np
from cleanbot_hardware.client import HardwareConfig,RealManClient,RobotError,load_program
from cleanbot_hardware.board_service import BoardService
from cleanbot_hardware import board_settings
from calib import trajectory_document as td
from calib import coordinate_trace as ct
from calib import reference_registration as r
from test_workflow import generated

def program():
    return {'schema':'cleanbot.hardware_air_run.v1','purpose':'hardware_motion','model':'RXR75II',
        'not_for_contact_cleaning':True,'environment_profile':'empty_floor_air_run','environment_collision_free':True,
        'review':dict.fromkeys(('collision_checked','tool_geometry_verified','frames_and_station_verified',
            'complete_approach_transitions_retreat_checked'),True)|{'reviewed_by':'SYNTHETIC TEST ONLY','reviewed_at':'test'},
        'expected_start_joint_deg':[0.]*7,'tool_tcp_mm_deg':[0,0,373,0,0,0],
        'tool_geometry_mm':{'shaft_diameter':20,'head_diameter':50,'total_length':373},
        'base_xyyaw_mm_deg':[-625,300,0],'base_installation_pose_mm_deg':[0,0,900,0,0,0],
        'max_speed_percent':5,'phases':[{'name':'test','waypoints_deg':[[.1]*7]}]}

class SDK:
    def __init__(self):self.q=[0]*7;self.calls=[]
    def rm_get_current_arm_state(self):return 0,{'joint':self.q.copy(),'err':{'err':[]}}
    def rm_get_arm_power_state(self):return 0,1
    def rm_get_arm_run_mode(self):return 0,1
    def rm_get_current_tool_frame(self):return 0,{'pose':[0]*6}
    rm_get_current_work_frame=rm_get_current_tool_frame
    def rm_get_arm_current_trajectory(self):return {'return_code':0,'trajectory_type':0}
    def rm_get_joint_min_pos(self):return 0,[-180]*7
    def rm_get_joint_max_pos(self):return 0,[180]*7
    def rm_movej(self,q,v,*args):self.calls.append((q,v,args));self.q=q.copy();return 0
    def rm_set_arm_stop(self):self.calls.append(('stop',));return 0

class Tests(unittest.TestCase):
    def test_exact_api_speed_not_historical_cap_or_base_default(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'synthetic.json';path.write_text(json.dumps(program()))
            _,digest=load_program(path)
            for speed in (1,5,20,30,75,100):
                cfg=HardwareConfig(speed_percent=speed,poll_s=.001,allow_motion=True,
                    environment_profile='empty_floor_air_run',air_run_confirmed=True,
                    approved_program_sha256=digest,measured_base_xyyaw_mm_deg=[0,0,0])
                sdk=SDK();client=RealManClient(cfg);client.arm=sdk
                client.execute_program(path,confirm_hardware=True)
                self.assertEqual(sdk.calls[0][1],speed)
                self.assertEqual(len(sdk.calls),1)

    def test_invalid_api_values_rejected(self):
        for value in (0,101,-1,True,1.5):
            with self.assertRaises(RobotError):HardwareConfig(speed_percent=value).validate()

    def test_legacy_total_not_used_but_no_clamp(self):
        with tempfile.TemporaryDirectory() as temp:
            service=BoardService(HardwareConfig(),temp,lambda:'')
            service.program=program()
            values=copy.deepcopy(board_settings.DEFAULTS)
            values.update(speed_limit_percent=5,program_speed_percent=100,return_speed_percent=75,
                measured_base_xyyaw_mm_deg=[0,0,0])
            service.apply_settings(values)
            self.assertEqual(service.config.speed_percent,100)
            service._trajectory_speed_matches();service._geometry_matches()
            self.assertEqual(service._return_config('0'*64).speed_percent,75)
            values['tool_tcp_mm_deg'][2]=400;service.apply_settings(values)
            service._geometry_matches()
            self.assertEqual(service.config.expected_tcp_mm_deg,service.program['tool_tcp_mm_deg'])
            self.assertEqual(service.settings['tool_tcp_mm_deg'],service.program['tool_tcp_mm_deg'])

    def test_start_authorization_alarms_limits_remain(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'test.json';path.write_text(json.dumps(program()))
            p,digest=load_program(path)
            cfg=HardwareConfig(speed_percent=100,approved_program_sha256=digest,
                air_run_confirmed=True,environment_profile='empty_floor_air_run')
            sdk=SDK();client=RealManClient(cfg);client.arm=sdk
            with self.assertRaisesRegex(RobotError,'disabled'):client.execute_program(path,confirm_hardware=True)
            sdk.q=[5]*7
            with self.assertRaisesRegex(RobotError,'审核起点'):client.preflight(p,digest)
            sdk.q=[0]*7;sdk.rm_get_arm_power_state=lambda:(0,0)
            with self.assertRaisesRegex(RobotError,'not powered'):client.preflight(p,digest)
            self.assertFalse(sdk.calls)

    def test_changed_or_preview_files_still_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'test.json';p=program();p['environment_collision_free']=False
            path.write_text(json.dumps(p))
            with self.assertRaises(RobotError):load_program(path)

    def test_complete_yaw_tcp_trace_without_world_height(self):
        result,doc=generated(-90,True);payload=td.flange_payload(doc);report=payload['coordinate_trace']
        self.assertEqual(report['point_count'],len(doc.segments[0].xyz))
        self.assertFalse(report['world_height_applied_to_base_trajectory'])
        self.assertFalse(report['handeye_applied_again'])
        first=report['points'][0]
        self.assertEqual(first['baseline_comparison'],'unchanged')
        self.assertLess(first['algebraic_roundtrip_max_abs_error'],1e-9)
        np.testing.assert_allclose(np.asarray(first['T_reference_from_TCP_reconstructed'])[:3,3],[.1,.2,.03],atol=1e-9)

    def test_edited_result_not_mislabeled_as_original(self):
        _,doc=generated();doc.segments[0].xyz[0,0]+=.02
        report=td.flange_payload(doc)['coordinate_trace'];point=report['points'][0]
        self.assertEqual(point['baseline_comparison'],'edited_or_reordered_same_index_only')
        self.assertAlmostEqual(point['flange_translation_change_same_index_mm'][0],20)
        self.assertAlmostEqual(point['reference_contact_input_same_index_m'][0],.1)
        self.assertAlmostEqual(point['T_reference_from_TCP_reconstructed'][0][3],.12)

    def test_trace_saved_with_geometry_and_backup(self):
        _,doc=generated()
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'flange.json';td.save_geometry(doc,path);td.save_geometry(doc,path)
            trace=json.loads(path.with_name('flange_coordinate_trace.json').read_text(encoding='utf-8'))
            self.assertEqual(trace['point_count'],len(doc.segments[0].xyz))
            self.assertIn('T_flange_from_TCP',path.with_name('flange_coordinate_trace.txt').read_text(encoding='utf-8'))
            self.assertEqual(len(list(Path(temp).glob('flange_coordinate_trace.json.*.bak'))),1)
            loaded=td.load_geometry_document(path)
            rereport=td.flange_payload(loaded)['coordinate_trace']
            self.assertEqual(rereport['points'][0]['baseline_source'],
                'loaded_geometry_baseline_not_proven_original_generation')

    def test_missing_provenance_not_filled_with_identity(self):
        _,doc=generated();p=td.flange_payload(doc)
        p.pop('base_position_compensation');p.pop('T_capture_base_from_reference')
        report=ct.geometry_trace(p)
        self.assertTrue(report['unavailable_steps'])
        self.assertNotIn('T_captureBase_from_currentBase',report['matrices'])

    def test_manual_icp_chain_and_wrong_order(self):
        a=r.pose_mm_deg_to_matrix([12,40,0,0,0,35]);c=r.pose_mm_deg_to_matrix([2,4,1,0,0,2])
        result={'T_base_from_reference':np.linalg.inv(c@a),'T_reference_from_base_manual':a,'T_reference_correction':c}
        trace=ct.registration_trace(result)
        np.testing.assert_allclose(trace['matrices']['T_reference_from_captureBase'],c@a)
        result['T_base_from_reference']=np.linalg.inv(a@c)
        with self.assertRaises(ValueError):ct.registration_trace(result)

if __name__=='__main__':unittest.main(verbosity=2)
