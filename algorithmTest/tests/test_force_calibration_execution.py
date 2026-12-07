"""Synthetic devices only; verify actual API call contracts and failure cleanup."""
import copy,json,sys,tempfile,threading,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
MODELS=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'models'/'rm75'
from cleanbot_hardware import force_calibration as cal,force_execution as run
from cleanbot_hardware.client import RobotError
from cleanbot_hardware.force_wiping import WipingSettings


class Frame:
    def __init__(self,name,pose,mass,x,y,z):self.data=dict(name=name,pose=list(pose),payload=mass,x=x,y=y,z=z)

class Fake:
    def __init__(self):
        self.lock=threading.RLock();self.calls=[];self.tool=dict(name='flange0',pose=[0.]*6,payload=0.,x=0.,y=0.,z=0.)
        self.target=None;self.q=[0.]*7;self.write_code=0;self.force_code=0
    def require(self):return self
    def verified_feedback(self):return dict(state=dict(joint=self.q.copy(),pose=[0.]*6))
    def healthy_powered(self):return dict(joint=self.q.copy(),pose=[0.]*6)
    def limits(self):return ([-180]*7,[180]*7)
    def validate_joints(self,q,limits):
        if any(abs(v)>180 for v in q):raise RobotError('joint limit')
    def rm_get_arm_current_trajectory(self):return dict(return_code=0,trajectory_type=0)
    def rm_get_arm_run_mode(self):return 0,1
    def rm_get_given_tool_frame(self,name):
        return (0,dict(self.tool,**{k:self.tool[k]/1000 for k in cal.TOOL_COM_FIELDS})) if self.tool['name']==name else (1,{})
    def rm_set_manual_tool_frame(self,f):
        self.calls.append(('write',f.data.copy()))
        if self.write_code==0:self.tool=dict(f.data,**{k:f.data[k]*1000 for k in cal.TOOL_COM_FIELDS})
        return self.write_code
    def rm_update_tool_frame(self,f):return self.rm_set_manual_tool_frame(f)
    def rm_change_tool_frame(self,name):self.calls.append(('select',name));return 0
    def rm_get_current_tool_frame(self):return 0,self.tool.copy()
    def rm_manual_set_force(self,i,q,block):self.calls.append(('calibrate',i,q,block));self.q=q.copy();return 0
    def rm_clear_force_data(self):self.calls.append(('zero',));return 0
    def rm_stop_set_force_sensor(self):self.calls.append(('stop_calibration',));return 0
    def rm_set_arm_stop(self):self.calls.append(('stop',));return 0
    def rm_set_force_position_new(self,param):self.calls.append(('force_on',param));return self.force_code
    def rm_stop_force_position(self):self.calls.append(('force_off',));return 0
    def rm_movel(self,pose,*args):self.calls.append(('movel',pose,args));self.target=pose;return 0


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.client=Fake()
        self.context=dict(robot_info=dict(arm_model='RXR75II',force_type='6FB'),ip='fake',port=8080,
            tool_frame=self.client.tool.copy(),work_frame=dict(pose=[0.]*6))
        self.context_patch=patch.object(cal,'read_context',side_effect=lambda c:dict(self.context,tool_frame=c.tool.copy()));self.context_patch.start()
    def tearDown(self):self.context_patch.stop();self.temp.cleanup()
    def row(self,force=5.,pose=None):
        return dict(force={'tool_zero_force_data':[0,0,force,0,0,0]},state=dict(joint=self.client.q.copy(),pose=pose or [0.]*6),
            read_latency_s=.001,request_monotonic_s=1.,state_response_monotonic_s=1.002)
    def test_tool_units_backup_readback_no_motion(self):
        result=cal.configure_tool(self.client,self.root,name='brushTCP',tcp_mm_deg=[0,0,373,0,0,90],mass_kg=.4,
            com_mm=[10,-20,180],frame_type=Frame)
        self.assertTrue(Path(result['backup']).is_file());self.assertTrue(result['tool_write_verified'])
        self.assertAlmostEqual(self.client.tool['pose'][2],.373);self.assertAlmostEqual(self.client.tool['pose'][5],np.pi/2)
        self.assertEqual([self.client.tool[axis] for axis in ('x','y','z')],[10.,-20.,180.])
        self.assertEqual(result['sdk_field_units']['center_of_mass'],'m')
        self.assertEqual(result['canonical_field_units']['center_of_mass'],'mm')
        self.assertEqual([self.client.calls[0][1][axis] for axis in cal.TOOL_COM_FIELDS],[.01,-.02,.18])
        self.assertEqual([c[0] for c in self.client.calls],['write','select'])
    def test_existing_tool_not_overwritten_silently(self):
        with self.assertRaisesRegex(RobotError,'同名'):
            cal.configure_tool(self.client,self.root,name='flange0',tcp_mm_deg=[0]*6,mass_kg=.4,com_mm=[0]*3,frame_type=Frame)
        self.assertFalse(self.client.calls)
    def test_zero_mass_rejected_before_sdk(self):
        with self.assertRaises(ValueError):cal.configure_tool(self.client,self.root,name='brushTCP',tcp_mm_deg=[0]*6,mass_kg=0,com_mm=[0]*3,frame_type=Frame)
        self.assertFalse(self.client.calls)
    def test_write_failure_is_not_verified(self):
        self.client.write_code=1
        with self.assertRaises(RobotError):cal.configure_tool(self.client,self.root,name='brushTCP',tcp_mm_deg=[0]*6,mass_kg=.4,com_mm=[0]*3,frame_type=Frame)
        self.assertTrue(list((self.root/'force_configuration').glob('*tool_before_write*')))
        self.assertFalse(list((self.root/'force_configuration').glob('*tool_write_verified*')))
        failed=json.loads(next((self.root/'force_configuration').glob('*tool_write_failed*')).read_text())
        self.assertEqual(failed['status']['write_return_code'],1)
        self.assertFalse(failed['status']['activation_attempted'])
        self.assertFalse(failed['automatic_retry_or_rollback'])
        self.assertEqual(len(self.client.calls),1)

    def test_overwrite_backup_records_raw_metres_and_normalized_mm(self):
        self.client.tool=dict(name='brushTCP',pose=[0.,0.,.2,0.,0.,0.],payload=.3,x=134.,y=-270.,z=106.)
        result=cal.configure_tool(self.client,self.root,name='brushTCP',tcp_mm_deg=[0,0,373,0,0,0],mass_kg=.4,
            com_mm=[10,-20,180],overwrite=True,frame_type=Frame)
        backup=json.loads(Path(result['backup']).read_text())
        self.assertEqual(backup['previous']['x'],.134)
        self.assertEqual(backup['previous_normalized']['x'],134.)
        self.assertEqual(backup['sdk_write_frame']['x'],.01)
        self.assertEqual(backup['requested']['x'],10.)

    def test_bad_numeric_readback_is_detailed_archived_and_not_retried(self):
        original=self.client.rm_change_tool_frame
        def corrupt(name):
            result=original(name);self.client.tool['x']+=100;return result
        self.client.rm_change_tool_frame=corrupt
        with self.assertRaisesRegex(RobotError,'期望 10.0 mm，回读 110.0 mm，差值 100.0 mm'):
            cal.configure_tool(self.client,self.root,name='brushTCP',tcp_mm_deg=[0]*6,mass_kg=.4,com_mm=[10,0,0],frame_type=Frame)
        failed=json.loads(next((self.root/'force_configuration').glob('*tool_write_failed*')).read_text())
        self.assertEqual(failed['requested']['x'],10.);self.assertEqual(failed['readback']['x'],110.)
        self.assertTrue(failed['controller_configuration_may_have_changed'])
        self.assertFalse(failed['tool_write_verified']);self.assertFalse(failed['automatic_retry_or_rollback'])
        self.assertEqual([c[0] for c in self.client.calls],['write','select'])
    def test_calibration_acceptance_does_not_fake_success(self):
        t=[0.]
        def clock():t[0]+=.3;return t[0]
        points=[[i*10.]*7 for i in range(4)]
        with patch.object(cal,'read_sample',side_effect=lambda c:self.row()),patch.object(cal.time,'monotonic',side_effect=clock),patch.object(cal.time,'sleep'):
            result=cal.calibrate_four(self.client,self.root,points,cancel=lambda:False)
        self.assertEqual(len([c for c in self.client.calls if c[0]=='calibrate']),4)
        self.assertTrue(result['motion_observed_finished']);self.assertFalse(result['controller_completion_signal'])
        self.assertFalse(result['calibration_verified'])
    def test_calibration_cancel_stops_and_reports_failure(self):
        cancel=lambda:len(self.client.calls)>=4
        with self.assertRaises(RobotError):cal.calibrate_four(self.client,self.root,[[i*10.]*7 for i in range(4)],cancel=cancel)
        self.assertIn(('stop_calibration',),self.client.calls);self.assertIn(('stop',),self.client.calls)
        self.assertTrue(list((self.root/'force_configuration').glob('*calibration_failed*')))
    def test_unverified_profile_rejects_before_motion(self):
        path=self.root/'unverified.json';path.write_text(json.dumps(dict(schema=cal.SCHEMA)))
        with self.assertRaises(RobotError):run.validate_profile(self.client,path)
        self.assertFalse(self.client.calls)
    def execution(self,force_code=0,force=5.):
        self.client.force_code=force_code
        profile=dict(tool=dict(pose=[0,0,.373,0,0,0]),force_settings_defaults={'tool_z_sign':1});first=[0.]*6;last=[.001,0,0,0,0,0]
        points=[dict(brush_pose_m_rad=first),dict(brush_pose_m_rad=last)]
        draft=dict(tool_tcp_mm_deg=[0,0,373,0,0,0],phases=[dict(name='test',points=points)])
        self.client.config=type('Cfg',(),dict(speed_percent=10))();now=[0.]
        def clock():now[0]+=.1;return now[0]
        with patch.object(run,'validate_profile',return_value=profile),patch.object(run,'load_program',return_value=({},'digest')),\
            patch.object(run,'make_draft',return_value=draft),patch.object(run,'sha',return_value='sha'),\
            patch.object(run,'read_sample',side_effect=lambda c:self.row(force=force,pose=c.target or first)),\
            patch.object(run.time,'monotonic',side_effect=clock),patch.object(run.time,'sleep'):
            return run.execute(self.client,self.root,'fake_program','fake_profile',WipingSettings(),0,{},cancel=lambda:False,param_type=lambda *a:a,confirmed=True)
    def test_real_api_sequence_and_final_cleanup(self):
        result=self.execution();self.assertTrue(result['completed']);self.assertGreater(result['force_samples'],0)
        calls=[c[0] for c in self.client.calls];self.assertEqual(calls,['force_on','movel','force_off','stop'])
        self.assertEqual(self.client.calls[1][1],[.001,0,0,0,0,0]) # brush TCP, no extra373mm
    def test_force_on_rejection_still_exits_mode(self):
        with self.assertRaises(RobotError):self.execution(force_code=1)
        self.assertEqual([c[0] for c in self.client.calls],['force_on','force_off','stop'])
    def test_overforce_prevents_enable(self):
        with self.assertRaisesRegex(RobotError,'实测力'):self.execution(force=100)
        self.assertFalse(self.client.calls)

    def load_records(self):
        from scipy.spatial.transform import Rotation
        from cleanbot_hardware.force_commissioning import FIELDS
        model=self.root/'physical_model.urdf';model.write_text('synthetic model hash fixture')
        mass=.45;r=np.array([.01,-.015,.180]);bias=np.array([.2,-.3,.1]);torque_bias=np.array([.002,.003,-.001])
        paths=[]
        for i,euler in enumerate(([0,0,0],[55,0,0],[0,60,0],[0,-55,0])):
            g=Rotation.from_euler('xyz',euler,degrees=True).inv().apply([0,0,-9.80665])
            wrench=np.r_[bias+mass*g,torque_bias+np.cross(r,mass*g)].tolist()
            header=dict(schema='cleanbot.real_force_capture.v1',no_contact_confirmed=True,context=self.context,
                model_sha256=cal.sha(model),settings=dict(base_installation_pose_mm_deg=[0.]*6))
            packets=[header]
            for n in range(40):
                t=1+n*.1
                packets.append(dict(event='sample',source='sdk_rm_get_force_data',timestamp_origin='host_response_monotonic_not_sensor_sample',
                    device_sample_timestamp=None,sensor_and_pose_hardware_synchronized=False,force={k:wrench for k in FIELDS},
                    state=dict(joint=[*euler,0,0,0,0],pose=[0.]*6),request_monotonic_s=t,response_monotonic_s=t+.001,
                    state_request_monotonic_s=t+.002,state_response_monotonic_s=t+.003,read_latency_s=.001,force_state_skew_s=.002))
            packets.append(dict(event='completed',cancelled=False,frames_unchanged=True))
            path=self.root/f'pose{i}.jsonl';path.write_text('\n'.join(json.dumps(p) for p in packets));paths.append(path)
        class Arm:
            def __init__(self,p):pass
            def fk(self,q):
                m=np.eye(4);m[:3,:3]=Rotation.from_euler('xyz',q[:3]).as_matrix();return m
        return paths,Arm

    def test_identification_recovers_mass_com_and_bias(self):
        paths,Arm=self.load_records()
        with patch('cleanbot_hardware.offline_kinematics.Arm',Arm):result=cal.identify_load(paths,self.root,[0.]*6)
        self.assertAlmostEqual(result['mass_kg'],.45,places=6)
        np.testing.assert_allclose(result['com_flange_mm'],[10,-15,180],atol=1e-6)
        np.testing.assert_allclose(result['force_bias_sensor_n'],[.2,-.3,.1],atol=1e-6)
        self.assertFalse(result['controller_written']);self.assertFalse(self.client.calls)

    def test_identification_rejects_incomplete_record(self):
        paths,Arm=self.load_records();p=paths[0];p.write_text('\n'.join(p.read_text().splitlines()[:-1]))
        with patch('cleanbot_hardware.offline_kinematics.Arm',Arm),self.assertRaisesRegex(ValueError,'完整'):
            cal.identify_load(paths,self.root,[0.]*6)

if __name__=='__main__':unittest.main(argv=[sys.argv[0]])
