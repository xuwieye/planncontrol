"""Real force ABI and scheduler/feedback exercised against C mock, no devices."""
import ctypes as C
import json
from pathlib import Path
import socket,sys,threading,time,unittest
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'d405_handeye'))
from cleanbot_hardware.canfd_native import ForceNativeRunner
from cleanbot_hardware.force_wiping import WipingSettings
from utils.transforms import pose_to_matrix

MODELS=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'models'/'rm75'


def restriction_model(config):
    from cleanbot_hardware.restriction_points import RestrictionModel
    return RestrictionModel(MODELS,config,{'shaft_diameter':20.,'head_diameter':50.,'total_length':373.})


def restriction_arm():
    from cleanbot_hardware.offline_kinematics import Arm
    return Arm(MODELS/'physical_model.urdf')


class NativeRestrictionParityTests(unittest.TestCase):
    def test_shapes_and_clearances_match_the_offline_checker(self):
        from cleanbot_hardware.restriction_points import RestrictionCollisionError,empty_config,camera_template
        from test_camera_workspace_collision import box,cylinder
        arm=restriction_arm()
        rng=np.random.default_rng(77)
        baseline=restriction_model(empty_config())
        q=np.asarray([14.133,86.528,-105.692,-88.331,92.416,-12.851,87.489])
        flange=baseline.transforms(q)[-1]
        brush=(flange[:3,3]+flange[:3,2]*.36)*1000
        camera={**camera_template(),'enabled':True}
        for obstacles in (
                dict(points=[dict(id='s',center_mm=list(brush),radius_mm=8.)]),
                dict(boxes=[box(brush,(13,40,20),(20,71,50))]),
                dict(cylinders=[cylinder(brush,6.,32.,(25,50,-45))]),
                dict(camera=camera,boxes=[box([500,300,-200],(50,40,60),(45,20,35))]),
                dict(camera={**camera,'center_mm':[0.,0.,180.],'size_mm':[2.,3.,4.]})):
            cfg={**empty_config(),'enabled':True,'clearance_mm':4.,**obstacles}
            restriction=restriction_model(cfg)
            runner=ForceNativeRunner()
            try:
                runner.configure_restriction_guard(arm,restriction)
                check=runner.lib.cb_force_restrictions_clear
                check.argtypes=[C.c_void_p,C.POINTER(C.c_double)]
                check.restype=C.c_int
                for sample in np.vstack((q,q+rng.uniform(-45,45,(120,7)))):
                    try:
                        restriction.check_state(sample)
                        expected=1
                    except RestrictionCollisionError:
                        expected=0
                    self.assertEqual(check(runner.context,(C.c_double*7)(*sample)),expected,
                                     (obstacles,sample.tolist()))
            finally:
                runner.close()


class BridgeConfigurationTests(unittest.TestCase):
    """Configuration only: executable on Windows, no native library/socket."""
    def bridge(self,extension=True):
        runner=ForceNativeRunner.__new__(ForceNativeRunner);runner.configure_frequency(200)
        runner.context=C.c_void_p(1);runner.z_calls=[];runner.timeouts=[]
        runner.lib=SimpleNamespace(cb_force_set_contact_timeout=lambda context,value:runner.timeouts.append(value) or 0)
        if extension:
            runner.lib.cb_force_set_z_limit=lambda context,maximum,sign:runner.z_calls.append((maximum,sign)) or 0
        return runner
    def params(self,sign=None):
        p=dict(sensor=1,mode=1,control_mode=[2,2,4,2,2,2],desired_force=[0,0,5,0,0,0],limit_vel=[.005]*3+[1]*3)
        if sign is not None:p['measured_force_z_sign']=sign
        return p
    def limits(self,**extra):return dict(max_force_n=15,max_torque_nm=2,max_offset_mm=10,max_tilt_deg=15,**extra)
    def test_old_binary_without_extension_still_accepts_legacy_no_range(self):
        r=self.bridge(False);r.configure_force(self.params(),self.limits(),np.zeros((2,6)))
        self.assertIsNotNone(r._force_frame);self.assertEqual(r._force_frame.desired_force[2],5.)
        self.assertIsNone(r._force_limits['contact_max_force_n'])
    def test_old_binary_cannot_silently_drop_requested_z_range(self):
        r=self.bridge(False)
        with self.assertRaisesRegex(RuntimeError,'工具Z力范围保护扩展'):
            r.configure_force(self.params(),self.limits(contact_min_force_n=3,contact_max_force_n=10),np.zeros((2,6)))
        self.assertIsNone(r._force_frame)
    def test_old_binary_cannot_silently_drop_requested_axis_limits(self):
        r=self.bridge()
        limits=dict(max_force_x_n=8.,max_force_y_n=9.,max_force_z_n=10.,
                    max_torque_nm=2.,max_offset_mm=10.,max_tilt_deg=15.)
        with self.assertRaisesRegex(RuntimeError,'缺少工具力分轴保护'):
            r.configure_force(self.params(),limits,np.zeros((2,6)))
        self.assertIsNone(r._force_frame)
    def test_settings_effective_reaction_sign_configures_monitor_without_reversing_sdk(self):
        r=self.bridge();r.configure_force(WipingSettings(tool_z_sign=1,measured_force_z_sign=-1),
            self.limits(contact_min_force_n=3,contact_max_force_n=10),np.zeros((2,6)))
        self.assertEqual(r.z_calls,[(10.,-1)]);self.assertEqual(r._force_frame.desired_force[2],5.)
    def test_dict_can_explicitly_supply_monitor_sign_and_is_not_mutated(self):
        r=self.bridge();params=self.params(-1)
        r.configure_force(params,self.limits(contact_min_force_n=3,contact_max_force_n=10),np.zeros((2,6)))
        self.assertEqual(r.z_calls,[(10.,-1)]);self.assertEqual(r._force_frame.desired_force[2],5.)
        self.assertEqual(params['measured_force_z_sign'],-1)
    def test_old_dict_sign_defaults_to_command_and_no_range_disables_only_new_guard(self):
        r=self.bridge();params=self.params();params['desired_force'][2]=-5.
        r.configure_force(params,self.limits(contact_min_force_n=3,contact_max_force_n=10),np.zeros((2,6)))
        self.assertEqual(r.z_calls,[(10.,-1)])
        r.configure_force(params,self.limits(),np.zeros((2,6)))
        self.assertEqual(r.z_calls[-1],(0.,1));self.assertEqual(r._force_frame.desired_force[2],-5.)
    def test_invalid_or_partial_range_and_sign_are_rejected(self):
        for extra in (dict(contact_min_force_n=3),dict(contact_max_force_n=10),
                dict(contact_min_force_n=0,contact_max_force_n=10),dict(contact_min_force_n=5,contact_max_force_n=10),
                dict(contact_min_force_n=3,contact_max_force_n=5),dict(contact_min_force_n=3,contact_max_force_n=16),
                dict(contact_min_force_n=True,contact_max_force_n=10),dict(contact_min_force_n=3,contact_max_force_n=float('nan'))):
            with self.subTest(extra=extra),self.assertRaisesRegex(RuntimeError,'范围必须'):
                self.bridge().configure_force(self.params(),self.limits(**extra),np.zeros((2,6)))
        for sign in (True,0,2,'-1'):
            with self.subTest(sign=sign),self.assertRaisesRegex(RuntimeError,'实测反力方向'):
                self.bridge().configure_force(self.params(sign),self.limits(contact_min_force_n=3,contact_max_force_n=10),np.zeros((2,6)))


class ReadbackTransformTests(unittest.TestCase):
    def test_tool_z_limit_uses_current_rotated_reference_and_saves_rejected_packet(self):
        # Tool Z points along negative Base Y. A 50 mm Base Z offset is
        # tangential, while changing the current reference Y exercises both
        # signs of normal overtravel with an unchanged first reference.
        for sign in (-1,1):
            with self.subTest(sign=sign):
                runner=ForceNativeRunner()
                try:
                    runner.prepare_realtime();runner.activate_timing()
                    stub=C.CDLL(str(ROOT/'tests/libcanfd_test_stub.so'))
                    stub.test_reset(0,0);stub.test_expected_force_motion_axis_mode(3)
                    runner.function=C.cast(stub.test_force_send,C.c_void_p);runner.handle=C.c_void_p(1)
                    samples=np.zeros((72,7),dtype=np.float32)
                    poses=np.zeros((len(samples),6),dtype=np.float32)
                    poses[:,3]=np.pi/2
                    poses[1:25,1]=sign*.008
                    poses[25:,1]=sign*.014
                    runner.configure_force(WipingSettings(axis_profile='z_force_other_motion'),
                        dict(max_force_n=15,max_torque_nm=2,max_offset_mm=10,max_tilt_deg=15),poses)
                    packet=dict(state='realtime_arm_joint_state',err=[0],arm_current_status='move_through_force_pose',
                        joint_status=dict(joint_position=[0]*7,joint_speed=[0]*7,joint_en_flag=[1]*7,joint_err_code=[0]*7),
                        waypoint=dict(position=[0,0,50000],euler=[1571,0,0]),
                        six_force_sensor=dict(coordinate=2,zero_force=[0,0,5000,0,0,0]))
                    raw=json.dumps(packet).encode();end=threading.Event()
                    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as rx, \
                            socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as tx:
                        rx.setsockopt(socket.SOL_SOCKET,35,1);rx.bind(('127.0.0.1',0))
                        feedback=SimpleNamespace(socket=rx,client=SimpleNamespace(config=SimpleNamespace(ip='127.0.0.1')))
                        runner.attach_feedback(feedback,samples);destination=rx.getsockname()
                        def emit():
                            while not end.is_set():
                                tx.sendto(raw,destination);end.wait(.005)
                        producer=threading.Thread(target=emit);producer.start()
                        try:
                            time.sleep(.03);self.assertIsNone(runner.read_rejected_feedback())
                            runner.release_contact();code=runner.run(samples,.4)
                            self.assertEqual(code,10)
                            stop=runner.read_rejected_feedback()
                            self.assertEqual(stop['error'],9)
                            self.assertTrue(stop['contact_released'])
                            index=stop['sent_samples']-1
                            self.assertGreaterEqual(index,25);self.assertLess(index,30)
                            self.assertEqual(stop['state']['pose'][:3],[0.,0.,.05])
                            from cleanbot_hardware.force_stream import tool_offset_components_mm
                            xy,z=tool_offset_components_mm(poses[index],stop['state']['pose'])
                            self.assertAlmostEqual(xy,50.,places=3)
                            self.assertAlmostEqual(z,sign*14.,places=3)
                        finally:end.set();producer.join()
                finally:runner.close()

    def test_native_guard_checks_the_converted_tcp(self):
        raw_pose = [0.,.21024,-.04974,-.465,0.,0.]
        transform = np.linalg.inv(pose_to_matrix(raw_pose))
        runner = ForceNativeRunner()
        runner.prepare_realtime()
        runner.activate_timing()
        samples = np.zeros((81,7), dtype=np.float32)
        limits = dict(max_force_n=15,max_torque_nm=2,max_offset_mm=10,max_tilt_deg=15)
        row = dict(state='realtime_arm_joint_state', err=[0], arm_current_status='move_through_force_pose',
            joint_status=dict(joint_position=[0]*7,joint_speed=[0]*7,joint_en_flag=[1]*7,joint_err_code=[0]*7),
            six_force_sensor=dict(coordinate=2,zero_force=[0,0,5000,0,0,0]),
            waypoint=dict(position=[0,210240,-49740],euler=[-465,0,0]))
        stub = C.CDLL(str(ROOT/'tests/libcanfd_test_stub.so'))
        stub.test_reset(0,0)
        runner.function = C.cast(stub.test_force_send,C.c_void_p)
        runner.handle = C.c_void_p(1)
        try:
            with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as receiver, \
                    socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sender:
                receiver.setsockopt(socket.SOL_SOCKET,35,1)
                receiver.bind(('127.0.0.1',0))
                destination = receiver.getsockname()
                source = SimpleNamespace(socket=receiver,client=SimpleNamespace(config=SimpleNamespace(ip='127.0.0.1')))
                runner.configure_force(WipingSettings(axis_profile='z_force_other_spring'),limits,np.zeros((81,6)))
                runner.configure_pose_feedback(transform)
                runner.attach_feedback(source,samples)
                fixed = json.dumps(row).encode()
                sender.sendto(fixed,destination)
                deadline = time.monotonic()+.3
                while True:
                    observation = runner.read_feedback(force=True)
                    if observation is not None:break
                    self.assertLess(time.monotonic(),deadline)
                    time.sleep(.005)
                self.assertLess(np.linalg.norm(observation['pose']),1e-9)

                def replay():
                    start = time.monotonic()
                    while time.monotonic()-start<.3:
                        if time.monotonic()-start<.12:
                            sender.sendto(fixed,destination)
                        else:
                            row['waypoint']['position'][0]=20000
                            sender.sendto(json.dumps(row).encode(),destination)
                        time.sleep(.005)

                thread = threading.Thread(target=replay)
                thread.start()
                try:
                    code = runner.run(samples,1)
                finally:
                    thread.join()
                self.assertEqual(code,10)
                self.assertEqual(runner.stats()['native_feedback_error'],9)
                self.assertEqual(runner.stats()['sent_samples'],1)
        finally:
            runner.close()


class NativeContactGuardTests(unittest.TestCase):
    def setUp(self):
        self.runner=ForceNativeRunner()
        self.addCleanup(self.runner.close)
        self.runner.prepare_realtime();self.runner.activate_timing()
        self.stub=C.CDLL(str(ROOT/'tests/libcanfd_test_stub.so'))
        self.stub.test_reset(0,0);self.stub.test_udp_mode(10)
        self.runner.function=C.cast(self.stub.test_force_send,C.c_void_p)
        self.runner.handle=C.c_void_p(1)
        self.socket=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        self.addCleanup(self.socket.close)
        self.socket.setsockopt(socket.SOL_SOCKET,35,1);self.socket.bind(('127.0.0.1',0))
        self.settings=WipingSettings(axis_profile='z_force_other_spring')
        self.samples=np.zeros((81,7),dtype=np.float32)
        self.samples[1:,0]=1.
        from cleanbot_hardware.force_stream import DEFAULT_LIMITS
        self.limits={**DEFAULT_LIMITS,'contact_min_force_n':3.,'contact_max_force_n':10.,
            'contact_settle_s':.04,'contact_timeout_s':.3,'lost_contact_s':.04,'force_error_timeout_s':.04}
        identity=np.eye(4)
        offset=pose_to_matrix([0.,0.,0.,0.,0.,-np.deg2rad(10.)])
        z=np.array([0.,0.,1.])
        self.model=SimpleNamespace(steps=[(offset,z,True)]+[(identity,z,True)]*6+[(identity,z,False)])
        self.poses=np.zeros((len(self.samples),6),dtype=np.float32)

    def start_feedback(self,verify_endpoint=True,restrictions=None):
        self.runner.configure_force(self.settings,self.limits,self.poses)
        self.runner.configure_contact_guard(self.settings,self.limits,self.model,np.eye(4),verify_endpoint)
        if restrictions is not None:
            self.runner.configure_restriction_guard(restriction_arm(),restrictions)
        feedback=SimpleNamespace(socket=self.socket,client=SimpleNamespace(config=SimpleNamespace(ip='127.0.0.1')))
        self.runner.attach_feedback(feedback,self.samples)
        self.stub.test_udp_start(self.socket.getsockname()[1])
        self.addCleanup(self.stub.test_udp_stop)
        time.sleep(.04)

    def test_long_python_pause_does_not_interrupt_native_force_safety(self):
        from cleanbot_hardware.restriction_points import empty_config
        from test_camera_workspace_collision import cylinder
        config={**empty_config(),'enabled':True,'cylinders':[cylinder([2000.,0.,0.])]}
        self.runner.configure_frequency(50);self.stub.test_expected_follow(0)
        self.start_feedback(restrictions=restriction_model(config))
        self.assertFalse(self.runner.read_feedback(force=True)['_force_contact']['verified'])
        # No Python monitor reads feedback or updates the old heartbeat.
        # Hold the GIL while the native sender and UDP guard are active.
        libc=C.PyDLL('libc.so.6')
        timer=threading.Timer(.12,lambda:libc.usleep(210000))
        timer.start()
        try:code=self.runner.run(self.samples,.3)
        finally:timer.join()
        self.assertEqual(code,0)
        stats=self.runner.stats()
        self.assertTrue(stats['contact_released'] and stats['native_endpoint_verified'])
        self.assertEqual(stats['sent_samples'],len(self.samples))
        self.assertLess(stats['maximum_feedback_age_ms'],100.)
        last=self.runner.read_feedback(force=True)
        self.assertEqual(last['_force_sent_samples'],len(self.samples))
        self.assertTrue(last['_force_contact']['verified'])

    def test_native_restriction_interlocks_progress_without_a_python_monitor(self):
        from cleanbot_hardware.restriction_points import empty_config,RestrictionCollisionError
        from test_camera_workspace_collision import cylinder
        target=[30.,0.,0.,0.,0.,0.,0.]
        flange=restriction_arm().fk(np.deg2rad(target))
        center=(flange[:3,3]+flange[:3,2]*.36)*1000
        restrictions=restriction_model({**empty_config(),'enabled':True,
            'cylinders':[cylinder(center,2.,5.)]})
        restrictions.check_state([10.,0.,0.,0.,0.,0.,0.])
        with self.assertRaises(RestrictionCollisionError):restrictions.check_state(target)
        self.limits['max_tilt_deg']=30.
        self.start_feedback(restrictions=restrictions)
        timer=threading.Timer(.14,lambda:self.stub.test_udp_mode(32))
        timer.start()
        try:code=self.runner.run(self.samples,.3)
        finally:timer.join()
        self.assertEqual(code,10)
        self.assertLess(self.runner.stats()['sent_samples'],len(self.samples))
        trigger=self.runner.read_rejected_feedback()
        self.assertEqual(trigger['error'],15)
        self.assertEqual(trigger['state']['joint'],target)
        self.assertTrue(trigger['contact_released'])

    def test_lost_contact_stops_even_without_python_monitor(self):
        self.start_feedback()
        timer=threading.Timer(.14,lambda:self.stub.test_udp_mode(26))
        timer.start()
        try:code=self.runner.run(self.samples,.3)
        finally:timer.join()
        stats=self.runner.stats()
        self.assertEqual(code,10)
        self.assertEqual(stats['native_feedback_error'],12)
        self.assertTrue(stats['contact_released'])
        self.assertLess(stats['sent_samples'],len(self.samples))

    def test_target_band_divergence_stops_independently_from_contact_loss(self):
        self.limits.update(contact_min_force_n=None,contact_max_force_n=None)
        self.start_feedback()
        timer=threading.Timer(.14,lambda:self.stub.test_udp_mode(26))
        timer.start()
        try:code=self.runner.run(self.samples,.3)
        finally:timer.join()
        self.assertEqual(code,10)
        self.assertEqual(self.runner.stats()['native_feedback_error'],13)

    def test_inconsistent_tcp_and_encoder_frame_is_rejected(self):
        self.start_feedback()
        timer=threading.Timer(.12,lambda:self.stub.test_udp_mode(14))
        timer.start()
        try:code=self.runner.run(self.samples,.3)
        finally:timer.join()
        self.assertEqual(code,10)
        self.assertEqual(self.runner.stats()['native_feedback_error'],14)

    def test_native_contact_policy_cannot_be_released_by_python(self):
        self.stub.test_udp_mode(26)
        self.start_feedback()
        self.runner.release_contact()
        self.assertEqual(self.runner.run(self.samples,.3),11)
        self.assertEqual(self.runner.stats()['sent_samples'],1)
        self.assertFalse(self.runner.stats()['contact_released'])

    def test_native_endpoint_xy_acceptance_is_optional(self):
        self.poses[-1,0]=.005
        self.start_feedback(verify_endpoint=False)
        self.assertEqual(self.runner.run(self.samples,.3),0)

    def test_native_endpoint_xy_acceptance_when_enabled(self):
        self.poses[-1,0]=.005
        self.start_feedback()
        self.assertEqual(self.runner.run(self.samples,.15),6)
        self.assertFalse(self.runner.stats()['native_endpoint_verified'])

    def assert_wrench_trip(self, mode, wrench):
        self.limits.update(max_force_x_n=7.5,max_force_y_n=8.5,max_force_z_n=11.5)
        self.start_feedback()
        timer=threading.Timer(.14,lambda:self.stub.test_udp_mode(mode))
        timer.start()
        try:code=self.runner.run(self.samples,.3)
        finally:timer.join()
        self.assertEqual(code,10)
        self.assertEqual(self.runner.stats()['native_feedback_error'],8)
        trigger=self.runner.read_rejected_feedback()
        self.assertTrue(trigger['contact_released'])
        self.assertEqual(trigger['state']['force']['tool_zero_force_data'],wrench)

    def test_signed_tool_y_limit_is_native(self):
        self.assert_wrench_trip(27,[0.,-8.501,5.,0.,0.,0.])

    def test_tool_x_limit_is_native(self):
        self.assert_wrench_trip(30,[7.501,0.,5.,0.,0.,0.])

    def test_absolute_tool_z_limit_catches_the_opposite_reaction(self):
        self.assert_wrench_trip(31,[0.,0.,-11.501,0.,0.,0.])

    def test_torque_magnitude_still_stops_axis_force_mode(self):
        self.assert_wrench_trip(29,[0.,0.,5.,1.5,-1.5,0.])

    def test_axis_limits_allow_large_resultant_when_each_axis_is_in_range(self):
        self.start_feedback()
        self.stub.test_udp_mode(28)
        self.assertEqual(self.runner.run(self.samples,.3),0)
        self.assertEqual(self.runner.stats()['native_feedback_error'],0)
        self.assertEqual(self.runner.read_feedback(force=True)['force']['tool_zero_force_data'],
                         [15.,-15.,5.,0.,0.,0.])


class Tests(unittest.TestCase):
    def setUp(self):
        self.r=ForceNativeRunner();self.r.prepare_realtime();self.r.activate_timing()
        self.stub=C.CDLL(str(ROOT/'tests/libcanfd_test_stub.so'));self.stub.test_reset(0,0);self.stub.test_udp_mode(10)
        self.r.function=C.cast(self.stub.test_force_send,C.c_void_p);self.r.handle=C.c_void_p(1)
        self.sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);self.sock.setsockopt(socket.SOL_SOCKET,35,1);self.sock.bind(('127.0.0.1',0))
        self.samples=np.zeros((81,7),dtype=np.float32)
        self.r.configure_force(dict(sensor=1,mode=1,control_mode=[2,2,4,2,2,2],desired_force=[0,0,5,0,0,0],
            limit_vel=[.005]*3+[1]*3),dict(max_force_n=15,max_torque_nm=2,max_offset_mm=10,max_tilt_deg=15),np.zeros((81,6)))
        f=SimpleNamespace(socket=self.sock,client=SimpleNamespace(config=SimpleNamespace(ip='127.0.0.1')))
        self.r.attach_feedback(f,self.samples,.1)
        self.stub.test_udp_start(self.sock.getsockname()[1]);time.sleep(.05)
    def tearDown(self):self.stub.test_udp_stop();self.r.close();self.sock.close()
    def test_real_force_abi_can_bind_without_robot(self):
        from Robotic_Arm.rm_robot_interface import rm_robot_handle
        self.r.bind_sdk(SimpleNamespace(handle=C.pointer(rm_robot_handle())))
    def test_compensated_joints_not_mislabeled_as_tracking_failure(self):
        self.r.release_contact()
        timer=threading.Timer(.42,lambda:self.r.feedback(time.monotonic_ns(),True));timer.start()
        try:code=self.r.run(self.samples,1)
        finally:timer.join()
        self.assertEqual(code,0);self.assertTrue(self.r.stats()['native_endpoint_verified'])
        row=self.r.read_feedback(force=True);self.assertEqual(row['joint'][0],10)
        self.assertEqual(row['force']['tool_zero_force_data'],[0,0,5,0,0,0])
        self.assertEqual(row['arm_current_status'],'move_through_force_pose')
    def test_without_external_cartesian_force_confirmation_never_reports_completed(self):
        self.r.release_contact()
        self.assertEqual(self.r.run(self.samples,.1),6)
        self.assertFalse(self.r.stats()['native_endpoint_verified'])
    def test_contact_gate_never_advances_to_second_reference_before_release(self):
        self.samples[1:,0]=1
        timer=threading.Timer(.12,self.r.cancel);timer.start()
        try:code=self.r.run(self.samples,1)
        finally:timer.join()
        self.assertEqual(code,1);self.assertEqual(self.r.stats()['sent_samples'],1)
        self.assertEqual(self.stub.test_force_max_joint_mdeg(),0)
        self.assertFalse(self.r.stats()['contact_released'])
    def test_contact_timeout_is_native_even_with_fresh_udp_and_no_python_monitor(self):
        self.assertEqual(self.r.lib.cb_force_set_contact_timeout(self.r.context,80_000_000),0)
        self.assertEqual(self.r.run(self.samples,1),11)
        self.assertEqual(self.r.stats()['sent_samples'],1)
        self.assertFalse(self.r.stats()['contact_released'])
    def test_force_monitor_stall_stops_even_while_native_udp_is_fresh(self):
        self.r.enable_monitor_watchdog(.1);self.r.feedback(time.monotonic_ns(),False)
        self.assertEqual(self.r.run(self.samples,1),12)
        self.assertLess(self.r.stats()['maximum_feedback_age_ms'],100)
        self.assertLessEqual(self.r.stats()['sent_samples'],1)
    def test_undocumented_modes_and_non_z_adaptive_are_rejected_before_sending(self):
        for modes in ([5,2,4,2,2,2],[2,6,4,2,2,2],[2,2,7,2,2,2],
                      [8,2,4,2,2,2],[2,2,4,3,2,3]):
            with self.subTest(modes=modes),self.assertRaisesRegex(RuntimeError,'模式|旋转轴'):
                self.r.configure_force(dict(sensor=1,mode=1,control_mode=modes,desired_force=[0,0,5,0,0,0],
                    limit_vel=[.005]*3+[1]*3),dict(max_force_n=15,max_torque_nm=2,max_offset_mm=10,max_tilt_deg=15),
                    np.zeros((81,6)))
        self.assertEqual(self.stub.test_calls(),0)
        self.assertIsNone(self.r._force_frame)
    def test_sdk_error_stops_force_frames_without_retry(self):
        self.r.release_contact();self.stub.test_reset(3,0);self.stub.test_udp_mode(10)
        self.assertEqual(self.r.run(self.samples,1),4)
        self.assertEqual(self.stub.test_calls(),3)
        self.assertEqual(self.r.stats()['last_sdk_code'],-1)
    def test_stale_external_force_acceptance_cannot_complete(self):
        self.r.release_contact()
        self.r.feedback(time.monotonic_ns(),True)
        self.assertEqual(self.r.run(self.samples,.1),6)
    def test_contact_release_advances_original_targets_after_hold(self):
        self.samples[1:,0]=1
        release=threading.Timer(.12,self.r.release_contact)
        settled=threading.Timer(.6,lambda:self.r.feedback(time.monotonic_ns(),True))
        release.start();settled.start()
        try:code=self.r.run(self.samples,1)
        finally:release.join();settled.join()
        self.assertEqual(code,0);self.assertEqual(self.r.stats()['sent_samples'],81)
        self.assertEqual(self.stub.test_force_max_joint_mdeg(),1000)
    def fault(self,mode,error):
        timer=threading.Timer(.1,lambda:self.stub.test_udp_mode(mode));timer.start()
        try:code=self.r.run(self.samples,1)
        finally:timer.join()
        self.assertEqual(code,10);self.assertEqual(self.r.stats()['native_feedback_error'],error)
    def test_force_limit_native_without_python_reader(self):self.fault(11,8)
    def test_torque_limit_native_without_python_reader(self):self.fault(17,8)
    def test_offset_native_without_python_reader(self):self.fault(13,9)
    def test_tilt_native_without_python_reader(self):self.fault(14,10)
    def configure_z_range(self,sign=1,command=1):
        self.r.configure_force(WipingSettings(axis_profile='z_force_other_spring',tool_z_sign=command,
            measured_force_z_sign=sign),dict(max_force_n=15,max_torque_nm=2,max_offset_mm=10,max_tilt_deg=15,
            contact_min_force_n=3,contact_max_force_n=10),self.r._reference_poses)
        self.stub.test_expected_force_z.argtypes=[C.c_float];self.stub.test_expected_force_z(command*5.)
    def assert_complete_with_udp_mode(self,mode):
        self.stub.test_udp_mode(mode);self.r.release_contact()
        timer=threading.Timer(.45,lambda:self.r.feedback(time.monotonic_ns(),True));timer.start()
        try:code=self.r.run(self.samples,1)
        finally:timer.join()
        self.assertEqual(code,0);self.assertEqual(self.r.stats()['native_feedback_error'],0)
    def test_z_component_over_upper_bound_stops_without_python_reader(self):
        self.configure_z_range();self.fault(19,11)
        with self.assertRaisesRegex(RuntimeError,'Z归一接触压力.*Z分量'):self.r.read_feedback(force=True)
    def test_negative_sensor_z_is_normalized_by_explicit_reaction_sign(self):
        self.configure_z_range(-1);self.stub.test_udp_mode(20);time.sleep(.02);self.fault(21,11)
    def test_exact_positive_z_upper_boundary_is_accepted(self):
        self.configure_z_range();self.assert_complete_with_udp_mode(18)
    def test_exact_negative_z_upper_boundary_and_negative_command_are_accepted(self):
        self.configure_z_range(-1,-1);self.assert_complete_with_udp_mode(20)
    def test_lateral_force_norm_above_z_bound_does_not_alias_z_component(self):
        self.configure_z_range();self.assert_complete_with_udp_mode(22)
    def test_total_force_guard_remains_independent_of_z_range(self):
        self.configure_z_range();self.fault(23,8)
    def test_without_range_legacy_force_above_ten_n_is_unchanged(self):
        self.assert_complete_with_udp_mode(24)
    def test_opposite_reaction_does_not_trigger_absolute_z_upper_limit(self):
        self.configure_z_range();self.assert_complete_with_udp_mode(25)
    def test_below_lower_contact_bound_does_not_become_native_force_alarm(self):
        self.configure_z_range();self.stub.test_udp_mode(26)
        self.assertEqual(self.r.lib.cb_force_set_contact_timeout(self.r.context,80_000_000),0)
        self.assertEqual(self.r.run(self.samples,1),11)
        self.assertEqual(self.r.stats()['native_feedback_error'],0)
        self.assertFalse(self.r.stats()['contact_released'])
    def test_wrong_motion_state_is_rejected(self):self.fault(16,4)
    def test_wrong_force_coordinates_do_not_refresh_watchdog(self):
        self.stub.test_udp_mode(12);time.sleep(.12)
        self.assertEqual(self.r.run(self.samples,1),5)
    def test_missing_force_does_not_refresh_watchdog(self):
        self.stub.test_udp_mode(15);time.sleep(.12)
        self.assertEqual(self.r.run(self.samples,1),5)
    def test_50hz_low_follow_uses_same_force_frames(self):
        self.r.release_contact()
        self.r.configure_frequency(50);self.stub.test_expected_follow(0)
        timer=threading.Timer(1.65,lambda:self.r.feedback(time.monotonic_ns(),True));timer.start()
        try:code=self.r.run(self.samples,1)
        finally:timer.join()
        self.assertEqual(code,0);self.assertEqual(self.stub.test_calls(),81+self.r.stats()['final_hold_samples'])


if __name__=='__main__':sys.argv=sys.argv[:1];unittest.main(verbosity=2)
