"""Offline, no arm, camera, socket or SDK. Covers raw pixels through servo handoff."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'d405_handeye'), str(ROOT/'tests')]
from cleanbot_hardware import visual_servo as v
from cleanbot_hardware.offline_kinematics import Arm
from cleanbot_hardware.force_wiping import WipingSettings
from test_visual_surface import surface
import test_force_stream as stream


def camera():
    return dict(backend=v.GEMINI_BACKEND, serial='gem-test', color=dict(fps=30),
                streams=dict(depth=dict(h=480, w=640, fx=720., fy=720., ppx=320., ppy=240.,
                                        model=v.OPENCV_DISTORTION, coeffs=[0.]*5)),
                extrinsics=dict(depth_to_color=dict(rotation=np.eye(3).ravel().tolist(),
                                                     translation_m=[.02,0.,0.])))


def pixels(x=.002, y=-.001):
    # Intersect native pinhole rays with a displaced quadratic bowl.
    b, a = np.mgrid[:480, :640]
    a, b = (a-320)/720., (b-240)/720.
    z = .300
    for _ in range(10):
        z = .300 + 3.2*(a*z-x)**2 + 2.5*(b*z-y)**2
    return np.round(z*10000).astype(np.uint16)


def fixture(root, mode='correct'):
    x = np.eye(4)
    x[:3, 3] = [-.02, 0., -.3]
    raw = json.dumps(dict(camera=camera(), X=x.tolist())).encode()
    path = root/'result.json'
    path.write_bytes(raw)
    (root/'report.json').write_text('{}')
    program = dict(evidence=dict(report='report.json', report_sha256=sha256(b'{}').hexdigest(),
                                 point_cloud=dict(sha256='data')))
    return (dict(mode=mode, handeye_path=str(path), handeye_sha256=sha256(raw).hexdigest()), program)


class Tests(unittest.TestCase):
    def setUp(self):
        # The embedded Windows Python reports a 15.625 ms wall time tick.
        # Emulate the Linux microsecond host clock without relaxing servo gates.
        offset = time.time()-time.monotonic()
        clock = patch.object(v.time, 'time', new=lambda:time.monotonic()+offset)
        clock.start()
        self.addCleanup(clock.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def make(self, mode='correct'):
        options, program = fixture(self.root, mode)
        with patch('cleanbot_hardware.point_cloud_collision.bound_scene', return_value=surface()), \
                patch.object(v, 'correction_maps', return_value=np.ones((4,7,3))), \
                patch('camera.local_gemini.LocalGemini') as Camera:
            instance = v.VisualServo(options,program,self.root/'joint.json',None,np.eye(4),[1]*4,lambda:False)
            Camera.return_value.open_depth_session.return_value = camera()
            instance.open()
            instance.poses, instance.prefix = np.zeros((6,6)), 2
            return instance

    def test_calibration_frozen_and_serial_verified(self):
        options, _ = fixture(self.root)
        calib = v.load_calibration(options)
        with self.assertRaisesRegex(ValueError, '序列号'):
            v.DepthProjector(dict(camera(),serial='wrong'), calib, np.eye(4))
        (self.root/'result.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, '变化'):
            v.load_calibration(options)
        with self.assertRaises(ValueError):
            v.rigid(np.zeros((4,4)))

    def test_interpolate_wrap_no_extrapolation_and_no_crossing_gate(self):
        a = (1., [0.,0.,0.,0.,0.,3.14], 3, False)
        b = (1.01, [.002,0.,0.,0.,0.,-3.14], 4, True)
        m, k, ok = v.interpolate(a,b,1.005)
        self.assertAlmostEqual(m[0,3], .001)
        self.assertAlmostEqual(m[0,0], -1.)
        self.assertEqual(k,3)
        self.assertFalse(ok)
        with self.assertRaises(ValueError):
            v.interpolate(a,b,1.02)
        with self.assertRaises(ValueError):
            v.interpolate(a,(1.03,*b[1:]),1.005)

    def test_depth_to_signed_xy_fresh_once_no_integration_or_z(self):
        image = pixels()
        s = self.make()
        runner = Mock()
        runner.visual_servo_stats.return_value = dict(applied_base_m=[.0001,0.,.002],
                                                      applied_joint_deg=[0.]*7, sample_index=2)
        for i in range(30):
            s.history.append((1.+i*.005,[0.]*6,2,True))
        self.assertFalse(s._estimate(1.01,image,.0001)['valid'])
        for stamp in (1.045,1.08):
            row = s._estimate(stamp,image,.0001)
            self.assertTrue(row['valid'],row)
            np.testing.assert_allclose(row['offset_tool_mm'],[2.,-1.],atol=.2)
            np.testing.assert_allclose(row['filtered_base_m'],[.002,-.001,0.],atol=.0002)
        s.current = dict(row,stamp_s=1.08,status='ok')
        with patch.object(v.time,'monotonic',return_value=1.10):
            record = s.feedback(runner,1.15,[0.]*6,2,True)
            s.feedback(runner,1.155,[0.]*6,2,True)
        runner.update_visual_servo.assert_called_once_with(1.08,record['command_base_m'])
        np.testing.assert_allclose(record['command_base_m'],[.000765,-.00035,0.],atol=.00007)
        np.testing.assert_allclose(record['residual_tool_mm'],[1.9,-1.],atol=.2)
        self.assertEqual(record['applied_tool_mm'],[.1,0.])
        json.dumps(record, allow_nan=False)
        with patch.object(v.time,'monotonic',return_value=1.3):
            self.assertFalse(s.feedback(runner,1.3,[0.]*6,2,True)['valid'])
        s.current = dict(row,stamp_s=1.32,status='ok')
        with patch.object(v.time,'monotonic',return_value=1.33):
            s.feedback(runner,1.33,[0.]*6,5,True)
        runner.update_visual_servo.assert_called_with(1.32,None)

    def test_worker_timestamps_and_observe_never_writes(self):
        s = self.make('observe')
        image = pixels()
        def read():
            time.sleep(.015)
            return time.time()-.005,.0001,image
        s.camera.read_depth.side_effect = read
        runner = Mock()
        s.start(np.zeros((6,6)),2)
        try:
            until = time.monotonic()+2.
            while time.monotonic()<until:
                row = s.feedback(runner,time.monotonic(),[0.]*6,2,True)
                if row['valid']:
                    break
                time.sleep(.003)
            self.assertTrue(row['valid'],row)
            s.check_ready(lambda:False)
            np.testing.assert_allclose(row['offset_tool_mm'],[2.,-1.],atol=.2)
            self.assertFalse(runner.mock_calls)
        finally:
            s.close()
        s.camera.close_session.assert_called_once()

    def test_worker_clock_fault_blocks_correction(self):
        s = self.make()
        s.camera.read_depth.return_value = (time.time()+5,.0001,pixels())
        s.start(np.zeros((6,6)),2)
        try:
            with self.assertRaisesRegex(RuntimeError,'时间戳'):
                s.check_ready(lambda:False)
        finally:
            s.close()

    def test_offset_jump_fails_closed(self):
        s = self.make()
        s.clock_offset += .010
        s.camera.read_depth.return_value = (time.time(),.0001,pixels())
        s.start(np.zeros((6,6)),2)
        try:
            with self.assertRaisesRegex(RuntimeError,'时钟跳变'):
                s.check_ready(lambda:False)
        finally:
            s.close()

    def test_tool_jacobian_preserves_normal_and_orientation(self):
        path = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'models'/'rm75'
        model = Arm(path/'physical_model.urdf')
        sample = np.array([14.133,86.528,-105.692,-88.331,92.416,-12.851,87.489])
        tcp = np.eye(4)
        tcp[:3,3]=[.008,.015,.373]
        tcp[:3,:3]=Rotation.from_euler('xyz',[.07,.3,.8]).as_matrix()
        maps = v.correction_maps(model,tcp,np.tile(sample,(1026,1)),lambda:False)
        nominal = model.fk(np.deg2rad(sample)) @ tcp
        delta = nominal[:3,:3] @ [.0004,-.0002,.003]
        for mapping in [maps[0],maps[-1]]:
            pose = model.fk(np.deg2rad(sample + mapping @ delta)) @ tcp
            shift = nominal[:3,:3].T @ (pose[:3,3]-nominal[:3,3])
            np.testing.assert_allclose(shift,[.0004,-.0002,0.],atol=.000002)
            np.testing.assert_allclose(pose[:3,:3],nominal[:3,:3],atol=.00001)
        with self.assertRaisesRegex(ValueError,'奇异'):
            v.correction_maps(model,tcp,np.zeros((1,7)),lambda:False)

    def test_segment_cap_respects_worst_joint_leverage(self):
        maps=np.zeros((3,7,3))
        maps[2,4,1]=900.
        self.assertAlmostEqual(v.command_cap(maps),.0005)
        maps[2,4,1]=100.
        self.assertEqual(v.command_cap(maps),.001)
        maps[2,4,1]=5000.
        with self.assertRaises(ValueError):
            v.command_cap(maps)

    def test_wrong_axes_never_start_camera_or_motion(self):
        with self.assertRaisesRegex(stream.RobotError,'仅支持') as failure:
            stream.Tests().run_case(visual_servo=dict(mode='correct'))
        self.assertEqual(failure.exception.synthetic_client.calls,[])

    def test_startup_failure_closes_camera_without_force_enable(self):
        options, _ = fixture(self.root, 'observe')
        def modify(c,r):
            r.configure_contact_guard=Mock()
        with patch.object(v,'VisualServo') as factory:
            instance=factory.return_value
            instance.report={}
            instance.correct=False
            instance.open.side_effect=ValueError('相机验证失败')
            with self.assertRaisesRegex(stream.RobotError,'相机验证失败') as failure:
                stream.Tests().run_case(modify, visual_servo=options,
                    settings=WipingSettings(axis_profile='z_force_other_motion'))
        instance.close.assert_called_once()
        self.assertEqual(failure.exception.synthetic_client.calls,[])

    def test_force_lifecycle_live_vision_only_in_contact(self):
        # Run the production Python monitor and camera worker together. This
        # stub replaces the native sender, which has a separate C++ test.
        image = pixels()
        for mode in ('correct','observe'):
            options, _ = fixture(self.root, mode)
            s = self.make(mode)
            records, corrections = [], []
            def read_depth():
                time.sleep(.019)
                return time.time()-.006,.0001,image
            s.camera.read_depth.side_effect = read_depth
            def modify(c,r):
                c.config.joint_limit_margin_deg=.1
                c.limits=lambda:([-180.]*7,[180.]*7)
                r.configure_contact_guard=Mock()
                r.configure_visual_servo=Mock()
                def stats():
                    return dict(sent_samples=r.sent,contact_released=c.active,native_endpoint_verified=c.active)
                r.stats=stats
                r.visual_servo_stats=lambda:dict(applied_base_m=[0.]*3, applied_joint_deg=[0.]*7, sample_index=r.sent-1)
                def submit(stamp, value):
                    if value is not None:
                        self.assertTrue(c.active)
                        self.assertGreaterEqual(r.sent-1,s.prefix)
                        corrections.append(value)
                r.update_visual_servo=submit
                old=r.read_feedback
                def feedback():
                    state=old()
                    now=state['_feedback_monotonic']
                    onset=now-.5 if c.active else None
                    state['_force_contact']=dict(verified=c.active,ever=c.active,stable_since=onset,
                        target_since=onset,lost_since=None,error_since=None,origin=onset)
                    return state
                r.read_feedback=feedback
                def run(samples,timeout):
                    c.active=True
                    r.sent=s.prefix+1
                    deadline=time.monotonic()+1.
                    while time.monotonic()<deadline and not r.cancelled:
                        if s.report['accepted'] > 1 and any(rec['execution']['visual_servo'].get('active') and
                               rec['execution']['visual_servo']['valid'] for rec in records):
                            break
                        time.sleep(.01)
                    r.sent=len(samples)
                    return 0 if not r.cancelled else 1
                r.run=run
            with patch.object(v,'VisualServo',return_value=s), \
                    patch.object(stream.Model,'limits',np.array([[-3.,3.]]*7),create=True):
                result,c,r=stream.Tests().run_case(modify,visual_servo=options,on_sample=records.append,
                    settings=WipingSettings(axis_profile='z_force_other_motion'))
            self.assertTrue(result['completed'])
            check=result['visual_servo']['inspection']
            self.assertEqual(check['status'],'ready',check)
            self.assertIn('力控擦拭',check['text'])
            self.assertIn('工具坐标系下的表面偏移',check['text'])
            self.assertIn('Point-to-Point',check['text'])
            self.assertGreater(result['visual_servo']['accepted'],1)
            self.assertEqual(r.configure_visual_servo.called,mode=='correct')
            self.assertEqual(bool(corrections),mode=='correct')
            self.assertEqual(result['original_joint_references_preserved'],mode=='observe')
            if corrections:
                np.testing.assert_allclose(corrections[-1],[.0007,-.00035,0],atol=.00008)
            self.assertEqual(c.calls[-2:],['force_off','stop'])
            s.camera.close_session.assert_called_once()
            json.dumps(result,allow_nan=False)

    def test_cannot_enable_after_an_image_expires(self):
        s=self.make()
        now=time.monotonic()
        s.current=dict(stamp_s=now,valid=True,paired=True)
        self.assertTrue(s.ready())
        s.current=dict(stamp_s=now-.2,valid=True,paired=True)
        self.assertFalse(s.ready())
        s.current=dict(stamp_s=now,valid=False,paired=True)
        self.assertFalse(s.ready())
        with patch.object(v.threading.Thread,'start',side_effect=RuntimeError('failure')):
            with self.assertRaisesRegex(RuntimeError,'failure'):
                s.start(np.zeros((5,6)),1)
        s.close()
        s.camera.close_session.assert_called_once()


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0]], verbosity=2)
