"""Offline ordinary CANFD observation, fake camera and controller only."""
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_canfd_stream as ordinary
import test_visual_servo as visual
from cleanbot_hardware.canfd_observe import CanfdObserver
from cleanbot_hardware.client import RobotError
from cleanbot_hardware.gui_service import GuiService


class ObserverTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.folder = Path(root.name)
        opts, program = visual.fixture(self.folder, 'observe')
        program['tool_tcp_mm_deg'] = [0.]*6
        self.bundle = SimpleNamespace(program=program, path=self.folder/'joint_program.json')
        self.model = Mock()
        self.model.fk.side_effect = lambda q: np.eye(4)
        self.model.steps = None
        # Scalar test model deliberately has no batched FK description.
        del self.model.steps
        with patch('cleanbot_hardware.point_cloud_collision.bound_scene',return_value=visual.surface()), \
                patch('camera.local_gemini.LocalGemini') as factory, \
                patch('cleanbot_hardware.visual_servo.correction_maps',side_effect=AssertionError('never correct')):
            self.obs = CanfdObserver(opts,self.bundle,self.model,np.zeros((12,7)),lambda:False,self.folder)
            self.camera = factory.return_value
        self.camera.open_depth_session.return_value = visual.camera()
        self.addCleanup(self.obs.close)

    def feed(self, stamp, q, sent):
        self.obs.push(dict(_feedback_monotonic=stamp,joint=[q]*7,pose=[99.]*6),sent)

    def test_actual_encoders_bracket_the_image_not_raw_waypoint_or_commands(self):
        self.feed(2.,1.,3)
        self.feed(2.01,3.,4)
        self.obs.tcp[2,3] = .373
        pose,k,moving = self.obs._at(2.005)
        np.testing.assert_allclose(self.model.fk.call_args.args[0],np.deg2rad([2.]*7))
        self.assertAlmostEqual(pose[2,3],.373)
        self.assertEqual((k,moving),(2,True))
        self.feed(2.05,4.,5)
        for t in (1.99,2.03,2.055):
            with self.assertRaises(ValueError): self.obs._at(t)

    def test_real_projection_matches_displacement_then_expires(self):
        self.obs.open()
        image = visual.pixels()
        for i in range(24):
            self.feed(1.+.005*i,0.,4+i//5)
        self.assertFalse(self.obs._estimate(1.01,image,.0001)['valid'])
        row = self.obs._estimate(1.05,image,.0001)
        self.assertTrue(row['valid'],row)
        self.obs.current = dict(row,stamp_s=1.05,status='ok')
        with patch('time.monotonic',return_value=1.08):
            detail = dict(stage='streaming',sent_samples=8)
            self.obs.publish(detail)
        np.testing.assert_allclose(detail['visual_servo']['offset_tool_mm'],[2.,-1.],atol=.2)
        self.assertEqual(self.obs.report['submitted'],0)
        with patch('time.monotonic',return_value=1.30):
            self.assertNotIn('offset_tool_mm',self.obs.reading())
            self.assertFalse(self.obs.reading()['valid'])
        self.obs.error = 'disconnect'
        with patch('time.monotonic',return_value=1.08):
            self.assertEqual(self.obs.reading()['status'],'disconnect')
            self.assertNotIn('offset_tool_mm',self.obs.reading())

    def test_no_pairing_across_motion_start_or_servo_correction(self):
        self.feed(1.,0.,0)
        self.feed(1.005,1.,1)
        with self.assertRaises(ValueError): self.obs._at(1.002)
        self.assertFalse(self.obs.correct)
        self.assertIsNone(self.obs.maps)
        self.assertEqual(self.obs.report['gain'],0.)
        with self.assertRaises(RobotError):
            self.obs.wait_ready(lambda:True)


class OrdinaryRunTests(unittest.TestCase):
    def setUp(self):
        self.f = ordinary.Tests()
        self.f.setUp()
        self.addCleanup(self.f.tearDown)
        self.options = visual.fixture(self.f.root, 'observe')[0]
        self.service = GuiService(self.f.client.config)
        self.service.client = self.f.client
        self.service.path = self.f.path
        self.service.program = self.f.program
        self.service.digest = self.f.client.config.approved_program_sha256
        self.service.config.approved_program_sha256 = self.service.digest
        self.call = dict(operator_confirmed=True,controller_identity_confirmed=True)

    def test_selected_or_full_run_authorization_and_identical_samples(self):
        for phase in (None,1):
            with self.subTest(phase=phase):
                self.service.set_execution_phase(phase)
                self.f.sdk.q = self.f.seed.copy()
                self.service.execute_checked(**self.call)
                original = ordinary.Runner.last.samples.copy()
                self.f.sdk.q = self.f.seed.copy()
                history=[]
                self.f.client.motion_feedback=history.append
                with patch('cleanbot_hardware.canfd_observe.CanfdObserver',autospec=True) as factory:
                    o=factory.return_value
                    o.report={'mode':'observe','submitted':0}
                    o.publish.side_effect=lambda detail:detail.update(visual_servo=dict(mode='observe',valid=False))
                    result=self.service.execute_checked(**self.call,visual_servo=self.options)
                    self.assertEqual(factory.call_args.args[0],self.options)
                    self.assertEqual(result['connected_summary']['visual_servo']['submitted'],0)
                    o.open.assert_called_once()
                    o.close.assert_called_once()
                    o.start_observing.assert_called_once()
                    self.assertTrue(o.push.called and o.wait_ready.called)
                    self.assertTrue(any('visual_servo' in item['motion_progress'] for item in history))
                    np.testing.assert_array_equal(ordinary.Runner.last.samples,original)
                    self.assertFalse(self.f.client.config.allow_motion)
                    self.assertFalse(self.f.sdk.moves or self.f.sdk.uploads)

    def test_reject_correction_and_unsupported_mode(self):
        with self.assertRaisesRegex(RobotError,'禁止纠偏'):
            self.f.execute(visual_servo=dict(self.options,mode='correct'))
        self.f.client.config.execution_mode='stop_at_points'
        with self.assertRaisesRegex(RobotError,'CANFD'):
            self.f.execute(visual_servo=self.options)
        self.assertFalse(ordinary.Feedback.opened or self.f.sdk.moves)

    def test_legacy_program_with_synthetic_depth_stream_and_measured_encoders(self):
        image = visual.pixels()
        offset = time.time()-time.monotonic()
        def read():
            time.sleep(.015)
            return time.time()-.005,.0001,image
        def during_run():
            time.sleep(.16)
        ordinary.Runner.on_start=during_run
        with patch('camera.local_gemini.LocalGemini') as camera, \
                patch('time.time',new=lambda:time.monotonic()+offset):
            camera.return_value.open_depth_session.return_value=visual.camera()
            camera.return_value.read_depth.side_effect=read
            self.f.execute(visual_servo=self.options)
            camera.return_value.close_session.assert_called_once()
        report=self.f.client.last_connected_summary['visual_servo']
        inspection=report['inspection']
        self.assertEqual(inspection['status'],'ready',inspection)
        target=Path(inspection['path'])
        result=json.loads(target.read_text(encoding='utf8'))
        self.assertEqual(result['schema'],'cleanbot.visual_inspection.v1')
        self.assertEqual(result['session']['submitted'],0)
        self.assertIsNone(result['statistics']['xy_mm'])
        self.assertIn('未知',result['text'])
        summary=json.loads((target.parent/'execution_summary.json').read_text(encoding='utf8'))
        self.assertEqual(summary['visual_servo']['inspection'],inspection)
        self.assertEqual(report['reference_source'],'depth_only')
        self.assertGreater(report['paired_frames'],0)
        self.assertEqual((report['accepted'],report['submitted']),(0,0))
        logs=[json.loads(row)['visual_servo'] for row in Path(report['log_path']).read_text(encoding='utf8').splitlines()]
        self.assertTrue(any(row.get('depth_points',0)>100 for row in logs))
        self.assertTrue(all('offset_tool_mm' not in row for row in logs))

    def test_external_observation_reference_is_frozen_and_never_enables_force(self):
        from hashlib import sha256
        from cleanbot_hardware.point_cloud_collision import ASSET
        snapshot=self.f.root/ASSET
        np.save(snapshot,visual.surface())
        options=dict(self.options,reference_path=str(snapshot),reference_sha256=sha256(snapshot.read_bytes()).hexdigest())
        snapshot.write_bytes(b'changed')
        with self.assertRaisesRegex(RobotError,'参考点云发生变化'):
            self.f.execute(visual_servo=options)
        self.assertFalse(ordinary.Feedback.opened or hasattr(ordinary.Runner.last,'samples'))
        with self.assertRaisesRegex(ValueError,'配准参考云'):
            visual.v.VisualServo(dict(options,mode='correct'),self.f.program,self.f.path,None,np.eye(4),None,lambda:False)

    def test_preflight_error_or_stale_frame_never_dispatches_and_releases(self):
        with patch('cleanbot_hardware.canfd_observe.CanfdObserver',autospec=True) as factory:
            o=factory.return_value
            o.report={}
            o.ready.return_value=False
            with self.assertRaisesRegex(RobotError,'新鲜深度'):
                self.f.execute(visual_servo=self.options)
            o.close.assert_called_once()
            self.assertTrue(ordinary.Feedback.last.closed)
            self.assertFalse(hasattr(ordinary.Runner.last,'samples'))
            o.open.side_effect=RuntimeError('camera busy')
            with self.assertRaisesRegex(RuntimeError,'camera busy'):
                self.f.execute(visual_servo=self.options)
            self.assertEqual(o.close.call_count,2)
            self.assertFalse(hasattr(ordinary.Runner.last,'samples'))

    def test_native_cancel_closes_camera_preserves_original_stop(self):
        with patch('cleanbot_hardware.canfd_observe.CanfdObserver',autospec=True) as factory:
            o=factory.return_value
            o.report={'mode':'observe'}
            ordinary.Runner.result=1
            with self.assertRaisesRegex(RobotError,'收到取消'):
                self.f.execute(visual_servo=self.options)
            self.assertIn(('stop',),self.f.sdk.calls)
            o.close.assert_called_once()
            self.assertTrue(ordinary.Runner.last.closed and ordinary.Feedback.last.closed)

    def test_no_arm_authorization_is_granted_by_observe(self):
        with self.assertRaises(RobotError):
            self.service.execute_checked(visual_servo=self.options)
        self.assertFalse(ordinary.Feedback.opened or self.f.sdk.moves)


if __name__=='__main__':
    unittest.main(argv=sys.argv[:1],verbosity=2)
