"""Timestamp/FK/actual-feedback tests; no physical connection or actual motion."""
from pathlib import Path
import sys
import tempfile
import time
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from test_editor_handoff import fixture,MODELS
from test_api_speed_and_trace import SDK
from cleanbot_hardware.feedback_view import FeedbackCache,LiveModel
from cleanbot_hardware.editor_program import export,digest
from cleanbot_hardware.client import HardwareConfig,RealManClient


class Tests(unittest.TestCase):
    def cache(self):
        self.now=10.;cache=FeedbackCache(clock=lambda:self.now);cache.set_connected(True);return cache
    def sample(self,stamp=None,q=None):return {'joint':q if q is not None else [0.]*7,'_feedback_monotonic':self.now if stamp is None else stamp}
    def test_disconnected_waiting_live_stale_and_recovery(self):
        c=self.cache();self.assertEqual(c.status()[0],'waiting');self.assertTrue(c.accept(self.sample(),'mock actual'))
        self.assertEqual(c.status()[0],'live');self.now+=1.01;self.assertEqual(c.status()[0],'stale')
        self.assertTrue(c.accept(self.sample(),'mock actual'));self.assertEqual(c.status()[0],'live')
        c.set_connected(False);self.assertEqual(c.status()[0],'disconnected')
        self.assertFalse(c.accept(self.sample(),'ignored disconnected'))
    def test_cached_packet_cannot_be_refreshed_by_repainting_or_reconnect(self):
        c=self.cache();sample=self.sample();c.accept(sample,'mock actual')
        self.now+=2.;self.assertFalse(c.accept(sample,'same packet'));self.assertEqual(c.status()[0],'stale')
        c.set_connected(False);c.set_connected(True)
        self.assertFalse(c.accept(sample,'late previous connection'));self.assertEqual(c.status()[0],'waiting')
    def test_out_of_order_rejected_and_latest_q_not_replaced(self):
        c=self.cache();self.now+=.2;c.accept(self.sample(q=[1.]*7),'new actual')
        self.assertFalse(c.accept(self.sample(stamp=self.now-.1,q=[5.]*7),'late old actual'))
        np.testing.assert_equal(c.q,[1.]*7)
    def test_missing_timestamp_invalid_q_or_future_cannot_claim_live(self):
        for payload in ({'joint':[0]*7},{'joint':[float('nan')]*7,'_feedback_monotonic':10.},
                {'joint':[False]*7,'_feedback_monotonic':10.}, {'joint':[0]*6,'_feedback_monotonic':10.},
                {'joint':[0]*7,'_feedback_monotonic':100.}):
            c=self.cache()
            with self.subTest(payload=payload):self.assertFalse(c.accept(payload,'invalid'));self.assertNotEqual(c.status()[0],'live')
    def test_visual_chain_equals_physical_fk_and_tcp_exactly_once(self):
        model=LiveModel(MODELS/'physical_model.urdf');rng=np.random.default_rng(21)
        tool={'shaft_diameter':20.,'head_diameter':50.,'total_length':373.}
        for q in rng.uniform(-30,30,(10,7)):
            g=model.geometry(q,[0,0,373,0,0,0],tool);fk=model.arm.fk(np.deg2rad(q))
            np.testing.assert_allclose(g['flange'],fk,atol=1e-12)
            np.testing.assert_allclose(g['tcp'][:3,3],fk[:3,3]+fk[:3,2]*.373,atol=1e-12)
            self.assertLess(len(g['triangles']),5000);self.assertTrue(np.isfinite(g['triangles']).all())
        self.assertAlmostEqual(model.geometry([0]*7,[0,0,373,0,0,0],tool)['flange'][2,3],model.arm.fk(np.zeros(7))[2,3])
    def test_wrong_model_does_not_display_other_mesh(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'model.urdf';path.write_bytes((MODELS/'physical_model.urdf').read_bytes()+b' ')
            with self.assertRaisesRegex(ValueError,'不匹配'):LiveModel(path)
    def test_planned_points_keep_original_order_and_tcp_applied_once(self):
        model=LiveModel(MODELS/'physical_model.urdf');qs=[[0.]*7,[10.]*7,[-10.]*7]
        program={'phases':[{'name':'s1','waypoints_deg':qs[:2]},{'name':'s2','waypoints_deg':qs[2:]}]}
        tcp=model.planned_points(program,[0,0,373,0,0,0]);flange=model.planned_points(program,[0,0,373,0,0,0],'flange')
        self.assertEqual([(p['id'],p['phase'],p['index']) for p in tcp],[(1,'s1',0),(2,'s1',1),(3,'s2',0)])
        self.assertEqual([p['joint_deg'] for p in tcp],qs)
        for i,q in enumerate(qs):
            t=model.arm.fk(np.deg2rad(q));np.testing.assert_allclose(flange[i]['xyz'],t[:3,3],atol=1e-12)
            np.testing.assert_allclose(tcp[i]['xyz'],t[:3,3]+t[:3,2]*.373,atol=1e-12)
        offset=np.eye(4);offset[:3,3]=[.012,-.023,.373]
        offset[:3,:3]=Rotation.from_euler('xyz',[13.,-19.,27.],degrees=True).as_matrix()
        planned=model.planned_points(program,[12.,-23.,373.,13.,-19.,27.])
        for point,q in zip(planned,qs):
            expected=model.arm.fk(np.deg2rad(q))
            np.testing.assert_allclose(point['flange_pose'],expected,atol=1e-12)
            np.testing.assert_allclose(point['pose'],expected@offset,atol=1e-12)
            np.testing.assert_allclose(point['xyz'],(expected@offset)[:3,3],atol=1e-12)
    def test_motion_callback_includes_measured_intermediate_q_not_target(self):
        with tempfile.TemporaryDirectory() as temp:
            data,report_path,report=fixture(Path(temp));path=export(report_path,data)
            class MovingSDK(SDK):
                goal=None;left=0
                def rm_movej(self,q,v,*args):
                    self.goal=list(q);self.left=5;self.calls.append((list(q),v,args));return 0
                def rm_get_current_arm_state(self):
                    if self.left:
                        self.q=[a+(b-a)/self.left for a,b in zip(self.q,self.goal)];self.left-=1
                    return 0,{'joint':self.q.copy(),'err':{'err':[]}}
            sdk=MovingSDK();sdk.q=report['seed_joint_deg'].copy()
            sdk.rm_get_joint_degree=lambda:(0,sdk.q.copy())
            sdk.rm_get_joint_max_speed=lambda:(0,[100]*7);sdk.rm_get_joint_max_acc=lambda:(0,[100]*7)
            client=RealManClient(HardwareConfig(allow_motion=True,approved_program_sha256=digest(path),
                environment_profile='operator_verified_site',target_tolerance_deg=.0001,poll_s=.03))
            client.arm=sdk;feedback=[];client.motion_feedback=feedback.append
            client.execute_program(path,confirm_hardware=True)
            start=report['seed_joint_deg'][0];end=report['rows'][-1]['joint_deg'][0]
            self.assertTrue(any(start+1e-8<s['joint'][0]<end-1e-8 for s in feedback))
            self.assertTrue(all('_feedback_monotonic' in s for s in feedback))
            self.assertEqual(len(sdk.calls),2)


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
