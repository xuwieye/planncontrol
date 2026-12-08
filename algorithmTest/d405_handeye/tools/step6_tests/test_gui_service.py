"""GUI workflows use an in-memory SDK only, never a real controller."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest

from cleanbot_hardware.client import HardwareConfig,RealManClient,RobotError
from cleanbot_hardware.gui_service import GuiService
from test_client import FakeSDK,good_program


class GuiTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.path=Path(self.temp.name)/'reviewed.json'
        self.path.write_text(json.dumps(good_program()))
        self.sdk=FakeSDK();self.cfg=HardwareConfig(poll_s=.001,point_timeout_s=.01,
                                                 measured_base_xyyaw_mm_deg=[0,0,0])
        def factory(cfg):return RealManClient(cfg,factory=lambda:(self.sdk,None),probe=lambda:None)
        self.s=GuiService(self.cfg,client_factory=factory)

    def tearDown(self):self.temp.cleanup()

    def prepare(self):
        self.s.import_program(self.path)
        self.s.configure(ip=self.cfg.ip,port=self.cfg.port,speed_percent=5,base_xyyaw_mm_deg=[0,0,0])
        self.s.connect();self.s.precheck()

    def test_startup_is_offline(self):
        self.assertEqual(self.sdk.calls,[]);self.assertIsNone(self.s.client)

    def test_failed_import_clears_old_program(self):
        self.s.import_program(self.path)
        path=Path(self.temp.name)/'PREVIEW_ONLY_45.json'
        path.write_text(json.dumps({'simulation_only':True}))
        with self.assertRaises(RobotError):self.s.import_program(path)
        self.assertIsNone(self.s.path);self.assertIsNone(self.s.digest)
        self.assertEqual(self.sdk.calls,[])

    def test_precheck_never_moves(self):
        self.prepare()
        self.assertTrue(self.s.prechecked)
        self.assertFalse(any(isinstance(v,tuple) for v in self.sdk.calls))
        self.s.disconnect()

    def test_explicit_one_run_then_recheck_required(self):
        self.prepare()
        with self.assertRaises(RobotError):self.s.execute()
        self.s.execute(operator_confirmed=True,controller_identity_confirmed=True)
        self.assertFalse(self.s.config.allow_motion);self.assertFalse(self.s.client.config.allow_motion)
        self.assertFalse(self.s.prechecked)
        self.assertEqual(len([v for v in self.sdk.calls if isinstance(v,tuple)]),2)
        with self.assertRaises(RobotError):self.s.execute(operator_confirmed=True,controller_identity_confirmed=True)
        self.s.disconnect()

    def test_modified_file_blocks(self):
        self.prepare();self.path.write_text(json.dumps(good_program())+' ')
        with self.assertRaises(RobotError):self.s.execute(operator_confirmed=True,controller_identity_confirmed=True)
        self.assertFalse(any(isinstance(v,tuple) for v in self.sdk.calls))
        self.s.disconnect()

    def test_stop_reaches_sdk_and_invalidates_precheck(self):
        self.prepare();self.s.stop()
        self.assertIn('stop',self.sdk.calls);self.assertFalse(self.s.prechecked)
        self.s.disconnect()

    def test_no_disconnect_or_reimport_while_running(self):
        self.prepare();self.s.busy=True
        with self.assertRaises(RobotError):self.s.disconnect()
        with self.assertRaises(RobotError):self.s.import_program(self.path)
        self.s.busy=False;self.s.disconnect()

    def test_stopped_between_acceptance_and_sdk_cannot_start(self):
        self.prepare();original=self.s.client.execute_program
        def raced(*a,**kw):
            self.s.stop();return original(*a,**kw)
        self.s.client.execute_program=raced
        with self.assertRaises(RobotError):self.s.execute(operator_confirmed=True,controller_identity_confirmed=True)
        self.assertFalse(any(isinstance(v,tuple) for v in self.sdk.calls))
        self.assertFalse(self.s.busy);self.s.disconnect()


if __name__=='__main__':unittest.main()
