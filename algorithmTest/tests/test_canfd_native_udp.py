"""Native UDP + native C sender, including Python GIL stall. No robot access."""
import ctypes as C
from pathlib import Path
import socket,sys,threading,time,unittest
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'d405_handeye'))
from cleanbot_hardware.canfd_native import NativeRunner


class Tests(unittest.TestCase):
    def setUp(self):
        self.r=NativeRunner();self.r.prepare_realtime()
        self.stub=C.CDLL(str(ROOT/'tests/libcanfd_test_stub.so'));self.stub.test_reset(0,0)
        self.r.function=C.cast(self.stub.test_send,C.c_void_p);self.r.handle=C.c_void_p(1)
        self.sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET,35,1);self.sock.bind(('127.0.0.1',0))
        self.samples=np.zeros((401,7),dtype=np.float32)
        f=SimpleNamespace(socket=self.sock,client=SimpleNamespace(config=SimpleNamespace(ip='127.0.0.1')))
        self.r.attach_feedback(f,self.samples,.1)
        self.stub.test_udp_start(self.sock.getsockname()[1]);time.sleep(.05)
    def tearDown(self):self.stub.test_udp_stop();self.r.close();self.sock.close()
    def test_feedback_and_endpoint_survive_300ms_python_gil_stall(self):
        def freeze():C.PyDLL(None).usleep(300000) # Holds the GIL; UDP C thread continues.
        timer=threading.Timer(.2,freeze);timer.start()
        try:code=self.r.run(self.samples,1)
        finally:timer.join()
        stats=self.r.stats();print('native_udp_GIL_stall_evidence',code,stats,flush=True)
        self.assertEqual(code,0);self.assertEqual(stats['sent_samples'],401)
        self.assertTrue(stats['native_endpoint_verified'] and stats['realtime_priority_enabled'])
        self.assertLess(stats['maximum_feedback_age_ms'],100)
        row=self.r.read_feedback(force=True);self.assertEqual(row['joint'],[0]*7)
    def test_native_alarm_stops_without_python_reader(self):
        timer=threading.Timer(.1,lambda:self.stub.test_udp_mode(1));timer.start()
        try:code=self.r.run(self.samples,1)
        finally:timer.join()
        self.assertEqual(code,10);self.assertEqual(self.r.stats()['native_feedback_error'],1)
    def test_udp_loss_watchdog_still_stops_without_python_reader(self):
        timer=threading.Timer(.1,lambda:self.stub.test_udp_mode(2));timer.start()
        try:code=self.r.run(self.samples,1)
        finally:timer.join()
        self.assertEqual(code,5);self.assertLess(self.r.stats()['sent_samples'],60)
    def test_4ms_mock_sdk_send_preserves_every_sample(self):
        self.stub.test_delay(4000);code=self.r.run(self.samples,1)
        self.assertEqual(code,0);self.assertEqual(self.r.stats()['sent_samples'],401)
        self.assertEqual(self.stub.test_calls(),401+self.r.stats()['final_hold_samples'])
        self.assertGreater(self.r.stats()['maximum_sdk_send_ms'],4)

    def test_50hz_uses_low_follow_and_20ms_actual_intervals(self):
        self.r.configure_frequency(50);self.stub.test_expected_follow(0)
        self.stub.test_delay(4000)
        started=time.monotonic();code=self.r.run(self.samples,1);elapsed=time.monotonic()-started
        stats=self.r.stats()
        self.assertEqual(code,0);self.assertEqual(stats['sent_samples'],401)
        self.assertGreaterEqual(elapsed,8)
        self.assertLess(stats['maximum_interval_ms'],36)
        self.assertGreater(stats['minimum_interval_ms'],10)
        self.assertEqual(stats['frequency_hz'],50);self.assertFalse(stats['follow'])
        print('NATIVE_50HZ_LOW_FOLLOW_EVIDENCE',stats,flush=True)

    def native_fault(self,mode,code,error):
        timer=threading.Timer(.1,lambda:self.stub.test_udp_mode(mode));timer.start()
        try:result=self.r.run(self.samples,1)
        finally:timer.join()
        self.assertEqual(result,code);self.assertEqual(self.r.stats()['native_feedback_error'],error)

    def test_joint_alarm_stops_native_sender(self):self.native_fault(3,10,2)
    def test_disabled_joint_stops_native_sender(self):self.native_fault(4,10,3)
    def test_incompatible_state_stops_native_sender(self):self.native_fault(5,10,4)
    def test_incomplete_packets_cannot_refresh_watchdog(self):self.native_fault(6,5,0)
    def test_malformed_packets_cannot_refresh_watchdog(self):self.native_fault(7,5,0)
    def test_tracking_error_stops_without_python_reader(self):self.native_fault(8,10,6)
    def test_controller_stop_stops_without_python_reader(self):self.native_fault(9,10,5)

if __name__=='__main__':sys.argv=sys.argv[:1];unittest.main(verbosity=2)
