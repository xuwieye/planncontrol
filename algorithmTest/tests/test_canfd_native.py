"""Native scheduler with C mock sender. No robot connection or SDK call."""
import ctypes as C
import os
from pathlib import Path
import sys
import threading
import time
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'d405_handeye'))
from cleanbot_hardware.canfd_native import NativeRunner


class Tests(unittest.TestCase):
    def setUp(self):
        self.runner=NativeRunner();self.stub=C.CDLL(str(ROOT/'tests/libcanfd_test_stub.so'))
        self.runner.prepare_realtime()
        self.stub.test_reset(0,0);self.runner.function=C.cast(self.stub.test_send,C.c_void_p)
        self.runner.handle=C.c_void_p(1);self.stop=threading.Event();self.thread=None
    def tearDown(self):
        self.stop.set()
        if self.thread:self.thread.join()
        self.runner.close()
    def heartbeat(self):
        while not self.stop.is_set():
            self.runner.feedback(time.monotonic_ns(),True);self.stop.wait(.01)
    def run_native(self,n=40,heartbeat=True):
        self.runner.feedback(time.monotonic_ns(),True)
        if heartbeat:
            self.thread=threading.Thread(target=self.heartbeat);self.thread.start()
        return self.runner.run(np.zeros((n,7),dtype=np.float32),1)
    def test_200hz_native_c_mock_all_samples_and_stats(self):
        code=self.run_native(80);stats=self.runner.stats()
        print('native_timing_evidence',code,stats,flush=True)
        self.assertEqual(code,0);self.assertEqual(stats['sent_samples'],80)
        self.assertEqual(self.stub.test_calls(),80)
        self.assertLessEqual(stats['maximum_lateness_ms'],2.5)
        self.assertLessEqual(stats['maximum_interval_ms'],9)
    def test_cancel_is_latched_before_first_dispatch(self):
        self.runner.cancel();self.assertEqual(self.run_native(),1);self.assertEqual(self.stub.test_calls(),0)
    def test_sdk_error_stops_at_exact_failed_send_no_retry(self):
        self.stub.test_reset(3,0);self.assertEqual(self.run_native(),4)
        self.assertEqual(self.stub.test_calls(),3);self.assertEqual(self.runner.stats()['last_sdk_code'],-1)
    def test_slow_sender_does_not_catch_up_or_skip(self):
        self.stub.test_reset(0,3);self.assertEqual(self.run_native(),2)
        self.assertEqual(self.stub.test_calls(),3)
        stats=self.runner.stats()
        self.assertEqual(stats['failure_sample_tick'],3)
        self.assertGreater(stats['failure_lateness_ms'],2.5)
        self.assertGreater(stats['maximum_lateness_ms'],2.5)
    def test_native_feedback_watchdog_works_without_python_monitor(self):
        self.assertEqual(self.run_native(80,False),5)
        self.assertLess(self.stub.test_calls(),25)
    def test_cancel_during_stream_no_more_sends_after_return(self):
        timer=threading.Timer(.04,self.runner.cancel);timer.start()
        try:self.assertEqual(self.run_native(80),1)
        finally:timer.join()
        count=self.stub.test_calls();time.sleep(.02);self.assertEqual(self.stub.test_calls(),count)
    def test_real_sdk_abi_can_be_bound_without_connection(self):
        from types import SimpleNamespace
        from Robotic_Arm.rm_robot_interface import rm_robot_handle
        handle=rm_robot_handle();self.runner.bind_sdk(SimpleNamespace(handle=C.pointer(handle)))

    def test_cpu_latency_request_is_owned_and_released_by_nonroot_process(self):
        from cleanbot_hardware.realtime_setup import CpuLatencyRequest
        self.assertNotEqual(os.geteuid(),0)
        with CpuLatencyRequest() as request:
            fd=request.fd
            self.assertEqual(os.readlink('/proc/self/fd/'+str(fd)),'/dev/cpu_dma_latency')
            self.assertFalse(os.get_inheritable(fd))
        self.assertIsNone(request.fd)
        with self.assertRaises(OSError):os.fstat(fd)

    def test_cpu3_excluded_stops_before_any_dispatch(self):
        allowed=os.sched_getaffinity(0)
        other=allowed-{3}
        if not other:self.skipTest('No other allowed CPU for exclusion probe')
        try:
            os.sched_setaffinity(0,other)
            self.assertEqual(self.run_native(),9)
            self.assertEqual(self.stub.test_calls(),0)
        finally:os.sched_setaffinity(0,allowed)


if __name__=='__main__':sys.argv=sys.argv[:1];unittest.main(verbosity=2)
