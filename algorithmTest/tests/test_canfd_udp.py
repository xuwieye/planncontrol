"""Loopback UDP and complete SDK config restoration; no physical controller."""
import copy,json,socket,struct,sys,threading,time,unittest
from unittest.mock import MagicMock,patch
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from cleanbot_hardware.canfd_feedback import UDPFeedback,push_request
from cleanbot_hardware.client import RobotError
from test_canfd_stream import PacketTests


class FakeSDK:
    def __init__(self):
        self.original=dict(cycle=100,enable=False,port=8089,force_coordinate=2,ip='127.0.0.1',
            custom_config=dict(joint_speed=0,lift_state=1,expand_state=0,hand_state=1,
                arm_current_status=0,aloha_state=0,plus_base=1,plus_state=0))
        self.calls=[];self.fail=False
    def rm_get_realtime_push(self):return 0,copy.deepcopy(self.original)
    def rm_set_realtime_push(self,req):
        row=req.to_dict();self.calls.append(row)
        return -2 if self.fail and len(self.calls)==1 else 0


class Tests(unittest.TestCase):
    def setUp(self):
        self.arm=FakeSDK();client=SimpleNamespace(config=SimpleNamespace(ip='127.0.0.1',port=8080),
            lock=threading.RLock(),require=lambda:self.arm)
        self.feedback=UDPFeedback(client);self.sender=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        def configure(row):
            code=self.arm.rm_set_realtime_push(push_request(row))
            if code:raise RobotError('SDK error '+str(code))
        self.feedback._set=configure
    def tearDown(self):self.feedback.close();self.sender.close()
    def send(self):
        row=self.arm.calls[0];self.sender.sendto(json.dumps(PacketTests().row()).encode(),(row['ip'],row['port']))
    def test_real_udp_kernel_timestamp_and_degree_units_no_robot(self):
        self.feedback.open();self.send();row=self.feedback.read()
        self.assertEqual(row['joint'],[13.434]*7)
        self.assertLess(time.monotonic()-row['_feedback_monotonic'],.1)
        self.assertEqual(self.arm.calls[0]['cycle'],1)
        self.feedback.close();self.assertEqual(self.arm.calls[-1],self.arm.original)
    def test_expired_queued_datagram_is_not_fresh_heartbeat(self):
        self.feedback.open();self.send();time.sleep(.12)
        self.assertIsNone(self.feedback.read())
    def test_timestamp_primer_rejects_lazy_read_time_then_accepts_aged_stamp(self):
        fake=MagicMock();self.feedback.socket=fake
        fake.recvmsg.return_value=(b'cleanbot-timestamp-prime',
            [(socket.SOL_SOCKET,35,struct.pack('=qq',1,0))],0,('127.0.0.1',1))
        with patch('cleanbot_hardware.canfd_feedback.time.sleep'),patch(
                'cleanbot_hardware.canfd_feedback.time.time_ns',side_effect=[1_000_001_000,1_020_000_000]):
            self.feedback._prime_timestamps()
        self.assertEqual(self.feedback.timestamp_probe_attempts,2)
        self.assertEqual(fake.sendto.call_count,2)
        self.assertFalse(self.arm.calls)
    def test_timestamp_primer_failure_does_not_configure_robot(self):
        fake=MagicMock();self.feedback.socket=fake
        fake.recvmsg.return_value=(b'cleanbot-timestamp-prime',
            [(socket.SOL_SOCKET,35,struct.pack('=qq',1,0))],0,('127.0.0.1',1))
        with patch('cleanbot_hardware.canfd_feedback.time.sleep'),patch(
                'cleanbot_hardware.canfd_feedback.time.time_ns',return_value=1_000_001_000),patch(
                'cleanbot_hardware.canfd_feedback.time.monotonic',side_effect=[0,.1,1.1]):
            with self.assertRaisesRegex(RobotError,'时间戳未就绪'):self.feedback._prime_timestamps()
        self.assertFalse(self.arm.calls)
    def test_setter_timeout_still_restores_original_all_custom_flags(self):
        self.arm.fail=True
        with self.assertRaisesRegex(RobotError,'SDK error -2'):self.feedback.open()
        self.feedback.close();self.assertEqual(self.arm.calls[-1],self.arm.original)
        self.assertIsNone(self.feedback.socket)
    def test_missing_original_custom_field_changes_nothing(self):
        del self.arm.original['custom_config']['plus_state']
        with self.assertRaisesRegex(RobotError,'自定义字段'):self.feedback.open()
        self.assertFalse(self.arm.calls)


if __name__=='__main__':sys.argv=sys.argv[:1];unittest.main(verbosity=2)
