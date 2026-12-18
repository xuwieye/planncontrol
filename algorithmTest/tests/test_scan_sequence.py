"""Offline scan sequence tests with synthetic images and fake encoder feedback."""
import sys, tempfile, json, threading, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'d405_handeye'/'tools'),str(ROOT/'tests')]
import selftest_stitch as fx
from calib.stitch import StitchSettings, ScanWriter, StitchRunner, StitchError
from calib.stitch_positions import ScanSequence, measured
from robot.arm_client import ArmClient

class Arm:
    connected=True
    dof=7
    alarm=False
    settled=True
    idle=True
    fail_restore=False
    def __init__(self):
        self.q=[0.]*7
        self.moves=[]
        self.stops=0
        self.restored=[]
    def power_state(self):return 1
    def run_mode(self):return 1
    def scan_idle(self):return self.idle
    def get_state(self):
        return dict(joint=list(self.q),pose=[self.q[0]*.001,0.,.5,0.,0.,0.],alarm=['1'] if self.alarm else [])
    def joint_limits(self):return [-170.]*7,[170.]*7
    def wait_until_settled(self,*args):return self.settled
    def scan_movej(self,q,speed,stop):
        self.moves.append((list(q),speed))
        self.q=list(q)
    def ensure_zero_tool_frame(self):return 'brush'
    def restore_tool_frame(self,name):
        if self.fail_restore:raise RuntimeError('restore failed')
        self.restored.append(name)
    def stop_now(self):self.stops+=1

class Tests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        self.arm=Arm()
        self.writer=ScanWriter(root)
        self.camera=fx.FakeCamera(fx.FakeSession(fx.FakeScene(160,120,140,140),np.eye(4),
                              [fx.camera_pose_looking_at()]),root/'tmp',frames=1)
        self.runner=StitchRunner(settings=StitchSettings(frames_per_pose=1,settle_check=False,
                     auto_zero_tool=True),robot=self.arm,camera=self.camera,writer=self.writer)
        self.points=[[0.]*7,[1.]*7,[2.]*7]
    def seq(self):
        return ScanSequence(self.runner,self.points,3,True)
    def test_ordered_capture_real_files_feedback_and_no_return(self):
        progress=[]
        self.runner.on_progress=lambda p,t:progress.append(p)
        job=self.seq()
        self.points[-1][0]=10.
        result=job.run()
        self.assertEqual(result['auto_count'],3)
        self.assertEqual(self.camera.calls,3)
        self.assertEqual(self.arm.moves,[([1.]*7,3),([2.]*7,3)])
        self.assertEqual(self.arm.restored,['brush']*3)
        self.assertEqual(progress,[33,67,100])
        for i in range(1,4):
            folder=self.writer.samples_dir/f'scan_{i:03d}'
            row=json.loads((folder/'scan.json').read_text(encoding='utf8'))
            self.assertEqual(row['joint_deg'],[float(i-1)]*7)
            self.assertEqual(row['waypoint_index'],i)
            self.assertAlmostEqual(row['flange_pose'][0],(i-1)*.001)
            self.assertTrue((folder/'color_00.jpg').is_file())
            self.assertTrue((folder/'depth_00.png').is_file())
            self.assertTrue((folder/row['cloud']['file']).is_file())
        with self.assertRaises(StitchError):job.run()
    def test_validate_entire_list_before_first_move(self):
        for bad in ([],[[False]*7],[[1]*6],[[float('nan')]*7],[[1]*7,[500]*7]):
            with self.assertRaises(StitchError):ScanSequence(self.runner,bad,3,True).run()
        for speed,confirmed in ((0,True),(11,True),(3,False),(True,True)):
            with self.assertRaises(StitchError):ScanSequence(self.runner,self.points,speed,confirmed).run()
        self.assertFalse(self.arm.moves or self.camera.calls)
    def test_stop_during_first_move(self):
        self.points=self.points[1:]
        job=self.seq()
        def interrupt(q,speed,stop):stop.set()
        self.arm.scan_movej=interrupt
        with self.assertRaisesRegex(StitchError,'停止'):job.run()
        self.assertEqual(self.arm.stops,1)
        self.assertEqual(self.camera.calls,0)
    def test_alarm_or_unsettled_start_never_moves(self):
        for name in ('alarm','settled','idle','connected'):
            with patch.object(self.arm,name,name=='alarm'):
                with self.assertRaises(StitchError):self.seq().run()
        self.assertFalse(self.arm.moves or self.camera.calls)
    def test_partial_samples_survive_unsettled_second_point(self):
        with patch.object(self.arm,'wait_until_settled',side_effect=[True,True,False]):
            with self.assertRaisesRegex(StitchError,'停稳超时'):self.seq().run()
        self.assertEqual(self.writer.count_samples(),1)
        self.assertEqual(self.camera.calls,1)
        self.assertEqual(len(self.arm.moves),1)
    def test_movement_during_exposure_rejected(self):
        original=self.camera.capture
        def drift(*args,**kwargs):
            self.arm.q[1]=.05 if self.arm.q[1]==0 else 0
            return original(*args,**kwargs)
        self.camera.capture=drift
        with self.assertRaisesRegex(StitchError,'采图期间变化 J2 .*3 次'):self.seq().run()
        self.assertEqual(self.camera.calls,3)
        self.assertEqual(self.writer.count_samples(),0)
        self.assertFalse(self.arm.moves)
    def test_gemini_warmup_outside_capture_and_retry_without_move(self):
        from types import SimpleNamespace
        from camera.local_gemini import LocalGemini
        cam=LocalGemini()
        events=[]
        def start(*args):
            events.append('open')
            self.arm.q[4]=.042
            return SimpleNamespace(pipeline='test')
        def frames(stream,count):
            events.append('frame')
            if self.camera.calls==0:self.arm.q[4]=.002
            return self.camera.capture(count)
        cam._start=start
        cam._capture=frames
        cam._stop=lambda pipeline:events.append('close')
        cam.probe=lambda:{'ok':True}
        self.runner.camera=cam
        self.points=[[1.]*4+[0.,1.,1.]]
        row=self.seq().run()
        self.assertEqual(events,['open','frame','close']*2)
        self.assertEqual(len(self.arm.moves),1)
        self.assertEqual(self.writer.count_samples(),1)
        data=json.loads((row['folder']/'scan.json').read_text(encoding='utf8'))
        self.assertEqual(data['capture_checks'][0]['before_deg'][4],.042)
        self.assertIn('J5',data['capture_checks'][0]['rejected'])
        self.assertEqual(data['joint_deg'][4],.042)
    def test_off_target_and_alarm_do_not_retry(self):
        original=self.camera.capture
        for issue in ('offtarget','alarm'):
            def fail(*args,**kwargs):
                if issue=='alarm':self.arm.alarm=True
                else:self.arm.q[3]=.12
                return original(*args,**kwargs)
            self.camera.capture=fail
            with self.assertRaisesRegex(StitchError,'偏离目标 J4|报警'):self.seq().run()
            self.arm.q=[0.]*7
        self.assertEqual(self.camera.calls,2)
        self.assertFalse(self.arm.moves or self.writer.count_samples())
    def test_resume_legacy_prefix_after_failure_uses_current_position(self):
        self.points=[[float(i)]*7 for i in range(6)]
        original=self.camera.capture
        def drift(*args,**kwargs):
            if self.camera.calls>=3:
                self.arm.q[4]=3.04 if self.arm.q[4]==3. else 3.
            return original(*args,**kwargs)
        self.camera.capture=drift
        with self.assertRaisesRegex(StitchError,'4/6.*J5'):self.seq().run()
        self.assertEqual(self.writer.count_samples(),3)
        files=sorted(self.writer.samples_dir.glob('*/scan.json'))
        for path in files:
            old=json.loads(path.read_text(encoding='utf8'))
            del old['capture_checks']
            path.write_text(json.dumps(old),encoding='utf8')
        previous={p:p.read_bytes() for p in self.writer.samples_dir.rglob('*') if p.is_file()}
        self.camera.capture=original
        self.arm.moves.clear()
        self.runner.writer=ScanWriter(self.writer.root,name=self.writer.name,resume=True)
        def resume():return ScanSequence(self.runner,self.points,5,True,start_index=4).run()
        with patch.object(self.arm,'q',[0.]*7):
            with self.assertRaisesRegex(StitchError,'续采起点'):resume()
        self.points[0][3]=10.
        with self.assertRaisesRegex(StitchError,'点位列表不符'):resume()
        self.points[0][3]=0.
        self.assertFalse(self.arm.moves)
        self.assertEqual(resume()['auto_count'],3)
        self.assertEqual(self.arm.moves,[([4.]*7,5),([5.]*7,5)])
        self.assertTrue(all(p.read_bytes()==b for p,b in previous.items()))
        self.assertEqual([json.loads(p.read_text(encoding='utf8'))['waypoint_index']
                          for p in sorted(self.writer.samples_dir.glob('*/scan.json'))],list(range(1,7)))
        with self.assertRaisesRegex(StitchError,'原会话'):resume()
    def test_stop_between_capture_attempts(self):
        job=self.seq()
        original=self.camera.capture
        def drift(*args,**kwargs):
            self.arm.q[1]=.05
            return original(*args,**kwargs)
        self.camera.capture=drift
        def cancel(kind,payload):
            if kind=='log' and '丢弃' in payload['message']:job.cancelled.set()
        self.runner.on_event=cancel
        with self.assertRaisesRegex(StitchError,'已停止'):job.run()
        self.assertEqual(self.camera.calls,1)
        self.assertFalse(self.arm.moves or self.writer.count_samples())
    def test_tool_restore_failure_ends_sequence(self):
        self.arm.fail_restore=True
        with self.assertRaisesRegex(StitchError,'恢复工具系'):self.seq().run()
        self.assertFalse(self.arm.moves or self.writer.count_samples())
    def test_stop_in_camera_does_not_advance(self):
        job=self.seq()
        original=self.camera.capture
        def abort(*args,**kwargs):
            job.cancelled.set()
            return original(*args,**kwargs)
        self.camera.capture=abort
        with self.assertRaises(StitchError):job.run()
        self.assertFalse(self.arm.moves or self.writer.count_samples())
    def test_manual_capture_preserved_and_next_index_continues(self):
        self.runner.capture_once()
        self.assertEqual(self.seq().run()['index'],4)
        self.assertEqual(self.writer.count_samples(),4)
    def test_sdk_command_is_nonblocking_unblended_and_stop_is_latched(self):
        from unittest.mock import Mock
        api=ArmClient()
        api._dof=7
        api._arm=Mock()
        api._arm.rm_get_arm_current_trajectory.return_value=dict(return_code=0,trajectory_type=0)
        event=threading.Event()
        def racing(*a):
            event.set()
            return 0
        api._arm.rm_movej.side_effect=racing
        api._arm.rm_set_arm_stop.return_value=0
        with self.assertRaises(RuntimeError):api.scan_movej([3.]*7,3,event)
        api._arm.rm_movej.assert_called_once_with([3.]*7,3,0,0,0)
        api._arm.rm_set_arm_stop.assert_called_once()
        with self.assertRaises(RuntimeError):api.scan_movej([3.]*7,3,event)
        self.assertEqual(api._arm.rm_movej.call_count,1)

if __name__=='__main__':unittest.main(argv=sys.argv[:1],verbosity=2)
