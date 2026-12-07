"""Real Qt event loops/threads with getter-only fake devices; no robot sockets."""
import json,os,sys,tempfile,threading,time,unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from PyQt5 import QtCore,QtWidgets
import config
from test_controller_calibration_readback import Controller
from cleanbot_hardware.client import HardwareConfig,RobotError
from cleanbot_hardware.force_wiping import WipingSettings
from ui.panels.force_calibration_panel import ForceCalibrationPanel
from ui.panels.force_control_panel import ForceTaskController,ForceTaskThread

app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class Host:
    def __init__(self,panel):
        self.panel=panel;self._robot_pending=0;self.lines=[]
        self.trajectory_panel=SimpleNamespace(
            service=SimpleNamespace(settings={'tool_tcp_mm_deg':[0,0,373,0,0,0]}),
            compact=SimpleNamespace(force_profile=QtWidgets.QLineEdit('previous_profile.json')))
    @property
    def controller_owned(self):return self.panel.window.normal_busy or bool(self.panel.window.jobs)
    def log(self,level,message):
        assert QtCore.QThread.currentThread()==app.thread()
        self.lines.append((level,message));self.panel.log.appendPlainText(level+' '+message)
    def _sync_trajectory_ownership(self):self.panel.calibration.refresh()


class Harness(QtWidgets.QWidget):
    def __init__(self,client):
        super().__init__();self.host=Host(self);self.log=QtWidgets.QPlainTextEdit();self.log.setMaximumBlockCount(300)
        self.window=ForceTaskController(self);self.service=self.window.service;self.service.client=client
        self.content=SimpleNamespace(status=QtWidgets.QLabel(),current_settings=WipingSettings,
            visual=SimpleNamespace(real_panel=SimpleNamespace(failed=self.failed)))
        self.calibration=ForceCalibrationPanel(self)
        layout=QtWidgets.QVBoxLayout(self);layout.addWidget(self.calibration);layout.addWidget(self.log)
        self.failures=[];self.beats=0;self.syncs=0
        self.timer=QtCore.QTimer(self);self.timer.setInterval(1);self.timer.timeout.connect(self.beat);self.timer.start()
    def beat(self):self.beats+=1
    def failed(self,message):self.failures.append(message)
    def can_acquire(self):return ''
    def sync_source(self):self.syncs+=1


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);folder=self.root/'motion_data';folder.mkdir()
        (folder/'config.json').write_text(json.dumps(asdict(HardwareConfig())),encoding='utf-8')
        self.root_patch=patch.object(config,'ROOT_DIR',self.root);self.root_patch.start()
        self.client=Controller();self.panel=Harness(self.client);self.panel.resize(1050,720);self.panel.show();app.processEvents()
    def tearDown(self):
        self.drain();self.panel.timer.stop();self.panel.close();self.panel.deleteLater()
        app.sendPostedEvents(None,QtCore.QEvent.DeferredDelete);app.processEvents()
        self.root_patch.stop();self.temp.cleanup()
    def until(self,predicate,seconds=5):
        deadline=time.monotonic()+seconds
        while not predicate() and time.monotonic()<deadline:app.processEvents();time.sleep(.001)
        self.assertTrue(predicate(),'Qt event-loop task did not finish')
    def drain(self):
        self.until(lambda:not self.panel.window.jobs)
        app.sendPostedEvents(None,QtCore.QEvent.DeferredDelete);app.processEvents()
    def test_200_tool_reads_log_and_release_threads_on_gui_thread(self):
        original=self.client.rm_get_current_arm_state
        def delayed_getter():time.sleep(.001);return original()
        self.client.rm_get_current_arm_state=delayed_getter
        destroyed=[]
        for i in range(200):
            self.panel.calibration.read_controller_btn.click()
            job=self.panel.window.jobs[0]
            self.assertIsInstance(job,ForceTaskThread);self.assertEqual(job.thread(),app.thread())
            job.destroyed.connect(lambda *_:destroyed.append(QtCore.QThread.currentThread()==app.thread()))
            self.drain()
            self.assertFalse(self.panel.window.normal_busy);self.assertFalse(self.panel.window.callbacks)
            self.assertEqual(self.panel.calibration.name.text(),'Clawcamer')
            self.assertEqual([f.value() for f in self.panel.calibration.com],[134.,-270.,106.])
        self.assertEqual(len(destroyed),200);self.assertTrue(all(destroyed));self.assertGreater(self.panel.beats,100)
        self.assertEqual(self.panel.findChildren(ForceTaskThread),[]);self.assertFalse(self.panel.failures)
        self.assertEqual(len(list((self.root/'motion_data/force_configuration').glob('*controller_tool_readback.json'))),200)
        self.assertTrue(all(isinstance(c,str) and c.startswith('get_') for c in self.client.calls))
    def test_failed_getter_archives_traceback_then_next_click_succeeds(self):
        original=self.client.rm_get_force_data;self.client.rm_get_force_data=lambda:(-2,{})
        self.panel.calibration.read_controller_btn.click();self.drain()
        self.assertTrue(self.panel.failures)
        reports=list((self.root/'motion_data/force_configuration').glob('*task_failed.json'));self.assertEqual(len(reports),1)
        data=json.loads(reports[0].read_text(encoding='utf-8'))
        self.assertIn('rm_get_force_data',data['exception']['traceback'])
        self.client.rm_get_force_data=original;self.panel.calibration.read_controller_btn.click();self.drain()
        self.assertEqual(self.panel.calibration.mass.value(),.532);self.assertFalse(self.panel.window.callbacks)
    def test_slow_query_keeps_ui_alive_and_refuses_duplicate_job(self):
        entered=threading.Event();release=threading.Event();done=[]
        def slow():entered.set();release.wait(2);return {'ok':True}
        self.panel.window.submit('slow',slow,callback=lambda d:done.append(d))
        self.until(entered.is_set);beats=self.panel.beats
        self.assertIsNone(self.panel.window.submit('duplicate',lambda:None))
        QtCore.QTimer.singleShot(80,release.set);self.drain()
        self.assertGreater(self.panel.beats-beats,10);self.assertEqual(done,[{'ok':True}])
    def test_callback_exception_is_reported_and_thread_ownership_recovers(self):
        def bad_callback(_):raise ValueError('synthetic render failure')
        self.panel.window.submit('render',lambda:{'report_path':'synthetic'},callback=bad_callback);self.drain()
        self.assertTrue(any('synthetic render failure' in f for f in self.panel.failures))
        self.assertFalse(self.panel.window.normal_busy)
        self.panel.calibration.read_controller_btn.click();self.drain();self.assertEqual(self.panel.calibration.name.text(),'Clawcamer')
    def test_parallel_stop_completion_does_not_release_normal_job_early(self):
        release=threading.Event();entered=threading.Event();stopped=[]
        def slow():entered.set();release.wait(2);return {'done':True}
        self.panel.window.submit('active',slow,action='readiness');self.until(entered.is_set)
        self.panel.window.submit('stop',lambda:{'cancel':True},callback=lambda d:stopped.append(d),stop=True)
        self.until(lambda:bool(stopped) and len(self.panel.window.jobs)==1)
        self.assertTrue(self.panel.window.normal_busy);self.assertEqual(self.panel.service.force_action,'readiness')
        release.set();self.drain();self.assertFalse(self.panel.window.normal_busy)
    def test_cancelled_readonly_job_reports_error_without_device_writes(self):
        def run():
            while not self.panel.service.force_cancel.wait(.01):pass
            raise RobotError('synthetic readonly cancellation')
        self.panel.window.submit('readonly cancel',run,action='readiness')
        QtCore.QTimer.singleShot(60,self.panel.service.force_cancel.set);self.drain()
        self.assertIn('synthetic readonly cancellation',self.panel.failures[-1])
        self.assertFalse(self.client.calls);self.assertFalse(self.panel.window.normal_busy)


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
