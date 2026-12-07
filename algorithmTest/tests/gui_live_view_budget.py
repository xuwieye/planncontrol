"""4Hz display-only budget and truthful pose sample timestamps; zero device I/O."""
import copy
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np

os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'d405_handeye'))
MODELS=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'models'/'rm75'
def forbidden(*a,**k):raise AssertionError('Display-budget test cannot connect to hardware')
socket.create_connection=forbidden
from PyQt5 import QtCore,QtGui,QtWidgets
from ui.panels.live_robot_view import LiveRobotView
from cleanbot_hardware.board_settings import DEFAULTS
app=QtWidgets.QApplication([])
if sys.platform=='win32':QtGui.QFontDatabase.addApplicationFont('C:/Windows/Fonts/msyh.ttc')
app.setFont(QtGui.QFont('Microsoft YaHei' if sys.platform=='win32' else 'Sans Serif',9))
view=LiveRobotView(MODELS,copy.deepcopy(DEFAULTS));view.resize(1500,1000);view.show();app.processEvents()
assert view.render_mode.currentData()==4 and view.cache.timeout_s==1.
view.set_connected(True);now=[time.monotonic()+.1];view.cache.clock=lambda:now[0]
q=np.array([14.133,86.528,-105.692,-88.331,92.416,-12.851,87.489])
calls=[];original=view.model.geometry
def geometry(*args,**kwargs):calls.append(np.array(args[0]));return original(*args,**kwargs)
view.model.geometry=geometry
def sample(offset,delta,alarm=None):
    now[0]+=offset
    state={'joint':(q+delta).tolist(),'_feedback_monotonic':now[0]}
    if alarm is not None:state['alarm']=alarm
    assert view.accept_state(state,'offline budget fixture')
    view.refresh();app.processEvents();return state
first=sample(0.,0.);first_pose_stamp=view.pose_sample_time
assert first_pose_stamp==first['_feedback_monotonic'] and len(calls)==1
sample(.1,.001)
assert len(calls)==1 and view.pose_sample_time==first_pose_stamp
assert view.cache.sample_time>view.pose_sample_time and '等待下一显示帧' in view.pose_note.text()
np.testing.assert_equal(calls[-1],q)
canvas=view.canvas;canvas.grab();cad_count=canvas.cad_render_count
canvas.targets=[{'id':1,'phase':'display-only','index':0,'xyz':np.array([0.,0.,.3])},
    {'id':2,'phase':'display-only','index':1,'xyz':np.array([.1,0.,.3])}]
for index in (0,1,0):
    canvas.active_target=('display-only',index);canvas.grab()
assert canvas.cad_render_count==cad_count,'Progress changes cannot redraw the old CAD at feedback rate'
sample(.1,.002)
assert len(calls)==1 and view.pose_sample_time==first_pose_stamp
canvas=view.canvas;camera=canvas.camera;camera.orbit(3,2);canvas.invalidate()
count=canvas.scene_render_count;canvas.grab()
assert canvas.scene_render_count>count and len(calls)==1,'3D interaction cannot wait for the CAD budget'
last=sample(.051,.003)
assert len(calls)==2 and view.pose_sample_time==last['_feedback_monotonic']
np.testing.assert_equal(calls[-1],q+.003)  # Skip superseded samples, no queue/quantization.
np.testing.assert_allclose(canvas.pose_geometry['flange'],view.model.arm.fk(np.deg2rad(q+.003)),atol=1e-12)
sample(.05,.004,alarm=['20488'])
assert len(calls)==2 and '控制器欠压' in view.alarm_note.text()
assert view.pose_sample_time==last['_feedback_monotonic'],'Unpublished actual q may not refresh displayed-pose timestamp'
view.feedback_failed('synthetic disconnected before next CAD frame');view.refresh()
assert not canvas.live and '失败' in view.status.text() and len(calls)==2
assert view.cache.timeout_s==1.
sample(.05,.005,alarm=[])
assert canvas.live and len(calls)==2
now[0]+=1.01;view.refresh();app.processEvents()
assert not canvas.live and view.cache.status()[0]=='stale' and '超时' in view.status.text()
view.render_mode.setCurrentIndex(1)
sample(.1,.006)
count=len(calls);sample(.1,.007)
assert len(calls)==count+1 and view.render_mode.currentData()==10
np.testing.assert_equal(calls[-1],q+.007)
assert view.pose_sample_time==view.cache.sample_time
assert '控制/反馈频率不变' in view.pose_note.text()
view.timer.stop();view.close();view.deleteLater();app.sendPostedEvents(None,QtCore.QEvent.DeferredDelete);app.processEvents()
print('Display-only default 4Hz / selectable 10Hz; exact latest q, independent actual pose-sample time, no queued old frames, unchanged 1s stale/alarm checks, immediate camera interaction: PASS')
