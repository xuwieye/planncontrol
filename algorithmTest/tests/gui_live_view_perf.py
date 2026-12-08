"""Offline 1920x1080 / 1361-goal dynamic CAD benchmark; no SDK or device I/O."""
import copy
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np

os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'d405_handeye'))
MODELS=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'models'/'rm75'


def forbidden(*args,**kwargs):
    raise AssertionError('Performance display test cannot create a network connection')


socket.create_connection=forbidden
from PyQt5 import QtCore,QtGui,QtWidgets
from ui.panels.live_robot_view import LiveRobotView
from cleanbot_hardware.board_settings import DEFAULTS
app=QtWidgets.QApplication([])
if sys.platform=='win32':QtGui.QFontDatabase.addApplicationFont('C:/Windows/Fonts/msyh.ttc')
app.setFont(QtGui.QFont('Microsoft YaHei' if sys.platform=='win32' else 'Sans Serif',9))
settings=copy.deepcopy(DEFAULTS)
view=LiveRobotView(MODELS,settings);view.resize(1920,1080);view.show()
view.render_mode.setCurrentIndex(1)  # Worst-case 10Hz geometry path, including true stationary noise.
for _ in range(6):app.processEvents()
q=np.asarray([14.133,86.528,-105.692,-88.331,92.416,-12.851,87.489])
targets=[(q+np.array([5.*i/1360,0.,0.,0.,0.,0.,0.])).tolist() for i in range(1361)]
program={'schema':'display.synthetic.no_execution','tool_tcp_mm_deg':settings['tool_tcp_mm_deg'],
    'tool_geometry_mm':settings['tool_geometry_mm'],'phases':[{'name':'synthetic','waypoints_deg':targets}]}
view.configure(None,program,settings,'synthetic-display-only');view.set_connected(True)
clock=[time.monotonic()];view.cache.clock=lambda:clock[0]
def feedback(joints):
    clock[0]+=.1
    assert view.accept_state({'joint':joints.tolist(),'_feedback_monotonic':clock[0]},'offline benchmark')
    view.refresh();app.processEvents();view.canvas.grab()
feedback(q)
for _ in range(6):app.processEvents()
view.canvas.grab()
canvas=view.canvas
geometry_times=[];scene_times=[]
original_geometry=view.model.geometry
def geometry(*args,**kwargs):
    started=time.perf_counter();result=original_geometry(*args,**kwargs)
    geometry_times.append(time.perf_counter()-started);return result
view.model.geometry=geometry
original_scene=canvas._draw_scene
def scene(*args,**kwargs):
    started=time.perf_counter();result=original_scene(*args,**kwargs)
    scene_times.append(time.perf_counter()-started);return result
canvas._draw_scene=scene
def summarize(values):
    return {'median_ms':round(float(np.median(values))*1000,3),
        'p95_ms':round(float(np.percentile(values,95))*1000,3),
        'max_ms':round(float(max(values))*1000,3)} if values else {'median_ms':0.,'p95_ms':0.,'max_ms':0.}
report={'view_size':[view.width(),view.height()],'canvas_size':[canvas.width(),canvas.height()],
    'target_count':len(canvas.targets),'cad_triangles':len(canvas.pose_geometry['triangles']),
    'controller_connections':0,'physical_motion_sent':False,'cases':{}}
for name,rows in (
        ('dynamic_q',[q+np.array([.5*i,.1*i,0.,0.,0.,0.,0.]) for i in range(1,11)]),
        ('stationary_noise_q',[q+np.full(7,.001*(-1 if i%2 else 1)) for i in range(10)]),
        ('stationary_exact_q',[q.copy() for _ in range(10)])):
    feedback(q.copy())
    geometry_times.clear();scene_times.clear()
    layer_counts=canvas.layer_render_count.copy();render_count=canvas.scene_render_count
    durations=[]
    for joints in rows:
        started=time.perf_counter();feedback(joints);durations.append(time.perf_counter()-started)
    assert canvas.layer_render_count==layer_counts,'Actual q changes must not redraw 1361 fixed targets/grid'
    if name=='stationary_exact_q':
        assert not geometry_times and canvas.scene_render_count==render_count
    else:
        assert len(geometry_times)==10,'True q changes may not be hidden by quantization'
    report['cases'][name]={'frames':len(rows),'refresh_and_draw':summarize(durations),
        'fk_geometry':summarize(geometry_times),'cad_scene':summarize(scene_times),
        'fk_updates':len(geometry_times),'scene_redraws':canvas.scene_render_count-render_count,
        'static_layer_redraws':{k:canvas.layer_render_count[k]-layer_counts[k] for k in layer_counts}}
view.render_mode.setCurrentIndex(0);view._rendered=None;feedback(q)
geometry_times.clear();scene_times.clear();durations=[]
layer_counts=canvas.layer_render_count.copy();sample_start=clock[0]
for i in range(10):
    started=time.perf_counter();feedback(q+np.full(7,.001*(-1 if i%2 else 1)));durations.append(time.perf_counter()-started)
assert 1<=len(geometry_times)<=4 and canvas.layer_render_count==layer_counts
assert view.pose_sample_time<view.cache.sample_time and '等待下一显示帧' in view.pose_note.text()
report['cases']['default_4hz_stationary_noise_q']={'feedback_frames':10,'simulated_feedback_interval_s':round(clock[0]-sample_start,3),
    'refresh_and_draw':summarize(durations),'fk_updates':len(geometry_times),'scene_redraws':len(scene_times),
    'cad_scene':summarize(scene_times),'total_fk_and_scene_ms':round(sum(geometry_times+scene_times)*1000,3),
    'render_compute_fraction_of_feedback_interval':round(sum(geometry_times+scene_times)/(clock[0]-sample_start),4),
    'static_layer_redraws':{k:canvas.layer_render_count[k]-layer_counts[k] for k in layer_counts},
    'displayed_pose_sample_lags_latest_feedback':view.pose_sample_time<view.cache.sample_time}
latest_stamp=view.cache.sample_time;clock[0]+=.3;view.refresh()
assert view.pose_sample_time==latest_stamp,'Published pose time must be the old actual sample, not render-now'
np.testing.assert_allclose(canvas.pose_geometry['flange'],view.model.arm.fk(np.deg2rad(view.cache.q)),atol=1e-12)
print('LIVE_VIEW_DYNAMIC_PERFORMANCE='+json.dumps(report,ensure_ascii=False))
view.timer.stop();view.close();view.deleteLater()
app.sendPostedEvents(None,QtCore.QEvent.DeferredDelete);app.processEvents()
