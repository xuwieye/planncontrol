"""⑦ roomy/detached view and static rendering cache, mock feedback only."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import time

import numpy as np

os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from test_editor_handoff import fixture
from test_api_speed_and_trace import SDK
from cleanbot_hardware.client import HardwareConfig
from cleanbot_hardware.editor_program import export
from cleanbot_hardware.restriction_points import empty_config
from robot.arm_client import ArmClient
from PyQt5 import QtCore,QtGui,QtWidgets,QtTest
import config


def forbidden(*args,**kwargs):
    raise AssertionError('Layout/viewer tests must not connect/read SDK/move/stop hardware')


socket.create_connection=forbidden
for name in ('connect','power_on','power_off','movej','movel','movej_p','get_state'):
    setattr(ArmClient,name,forbidden)
app=QtWidgets.QApplication([])
if sys.platform=='win32':QtGui.QFontDatabase.addApplicationFont('C:/Windows/Fonts/msyh.ttc')
app.setFont(QtGui.QFont('Microsoft YaHei' if sys.platform=='win32' else 'Sans Serif',9))


with tempfile.TemporaryDirectory() as temporary:
    root=Path(temporary);data,report_path,report=fixture(root);bundle=export(report_path,data)
    shutil.copytree(data,root/'motion_data')
    (root/'motion_data/config.json').write_text(json.dumps(asdict(HardwareConfig())))
    os.environ['CLEANBOT_DIAGNOSTICS_ROOT']=str(root/'logs');original=config.ROOT_DIR
    for name in dir(config):
        value=getattr(config,name)
        if isinstance(value,Path) and value.is_relative_to(original):
            setattr(config,name,root/value.relative_to(original))
    QtCore.QSettings.setDefaultFormat(QtCore.QSettings.IniFormat)
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat,QtCore.QSettings.UserScope,str(root/'settings'))
    from ui.main_window import MainWindow
    window=MainWindow();window.resize(1800,1200);window.show()
    execution_tab=next(index for index in range(window.tabs.count()) if window.tabs.tabText(index).startswith('⑧'))
    window.tabs.setCurrentIndex(execution_tab);app.processEvents()
    panel=window.trajectory_panel;w=panel.window;ui=panel.compact;live=ui.live_view;canvas=live.canvas
    live.render_mode.setCurrentIndex(1)  # Exercise every 100ms sample; dedicated budget test covers default 4Hz.
    w.import_path(bundle);app.processEvents()
    assert ui._log.isHidden() and not ui.log_toggle.isChecked()
    assert canvas.height()>=480,('Embedded canvas did not get available height',canvas.size(),window.size())
    embedded_height=canvas.height()
    ui.log_toggle.click();app.processEvents();app.processEvents();assert ui._log.isVisible()
    assert canvas.height()<=embedded_height
    ui.log_toggle.click();app.processEvents();app.processEvents();assert ui._log.isHidden() and canvas.height()>=embedded_height
    for i in range(520):w.log_line.emit('synthetic hidden execution log '+str(i))
    assert ui._log.document().blockCount()<=500,'Collapsed log must not grow without bound'

    sdk=SDK();sdk.rm_get_current_arm_state=sdk.rm_movej=sdk.rm_create_robot_arm=sdk.rm_delete_robot_arm=forbidden
    window.client._arm=sdk;window.client._address='192.168.200.1:8080'
    window._robot_info={'arm_dof':7,'arm_model':'RXR75II','force_type':'6FB'}
    panel.sync_connection();now=[time.monotonic()];live.cache.clock=lambda:now[0]
    q=report['seed_joint_deg'].copy()
    panel.update_feedback({'joint':q,'_feedback_monotonic':now[0]});live.refresh()
    for _ in range(6):app.processEvents()
    canvas.grab()
    original_geometry=live.model.geometry;geometry_calls=[]
    def geometry(*args,**kwargs):
        geometry_calls.append(True);return original_geometry(*args,**kwargs)
    live.model.geometry=geometry
    geometry_id=id(canvas.pose_geometry);scene_count=canvas.scene_render_count
    for _ in range(20):
        now[0]+=.1
        panel.update_feedback({'joint':q,'_feedback_monotonic':now[0]});live.refresh();app.processEvents();canvas.grab()
    assert live.cache.status()[0]=='live' and canvas.live
    assert id(canvas.pose_geometry)==geometry_id and not geometry_calls,'Identical fresh q must reuse FK geometry'
    assert canvas.scene_render_count==scene_count,('Identical fresh q must reuse cached CAD/target/restriction image',scene_count,canvas.scene_render_count)
    counts=[]
    for _ in range(8):
        started=time.perf_counter();canvas.grab();counts.append(time.perf_counter()-started)
    assert np.median(counts)<.03,('Cached redraw unexpectedly slow',counts)
    now[0]+=1.1;live.refresh();app.processEvents();canvas.grab()
    assert not canvas.live and live.cache.status()[0]=='stale' and '超时' in live.status.text()
    assert canvas.scene_render_count>scene_count,'Freshness loss must immediately invalidate the green CAD image'
    now[0]+=.1;q[0]+=.5
    panel.update_feedback({'joint':q,'_feedback_monotonic':now[0]});live.refresh();app.processEvents();canvas.grab()
    assert canvas.live and len(geometry_calls)==1
    np.testing.assert_allclose(canvas.pose_geometry['flange'],live.model.arm.fk(np.deg2rad(q)),atol=1e-12)

    # Changing actual q must redraw the CAD, not reproject/redraw 1361 fixed
    # goals and the grid. Targets here are display-only synthetic points.
    saved_targets=canvas.targets
    canvas.targets=[{'id':i+1,'phase':'synthetic','index':i,
        'xyz':np.array([-.3+.15*i/1360,0.,.35+.04*np.sin(i/100)])} for i in range(1361)]
    live.refresh();app.processEvents();canvas.grab()
    background_count=canvas.layer_render_count['background'];overlay_count=canvas.layer_render_count['overlay']
    render_count=canvas.scene_render_count
    now[0]+=.1;q[0]+=.1
    panel.update_feedback({'joint':q,'_feedback_monotonic':now[0]});live.refresh();app.processEvents();canvas.grab()
    assert canvas.scene_render_count>render_count
    assert canvas.layer_render_count=={'background':background_count,'overlay':overlay_count}
    canvas.targets=saved_targets;canvas.grab()
    background_count=canvas.layer_render_count['background'];overlay_count=canvas.layer_render_count['overlay']
    canvas.camera.orbit(1,1);canvas.invalidate();canvas.grab()
    assert canvas.layer_render_count['background']>background_count and canvas.layer_render_count['overlay']>overlay_count
    geometry_calls.clear()  # Count the following detached-window feedback only.

    restrictions=empty_config();restrictions.update(enabled=True,points=[{'id':'view-only','label':'synthetic',
        'center_mm':[300.,100.,300.],'radius_mm':25.,'enabled':True}])
    canvas.set_restriction_points(restrictions)
    background_count=canvas.layer_render_count['background'];overlay_count=canvas.layer_render_count['overlay']
    canvas.grab()
    assert canvas.layer_render_count['background']==background_count and canvas.layer_render_count['overlay']>overlay_count
    live.begin_run();live.mark_reached('segment_1',0);live.canvas.camera.orbit(15,5);live.canvas.invalidate();canvas.grab()
    camera=canvas.camera;camera_state=(camera.yaw_deg,camera.pitch_deg,camera.distance,camera.target.copy())
    target_ids=[p['id'] for p in canvas.targets];reached=canvas.reached.copy();trail=list(canvas.trail)
    timer=live.timer;feedback_cache=live.cache
    w.normal_busy=True;w.update_buttons();assert w.stop_btn.isEnabled() and canvas.isEnabled()
    stops=[];w.stop_btn.clicked.disconnect();w.stop_btn.clicked.connect(lambda:stops.append('existing software stop signal'))
    live.expand_btn.click();app.processEvents();dialog=ui.viewer_dialog
    assert dialog and dialog.isVisible() and live.parentWidget() is dialog
    assert not dialog.isModal() and w.stop_btn.isVisible() and w.stop_btn.isEnabled()
    assert live.timer is timer and live.cache is feedback_cache and len(live.findChildren(QtCore.QTimer))==1
    assert canvas.camera is camera and canvas.restriction_config==restrictions
    assert target_ids==[p['id'] for p in canvas.targets] and reached==canvas.reached
    assert len(trail)==len(canvas.trail)
    dialog.showNormal();dialog.resize(2000,1300);app.processEvents()
    assert canvas.height()>embedded_height,('Independent view should permit a larger viewport',canvas.size())
    dialog.stop_btn.click();assert stops==['existing software stop signal'] and not sdk.calls
    now[0]+=.1;q[1]+=.5
    panel.update_feedback({'joint':q,'_feedback_monotonic':now[0]});live.refresh();app.processEvents()
    assert canvas.live and canvas.camera is camera and len(geometry_calls)==1
    assert (camera.yaw_deg,camera.pitch_deg,camera.distance)==camera_state[:3]
    np.testing.assert_equal(camera.target,camera_state[3])
    QtTest.QTest.keyClick(dialog,QtCore.Qt.Key_Escape);app.processEvents()
    assert not dialog.isVisible() and live.parentWidget() is ui.viewer_slot and canvas.isVisible()
    assert live.timer is timer and live.cache is feedback_cache and canvas.restriction_config==restrictions
    ui.detach_view();app.processEvents();dialog.close();app.processEvents()
    assert live.parentWidget() is ui.viewer_slot and not dialog.isVisible()
    assert len(stops)==1 and not sdk.calls,'Window actions must not stop/resume/move or read the robot'
    w.normal_busy=False;w.update_buttons()
    window.client._arm=None;window.client._address='';panel.sync_connection();live.refresh()
    ui.detach_view();app.processEvents();assert dialog.isVisible()
    assert window.grab().save(str(ROOT/'live_view_layout_gui.png'))
    dialog.grab().save(str(ROOT/'live_view_large_gui.png'))
    window.close();app.processEvents()
    assert not dialog.isVisible() and live.parentWidget() is ui.viewer_slot
    from ui.lifecycle import dispose_closed_window
    dispose_closed_window(app,window)
    print('⑦ layout: expanded embedded viewport, collapsed bounded log, non-modal same-view detach/Esc/close/host teardown, shared stop signal: PASS')
    print('Static exact-q feedback reuses FK and cached mesh; stale timeout unchanged, motion/camera/targets/restrictions preserved: PASS')
    print('EMBEDDED_CANVAS_HEIGHT=',embedded_height,' CACHED_REDRAW_MEDIAN_MS=',round(float(np.median(counts))*1000,2))
