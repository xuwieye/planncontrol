"""Full ⑧ viewer: mock timestamped feedback only; SDK reads/writes/connections forbidden."""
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
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from test_editor_handoff import fixture
from test_api_speed_and_trace import SDK
from cleanbot_hardware.editor_program import digest,export
from cleanbot_hardware.restriction_points import empty_config,normalize_config,config_digest,RestrictionModel
from cleanbot_hardware.client import HardwareConfig
from PyQt5 import QtCore,QtGui,QtWidgets,QtTest
from robot.arm_client import ArmClient
import config

def forbidden(*a,**k):raise AssertionError('Viewer must not connect, read SDK or command hardware')
socket.create_connection=forbidden
for name in ('connect','power_on','power_off','movej','movel','movej_p','get_state'):setattr(ArmClient,name,forbidden)
app=QtWidgets.QApplication([])
if sys.platform=='win32':QtGui.QFontDatabase.addApplicationFont('C:/Windows/Fonts/msyh.ttc')
app.setFont(QtGui.QFont('Microsoft YaHei' if sys.platform=='win32' else 'Sans Serif',9))

with tempfile.TemporaryDirectory() as temp:
    root=Path(temp);data,report_path,report=fixture(root)
    source=Path(report['source'])
    restrictions=empty_config();restrictions.update(enabled=True,clearance_mm=5.,
        boxes=[dict(id='support',label='支架',enabled=True,center_mm=[380.,210.,265.],
                    size_mm=[50.,70.,90.],rpy_deg=[0.,0.,30.])],
        cylinders=[dict(id='pipe',label='圆柱',enabled=True,center_mm=[600.,220.,310.],
                        radius_mm=22.,height_mm=120.,rpy_deg=[0.,90.,0.])],
        camera=dict(enabled=True,frame='flange',center_mm=[50.,10.,20.],size_mm=[20.,25.,30.],
                    rpy_deg=[15.,0.,0.]))
    restrictions=normalize_config(restrictions)
    authored=json.loads(source.read_text(encoding='utf-8'));authored['restriction_config']=restrictions
    source.write_text(json.dumps(authored),encoding='utf-8')
    report.update(source_sha256=digest(source),restriction_config=restrictions,
        restriction_config_sha256=config_digest(restrictions),
        restriction_check=RestrictionModel(data,restrictions,report['settings']['tool_geometry_mm']).summary())
    report['check_scope'].update(restriction_points_checked=True,point_cloud_collision_checked=False,
        environment_cylinders_checked=True)
    report_path.write_text(json.dumps(report),encoding='utf-8')
    bundle=export(report_path,data)
    shutil.copytree(data,root/'motion_data')
    (root/'motion_data/config.json').write_text(json.dumps(asdict(HardwareConfig())))
    os.environ['CLEANBOT_DIAGNOSTICS_ROOT']=str(root/'logs');original=config.ROOT_DIR
    for name in dir(config):
        value=getattr(config,name)
        if isinstance(value,Path) and value.is_relative_to(original):setattr(config,name,root/value.relative_to(original))
    QtCore.QSettings.setDefaultFormat(QtCore.QSettings.IniFormat)
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat,QtCore.QSettings.UserScope,str(root/'settings'))
    from ui.main_window import MainWindow
    window=MainWindow();window.resize(1700,1100);window.show()
    execution_tab=next(index for index in range(window.tabs.count()) if window.tabs.tabText(index).startswith('⑧'))
    window.tabs.setCurrentIndex(execution_tab);app.processEvents()
    panel=window.trajectory_panel;w=panel.window;live=panel.compact.live_view;canvas=live.canvas
    live.render_mode.setCurrentIndex(1)  # This test checks each 100ms actual sample, not the default 4Hz display budget.
    assert live.isVisible() and not canvas.live and canvas.pose_geometry is None
    w.import_path(bundle);app.processEvents();assert canvas.pose_geometry is None,'Import cannot animate a target'
    assert len(canvas.targets)==2 and canvas.targets[0]['id']==1
    assert live.inspect_point.maximum()==2 and canvas.inspected_target()['id']==1
    assert 'P1' in live.target_pose_note.text() and 'XYZ' in live.target_pose_note.text() and 'RPY' in live.target_pose_note.text()
    assert '⑥环境框 1 个' in live.target_pose_note.text() and len(canvas.restriction_boxes)==1
    np.testing.assert_allclose(canvas.restriction_boxes[0]['vertices'].mean(axis=0),[.380,.210,.265],atol=1e-12)
    assert '⑥圆柱禁区 1 个' in live.target_pose_note.text() and len(canvas.restriction_cylinders)==1
    cylinder=canvas.restriction_cylinders[0]
    np.testing.assert_allclose(cylinder['center_m'],[.600,.220,.310],atol=1e-12)
    np.testing.assert_allclose(np.ptp(cylinder['rings'][:,:,0]),.120,atol=1e-12)
    live.inspect_point.setValue(2);assert canvas.inspected_target()['id']==2 and 'P2' in live.target_pose_note.text()
    assert canvas.restriction_cylinders[0] is cylinder
    planned_flange=live.model.arm.fk(np.deg2rad(report['rows'][1]['joint_deg']))
    np.testing.assert_allclose(canvas.inspected_target()['flange_pose'],planned_flange,atol=1e-12)
    planned_camera=canvas._planned_camera_box(canvas.inspected_target())
    np.testing.assert_allclose(planned_camera['vertices'].mean(axis=0),(planned_flange@[.050,.010,.020,1.])[:3])
    brush=canvas._planned_tool_wire(canvas.inspected_target())
    wire=np.asarray([(a,b) for a,b,_ in brush]).reshape(-1,3)
    local=(wire-planned_flange[:3,3])@planned_flange[:3,:3]
    np.testing.assert_allclose([local[:,2].min(),local[:,2].max()],[0.,.373],atol=1e-12)
    assert canvas.camera_box is None, 'File preview does not become an actual flange pose'
    live.show_target_poses.setChecked(False);assert not canvas.show_target_poses
    live.show_target_poses.setChecked(True)
    target_tcp=canvas.targets[0]['xyz'].copy();live.point_role.setCurrentIndex(1)
    assert np.isclose(np.linalg.norm(canvas.targets[0]['xyz']-target_tcp),.373)
    assert live.inspect_point.value()==2 and '法兰轨迹点' in live.target_pose_note.text()
    live.point_role.setCurrentIndex(0)
    live.inspect_point.setValue(0);assert canvas.inspected_target()['id']==1
    sdk=SDK();sdk.rm_get_current_arm_state=sdk.rm_movej=sdk.rm_create_robot_arm=sdk.rm_delete_robot_arm=forbidden
    window.client._arm=sdk;window.client._address='192.168.200.1:8080'
    window._robot_info={'arm_dof':7,'arm_model':'RXR75II','force_type':'6FB'}
    panel.sync_connection();live.refresh();assert live.cache.status()[0]=='waiting'
    now=[time.monotonic()];live.cache.clock=lambda:now[0]
    q=report['seed_joint_deg'].copy()
    panel.update_feedback({'joint':q,'_feedback_monotonic':now[0]});live.refresh();app.processEvents()
    assert canvas.live and canvas.pose_geometry is not None
    expected=live.model.arm.fk(np.deg2rad(q));np.testing.assert_allclose(canvas.pose_geometry['flange'],expected)
    np.testing.assert_allclose(canvas.camera_box['vertices'].mean(axis=0),(expected@[.050,.010,.020,1.])[:3])
    assert '373' in live.details.text() and '关节正解TCP轨迹' in live.legend.text()
    image1=canvas.grab().toImage()
    overlay_count=canvas.layer_render_count['overlay']
    now[0]+=.1;q[0]+=.5
    panel.update_feedback({'joint':q,'_feedback_monotonic':now[0]});live.refresh();app.processEvents();canvas.grab()
    assert canvas.layer_render_count['overlay']==overlay_count,'Actual camera updates must not redraw fixed file poses'
    camera=canvas.camera;camera.orbit(37,12);camera.zoom(1);canvas.invalidate()
    camera_values=(camera.yaw_deg,camera.pitch_deg,camera.distance,camera.target.copy())
    now[0]+=.1;q[0]+=8
    w.normal_busy=True;w.update_buttons();assert canvas.isEnabled() and w.stop_btn.isEnabled()
    # This is the same receiving slot used by execution's actual intermediate feedback.
    w._moving_feedback({'joint':q,'_feedback_monotonic':now[0]});live.refresh();app.processEvents()
    assert canvas.live and len(canvas.trail)>=2
    np.testing.assert_allclose(canvas.pose_geometry['flange'],live.model.arm.fk(np.deg2rad(q)))
    assert canvas.camera is camera
    assert (camera.yaw_deg,camera.pitch_deg,camera.distance)==camera_values[:3]
    np.testing.assert_equal(camera.target,camera_values[3])
    assert canvas.grab().toImage()!=image1
    # Target highlighting is progress only; it does not animate the model to a goal.
    live.begin_run();now[0]+=.1
    w._moving_feedback({'joint':q,'_feedback_monotonic':now[0],
        'motion_progress':{'phase':'segment_1','index':1,'api_speed_percent':20,'elapsed_s':0.,'maximum_target_error_deg':8.}})
    live.refresh();assert canvas.active_target==('segment_1',1) and not canvas.reached
    assert canvas.inspected_target()['id']==2 and 'P2' in live.target_pose_note.text()
    np.testing.assert_allclose(canvas.pose_geometry['flange'],live.model.arm.fk(np.deg2rad(q)))
    live.mark_reached('segment_1',1);assert ('segment_1',1) in canvas.reached
    assert canvas.inspected_target()['id']==2, 'Follow mode keeps the last reached target'
    live.end_run('failed');assert canvas.run_status=='failed'
    now[0]+=.1;panel.update_feedback({'joint':q,'_feedback_monotonic':now[0],'alarm':['20488']});live.refresh()
    assert live.alarm_note.isVisible() and '控制器欠压' in live.alarm_note.text() and 'DC-DC' in live.alarm_note.text()
    now[0]+=.1;panel.update_feedback({'joint':q,'_feedback_monotonic':now[0],'alarm':[]});live.refresh()
    assert not live.alarm_note.isVisible() and not sdk.calls
    old_q=live.cache.q.copy();old_stamp=live.cache.sample_time
    # Repaint / view changes / clearing a line cannot refresh the hardware timestamp.
    canvas.preset('front');canvas.fit_view();live.clear_btn.click();live.refresh()
    assert live.cache.sample_time==old_stamp and not canvas.trail
    now[0]+=1.2;live.refresh();assert not canvas.live and '超时' in live.status.text()
    w._moving_feedback({'joint':q,'_feedback_monotonic':old_stamp});live.refresh()
    assert not canvas.live,'Replaying an old sample must remain stale'
    now[0]+=.1;panel.update_feedback({'joint':q,'_feedback_monotonic':now[0]});live.refresh();assert canvas.live
    window._on_state_failed('mock network outage');live.refresh();assert not canvas.live and '失败' in live.status.text()
    now[0]+=.1;panel.update_feedback({'joint':q,'_feedback_monotonic':now[0]});live.refresh();assert canvas.live
    if len(sys.argv)>2:
        from cleanbot_hardware.client import load_program
        actual=Path(sys.argv[2]);program,_=load_program(actual);raw=actual.read_bytes()
        w.normal_busy=False;w.import_path(actual)
        assert len(canvas.targets)==28 and actual.read_bytes()==raw and not w.confirm.isChecked()
        now[0]+=.1;panel.update_feedback({'joint':program['expected_start_joint_deg'],'_feedback_monotonic':now[0]});live.refresh()
        print('Existing actual 28-point program -> all planned FK target dots; file unchanged, no controller reads or commands: PASS')
    live.clear_trail();canvas.preset('perspective');canvas.fit_view();live.refresh()
    w.normal_busy=False;w.update_buttons();w.progress.setText('离线模拟反馈验证：未连接真机、未发送实际运动。')
    ticks=[]
    for _ in range(5):
        started=time.perf_counter();canvas.grab();ticks.append(time.perf_counter()-started)
    assert np.median(ticks)<.2,('Viewer paint too slow',ticks)
    app.processEvents();assert window.grab().save(str(ROOT/'live_robot_gui.png'))
    assert len(canvas.last_label_rects)>=2
    assert not any(a.intersects(b) for i,a in enumerate(canvas.last_label_rects) for b in canvas.last_label_rects[i+1:])
    window.client._arm=None;window.client._address='';panel.sync_connection();live.refresh()
    assert not canvas.live and live.cache.status()[0]=='disconnected' and not panel.service.busy
    assert not sdk.calls,'A viewer-only session cannot cause a move or even a stop call'
    window.close();app.processEvents()
    from ui.lifecycle import dispose_closed_window
    dispose_closed_window(app,window)
    print('Native ⑧ viewer: actual feedback/FK/TCP, pose changes without camera reset, busy-time interaction, stale/reconnect/error handling, zero SDK reads/writes: PASS')
    print('Planned TCP/flange targets/order/labels, current/reached progress independent of actual pose, undervoltage diagnosis without clear/retry: PASS')
    print('CAD render triangles=',len(live.model.meshes),'meshes; paint median_ms=',round(float(np.median(ticks))*1000,2))
