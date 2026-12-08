"""No robot/camera I/O: integrated Qt workflow with an in-memory SDK."""
import copy
import json
import os
from pathlib import Path
import sys
import time
import tempfile
import types

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'tools/step6_tests')]
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PyQt5 import QtWidgets
from Robotic_Arm.rm_robot_interface import RoboticArm


def forbidden(*args,**kwargs):raise AssertionError('Unexpected REAL hardware call in offline selftest')


def main():
    # Importing the SDK is permitted; opening ANY real handle is not.
    RoboticArm.rm_create_robot_arm=forbidden
    from cleanbot_hardware.client import RealManClient,load_program
    from test_client import FakeSDK
    from ui.main_window import MainWindow
    app=QtWidgets.QApplication([]);main_window=MainWindow();main_window.show();app.processEvents()
    panel=main_window.trajectory_panel;panel._poll.stop();window=panel.window
    fixture_dir=tempfile.TemporaryDirectory(prefix='step6_fake_')
    panel.service.data_root=Path(fixture_dir.name)
    # Keep the legacy-regression fixture separate from the new sparse fixture.
    assert panel.service.program.get('execution_profile')=='keypoint_movej_stop.v1'
    window.import_path(ROOT/'motion_data/air_run_45.json')
    source,digest=load_program(window.service.path)
    assert main_window.tabs.count()==6 and main_window.tabs.tabText(5)=='⑥ 真机轨迹移动'
    assert panel.service.client is None and not main_window.client.connected
    assert main_window._camera is None and main_window._live_stream is None
    assert window.speed_cap.value()==30 and window.return_speed.value()==1 and window.speed.value()==1
    assert window.speed.maximum()==30 and window.return_speed.maximum()==5
    assert [w.value() for w in window.base_pose]==[0,0,900,0,0,0]
    assert [w.value() for w in window.tcp_pose]==[0,0,373,0,0,0]
    assert {key:w.value() for key,w in window.geometry.items()}==source['tool_geometry_mm']
    # Saving parameters never grants motion. Speeds are independent, bounded
    # by both the operator cap and the unchanged5% source-program cap.
    window.return_speed.setValue(3);window.speed.setValue(2);window.save()
    from cleanbot_hardware.board_service import BoardService
    saved=BoardService(panel.service.config,panel.service.data_root,lambda:'')
    assert saved.settings['return_speed_percent']==3 and saved.settings['program_speed_percent']==2
    assert saved.client is None and saved.config.allow_motion is False
    main_window._robot_pending=1;assert panel.can_acquire();main_window._robot_pending=0
    original_client=main_window.client
    main_window.client=types.SimpleNamespace(connected=True)
    assert panel.can_acquire();main_window.client=original_client
    sdk=FakeSDK();sdk.q=source['expected_start_joint_deg'].copy();sdk.q[0]+=.2
    sdk.rm_get_joint_min_pos=lambda:(0,[-173,-35,-173,-130,-173,-55,-35])
    sdk.rm_get_joint_max_pos=lambda:(0,[173,178,173,15,173,55,109])
    panel.service.client_factory=lambda cfg:RealManClient(cfg,factory=lambda:(sdk,None),probe=lambda:None)
    def planner(path,captured,cancel):
        data=copy.deepcopy(source)
        data.update(movement_kind='move_to_reviewed_start',source_program_sha256=digest,
            expected_start_joint_deg=captured,max_speed_percent=panel.service.settings['return_speed_percent'],
            phases=[{'name':'move_to_reviewed_start','waypoints_deg':[captured,source['expected_start_joint_deg']]}],
            start_return_audit={'passed':True,'physical_motion_sent':False,'self_collision_checks':True,
                'floor_checks':True,'source_program_sha256':digest,'audit_step_deg':.15,
                'minimum_joint_margin_deg':10.,'minimum_tool_ground_clearance_mm':200.})
        target=Path(fixture_dir.name)/'return.json';target.write_text(json.dumps(data),encoding='utf-8');return target
    panel.service.start_planner=planner
    def wait():
        deadline=time.monotonic()+5
        while window.jobs and time.monotonic()<deadline:app.processEvents();time.sleep(.005)
        app.processEvents();assert not window.jobs;main_window._sync_trajectory_ownership()
    window.connect_btn.click();wait()
    assert panel.owns_controller and not main_window.connection_panel.isEnabled()
    pending=main_window._robot_pending;main_window._submit('power_on',forbidden)
    main_window._on_action('arm.home','TEST_HOME',{})
    assert main_window._robot_pending==pending
    main_window._on_emergency();wait();assert 'stop' in sdk.calls
    window.station_confirm.setChecked(True);window.air_confirm.setChecked(True)
    # An unapproved30% full-program request does not prevent independently
    # checking/performing the separate3% return in this FAKE SDK fixture.
    window.speed.setValue(30)
    window.plan_start_btn.click();wait();assert panel.service.start_return is not None
    assert not window.check_btn.isEnabled()
    window.precheck();assert panel.service.start_return is not None
    window.identity_confirm.setChecked(True);window.confirm.setChecked(True);app.processEvents()
    assert window.move_start_btn.isEnabled() and not window.execute_btn.isEnabled()
    main_window.tabs.setCurrentIndex(5);app.processEvents()
    page=main_window.tabs.widget(5)
    if isinstance(page,QtWidgets.QScrollArea):
        page.ensureWidgetVisible(window.speed_cap,20,100);app.processEvents()
        assert page.horizontalScrollBar().maximum()==0,'⑥ horizontally clipped'
    main_window.grab().save(str(ROOT/'step6_panel.png'))
    window.move_start_btn.click();wait()
    calls=[item for item in sdk.calls if isinstance(item,tuple)]
    assert len(calls)==2 and all(item[2]==(3,0,0,0) for item in calls)
    assert window.speed.value()==30 and panel.service.settings['return_speed_percent']==3
    assert sdk.q==source['expected_start_joint_deg'] and not window.execute_btn.isEnabled()
    assert 'J1=14.133' in window.joint_label.text()
    window.disconnect_btn.click();wait()
    assert not panel.owns_controller and main_window.connection_panel.isEnabled()
    window.base_pose[2].setValue(850)
    assert not window.plan_start_btn.isEnabled() and '不一致' in window.geometry_note.text()
    try:panel.service._geometry_matches()
    except Exception:pass
    else:raise AssertionError('Changed Base accepted without a new model review')
    window.base_pose[2].setValue(900);window.geometry['head_diameter'].setValue(60)
    assert '重新审核' in window.geometry_note.text()
    window.geometry['head_diameter'].setValue(50);panel.service._geometry_matches()
    # The30% target can be saved/reloaded, but not laundered into permission
    # to execute the unchanged5% file, nor silently clamped to execute at5%.
    window.speed.setValue(30);window.save()
    assert panel.service.settings['program_speed_percent']==30
    assert not window.check_btn.isEnabled() and not window.execute_btn.isEnabled()
    assert '未放行' in window.limit_note.text()
    window.import_path(panel.service.path)
    assert window.speed.value()==30 and not window.execute_btn.isEnabled()
    saved=BoardService(panel.service.config,panel.service.data_root,lambda:'')
    assert saved.settings['program_speed_percent']==30 and not saved.config.allow_motion
    main_window.tabs.setCurrentIndex(5);app.processEvents()
    if isinstance(page,QtWidgets.QScrollArea):page.ensureWidgetVisible(window.speed,20,100);app.processEvents()
    main_window.grab().save(str(ROOT/'step6_speed30_pending.png'))
    # A user cap decrease clamps both speeds and invalidates the previous plan.
    window.speed_cap.setValue(1)
    assert window.return_speed.value()==1 and window.speed.value()==1
    assert panel.service.start_return is None and not window.confirm.isChecked()
    main_window.close();app.processEvents();fixture_dir.cleanup()
    result={'six_tabs':True,'startup_connected':False,'real_controller_commands':False,
        'camera_opened':False,'exclusive_connection_guard':True,'global_stop_routes_to_step6':True,
        'start_return_fake_moves':len(calls),'tested_custom_return_speed_percent':3,'full45_auto_started':False,
        'requested_speed30_pending_review':True,'original_file_cap5_unchanged':True,
        'settings_saved_reloaded':True,'changed_geometry_blocks_motion':True,
        'live_joint_label_updates':True,'precheck_does_not_invalidate_return_plan':True}
    (ROOT/'step6_selftest.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
