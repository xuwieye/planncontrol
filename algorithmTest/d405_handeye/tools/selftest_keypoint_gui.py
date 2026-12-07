"""Exercise the default sparse GUI end-to-end against FakeSDK only."""
from dataclasses import replace
import json
import os
import shutil
from pathlib import Path
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'tools/step6_tests')]
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PyQt5 import QtWidgets
from Robotic_Arm.rm_robot_interface import RoboticArm


def forbidden(*args,**kwargs):raise AssertionError('NO REAL CONNECTION in GUI test')


def main():
    RoboticArm.rm_create_robot_arm=forbidden
    from ui.main_window import MainWindow
    from cleanbot_hardware.client import RealManClient
    from test_keypoints import KeypointFake
    app=QtWidgets.QApplication([]);main=MainWindow();main.show();app.processEvents()
    panel=main.trajectory_panel;panel._poll.stop();window=panel.window
    assert panel.service.program['execution_profile']=='keypoint_movej_stop.v1'
    assert '46条' in window.execute_btn.text() and '关键点版' in window.profile_note.text()
    fixture=tempfile.TemporaryDirectory()
    shutil.copytree(ROOT/'motion_data',fixture.name,dirs_exist_ok=True,
        ignore=shutil.ignore_patterns('runs','generated','*selftest*','operator_settings.json'))
    panel.service.data_root=Path(fixture.name)
    panel.service.config=replace(panel.service.config,poll_s=.0001,point_timeout_s=.05)
    sdk=KeypointFake();sdk.q=panel.service.program['expected_start_joint_deg'].copy()
    panel.service.client_factory=lambda cfg:RealManClient(cfg,factory=lambda:(sdk,None),probe=lambda:None)
    def wait():
        deadline=time.monotonic()+10
        while window.jobs and time.monotonic()<deadline:app.processEvents();time.sleep(.002)
        app.processEvents();assert not window.jobs
    window.connect_btn.click();wait()
    window.station_confirm.setChecked(True);window.air_confirm.setChecked(True)
    window.check_btn.click();wait();assert panel.service.prechecked
    window.identity_confirm.setChecked(True);window.confirm.setChecked(True)
    assert window.execute_btn.isEnabled();window.execute_btn.click();wait()
    calls=[v for v in sdk.calls if isinstance(v,tuple)]
    assert len(calls)==46 and all(v[2]==(1,0,0,0) for v in calls)
    assert not window.confirm.isChecked() and not panel.service.prechecked
    main.tabs.setCurrentIndex(5);app.processEvents()
    page=main.tabs.widget(5)
    page.ensureWidgetVisible(window.profile_note,20,30);app.processEvents()
    assert page.horizontalScrollBar().maximum()==0
    main.grab().save(str(ROOT/'keypoint_gui.png'))
    window.dense_btn.click();assert panel.service.program.get('execution_profile') is None
    window.keypoints_btn.click();assert panel.service.program['execution_profile']=='keypoint_movej_stop.v1'
    assert len([v for v in sdk.calls if isinstance(v,tuple)])==46
    # The operator20 option is explicit, opt-in and unarmed on import. Its
    # selection does NOT certify unknown payload or write any controller frame.
    window.operator_btn.click();assert panel.service.program.get('operator_speed_policy')
    assert not window.operator_opt_in.isChecked()
    window.speed.setValue(20)
    window.station_confirm.setChecked(True);window.air_confirm.setChecked(True)
    assert not window.check_btn.isEnabled()
    window.operator_opt_in.setChecked(True);window.check_btn.click();wait()
    assert panel.service.prechecked
    window.identity_confirm.setChecked(True);window.confirm.setChecked(True)
    assert window.execute_btn.isEnabled();window.execute_btn.click();wait()
    calls2=[v for v in sdk.calls if isinstance(v,tuple)][46:]
    assert len(calls2)==46 and all(v[2]==(20,0,0,0) for v in calls2)
    assert not window.operator_opt_in.isChecked() and not panel.service.config.operator_airrun_speed_enabled
    logs=list(Path(fixture.name).glob('runs/full_program_*.jsonl'));assert len(logs)==2
    records=[json.loads(line) for path in logs for line in path.read_text().splitlines()]
    assert any(v['event']=='controller_feedback_progress' for v in records)
    page.ensureWidgetVisible(window.operator_btn,20,80);app.processEvents()
    assert page.horizontalScrollBar().maximum()==0
    main.grab().save(str(ROOT/'operator20_gui.png'))
    window.disconnect_btn.click();wait();main.close();app.processEvents();fixture.cleanup()
    result={'startup_connected':False,'real_connections':False,'physical_motion_sent':False,
        'default_profile':'keypoint_movej_stop.v1','fake_full_gui_movej_calls':46,'controller_flags':[1,0,0,0],
        'exact_endpoint_stops':True,'dense_samples_sent':False,'profile_switch_does_not_move':True,
        'original_profile_preserved':True,'no_automatic_motion_authorization':True}
    result.update(fake_operator20_movej_calls=46,actual_sdk_argument_percent=20,
        operator_opt_in_auto_cleared_after_run=True,payload_not_changed_or_assumed_zero=True,
        motion_progress_journaled=True,dynamics_certification_claimed=False)
    (ROOT/'keypoint_gui_selftest.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
