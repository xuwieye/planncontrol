"""Actual six-tab GUI flow, fake motor adapter only; physical handles forbidden."""
from dataclasses import replace
import copy
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tools/step6_tests')]
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PyQt5 import QtCore,QtWidgets
from Robotic_Arm.rm_robot_interface import RoboticArm


def forbidden(*_args,**_kwargs):raise AssertionError('Real physical handles forbidden')


def main():
    RoboticArm.rm_create_robot_arm=forbidden
    import config
    from ui.main_window import MainWindow
    from cleanbot_hardware import board_settings
    from cleanbot_hardware.client import RealManClient
    from test_keypoints import KeypointFake
    app=QtWidgets.QApplication([])
    with tempfile.TemporaryDirectory() as temp:
        directory=Path(temp);data=directory/'motion_data'
        shutil.copytree(ROOT/'motion_data',data,ignore=shutil.ignore_patterns('runs','generated','operator_settings.json','*selftest*'))
        settings=copy.deepcopy(board_settings.DEFAULTS)
        settings.update(measured_base_xyyaw_mm_deg=[-625,300,-90],base_installation_pose_mm_deg=[0,0,900,0,0,-90])
        board_settings.save(data/'operator_settings.json',settings)
        QtCore.QSettings.setDefaultFormat(QtCore.QSettings.IniFormat)
        QtCore.QSettings.setPath(QtCore.QSettings.IniFormat,QtCore.QSettings.UserScope,str(directory/'preferences'))
        config.ROOT_DIR=directory
        main_window=MainWindow();page=main_window.trajectory_panel;page._poll.stop();gui=page.window
        assert page.service.path.name=='air_run_45_yaw_minus90.json'
        page.service._geometry_matches()
        assert gui.pose_table.rowCount()==45 and '实际IK' in gui.pose_note.text()
        assert not page.service.config.allow_motion and page.service.client is None
        def wait(timeout=30):
            deadline=time.monotonic()+timeout
            while gui.jobs and time.monotonic()<deadline:app.processEvents();time.sleep(.002)
            app.processEvents();assert not gui.jobs
        gui.regenerate_btn.click();wait()
        assert page.service.path.name=='air_run_45_yaw_minus90.json'
        assert '已更新并导入' in gui.progress.text()
        assert list(data.glob('generated/*/configured_flange_poses.csv'))
        assert page.service.client is None
        fake=KeypointFake();fake.q=page.service.program['expected_start_joint_deg'].copy()
        page.service.config=replace(page.service.config,poll_s=.0001,point_timeout_s=.05)
        page.service.client_factory=lambda cfg:RealManClient(cfg,factory=lambda:(fake,None),probe=lambda:None)
        gui.connect_btn.click();wait()
        gui.station_confirm.setChecked(True);gui.air_confirm.setChecked(True)
        gui.check_btn.click();wait();assert page.service.prechecked
        gui.identity_confirm.setChecked(True);gui.confirm.setChecked(True)
        assert gui.execute_btn.isEnabled();gui.execute_btn.click();wait()
        calls=[item for item in fake.calls if isinstance(item,tuple)]
        assert len(calls)==46 and all(item[2]==(1,0,0,0) for item in calls)
        gui.operator_btn.click();assert page.service.path.name=='air_run_45_yaw_minus90_operator20.json'
        assert not gui.operator_opt_in.isChecked()
        old=page.service.configured_preview()['targets'][0]['tcp_base_m']
        gui.base[0].setValue(-615)
        new=page.service.configured_preview()['targets'][0]['tcp_base_m']
        assert abs(new[0]-old[0])<1e-12 and abs(new[1]-old[1]+.01)<1e-12
        assert '补偿目标法兰' in gui.pose_note.text()
        assert not gui.check_btn.isEnabled() and not gui.execute_btn.isEnabled()
        assert page.service.configured_program() is None
        # Exercise a genuinely NEW configuration, not the cached reviewed file.
        gui.regenerate_btn.click();wait(180)
        results=list(data.glob('generated/*/result.json'))
        assert len(results)==2,gui.log.toPlainText()
        result=json.loads(max(results,key=lambda path:path.stat().st_mtime_ns).read_text(encoding='utf-8'))
        assert result['matched_reviewed_program'] is None
        assert result['ik_points']==45 and result['hardware_authorized'] is False
        assert result['fcl_checked'] is False
        assert len([item for item in fake.calls if isinstance(item,tuple)])==46
        # Return to the reviewed configuration, but do not execute a second time.
        gui.base[0].setValue(-625);gui.keypoints_btn.click()
        main_window.show();main_window.tabs.setCurrentIndex(5);app.processEvents()
        main_window.tabs.widget(5).ensureWidgetVisible(gui.pose_table,20,30);app.processEvents()
        main_window.grab().save(str(ROOT/'configured_gui.png'))
        assert main_window.tabs.widget(5).horizontalScrollBar().maximum()==0
        gui.disconnect_btn.click();wait();main_window.close();app.processEvents()
    result={'passed':True,'real_connections':False,'physical_motion_sent':False,
        'startup_selected_yaw_minus90_program':True,'matching_review_loaded_by_update_button':True,
        'fake_movej_commands':46,'edited_configuration_updates_poses_without_accumulation':True,
        'new_unreviewed_configuration_solved_points':45,'unreviewed_candidate_blocked':True}
    (ROOT/'configured_gui_selftest.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
