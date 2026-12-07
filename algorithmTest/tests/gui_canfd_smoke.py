"""GUI CANFD wiring and no-wheel controls, fake SDK/native worker only."""
import os,sys,json,tempfile,shutil,socket,time,ctypes as C,copy,hashlib
from pathlib import Path
from dataclasses import asdict
from unittest.mock import patch
os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from test_canfd_stream import SDK,Runner,Feedback,Backend
from test_connected_exact import bundle
from cleanbot_hardware import continuous_execution_plan as cp,canfd_stream as cs
from cleanbot_hardware.client import HardwareConfig
from robot.arm_client import ArmClient
from PyQt5 import QtCore,QtGui,QtWidgets
import config
def forbidden(*a,**kw):raise AssertionError('GUI test must not contact a device')
socket.create_connection=forbidden
for method in ('connect','get_state','power_on','power_off','movej','movel','movej_p'):setattr(ArmClient,method,forbidden)
app=QtWidgets.QApplication([])
with tempfile.TemporaryDirectory() as temp:
    root=Path(temp);fixture=root/'fixture';fixture.mkdir();path,seed=bundle(fixture)
    shutil.copytree(fixture/'data',root/'motion_data')
    (root/'motion_data/config.json').write_text(json.dumps(asdict(HardwareConfig(poll_s=.001))))
    original=config.ROOT_DIR;os.environ['CLEANBOT_DIAGNOSTICS_ROOT']=str(root/'logs')
    for name in dir(config):
        value=getattr(config,name)
        if isinstance(value,Path) and value.is_relative_to(original):setattr(config,name,root/value.relative_to(original))
    QtCore.QSettings.setDefaultFormat(QtCore.QSettings.IniFormat)
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat,QtCore.QSettings.UserScope,str(root/'settings'))
    from ui.main_window import MainWindow
    window=MainWindow();window.resize(1800,1200);window.show();window.tabs.setCurrentIndex(6);app.processEvents()
    panel=window.trajectory_panel;w=panel.window;ui=panel.compact
    force=window.force_panel;fw=force.window;empty_dialog=force.content
    assert window.tabs.count()==8 and '力控' in window.tabs.tabText(6) and '⑧' in window.tabs.tabText(7)
    assert not hasattr(ui,'wiping_btn')
    assert not empty_dialog.export_btn.isEnabled()
    assert 'None' not in empty_dialog.source.toPlainText()
    assert '不影响真实六维力采集' in empty_dialog.source.toPlainText()
    assert not empty_dialog.visual.real_panel.plot.rows
    calibration=force.calibration
    calibration.name.setText('brushA');calibration.mass.setValue(.4);calibration.com[2].setValue(180)
    calibration.tcp_fields[2].setValue(373);calibration.save_tool()
    calibration.name.setText('brushB');calibration.mass.setValue(.6);calibration.com[2].setValue(220)
    force.content.axis_profile.setCurrentIndex(force.content.axis_profile.findData('xy_motion_z_force_rotation_spring'))
    calibration.tcp_fields[2].setValue(410);calibration.save_tool()
    calibration.tools.setCurrentIndex(calibration.tools.findText('brushA'));calibration.load_tool()
    assert calibration.mass.value()==.4 and calibration.com[2].value()==180 and calibration.tcp_fields[2].value()==373
    assert force.content.axis_profile.currentData()=='z_force_other_motion'
    assert not calibration.calibration_confirmed.isChecked() and not calibration.profile_path
    calibration.tools.setCurrentIndex(calibration.tools.findText('brushB'));calibration.load_tool()
    assert calibration.mass.value()==.6 and calibration.tcp_fields[2].value()==410
    assert force.content.axis_profile.currentData()=='xy_motion_z_force_rotation_spring'
    force.content.axis_profile.setCurrentIndex(force.content.axis_profile.findData('z_force_other_spring'))
    calibration.name.setText('brushA');calibration.mass.setValue(.4);calibration.tcp_fields[2].setValue(373)
    window.grab().save(str(ROOT/'force_module_calibration.png'))
    force.content.visual.tabs.setCurrentIndex(0);app.processEvents()
    window.grab().save(str(ROOT/'force_module_tab7.png'))
    w.import_path(path);sdk=SDK();sdk.q=seed.copy()
    sdk.rm_create_robot_arm=sdk.rm_delete_robot_arm=forbidden
    window.client._arm=sdk;window.client._address='192.168.200.1:8080'
    window._robot_info={'arm_dof':7,'arm_model':'RXR75II','force_type':'6FB'}
    panel.sync_connection();force.sync_connection();app.processEvents()
    ui.motion_mode.setCurrentIndex(ui.motion_mode.findData('canfd_stream'));app.processEvents()
    assert panel.service.config.execution_mode=='canfd_stream'
    assert not ui.blend_percent.isEnabled() and not ui.lookahead.isEnabled()
    assert '5ms' in ui.motion_note.text() and '不逐样本检查' in ui.lookahead_note.text()
    assert '预计算插值' in ui.time_plan_btn.text()
    assert '不读写缓存' in ui.lookahead_note.text()
    for stage,word in (('planning_continuous_curve','重新计算'),('auditing_continuous_curve','进场检查')):
        w._moving_feedback({'joint':seed,'motion_progress':{'execution_mode':'canfd_stream','stage':stage}})
        assert word in w.progress.text() and '复用' not in w.progress.text() and '不读写' in w.progress.text()
    dialog=force.content
    assert dialog.force.value()==5 and dialog.adaptive.currentData() is True
    assert dialog.axis_profile.currentData()=='z_force_other_spring'
    assert dialog.current_settings().sdk_parameters()['control_mode']==[2,2,4,2,2,2]
    assert not dialog.adaptive.isEnabled()
    force.refresh();assert not dialog.adaptive.isEnabled()
    assert '[2, 2, 4, 2, 2, 2]' in dialog.mode_details.text()
    ui.confirm.setChecked(True)
    dialog.axis_profile.setCurrentIndex(dialog.axis_profile.findData('xy_motion_z_force_rotation_spring'));app.processEvents()
    assert dialog.current_settings().sdk_parameters()['control_mode']==[3,3,4,2,2,2]
    assert not dialog.adaptive.isEnabled()
    assert not ui.confirm.isChecked()
    dialog.axis_profile.setCurrentIndex(dialog.axis_profile.findData('legacy'));app.processEvents()
    assert dialog.adaptive.isEnabled()
    assert dialog.current_settings().sdk_parameters()['control_mode']==[3,3,8,0,0,0]
    dialog.axis_profile.setCurrentIndex(dialog.axis_profile.findData('z_force_other_spring'));app.processEvents()
    assert dialog.phases.count()==2 and dialog.phases.item(0).checkState()==QtCore.Qt.Unchecked
    assert dialog.visual.tabs.count()==3 and not hasattr(dialog.visual,'timer')
    assert '真实六维力' in dialog.visual.tabs.tabText(0)
    scroll=dialog.findChild(QtWidgets.QScrollArea)
    assert scroll.horizontalScrollBar().maximum()==0
    scroll.ensureWidgetVisible(dialog.mode_details,0,20);app.processEvents()
    window.grab().save(str(ROOT/'force_hybrid_tab7.png'))
    real=dialog.visual.real_panel
    assert not real.plot.rows and real.latest is None
    from test_force_commissioning import ReadSDK
    from cleanbot_hardware import force_commissioning as fc
    reads=ReadSDK()
    def ctypes_force():
        ret,data=reads.rm_get_force_data()
        return ret,{k:(C.c_float*6)(*v) for k,v in data.items()}
    sdk.rm_get_force_data=ctypes_force
    sdk.rm_get_current_tool_frame=reads.rm_get_current_tool_frame
    sdk.rm_get_current_work_frame=reads.rm_get_current_work_frame
    original_state=sdk.rm_get_current_arm_state
    def force_state():
        ret,state=original_state();return ret,dict(state,pose=[0.]*6)
    sdk.rm_get_current_arm_state=force_state
    capture=fc.capture
    with patch.object(fc,'capture',side_effect=lambda *a,**kw:capture(*a,**dict(kw,duration_s=2.0))):
        real.start_btn.click();app.processEvents()
        assert fw.normal_busy and not ui.motion_mode.isEnabled()
        deadline=time.monotonic()+5
        while not real.latest and fw.jobs and time.monotonic()<deadline:app.processEvents();time.sleep(.005)
        assert real.latest is not None and real.plot.rows
        assert force.shutdown() is False;app.processEvents()
        while fw.jobs and time.monotonic()<deadline:app.processEvents();time.sleep(.005)
        assert not fw.jobs and not force.service.capturing_force and not real.collecting
    assert real.last_capture and real.last_capture['cancelled']
    assert '阶段1/2未自动验收' in real.quality.text()
    assert '力/关节响应时间差' in real.timing.text()
    with patch.object(fc,'capture',side_effect=lambda *a,**kw:capture(*a,**dict(kw,duration_s=.2))):
        real.start_btn.click();app.processEvents();deadline=time.monotonic()+5
        while fw.jobs and time.monotonic()<deadline:app.processEvents();time.sleep(.005)
    assert not fw.jobs and not real.last_capture['cancelled']
    assert 'test_tool' in real.frames.text()
    assert ui.live_view.cache.q is not None
    real.field.setCurrentIndex(3);app.processEvents()
    assert '当前活动工具' in real.values.text()
    before=real.duration.value();real.duration.setFocus()
    wheel=QtGui.QWheelEvent(QtCore.QPointF(4,4),QtCore.QPointF(4,4),QtCore.QPoint(),QtCore.QPoint(0,120),
        QtCore.Qt.NoButton,QtCore.Qt.NoModifier,QtCore.Qt.NoScrollPhase,False)
    app.sendEvent(real.duration,wheel);assert real.duration.value()==before
    dialog.grab().save(str(ROOT/'real_force_readonly_gui.png'))
    # Three same-named records in different folders must reach the actual
    # offline compensation service without a live connection or file copies.
    from ui.panels.force_record_dialog import ForceRecordDialog
    context=fc.read_context(fw.service.client);sample=fc.read_sample(fw.service.client);record_paths=[]
    for i,q in enumerate(([0]*7,[0,60,0,0,0,0,0],[0,-60,0,0,0,0,0])):
        dest=root/'cross_folder_records'/str(i)/'force_capture.jsonl';dest.parent.mkdir(parents=True)
        header=dict(event='header',schema='cleanbot.real_force_capture.v1',source='sdk_rm_get_force_data',
            pose_label='SYNTHETIC GUI FIXTURE '+str(i),no_contact_confirmed=True,settings=fw.service.settings,
            context=context,model_sha256=hashlib.sha256((root/'motion_data/physical_model.urdf').read_bytes()).hexdigest())
        packets=[header]
        for index in range(40):
            row=copy.deepcopy(sample);t=1+index*.1
            row.update(event='sample',sequence=index+1,request_monotonic_s=t,response_monotonic_s=t+.001,
                state_request_monotonic_s=t+.002,state_response_monotonic_s=t+.003,read_latency_s=.001,force_state_skew_s=.002)
            row['state']['joint']=q.copy();packets.append(row)
        packets.append(dict(event='completed',cancelled=False,frames_unchanged=True))
        dest.write_text('\n'.join(json.dumps(row) for row in packets),encoding='utf-8');record_paths.append(str(dest))
    deadline=time.monotonic()+5;choose=QtCore.QTimer();choose.setInterval(10)
    def choose_records():
        current=real.import_dialog
        if current is None:return
        if time.monotonic()>deadline:current.reject();return
        if current.worker is None and len(current.entries)==3:current.check_all(True);current.accept()
    choose.timeout.connect(choose_records);choose.start()
    with patch.object(ForceRecordDialog,'initial_scan',lambda d:d.start_scan(paths=record_paths)),patch.object(fw.service,'client',None):
        real.verify();choose.stop()
        while fw.jobs and time.monotonic()<deadline:app.processEvents();time.sleep(.005)
    assert not fw.jobs and real.last_capture['observed_validation_passed']
    assert set(real._import_paths)==set(record_paths) and real.import_dialog is None
    assert '多姿态补偿记录验证' in real.quality.text()
    assert not sdk.moves and not sdk.starts and not sdk.uploads
    before_force=dialog.force.value();dialog.force.setFocus()
    force_wheel=QtGui.QWheelEvent(QtCore.QPointF(4,4),QtCore.QPointF(4,4),QtCore.QPoint(),QtCore.QPoint(0,120),
        QtCore.Qt.NoButton,QtCore.Qt.NoModifier,QtCore.Qt.NoScrollPhase,False)
    app.sendEvent(dialog.force,force_wheel);assert dialog.force.value()==before_force
    dialog.phases.item(1).setCheckState(QtCore.Qt.Checked);dialog.export_btn.click();app.processEvents()
    deadline=time.monotonic()+15
    while fw.jobs and time.monotonic()<deadline:app.processEvents();time.sleep(.005)
    assert not fw.jobs
    drafts=list((root/'motion_data/force_wiping_plans').glob('*/force_wiping_draft.json'))
    assert len(drafts)==1 and json.loads(drafts[0].read_text())['hardware_executable'] is False
    assert not sdk.moves and not sdk.starts and not sdk.uploads
    assert '不可执行' in dialog.status.text()
    assert len(dialog.visual.reference_canvas.reference_points)==9
    assert dialog.visual.tabs.currentIndex()==1
    dialog.visual.reference_slider.setValue(8);app.processEvents()
    assert '总序9' in dialog.visual.reference_metrics.text()
    dialog.grab().save(str(ROOT/'force_wiping_gui.png'))
    dialog.force.setValue(6);app.processEvents()
    assert not dialog.visual.reference_slider.isEnabled()
    app.processEvents();dialog.update_visual()
    assert dialog.visual.settings.target_force_n==6
    window.tabs.setCurrentIndex(7);app.processEvents()
    assert ui.canfd_frequency.isEnabled()
    ui.confirm.setChecked(True)
    ui.canfd_frequency.setCurrentIndex(ui.canfd_frequency.findData(50));app.processEvents()
    assert panel.service.config.canfd_frequency_hz==50 and not ui.confirm.isChecked()
    assert '20ms' in ui.motion_note.text() and '低跟随' in ui.motion_note.text()
    before=ui.canfd_frequency.currentIndex();ui.canfd_frequency.setFocus()
    wheel=QtGui.QWheelEvent(QtCore.QPointF(4,4),QtCore.QPointF(4,4),QtCore.QPoint(),QtCore.QPoint(0,120),
        QtCore.Qt.NoButton,QtCore.Qt.NoModifier,QtCore.Qt.NoScrollPhase,False)
    app.sendEvent(ui.canfd_frequency,wheel);assert ui.canfd_frequency.currentIndex()==before
    assert ui.execution_preferences.value('execution/canfd_frequency_hz',type=int)==50
    assert ui.canfd_interpolation.isEnabled() and ui.canfd_interpolation.isChecked()
    ui.confirm.setChecked(True)
    ui.canfd_interpolation.click();app.processEvents()
    assert not w.service.config.canfd_interpolate_points and not ui.confirm.isChecked()
    assert not ui.execution_preferences.value('execution/canfd_interpolate_points',type=bool)
    assert '每20ms一个' in ui.motion_note.text() and '直发条件' in ui.time_plan_btn.text()
    ui.canfd_interpolation.click();app.processEvents()
    assert w.service.config.canfd_interpolate_points
    ui.requested_speed.setValue(30);app.processEvents()
    before=ui.requested_speed.value();ui.requested_speed.setFocus()
    event=QtGui.QWheelEvent(QtCore.QPointF(4,4),QtCore.QPointF(4,4),QtCore.QPoint(),QtCore.QPoint(0,120),
        QtCore.Qt.NoButton,QtCore.Qt.NoModifier,QtCore.Qt.NoScrollPhase,False)
    app.sendEvent(ui.requested_speed,event);assert ui.requested_speed.value()==before
    prepare=cp.prepare;execute=cs.execute
    with patch.object(cp,'prepare',side_effect=lambda *a,**kw:prepare(*a,**kw,entry_backend_factory=Backend)),\
         patch.object(cs,'execute',side_effect=lambda *a,**kw:execute(*a,**kw,runner_factory=Runner,feedback_factory=Feedback)):
        computed=w.service.prepare_time_plan(jerk_deg_s3=6000,continuous=True)
        assert computed['curve_audit']['checked_curve_samples']==0
        assert computed['curve_geometry_checked'] is False
        w.success('连续曲线规划',computed)
        assert '内部曲线未逐样本检查' in w.progress.text() and '检查已通过' not in w.progress.text()
        ui.confirm.setChecked(True);w.execute_btn.click();app.processEvents()
        assert w.normal_busy and not ui.motion_mode.isEnabled() and not ui.canfd_frequency.isEnabled()
        assert not ui.canfd_interpolation.isEnabled()
        deadline=time.monotonic()+15
        while w.jobs and time.monotonic()<deadline:app.processEvents();time.sleep(.005)
        assert not w.jobs
    assert w.service.client.last_connected_summary['completed']
    assert w.service.client.last_connected_summary['frequency_hz']==50
    assert w.service.client.last_connected_summary['follow'] is False
    assert not sdk.moves and not sdk.starts and not sdk.uploads
    assert not ui.confirm.isChecked() and not panel.service.config.allow_motion
    assert ui.live_view.canvas.reached=={('segment_2',2)}
    assert 'canfd_stream' in ui._log.toPlainText()
    window.grab().save(str(ROOT/'canfd_stream_gui.png'))
    window.grab().save(str(ROOT/'force_module_tab8.png'))
    ui.canfd_frequency.setCurrentIndex(ui.canfd_frequency.findData(200));app.processEvents()
    assert '5ms' in ui.motion_note.text() and '高跟随' in ui.motion_note.text()
    # Dedicated force button dispatches its own reviewed profile and selected
    # phase, reusing the same service and feedback widgets, never ordinary CANFD.
    force_controls=ui.force_controls
    force_controls.profile.setText('SYNTHETIC_FORCE_PROFILE.json');force_controls.phase.setCurrentIndex(1)
    ui.confirm.setChecked(True)
    with patch('cleanbot_hardware.force_execution.load_profile_file',return_value={'tool':{'name':'synthetic'}}), \
            patch('cleanbot_hardware.force_execution.execute',return_value={'completed':True,'report_path':'SYNTHETIC_FORCE_REPORT.json'}) as force_execute:
        force_controls.execute.click();app.processEvents();deadline=time.monotonic()+5
        while w.jobs and time.monotonic()<deadline:app.processEvents();time.sleep(.005)
        assert force_execute.call_count==1 and not w.jobs
        args,kwargs=force_execute.call_args
        assert args[0] is panel.service.client and args[2]==panel.service.path and args[3]=='SYNTHETIC_FORCE_PROFILE.json'
        assert args[5]==1 and kwargs['confirmed'] is True
        assert 'SYNTHETIC_FORCE_REPORT' in force_controls.status.text()
        assert not force.content.visual.real_panel.plot.rows and not sdk.moves
    force_controls.transport.setCurrentIndex(force_controls.transport.findData('force_joint_stream'))
    force_controls.frequency.setCurrentIndex(force_controls.frequency.findData(50));app.processEvents()
    assert force_controls.frequency.isEnabled() and '50 Hz' in force_controls.transport_note.text()
    assert '发送关节参考' in force_controls.transport_note.text()
    assert '本次归一目标' in force_controls.parameters.text()
    force_toggle=next(field for field in ui.findChildren(QtWidgets.QCheckBox)
        if field.text().startswith('展开真实力控擦拭'))
    force_toggle.setChecked(True);app.processEvents()
    window.grab().save(str(ROOT/'force_hybrid_tab8.png'))
    before=force_controls.frequency.currentIndex();force_controls.frequency.setFocus()
    event=QtGui.QWheelEvent(QtCore.QPointF(4,4),QtCore.QPointF(4,4),QtCore.QPoint(),QtCore.QPoint(0,120),
        QtCore.Qt.NoButton,QtCore.Qt.NoModifier,QtCore.Qt.NoScrollPhase,False)
    app.sendEvent(force_controls.frequency,event);assert force_controls.frequency.currentIndex()==before
    ui.confirm.setChecked(True)
    with patch('cleanbot_hardware.force_execution.load_profile_file',return_value={'tool':{'name':'synthetic'}}), \
            patch('cleanbot_hardware.force_stream.execute',return_value={'completed':True,'report_path':'SYNTHETIC_FORCE_STREAM.json'}) as stream_execute:
        force_controls.execute.click();app.processEvents();deadline=time.monotonic()+5
        while w.jobs and time.monotonic()<deadline:app.processEvents();time.sleep(.005)
        assert stream_execute.call_count==1 and not w.jobs
        args,kwargs=stream_execute.call_args
        assert kwargs['frequency_hz']==50 and args[4].axis_profile=='z_force_other_motion'
        assert args[6]['contact_min_force_n']==1 and args[6]['contact_max_force_n']==10
        assert force.content.axis_profile.currentData()=='z_force_other_spring'
        assert kwargs['confirmed'] is True and args[5]==1
        assert 'SYNTHETIC_FORCE_STREAM' in force_controls.status.text()
        assert not sdk.moves
    ui.confirm.setChecked(True)
    with patch('cleanbot_hardware.force_execution.load_profile_file',return_value={'tool':{'name':'synthetic'}}), \
            patch.object(w,'submit',return_value=None):
        force_controls.execute.click();app.processEvents()
        assert '任务未派发' in force_controls.status.text() and not w.jobs
    window.client._arm=None;panel.sync_connection();window.close();app.processEvents()
    from ui.lifecycle import dispose_closed_window
    dispose_closed_window(app,window)
print('CANFD GUI: shared handle, 200Hz mode, original targets, final feedback only, native off-main-thread, no wheel editing: PASS')
