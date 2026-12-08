"""⑥ IK UI lifecycle with a synthetic backend; network and physical control forbidden."""
import copy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch
os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from PyQt5 import QtCore,QtGui,QtWidgets
import numpy as np
import config
from calib import ik_constraints as bounds
from calib import trajectory_document as td
from cleanbot_hardware.client import HardwareConfig
from test_workflow import generated
from test_ik_constraints import Backend
from robot.arm_client import ArmClient
def forbidden(*_a,**_kw):raise AssertionError('IK editor must never connect/power/move')
for name in ('connect','power_on','power_off','movej','movel','movej_p'):setattr(ArmClient,name,forbidden)
app=QtWidgets.QApplication([])
if sys.platform=='win32':QtGui.QFontDatabase.addApplicationFont('C:/Windows/Fonts/msyh.ttc')
app.setFont(QtGui.QFont('Microsoft YaHei' if sys.platform=='win32' else 'Sans Serif',9))

def wait_idle(panel):
    deadline=time.monotonic()+8
    while panel.worker is not None and time.monotonic()<deadline:app.processEvents();time.sleep(.01)
    assert panel.worker is None,'worker cleanup timed out'

with tempfile.TemporaryDirectory() as temp:
    root=Path(temp);original=config.ROOT_DIR
    os.environ['CLEANBOT_DIAGNOSTICS_ROOT']=str(root/'logs')
    for name in dir(config):
        value=getattr(config,name)
        if isinstance(value,Path) and value.is_relative_to(original):setattr(config,name,root/value.relative_to(original))
    (root/'motion_data').mkdir();(root/'motion_data/config.json').write_text(json.dumps(asdict(HardwareConfig())))
    QtCore.QSettings.setDefaultFormat(QtCore.QSettings.IniFormat)
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat,QtCore.QSettings.UserScope,str(root/'settings'))
    from ui.main_window import MainWindow
    window=MainWindow();window.resize(1800,1100);window.show();app.processEvents()
    author=window.authoring_panel;ik=author.ik_panel
    result,_=generated();window._reference_registration={'T_base_from_reference':np.eye(4)}
    window._reference_data={'reference':{'xyz':np.array([[0,0,0],[1,0,0],[0,1,0]])}}
    author.set_generated(result);author.reference.edit_output.setText(str(root/'export'))
    window.tabs.setCurrentIndex(5);author.ik_toggle.setChecked(True);author.editor.table.selectRow(0);app.processEvents()
    assert ik.isVisible() and author.editor.selected==0
    # Three-digit relative angles accept keyboard input, apply, and reload without clamping.
    for pair in ik.limit_fields[3:]:
        for field in pair:assert field.minimum()==-180 and field.maximum()==180
    for field,value in zip(ik.limit_fields[5],[-150.125,180.]):
        field.lineEdit().setText(str(value));field.interpretText();assert field.value()==value
    ik.scope.setCurrentIndex(ik.scope.findData('selected'));ik.apply_limits()
    ik.sync_document();assert [f.value() for f in ik.limit_fields[5]]==[-150.125,180.]
    for field in ik.limit_fields[5]:field.setValue(0)
    ik.apply_limits()
    ik.limit_fields[0][1].setValue(1)
    assert ik._limit_dirty
    ik.scope.setCurrentIndex(ik.scope.findData('all'));ik.apply_limits()
    assert not ik._limit_dirty
    spec=author.editor.doc.metadata['ik_constraints'];assert len(spec['points'])==3
    assert all(v['xyz_max_mm'][0]==1 for v in spec['points'].values())
    # Manual and cached seeds are distinct; copying is cached-only and does not connect.
    for i,w in enumerate(ik.seed_fields):w.setValue(i+1)
    assert ik._seed_source=='manual_joint_reference'
    window._state={'joint':[3,4,5,6,7,8,9]};ik.copy_seed()
    assert [w.value() for w in ik.seed_fields]==[3,4,5,6,7,8,9]
    assert 'cached' in ik._seed_source
    before=ik.limit_fields[0][1].value();field=ik.limit_fields[0][1];field.setFocus()
    event=QtGui.QWheelEvent(QtCore.QPointF(5,5),QtCore.QPointF(5,5),QtCore.QPoint(),QtCore.QPoint(0,120),
        QtCore.Qt.NoButton,QtCore.Qt.NoModifier,QtCore.Qt.NoScrollPhase,False)
    app.sendEvent(field,event);assert field.value()==before
    nominal=author.editor.doc.segments[0].xyz.copy()
    def fake_audit(path,data_root,settings,seed,output,progress=None,cancel=None,options=None):
        time.sleep(.08)
        doc=td.load_geometry_document(path);payload=td.flange_payload(doc);spec,_=bounds.spec_for(doc)
        report=bounds.solve_points(payload,seed,Backend(accept=lambda t:t[0,3]>.1005),spec,
            multiple_seeds=False,budget=options['budget'],progress=progress,cancel=cancel)
        report.update(seed_source=options['seed_source'],next='SYNTHETIC UI TEST; not hardware',
            controller_connected=False,execution_ready=False,source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
        from calib.geometry_ik_audit import audit_scope
        report['check_scope']=audit_scope(options)
        report['timing']['audit_wall_seconds']=1.25
        if options.get('point_cloud_mode')=='manual':
            report['point_cloud_review']={'status':'pending'}
        if options.get('point_cloud_mode')=='disabled':
            report['point_cloud_review']={'status':'disabled'}
        Path(output).write_text(json.dumps(report),encoding='utf-8');return report
    with patch('calib.geometry_ik_audit.audit_geometry',side_effect=fake_audit):
        ik.start();assert ik.worker is not None
        assert '计算中' in ik.ik_elapsed.text() and ik._ik_timer.isActive()
        assert window.trajectory_panel.window.normal_busy
        assert not window.connection_panel.isEnabled() and not author.open_btn.isEnabled()
        wait_idle(ik)
    assert ik.result['ik_points']==3 and ik.result['geometric_checks_passed']
    assert '1.25 秒' in ik.ik_elapsed.text() and not ik._ik_timer.isActive()
    assert ik.result['check_scope']['ground_checked'] is False and '解空间' in ik.status.text()
    assert not window.trajectory_panel.window.normal_busy and window.connection_panel.isEnabled()
    np.testing.assert_allclose(author.editor.doc.segments[0].xyz,nominal)
    assert ik.apply_result_btn.isEnabled()
    ik.select_result(0,0);assert author.editor.selected==0
    ik.apply_result()
    assert abs(author.editor.doc.segments[0].xyz[0,0]-nominal[0,0]-.001)<1e-9
    assert author.editor.doc.metadata['ik_constraints']['points']=={},'edited nominal resets old per-point bounds'
    assert not ik.apply_result_btn.isEnabled()
    saved=author.save_geometry();payload=json.loads(saved.read_text(encoding='utf-8'))
    assert payload['execution_ready'] is False and 'ik_constraints' in payload and 'ik_seed_settings' in payload
    # Returning from ⑦ only opens the editor/IK panel. It never silently starts computation.
    window.trajectory_panel.receive_geometry(saved);window.tabs.setCurrentIndex(6)
    window.trajectory_panel.compact.prepare()
    assert window.tabs.currentIndex()==5 and author.ik_toggle.isChecked() and ik.worker is None
    # A changed seed invalidates old results; invalid bounds cannot be applied.
    ik.seed_fields[0].setValue(10);assert ik._result_signature is None
    ik.limit_fields[0][0].setValue(2);ik.limit_fields[0][1].setValue(1);ik.apply_limits()
    assert '下界不能大于' in ik.status.text()
    ik.limit_fields[0][0].setValue(0);ik.limit_fields[0][1].setValue(0);ik.apply_limits()
    def wait_cancel(path,data_root,settings,seed,output,progress=None,cancel=None,options=None):
        deadline=time.monotonic()+5
        while not cancel() and time.monotonic()<deadline:time.sleep(.01)
        if cancel():raise ValueError('synthetic calculation cancelled, no motion')
        raise AssertionError('stop did not cancel')
    with patch('calib.geometry_ik_audit.audit_geometry',side_effect=wait_cancel):
        ik.start();assert ik.worker is not None
        window.trajectory_panel.request_stop();wait_idle(ik)
    assert 'cancelled' in ik.status.text() and not window.client.connected
    assert '最近一次逆解用时' in ik.ik_elapsed.text() and not ik._ik_timer.isActive()
    # Manual mode keeps one frozen IK result, with a separate cancellable scan.
    author.editor.doc.metadata['geometry_template']['reference_cloud']=str(root/'reference.xyz')
    ik.cloud_mode.setCurrentIndex(ik.cloud_mode.findData('manual'))
    with patch('calib.geometry_ik_audit.audit_geometry',side_effect=fake_audit):
        ik.start();wait_idle(ik)
    assert ik.cloud_check_btn.isEnabled() and not ik.apply_result_btn.isEnabled()
    assert '待手动检查' in ik.status.text()
    frozen=ik.report_path
    solve_elapsed=ik.ik_elapsed.text()
    def fake_review(path,data_root,output,progress=None,cancel=None):
        assert path==frozen and output!=path
        result=json.loads(path.read_text(encoding='utf-8'))
        result['point_cloud_check']={'points':100,'checked_states':20}
        result['point_cloud_review']={'status':'passed'}
        Path(output).write_text(json.dumps(result),encoding='utf-8')
        return result
    with patch('calib.manual_cloud_review.review',side_effect=fake_review):
        ik.cloud_check_btn.click()
        assert ik.worker is not None and not ik.cloud_check_btn.isEnabled()
        wait_idle(ik)
    assert ik.apply_result_btn.isEnabled() and '手动点云复核通过' in ik.status.text()
    assert ik.report_path!=frozen
    assert ik.ik_elapsed.text()==solve_elapsed and not ik._ik_timer.isActive()
    ik.seed_fields[0].setValue(11)
    assert not ik.cloud_check_btn.isEnabled()
    ik.cloud_mode.setCurrentIndex(ik.cloud_mode.findData('disabled'))
    assert not ik.apply_result_btn.isEnabled()
    with patch('calib.geometry_ik_audit.audit_geometry',side_effect=fake_audit):
        ik.start();wait_idle(ik)
    assert ik.apply_result_btn.isEnabled() and not ik.cloud_check_btn.isEnabled()
    assert '配准点云避碰已关闭' in ik.status.text()
    ik._save_defaults()
    assert ik.preferences.defaults()['point_cloud_mode']=='disabled'
    # Failure handling keeps the actual preceding row and the operator's chosen limit.
    existing_spec=ik._spec()
    exact_point=copy.deepcopy(existing_spec['points'].get('0:0',existing_spec['default']))
    exact_point['rpy_max_deg'][2]=12.34567
    existing_spec['points']['0:0']=exact_point
    ik._commit_constraints(existing_spec)
    attempts=[];attempt_specs=[];attempt_prior_rows=[]
    def fake_continuous(path,data_root,settings,seed,output,progress=None,cancel=None,options=None,*,reuse_rows=None):
        from cleanbot_hardware.editor_program import CONTINUOUS_IK_MODE
        assert options['solve_mode']==CONTINUOUS_IK_MODE
        attempts.append(dict(options))
        attempt_specs.append(json.loads(Path(path).read_bytes())['ik_constraints'])
        attempt_prior_rows.append(reuse_rows)
        report=fake_audit(path,data_root,settings,seed,output,progress,cancel,options)
        limit=options['max_segment_step_deg']
        retry=options.get('retry_target')
        rows=report['rows']
        rows[0].update(point_checked=False,edge_checked=False,reason='SYNTHETIC endpoint')
        rows[1].update(edge_checked=False,reason='上一点未通过，不能跨过该点确认相邻连线',
            check_detail=dict(kind='missing_predecessor',segment=0,index=0))
        point_limit=attempt_specs[-1].get('max_segment_step_deg_by_point',{}).get('0:2',limit)
        if point_limit<20.67:
            rows[2].update(edge_checked=False,reason='段内相邻关节 J4 步差 20.67° 超过 15°',
                check_detail=dict(kind='continuity_joint_step',joint=4,step_deg=20.67,maximum_deg=point_limit))
        report.update(geometric_checks_passed=False,solver_evaluations=3,
            timing={'audit_wall_seconds':2.5 if reuse_rows is None else 3.5},
            failures=[row for row in rows if not row['edge_checked']],
            continuous_validation=dict(passed=False,max_segment_step_deg=limit))
        if retry is not None:report['secondary_retry']={'target':dict(segment=retry[0],index=retry[1])}
        if reuse_rows is not None:report['secondary_retry'].update(reused_points=1,resolved_points=2)
        Path(output).write_text(json.dumps(report),encoding='utf-8')
        return report
    assert ik.max_segment_step.value()==15.
    with patch('calib.geometry_ik_audit.audit_geometry',side_effect=fake_continuous):
        from cleanbot_hardware.editor_program import CONTINUOUS_IK_MODE
        ik.start(solve_mode=CONTINUOUS_IK_MODE);wait_idle(ik)
        assert '2.50 秒' in ik.ik_elapsed.text()
        first_report=ik.report_path
        ik.results.selectRow(2);app.processEvents()
        assert 'J4 步差 20.67°' in ik.failure_hint.text() and '15°' in ik.failure_hint.text()
        assert author.editor.selected==2 and ik.retry_btn.isEnabled()
        assert ik.retry_step_btn.isEnabled()
        prior_rows=ik.result['rows']
        with patch.object(QtWidgets.QInputDialog,'getDouble',return_value=(22.5,True)) as step_dialog:
            ik.retry_step_btn.click();wait_idle(ik)
        assert '第2点 → 第3点' in step_dialog.call_args.args[2]
        assert attempt_specs[-1]['max_segment_step_deg_by_point']=={'0:2':22.5}
        assert attempt_prior_rows[-1] is prior_rows and attempts[-1]['retry_target']==(0,2)
        assert ik.max_segment_step.value()==15. and ik.result['rows'][2]['edge_checked']
        ik.results.selectRow(2);app.processEvents()
        assert ik.retry_step_btn.isEnabled() and '22.5°' in ik.failure_hint.text()
        with patch.object(QtWidgets.QInputDialog,'getDouble',return_value=(0.,True)):
            ik.retry_step_btn.click();wait_idle(ik)
        assert 'max_segment_step_deg_by_point' not in attempt_specs[-1] and not ik.result['rows'][2]['edge_checked']
        ik.results.selectRow(2);app.processEvents()
        ik.max_segment_step.setValue(21.25)
        assert ik._result_signature is None and ik.retry_btn.isEnabled()
        assert not ik.apply_result_btn.isEnabled()
        ik.results.selectRow(1);app.processEvents()
        assert '第1段第1点' in ik.failure_hint.text() and ik.locate_predecessor_btn.isEnabled()
        ik.locate_predecessor_btn.click();app.processEvents()
        assert author.editor.selected==0 and ik.results.currentIndex().row()==0
        ik.results.selectRow(1);app.processEvents()
        ik.retry_btn.click();wait_idle(ik)
        assert attempts[-1]['retry_target']==(0,0) and attempts[-1]['max_segment_step_deg']==21.25
        assert ik.report_path!=first_report and first_report.is_file() and ik.report_path.is_file()
        assert '已二次重解第1段第1点' in ik.status.text() and not ik.apply_result_btn.isEnabled()
        ik.results.selectRow(1);app.processEvents()
        assert ik.retry_limits_btn.isEnabled()
        ik._input_save_timer.stop();ik._save_defaults()
        preset=ik.preferences.defaults()
        old_spec=copy.deepcopy(author.editor.doc.metadata['ik_constraints'])
        assert ik.scope.currentData()=='all'
        modal_checks=[]
        def edit_failure_dialog(apply):
            dialog=app.activeModalWidget()
            fields=dialog.findChildren(QtWidgets.QDoubleSpinBox)
            buttons=dialog.findChild(QtWidgets.QDialogButtonBox)
            submit=next(button for button in buttons.buttons() if button.text()=='应用并重解')
            lo,hi=fields[6:8]
            modal_checks.append(dialog.windowTitle()=='第1段第1点容差' and
                lo.value()==old_spec['points'].get('0:0',old_spec['default'])['rpy_min_deg'][0])
            lo.setValue(10.);hi.setValue(0.);submit.click()
            modal_checks.append(dialog.isVisible() and any('下界不能大于' in label.text()
                for label in dialog.findChildren(QtWidgets.QLabel)))
            if apply:
                lo.setValue(-2.);hi.setValue(12.345);submit.click()
            else:buttons.button(QtWidgets.QDialogButtonBox.Cancel).click()
        count=len(attempts)
        QtCore.QTimer.singleShot(0,lambda:edit_failure_dialog(False))
        ik.retry_limits_btn.click()
        assert len(attempts)==count and author.editor.doc.metadata['ik_constraints']==old_spec
        QtCore.QTimer.singleShot(0,lambda:edit_failure_dialog(True))
        ik.retry_limits_btn.click();wait_idle(ik)
        assert all(modal_checks) and len(attempts)==count+1 and attempts[-1]['retry_target']==(0,0)
        expected=copy.deepcopy(old_spec)
        edited=copy.deepcopy(expected['points'].get('0:0',expected['default']))
        edited['rpy_min_deg'][0]=-2.;edited['rpy_max_deg'][0]=12.345
        expected['points']['0:0']=edited
        assert attempt_specs[-1]==expected and author.editor.doc.metadata['ik_constraints']==expected
        assert ik.preferences.defaults()==preset and ik.scope.currentData()=='all'
        assert ik.preferences.constraints(ik._persistence_key,ik._baseline_spec_digest,[3])==expected
        assert author.editor.selected==0 and not ik.apply_result_btn.isEnabled()
        ik.results.selectRow(1);app.processEvents()
        assert ik.retry_btn.isEnabled() and ik.retry_limits_btn.isEnabled()
        # Preserve explicit per-edge settings across an identified pose-only edit.
        expected['max_segment_step_deg_by_point']={'0:2':22.5}
        ik._commit_constraints(copy.deepcopy(expected))
        prior_rows=ik.result['rows']
        editor=author.editor
        ik.drag_failure_position_btn.click()
        assert editor.selected==0 and editor.mode.currentData()=='translate' and not ik.local_pose_retry_btn.isEnabled()
        shown=editor._display_segment()
        original_point=shown.xyz[0].copy()
        original_baseline=ik._baseline_spec_digest
        editor.view.point_moved.emit(0,0,shown.xyz[0]+[.002,0.,0.])
        assert ik._result_signature is None and ik.local_pose_retry_btn.isEnabled() and not ik.apply_result_btn.isEnabled()
        assert editor.doc.metadata['ik_constraints']['points']==expected['points']
        assert editor.doc.metadata['ik_constraints']['max_segment_step_deg_by_point']=={'0:2':22.5}
        editor.view.point_moved.emit(0,0,original_point)
        assert not ik.local_pose_retry_btn.isEnabled() and ik._baseline_spec_digest==original_baseline
        editor.view.point_moved.emit(0,0,original_point+[.002,0.,0.])
        assert ik.local_pose_retry_btn.isEnabled()
        ik.drag_failure_orientation_btn.click()
        assert editor.selected==0 and editor.mode.currentData()=='rotate'
        from scipy.spatial.transform import Rotation
        shown=editor._display_segment()
        q=(Rotation.from_quat(shown.quat[0])*Rotation.from_euler('x',5,degrees=True)).as_quat()
        editor.view.point_rotated.emit(0,0,q)
        assert ik.local_pose_retry_btn.isEnabled()
        assert editor.doc.metadata['ik_constraints']['points']==expected['points']
        ik.local_pose_retry_btn.click();wait_idle(ik)
        assert '3.50 秒' in ik.ik_elapsed.text()
        assert attempts[-1]['retry_target']==(0,0) and attempt_prior_rows[-1] is prior_rows
        assert '复核复用 1 点' in ik.status.text() and '已局部重逆解' in ik.status.text()
        assert attempt_specs[-1]['points']==expected['points']
        assert attempt_specs[-1]['max_segment_step_deg_by_point']=={'0:2':22.5}
        assert editor.mode.currentData()=='orbit' and not ik.local_pose_retry_btn.isEnabled()
        ik.results.selectRow(1);app.processEvents()
        ik.drag_failure_position_btn.click()
        shown=editor._display_segment();editor.view.point_moved.emit(0,0,shown.xyz[0]+[.002,0.,0.])
        assert ik.local_pose_retry_btn.isEnabled()
        editor.doc.segments[0].xyz[2,0]+=.001;editor.refresh()
        assert not ik.local_pose_retry_btn.isEnabled() and editor.mode.currentData()=='orbit'
        assert not ik.retry_btn.isEnabled() and not ik.locate_predecessor_btn.isEnabled() and not ik.retry_limits_btn.isEnabled()
    ik._save_defaults()
    assert ik.preferences.defaults()['max_segment_step_deg']==21.25
    # No result can grant ⑦ executable-program approval.
    assert window.trajectory_panel.service.program is None
    assert not window.trajectory_panel.window.execute_btn.isEnabled()
    # Reorder whole segments, then reverse just the active segment and its incoming-edge overrides.
    editor=author.editor
    editor.new_segment()
    editor.add_point([.31,.2,.3])
    original=[segment.xyz.copy() for segment in editor.doc.segments]
    spec=ik._spec()
    spec['points']={'0:0':copy.deepcopy(bounds.ZERO),'1:0':copy.deepcopy(bounds.ZERO)}
    spec['points']['0:0']['xyz_max_mm'][0]=3.
    spec['points']['1:0']['xyz_max_mm'][0]=1.
    spec['max_segment_step_deg_by_point']={'0:1':22.5}
    ik._commit_constraints(spec)
    editor.segment_up.click()
    np.testing.assert_array_equal(editor.doc.segments[0].xyz,original[1])
    np.testing.assert_array_equal(editor.doc.segments[1].xyz,original[0])
    assert ik._spec()['points']['1:0']['xyz_max_mm'][0]==3.
    assert ik._spec()['max_segment_step_deg_by_point']=={'1:1':22.5}
    editor.segment_combo.setCurrentIndex(1)
    original_quat=editor.doc.segments[1].quat.copy()
    editor.reverse_segment()
    np.testing.assert_array_equal(editor.doc.segments[1].xyz,original[0][::-1])
    np.testing.assert_allclose(editor.doc.segments[1].quat,original_quat[::-1])
    assert ik._spec()['points']['1:2']['xyz_max_mm'][0]==3.
    assert ik._spec()['max_segment_step_deg_by_point']=={'1:2':22.5}
    editor.undo()
    np.testing.assert_array_equal(editor.doc.segments[1].xyz,original[0])
    editor.undo()
    np.testing.assert_array_equal(editor.doc.segments[0].xyz,original[0])
    assert ik._spec()['max_segment_step_deg_by_point']=={'0:1':22.5}
    window.tabs.setCurrentIndex(5);author.editor.view.fit_view()
    ik.scroll.verticalScrollBar().setValue(0);app.processEvents()
    assert window.grab().save(str(ROOT/'ik_editor_gui.png'))
    window.close();app.processEvents()
    from ui.lifecycle import dispose_closed_window
    dispose_closed_window(app,window)
print('⑥ per-point bounds, seed provenance, zero-I/O async search/apply/cancel, persistence, wheel guard, ⑦ routing: PASS')
