"""Actual native Qt workspace/handoff, synthetic evidence, no hardware I/O."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
os.environ['QT_QPA_PLATFORM']='offscreen'
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
from test_editor_handoff import fixture
from PyQt5 import QtCore,QtGui,QtWidgets
import numpy as np
import config
from calib import trajectory_document as td
from cleanbot_hardware.client import HardwareConfig
from robot.arm_client import ArmClient
def forbidden(*_a,**_kw):raise AssertionError('Workspace/handoff must not connect or move')
for name in ('connect','power_on','power_off','movej','movel','movej_p'):setattr(ArmClient,name,forbidden)
app=QtWidgets.QApplication([])
if sys.platform=='win32':QtGui.QFontDatabase.addApplicationFont('C:/Windows/Fonts/msyh.ttc')
app.setFont(QtGui.QFont('Microsoft YaHei' if sys.platform=='win32' else 'Sans Serif',9))
with tempfile.TemporaryDirectory() as temp:
    root=Path(temp);data,report_path,report=fixture(root)
    shutil.copytree(data,root/'motion_data')
    (root/'motion_data/config.json').write_text(json.dumps(asdict(HardwareConfig())))
    os.environ['CLEANBOT_DIAGNOSTICS_ROOT']=str(root/'logs')
    original=config.ROOT_DIR
    for name in dir(config):
        value=getattr(config,name)
        if isinstance(value,Path) and value.is_relative_to(original):setattr(config,name,root/value.relative_to(original))
    QtCore.QSettings.setDefaultFormat(QtCore.QSettings.IniFormat)
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat,QtCore.QSettings.UserScope,str(root/'settings'))
    from ui.main_window import MainWindow
    window=MainWindow();window.resize(1900,1100);window.show();app.processEvents()
    a=window.authoring_panel;a.import_path(report_path.parent/'nominal_geometry.json')
    window.tabs.setCurrentIndex(5);a.workspace_btn.setChecked(True);app.processEvents()
    view=a.workspace_panel;view.refresh()
    assert len(view.view.points)==8192 and len(view.view.segments)==1,view.summary.text()
    assert '8192' in view.summary.text() and not window.client.connected
    view.read_report(report_path);view.select_point(0,1);app.processEvents()
    assert a.editor.selected==1 and view.view.chain is not None
    assert '历史报告' in view.summary.text()
    old=view.view.segments[0].xyz.copy();view.role.setCurrentIndex(1);app.processEvents()
    assert np.max(np.linalg.norm(old-view.view.segments[0].xyz,axis=1))>.3
    for preset in ('top','front','side','perspective'):view.view.preset(preset);app.processEvents()
    before=view.mount[2].value();view.mount[2].setFocus()
    event=QtGui.QWheelEvent(QtCore.QPointF(5,5),QtCore.QPointF(5,5),QtCore.QPoint(),QtCore.QPoint(0,120),
        QtCore.Qt.NoButton,QtCore.Qt.NoModifier,QtCore.Qt.NoScrollPhase,False)
    app.sendEvent(view.mount[2],event);assert view.mount[2].value()==before
    # A history file alone never enables handoff. Bind a synthetic current calculation for this test.
    a.send();assert window.trajectory_panel.service.program is None
    ik=a.ik_panel;ik.check_scope.setCurrentIndex(ik.check_scope.findData(True))
    ik.report_path=report_path;ik.result=report;ik._result_signature=ik.signature()
    a.send();app.processEvents()
    service=window.trajectory_panel.service
    assert service.program is not None,a.note.text()
    assert service.program['schema']=='cleanbot.editor_joint_program.v1' and service.client is None
    assert service.program['phases'][0]['waypoints_deg']==[r['joint_deg'] for r in report['rows']]
    w=window.trajectory_panel.window
    assert all(not f.isVisible() for f in w.base_pose+w.tcp_pose+list(w.geometry.values()))
    assert not w.execute_btn.isEnabled() and not service.prechecked
    window.tabs.setCurrentIndex(5);a.workspace_btn.setChecked(True);a.ik_toggle.setChecked(False);app.processEvents()
    assert window.grab().save(str(ROOT/'workspace_gui.png'))
    window.tabs.setCurrentIndex(6);app.processEvents();assert window.grab().save(str(ROOT/'handoff_gui.png'))
    diagnostic=Path(sys.argv[2]) if len(sys.argv)>2 else Path(__import__('test_editor_handoff').MODELS)/'ik_report.json'
    if diagnostic.is_file():
        a.import_path(diagnostic.parent/'nominal_geometry.json');window.tabs.setCurrentIndex(5);a.workspace_btn.setChecked(True)
        view.read_report(diagnostic);view.select_point(1,0);view.view.preset('perspective');app.processEvents()
        assert '历史报告' in view.summary.text() and '40/45' in view.summary.text(),view.summary.text()
        assert len(view.view.bad)==45 and '调用预算' in view.details.toPlainText()
        assert a.ik_panel._result_signature is None
        assert window.grab().save(str(ROOT/'workspace45_gui.png'))
        print('Saved actual 40/45 report: all45 failed model-path points marked; historical view grants no execution approval: PASS')
    window.close();app.processEvents()
    from ui.lifecycle import dispose_closed_window
    dispose_closed_window(app,window)
print('Native workspace 8192 FK samples, candidate/TCP/point/arm selection, historical diagnostics, wheel protection, ⑥→⑦ source-only handoff: PASS; no equipment I/O')
