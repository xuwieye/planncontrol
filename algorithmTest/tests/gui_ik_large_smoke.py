"""Repeat the 1361-row completion path; no controller, SDK or camera access."""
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
import config
from cleanbot_hardware.client import HardwareConfig
from robot.arm_client import ArmClient

def forbidden(*a,**kw):raise AssertionError('Result rendering may not access hardware')
for name in ('connect','power_on','power_off','movej','movel','movej_p','get_state'):setattr(ArmClient,name,forbidden)

source=Path(sys.argv[1])
report=json.loads((source/'ik_report.json').read_text(encoding='utf-8'))
before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.glob('*.json')}
app=QtWidgets.QApplication([])
if sys.platform=='win32':QtGui.QFontDatabase.addApplicationFont('C:/Windows/Fonts/msyh.ttc')
app.setFont(QtGui.QFont('Microsoft YaHei' if sys.platform=='win32' else 'Sans Serif',9))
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
    author.import_path(source/'nominal_geometry.json');author.reference.edit_output.setText(str(root/'export'))
    window.tabs.setCurrentIndex(5);author.ik_toggle.setChecked(True);app.processEvents()
    assert sum(len(s.xyz) for s in author.editor.doc.segments)==len(report['rows'])==1361
    # Do not redo IK or modify the historical report: deliver its exact rows
    # through the real worker completion signal, then render the same table twice.
    def completed_audit(*a,**kw):
        time.sleep(.06);return copy.deepcopy(report)
    ticks=[];heartbeat=QtCore.QTimer();heartbeat.setInterval(20)
    heartbeat.timeout.connect(lambda:ticks.append(time.monotonic()));heartbeat.start()
    load_times=[]
    with patch('calib.geometry_ik_audit.audit_geometry',side_effect=completed_audit):
        for repeat in range(2):
            ticks.clear();start=time.monotonic();ik.start();ready=time.monotonic()
            assert ik.worker is not None
            deadline=ready+6
            while ik.worker is not None and time.monotonic()<deadline:app.processEvents();time.sleep(.005)
            elapsed=time.monotonic()-ready;load_times.append({'prepare_s':ready-start,'complete_s':elapsed})
            assert ik.worker is None,('completion hung',repeat,elapsed)
            assert ik.solve_btn.isEnabled() and not ik.cancel_btn.isEnabled()
            assert not window.trajectory_panel.window.normal_busy
            assert ik.result_model.rowCount()==1361 and ik.result_model.rows==report['rows']
            assert ik.result_model.rows is ik.result['rows']
            assert ik.results.horizontalHeader().sectionResizeMode(0)!=QtWidgets.QHeaderView.ResizeToContents
            # Exercise previously freezing row 227, bottom row and second-report repaint.
            for row in (226,1360,0):
                index=ik.result_model.index(row,5);ik.results.scrollTo(index);app.processEvents()
                expected=str(report['rows'][row].get('reason') or '')
                assert ik.result_model.data(index)==expected
                tip=ik.result_model.data(index,QtCore.Qt.ToolTipRole)
                assert expected in tip and ('通过' in tip)
            assert len(ticks)>=2,'GUI heartbeat did not run during completion'
            gaps=[b-a for a,b in zip(ticks,ticks[1:])]
            assert not gaps or max(gaps)<1.5,('GUI stall',max(gaps))
            assert elapsed<3,('slow result completion',repeat,elapsed)
    assert not ik.apply_result_btn.isEnabled(),'failed report must not become executable'
    assert window.trajectory_panel.service.program is None
    assert not window.trajectory_panel.window.execute_btn.isEnabled()
    # Thousands of rows remain lazy: repaint never asks all rows for size hints.
    count=[0];original_data=ik.result_model.data
    def counted(index,role=QtCore.Qt.DisplayRole):
        count[0]+=1;return original_data(index,role)
    with patch.object(ik.result_model,'data',side_effect=counted):
        ik.results.viewport().update();app.processEvents();window.grab()
    assert count[0]<1500,('all rows unexpectedly scanned',count[0])
    assert window.grab().save(str(ROOT/'ik_large_gui.png'))
    heartbeat.stop();window.close();app.processEvents()
    from ui.lifecycle import dispose_closed_window
    dispose_closed_window(app,window)
assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.glob('*.json')}
print('Repeated 1361-row IK completion, lazy table, unchanged report, responsive heartbeat, zero hardware I/O: PASS',load_times)
