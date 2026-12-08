"""Re-evaluate the saved 45-point snapshot offline; no equipment connection or motion."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import socket
import sys
import time
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'d405_handeye'))
from Robotic_Arm.rm_robot_interface import RoboticArm
def forbidden(*_a,**_kw):raise AssertionError('Offline solution-space diagnosis cannot connect/move/power equipment')
socket.create_connection=forbidden
for name in ('rm_create_robot_arm','rm_movej','rm_movej_p','rm_movel','rm_set_arm_power'):
    setattr(RoboticArm,name,forbidden)
from calib.geometry_ik_audit import audit_geometry
from cleanbot_hardware.editor_program import export,digest
from calib import trajectory_document as td
from calib.ik_constraints import spec_for

models=Path(sys.argv[1]);previous_path=Path(sys.argv[2]);output=Path(sys.argv[3])
previous=json.loads(previous_path.read_text(encoding='utf-8'));source=previous_path.parent/'nominal_geometry.json'
assert digest(source)==previous['source_sha256']
output.mkdir(parents=True,exist_ok=False)
snapshot=output/'nominal_geometry.json';shutil.copy2(source,snapshot)
assert spec_for(td.load_geometry_document(snapshot))[0]==previous['constraints']
options=dict(previous.get('search_options',{}),check_ground=False)
started=time.monotonic()
with patch('cleanbot_hardware.board_plan.GroundModel',side_effect=forbidden):
    report=audit_geometry(snapshot,models,previous['settings'],previous['seed_joint_deg'],output/'ik_report.json',
        options=options,progress=lambda p,t:print(str(p)+'% '+t,flush=True))
assert report['check_scope']['kinematics_only'] and not report['check_scope']['ground_checked']
assert not report['controller_connected'] and not report['physical_motion_sent'] and not report['hardware_authorized']
assert digest(source)==previous['source_sha256']
try:export(output/'ik_report.json',models)
except ValueError as error:handoff_refused=str(error)
else:raise AssertionError('Diagnostic-only report must not authorize a hardware handoff')
summary={'source_report':str(previous_path),'report':str(output/'ik_report.json'),'same_source_sha256':digest(snapshot),
    'same_constraints':report['constraints']==previous['constraints'],'seed_joint_deg':report['seed_joint_deg'],
    'before_ik':previous['ik_points'],'after_ik':report['ik_points'],'points':report['points'],
    'before_checked_points':previous['point_checked_points'],'after_checked_points':report['point_checked_points'],
    'before_checked_edges':sum(r['edge_checked'] for r in previous['rows']),
    'after_checked_edges':sum(r['edge_checked'] for r in report['rows']),
    'failure_counts':dict(Counter(r.get('reason','未通过') for r in report['rows'] if not r['edge_checked'])),
    'ik_failed_points':[{'segment':r['segment']+1,'point':r['index']+1,'reason':r.get('reason'),
        'rejection_counts':r.get('rejection_counts')} for r in report['rows'] if not r['ik_ok']],
    'kinematic_path_failures':report['failures'],'check_scope':report['check_scope'],
    'hardware_handoff_refused':handoff_refused,'elapsed_s':round(time.monotonic()-started,3),
    'controller_connected':False,'physical_motion_sent':False}
(output/'solution_space_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
