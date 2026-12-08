"""Replay saved inputs with OFFLINE Algo only, compare every solution/check row."""
import copy,hashlib,json,socket,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
import numpy as np
from Robotic_Arm.rm_robot_interface import RoboticArm

def forbidden(*a,**kw):raise AssertionError('IK profiling cannot connect to hardware or move')
socket.create_connection=forbidden
for name in ('rm_create_robot_arm','rm_movej','rm_movej_p','rm_movel','rm_set_arm_power'):
    setattr(RoboticArm,name,forbidden)
from calib.geometry_ik_audit import audit_geometry
source_report=Path(sys.argv[1]);models=Path(sys.argv[2]);output=Path(sys.argv[3]);output.mkdir(exist_ok=True)
old=json.loads(source_report.read_text());original=source_report.parent/'nominal_geometry.json'
raw=original.read_bytes();geometry=output/'nominal_geometry.json';geometry.write_bytes(raw)
before=hashlib.sha256(raw).hexdigest();start=time.perf_counter();last=[start]
def progress(percent,message):
    now=time.perf_counter()
    if now-last[0]>=15:
        print('OFFLINE_REPLAY',round(now-start,1),'s',message,flush=True);last[0]=now
report=audit_geometry(geometry,models,copy.deepcopy(old['settings']),old['seed_joint_deg'],output/'ik_report.json',
    progress=progress,options=copy.deepcopy(old.get('search_options',{})))
elapsed=time.perf_counter()-start
assert before==hashlib.sha256(original.read_bytes()).hexdigest()
assert len(report['rows'])==len(old['rows']) and report['geometric_checks_passed']==old['geometric_checks_passed']
max_joint_delta=0.;same_calls=0
for prior,current in zip(old['rows'],report['rows']):
    for key in ('segment','index','ik_ok','point_checked','edge_checked','ik_calls','candidate_offsets','search_stop_reason'):
        assert prior.get(key)==current.get(key),(key,prior.get('index'),prior.get(key),current.get(key))
    if prior.get('joint_deg') is not None:
        error=float(np.max(np.abs(np.array(prior['joint_deg'])-current['joint_deg'])))
        max_joint_delta=max(max_joint_delta,error);assert error<1e-7,(prior['index'],error)
    assert prior.get('offset_xyz_mm_rpy_deg')==current.get('offset_xyz_mm_rpy_deg')
    same_calls+=current['ik_calls']
assert report['checked_states']==old['checked_states']
summary=dict(points=report['points'],ik_points=report['ik_points'],wall_seconds=elapsed,
    timing=report['timing'],ik_calls=report['ik_calls'],checked_states=report['checked_states'],
    all_solutions_unchanged=True,max_joint_difference_deg=max_joint_delta,all_ik_call_counts_unchanged=True,
    original_files_unchanged=True,controller_connections=0,motion_commands_sent=0,
    baseline_snapshot_to_report_seconds=source_report.stat().st_mtime-original.stat().st_mtime,
    baseline_interval_note='Historical file timestamp interval, not instrumented same-run wall time; system load may differ')
(output/'performance_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print(json.dumps(summary,ensure_ascii=False),flush=True)
