"""Bounded current-input profiling; OFFLINE Algo only, no GUI or controller I/O."""
import collections,copy,hashlib,json,socket,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'d405_handeye'),str(ROOT/'tests')]
import numpy as np
from Robotic_Arm.rm_robot_interface import RoboticArm
def forbidden(*a,**kw):raise AssertionError('Diagnostic cannot connect, move, or run disabled preference optimizer')
socket.create_connection=forbidden
for name in ('rm_create_robot_arm','rm_movej','rm_movej_p','rm_movel','rm_set_arm_power'):setattr(RoboticArm,name,forbidden)
from calib.geometry_ik_audit import OfficialBackend
from calib.trajectory_document import load_geometry_document,flange_payload
from calib.ik_constraints import solve_points,spec_for
from cleanbot_hardware import board_settings
source=Path(sys.argv[1]);models=Path(sys.argv[2]);out=Path(sys.argv[3]);out.mkdir(exist_ok=True)
raw=source.read_bytes();saved=json.loads(raw);params=saved['ik_seed_settings'];assert params['joint_preference']['enabled'] is False
doc=load_geometry_document(source);payload=flange_payload(doc);spec,_=spec_for(doc)
settings=board_settings.load(models/'operator_settings.json')
scene=models/'scene_model_settings.json'
if scene.exists():settings['base_installation_pose_mm_deg']=json.loads(scene.read_text())['base_installation_pose_mm_deg']
tcp=payload['settings']['tcp_pose'];settings['tool_tcp_mm_deg']=[*[v*1000 for v in tcp[:3]],*np.rad2deg(tcp[3:]).tolist()]
settings['tool_geometry_mm']=payload['settings']['tool_geometry_mm']
settings.update(program_speed_percent=1,return_speed_percent=1,speed_limit_percent=100)
phase={};calls=collections.Counter();reject=collections.Counter();progress_rows=[];start=time.perf_counter()
def cancel():return time.perf_counter()-start>40
backend=OfficialBackend(models,settings,cancel,check_ground=params['check_ground'],restriction_config=payload.get('restriction_config'))
backend.preferred_seed=forbidden
probe={}
if backend.ground:
    for label,q in [('input_seed',params['joint_deg']),('all_zero',[0.]*7)]:
        try:probe[label]={'ok':True,'clearance':backend.ground.check(q)[:2]}
        except Exception as error:probe[label]={'ok':False,'reason':str(error)}
    probe['world_from_base']=backend.ground.world_from_base.tolist()
    fixed=[]
    for item in backend.ground.bounds:
        if item['link']=='right_base_link':fixed.append(item)
    probe['fixed_base_collision_bounds']=fixed
def instrument(name,operation):
    def wrapped(*args):
        calls[name]+=1;t=time.perf_counter()
        try:return operation(*args)
        except Exception as error:
            if name=='ground':reject[str(error)]+=1
            raise
        finally:phase[name]=phase.get(name,0.)+time.perf_counter()-t
    return wrapped
for name in ('solve','fk','check_state','check_edge'):setattr(backend,name,instrument(name,getattr(backend,name)))
if backend.ground:backend.ground.check=instrument('ground',backend.ground.check)
def progress(p,message):
    if not progress_rows or time.perf_counter()-progress_rows[-1]['seconds']-start>=5:
        progress_rows.append(dict(seconds=time.perf_counter()-start,percent=p,message=message))
        print('PROFILE',round(time.perf_counter()-start,2),message,flush=True)
report=None;exception=None
try:report=solve_points(payload,params['joint_deg'],backend,spec,budget=params['budget'],multiple_seeds=params['multiple_seeds'],
    progress=progress,cancel=cancel,joint_preference=params['joint_preference'])
except ValueError as error:exception=str(error)
result=dict(wall_seconds=time.perf_counter()-start,source=str(source),source_sha256=hashlib.sha256(raw).hexdigest(),
    source_unchanged=source.read_bytes()==raw,settings=settings,search_options=params,probe=probe,
    calls=dict(calls),phase_seconds_nested=phase,rejections=reject.most_common(8),progress=progress_rows,
    exception=exception,completed=report is not None,controller_connections=0,motion_commands_sent=0)
if report is not None:
    (out/'ik_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    result.update(timing=report['timing'],points=report['points'],ik_points=report['ik_points'],passed=report['geometric_checks_passed'])
(out/'profile.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False),flush=True)
