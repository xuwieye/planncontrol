"""Time-only retiming of immutable joint targets. No SDK, IK, socket or dispatch.

Each original joint-linear edge uses a quintic scalar clock. Every knot has zero
velocity and acceleration: C2, no corner cutting or joint-angle wrapping. This
does NOT promise non-stop traversal, surface following or physical accuracy.
"""
import bisect
import copy
import csv
import hashlib
import json
import math
from pathlib import Path

SCHEMA='cleanbot.timed_joint_plan.v1'
V_PEAK=1.875
A_PEAK=10/math.sqrt(3)
J_PEAK=60.


def _positive(values,label):
    if not isinstance(values,(list,tuple)) or len(values)!=7:raise ValueError(label+'需要7个值')
    if any(type(x) not in (int,float) or not math.isfinite(x) or x<=0 for x in values):
        raise ValueError(label+'必须为有限正数')
    return list(values)


def _joint(q):
    if (not isinstance(q,(list,tuple)) or len(q)!=7 or
            any(type(v) not in (int,float) or not math.isfinite(v) for v in q)):
        raise ValueError('关节目标必须是7个有限数，单位deg')
    return list(q)


def target_digest(phases):
    raw=json.dumps(phases,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def build(program,velocity_deg_s,acceleration_deg_s2,*,speed_percent=100,
          jerk_deg_s3=6000.,period_s=.005,cancel=None):
    """Exact analytic derivative bounds; clock intervals rounded UP to tick grid."""
    if type(speed_percent) is not int or not 1<=speed_percent<=100:raise ValueError('规划速度比例须为1..100整数')
    if type(period_s) not in (int,float) or not math.isfinite(period_s) or not .005<=period_s<=.01:
        raise ValueError('采样周期须为0.005～0.01s；这不证明发送任务具备实时性')
    velocity=_positive(velocity_deg_s,'速度');acceleration=_positive(acceleration_deg_s2,'加速度')
    if type(jerk_deg_s3) in (int,float):jerk_deg_s3=[jerk_deg_s3]*7
    jerk=_positive(jerk_deg_s3,'规划jerk')
    phases=program.get('phases')
    if not isinstance(phases,list) or not phases:raise ValueError('没有原始关节目标')
    targets=[];mapping=[]
    for phase in phases:
        if not isinstance(phase,dict) or not isinstance(phase.get('name'),str):raise ValueError('轨迹段格式错误')
        qs=phase.get('waypoints_deg')
        if not isinstance(qs,list) or not qs:raise ValueError('空轨迹段不能自动删除')
        for i,q in enumerate(qs):targets.append(_joint(q));mapping.append((phase['name'],i))
    scale=speed_percent/100
    v=[x*scale for x in velocity];a=[x*scale for x in acceleration];j=[x*scale for x in jerk]
    ticks=[0];edges=[];peak_v=[0.]*7;peak_a=[0.]*7;peak_j=[0.]*7
    for i,(first,last) in enumerate(zip(targets,targets[1:])):
        if cancel and cancel():raise ValueError('时间规划已取消；未运动')
        delta=[y-x for x,y in zip(first,last)]
        duration=max([period_s]+[value for axis,d in enumerate(delta) for value in
            (V_PEAK*abs(d)/v[axis],math.sqrt(A_PEAK*abs(d)/a[axis]),
             (J_PEAK*abs(d)/j[axis])**(1/3))])
        count=max(1,math.ceil(duration/period_s));duration=count*period_s
        actual_v=[V_PEAK*abs(d)/duration for d in delta]
        actual_a=[A_PEAK*abs(d)/duration**2 for d in delta]
        actual_j=[J_PEAK*abs(d)/duration**3 for d in delta]
        ticks.append(ticks[-1]+count)
        for peaks,values in ((peak_v,actual_v),(peak_a,actual_a),(peak_j,actual_j)):
            peaks[:]=[max(x,y) for x,y in zip(peaks,values)]
        edges.append({'from_index':i,'to_index':i+1,'ticks':count,'duration_s':duration,
            'maximum_joint_delta_deg':max(abs(x) for x in delta),
            'peak_velocity_deg_s':actual_v,'peak_acceleration_deg_s2':actual_a,'peak_jerk_deg_s3':actual_j})
    if cancel and cancel():raise ValueError('时间规划已取消；未运动')
    knots=[{'phase':phase,'index_zero_based':index,'tick':tick,'time_s':tick*period_s,'joint_deg':q}
        for (phase,index),tick,q in zip(mapping,ticks,targets)]
    longest=sorted(edges,key=lambda e:e['duration_s'],reverse=True)[:10]
    source_phases=copy.deepcopy(phases)
    return {'schema':SCHEMA,'purpose':'offline_time_plan','hardware_executable':False,
        'controller_connection_opened_by_planner':False,'physical_motion_sent':False,'speed_percent':speed_percent,
        'period_s':period_s,'phases':source_phases,'original_target_sha256':target_digest(source_phases),
        'knots':knots,'edges':edges,'duration_s':ticks[-1]*period_s,'sample_count':ticks[-1]+1,
        'derivative_limits':{'velocity_deg_s':v,'acceleration_deg_s2':a,'jerk_deg_s3':j},
        'peak_derivatives':{'velocity_deg_s':peak_v,'acceleration_deg_s2':peak_a,'jerk_deg_s3':peak_j},
        'summary':{'points':len(targets),'phases':len(phases),'duration_s':ticks[-1]*period_s,
            'stationary_knots':len(targets),'edges_over_45_deg':sum(e['maximum_joint_delta_deg']>45 for e in edges),
            'longest_edges':[{**e,'from_point':mapping[e['from_index']],
                'to_point':mapping[e['to_index']]} for e in longest]},
        'algorithm':'q(t)=q0+(q1-q0)*(10*u^3-15*u^4+6*u^5); u=t/T',
        'limitations':['全部原关节角和顺序保留，不重新IK、不取角度最短环绕、不切角',
            '只改变每条关节直线边的时间；各点速度和加速度为0，不宣称全程不停',
            '速度/加速度为规划输入；jerk为用户规划值，不是控制器实测参数',
            '不包含当前实机到首点的进场时间；不包含工具负载/动力学或真实接触力验证',
            '这是时间规划文件，不能冒充已联调的透传执行程序；不会自动导入或运动']}


def evaluate(plan,time_s):
    """Requested q/qdot/qddot/qjerk. No physical arrival is inferred."""
    if type(time_s) not in (int,float) or not math.isfinite(time_s):raise ValueError('时间必须是有限数')
    knots=plan['knots'];duration=plan['duration_s'];zero=[0.]*7
    t=max(0.,min(time_s,duration))
    if len(knots)==1:return {'joint_deg':knots[0]['joint_deg'].copy(),'velocity_deg_s':zero.copy(),
        'acceleration_deg_s2':zero.copy(),'jerk_deg_s3':zero.copy()}
    index=min(len(knots)-2,max(0,bisect.bisect_right([k['time_s'] for k in knots],t)-1))
    first,last=knots[index:index+2];T=plan['edges'][index]['duration_s']
    u=max(0.,min(1.,(t-first['time_s'])/T));delta=[b-a for a,b in zip(first['joint_deg'],last['joint_deg'])]
    s=10*u**3-15*u**4+6*u**5;sd=30*u*u*(1-u)**2/T
    sdd=60*u*(1-u)*(1-2*u)/T**2;sddd=(60-360*u+360*u*u)/T**3
    q=[a+d*s for a,d in zip(first['joint_deg'],delta)]
    if t==first['time_s']:q=first['joint_deg'].copy();sd=sdd=0.
    if t==last['time_s']:q=last['joint_deg'].copy();sd=sdd=0.
    return {'joint_deg':q,'velocity_deg_s':[d*sd for d in delta],
        'acceleration_deg_s2':[d*sdd for d in delta],'jerk_deg_s3':[d*sddd for d in delta]}


def export(program_path,output,velocity,acceleration,*,speed_percent=100,jerk_deg_s3=6000.,
           dynamics_source=None,cancel=None,phase_index=None):
    from .client import load_program, program_for_execution
    path=Path(program_path);program,digest=load_program(path)
    motion_program=program_for_execution(program,phase_index)
    plan=build(motion_program,velocity,acceleration,speed_percent=speed_percent,jerk_deg_s3=jerk_deg_s3,cancel=cancel)
    if phase_index is not None:
        plan.update(phase_index=phase_index,phase_name=motion_program['phases'][0]['name'])
    plan.update(source_program=str(path.resolve()),source_program_sha256=digest,
        dynamics_source=copy.deepcopy(dynamics_source or {'kind':'caller_supplied_unverified'}))
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('规划期间原轨迹改变，结果作废')
    if cancel and cancel():raise ValueError('时间规划已取消；未运动')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    from trajectory_editor.core import atomic_write
    atomic_write(output/'timed_joint_plan.json',json.dumps(plan,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    with (output/'waypoint_times.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['phase','point_one_based','time_s',*[f'J{i}_deg' for i in range(1,8)],
            'planned_joint_velocity_deg_s','planned_joint_acceleration_deg_s2'])
        for k in plan['knots']:writer.writerow([k['phase'],k['index_zero_based']+1,k['time_s'],*k['joint_deg'],0,0])
    return {'plan_path':str(output/'timed_joint_plan.json'),'waypoint_times_csv':str(output/'waypoint_times.csv'),
        **plan['summary'],'original_target_sha256':plan['original_target_sha256'],
        'source_program_sha256':digest,'speed_percent':speed_percent,'jerk_deg_s3':jerk_deg_s3,
        'hardware_executable':False,'physical_motion_sent':False}
