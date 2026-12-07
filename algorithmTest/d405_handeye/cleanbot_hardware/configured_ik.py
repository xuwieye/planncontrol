"""Local offline IK candidate generation. NEVER authorizes hardware execution."""
import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .board_plan import GroundModel,densify
from .offline_kinematics import Arm
from .client import RobotError


def solve(request):
    from Robotic_Arm.rm_robot_interface import Algo,RoboticArm,rm_robot_arm_model_e,rm_force_type_e,rm_tool_sphere_t
    def forbidden(*_args,**_kwargs):raise AssertionError('Offline authoring must never connect a physical arm')
    RoboticArm.rm_create_robot_arm=forbidden
    path=Path(request['preview_path']);preview=json.loads(path.read_text(encoding='utf-8'))
    values=preview['settings'];out=path.parent
    if values['tool_tcp_mm_deg']!=[0,0,373,0,0,0] or values['tool_geometry_mm']!={'shaft_diameter':20,'head_diameter':50,'total_length':373}:
        raise RobotError('本地逆解/包络检查当前只支持已建模的直刷杆20mm、刷头50mm、TCP+Z373mm；新TCP几何位姿已导出，工具模型需同步后再审核')
    if values['base_installation_pose_mm_deg'][3:5]!=[0,0]:
        raise RobotError('当前离线模型只支持正装＋yaw旋转；侧装须独立模型/重力配置检查')
    source=json.loads(Path(request['seed_program']).read_text(encoding='utf-8'))
    arm=Arm(request['physical_urdf']);arm.limits[:,0]+=math.radians(3.5);arm.limits[:,1]-=math.radians(3.5)
    ground=GroundModel(request['model_path'],values['base_installation_pose_mm_deg'])
    algo=Algo(rm_robot_arm_model_e.RM_MODEL_RXR75II_E,rm_force_type_e.RM_MODEL_RM_ISF_E)
    for index,z in enumerate([.0435,.1305,.2175,.3045,.348]):
        sphere=rm_tool_sphere_t();sphere.radius=math.hypot(.0435,.012) if index<4 else .025;sphere.centrePoint[:]=[0,0,z]
        algo.rm_algo_set_tool_envelope(index,sphere)
    def clear(q):
        deg=np.rad2deg(q).tolist()
        if algo.rm_algo_safety_robot_self_collision_detection(deg)!=0:return False
        try:ground.check(deg)
        except RobotError:return False
        return True
    def edge(first,last):return all(clear(np.deg2rad(q)) for q in densify([np.rad2deg(first),np.rad2deg(last)],.15))
    rng=np.random.default_rng(20261021);previous=np.deg2rad(source['expected_start_joint_deg']);rows=[];failed=[]
    delta=math.radians(source['base_xyyaw_mm_deg'][2]-values['measured_base_xyyaw_mm_deg'][2])
    for target,old in zip(preview['targets'],source['original_targets']):
        point=np.asarray(target['tcp_base_m']);base=np.deg2rad(old['joint_deg']);base[0]+=delta
        wrapped=base.copy();wrapped[0]-=math.copysign(2*math.pi,base[0])
        seeds=[previous,base,wrapped]
        seeds += [previous+rng.normal(0,s,7) for s in [.2,.4,.8,1.2]*5]
        seeds += [rng.uniform(arm.limits[:,0],arm.limits[:,1]) for _ in range(35)]
        candidates=[];chosen=None
        for seed in seeds:
            seed=np.clip(seed,arm.limits[:,0]+1e-7,arm.limits[:,1]-1e-7)
            def fun(q):
                _,p,z,_,_=arm.fk(q,True)
                return np.r_[1000*(p-point),.2*(z-[0,0,-1]),.025*(q-seed),10*max(z[2]+math.cos(math.radians(30)),0)]
            def jac(q):
                _,_,z,Jp,Jz=arm.fk(q,True)
                return np.vstack([1000*Jp,.2*Jz,.025*np.eye(7),10*Jz[2] if z[2]+math.cos(math.radians(30))>0 else np.zeros(7)])
            result=least_squares(fun,seed,jac=jac,bounds=(arm.limits[:,0]+1e-8,arm.limits[:,1]-1e-8),
                max_nfev=120,ftol=1e-9,xtol=1e-9,gtol=1e-9)
            q=result.x;flange,p,z,_,_=arm.fk(q,True)
            error=float(np.linalg.norm(p-point)*1000);tilt=math.degrees(math.acos(np.clip(-z[2],-1,1)))
            if error>.02 or tilt>30.01 or not clear(q):continue
            direct=edge(previous,q)
            item={'point_id':target['point_id'],'segment':target['segment'],'joint_deg':np.rad2deg(q).tolist(),
                'tcp_base_m':point.tolist(),'T_base_from_flange':flange.tolist(),
                'tcp_error_mm':error,'tilt_deg':tilt,'direct_from_previous':direct}
            candidates.append(item)
            if direct and np.rad2deg(np.max(np.abs(q-previous)))<180:chosen=item;break
        if chosen is None and candidates:
            chosen=min(candidates,key=lambda v:np.max(np.abs(np.deg2rad(v['joint_deg'])-previous)))
        if chosen is None:failed.append(target['point_id'])
        else:previous=np.deg2rad(chosen['joint_deg']);rows.append(chosen)
        print('IK',target['point_id'],'/45', 'OK' if chosen else 'FAILED',flush=True)
    report={'schema':'cleanbot.configured_ik_report.v1','physical_motion_sent':False,'controller_connected':False,
        'poses':45,'ik_points':len(rows),'unresolved_points':failed,'configuration_key':preview['configuration_key'],
        'fcl_checked':False,'hardware_authorized':False,'source_preview':str(path),
        'maximum_tcp_error_mm':max([v['tcp_error_mm'] for v in rows],default=None),
        'needs_transition_planning':[v['point_id'] for v in rows if not v['direct_from_previous']],
        'actual_ik_poses':rows,'candidate_path':None}
    if not failed:
        candidate=copy.deepcopy(source)
        for key in ['keypoint_review','operator_speed_policy','speed_review','audit_file']:candidate.pop(key,None)
        candidate.update(simulation_only=True,environment_collision_free=False,configuration_key=preview['configuration_key'],
            purpose='offline_ik_candidate_not_hardware_motion',display_name='配置后IK候选（未完成FCL审核，禁止下发）',
            base_xyyaw_mm_deg=values['measured_base_xyyaw_mm_deg'],base_installation_pose_mm_deg=values['base_installation_pose_mm_deg'],
            phases=[{'name':'point_'+str(v['point_id']),'waypoints_deg':[v['joint_deg']]} for v in rows],
            original_targets=[{key:v[key] for key in ['point_id','segment','joint_deg','tcp_base_m']}|{'command_index':i} for i,v in enumerate(rows)])
        candidate['phases'].append({'name':'return_start','waypoints_deg':[source['expected_start_joint_deg']]})
        candidate['review'].update(collision_checked=False,frames_and_station_verified=False,
            complete_approach_transitions_retreat_checked=False,reviewed_by='OFFLINE IK CANDIDATE ONLY; NOT EXECUTION APPROVAL')
        report['return_sdk_clear']=edge(previous,np.deg2rad(source['expected_start_joint_deg']))
        result=out/'ik_candidate.json';result.write_text(json.dumps(candidate,ensure_ascii=False,indent=2),encoding='utf-8')
        report['candidate_path']=str(result)
    (out/'ik_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--request',type=Path,required=True);args=parser.parse_args()
    report=solve(json.loads(args.request.read_text(encoding='utf-8')))
    print(json.dumps({key:report[key] for key in ['poses','ik_points','unresolved_points','hardware_authorized']}),flush=True)


if __name__=='__main__':main()
