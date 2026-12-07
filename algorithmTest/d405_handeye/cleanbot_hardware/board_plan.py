"""Offline candidate audit using official Algo + full-model ground bounds.

No RoboticArm instance, create-connection, controller setter or motion calls.
This is NOT MoveIt/OMPL: only reverse-prefix/direct candidates, otherwise refuse.
"""
import argparse
import copy
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .client import RobotError,load_program,vector


def densify(rows,step):
    result=[np.asarray(rows[0],float)]
    for first,last in zip(rows[:-1],rows[1:]):
        count=max(1,math.ceil(float(np.max(np.abs(np.asarray(last)-first)))/step))
        result.extend(np.linspace(first,last,count+1)[1:])
    return result


class GroundModel:
    def __init__(self,path,installation_pose_mm_deg=None,tool_geometry_mm=None):
        self.data=json.loads(Path(path).read_text(encoding='utf-8'))
        self.joints=self.data['joints'];self.bounds=self.data['collision_bounds']
        mounts=[j for j in self.joints if j['parent']=='world' and j['child']=='right_base_link' and j['type']=='fixed']
        if len(mounts)!=1:raise RobotError('Expected exactly one world→Base fixed mounting transform')
        if installation_pose_mm_deg is not None:
            pose=np.array(vector(installation_pose_mm_deg,6,'world→Base installation'),float)
            transform=np.eye(4);transform[:3,3]=pose[:3]/1000
            transform[:3,:3]=Rotation.from_euler('xyz',pose[3:],degrees=True).as_matrix()
            mounts[0]['origin']=transform.tolist()
        self.world_from_base=np.asarray(mounts[0]['origin'],float)
        from .tool_model import tool_cylinders
        self.tool_cylinders=tool_cylinders(tool_geometry_mm) if tool_geometry_mm is not None else None
        # Model origins, axes, topology and collision-box corners are constant
        # for this instance. Compile them once; all joint states and the same
        # eight-corner height calculation are still checked on every call.
        ordered=[];known={'world'};pending=list(self.joints)
        while pending:
            rest=[]
            for joint in pending:
                if joint['parent'] not in known:rest.append(joint);continue
                kind=joint['type']
                if kind not in ('revolute','fixed'):raise RobotError('Unsupported model joint')
                ordered.append((joint['parent'],joint['child'],kind,np.asarray(joint['origin'],float),
                    np.asarray(joint['axis']) if kind=='revolute' else None,joint.get('index')))
                known.add(joint['child'])
            if len(rest)==len(pending):raise RobotError('Incomplete model transform tree')
            pending=rest
        self._compiled_joints=tuple(ordered)
        self._compiled_bounds=tuple((item['link'],np.asarray(item['origin']),
            np.array(list(itertools.product(*zip(item['low'],item['high']))))) for item in self.bounds
            if self.tool_cylinders is None or not item['link'].startswith('right_brush_'))
        self._bound_links=tuple(item[0] for item in self._compiled_bounds)
        self._bound_origins=np.array([item[1] for item in self._compiled_bounds])
        self._bound_corners=np.array([item[2] for item in self._compiled_bounds])

    def transforms(self,q):
        result={'world':np.eye(4)}
        for parent,child,kind,origin,axis,index in self._compiled_joints:
            local=origin
            if kind=='revolute':
                rotation=np.eye(4)
                rotation[:3,:3]=Rotation.from_rotvec(axis*math.radians(q[index])).as_matrix()
                local=origin@rotation
            result[child]=result[parent]@local
        return result

    def check(self,q):
        transforms=self.transforms(q);lowest=math.inf
        if self._bound_links:
            # Evaluate the same eight vertices for every bound in one batch.
            # No bound, robot state or ground-clearance condition is omitted.
            matrices=np.array([transforms[link] for link in self._bound_links])@self._bound_origins
            corners=self._bound_corners@matrices[:,:3,:3].transpose(0,2,1)+matrices[:,None,:3,3]
            lowest=float(corners[:,:,2].min())
        flange=transforms['right_tool0']
        if self.tool_cylinders is None:
            tip=flange[:3,3]+.373*flange[:3,2]
            tool_clearance=(min(flange[2,3],tip[2])-.025)*1000
        else:
            radial_projection=math.hypot(flange[2,0],flange[2,1])
            tool_lowest=min(min(flange[2,3]+z0*flange[2,2],flange[2,3]+z1*flange[2,2])-
                radius*radial_projection for _,z0,z1,radius in self.tool_cylinders)
            tool_clearance=tool_lowest*1000;lowest=min(lowest,tool_lowest)
        if lowest*1000<50 or tool_clearance<50:raise RobotError('Ground clearance below50mm')
        return tool_clearance,lowest*1000,flange


def plan(request,output):
    if importlib.metadata.version('Robotic-Arm')!='1.1.6':
        raise RobotError('Offline audit requires the reviewed SDK1.1.6 environment')
    # Import only the OFFLINE algorithm object, not the network arm adapter.
    from Robotic_Arm.rm_robot_interface import (Algo,rm_robot_arm_model_e,rm_force_type_e,rm_tool_sphere_t)
    source,digest=load_program(request['source_path'])
    if digest!=request['source_sha256']:raise RobotError('Source file changed')
    if source.get('schema')!='cleanbot.hardware_air_run.v1' or source.get('movement_kind'):
        raise RobotError('Only the original empty-floor air program is supported')
    if source['model']!='RXR75II' or source['tool_geometry_mm']!={'shaft_diameter':20,'head_diameter':50,'total_length':373}:
        raise RobotError('This audited model supports RXR75II + measured373mm tool only')
    speed=request.get('return_speed_percent',1)
    if type(speed) is not int or not 1<=speed<=100:
        raise RobotError('Return API v must be an integer in 1..100 percent')
    q0=np.array(vector(request['current_joint_deg'],7,'captured joints'))
    low=np.array(vector(request['lower_joint_deg'],7,'lower limits'))
    high=np.array(vector(request['upper_joint_deg'],7,'upper limits'))
    installation=source.get('base_installation_pose_mm_deg',[0,0,900,0,0,0])
    if request.get('base_installation_pose_mm_deg',installation)!=installation:
        raise RobotError('Requested installation does not match source program')
    model=GroundModel(request['model_path'],installation)
    algo=Algo(rm_robot_arm_model_e.RM_MODEL_RXR75II_E,rm_force_type_e.RM_MODEL_RM_ISF_E)
    # Four overlapping spheres conservatively contain the entire24mm shaft
    # from0 to348mm; a fifth radius25 sphere ends at373mm. All in flange frame.
    spheres=[]
    for index,z in enumerate([.0435,.1305,.2175,.3045,.348]):
        radius=math.hypot(.0435,.012) if index<4 else .025
        sphere=rm_tool_sphere_t();sphere.radius=radius;sphere.centrePoint[:]=[0.,0.,z]
        algo.rm_algo_set_tool_envelope(index,sphere)
        actual=algo.rm_algo_get_tool_envelope(index)
        if abs(actual.radius-radius)>1e-6 or max(abs(a-b) for a,b in zip(actual.centrePoint,[0,0,z]))>1e-6:
            raise RobotError('Tool envelope readback mismatch')
        spheres.append({'radius_m':radius,'centre_flange_m':[0,0,z]})
    # Catch wrong model, force variant, Base height/orientation or frame mapping.
    live=np.array(vector(request['flange_pose_m_rad'],6,'live flange pose'))
    fk=np.array(vector(algo.rm_algo_forward_kinematics(q0.tolist()),6,'offline FK'))
    _,_,world_flange=model.check(q0)
    position_error=np.linalg.norm(fk[:3]-live[:3])
    orientation_error=(Rotation.from_euler('xyz',fk[3:]).inv()*Rotation.from_euler('xyz',live[3:])).magnitude()
    if position_error>.001 or orientation_error>.003:
        raise RobotError('Offline SDK FK does not match captured controller flange pose')
    expected_world=model.world_from_base[:3,:3]@fk[:3]+model.world_from_base[:3,3]
    if np.linalg.norm(world_flange[:3,3]-expected_world)>.001:
        raise RobotError('URDF and SDK disagree after applying world→Base installation')
    expected_rotation=model.world_from_base[:3,:3]@Rotation.from_euler('xyz',fk[3:]).as_matrix()
    if (Rotation.from_matrix(world_flange[:3,:3]).inv()*Rotation.from_matrix(expected_rotation)).magnitude()>.003:
        raise RobotError('URDF and SDK flange orientation disagree')
    report={'passed':False,'physical_motion_sent':False,'source_program_sha256':digest,
        'checker':'official_Algo_RXR75II_6FB_with_five_conservative_tool_spheres_and_URDF_floor_bounds',
        'self_collision_checks':True,'floor_checks':True,'audit_step_deg':.15,
        'base_height_world_m':float(model.world_from_base[2,3]),'base_installation_pose_mm_deg':installation,
        'model_sha256':hashlib.sha256(Path(request['model_path']).read_bytes()).hexdigest(),
        'tool_envelope':spheres,'minimum_joint_margin_deg':999.,'minimum_tool_ground_clearance_mm':99999.,
        'minimum_arm_ground_clearance_mm':99999.,'fk_live_position_error_mm':float(position_error*1000),
        'created_utc':datetime.now(timezone.utc).isoformat(),
        'return_speed_percent':speed,'speed_source':'operator_selected_api_v',
        'dynamics_validated':False,
        'limitations':'No toilet/chassis/support/camera/cable model. Empty floor only; operator checks all actual clearances. No OMPL obstacle detours.',
        'rejected_candidates':[]}

    def audit(rows):
        stats=[999.,99999.,99999.];count=0
        for q in densify(rows,.15):
            margin=float(np.minimum(q-low,high-q).min())
            if margin<3.2:raise RobotError('Joint limit margin below3.2deg')
            if algo.rm_algo_safety_robot_self_collision_detection(q.tolist())!=0:
                raise RobotError('Official algorithm reports self/tool collision or limit violation')
            tool,body,_=model.check(q)
            stats=[min(stats[0],margin),min(stats[1],tool),min(stats[2],body)];count+=1
        return count,stats

    original=[np.array(source['expected_start_joint_deg'])]
    for phase in source['phases']:original.extend(np.array(phase['waypoints_deg']))
    distances=np.max(np.abs(np.array(original)-q0),axis=1);nearest=int(np.argmin(distances))
    candidates=[]
    if distances[nearest]<=.6:candidates.append(('reverse_reviewed_prefix',[q0]+list(reversed(original[:nearest+1]))))
    candidates.append(('direct_checked_joint_path',[q0,np.array(source['expected_start_joint_deg'])]))
    rows=None
    for method,candidate in candidates:
        try:
            audit(candidate);rows=densify(candidate,.5);count,stats=audit(rows);report['method']=method;break
        except RobotError as error:report['rejected_candidates'].append({'method':method,'error':str(error)})
    if rows is None:
        (output/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        raise RobotError('No locally validated return path; use an independently reviewed planner, never force MoveJ')
    report.update(passed=True,checked_states=count,minimum_joint_margin_deg=stats[0],
                  minimum_tool_ground_clearance_mm=stats[1],minimum_arm_ground_clearance_mm=stats[2])
    program=copy.deepcopy(source)
    # A separately audited dense return is not the source's sparse program.
    for key in ['execution_profile','keypoint_review','original_targets','operator_speed_policy','speed_review','max_speed_percent']:
        program.pop(key,None)
    program.update(movement_kind='move_to_reviewed_start',source_program_sha256=digest,
        expected_start_joint_deg=q0.tolist(),api_command_speed_percent=speed,
        display_name=f'Orin板端：回到审核起点（API v={speed}%）',
        scope='LOCAL OFFLINE AUDIT: actual captured joints -> original start; stop. Empty floor only.',
        phases=[{'name':'move_to_reviewed_start','waypoints_deg':[q.tolist() for q in rows]}],
        start_return_audit=report)
    program['review']=dict(program['review'],reviewed_at=report['created_utc'],
        reviewed_by='LOCAL OFFICIAL ALGORITHM + MODEL FLOOR AUDIT; operator independently confirms physical identity/clearances')
    (output/'return_to_start.json').write_text(json.dumps(program,ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--request',type=Path,required=True)
    args=parser.parse_args();request=json.loads(args.request.read_text(encoding='utf-8'))
    report=plan(request,args.request.parent);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
