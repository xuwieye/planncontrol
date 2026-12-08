"""Per-point bounded target search, independent of Qt, network and robot control."""
import copy
import hashlib
import itertools
import json
import numpy as np
from scipy.spatial.transform import Rotation
from calib import joint_preference as joints
from cleanbot_hardware.rxr75_singularity import validate_max_segment_step_deg

SCHEMA='cleanbot.ik_constraints.v1'
ANGLE_LIMIT_DEG=180.
ZERO={'xyz_min_mm':[0.,0.,0.],'xyz_max_mm':[0.,0.,0.],
      'rpy_min_deg':[0.,0.,0.],'rpy_max_deg':[0.,0.,0.]}

def vector(value,n,label):
    if not isinstance(value,(list,tuple,np.ndarray)) or len(value)!=n:raise ValueError(label+'需要'+str(n)+'个数')
    if any(isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,float,np.number)) for v in value):raise ValueError(label+'必须是有限数值')
    a=np.asarray(value,float)
    if not np.isfinite(a).all():raise ValueError(label+'必须是有限数值')
    return a

def validate_tolerance(value):
    if not isinstance(value,dict) or set(value)!=set(ZERO):raise ValueError('IK容差字段不完整或有未知字段')
    result={k:vector(value[k],3,k).tolist() for k in ZERO}
    for a,b in [('xyz_min_mm','xyz_max_mm'),('rpy_min_deg','rpy_max_deg')]:
        if np.any(np.asarray(result[a])>result[b]):raise ValueError('容差下界不能大于上界')
    # Relative orientation increments, not joint limits or accumulated revolutions.
    if max(abs(v) for k in ('rpy_min_deg','rpy_max_deg') for v in result[k])>ANGLE_LIMIT_DEG:
        raise ValueError('姿态偏差上下界须位于[-180°,180°]；这是相对名义姿态的角度，不表示关节连续转圈')
    return result

def geometry_key(doc,*,exclude_point=None):
    h=hashlib.sha256((doc.frame+'|'+doc.pose_role).encode())
    for sid,segment in enumerate(doc.segments):
        h.update(str(len(segment.xyz)).encode()+b':')
        matrices=Rotation.from_quat(segment.quat).as_matrix() if len(segment.xyz) else np.empty((0,3,3))
        for value in (segment.xyz,matrices):
            a=np.round(np.asarray(value,float),9);a[a==0]=0
            if exclude_point is not None and sid==exclude_point[0]:a[exclude_point[1]]=0
            h.update(a.astype('<f8').tobytes())
    return h.hexdigest()

def validate_step_overrides(overrides,counts):
    if not isinstance(overrides,dict):raise ValueError('逐点关节步差上限须为点编号映射')
    checked={}
    for key,value in overrides.items():
        try:sid,index=map(int,key.split(':'))
        except (AttributeError,ValueError):raise ValueError('非法步差上限点编号') from None
        if key!=f'{sid}:{index}' or not 0<=sid<len(counts) or not 0<index<counts[sid]:
            raise ValueError('逐点关节步差上限只适用于段内入边')
        checked[key]=validate_max_segment_step_deg(value)
    return checked

def validate_spec(spec,counts):
    if spec.get('schema')!=SCHEMA:raise ValueError('未知IK容差格式')
    if spec.get('position_reference') not in ('flange','tcp'):raise ValueError('位置容差基准必须为flange或tcp')
    if spec.get('point_counts')!=list(counts):raise ValueError('IK容差与轨迹点数不一致')
    if spec.get('rotation_convention')!='R_candidate=R_nominal@Rz(drz)@Ry(dry)@Rx(drx)':raise ValueError('未知姿态容差坐标约定')
    result=copy.deepcopy(spec);result['default']=validate_tolerance(spec.get('default',ZERO))
    result['points']={}
    for key,limits in spec.get('points',{}).items():
        try:sid,index=map(int,key.split(':'))
        except Exception:raise ValueError('非法容差点编号')
        if not 0<=sid<len(counts) or not 0<=index<counts[sid]:raise ValueError('IK容差点越界')
        result['points'][key]=validate_tolerance(limits)
    checked=validate_step_overrides(spec.get('max_segment_step_deg_by_point',{}),counts)
    if checked:result['max_segment_step_deg_by_point']=checked
    else:result.pop('max_segment_step_deg_by_point',None)
    return result

def spec_for(doc):
    counts=[len(s.xyz) for s in doc.segments];key=geometry_key(doc)
    old=doc.metadata.get('ik_constraints')
    reset=old is not None and old.get('nominal_geometry_sha256')!=key
    if old is None or reset:
        spec={'schema':SCHEMA,'position_reference':'flange','rotation_convention':
            'R_candidate=R_nominal@Rz(drz)@Ry(dry)@Rx(drx)',
            'nominal_geometry_sha256':key,'point_counts':counts,'default':copy.deepcopy(ZERO),'points':{}}
    else:spec=validate_spec(old,counts)
    return spec,reset

def offsets(tolerance):
    limits=validate_tolerance(tolerance)
    low=np.r_[limits['xyz_min_mm'],limits['rpy_min_deg']]
    high=np.r_[limits['xyz_max_mm'],limits['rpy_max_deg']]
    levels=[]
    for dimension,(a,b) in enumerate(zip(low,high)):
        samples=[float(np.clip(0,a,b)),float(a),float(b)]
        # Endpoints +/-180 represent the same rotation; include interior orientations too.
        # Keep existing small-angle samples, and the same explicit per-point IK call budget.
        if dimension>=3 and max(abs(a),abs(b))>=90 and b>a:
            samples.extend(np.linspace(a,b,max(2,int(np.ceil((b-a)/45))+1)).tolist())
        levels.append(sorted(set(samples)))
    scale=np.maximum(np.maximum(abs(low),abs(high)),1e-12)
    values=list(itertools.product(*levels))
    values.sort(key=lambda x:(float(np.sum((np.asarray(x)/scale)**2)),tuple(x)))
    return values

def candidate_matrix(nominal,tcp,delta,position_reference):
    nominal=np.asarray(nominal,float);tcp=np.asarray(tcp,float);delta=vector(delta,6,'候选偏差')
    target=nominal.copy()
    target[:3,:3]=nominal[:3,:3]@Rotation.from_euler('xyz',delta[3:],degrees=True).as_matrix()
    if position_reference=='flange':target[:3,3]=nominal[:3,3]+delta[:3]/1000
    elif position_reference=='tcp':target[:3,3]=(nominal@tcp)[:3,3]+delta[:3]/1000-target[:3,:3]@tcp[:3,3]
    else:raise ValueError('未知位置容差基准')
    return target

def seed_variants(previous,initial,low,high,multiple,policy=None):
    result=[]
    seeds=[previous]
    if policy and policy['enabled']:
        # A small wrist redundancy search belongs to the selected optimizer,
        # even when the separate broad multi-seed fallback is disabled.
        for step in (-15,15):
            q=np.asarray(previous,float).copy();q[6]+=step
            seeds.append(np.clip(q,low+3.20001,high-3.20001))
    if multiple:
        if policy and policy['enabled']:
            # The old J3/J5-only perturbations hardly explored wrist redundancy.
            for step in (-45,45):
                q=np.asarray(previous,float).copy();q[6]+=step
                seeds.append(np.clip(q,low+3.20001,high-3.20001))
        seeds.append(initial)
        for axis in (2,4):
            for sign in (-1,1):
                q=np.asarray(previous,float).copy();q[axis]+=sign*10
                seeds.append(np.clip(q,low+1e-6,high-1e-6))
    for q in seeds:
        q=np.asarray(q,float)
        if not any(np.allclose(q,x,atol=1e-8) for x in result):result.append(q)
    return result

def validate_budget(value):
    """None means no call-count cap, not an infinite/continuous-space search."""
    if value is not None and (type(value) is not int or not 1<=value<=4096):
        raise ValueError('每点IK调用预算须为1～4096整数，或null（遍历有限候选，不设次数上限）')
    return value


def call_statistics(rows):
    calls=[int(row.get('ik_calls',0)) for row in rows]
    maximum=max(calls,default=0)
    successful=[int(row.get('ik_calls',0)) for row in rows if row.get('ik_ok')]
    return {'total':sum(calls),'max_per_point':maximum,
        'max_successful_point':max(successful,default=0),
        'max_locations':[{'segment':r['segment'],'index':r['index']} for r,n in zip(rows,calls) if n==maximum],
        'processed_points':len(rows)}


def solve_points(payload,seed,backend,spec,*,budget=64,multiple_seeds=True,progress=None,cancel=None,joint_preference=None):
    """Sample within target bounds; check FK, endpoint and seed/adjacent straight edges.

    Not a complete IK proof/optimal planner. No hardware approval is produced.
    Backend provides solve(seed,T), fk(q), check_state(q), check_edge(a,b).
    """
    budget=validate_budget(budget)
    policy=joints.validate(joint_preference)
    if joint_preference is None:policy['enabled']=False # Backwards-compatible non-UI callers.
    initial=vector(seed,7,'初始关节种子（deg）')
    if np.any(initial<backend.low) or np.any(initial>backend.high):raise ValueError('初始关节种子超过模型关节范围，请核对单位和机械臂型号')
    counts=[len(s['poses']) for s in payload['segments']];spec=validate_spec(spec,counts)
    tcp_values=payload['settings']['tcp_pose'];tcp=np.eye(4)
    tcp[:3,:3]=Rotation.from_euler('xyz',tcp_values[3:]).as_matrix();tcp[:3,3]=tcp_values[:3]
    previous=initial.copy();previous_location=None;rows=[];total=sum(counts);running_max=0;total_calls=0
    import time
    solve_started=time.perf_counter()
    phase_seconds={name:0. for name in ('candidate_generation','official_ik','official_fk',
        'redundancy_refinement','endpoint_checks','edge_checks')}
    def timed(name,operation,*args):
        start=time.perf_counter()
        try:return operation(*args)
        finally:phase_seconds[name]+=time.perf_counter()-start
    # Reuse only identical offset tables during THIS run, with exactly the old
    # candidate order. No disk cache, stored IK solution or execution permission.
    candidate_tables={};table_reuse_points=0
    last_progress=time.monotonic()
    def stop():
        if cancel and cancel():raise ValueError('离线逆解已取消，未发送运动')
    for sid,segment in enumerate(payload['segments']):
        for index,item in enumerate(segment['poses']):
            stop();nominal=np.asarray(item['T_base_from_flange'],float)
            point_started=time.perf_counter();point_phases=phase_seconds.copy()
            tolerance=spec['points'].get(f'{sid}:{index}',spec['default'])
            table_key=tuple(float(v) for name in ZERO for v in tolerance[name])
            if table_key not in candidate_tables:candidate_tables[table_key]=timed('candidate_generation',offsets,tolerance)
            else:table_reuse_points+=1
            candidates=candidate_tables[table_key];references=seed_variants(previous,initial,backend.low,backend.high,multiple_seeds,policy)
            edge_start=(np.asarray(rows[-1]['joint_deg']) if rows and rows[-1]['ik_ok'] else initial if not rows else None)
            used=0;fallback=None;winner=None;rejections={};last_code=None;refinement_calls=0
            for delta in candidates:
                stop();target=candidate_matrix(nominal,tcp,delta,spec['position_reference'])
                passing=[];target_references=[(q,'official_seed') for q in references];refined=False
                for reference,reference_kind in target_references:
                    if budget is not None and used>=budget:break
                    stop();used+=1;ret,q=timed('official_ik',backend.solve,reference,target);last_code=ret
                    stop()
                    now=time.monotonic()
                    if progress and now-last_progress>=.25:
                        progress(int(len(rows)*100/max(1,total)),
                            f'⑥逆解 {len(rows)}/{total}；当前段{sid+1}/点{index+1}已调用{used}次；单点最高{max(running_max,used)}次；可取消')
                        last_progress=now
                    if ret!=0:
                        reason='逆解失败，SDK错误码 '+str(ret);rejections[reason]=rejections.get(reason,0)+1;continue
                    q=vector(q,7,'官方IK关节解');fk=timed('official_fk',backend.fk,q)
                    pe=float(np.linalg.norm(fk[:3,3]-target[:3,3])*1000)
                    re=float(np.rad2deg(Rotation.from_matrix(fk[:3,:3].T@target[:3,:3]).magnitude()))
                    if pe>1 or re>.2:
                        reason='FK与候选目标不一致';rejections[reason]=rejections.get(reason,0)+1;continue
                    if policy['enabled'] and not refined and hasattr(backend,'preferred_seed'):
                        refined=True;refinement_calls+=1
                        proposal=timed('redundancy_refinement',backend.preferred_seed,q,target,previous,initial,policy,stop)
                        if proposal is not None and not any(np.allclose(proposal,x,atol=1e-6) for x,_ in target_references):
                            target_references.append((proposal,'weighted_redundancy_refinement'))
                    row={'segment':sid,'index':index,'ik_ok':True,'point_checked':False,'edge_checked':False,
                        'joint_deg':q.tolist(),'nominal_T_base_from_flange':nominal.tolist(),
                        'selected_T_base_from_flange':target.tolist(),'offset_xyz_mm_rpy_deg':list(delta),
                        'position_reference':spec['position_reference'],'tolerance':tolerance,
                        'position_error_mm':pe,'rotation_error_deg':re,'reference_joint_deg':reference.tolist(),
                        'reference_kind':reference_kind,'joint_preference_cost':joints.cost(q,previous,initial,policy),
                        'joint_delta_from_seed_deg':(q-previous).tolist(),'j1_deviation_from_initial_deg':float(q[0]-initial[0])}
                    try:
                        timed('endpoint_checks',joints.check_j1,q,initial,policy)
                        timed('endpoint_checks',backend.check_state,q);row['point_checked']=True
                        if edge_start is None:raise ValueError('上一轨迹点没有IK解，无法检查真实相邻连线；不跨过缺失点判通过')
                        timed('edge_checks',backend.check_edge,edge_start,q);row['edge_checked']=True
                    except Exception as error:
                        reason=str(error);row['reason']=reason;rejections[reason]=rejections.get(reason,0)+1
                        row['failure_stage']='incoming_edge' if row['point_checked'] else 'endpoint'
                        if isinstance(getattr(error,'check_detail',None),dict):row['check_detail']=copy.deepcopy(error.check_detail)
                        if isinstance(getattr(error,'detail',None),dict):row['restriction_collision']=copy.deepcopy(error.detail)
                    stop()
                    # Preserve a usable IK diagnostic, never mislabel a failed edge as passed.
                    rank=(not row['point_checked'],not row['edge_checked'],float(np.sum(np.square(delta))),row['joint_preference_cost'])
                    if fallback is None or rank<fallback[0]:fallback=(rank,row)
                    if row['edge_checked']:passing.append((row['joint_preference_cost'],row))
                if passing:
                    winner=min(passing,key=lambda x:x[0])[1];break
                if budget is not None and used>=budget:break
            stop();sampled_calls=len(candidates)*len(references)+refinement_calls
            stop_reason=('passed_path' if winner is not None else
                'call_budget_reached' if budget is not None and used>=budget and used<sampled_calls else 'sampled_candidates_exhausted')
            row=winner or (fallback[1] if fallback is not None else {'segment':sid,'index':index,'ik_ok':False,
                'point_checked':False,'edge_checked':False,'joint_deg':None,'nominal_T_base_from_flange':nominal.tolist(),
                'selected_T_base_from_flange':None,'offset_xyz_mm_rpy_deg':None,'tolerance':tolerance,
                'reason':('调用预算内未找到通过FK复核的解' if stop_reason=='call_budget_reached' else
                    '本点有限候选和参考种子已遍历，未找到通过FK复核的解')+'；不等于证明所有解分支不可达','last_sdk_code':last_code})
            row.update(ik_calls=used,rejection_counts=rejections,search_budget=budget,
                primary_seed_joint_deg=previous.tolist(),
                primary_seed_source=({'kind':'previous_ik_solution',**previous_location}
                    if previous_location is not None else {'kind':'initial_joint_seed'}),
                candidate_offsets=len(candidates),candidate_reference_combinations=sampled_calls,
                redundancy_refinement_calls=refinement_calls,
                edge_start_source=({'kind':'previous_trajectory_point','segment':rows[-1]['segment'],'index':rows[-1]['index']}
                    if rows else {'kind':'initial_joint_seed'}),
                search_stop_reason=stop_reason,search_is_exhaustive=False,
                solve_seconds=time.perf_counter()-point_started,
                phase_seconds={k:phase_seconds[k]-point_phases[k] for k in phase_seconds})
            if row['ik_ok'] and row['point_checked']:
                previous=np.asarray(row['joint_deg']);previous_location={'segment':sid,'index':index}
            rows.append(row)
            total_calls+=used;running_max=max(running_max,used)
            if progress:
                progress(int(len(rows)*100/max(1,total)),f'⑥逆解 {len(rows)}/{total}；本点IK调用{used}；单点最高{running_max}；累计{total_calls}；'+('路径通过' if row['edge_checked'] else row.get('reason','未通过')))
                last_progress=time.monotonic()
    failures=[{'segment':r['segment'],'index':r['index'],'reason':r.get('reason','路径未检查')} for r in rows if not r['edge_checked']]
    wall=time.perf_counter()-solve_started
    timing={'solve_wall_seconds':wall,'phase_seconds':phase_seconds,
        'other_seconds':max(0.,wall-sum(phase_seconds.values())),
        'candidate_tables_generated':len(candidate_tables),'candidate_table_reuse_points':table_reuse_points,
        'scope':'solve_points wall time only; edge checks include all sampled state checks; FK phase measures official FK calls; no device/network IO'}
    return {'rows':rows,'failures':failures,'points':total,'ik_points':sum(r['ik_ok'] for r in rows),
        'point_checked_points':sum(r['point_checked'] for r in rows),
        'geometric_checks_passed':not failures and bool(rows),'ik_calls':sum(r['ik_calls'] for r in rows),
        'ik_call_statistics':call_statistics(rows),'search_budget':budget,'timing':timing,
        'joint_motion_statistics':joints.statistics(rows,initial,policy),'joint_preference':policy,
        'search_mode':'all_sampled_candidates' if budget is None else 'bounded_calls',
        'constraints':spec,'seed_joint_deg':initial.tolist(),'hardware_authorized':False,'physical_motion_sent':False,
        'seed_note':'第一点使用输入的J1～J7；后续点首选上一通过单点检查的关节角（跨段沿用）。无解或单点失败不更新种子；连线始终检查真实相邻点，不跳过失败点判通过。启用末端优先时，局部加权优化提出种子，再由官方IK/FK和路径检查复核；不是全局最优或J1锁定保证。',
        'tolerance_note':'容差限制候选目标调整量，不是实机跟踪误差；FK数值残差独立列出。采样/调用预算不是全局无解证明。'}
