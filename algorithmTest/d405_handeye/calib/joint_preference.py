"""Seven-axis redundancy preference; task geometry and safety checks remain separate."""
import copy
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

DEFAULT={'enabled':True,'weights':[4096.,1024.,256.,64.,16.,4.,1.],
         'j1_anchor_weight':16.,'j1_max_deviation_deg':None}


def validate(value=None):
    if value is None:return copy.deepcopy(DEFAULT)
    if not isinstance(value,dict) or set(value)!=set(DEFAULT):raise ValueError('关节优先配置字段不完整')
    if type(value['enabled']) is not bool:raise ValueError('关节优先开关必须为布尔值')
    weights=value['weights']
    if not isinstance(weights,(list,tuple)) or len(weights)!=7:raise ValueError('需要J1～J7七个权重')
    def number(v,lo,hi,label):
        if isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,float,np.number)) or not np.isfinite(v) or not lo<=v<=hi:
            raise ValueError(label+'数值越界或非有限数')
        return float(v)
    weights=[number(v,.001,1e8,'关节权重') for v in weights]
    anchor=number(value['j1_anchor_weight'],0,1e4,'J1锚定权重')
    band=value['j1_max_deviation_deg']
    if band is not None:band=number(band,0,180,'J1偏移上限')
    return {'enabled':value['enabled'],'weights':weights,'j1_anchor_weight':anchor,'j1_max_deviation_deg':band}


def cost(q,previous,initial,policy):
    delta=np.asarray(q)-previous
    if not policy['enabled']:return float(delta@delta)
    # Angles are bounded physical joint coordinates; wrapping a difference by
    # 360 degrees could hide a forbidden journey across a joint stop.
    w=np.asarray(policy['weights'])
    return float(np.sum(w*delta**2)+w[0]*policy['j1_anchor_weight']*(q[0]-initial[0])**2)


def check_j1(q,initial,policy):
    band=policy['j1_max_deviation_deg']
    if policy['enabled'] and band is not None and abs(q[0]-initial[0])>band+1e-5:
        raise ValueError(f'J1偏移{q[0]-initial[0]:+.3f}°超过配置±{band:g}°（相对输入种子{initial[0]:.3f}°）')


def refine_seed(arm,q,target,previous,initial,policy,low,high,stop):
    """Equality-constrained local null-space optimization, returned as an IK seed.

    Local URDF FK proposes a seed only. Official IK/FK, endpoint and incoming
    edge checks in the caller must accept it before it can replace any result.
    """
    if not policy['enabled']:return None
    low=np.deg2rad(np.asarray(low)+3.20001);high=np.deg2rad(np.asarray(high)-3.20001)
    band=policy['j1_max_deviation_deg']
    if band is not None:
        low[0]=max(low[0],np.deg2rad(initial[0]-band))
        high[0]=min(high[0],np.deg2rad(initial[0]+band))
    if np.any(low>high):return None
    weights=np.asarray(policy['weights']);scale=max(weights.max(),weights[0]*policy['j1_anchor_weight'],1)
    prev=np.deg2rad(previous);anchor=np.deg2rad(initial[0])
    def objective(x):
        stop();d=x-prev
        return float((np.sum(weights*d*d)+weights[0]*policy['j1_anchor_weight']*(x[0]-anchor)**2)/scale)
    def gradient(x):
        g=2*weights*(x-prev);g[0]+=2*weights[0]*policy['j1_anchor_weight']*(x[0]-anchor)
        return g/scale
    def equality(x):
        stop();matrix=arm.fk(x)
        return np.r_[matrix[:3,3]-target[:3,3],
            Rotation.from_matrix(target[:3,:3].T@matrix[:3,:3]).as_rotvec()]
    x0=np.clip(np.deg2rad(q),low,high)
    result=minimize(objective,x0,jac=gradient,method='SLSQP',bounds=list(zip(low,high)),
        constraints=[{'type':'eq','fun':equality}],options={'maxiter':40,'ftol':1e-11})
    stop();residual=equality(result.x)
    if np.linalg.norm(residual[:3])>1e-5 or np.linalg.norm(residual[3:])>1e-4:return None
    candidate=np.rad2deg(result.x)
    return candidate if cost(candidate,previous,initial,policy)<cost(q,previous,initial,policy)-1e-6 else None


def statistics(rows,initial,policy):
    previous=np.asarray(initial,float);travel=np.zeros(7);largest=np.zeros(7);deviation=0.;count=0
    for row in rows:
        if not row.get('ik_ok') or not row.get('point_checked'):continue
        q=np.asarray(row['joint_deg']);delta=np.abs(q-previous)
        travel+=delta;largest=np.maximum(largest,delta);deviation=max(deviation,abs(q[0]-initial[0]));previous=q;count+=1
    return {'policy':copy.deepcopy(policy),'accepted_endpoints':count,'total_travel_deg':travel.tolist(),
        'max_step_deg':largest.tolist(),'j1_max_deviation_from_seed_deg':float(deviation),
        'note':'统计含输入种子到第一点；有失败缺口时不表示已通过的完整运动路径。权重为软偏好，不保证全局最优或J1完全不动。'}
