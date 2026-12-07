"""Chunked offline FK for force-reference poses; no audit, cache or device I/O."""
import numpy as np
from scipy.spatial.transform import Rotation
from .client import RobotError

CHUNK_SIZE=4096


def _rigid(value,label):
    raw=np.asarray(value)
    if raw.dtype.kind not in 'fiu' or raw.shape!=(4,4):raise ValueError(label+'须为有限刚体4×4矩阵')
    matrix=np.array(raw,dtype=float,copy=True)
    if (not np.isfinite(matrix).all() or not np.allclose(matrix[3],[0.,0.,0.,1.],atol=1e-8,rtol=0)
            or not np.allclose(matrix[:3,:3].T@matrix[:3,:3],np.eye(3),atol=1e-7,rtol=0)
            or not np.isclose(np.linalg.det(matrix[:3,:3]),1.,atol=1e-7,rtol=0)):
        raise ValueError(label+'须为有限刚体4×4矩阵')
    return matrix


def _steps(model):
    if not hasattr(model,'steps'):return None
    source=model.steps
    if not isinstance(source,(list,tuple)) or len(source)!=8:
        raise ValueError('批量FK模型须包含J1～J7活动关节及J8固定关节')
    result=[]
    for index,step in enumerate(source):
        if not isinstance(step,(list,tuple)) or len(step)!=3:raise ValueError('FK模型关节格式无效')
        origin,axis,active=step
        if not isinstance(active,(bool,np.bool_)) or bool(active)!=(index<7):
            raise ValueError('FK模型须为前七轴活动、末轴固定')
        origin=_rigid(origin,'FK关节原点')
        raw=np.asarray(axis)
        if raw.dtype.kind not in 'fiu' or raw.shape!=(3,):raise ValueError('FK关节轴须为有限三维向量')
        axis=np.array(raw,dtype=float,copy=True)
        if not np.isfinite(axis).all() or (active and np.linalg.norm(axis)<=0):
            raise ValueError('FK活动关节轴须为有限非零向量')
        result.append((origin,axis,bool(active)))
    return result


def reference_poses(samples,model,tcp,cancel):
    """Return contiguous float32 TCP XYZ metres / XYZ Euler radians.

    An Arm's eight frozen origin/axis/active steps use batched rigid transforms.
    Models without steps retain their scalar ``fk(q_rad)`` contract for fakes.
    J8 is applied as a fixed transform, followed by the complete flange→TCP
    transform, including arbitrary TCP translation and rotation.
    """
    raw=np.asarray(samples)
    if raw.dtype.kind not in 'fiu' or raw.ndim!=2 or raw.shape[1]!=7 or len(raw)==0:
        raise ValueError('TCP参考需要有限数值[N,7]关节角，单位为度')
    if not np.isfinite(raw).all():raise ValueError('TCP参考关节角包含非有限值')
    if cancel is not None and not callable(cancel):raise ValueError('取消检查须可调用')
    if not callable(getattr(model,'fk',None)):raise ValueError('FK模型缺少fk方法')
    tcp=_rigid(tcp,'刷头TCP');steps=_steps(model)
    def stopped():
        if cancel is not None and cancel():raise RobotError('TCP参考生成已取消，未发送')
    stopped();poses=np.empty((len(raw),6),dtype=np.float32)
    if steps is None:
        for index,joint in enumerate(raw):
            if index%64==0:stopped()
            matrix=_rigid(model.fk(np.deg2rad(joint)),'FK结果')@tcp
            poses[index,:3]=matrix[:3,3]
            poses[index,3:]=Rotation.from_matrix(matrix[:3,:3]).as_euler('xyz')
    else:
        for start in range(0,len(raw),CHUNK_SIZE):
            # Keep scalar np.deg2rad's input-dtype rounding (CANFD samples are
            # float32), then perform the same float64 matrix arithmetic as Arm.
            stopped();q=np.asarray(np.deg2rad(raw[start:start+CHUNK_SIZE]),dtype=float);count=len(q)
            rotations=np.broadcast_to(np.eye(3),(count,3,3)).copy()
            positions=np.zeros((count,3))
            for index,(origin,axis,active) in enumerate(steps):
                positions+=np.einsum('nij,j->ni',rotations,origin[:3,3])
                rotations=rotations@origin[:3,:3]
                if active:rotations=rotations@Rotation.from_rotvec(q[:,index,None]*axis).as_matrix()
            positions+=np.einsum('nij,j->ni',rotations,tcp[:3,3])
            rotations=rotations@tcp[:3,:3]
            poses[start:start+count,:3]=positions
            poses[start:start+count,3:]=Rotation.from_matrix(rotations).as_euler('xyz')
    stopped()
    if not np.isfinite(poses).all():raise ValueError('TCP参考超出float32有限范围')
    return np.ascontiguousarray(poses)
