"""Read-only visual geometry and timestamped feedback cache. No SDK or control API."""
import hashlib
import json
import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from .offline_kinematics import Arm


class FeedbackCache:
    def __init__(self,clock=time.monotonic,timeout_s=1.):
        self.clock=clock;self.timeout_s=timeout_s;self.connected=False;self.q=None;self.sample_time=None;self.source=''
        self.error='';self.sequence=0
        self.connected_at=None

    def set_connected(self,connected):
        if bool(connected)!=self.connected:
            self.connected=bool(connected);self.sample_time=None;self.error='';self.sequence+=1
            self.connected_at=self.clock() if connected else None

    def accept(self,state,source):
        if not self.connected:return False
        try:
            values=state['joint'];stamp=state['_feedback_monotonic']
            if (not isinstance(values,(list,tuple)) or len(values)!=7 or
                    any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in values)):
                raise ValueError('关节反馈必须为7个有限角度值')
            if isinstance(stamp,bool) or not isinstance(stamp,(int,float)) or not math.isfinite(stamp):raise ValueError('反馈采样时间无效')
            if stamp>self.clock()+.05:raise ValueError('反馈采样时间超前')
            if self.connected_at is not None and stamp<self.connected_at:return False
            if self.sample_time is not None and stamp<=self.sample_time:return False
        except (KeyError,TypeError,ValueError) as error:
            self.error='反馈无效：'+str(error);return False
        self.q=np.asarray(values,float);self.sample_time=float(stamp);self.source=source;self.error='';self.sequence+=1
        return True

    def status(self):
        age=None if self.sample_time is None else max(0.,self.clock()-self.sample_time)
        if not self.connected:return 'disconnected',age
        if self.error:return 'failed',age
        if age is None:return 'waiting',age
        return ('live' if age<=self.timeout_s else 'stale'),age


def cylinder(radius,z0,z1,sides=12):
    angle=np.arange(sides)*2*np.pi/sides;ring=np.c_[np.cos(angle)*radius,np.sin(angle)*radius]
    a=np.c_[ring,np.full(sides,z0)];b=np.c_[ring,np.full(sides,z1)];tri=[]
    for i in range(sides):
        j=(i+1)%sides;tri.extend([[a[i],a[j],b[j]],[a[i],b[j],b[i]],[[0,0,z0],a[j],a[i]],[[0,0,z1],b[i],b[j]]])
    return np.asarray(tri,float)


class LiveModel:
    def __init__(self,urdf,asset=None):
        self.urdf=Path(urdf);self.arm=Arm(self.urdf)
        root=ET.fromstring(self.urdf.read_bytes());self.children=[root.find(f"joint[@name='J{i}']/child").get('link') for i in range(1,9)]
        joints={j.get('name'):j for j in root.findall('joint')};self.base=joints['J1'].find('parent').get('link')
        asset=Path(asset) if asset else Path(__file__).resolve().parents[1]/'viewer_assets/robot_meshes.json'
        data=json.loads(asset.read_text(encoding='utf-8'))
        if data.get('schema')!='cleanbot.visual_meshes.v1' or data.get('urdf_sha256')!=hashlib.sha256(self.urdf.read_bytes()).hexdigest():
            raise ValueError('显示网格与当前URDF不匹配；不显示其他型号姿态')
        self.meshes={}
        for link in root.findall('link'):
            visual=link.find('visual')
            if visual is None or visual.find('geometry/mesh') is None:continue
            name=Path(visual.find('geometry/mesh').get('filename')).stem;mesh=data['meshes'][name]
            points=np.asarray(mesh['vertices'],float);faces=np.asarray(mesh['faces'],int)
            origin=visual.find('origin');xyz=np.fromstring(origin.get('xyz','0 0 0'),sep=' ');rpy=np.fromstring(origin.get('rpy','0 0 0'),sep=' ')
            scale=np.fromstring(visual.find('geometry/mesh').get('scale','1 1 1'),sep=' ')
            points=points*scale@Rotation.from_euler('xyz',rpy).as_matrix().T+xyz
            self.meshes[link.get('name')]=points[faces]

    def tcp_linear_speed(self,joint_deg,joint_speed_deg_s,tcp):
        """Estimate TCP speed in mm/s from the encoder angles and velocities."""
        _,_,_,jacobian,_=self.arm.fk(np.deg2rad(joint_deg),jacobian=True,tool=tcp)
        return 1000.*float(np.linalg.norm(jacobian@np.deg2rad(joint_speed_deg_s)))

    def geometry(self,q,tcp_mm_deg,tool):
        q=np.deg2rad(np.asarray(q,float));t=np.eye(4);transforms={self.base:t.copy()};chain=[np.zeros(3)]
        for i,(origin,axis,active) in enumerate(self.arm.steps):
            t=t@origin
            if active:
                r=np.eye(4);r[:3,:3]=Rotation.from_rotvec(axis*q[i]).as_matrix();t=t@r
            transforms[self.children[i]]=t.copy();chain.append(t[:3,3].copy())
        flange=t.copy();tcp=np.eye(4);tcp[:3,3]=np.asarray(tcp_mm_deg[:3])/1000
        tcp[:3,:3]=Rotation.from_euler('xyz',tcp_mm_deg[3:],degrees=True).as_matrix();tip=flange@tcp
        triangles=[];colors=[]
        for name,mesh in self.meshes.items():
            transform=transforms[name];triangles.append(mesh@transform[:3,:3].T+transform[:3,3]);colors.extend([[190,205,223]]*len(mesh))
        from .tool_model import tool_cylinders
        shaft,cap=[cylinder(radius,start,end) for _,start,end,radius in tool_cylinders(tool)]
        for mesh,color in ((shaft,[245,186,66]),(cap,[78,209,180])):
            triangles.append(mesh@flange[:3,:3].T+flange[:3,3]);colors.extend([color]*len(mesh))
        return {'triangles':np.concatenate(triangles),'colors':np.asarray(colors,float),'flange':flange,'tcp':tip,'chain':np.asarray(chain)}

    def planned_points(self,program,tcp_mm_deg,role='tcp'):
        """Forward-kinematics display only. Never applies Base/handeye compensation or solves IK."""
        tcp=np.eye(4);tcp[:3,3]=np.asarray(tcp_mm_deg[:3])/1000
        tcp[:3,:3]=Rotation.from_euler('xyz',tcp_mm_deg[3:],degrees=True).as_matrix()
        points=[]
        for phase in program['phases']:
            for index,q in enumerate(phase['waypoints_deg']):
                flange=self.arm.fk(np.deg2rad(q));pose=flange@tcp if role=='tcp' else flange
                points.append({'id':len(points)+1,'phase':phase['name'],'index':index,
                    'xyz':pose[:3,3].copy(),'pose':pose,'flange_pose':flange,'joint_deg':list(q)})
        return points
