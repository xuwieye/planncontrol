"""Temporary UDP feedback subscription; no synchronous queries while streaming.

JSON UDP wire angles are integer millidegrees, unlike SDK callback degrees.
The original push configuration is restored, including all custom fields.
"""
import copy
import json
import math
import socket
import struct
import time
from .client import RobotError, check


def decode(packet, receipt=None):
    row=json.loads(packet)
    if row.get('state')!='realtime_arm_joint_state':raise ValueError('不是机械臂主动反馈')
    joints=row.get('joint_status',{});q=joints.get('joint_position')
    def integers(values,n):
        return isinstance(values,list) and len(values)==n and all(type(x) is int for x in values)
    if not integers(q,7):raise ValueError('UDP缺少7轴毫度反馈')
    errors=joints.get('joint_err_code');en=joints.get('joint_en_flag')
    if not integers(errors,7) or not integers(en,7):raise ValueError('UDP缺少关节报警/使能')
    if any(errors):raise RobotError('CANFD关节反馈报警：'+str(errors))
    if any(x!=1 for x in en):raise RobotError('CANFD反馈关节掉使能：'+str(en))
    system=row.get('err')
    if type(system) is int:system=[system]
    if not isinstance(system,list) or not system or any(type(x) is not int for x in system):
        raise ValueError('UDP缺少系统报警字段')
    if any(system):raise RobotError('CANFD系统反馈报警：'+str(system))
    status=row.get('arm_current_status')
    if status is None:raise ValueError('UDP缺少运行状态字段')
    if status not in ('idle','move_through_joint','stop','slow_stop'):
        raise RobotError('CANFD反馈运行状态不兼容（其他运动/停止/暂停/拖动）：'+str(status))
    result={'joint':[x/1000 for x in q],'err':{'err':system},
        '_feedback_monotonic':time.monotonic() if receipt is None else receipt,
        'feedback_source':'controller_udp','arm_current_status':status}
    speeds=joints.get('joint_speed')
    if not integers(speeds,7):raise ValueError('UDP缺少7轴速度，无法验证末点停稳')
    result['joint_speed_deg_s']=[x/100 for x in speeds]
    waypoint=row.get('waypoint',{});position=waypoint.get('position');euler=waypoint.get('euler')
    if integers(position,3) and integers(euler,3):
        result['pose']=[x/1e6 for x in position]+[x/1000 for x in euler]
    return result


def push_request(row):
    from Robotic_Arm.rm_robot_interface import rm_realtime_push_config_t,rm_udp_custom_config_t
    keys=('cycle','enable','port','force_coordinate','ip','custom_config')
    if not all(k in row for k in keys):raise RobotError('无法完整保存原UDP上报配置')
    custom=rm_udp_custom_config_t()
    for name,_ in custom._fields_:
        value=row['custom_config'].get(name)
        if type(value) not in (bool,int):raise RobotError('无法保存原UDP自定义字段：'+name)
        setattr(custom,name,int(value))
    return rm_realtime_push_config_t(**{k:row[k] for k in keys if k!='custom_config'},custom_config=custom)


class UDPFeedback:
    def __init__(self,client):
        self.client=client;self.original=None;self.socket=None;self.restore_needed=False
        self.timestamp_probe_attempts=0
    @staticmethod
    def _timestamp(ancillary):
        for level,kind,data in ancillary:
            if level==socket.SOL_SOCKET and kind==35 and len(data)>=16:
                sec,nsec=struct.unpack('=qq',data[:16]);return sec*1_000_000_000+nsec
        raise ValueError('UDP缺少内核接收时间戳')
    def _prime_timestamps(self):
        # Linux defers enabling the global receive timestamp static key.
        # Until it is active, recvmsg can lazily stamp an already queued skb
        # with the read time. Verify an aged self-datagram BEFORE configuring
        # robot UDP, instead of trusting an arbitrary warmup sleep.
        deadline=time.monotonic()+1
        token=b'cleanbot-timestamp-prime'
        while time.monotonic()<deadline:
            self.timestamp_probe_attempts+=1
            self.socket.sendto(token,self.socket.getsockname())
            time.sleep(.02)
            try:packet,ancillary,flags,source=self.socket.recvmsg(65535,128)
            except socket.timeout:continue
            stamp=self._timestamp(ancillary);age=(time.time_ns()-stamp)/1e9
            if packet==token and .01<=age<=.1:return
        raise RobotError('UDP内核接收时间戳未就绪；未启用机械臂反馈或透传')
    def _set(self,row):
        # rm_set_realtime_push also binds an SDK UDP receiver on this port.
        # Using it with our independent listener crashes SDK 1.1.6. The official
        # JSON setter changes the controller configuration without a local bind.
        names={'hand_state':'hand','plus_base':'rm_plus_base','plus_state':'rm_plus_state'}
        request={'command':'set_realtime_push',**{k:row[k] for k in
            ('cycle','enable','port','force_coordinate','ip')},
            'custom':{names.get(k,k):bool(v) for k,v in row['custom_config'].items()}}
        with socket.create_connection((self.client.config.ip,self.client.config.port),timeout=2) as control:
            control.settimeout(2);control.sendall((json.dumps(request,separators=(',',':'))+'\r\n').encode('ascii'))
            data=b'';deadline=time.monotonic()+2
            while b'\n' not in data:
                if time.monotonic()>deadline:raise RobotError('UDP配置JSON响应超时（结果未确认）')
                part=control.recv(4096)
                if not part:raise RobotError('UDP配置JSON连接提前关闭（结果未确认）')
                data+=part
                if len(data)>65536:raise RobotError('UDP配置响应过长')
            reply=json.loads(data.split(b'\n',1)[0])
            if reply.get('command')!='set_realtime_push' or reply.get('state') is not True:
                raise RobotError('UDP配置JSON未明确成功：'+str(reply))
    def configure_request(self,row):
        """Subclass hook before one temporary configuration write; no device I/O."""
        return row
    def open(self):
        client=self.client
        with client.lock:
            code,original=client.require().rm_get_realtime_push();check(code,'读取原UDP配置')
        push_request(original) # Reject incomplete configuration before changing it.
        self.original=copy.deepcopy(original)
        route=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        try:
            route.connect((client.config.ip,client.config.port));local=route.getsockname()[0]
        finally:route.close()
        self.socket=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        self.socket.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,1<<20)
        # Linux receive timestamps prevent an old queued packet, read after a
        # scheduling stall, from refreshing the native feedback watchdog.
        self.socket.setsockopt(socket.SOL_SOCKET,35,1) # SO_TIMESTAMPNS
        self.socket.bind((local,0));self.socket.settimeout(.02)
        self._prime_timestamps()
        row=copy.deepcopy(original)
        row.update(cycle=1,enable=True,ip=local,port=self.socket.getsockname()[1]) # 1 x 5ms.
        row['custom_config'].update(joint_speed=1,arm_current_status=1)
        row=self.configure_request(row)
        self.restore_needed=True # Even a setter timeout has an unknown outcome.
        self._set(row)
        return self
    def read(self):
        packet,ancillary,flags,source=self.socket.recvmsg(65535,128)
        if source[0]!=self.client.config.ip:return None
        stamp=self._timestamp(ancillary)
        age=(time.time_ns()-stamp)/1e9
        if not math.isfinite(age) or age<-.01:raise RobotError('UDP接收时钟异常，拒绝继续透传')
        if age>.1:return None # Drain stale backlog; never refresh its watchdog.
        try:return decode(packet,time.monotonic()-max(0,age))
        except (ValueError,TypeError,AttributeError):
            # Configuration changes may leave old-format datagrams queued.
            # Incomplete packets never refresh the watchdog or ready flag.
            return None
    def close(self):
        try:
            if self.restore_needed:
                self._set(self.original)
                self.restore_needed=False
        finally:
            if self.socket:self.socket.close();self.socket=None
