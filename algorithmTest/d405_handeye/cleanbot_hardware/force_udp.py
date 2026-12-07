"""Tool-frame compensated UDP feedback for Force_Position_Move, no TCP polling."""
import json
import math
import time
from .client import RobotError
from .canfd_feedback import UDPFeedback,decode as decode_joint


def decode(packet,receipt=None):
    row=json.loads(packet)
    status=row.get('arm_current_status')
    if status=='move_through_joint':raise RobotError('力位透传反馈出现普通关节透传，拒绝混用')
    converted=dict(row)
    if status=='move_through_force_pose':converted['arm_current_status']='move_through_joint'
    result=decode_joint(json.dumps(converted),receipt)
    result['arm_current_status']=status
    force=row.get('six_force_sensor',{})
    if type(force.get('coordinate')) is not int or force['coordinate']!=2:
        raise ValueError('力位透传需要coordinate=2工具坐标外力反馈')
    wrench=force.get('zero_force');raw=force.get('force')
    if not isinstance(wrench,list) or len(wrench)!=6 or any(type(v) is not int for v in wrench):
        raise ValueError('UDP缺少工具坐标下补偿后的六维力，不能以零代替')
    if not isinstance(raw,list) or len(raw)!=6 or any(type(v) is not int for v in raw):
        raise ValueError('UDP缺少六维原始力')
    if 'pose' not in result:raise ValueError('力位透传反馈缺少TCP位姿')
    result.update(force={'tool_zero_force_data':[v/1000. for v in wrench],
        'force_data':[v/1000. for v in raw]},force_coordinate=2,
        feedback_source='controller_udp_force',_feedback_monotonic=time.monotonic() if receipt is None else receipt)
    return result


class ForceUDPFeedback(UDPFeedback):
    def configure_request(self,row):
        row['force_coordinate']=2
        return row

    def read(self):
        packet,ancillary,flags,source=self.socket.recvmsg(65535,128)
        if source[0]!=self.client.config.ip:return None
        stamp=self._timestamp(ancillary);age=(time.time_ns()-stamp)/1e9
        if not math.isfinite(age) or age<-.01:raise RobotError('力位UDP接收时钟异常')
        if age>.1:return None
        try:return decode(packet,time.monotonic()-max(0,age))
        except (ValueError,TypeError,AttributeError):return None
