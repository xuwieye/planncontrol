"""Borrow the application's existing SDK handle; never create/delete a robot connection."""
from .client import RealManClient, RobotError


class SharedConnectionClient(RealManClient):
    def __init__(self,config,owner,info):
        def forbidden(*_a,**_kw):
            raise RobotError('共享连接禁止创建第二个SDK客户端；请在①连接')
        super().__init__(config,factory=forbidden,probe=forbidden)
        self.owner=owner;self.cached_info=dict(info);self.lock=owner._lock

    def connect(self):
        with self.lock:
            if not self.owner.connected:
                raise RobotError('请先在①连接；⑦⑧不重新连接控制器')
            info=self.cached_info
            if (info.get('arm_dof')!=self.config.dof or info.get('arm_model')!=self.config.expected_model
                or (self.config.expected_force_type and info.get('force_type')!=self.config.expected_force_type)):
                raise RobotError('①连接的机械臂型号/轴数/力传感器与执行配置不符；不可执行')
            if self.owner.address!=f'{self.config.ip}:{self.config.port}':
                raise RobotError('①连接地址与⑦⑧不一致')
            self.arm=self.owner._arm;self.info=info
            from robot.arm_client import rm_inverse_kinematics_params_t
            self.params_type=rm_inverse_kinematics_params_t
            return info

    def require(self):
        if self.arm is None or not self.owner.connected or self.owner._arm is not self.arm:
            raise RobotError('共享句柄已断开或更换；请在①确认连接后重新预检')
        return self.arm

    def disconnect(self):
        if self.motion_lock.locked():
            raise RobotError('运动任务未结束，不能释放执行引用')
        self.arm=None;self.info=None
