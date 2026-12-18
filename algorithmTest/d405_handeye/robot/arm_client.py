# -*- coding: utf-8 -*-
"""机械臂 SDK 封装层 —— 全工程**唯一** ``import Robotic_Arm`` 的地方。

来源：``../handeye/robot/arm_client.py``（其来源是 ``../realmanTest/robot/arm_client.py``，
两条链路均已在真机上验证过）。除连接 / 电源 / 状态 / 拖动示教 / 工具系等基础能力外，
还带三件标定需要的东西（② 采集、③ 求解接线时用）：

* :meth:`ArmClient.ensure_zero_tool_frame` —— 切到全零 TCP（法兰），标定期间必须用它
* :meth:`ArmClient.wait_until_settled` —— 停稳判定（P3 采集每个点位都要用）
* :meth:`ArmClient.joint_limit_violations` —— 关节限位预检

设计约定
    * **不含任何 Qt 依赖**，可以脱离界面单独在脚本里用
    * 所有公开方法出错时抛 :class:`RobotError`，不向外返回裸错误码
    * 单位保持 SDK 原样：关节角 °、位置 m、姿态 rad。
      界面要的 mm / ° 由 ``utils.units`` 在 UI 层转换，本层绝不掺和
    * 所有公开方法用同一个 ``threading.RLock`` 串行化。SDK 的 C 层虽然对
      socket 加了锁，但 Python 侧并发调用同一个 handle 仍会碰到共享解析状态，
      加锁最稳妥。

关于锁的代价
    ``rm_movej(block=1)`` 这类阻塞调用执行期间会一直占着锁，
    于是 :class:`~robot.state_poller.StatePoller` 会被挡在锁外，
    界面在运动过程中刷新的是运动开始前的状态。
    如果以后要求运动过程中也实时刷新，改用 UDP 主动上报
    （``rm_set_realtime_push`` + ``rm_realtime_arm_state_call_back``）。
"""

from __future__ import annotations

import math
import socket
import sys
import threading
import time
from typing import Callable

import config

# SDK 缺失时不要让整个程序起不来：先记下原因，真正调 connect() 时再报清楚
_SDK_IMPORT_ERROR: Exception | None = None
try:
    from Robotic_Arm.rm_robot_interface import (
        RoboticArm,
        rm_frame_t,
        rm_inverse_kinematics_params_t,
        rm_send_project_t,
        rm_thread_mode_e,
    )
except ImportError as _exc:  # pragma: no cover - 只在没装 SDK 的机器上走到
    RoboticArm = None  # type: ignore[assignment]
    rm_frame_t = None  # type: ignore[assignment]
    rm_inverse_kinematics_params_t = None  # type: ignore[assignment]
    rm_send_project_t = None  # type: ignore[assignment]
    rm_thread_mode_e = None  # type: ignore[assignment]
    _SDK_IMPORT_ERROR = _exc

#: 命令响应超时（毫秒）。SDK 默认为 500，太小会在网络抖动时误报超时
DEFAULT_TIMEOUT_MS = 500

#: 连接前的 TCP 预检超时（秒）。同网段可达时通常 <10ms，2s 已经非常宽裕
PRECHECK_TIMEOUT_S = 2.0

#: 上电后轮询使能状态的最长等待时间（秒）与轮询间隔（秒）
_POWER_ON_TIMEOUT_S = 3.0
_POWER_ON_POLL_S = 0.2

#: 标定期间使用的零工具系名称（全零 TCP = 法兰中心，没有工具偏置）
ZERO_TOOL_FRAME_NAME = "flange0"

#: 标定用零工具系的错误码：控制器里已经存在同名工具系时重复创建会报错，
#: 这时直接切过去就行，不当成失败
_ERR_FRAME_EXISTS = (1,)

#: 控制器代数显示名
CONTROLLER_GENERATIONS = {3: "三代", 4: "四代"}

#: 力传感器型号中代表「六维力」的取值（rm_robot_info_t.force_type）
FORCE_TYPE_SIX_AXIS = ("6F", "6FB", "6FB-V")

#: 控制器上报笛卡尔位姿的**量化步进**（2026-09-28 从历史样本实测归纳）：
#: 所有样本的 rpy 都是 1e-3 rad 的整数倍、xyz 都是 1e-6 m 的整数倍，
#: 而关节角未量化（带浮点尾数）。停稳判定必须知道自己「看不到更细」：
#: 相邻两拍的读数差若只是一个台阶，那是量化抖动、不是运动（见 wait_until_settled）。
POSE_ANGLE_QUANTUM_RAD = 1e-3   # ≈0.0573°：姿态角上报的最小步进
POSE_POSITION_QUANTUM_M = 1e-6  # 1μm：位置上报的最小步进

#: 停稳判定里「严重超阈」的倍数：单拍超过容差这么多倍时不再赦免，立即清零
_SETTLE_SEVERE_FACTOR = 10.0

#: 停稳判定里「孤立尖峰」的最大长度（连续坏拍数）：更长的坏拍段按真实运动处理
_SETTLE_SPIKE_MAX_SAMPLES = 3

#: SDK 错误码 → 中文含义。通信类故障（-1/-2）最容易把排查方向带偏：
#: 带上这句，界面上一眼能分清「命令没发出去」和「控制器没回」
SDK_CODE_HINTS = {
    -1: "数据发送失败（通信层）：命令没发出去 —— 检查链路或断开重连",
    -2: "数据接收失败/超时：发出去了但控制器没回复",
    -3: "返回数据解析失败：固件与 SDK 版本可能不匹配",
}


def controller_generation(version: int | None) -> str:
    """把 ``robot_controller_version`` 数字转成显示名。"""
    if version is None:
        return "--"
    return CONTROLLER_GENERATIONS.get(version, f"未知({version})")


def is_six_axis_force(force_type: str | None) -> bool:
    """判断是否为六维力版本（拖动示教的复合模式需要）。"""
    return force_type in FORCE_TYPE_SIX_AXIS


def _wrap_pi(angle: float) -> float:
    """把角度差折进 ``(-π, π]``：跨 ±180° 的小步不会被算成 ~2π 的假尖峰。

    位姿里的 rx/ry/rz 是欧拉角：±π 附近同一物理姿态的两种表示相差 2π。
    直接相减会让「贴着 ±180° 的微动」变成天文数字的角速度（停稳判定会因此
    永远超时），所以差分前先折一次。
    """
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class RobotError(RuntimeError):
    """机械臂操作失败。

    :param message: 人类可读的失败描述，会直接显示到日志面板
    :param code: SDK 返回的错误码；``None`` 表示不是 SDK 报的错
    """

    def __init__(self, message: str, code: int | None = None) -> None:
        super().__init__(message if code is None else f"{message}（错误码 {code}）")
        self.message = message
        self.code = code


def precheck_tcp(ip: str, port: int, timeout_s: float = PRECHECK_TIMEOUT_S) -> None:
    """在调用 SDK 之前先确认 TCP 能通。

    .. warning::
       **这一步不是多此一举。**
       实测 SDK 的 ``rm_create_robot_arm`` 在目标不可达时（机械臂断电、网线没插、
       IP 填错）会**直接干掉整个进程**：不抛异常、``faulthandler`` 也拿不到栈，
       因为崩在 C 层。而这种情况恰恰是用户最常见的操作失误。
       用一次纯 Python 的 TCP 连接拦在前面，就能把一个致命崩溃
       变成一条干净的报错信息。

    :raises RobotError: TCP 连不上
    """
    try:
        with socket.create_connection((ip, port), timeout=timeout_s):
            pass
    except OSError as exc:
        raise RobotError(
            f"无法连接到 {ip}:{port}（{exc}）。"
            "请检查：机械臂是否已开机、网线是否插好、电脑 IP 是否与机械臂同网段"
        ) from exc


def sdk_available() -> bool:
    """``robotic-arm`` SDK 是否能 import。界面启动时用它给提示。"""
    return RoboticArm is not None


def sdk_error() -> str:
    """SDK 缺失时的原因（已安装则为空串）。"""
    return "" if _SDK_IMPORT_ERROR is None else str(_SDK_IMPORT_ERROR)


class ArmClient:
    """睿尔曼机械臂的连接、电源与状态访问。

    典型用法::

        client = ArmClient()
        info = client.connect(config.ROBOT_IP, config.ROBOT_PORT)   # 默认值见 config.py
        print(info["arm_model"], client.power_state())
        state = client.get_state()
        client.disconnect()
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._arm: RoboticArm | None = None
        self._address = ""
        self._dof = 0
        #: 诊断日志出口：界面接上它 → 直接进日志面板；没接就打到 stderr。
        #: 排查「读取当前工具坐标系 错误码 -1」这类通信层问题时全靠它对齐时间线
        self.on_log: Callable[[str, str], None] | None = None
        #: 最近一次 wait_until_settled 的统计（峰值速度/清零次数/生效容差…）：
        #: 超时的报错文案与会话复盘会用到；没跑过为 None
        self.last_settle_stats: dict | None = None

    # ================================================================ 连接
    @property
    def connected(self) -> bool:
        """是否已持有有效句柄。"""
        return self._arm is not None

    @property
    def address(self) -> str:
        """当前连接的 ``ip:port``，未连接时为空串。"""
        return self._address

    @property
    def dof(self) -> int:
        """机械臂自由度。连接前为 0。"""
        return self._dof

    def connect(self, ip: str, port: int = config.ROBOT_PORT) -> dict:
        """建立连接并读取机械臂信息。

        :returns: ``rm_get_robot_info()`` 的字典，含 ``arm_dof`` / ``arm_model`` /
                  ``force_type`` / ``robot_controller_version``
        :raises RobotError: 连接失败，或控制器未返回机械臂信息
        """
        with self._lock:
            if self._arm is not None:
                self.disconnect()

            if RoboticArm is None:
                raise RobotError(
                    "未安装睿尔曼机械臂 SDK（robotic-arm），无法连接。"
                    f"　导入失败原因：{sdk_error()}"
                )

            # 必须先于 SDK 调用：目标不可达时 SDK 会让进程直接崩掉
            precheck_tcp(ip, port)
            self._diag("INFO", f"TCP 预检通过 → 创建 SDK 句柄（线程 {self._where()}）")

            arm = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
            arm.rm_set_timeout(DEFAULT_TIMEOUT_MS)
            try:  # C 层日志落盘：通信类故障（发送/接收失败）它比 Python 侧记得细
                config.LOG_DIR.mkdir(parents=True, exist_ok=True)
                arm.rm_set_log_save(str(config.LOG_DIR / "rm_sdk.log"))
            except Exception:  # noqa: BLE001 - 个别版本没有该接口，没有就算了
                pass

            handle = arm.rm_create_robot_arm(ip, port)
            # 连接失败时 SDK 返回 id == -1 的句柄，不会抛异常，必须自己判
            if handle is None or handle.id == -1:
                arm.rm_delete_robot_arm()
                raise RobotError(
                    f"连接到 {ip}:{port} 失败，控制器未返回有效句柄。"
                    "请确认端口号（默认 8080）以及机械臂是否处于可连接状态",
                    -1,
                )

            self._arm = arm
            self._address = f"{ip}:{port}"

            ret, info = arm.rm_get_robot_info()
            if ret != 0:
                # 拿不到信息不算致命，但要让调用方知道
                raise RobotError("读取机械臂信息", ret)

            info = dict(info)
            self._dof = int(info.get("arm_dof") or 0)
            self._diag("INFO", f"连接成功 · 句柄 id={handle.id} · "
                               f"型号={info.get('arm_model')} · {self._dof} 轴 · "
                               f"控制器代数={info.get('robot_controller_version')}")
            return info

    def disconnect(self) -> None:
        """断开连接。未连接时直接返回，不报错。

        删除句柄必须在锁内执行：否则工作线程可能正拿着同一个 handle 在调 SDK，
        句柄被释放后会直接崩在 C 层。
        """
        with self._lock:
            arm = self._arm
            self._arm = None
            self._address = ""
            self._dof = 0
            if arm is not None:
                arm.rm_delete_robot_arm()

    # ================================================================ 电源
    def power_state(self) -> int:
        """读取整臂电源状态：``1`` 上电，``0`` 断电。"""
        with self._lock:
            self._require()
            ret, power = self._arm.rm_get_arm_power_state()
            self._check(ret, "查询上电状态")
            return power

    def power_on(self, timeout_s: float = _POWER_ON_TIMEOUT_S) -> bool:
        """上电并**等待使能真正生效**。

        控制器返回成功不代表关节已使能，所以这里回读确认；
        否则用户会以为上电了却动不了。

        :returns: ``True`` 表示本次真的下发并完成了上电；
                  ``False`` 表示机械臂本来就是上电状态，**没有下发任何指令**。
                  调用方必须区分这两种情况，否则用户会看到「已上电」
                  却分不清是自己的操作生效了还是本来就如此。
        """
        with self._lock:
            self._require()
            if self.power_state() == 1:
                return False

            self._check(self._arm.rm_set_arm_power(1), "机械臂上电")

            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                time.sleep(_POWER_ON_POLL_S)
                if self.power_state() == 1:
                    return True

            raise RobotError("机械臂上电后等待使能超时，请检查是否有报警或急停未复位")

    def power_off(self) -> bool:
        """下电。下电后机械臂失去刚度，调用前应确认处于安全姿态。

        :returns: ``True`` 表示本次真的下发并完成下电；
                  ``False`` 表示机械臂本来就是断电状态，**没有下发任何指令**。
        """
        with self._lock:
            self._require()
            if self.power_state() == 0:
                return False
            self._check(self._arm.rm_set_arm_power(0), "机械臂下电")
            return True

    # ================================================================ 状态
    def get_state(self) -> dict:
        """读取当前关节角、末端位姿与报警码。

        :returns: 形如::

            {
                "joint": [7 个关节角, 单位 °],
                "pose":  [x, y, z(米), rx, ry, rz(弧度)],
                "alarm": ["非零报警码", ...],   # 无报警时为空列表
            }

        .. note::
           SDK 在无报警时仍会返回 ``err_len=1`` 且内容为 ``'0'``，
           这里已经过滤掉，``alarm`` 为空列表就代表真的没有报警。
        """
        with self._lock:
            self._require()
            ret, state = self._arm.rm_get_current_arm_state()
            self._check(ret, "读取机械臂状态")
            sample_time=time.monotonic()

            joints = list(state["joint"])
            pose = list(state["pose"])
            raw_alarms = (state.get("err") or {}).get("err", [])

        alarms = [str(code) for code in raw_alarms if str(code) not in ("0", "")]
        return {"joint": joints, "pose": pose, "alarm": alarms,"_feedback_monotonic":sample_time}

    def clear_system_err(self) -> None:
        """清除控制器系统错误。"""
        with self._lock:
            self._require()
            self._check(self._arm.rm_clear_system_err(), "清除系统错误")

    # ======================================================== 官方仿真/在线工程
    def run_mode(self) -> int:
        """读取控制器运行模式：``0`` 仿真，``1`` 真实。

        位姿轨迹导入工具在任何运动命令前都会回读本值。这样即使网页示教器
        左上角仍停在“真实”，也不会因为界面状态看错而把测试轨迹发给实体机械臂。
        """
        with self._lock:
            self._require()
            ret, mode = self._arm.rm_get_arm_run_mode()
            self._check(ret, "读取真实/仿真模式")
            mode = int(mode)
            if mode not in (0, 1):
                raise RobotError(f"控制器返回未知运行模式 {mode}")
            return mode

    def set_run_mode(self, mode: int) -> None:
        """设置并回读运行模式；``0`` 仿真，``1`` 真实。

        本接口只负责模式切换，不会运动。调用者若准备执行测试轨迹，仍必须在
        每次运动之前调用 :meth:`run_mode` 并确认结果为 ``0``。
        """
        mode = int(mode)
        if mode not in (0, 1):
            raise RobotError("运行模式只能是 0（仿真）或 1（真实）")
        with self._lock:
            self._require()
            self._check(self._arm.rm_set_arm_run_mode(mode), "设置真实/仿真模式")
            actual = self.run_mode()
            if actual != mode:
                raise RobotError(f"运行模式回读不一致：要求 {mode}，实际 {actual}")

    def online_programs(self) -> list[dict]:
        """返回控制器保存的在线工程（最多 100 个）。"""
        with self._lock:
            self._require()
            ret, data = self._arm.rm_get_program_trajectory_list(1, 100, "")
            self._check(ret, "读取在线工程列表")
            return [dict(item) for item in (data.get("trajectory_list") or [])]

    def delete_online_program(self, program_id: int) -> None:
        """删除控制器中的指定在线工程编号。仅供显式覆盖操作使用。"""
        program_id = int(program_id)
        if not 1 <= program_id <= 100:
            raise RobotError("在线工程编号必须在 1~100 之间")
        with self._lock:
            self._require()
            self._check(
                self._arm.rm_delete_program_trajectory(program_id),
                f"删除在线工程 {program_id}",
            )

    def upload_online_program(
        self,
        path: str,
        *,
        save_id: int,
        speed: int = 10,
        run: bool = False,
    ) -> None:
        """上传睿尔曼在线工程 ``.txt``。

        默认 ``run=False``，只保存到控制器并出现在官方示教器的在线工程列表中，
        **不会运动**。``run=True`` 时强制要求控制器当前为仿真模式；真实模式直接
        拒绝，避免把“在官方模型里看一遍”误变成真机动作。
        """
        save_id = int(save_id)
        speed = int(speed)
        if not 1 <= save_id <= 100:
            raise RobotError("在线工程编号必须在 1~100 之间")
        if not 1 <= speed <= 100:
            raise RobotError("在线工程速度比例必须在 1~100 之间")
        if rm_send_project_t is None:  # pragma: no cover - 老 SDK 才会走到
            raise RobotError("当前 SDK 版本没有 rm_send_project_t")

        with self._lock:
            self._require()
            if run and self.run_mode() != 0:
                raise RobotError("拒绝运行：控制器不是仿真模式（mode=0）")
            project = rm_send_project_t(
                project_path=str(path),
                plan_speed=speed,
                only_save=0 if run else 1,
                save_id=save_id,
                step_flag=0,
                auto_start=0,
                project_type=0,
            )
            ret, err_line = self._arm.rm_send_project(project)
            if ret != 0:
                detail = f"，控制器报告错误行 {err_line}" if err_line >= 0 else ""
                raise RobotError(f"上传在线工程失败{detail}", ret)

    # ================================================================ 运动
    def movej(self, joints: list[float], speed: int, blend: int = 0) -> None:
        """关节空间运动到目标角度，**阻塞到机械臂到位**。

        :param joints: 各关节目标角度（°），长度必须等于自由度
        :param speed: 速度百分比 1~100
        :param blend: 交融半径百分比 0~100，单条轨迹填 0
        """
        with self._lock:
            self._require()
            if len(joints) != self._dof:
                raise RobotError(f"关节角数量应为 {self._dof} 个，实际 {len(joints)} 个")

            target = [float(v) for v in joints]
            # block=1：等机械臂到位再返回，所以必须跑在工作线程里
            self._check(
                self._arm.rm_movej(target, int(speed), int(blend), 0, 1),
                "关节运动 movej",
            )

    def scan_idle(self) -> bool:
        with self._lock:
            self._require()
            status = self._arm.rm_get_arm_current_trajectory()
            self._check(status["return_code"], "采图运动状态")
            return status["trajectory_type"] == 0

    def scan_movej(self, joints, speed, cancelled) -> None:
        """One nonblended waypoint. The scan worker verifies actual arrival."""
        with self._lock:
            self._require()
            if len(joints) != self._dof or self._dof != 7 or not 1 <= speed <= 10:
                raise RobotError("点位数量或速度不正确")
            if not self.scan_idle() or cancelled.is_set():
                raise RobotError("采图已取消或机械臂不空闲")
            self._check(self._arm.rm_movej(joints, speed, 0, 0, 0), "采图关节运动")
            if cancelled.is_set():
                self.stop_now()
                raise RobotError("采图已停止")

    def joint_step(self, joint_num: int, step_deg: float, speed: int) -> None:
        """单关节相对步进，**阻塞到到位**。

        :param joint_num: 关节序号 1~dof
        :param step_deg: 步进角度（°），**符号决定方向**，可为负
        :param speed: 速度百分比 1~100
        """
        with self._lock:
            self._require()
            self._check(
                self._arm.rm_set_joint_step(int(joint_num), float(step_deg), int(speed), 1),
                f"关节 {joint_num} 步进",
            )

    def joint_limits(self) -> tuple[list[float], list[float]]:
        """各关节软限位 ``(下限, 上限)``，单位 °。

        实测与控制器里的 ``rm_get_joint_min_pos`` / ``max_pos`` 完全一致。
        注意 J7 是 ±360（连续回转），其余关节是有限角度。
        """
        with self._lock:
            self._require()
            low = [float(v) for v in self._arm.rm_algo_get_joint_min_limit()]
            high = [float(v) for v in self._arm.rm_algo_get_joint_max_limit()]
            return low, high

    def set_plan_speed(self, speed: int) -> None:
        """设置全局规划速度百分比 1~100（``rm_set_plan_speed``）。

        运动过程中也能改：改完对**接下来**的规划生效。
        """
        with self._lock:
            self._require()
            self._check(self._arm.rm_set_plan_speed(int(speed)), "设置规划速度")

    def joint_limit_violations(self, joints: list[float]) -> list[str]:
        """关节限位**预检**：返回越限说明，全部合法则为空列表。

        为什么要预检：控制器对越限目标的处理是报错或（某些固件）直接拒绝执行，
        而自动采集是一串位姿连续下发 —— 跑到第 15 个点位才发现越限，
        前 14 个点位白采了。所以在生成位姿列表时先批量过一遍。

        :param joints: 关节角（°）
        :returns: 形如 ``["J3 = 168.2° 超出 [-154.0, 154.0]"]`` 的说明列表
        """
        if len(joints) != self._dof:
            return [f"关节角数量应为 {self._dof} 个，实际 {len(joints)} 个"]

        low, high = self.joint_limits()
        violations = []
        for index, value in enumerate(joints):
            if index >= len(low) or index >= len(high):
                break
            if value < low[index] or value > high[index]:
                violations.append(
                    f"J{index + 1} = {value:+.1f}° 超出 [{low[index]:.1f}, {high[index]:.1f}]"
                )
        return violations

    def inverse_kinematics(self, pose: list[float],
                           reference: list[float] | None = None) -> list[float]:
        """逆解：末端位姿 → 一组关节角（``rm_algo_inverse_kinematics``）。

        为什么自动采集需要它：每个随机位姿都要先**预检**（逆解 + 限位），
        预检不过就换一个位姿再生成 —— 不能把机械臂真的开过去才发现不可达。

        :param pose: ``[x, y, z(米), rx, ry, rz(弧度)]``
        :param reference: 上一时刻关节角（°），决定逆解收敛到哪一组解。
            传上一次实际走过的关节角，解出来的姿态更连续，不会突然翻转手腕
        :returns: 关节角（°）
        :raises RobotError: 该位姿无解（超出工作空间 / 奇异点附近）
        """
        with self._lock:
            self._require()
            if rm_inverse_kinematics_params_t is None:  # pragma: no cover
                raise RobotError("当前 SDK 版本没有 rm_inverse_kinematics_params_t")

            params = rm_inverse_kinematics_params_t(
                q_in=[float(v) for v in (reference or [0.0] * self._dof)],
                q_pose=[float(v) for v in pose],
                flag=1,  # 1 = 位置 + 欧拉角（0 是位置 + 四元数）
            )
            ret, joints = self._arm.rm_algo_inverse_kinematics(params)
            self._check(ret, "逆解（目标位姿不可达）")
            return [float(v) for v in joints]

    # ============================================================ 到位判定
    def wait_until_settled(
        self,
        settle_ms: int = 800,
        speed_mm_s: float = 5.0,
        angle_deg_s: float = 1.0,
        timeout_s: float = 20.0,
        poll_s: float = 0.05,
        *,
        quantum_slack: float = 3.0,
        spike_budget: int = 1,
    ) -> bool:
        """等到机械臂真的停稳（连续 ``settle_ms`` 内速度低于阈值）。

        为什么不能用「``movej(block=1)`` 返回了就算到位」：
        ``block=1`` 只保证控制器把轨迹执行完，末端还会有一段机械回弹 / 抖动，
        此时拍照会得到模糊图，位姿也还在变。采集必须等这阵抖动过去。

        判定用的是**相邻两次读数的差分**（m/s、rad/s），所以不依赖控制器
        有没有实时上报。

        为什么不能拿固定阈值直接比（2026-09-28 现场教训）：
        控制器上报的位姿是**量化**的（姿态 0.001 rad≈0.0573°/格、位置 1μm/格）。
        1°/s 的阈值配合 ~50ms 轮询，单拍只允许 0.87 mrad —— **比一个上报台阶
        还小**：读数只跳最后一位就会被判成「还在动」；机械臂明明停着，20s 也
        攒不满一次连续 800ms 的「静止」窗口（实测大量误报的根因）。
        所以每拍容差取「物理阈值」与「``quantum_slack`` 个上报台阶/拍」的
        **较大者**：量化抖动不冤杀，真实运动（远大于台阶量级）照样拦下。

        去抖：一次读数毛刺会形成「上跳 + 回跳」两个连续坏拍 —— 这种**孤立
        尖峰**（连续坏拍不超过 ``_SETTLE_SPIKE_MAX_SAMPLES`` 个）每个安静段
        最多容忍 ``spike_budget`` 个；连续坏拍更长（真在动）或单拍超容差
        ``_SETTLE_SEVERE_FACTOR`` 倍以上时立即清零重来。

        :param settle_ms: 需要持续低于阈值的时长（毫秒）
        :param speed_mm_s: 位置速度阈值（mm/s）
        :param angle_deg_s: 姿态速度阈值（°/s）
        :param timeout_s: 总超时，超时返回 ``False``（不抛异常，交给调用方决定）
        :param quantum_slack: 容差至少覆盖几个「上报台阶」（默认 3 个）
        :param spike_budget: 一个候选安静段内最多容忍几个孤立尖峰（默认 1）
        :returns: ``True`` 表示成功判定为停稳；``False`` 表示超时。
                  两者都会把过程统计写进 :attr:`last_settle_stats`
        """
        line_m_s = max(0.0, speed_mm_s) / 1000.0
        angle_rad_s = math.radians(max(0.0, angle_deg_s))
        stable_needed_s = max(settle_ms, 0) / 1000.0
        slack = max(0.0, float(quantum_slack))
        budget = max(0, int(spike_budget))

        started = time.monotonic()
        deadline = started + max(timeout_s, 0.0)
        last = self.current_pose()
        last_t = time.monotonic()
        stable_since: float | None = None
        bad_streak = 0       # 当前连续坏拍数
        spike_events = 0     # 当前候选安静段内已容忍的孤立尖峰个数
        resets = 0
        samples = 0
        max_linear = 0.0
        max_angular = 0.0
        worst_ratio = 0.0
        lin_tol_last = line_m_s
        ang_tol_last = angle_rad_s

        def finish(settled: bool) -> bool:
            self.last_settle_stats = {
                "settled": bool(settled),
                "elapsed_s": round(time.monotonic() - started, 3),
                "samples": samples,
                "resets": resets,
                "max_linear_m_s": max_linear,
                "max_angular_rad_s": max_angular,
                "worst_ratio": worst_ratio,
                "lin_tol_m_s": lin_tol_last,
                "ang_tol_rad_s": ang_tol_last,
                "quantum_slack": slack,
                "spike_budget": budget,
            }
            if not settled:
                self._diag(
                    "WARN",
                    f"停稳判定超时：{self.last_settle_stats['elapsed_s']:.1f}s 内 "
                    f"{resets} 次清零 · 峰值 线 {max_linear * 1000:.2f}mm/s "
                    f"角 {math.degrees(max_angular):.2f}°/s · 生效容差 线 "
                    f"{lin_tol_last * 1000:.2f}mm/s 角 "
                    f"{math.degrees(ang_tol_last):.2f}°/s",
                )
            return settled

        while time.monotonic() < deadline:
            time.sleep(poll_s)
            now = self.current_pose()
            now_t = time.monotonic()
            dt = max(now_t - last_t, 1e-6)

            linear = max(abs(now[i] - last[i]) for i in range(3)) / dt
            angular = max(abs(_wrap_pi(now[i] - last[i]))
                          for i in range(3, 6)) / dt
            last, last_t = now, now_t
            samples += 1

            # 每拍容差 = max(物理阈值, quantum_slack 个上报台阶 / dt)。
            # dt 越短、同一个台阶折算出的速度越大 —— 地板必须跟着 dt 走。
            lin_tol = max(line_m_s, slack * POSE_POSITION_QUANTUM_M / dt)
            ang_tol = max(angle_rad_s, slack * POSE_ANGLE_QUANTUM_RAD / dt)
            lin_tol_last, ang_tol_last = lin_tol, ang_tol

            ratio = max(linear / lin_tol if lin_tol > 0 else math.inf,
                        angular / ang_tol if ang_tol > 0 else math.inf)
            max_linear = max(max_linear, linear)
            max_angular = max(max_angular, angular)
            worst_ratio = max(worst_ratio, ratio)

            if linear <= lin_tol and angular <= ang_tol:
                bad_streak = 0
                if stable_since is None:
                    stable_since = now_t
                    spike_events = 0
                elif now_t - stable_since >= stable_needed_s:
                    return finish(True)
            else:
                bad_streak += 1
                if stable_since is not None:
                    if bad_streak == 1:      # 新的坏拍段 ⇒ 一次尖峰事件
                        spike_events += 1
                    if (spike_events > budget
                            or bad_streak > _SETTLE_SPIKE_MAX_SAMPLES
                            or ratio > _SETTLE_SEVERE_FACTOR):
                        stable_since = None
                        spike_events = 0
                        bad_streak = 0
                        resets += 1

        return finish(False)

    # ================================================================ 笛卡尔
    def current_pose(self) -> list[float]:
        """读当前末端位姿 ``[x, y, z(米), rx, ry, rz(弧度)]``。"""
        with self._lock:
            self._require()
            ret, state = self._arm.rm_get_current_arm_state()
            self._check(ret, "读取机械臂状态")
            return [float(v) for v in state["pose"]]

    def movel(self, pose: list[float], speed: int, blend: int = 0) -> None:
        """笛卡尔直线运动到目标位姿，**阻塞到到位**。

        :param pose: ``[x, y, z(米), rx, ry, rz(弧度)]``
        :param speed: 速度百分比 1~100
        :param blend: 交融半径百分比 0~100，单条轨迹填 0

        .. warning::
           末端走直线，**路径上不能有障碍物**，也不能经过奇异点；
           靠近奇异点时规划会失败并返回非 0。不确定时用 :meth:`movej_p`。
        """
        with self._lock:
            self._require()
            self._check(
                self._arm.rm_movel(
                    [float(v) for v in pose], int(speed), int(blend), 0, 1
                ),
                "直线运动 movel",
            )

    def movej_p(self, pose: list[float], speed: int, blend: int = 0) -> None:
        """关节空间运动到目标位姿，**阻塞到到位**。

        :param pose: ``[x, y, z(米), rx, ry, rz(弧度)]``
        :param speed: 速度百分比 1~100

        末端实际轨迹不是直线，但对小位移几乎看不出差别，
        且比 :meth:`movel` 稳健得多。
        """
        with self._lock:
            self._require()
            self._check(
                self._arm.rm_movej_p(
                    [float(v) for v in pose], int(speed), int(blend), 0, 1
                ),
                "位姿运动 movej_p",
            )

    def pose_offset(self, delta: list[float], frame_type: int) -> list[float]:
        """在当前位姿上叠加一个增量，返回可直接下发的目标位姿。**不运动。**

        .. warning::
           ``rm_algo_pose_move`` 三个地方用三种单位（已实测确认）：

           ==================  ==========  ============
           参数                 位置        姿态
           ==================  ==========  ============
           ``poseCurrent``      m           **rad**
           ``deltaPosAndRot``   m           **deg**
           返回值               m           **rad**
           ==================  ==========  ============

           所以本方法刻意让 ``delta`` 的旋转用**度**（界面不用做任何换算），
           而返回值的旋转是**弧度**，正好能直接喂给 :meth:`movel` / :meth:`movej_p`。

        :param delta: ``[dx, dy, dz, drx, dry, drz]``，位置 **米**、姿态 **度**，带符号
        :param frame_type: ``0`` 工作坐标系，``1`` 工具坐标系
        :returns: 目标位姿 ``[x, y, z(米), rx, ry, rz(弧度)]``
        """
        with self._lock:
            self._require()
            ret, state = self._arm.rm_get_current_arm_state()
            self._check(ret, "读取机械臂状态")
            current = [float(v) for v in state["pose"]]
            moved = self._arm.rm_algo_pose_move(
                current, [float(v) for v in delta], int(frame_type)
            )
            return [float(v) for v in moved]

    def pose_step(
        self, delta: list[float], frame_type: int, speed: int
    ) -> list[float]:
        """位姿相对步进：以**当前真实位姿**为基准算目标，再用 movej_p 过去。

        基准取控制器里的当前位姿，而不是界面上的数字：
        界面显示有延迟、或用户手改过目标值，都不会影响这一小步到底走多远。

        :param delta: 同 :meth:`pose_offset`
        :returns: 实际下发的目标位姿 ``[x, y, z(米), rx, ry, rz(弧度)]``
        """
        with self._lock:
            self._require()
            target = self.pose_offset(delta, frame_type)
            self._check(
                self._arm.rm_movej_p(target, int(speed), 0, 0, 1),
                "位姿步进 movej_p",
            )
            return target

    # ------------------------------------------------------------ 坐标系
    def tool_frames(self) -> list[str]:
        """控制器里保存的所有工具坐标系名称。"""
        with self._lock:
            self._require()
            info = self._arm.rm_get_total_tool_frame()
            self._check(int(info.get("return_code", -3)), "读取工具坐标系列表")
            return [str(name) for name in (info.get("tool_names") or [])]

    def current_tool_frame(self) -> str:
        """当前生效的工具坐标系名称；没有则返回空串。"""
        with self._lock:
            self._require()
            started = time.monotonic()
            ret, frame = self._arm.rm_get_current_tool_frame()
            elapsed_ms = (time.monotonic() - started) * 1000.0
            name = str((frame or {}).get("name") or "")
            self._diag("INFO", f"rm_get_current_tool_frame → ret={ret} · 名称={name!r} · "
                               f"耗时 {elapsed_ms:.0f}ms · 线程 {self._where()}")
            if ret != 0:
                self._diagnose_tool_frame_failure(ret)
            self._check(ret, "读取当前工具坐标系")
            return name

    def _diagnose_tool_frame_failure(self, ret: int) -> None:
        """读工具系失败时的现场取证（只在失败路径上跑，不影响正常流程）。

        目的是把三种情况分开：

        * **瞬时抖动**：同线程立刻重试 4 次，有成功 ⇒ 网络/控制器偶发；
        * **链接已死**：旁路探针（状态 / 电源 / 工具系列表）也全失败 ⇒
          整条链路发不出去，而不是「工具系」这条命令特有的问题；
        * **发不出去 vs 没人回**：每条都记耗时 —— 几毫秒返回 = 发送失败（-1）；
          ~500ms 返回 = 接收失败/超时（-2）。
        """
        self._diag("WARN", f"读取当前工具坐标系失败 ret={ret}"
                           f"（-1=发送失败 · -2=接收失败/超时 · -3=解析失败）· "
                           f"线程 {self._where()}")

        probes = (("状态", self._arm.rm_get_current_arm_state),
                  ("电源", self._arm.rm_get_arm_power_state),
                  ("工具系列表", self._arm.rm_get_total_tool_frame))
        for tag, fn in probes:
            started = time.monotonic()
            try:
                result = fn()
                code = result[0] if isinstance(result, tuple) else result.get("return_code")
            except Exception as exc:  # noqa: BLE001 - 探针本身出错也要记下来
                code = f"异常 {type(exc).__name__}: {exc}"
            self._diag("WARN", f"旁路探针·{tag} → {code} · "
                               f"耗时 {(time.monotonic() - started) * 1000.0:.0f}ms")

        for attempt in range(1, 5):
            time.sleep(0.2)
            started = time.monotonic()
            retry_ret, _ = self._arm.rm_get_current_tool_frame()
            self._diag("WARN", f"重试 {attempt}/4 → ret={retry_ret} · "
                               f"耗时 {(time.monotonic() - started) * 1000.0:.0f}ms")
            if retry_ret == 0:
                self._diag("WARN", "重试成功 ⇒ 更像瞬时通信抖动，而不是命令本身的问题")
                break

    def change_tool_frame(self, name: str) -> None:
        """切换当前工具坐标系。**会改变后续运动的参考系**，切换前先确认。"""
        with self._lock:
            self._require()
            self._check(self._arm.rm_change_tool_frame(name), f"切换工具坐标系 {name}")

    def set_teach_frame(self, frame_type: int) -> None:
        """切换示教运动坐标系：``0`` 工作坐标系，``1`` 工具坐标系。"""
        with self._lock:
            self._require()
            self._check(
                self._arm.rm_set_teach_frame(int(frame_type)), "切换示教坐标系"
            )

    def ensure_zero_tool_frame(self, name: str = ZERO_TOOL_FRAME_NAME) -> str:
        """切到全零 TCP（法兰），返回**切换前的**工具系名称用于事后恢复。

        为什么标定必须这样：手眼解的是「基座 ← 相机」，而标定板装在法兰上，
        所以采集时的 ``F_i`` 必须是法兰位姿。只要当前工具系不是全零 TCP，
        控制器返回的位姿就是「工具末端」而不是法兰，整批数据系统性地偏移一个
        工具偏置 —— 而且看起来完全正常，很晚才会发现。

        SDK 没有「法兰」这个专用名，所以自己建一个全零工具系：
        ``rm_set_manual_tool_frame`` 建（已存在会报错，当作成功处理）
        → ``rm_change_tool_frame`` 切过去。

        :returns: 切换前的工具系名称（'' 表示切换前没有工具系）
        """
        with self._lock:
            self._require()
            previous = self.current_tool_frame()

            frame = rm_frame_t(frame_name=name, pose=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                               payload=0.0, x=0.0, y=0.0, z=0.0)
            ret = self._arm.rm_set_manual_tool_frame(frame)
            self._diag("INFO", f"rm_set_manual_tool_frame({name}) → ret={ret}"
                               f"（0=新建成功 · 1=已存在同名）")
            if ret != 0:
                # 控制器里已经有同名工具系时新建会失败，直接切过去就行
                existing = self.tool_frames()
                if name not in existing:
                    raise RobotError(f"创建零工具系 {name}", ret)

            change_ret = self._arm.rm_change_tool_frame(name)
            self._diag("INFO", f"rm_change_tool_frame({name}) → ret={change_ret}")
            self._check(change_ret, f"切换到零工具系 {name}")
            return previous

    def restore_tool_frame(self, name: str) -> None:
        """恢复标定前使用的工具系。``name`` 为空时不做事（本来就没有）。"""
        if not name:
            return
        self.change_tool_frame(name)

    # ================================================================ 拖动示教
    def start_drag_teach(self, record: bool = False) -> None:
        """开始（电流环）拖动示教：关节变柔顺，可以用手直接拖动。

        :param record: 是否记录轨迹（``rm_start_drag_teach`` 的
                       ``trajectory_record``）。只有记录了才能复现 / 保存。

        .. note::
           必须处于上电状态，否则控制器返回 false（错误码 1）。
        """
        with self._lock:
            self._require()
            self._check(
                self._arm.rm_start_drag_teach(1 if record else 0), "开始拖动示教"
            )

    def start_multi_drag_teach(self, mode: int, singular_wall: bool = True) -> None:
        """开始复合模式拖动示教。**仅三代控制器 + 六维力版本可用。**

        :param mode: ``0`` 电流环；``1`` 六维力·只动位置；``2`` 六维力·只动姿态；
                     ``3`` 六维力·位置 + 姿态
        :param singular_wall: 六维力模式下是否开启奇异墙保护
        """
        with self._lock:
            self._require()
            self._check(
                self._arm.rm_start_multi_drag_teach(
                    int(mode), 1 if singular_wall else 0
                ),
                "开始复合拖动示教",
            )

    def drag_sensitivity(self) -> int:
        """读取电流环拖动示教灵敏度（0~100，越小越沉；100 = 保持原有灵敏度）。"""
        with self._lock:
            self._require()
            ret, grade = self._arm.rm_get_drag_teach_sensitivity()
            self._check(ret, "读取拖动示教灵敏度")
            return int(grade)

    def set_drag_sensitivity(self, grade: int) -> None:
        """设置电流环拖动示教灵敏度，取值 0~100。"""
        with self._lock:
            self._require()
            self._check(
                self._arm.rm_set_drag_teach_sensitivity(int(grade)),
                "设置拖动示教灵敏度",
            )

    # ------------------------------------------------------ 拖动轨迹复现
    def drag_trajectory_origin(self) -> None:
        """运动到轨迹起点，**阻塞到到位**（控制器以 20% 速度运动）。

        复现前必须先执行本接口，且必须在停止拖动之后。
        """
        with self._lock:
            self._require()
            self._check(self._arm.rm_drag_trajectory_origin(1), "运动到轨迹起点")

    def run_drag_trajectory(self) -> None:
        """开始轨迹复现，**阻塞到复现结束**。

        复现过程中可用 :meth:`pause_drag_trajectory` /
        :meth:`continue_drag_trajectory` / :meth:`stop_drag_trajectory` 干预，
        这三个与 :meth:`stop_drag_teach` 一样绕过队列（见「急停类」一节）。
        """
        with self._lock:
            self._require()
            self._check(self._arm.rm_run_drag_trajectory(1), "轨迹复现")

    def save_drag_trajectory(self, path: str) -> int:
        """把控制器里记录的拖动轨迹保存到文件，返回轨迹点总数。"""
        with self._lock:
            self._require()
            ret, num = self._arm.rm_save_trajectory(str(path))
            self._check(ret, "保存拖动轨迹")
            return int(num)

    # ------------------------------------------- 急停 / 拖动停止类：不经队列
    def _immediate(self, call, action: str) -> None:
        """绕过锁直接下发。**仅供「必须立即生效、不能排队」的命令使用**。

        ``movej(block=1)`` 会一直占着 ``self._lock`` 直到机械臂到位。
        如果急停也去抢锁，就会排在运动后面 —— 等于没有急停。
        所以这里刻意不加锁：SDK 的 C 层对 socket 有自己的互斥，并发发送是安全的。

        适用范围：轨迹急停 / 缓停 / 暂停 / 继续，以及停止拖动、拖动轨迹复现的
        暂停 / 继续 / 停止 —— 后者在复现期间同样会被阻塞中的
        ``run_drag_trajectory(block=1)`` 挡在队列后面。

        .. warning::
           与 :meth:`disconnect` 存在理论上的竞态（句柄可能正好被释放）。
           这个概率远低于「急停失效」的代价，所以选择绕过。
        """
        arm = self._arm  # 不加锁，只读一次引用
        if arm is None:
            raise RobotError("机械臂未连接")
        self._check(call(arm), action)

    def stop_now(self) -> None:
        """轨迹急停：关节以最快速度停住，轨迹不可恢复。

        这是**唯一在所有控制器上都能用的急停**。
        ``rm_set_arm_emergency_stop`` 仅四代控制器支持（本项目实测是三代）。
        """
        self._immediate(lambda arm: arm.rm_set_arm_stop(), "轨迹急停")

    def slow_stop_now(self) -> None:
        """轨迹缓停：在当前正在运行的轨迹上平滑停住。"""
        self._immediate(lambda arm: arm.rm_set_arm_slow_stop(), "轨迹缓停")

    def pause_now(self) -> None:
        """轨迹暂停，可恢复。"""
        self._immediate(lambda arm: arm.rm_set_arm_pause(), "轨迹暂停")

    def resume_now(self) -> None:
        """继续被暂停的轨迹。

        必须绕过队列：暂停期间工作线程仍卡在 ``movej(block=1)`` 上。
        """
        self._immediate(lambda arm: arm.rm_set_arm_continue(), "轨迹继续")

    def stop_drag_teach(self) -> None:
        """结束拖动示教（基础 / 复合模式共用），机械臂恢复刚性。

        绕队列直发：要立刻恢复刚性，排在别的命令后面等没有意义。
        """
        self._immediate(lambda arm: arm.rm_stop_drag_teach(), "停止拖动示教")

    def pause_drag_trajectory(self) -> None:
        """轨迹复现暂停（可继续）。绕队列：复现期间工作线程卡在 run(block=1) 上。"""
        self._immediate(lambda arm: arm.rm_pause_drag_trajectory(), "轨迹复现暂停")

    def continue_drag_trajectory(self) -> None:
        """继续被暂停的轨迹复现。同样绕队列。"""
        self._immediate(lambda arm: arm.rm_continue_drag_trajectory(), "轨迹复现继续")

    def stop_drag_trajectory(self) -> None:
        """停止轨迹复现。同样绕队列。"""
        self._immediate(lambda arm: arm.rm_stop_drag_trajectory(), "轨迹复现停止")

    # ================================================================ 内部
    def _require(self) -> None:
        """确保已连接，否则抛 :class:`RobotError`。"""
        if self._arm is None:
            raise RobotError("机械臂未连接")

    def _diag(self, level: str, message: str) -> None:
        """诊断日志：统一加 ``[RM-DIAG]`` 前缀，方便在日志面板里过滤/检索。"""
        text = f"[RM-DIAG] {message}"
        if self.on_log is not None:
            try:
                self.on_log(level, text)
                return
            except Exception:  # noqa: BLE001 - 日志通道坏了也不能影响机械臂操作
                pass
        print(text, file=sys.stderr, flush=True)

    @staticmethod
    def _where() -> str:
        """当前线程标识 —— 排查「是不是只有某个线程在失败」时用来对齐时间线。"""
        current = threading.current_thread()
        return f"{current.name}/id={threading.get_ident()}"

    @staticmethod
    def _check(ret: int, action: str) -> None:
        """统一检查 SDK 返回值。非 0 一律抛异常，避免带着错误状态继续。"""
        if ret != 0:
            hint = SDK_CODE_HINTS.get(ret)
            raise RobotError(f"{action} —— {hint}" if hint else action, ret)
