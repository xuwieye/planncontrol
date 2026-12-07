# -*- coding: utf-8 -*-
"""状态轮询线程。

按固定周期读 ``rm_get_current_arm_state()`` 并推给界面。
放在独立线程里，网络抖动只会拖慢刷新，不会冻结 UI。

.. note::
   :class:`~robot.arm_client.ArmClient` 内部有全局锁，运动指令执行期间本线程会
   阻塞在锁上 —— 也就是说**运动过程中界面刷新的是运动开始前的状态**。
   对第一版可以接受；若要求运动过程中也实时刷新，改用 UDP 主动上报
   （``rm_set_realtime_push`` + ``rm_realtime_arm_state_call_back``）。
"""

from __future__ import annotations

import time
from typing import Any, Optional

from PyQt5.QtCore import QThread, pyqtSignal

from robot.arm_client import ArmClient

#: 未连接时的空转间隔，避免空线程占满 CPU
_IDLE_SLEEP_MS = 50

#: 每多少个轮询周期补读一次电源状态。100ms 周期 → 约 1Hz
#:
#: 电源状态变化很慢，没必要和关节角一样高频去读。
#: 但**必须周期性回读**：否则界面上的「已上电 / 未上电」只反映按钮
#: 被点过，而不反映机械臂真实状态。
_POWER_EVERY = 10

#: 连续失败时每隔多少个周期重报一条（100ms × 20 ≈ 2s）。
#: 只报第一条的话，事后翻日志根本看不出「链路是什么时候开始坏的、坏了多久」
_FAIL_REPORT_EVERY = 20


class StatePoller(QThread):
    """周期性读取机械臂状态。"""

    #: 读取成功，携带 :meth:`ArmClient.get_state` 的返回值。
    #: ``"power"`` 键**每周期都有**（值同上一次回读的结果）—— 消费方直接取就行，
    #: 不用去管本周期到底补读没补读。
    state_ready = pyqtSignal(dict)
    #: 读取失败，携带错误信息。连续失败时第一条必报，之后每 ~2s 重报一条
    read_failed = pyqtSignal(str)
    #: 从连续失败中恢复，携带连续失败次数（用于复盘「链路断过多久」）
    read_recovered = pyqtSignal(int)

    def __init__(
        self,
        client: ArmClient,
        interval_ms: int = 100,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self._client = client
        self._interval_ms = max(20, interval_ms)
        self._running = True
        self._active = False
        self._failing = False
        #: 当前连续失败次数（成功一次即清零）；用于失败重报与恢复统计
        self._fail_count = 0
        self._tick = 0
        #: 最近一次回读到的电源状态（``None`` = 还没读到过）
        self._power: Optional[int] = None

    # ================================================================ 接口
    def set_active(self, active: bool) -> None:
        """连接成功后置 ``True``，断开时置 ``False``。"""
        self._active = active
        # 重新激活时从 0 计数，保证连上后立即回读一次电源状态；
        # 电源缓存一并清掉：重连/换机后旧值不再可信
        self._tick = 0
        self._power = None
        if not active:
            self._failing = False
            self._fail_count = 0

    def set_interval(self, interval_ms: int) -> None:
        """调整轮询周期（毫秒）。"""
        self._interval_ms = max(20, interval_ms)

    def stop(self) -> None:
        """请求退出并等待线程结束。"""
        self._running = False
        self.wait(2000)

    # ================================================================ 线程体
    def run(self) -> None:  # noqa: D102 - QThread 约定
        while self._running:
            if not self._active or not self._client.connected:
                self.msleep(_IDLE_SLEEP_MS)
                continue

            try:
                state = self._client.get_state()
            except Exception as exc:  # noqa: BLE001 - 轮询线程不能因为一次失败就退出
                self._fail_count += 1
                if not self._failing:
                    self._failing = True
                # 第一条必报；之后每 ~2s 重报一条 —— 时间线才连得起来
                if self._fail_count == 1 or self._fail_count % _FAIL_REPORT_EVERY == 0:
                    self.read_failed.emit(f"{exc}（连续第 {self._fail_count} 次失败）")
            else:
                if self._failing:
                    self._failing = False
                    self.read_recovered.emit(self._fail_count)
                self._fail_count = 0
                if self._tick % _POWER_EVERY == 0 or self._power is None:
                    # 补读失败不影响主状态：下一次周期会重试
                    try:
                        self._power = int(self._client.power_state())
                    except Exception:  # noqa: BLE001 - 故意忽略
                        pass
                if self._power is not None:
                    # **每个周期都带上**。只在自己那 1/10 的周期里带的话，
                    # 消费方（界面）把整个 dict 换掉之后，剩下 9/10 的周期里
                    # 这个键会被静默地查不到 —— 一次「使能了吗」的查询就得到 None。
                    state["power"] = self._power
                self.state_ready.emit(state)

            self._tick += 1
            self.msleep(self._interval_ms)
