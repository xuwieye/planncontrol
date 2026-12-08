# -*- coding: utf-8 -*-
"""单位转换。

SDK 约定
    ==========  ==============  ==============
    量          单位            说明
    ==========  ==============  ==============
    位置        米 (m)          ``rm_movel`` 入参 / ``rm_get_current_arm_state`` 返回
    姿态        弧度 (rad)      欧拉角，同上
    关节角      度 (°)          同上
    ==========  ==============  ==============

界面约定
    位置用毫米 (mm)、姿态用度 (°)，因为工程上读 mm / ° 更直观。

所有换算集中在本模块，避免散落各处导致单位错误（这是最容易出事的地方）。

.. warning::
   ``rm_algo_pose_move()`` 的单位和其他位姿接口**不一致**，三个地方三种单位。
   以下为**实测确认**的结果（不要凭文档猜）：

   ==================  ==========  ============
   参数                 位置        姿态
   ==================  ==========  ============
   ``poseCurrent``      m           **rad**
   ``deltaPosAndRot``   m           **deg**
   返回值               m           **rad**
   ==================  ==========  ============

   也就是说：传入的当前位姿就是 ``rm_get_current_arm_state()['pose']``；
   增量旋转要用**度**，**不要**转成弧度；返回值可以直接喂给
   ``rm_movel`` / ``rm_movej_p``。

   因为极容易搞错，这个接口只允许在
   :meth:`robot.arm_client.ArmClient.pose_offset` 里调用，其余代码不要直接碰。
"""

from __future__ import annotations

import math

#: 每米对应的毫米数
M_TO_MM = 1000.0


def m_to_mm(value: float) -> float:
    """米 -> 毫米。"""
    return value * M_TO_MM


def mm_to_m(value: float) -> float:
    """毫米 -> 米。"""
    return value / M_TO_MM


def rad_to_deg(value: float) -> float:
    """弧度 -> 度。"""
    return math.degrees(value)


def deg_to_rad(value: float) -> float:
    """度 -> 弧度。"""
    return math.radians(value)


def pose_to_display(pose: list[float]) -> list[float]:
    """SDK 位姿 ``[x, y, z(m), rx, ry, rz(rad)]`` -> 界面位姿 ``[mm x3, deg x3]``。"""
    x, y, z, rx, ry, rz = pose
    return [
        m_to_mm(x),
        m_to_mm(y),
        m_to_mm(z),
        rad_to_deg(rx),
        rad_to_deg(ry),
        rad_to_deg(rz),
    ]


def pose_to_sdk(pose: list[float]) -> list[float]:
    """界面位姿 ``[mm x3, deg x3]`` -> SDK 位姿 ``[x, y, z(m), rx, ry, rz(rad)]``。"""
    x, y, z, rx, ry, rz = pose
    return [
        mm_to_m(x),
        mm_to_m(y),
        mm_to_m(z),
        deg_to_rad(rx),
        deg_to_rad(ry),
        deg_to_rad(rz),
    ]


def display_to_sdk(pose: list[float], unit_key: str = "mm_deg") -> list[float]:
    """界面位姿 -> SDK 位姿，按 ``unit_key`` 自动决定要不要换算。

    :param unit_key: ``"mm_deg"`` 要换算；``"m_rad"`` 直接返回（两者本来就一致）
    """
    if unit_key == "m_rad":
        return [float(v) for v in pose]
    return pose_to_sdk(pose)


def sdk_to_display(pose: list[float], unit_key: str = "mm_deg") -> list[float]:
    """SDK 位姿 -> 界面位姿，按 ``unit_key`` 自动决定要不要换算。"""
    if unit_key == "m_rad":
        return [float(v) for v in pose]
    return pose_to_display(pose)


def format_pose(pose: list[float], unit_key: str = "mm_deg") -> str:
    """把 SDK 位姿格式化成一行可读文本。

    :param unit_key: ``"mm_deg"`` 或 ``"m_rad"``
    """
    x, y, z, rx, ry, rz = pose
    if unit_key == "m_rad":
        return (
            f"X={x:+.4f}m  Y={y:+.4f}m  Z={z:+.4f}m  "
            f"RX={rx:+.4f}rad  RY={ry:+.4f}rad  RZ={rz:+.4f}rad"
        )
    return (
        f"X={m_to_mm(x):+8.2f}mm  Y={m_to_mm(y):+8.2f}mm  Z={m_to_mm(z):+8.2f}mm  "
        f"RX={rad_to_deg(rx):+7.2f}°  RY={rad_to_deg(ry):+7.2f}°  RZ={rad_to_deg(rz):+7.2f}°"
    )
