"""Validate and normalize the RXR75II stationary TCP readback discrepancy."""
import ctypes as C

import numpy as np
from scipy.spatial.transform import Rotation

from utils.transforms import matrix_to_pose, pose_to_matrix
from .client import RobotError, vector
from .force_commissioning import read_sample


def pose_errors(reference, actual):
    if isinstance(reference, np.ndarray):
        reference = reference.tolist()
    if isinstance(actual, np.ndarray):
        actual = actual.tolist()
    reference = pose_to_matrix(vector(reference, 6, '参考TCP'))
    actual = pose_to_matrix(vector(actual, 6, '控制器TCP'))
    position_mm = float(np.linalg.norm(reference[:3, 3] - actual[:3, 3]) * 1000)
    angle_deg = float(np.rad2deg(Rotation.from_matrix(reference[:3, :3].T @ actual[:3, :3]).magnitude()))
    return position_mm, angle_deg


def pose_within_limits(reference, actual, limits):
    position_mm, angle_deg = pose_errors(reference, actual)
    return position_mm <= limits['max_offset_mm'] and angle_deg <= limits['max_tilt_deg']


def encoder_pose(model, tool, joints):
    return model.fk(np.deg2rad(vector(joints, 7, 'TCP正解关节'))) @ tool


def connected_sdk_pose(client, joints):
    from Robotic_Arm.rm_robot_interface import rm_algo_forward_kinematics

    with client.lock:
        handle = client.require().handle
        if not handle:
            raise RobotError('共享SDK句柄不可用')
        pose = rm_algo_forward_kinematics(handle, (C.c_float * 7)(*joints))
    return [pose.position.x, pose.position.y, pose.position.z, pose.euler.rx, pose.euler.ry, pose.euler.rz]


def verify_readback_transform(client, profile, model, tool, initial, first, limits):
    info = profile.get('context', {}).get('robot_info', {})
    if info.get('arm_model') != 'RXR75II' or info.get('force_type') != '6FB':
        raise RobotError('控制器TCP偏离擦拭首点，先核对当前实际位置')
    nominal = encoder_pose(model, tool, initial['joint'])
    if not pose_within_limits(first, matrix_to_pose(nominal), limits):
        raise RobotError('实际关节对应的刷头位置偏离擦拭首点，请先定位')
    if not np.allclose(tool[:3, :3], np.eye(3), atol=1e-6, rtol=0) or not np.allclose(tool[:2, 3], 0, atol=1e-6, rtol=0):
        raise RobotError('活动工具TCP与已验证的法兰轴向工具模型不同')

    observed = read_sample(client)
    state = observed['state']
    if max(abs(a-b) for a, b in zip(initial['joint'], state['joint'])) > .15:
        raise RobotError('坐标复核时关节移动，请停稳后重新定位')
    if observed['force_state_skew_s'] > limits['max_read_latency_s']:
        raise RobotError('坐标复核时的力与关节采样间隔过长')
    reported = pose_to_matrix(state['pose'])
    nominal = encoder_pose(model, tool, state['joint'])
    length = float(np.linalg.norm(model.steps[-1][0][:3, 3]) + tool[2, 3])
    nominal_to_reported = np.linalg.inv(nominal) @ reported
    shift = nominal_to_reported[:3, 3]
    # Use the position to recover the wrist rotation at full reported XYZ
    # precision. The controller's Euler values are truncated to milliradians.
    roll = np.arctan2(-shift[1], length + shift[2])
    rotation = Rotation.from_euler('x', roll).as_matrix()
    wrist_to_tip = np.array([0., 0., length])
    offset = rotation @ wrist_to_tip - wrist_to_tip
    orientation_residual = Rotation.from_matrix(rotation.T @ nominal_to_reported[:3, :3]).magnitude()
    if (abs(np.rad2deg(roll) + 26.62) > .2 or np.linalg.norm(shift - offset) > .001
            or orientation_residual > np.deg2rad(.2)):
        raise RobotError('控制器TCP偏差与已实测的腕部回读坐标差不符，请核对工具与工作坐标')

    sdk_pose = connected_sdk_pose(client, state['joint'])
    sdk_mm, sdk_deg = pose_errors(matrix_to_pose(nominal), sdk_pose)
    if sdk_mm > .5 or sdk_deg > .2:
        raise RobotError('连接SDK的工具坐标与⑥模型复核未通过')
    tool_force = np.array(observed['force']['tool_zero_force_data'][:3])
    work_force = np.array(observed['force']['work_zero_force_data'][:3])
    nominal_force_error = float(np.linalg.norm(nominal[:3, :3] @ tool_force - work_force))
    reported_force_error = float(np.linalg.norm(reported[:3, :3] @ tool_force - work_force))
    if nominal_force_error > .02 or reported_force_error < .05:
        raise RobotError('当前工具力与Base力的回读不足以验证刷头坐标方向')

    transform = np.eye(4)
    transform[:3, :3] = rotation.T
    transform[:3, 3] = -rotation.T @ offset
    report = dict(joint_deg=state['joint'], raw_tcp_pose_m_rad=state['pose'],
                  model_tcp_pose_m_rad=matrix_to_pose(nominal), sdk_pose_m_rad=sdk_pose,
                  readback_transform=transform.tolist(), roll_deg=float(np.rad2deg(roll)),
                  model_force_error_n=nominal_force_error, raw_force_error_n=reported_force_error)
    return transform, report
