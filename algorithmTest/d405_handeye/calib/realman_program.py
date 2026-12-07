# -*- coding: utf-8 -*-
"""把功能⑤导出的法兰笛卡尔位姿转换成睿尔曼在线工程。

睿尔曼官方 ``RMDemo_OnlineProgram`` 给出的工程格式是逐行 JSON：前两行是
自由度与轨迹点数，后面每行一个 ``point``（关节角，0.001°）。本模块只处理
文件解析、连续逆解规划和工程文件生成；连接控制器、上传及运行留给命令行工具。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence


class RealManProgramError(ValueError):
    """输入轨迹或生成的关节轨迹不满足导入要求。"""


@dataclass(frozen=True)
class FlangePose:
    """一条按机器人 Base 表达的法兰位姿。"""

    segment: int
    index: int
    pose_m_rad: tuple[float, float, float, float, float, float]
    z_axis_base: tuple[float, float, float] | None = None

    @property
    def label(self) -> str:
        return f"段 {self.segment + 1} / 点 {self.index + 1}"


def _finite_vector(value, length: int, label: str) -> list[float]:
    try:
        vector = [float(item) for item in value]
    except (TypeError, ValueError) as exc:
        raise RealManProgramError(f"{label} 不是有效数字数组") from exc
    if len(vector) != length:
        raise RealManProgramError(f"{label} 应有 {length} 个数，实际 {len(vector)} 个")
    if not all(math.isfinite(item) for item in vector):
        raise RealManProgramError(f"{label} 含 NaN/Inf")
    return vector


def load_flange_trajectory(path: str | Path) -> tuple[list[FlangePose], dict]:
    """读取 ``flange_trajectory.json``，保留分段顺序并做严格结构检查。"""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise RealManProgramError(f"法兰轨迹文件不存在：{source}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RealManProgramError(f"读取法兰轨迹失败：{exc}") from exc

    segments = payload.get("segments")
    if not isinstance(segments, list) or not segments:
        raise RealManProgramError("法兰轨迹没有 segments")

    records: list[FlangePose] = []
    for segment_order, segment in enumerate(segments):
        if not isinstance(segment, dict):
            raise RealManProgramError(f"第 {segment_order + 1} 段格式错误")
        segment_id = int(segment.get("segment", segment_order))
        poses = segment.get("poses")
        if not isinstance(poses, list) or not poses:
            raise RealManProgramError(f"第 {segment_order + 1} 段没有 poses")
        for pose_order, item in enumerate(poses):
            if not isinstance(item, dict):
                raise RealManProgramError(
                    f"第 {segment_order + 1} 段第 {pose_order + 1} 点格式错误")
            pose = _finite_vector(
                item.get("pose_m_rad"), 6,
                f"第 {segment_order + 1} 段第 {pose_order + 1} 点 pose_m_rad")
            matrix = item.get("T_base_from_flange")
            z_axis = None
            if matrix is not None:
                if (not isinstance(matrix, list) or len(matrix) != 4
                        or any(not isinstance(row, list) or len(row) != 4 for row in matrix)):
                    raise RealManProgramError(
                        f"第 {segment_order + 1} 段第 {pose_order + 1} 点矩阵不是 4×4")
                z_axis = tuple(_finite_vector(
                    [matrix[0][2], matrix[1][2], matrix[2][2]], 3,
                    f"第 {segment_order + 1} 段第 {pose_order + 1} 点法兰 Z 轴"))
            records.append(FlangePose(
                segment=segment_id,
                index=int(item.get("index", pose_order)),
                pose_m_rad=tuple(pose),  # type: ignore[arg-type]
                z_axis_base=z_axis,
            ))

    return records, {
        "path": str(source),
        "created": payload.get("created"),
        "settings": payload.get("settings") or {},
        "warning": payload.get("warning", ""),
        "segment_count": len(segments),
        "pose_count": len(records),
    }


def validate_base_negative_z(
    records: Sequence[FlangePose],
    tolerance_deg: float = 1.0,
) -> float:
    """确认导出矩阵里的法兰 Z 朝 Base -Z，返回最大角偏差（度）。

    老版本 JSON 可能没有矩阵；此时无法从欧拉角稳定判断约束，明确报错并要求用户
    在功能⑤重新生成，而不是带着未知姿态进入逆解。
    """
    if not records:
        raise RealManProgramError("法兰轨迹为空")
    if any(item.z_axis_base is None for item in records):
        raise RealManProgramError(
            "轨迹缺少 T_base_from_flange，无法校验法兰 Z；请在功能⑤重新生成并导出")
    maximum = 0.0
    worst = records[0]
    for item in records:
        assert item.z_axis_base is not None
        length = math.sqrt(sum(value * value for value in item.z_axis_base))
        if length < 1e-9:
            raise RealManProgramError(f"{item.label} 的法兰 Z 轴长度为零")
        # 与目标 (0, 0, -1) 的夹角，点积等于 -z/|z|。
        cosine = max(-1.0, min(1.0, -item.z_axis_base[2] / length))
        deviation = math.degrees(math.acos(cosine))
        if deviation > maximum:
            maximum, worst = deviation, item
    if maximum > float(tolerance_deg):
        raise RealManProgramError(
            f"{worst.label} 的法兰 Z 偏离 Base -Z {maximum:.3f}°，"
            f"超过 {tolerance_deg:.3f}°；请用“固定朝 Base -Z”重新生成")
    return maximum


def radial_workspace_metrics(records: Sequence[FlangePose]) -> dict:
    """统计法兰位置到机器人 Base 原点的球面距离。

    这只能作为工作空间的必要条件检查：距离不超过最大工作半径，并不保证姿态、
    关节限位和奇异点条件下仍然可达，最终仍须由连续逆解确认。
    """
    if not records:
        raise RealManProgramError("法兰轨迹为空")
    distances = [
        math.sqrt(sum(value * value for value in item.pose_m_rad[:3]))
        for item in records
    ]
    minimum_index = min(range(len(records)), key=distances.__getitem__)
    maximum_index = max(range(len(records)), key=distances.__getitem__)
    return {
        "minimum_m": distances[minimum_index],
        "maximum_m": distances[maximum_index],
        "minimum_at": records[minimum_index].label,
        "maximum_at": records[maximum_index].label,
        "distances_m": distances,
    }


def validate_reach_upper_bound(
    records: Sequence[FlangePose],
    max_reach_m: float,
) -> dict:
    """拒绝明显超过标称最大工作半径的点，并返回距离统计。"""
    limit = float(max_reach_m)
    if not math.isfinite(limit) or limit <= 0.0:
        raise RealManProgramError("最大工作半径必须是大于 0 的有限数")
    metrics = radial_workspace_metrics(records)
    outside = [
        (item, distance)
        for item, distance in zip(records, metrics["distances_m"])
        if distance > limit + 1e-9
    ]
    metrics["max_reach_m"] = limit
    metrics["outside_count"] = len(outside)
    metrics["point_count"] = len(records)
    if outside:
        first, distance = outside[0]
        x, y, z = first.pose_m_rad[:3]
        raise RealManProgramError(
            f"轨迹有 {len(outside)}/{len(records)} 个点超过标称最大工作半径 "
            f"{limit:.3f} m；首个超限点 {first.label}："
            f"Base 坐标 ({x:+.3f}, {y:+.3f}, {z:+.3f}) m，"
            f"距 Base 原点 {distance:.3f} m。请校正 T_base_from_reference "
            "或底盘停靠位后重新生成，不能靠跳过逆解强制导入")
    return metrics


def _nearest_equivalent(
    value: float,
    reference: float,
    low: float,
    high: float,
) -> float:
    """在关节软限位内选与上一点最近的 ``value + 360k``。"""
    first = math.ceil((low - value) / 360.0)
    last = math.floor((high - value) / 360.0)
    candidates = [value + 360.0 * turn for turn in range(first, last + 1)]
    if not candidates:
        return value
    return min(candidates, key=lambda item: abs(item - reference))


def solve_joint_path(
    records: Sequence[FlangePose],
    solver: Callable[[list[float], list[float]], Sequence[float]],
    seed_joints: Sequence[float],
    joint_low: Sequence[float],
    joint_high: Sequence[float],
    *,
    max_joint_step_deg: float = 35.0,
    on_progress: Callable[[int, int, FlangePose], None] | None = None,
) -> tuple[list[list[float]], dict]:
    """以前一点为种子逐点逆解，并拒绝相邻点发生大幅构型跳变。"""
    if not records:
        raise RealManProgramError("法兰轨迹为空")
    dof = len(seed_joints)
    seed = _finite_vector(seed_joints, dof, "逆解种子关节")
    low = _finite_vector(joint_low, dof, "关节下限")
    high = _finite_vector(joint_high, dof, "关节上限")
    if any(lo >= hi for lo, hi in zip(low, high)):
        raise RealManProgramError("关节软限位无效")
    if float(max_joint_step_deg) <= 0:
        raise RealManProgramError("最大相邻关节步长必须大于 0°")

    solved: list[list[float]] = []
    reference = list(seed)
    maximum_step = 0.0
    maximum_step_at = ""
    for order, record in enumerate(records):
        try:
            raw = _finite_vector(
                solver(list(record.pose_m_rad), list(reference)), dof,
                f"{record.label} 逆解结果")
        except RealManProgramError:
            raise
        except Exception as exc:  # noqa: BLE001 - SDK 异常要带轨迹点上下文
            raise RealManProgramError(f"{record.label} 逆解失败：{exc}") from exc

        joints = [
            _nearest_equivalent(value, ref, lo, hi)
            for value, ref, lo, hi in zip(raw, reference, low, high)
        ]
        for joint_index, (value, lo, hi) in enumerate(zip(joints, low, high)):
            if value < lo - 1e-6 or value > hi + 1e-6:
                raise RealManProgramError(
                    f"{record.label}：J{joint_index + 1}={value:+.3f}° "
                    f"超出 [{lo:+.3f}, {hi:+.3f}]°")

        step = max(abs(value - before) for value, before in zip(joints, reference))
        # 第一个点是从当前/指定种子到轨迹起点的正常 MoveJ，不把它当作轨迹断裂；
        # 后续相邻点如果突然大跳，通常代表 RM75 冗余臂形切换，必须拒绝导出。
        if solved and step > float(max_joint_step_deg):
            joint_index = max(
                range(dof), key=lambda idx: abs(joints[idx] - reference[idx]))
            raise RealManProgramError(
                f"{record.label} 与上一点发生构型跳变：J{joint_index + 1} "
                f"变化 {joints[joint_index] - reference[joint_index]:+.3f}°，"
                f"超过 {max_joint_step_deg:.3f}°")
        if step > maximum_step:
            maximum_step = step
            maximum_step_at = record.label
        solved.append(joints)
        reference = joints
        if on_progress is not None:
            on_progress(order + 1, len(records), record)

    start_step = max(abs(value - before) for value, before in zip(solved[0], seed))
    path_max = 0.0
    if len(solved) > 1:
        path_max = max(
            max(abs(value - before) for value, before in zip(current, previous))
            for previous, current in zip(solved, solved[1:])
        )
    return solved, {
        "dof": dof,
        "point_count": len(solved),
        "start_joint_step_deg": start_step,
        "path_max_joint_step_deg": path_max,
        "max_step_including_start_deg": maximum_step,
        "max_step_at": maximum_step_at,
    }


def write_official_project(
    path: str | Path,
    joint_points_deg: Sequence[Sequence[float]],
    dof: int,
) -> Path:
    """写睿尔曼官方在线工程 TXT（CRLF、关节单位 0.001°）。"""
    output = Path(path).expanduser().resolve()
    if dof not in (6, 7):
        raise RealManProgramError(f"睿尔曼在线工程只接受 6/7 轴，实际 {dof} 轴")
    if not joint_points_deg:
        raise RealManProgramError("没有可写入的关节点")
    lines = [
        json.dumps({"file": int(dof)}, ensure_ascii=False, separators=(",", ":")),
        json.dumps({
            "name": "Folder",
            "num": 1,
            "type": len(joint_points_deg),
            "enabled": True,
            "parent_number": 0,
        }, ensure_ascii=False, separators=(",", ":")),
    ]
    for index, point in enumerate(joint_points_deg):
        values = _finite_vector(point, dof, f"第 {index + 1} 个关节点")
        lines.append(json.dumps(
            {"point": [int(round(value * 1000.0)) for value in values]},
            ensure_ascii=False, separators=(",", ":")))
    output.parent.mkdir(parents=True, exist_ok=True)
    # 官方 C Demo 明确要求 CRLF；newline="" 防止 Windows 再次翻译换行。
    with output.open("w", encoding="utf-8", newline="") as stream:
        stream.write("\r\n".join(lines) + "\r\n")
    return output
