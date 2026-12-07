# -*- coding: utf-8 -*-
"""用 SDK 正解(joint_deg → 位姿)交叉验证 pose.json 里记录的 flange_pose。

如果两者对不上（平移差 >1mm / 姿态差 >0.1°），说明该样本的位姿记录
与关节角不在同一时刻（回读被卡在旧值/通信异常等），图像与位姿错配。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils import transforms  # noqa: E402


def make_arm():
    from Robotic_Arm.rm_robot_interface import (
        Algo, rm_force_type_e, rm_robot_arm_model_e,
    )

    return Algo(rm_robot_arm_model_e.RM_MODEL_RXR75II_E,
                rm_force_type_e.RM_MODEL_RM_ISF_E, arm_dof=7)


def quat_to_matrix(quat_wxyz):
    """四元数 [w,x,y,z] → 3×3 旋转矩阵。"""
    import numpy as np

    w, x, y, z = [float(v) for v in quat_wxyz]
    # Unity 系：R = (w²-|v|²)I + 2vvᵀ + 2w[v]ₓ
    matrix = np.eye(3)
    matrix[0, 0] = w * w + x * x - y * y - z * z
    matrix[0, 1] = 2 * (x * y - w * z)
    matrix[0, 2] = 2 * (x * z + w * y)
    matrix[1, 0] = 2 * (x * y + w * z)
    matrix[1, 1] = w * w + y * y - x * x - z * z
    matrix[1, 2] = 2 * (y * z - w * x)
    matrix[2, 0] = 2 * (x * z - w * y)
    matrix[2, 1] = 2 * (y * z + w * x)
    matrix[2, 2] = w * w + z * z - x * x - y * y
    return matrix


def main() -> int:
    session = Path(sys.argv[1] if len(sys.argv) > 1 else
                   "calib_data/session_20260929_100102")
    if not session.is_absolute():
        session = (ROOT / session).resolve()

    arm = make_arm()
    print("FK 探针：先对样本 1 探测单位/约定")
    rows = []
    for sub in sorted((session / "samples").glob("pose_*")):
        pj = sub / "pose.json"
        if not pj.exists():
            continue
        payload = json.loads(pj.read_text(encoding="utf-8"))
        if not payload.get("flange_pose") or not payload.get("joint_deg"):
            continue
        rows.append((sub.name, payload))
    if not rows:
        print("没有可用样本")
        return 1

    name0, p0 = rows[0]
    fk0 = arm.rm_algo_forward_kinematics([float(v) for v in p0["joint_deg"]], 1)
    fkq0 = arm.rm_algo_forward_kinematics([float(v) for v in p0["joint_deg"]], 0)
    print(f"{name0} 记录 pose : {np.round(np.array(p0['flange_pose'], dtype=float), 6).tolist()}")
    print(f"{name0} FK(euler) : {np.round(np.array(fk0, dtype=float), 6).tolist()}")
    print(f"{name0} FK(quat)  : {np.round(np.array(fkq0, dtype=float), 6).tolist()}")

    # 自动判单位：FK 平移若和记录差 1000 倍，则 FK 是 mm
    pos_scale = 1.0
    if abs(float(fk0[0])) > 10 and abs(float(p0["flange_pose"][0])) < 10:
        pos_scale = 0.001
        print("→ FK 平移是毫米，已换算")

    print(f"\n== 逐样本 FK(quat) vs 记录 pose（只比平移与旋转，避开欧拉约定）==")
    print(f"{'样本':<10} {'平移差mm':<10} {'姿态差°':<9}")
    fails = []
    for name, payload in rows:
        fkq = arm.rm_algo_forward_kinematics([float(v) for v in payload["joint_deg"]], 0)
        fk_t = np.array([float(fkq[0]), float(fkq[1]), float(fkq[2])]) * pos_scale
        fk_R = quat_to_matrix(fkq[3:7])
        # 用记录位姿的矩阵（已与 SDK flange_matrix 完全一致）
        M_rec = transforms.pose_to_matrix([float(v) for v in payload["flange_pose"]])
        dt = float(np.linalg.norm(fk_t - M_rec[:3, 3]) * 1000)
        R = fk_R @ transforms.rotation_of(M_rec).T
        dr = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
        flag = "  <-- 不一致" if (dt > 1.0 or dr > 0.1) else ""
        if flag:
            fails.append(name)
        print(f"{name:<10} {dt:<10.3f} {dr:<9.3f}{flag}")

    print(f"\n不一致样本数: {len(fails)}" + (f"：{fails}" if fails else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
