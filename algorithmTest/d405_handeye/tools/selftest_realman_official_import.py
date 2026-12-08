# -*- coding: utf-8 -*-
"""不连接机械臂，回归测试官方工程转换格式与安全校验。"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calib import realman_program as rp  # noqa: E402


def check(label: str, condition: bool) -> None:
    if not condition:
        raise AssertionError(label)
    print(f"[PASS] {label}")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="realman_program_") as tmp:
        root = Path(tmp)
        source = root / "flange_trajectory.json"
        poses = []
        for index in range(3):
            poses.append({
                "index": index,
                "pose_m_rad": [0.30 + index * 0.001, 0.0, 0.40, 3.14159265, 0.0, 0.0],
                "T_base_from_flange": [
                    [1.0, 0.0, 0.0, 0.30 + index * 0.001],
                    [0.0, -1.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0, 0.40],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            })
        source.write_text(json.dumps({
            "created": "selftest",
            "settings": {"orientation_mode": "base_negative_z"},
            "segments": [{"segment": 0, "poses": poses}],
        }), encoding="utf-8")

        records, info = rp.load_flange_trajectory(source)
        check("读取三个位姿", len(records) == 3 and info["pose_count"] == 3)
        check("Base -Z 姿态检查", rp.validate_base_negative_z(records) < 1e-9)
        reach = rp.validate_reach_upper_bound(records, 0.732)
        check("工作半径必要条件通过", reach["outside_count"] == 0)

        too_far = list(records)
        too_far[1] = rp.FlangePose(
            segment=0, index=1,
            pose_m_rad=(0.80, 0.0, 0.0, 3.14159265, 0.0, 0.0),
            z_axis_base=(0.0, 0.0, -1.0))
        try:
            rp.validate_reach_upper_bound(too_far, 0.732)
        except rp.RealManProgramError as exc:
            check("超出工作半径给出点位诊断", "1/3" in str(exc) and "0.800 m" in str(exc))
        else:
            raise AssertionError("超出标称工作半径的点应被拒绝")

        calls = []

        def solver(pose, reference):
            calls.append((list(pose), list(reference)))
            index = len(calls) - 1
            # J7 故意返回等价的 -359°，转换器应接到参考值 +1° 附近。
            return [index * 0.2, 10.0, -20.0, 30.0, 0.0, 5.0, -359.0 + index * 0.1]

        low = [-360.0] * 7
        high = [360.0] * 7
        joints, metrics = rp.solve_joint_path(
            records, solver, [0.0, 10.0, -20.0, 30.0, 0.0, 5.0, 1.0],
            low, high, max_joint_step_deg=5.0)
        check("逆解逐点以上一点为种子", calls[1][1] == joints[0])
        check("J7 选择连续等价角", abs(joints[0][6] - 1.0) < 1e-9)
        check("轨迹相邻步长统计", abs(metrics["path_max_joint_step_deg"] - 0.2) < 1e-9)

        output = rp.write_official_project(root / "program.txt", joints, 7)
        raw = output.read_bytes()
        check("官方工程使用 CRLF", b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b""))
        lines = raw.decode("utf-8").splitlines()
        check("官方工程自由度头", json.loads(lines[0]) == {"file": 7})
        check("官方工程点数头", json.loads(lines[1])["type"] == 3)
        check("关节角写为 0.001 度整数", json.loads(lines[2])["point"][6] == 1000)

        bad = list(records)
        bad[1] = rp.FlangePose(
            segment=0, index=1, pose_m_rad=bad[1].pose_m_rad,
            z_axis_base=(0.0, 0.0, 1.0))
        try:
            rp.validate_base_negative_z(bad)
        except rp.RealManProgramError:
            pass
        else:
            raise AssertionError("反向 Z 应被拒绝")
        print("[PASS] 反向 Z 被拒绝")

        jump_calls = 0

        def jumping_solver(_pose, _reference):
            nonlocal jump_calls
            jump_calls += 1
            return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    0.0 if jump_calls == 1 else 90.0]

        try:
            rp.solve_joint_path(records, jumping_solver, [0.0] * 7,
                                low, high, max_joint_step_deg=35.0)
        except rp.RealManProgramError:
            pass
        else:
            raise AssertionError("相邻构型大跳应被拒绝")
        print("[PASS] 相邻构型大跳被拒绝")

    print("[PASS] RealMan 官方工程转换自测完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
