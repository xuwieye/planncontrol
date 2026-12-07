# -*- coding: utf-8 -*-
"""位姿量化探针：机械臂**保持不动**，看控制器上报的位姿到底在跳多少格。

跑法（在 d405_handeye 目录，用 work 环境；机械臂通网即可，本脚本不动机械臂）::

    python tools/check_pose_quantum.py
    python tools/check_pose_quantum.py --seconds 20

用途（2026-09-28 停稳判定误报复盘）：

* 验证根因 —— 控制器上报的 rpy 是 1e-3 rad 的整数倍、xyz 是 1e-6 m 的整数倍，
  停着的臂最后一位仍在跳；旧判定拿固定阈值比，会被这些台阶冤杀；
* 给 ``wait_until_settled`` 的 ``quantum_slack`` 提供调参依据：直方图里若
  「≥4 格/拍」是常态，就把 slack 从默认 3 往上调（3→4~6）。

输出：角度/位置「每拍跳格数」的直方图、折算速度的峰值与 p95、
以及与当前生效容差（物理阈值 vs 量子地板）的对照。
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from robot.arm_client import (  # noqa: E402
    POSE_ANGLE_QUANTUM_RAD,
    POSE_POSITION_QUANTUM_M,
    ArmClient,
)


def _pct(values: list[float], q: float) -> float:
    """简单分位数（不引 numpy：探针保持零重依赖）。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return ordered[index]


def _histogram(steps: list[float]) -> dict:
    counts = {"0": 0, "1": 0, "2": 0, "3": 0, ">=4": 0}
    for value in steps:
        rounded = int(round(value))
        counts[">=4" if rounded >= 4 else str(rounded)] += 1
    total = max(1, len(steps))
    return {key: (count, count / total) for key, count in counts.items()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="位姿量化探针（不动机械臂）")
    parser.add_argument("--seconds", type=float, default=10.0, help="采样时长（秒）")
    parser.add_argument("--poll", type=float, default=0.05, help="采样间隔（秒）")
    parser.add_argument("--ip", default=config.ROBOT_IP)
    parser.add_argument("--port", type=int, default=config.ROBOT_PORT)
    args = parser.parse_args(argv)

    arm = ArmClient()
    arm.connect(args.ip, args.port)
    try:
        print(f"已连接 {arm.address} —— 机械臂请保持不动（不碰、不拖动）")
        print(f"采样 {args.seconds:g}s · 每 {args.poll * 1000:g}ms 一读……\n")
        time.sleep(0.3)

        last = arm.current_pose()
        last_t = time.monotonic()
        t0 = last_t
        ang_steps: list[float] = []
        pos_steps: list[float] = []
        ang_speeds: list[float] = []
        pos_speeds: list[float] = []
        dts: list[float] = []

        while time.monotonic() - t0 < args.seconds:
            time.sleep(args.poll)
            now = arm.current_pose()
            now_t = time.monotonic()
            dt = max(now_t - last_t, 1e-6)

            ang_delta = max(abs(now[i] - last[i]) for i in range(3, 6))
            pos_delta = max(abs(now[i] - last[i]) for i in range(3))
            last, last_t = now, now_t

            ang_steps.append(ang_delta / POSE_ANGLE_QUANTUM_RAD)
            pos_steps.append(pos_delta / POSE_POSITION_QUANTUM_M)
            ang_speeds.append(ang_delta / dt)
            pos_speeds.append(pos_delta / dt)
            dts.append(dt)

        print(f"样本 {len(ang_steps)} 拍")
        print(f"\n角度每拍跳格数（1 格 = {POSE_ANGLE_QUANTUM_RAD:g} rad "
              f"≈ {math.degrees(POSE_ANGLE_QUANTUM_RAD):.4f}°）：")
        for key, (count, ratio) in _histogram(ang_steps).items():
            print(f"    {key:>3} 格: {count:4d} 拍 ({ratio * 100:5.1f}%)")

        print(f"\n位置每拍跳格数（1 格 = {POSE_POSITION_QUANTUM_M * 1e6:g} μm）：")
        for key, (count, ratio) in _histogram(pos_steps).items():
            print(f"    {key:>3} 格: {count:4d} 拍 ({ratio * 100:5.1f}%)")

        print("\n折算速度：")
        print(f"    角速度 峰值 {math.degrees(max(ang_speeds)):.2f}°/s · "
              f"p95 {math.degrees(_pct(ang_speeds, 0.95)):.2f}°/s")
        print(f"    线速度 峰值 {max(pos_speeds) * 1000:.3f}mm/s · "
              f"p95 {_pct(pos_speeds, 0.95) * 1000:.3f}mm/s")

        median_dt = _pct(dts, 0.5)
        floor_ang = 3 * POSE_ANGLE_QUANTUM_RAD / median_dt
        floor_pos = 3 * POSE_POSITION_QUANTUM_M / median_dt
        tol_ang = max(math.radians(config.CAPTURE_SETTLE_ANGLE_DEG_S), floor_ang)
        tol_pos = max(config.CAPTURE_SETTLE_SPEED_MM_S / 1000.0, floor_pos)
        print(f"\n对照（quantum_slack=3 · 中位 dt {median_dt * 1000:.1f}ms）：")
        print(f"    角容差 = max({config.CAPTURE_SETTLE_ANGLE_DEG_S:g}°/s, "
              f"3 格/{median_dt * 1000:.0f}ms) = {math.degrees(tol_ang):.2f}°/s")
        print(f"    线容差 = max({config.CAPTURE_SETTLE_SPEED_MM_S:g}mm/s, "
              f"3 格/{median_dt * 1000:.0f}ms) = {tol_pos * 1000:.3f}mm/s")
        print("\n提示：若「≥4 格」占比可观（常态抖动比 3 格地板大），把 "
              "wait_until_settled 的 quantum_slack 从 3 调到 4~6 再实测一轮。")
        return 0
    finally:
        arm.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
