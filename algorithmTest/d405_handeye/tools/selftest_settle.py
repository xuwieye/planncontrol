# -*- coding: utf-8 -*-
"""停稳判定（wait_until_settled）单元自检 —— **不接硬件、不接相机**。

跑法（在 d405_handeye 目录，用 work 环境）::

    python tools/selftest_settle.py

背景（2026-09-28 现场）：控制器上报的笛卡尔位姿是量化的 —— 姿态 0.001 rad
（≈0.0573°）/格、位置 1μm/格；旧判定拿固定阈值（1°/s、50ms 轮询 ⇒ 每拍只允许
0.87 mrad）去比，**比一个上报台阶还小**：读数只跳最后一位就判「在动」，
机械臂明明停着也报 `停稳超时（>20s）`（一天里几十次，全是误报）。

本自检用「剧本位姿序列」冒充控制器读数（monkeypatch ``current_pose``），
把修好后的判定逻辑钉死：

1. 恒定读数 → 通过（基线）；
2. ±2 个上报台阶的持续抖动 → 通过   ← 旧代码必失败，回归锚点；
3. 单拍尖峰：孤立的 → 容忍（不清零）；连续的 → 会清零（不放过真动）；
4. 持续运动（20mm/s、10°/s）→ 不通过（真动不能放过）；
5. 跨 ±180° 回绕的小步 → 通过（wrap 修复；旧代码必失败）；
6. ``last_settle_stats`` 字段完整（超时文案 / 诊断依赖它）。

全部通过退出码 0；任一失败打印原因并退出码 1。
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robot.arm_client import (  # noqa: E402
    POSE_ANGLE_QUANTUM_RAD,
    ArmClient,
    _wrap_pi,
)

_RESULTS = []
_STATS = []

#: 一个正常采集位姿（rpy 取了接近现场基线的值）
BASE_POSE = [0.5, 0.0, 0.3, -3.0, -0.6, -0.4]

EXPECTED_STAT_KEYS = {
    "settled", "elapsed_s", "samples", "resets", "max_linear_m_s",
    "max_angular_rad_s", "worst_ratio", "lin_tol_m_s", "ang_tol_rad_s",
    "quantum_slack", "spike_budget",
}


def check(name: str, ok: bool, detail: str = "") -> None:
    _RESULTS.append((name, bool(ok)))
    mark = "OK  " if ok else "FAIL"
    print(f"  [{mark}] {name}" + (f"\n         → {detail}" if detail and not ok else ""))


def make_client(pose_fn):
    """造一个不连硬件的 ArmClient：``_arm`` 占位骗过 ``_require``，
    ``current_pose`` 换成剧本函数 ``pose_fn(第几次调用, monotonic 时刻)``。"""
    client = ArmClient()
    client._arm = object()  # 本自检不会真的调 SDK
    state = {"calls": 0}

    def scripted() -> list:
        state["calls"] += 1
        return list(pose_fn(state["calls"], time.monotonic()))

    client.current_pose = scripted  # 实例属性遮蔽原方法，仅本自检使用
    return client


# ====================================================================== 用例
def case_constant() -> None:
    print("\n[1] 恒定读数（机械臂真停着）")
    client = make_client(lambda n, t: BASE_POSE)
    ok = client.wait_until_settled(settle_ms=250, timeout_s=2.0)
    stats = client.last_settle_stats or {}
    _STATS.append(stats)
    check("通过", ok and stats.get("settled") is True, f"stats={stats}")
    check("通过得足够快（<1.5s）", float(stats.get("elapsed_s") or 9) < 1.5,
          f"elapsed={stats.get('elapsed_s')}")


def case_quantization_dither() -> None:
    print("\n[2] ±2 个上报台阶的持续抖动（量化抖动；旧代码必失败）")
    # 每拍在 0 和 +2 格之间跳：旧代码 2×1e-3/0.05 ≈ 0.04 rad/s > 0.01745 → 必超；
    # 新代码容差含「3 格/dt」地板 → 通过。

    def pose(n: int, t: float) -> list:
        p = list(BASE_POSE)
        p[3] = BASE_POSE[3] + (2 * POSE_ANGLE_QUANTUM_RAD if n % 2 else 0.0)
        return p

    client = make_client(pose)
    ok = client.wait_until_settled(settle_ms=250, timeout_s=2.0)
    stats = client.last_settle_stats or {}
    _STATS.append(stats)
    check("通过（量化台阶不冤杀）", ok, f"stats={stats}")


def case_isolated_spikes() -> None:
    print("\n[3] 单拍尖峰：孤立的 → 容忍；连续的 → 清零")

    # 3a：只在第 5 拍来一次 +5 格尖峰 → 安静段不该被打断（resets == 0）
    def one_spike(n: int, t: float) -> list:
        p = list(BASE_POSE)
        if n == 5:
            p[3] = BASE_POSE[3] + 5 * POSE_ANGLE_QUANTUM_RAD
        return p

    client = make_client(one_spike)
    ok = client.wait_until_settled(settle_ms=400, timeout_s=2.0)
    stats = client.last_settle_stats or {}
    _STATS.append(stats)
    check("孤立单拍尖峰 → 通过、且没有发生清零",
          ok and int(stats.get("resets") or 0) == 0, f"stats={stats}")

    # 3b：同一段安静里出现两次独立尖峰（第 5、9 拍）→ 超出预算（1）→
    # 清零后重来；等安静下来仍应通过
    def two_spikes(n: int, t: float) -> list:
        p = list(BASE_POSE)
        if n in (5, 9):
            p[3] = BASE_POSE[3] + 5 * POSE_ANGLE_QUANTUM_RAD
        return p

    client = make_client(two_spikes)
    ok = client.wait_until_settled(settle_ms=400, timeout_s=2.0)
    stats = client.last_settle_stats or {}
    _STATS.append(stats)
    check("两次独立尖峰 → 超出预算触发清零（之后仍能通过）",
          ok and int(stats.get("resets") or 0) >= 1, f"stats={stats}")


def case_real_motion() -> None:
    print("\n[4] 持续运动（20mm/s、10°/s）—— 必须拦下")
    state = {"t0": None}

    def pose(n: int, t: float) -> list:
        if state["t0"] is None:
            state["t0"] = t
        elapsed = t - state["t0"]
        p = list(BASE_POSE)
        p[0] = BASE_POSE[0] + 0.020 * elapsed                # 20 mm/s
        p[3] = BASE_POSE[3] + math.radians(10.0) * elapsed    # 10°/s
        return p

    client = make_client(pose)
    ok = client.wait_until_settled(settle_ms=300, timeout_s=1.5)
    stats = client.last_settle_stats or {}
    _STATS.append(stats)
    check("不通过（没有误判成停稳）", not ok, f"stats={stats}")
    check("统计里能看出超阈（worst_ratio > 1、峰值 ≥ 15mm/s）",
          float(stats.get("worst_ratio") or 0) > 1.0
          and float(stats.get("max_linear_m_s") or 0) >= 0.015,
          f"stats={stats}")


def case_wrap_pi() -> None:
    print("\n[5] 跨 ±180° 回绕的小步（旧代码必失败）")
    v1 = -math.pi + 0.0002
    v2 = math.pi - 0.0002   # 与 v1 是同一物理姿态（正好差 2π）

    def pose(n: int, t: float) -> list:
        p = list(BASE_POSE)
        p[3] = v1 if n % 2 else v2
        return p

    client = make_client(pose)
    ok = client.wait_until_settled(settle_ms=250, timeout_s=2.0)
    stats = client.last_settle_stats or {}
    _STATS.append(stats)
    check("通过（回绕差被折成 0.0004 rad）", ok, f"stats={stats}")
    check("_wrap_pi 折叠正确", abs(_wrap_pi(2 * math.pi - 0.001) + 0.001) < 1e-12,
          f"_wrap_pi={_wrap_pi(2 * math.pi - 0.001)}")


def case_stats_shape() -> None:
    print("\n[6] last_settle_stats 结构（超时文案 / 诊断依赖它）")
    missing = [i for i, stats in enumerate(_STATS) if not EXPECTED_STAT_KEYS <= set(stats)]
    check(f"{len(_STATS)} 组统计字段齐全", not missing, f"缺字段的组：{missing}")
    bad_types = [i for i, stats in enumerate(_STATS)
                 if not isinstance(stats.get("settled"), bool)
                 or not isinstance(stats.get("resets"), int)]
    check("关键字段类型正确（settled=bool、resets=int）", not bad_types,
          f"类型不对的组：{bad_types}")


# ====================================================================== 入口
def main() -> int:
    print("=" * 72)
    print("停稳判定单元自检（假读数；不接硬件/相机）")
    print("=" * 72)
    started = time.monotonic()
    try:
        case_constant()
        case_quantization_dither()
        case_isolated_spikes()
        case_real_motion()
        case_wrap_pi()
        case_stats_shape()
    except Exception as exc:  # noqa: BLE001 - 自检自己崩了也要报清楚
        import traceback

        traceback.print_exc()
        check("自检过程未抛异常", False, f"{type(exc).__name__}: {exc}")

    failed = [name for name, ok in _RESULTS if not ok]
    print("\n" + "=" * 72)
    print(f"用时 {time.monotonic() - started:.1f}s")
    if failed:
        print(f"FAIL：{len(failed)} 项未通过")
        for name in failed:
            print(f"  - {name}")
        return 1
    print(f"PASS：{len(_RESULTS)} 项全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
