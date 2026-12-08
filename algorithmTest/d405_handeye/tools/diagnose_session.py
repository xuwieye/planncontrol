# -*- coding: utf-8 -*-
"""会话数据质量诊断：找出"解算结果很糟"是哪些样本造成的。

用法::

    python tools/diagnose_session.py calib_data/session_20260929_100102 [--method tsai]

诊断内容：

* 每个样本的臂位姿、板距离、PnP RMS、角点数；
* 相邻运动的臂/相机转角差（运动一致性，正常应 <0.1°）；
* 两两配对的全矩阵不匹配（找离群样本：某样本与所有人的不匹配都大 ⇒ 它坏）；
* 留一法（leave-one-out）重解主方法，看剔除哪个样本后误差塌缩。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils import transforms  # noqa: E402
from calib import solver  # noqa: E402


def load_observations(session_dir: Path):
    rows = []
    for sub in sorted((session_dir / "samples").glob("pose_*")):
        pose_path = sub / "pose.json"
        if not pose_path.exists():
            continue
        payload = json.loads(pose_path.read_text(encoding="utf-8"))
        if not payload.get("flange_pose") or not payload.get("T_cam_board"):
            continue
        F = transforms.pose_to_matrix([float(v) for v in payload["flange_pose"]])
        C = np.asarray(payload["T_cam_board"], dtype=np.float64)
        board = payload.get("board") or {}
        rows.append({
            "name": sub.name,
            "F": F, "C": C,
            "rms_px": float(board.get("rms_px") or 0.0),
            "corners": int(board.get("corners") or 0),
            "distance_m": float(board.get("distance_m") or 0.0),
            "flange_display": payload.get("flange_pose_display"),
        })
    return rows


def pair_mismatch(Fi, Fi_1, Ci, Cj):
    """返回 (臂转角°, 相机转角°, 差°)：A = Fi⁻¹Fj 与 B = Cj·Ci⁻¹ 应同角。"""
    A = transforms.invert(Fi) @ Fi_1
    B = Cj @ transforms.invert(Ci)
    aa = transforms.rotation_angle_deg(A)
    ba = transforms.rotation_angle_deg(B)
    return aa, ba, abs(aa - ba)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("session", help="会话目录，如 calib_data/session_20260929_100102")
    ap.add_argument("--method", default="park", help="留一实测用的方法（默认 park）")
    args = ap.parse_args()

    session = Path(args.session)
    if not session.is_absolute():
        session = (Path.cwd() / session).resolve()
    rows = load_observations(session)
    count = len(rows)
    print(f"会话 {session.name}：{count} 个可用样本\n")
    if count < 4:
        print("样本太少，无法给出有意义的诊断")
        return 1

    F = [r["F"] for r in rows]
    C = [r["C"] for r in rows]

    # ---------------- 样本概览 ----------------
    print("== 样本概览 ==")
    print(f"{'样本':<10} {'臂位置(mm)':<26} {'距离(m)':<8} {'rms(px)':<8} {'角点':<5}")
    for r in rows:
        p = r["F"][:3, 3] * 1000.0
        print(f"{r['name']:<10} ({p[0]:8.1f},{p[1]:8.1f},{p[2]:8.1f})   "
              f"{r['distance_m']:<8.3f} {r['rms_px']:<8.3f} {r['corners']:<5}")

    # ---------------- 臂位姿多样性 ----------------
    positions = np.stack([r["F"][:3, 3] for r in rows])
    span_mm = (positions.max(axis=0) - positions.min(axis=0)) * 1000.0
    print(f"\n臂位置跨度 (mm): x={span_mm[0]:.1f} y={span_mm[1]:.1f} z={span_mm[2]:.1f}")
    dist_vals = [r["distance_m"] for r in rows]
    print(f"板距相机 (m): min={min(dist_vals):.3f} max={max(dist_vals):.3f}")

    # ---------------- 相邻运动一致性 ----------------
    print("\n== 相邻运动一致性（臂转角 vs 相机转角，差应 <0.1°）==")
    print(f"{'配对':<22} {'臂转角°':<10} {'相机转角°':<11} {'差°':<9}")
    for i in range(count - 1):
        aa, ba, mm = pair_mismatch(F[i], F[i + 1], C[i], C[i + 1])
        flag = " ⚠" if mm > 0.5 else ""
        print(f"{rows[i]['name']}->{rows[i+1]['name']:<10} {aa:<10.3f} {ba:<11.3f} {mm:<9.3f}{flag}")

    # ---------------- 两两配对 + 离群检测 ----------------
    print("\n== 两两配对不匹配矩阵（行中位 = 该样本的离群程度，°）==")
    n = count
    mismatch = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            _, _, mm = pair_mismatch(F[i], F[j], C[i], C[j])
            mismatch[i, j] = mm
    med = np.median([np.median(np.delete(mismatch[i], i)) for i in range(n)])
    print(f"全体中位不匹配: {med:.3f}°")
    order = np.argsort([-np.median(np.delete(mismatch[i], i)) for i in range(n)])
    print("离群程度排序（前 5）:")
    for idx in order[:5]:
        med_i = np.median(np.delete(mismatch[idx], idx))
        print(f"  {rows[idx]['name']}: 中位 {med_i:.3f}°")

    # ---------------- 留一法重解 ----------------
    print(f"\n== 留一法（方法 {args.method}）==")
    print(f"{'剔除':<10} {'平移偏差mm':<12} {'旋转偏差°':<11}")

    def metrics(Fs, Cs, method):
        X = solver.calibrate_closed_form(Fs, Cs, method)
        errs = solver.sample_errors(Fs, Cs, X)
        t = np.median([e[0] for e in errs])
        rr = np.median([e[1] for e in errs])
        return t, rr

    base_t, base_r = metrics(F, C, args.method)
    print(f"{'(全量)':<10} {base_t:<12.3f} {base_r:<11.3f}")
    worst = None
    for i in range(n):
        Fs = [F[k] for k in range(n) if k != i]
        Cs = [C[k] for k in range(n) if k != i]
        try:
            t, rr = metrics(Fs, Cs, args.method)
        except Exception as exc:  # noqa: BLE001
            print(f"{rows[i]['name']:<10} 解失败: {exc}")
            continue
        improvement = base_t - t
        flag = "  <-- 明显变好" if improvement > max(5.0, 0.3 * base_t) else ""
        print(f"{rows[i]['name']:<10} {t:<12.3f} {rr:<11.3f}{flag}")
        if worst is None or t < worst[1]:
            worst = (rows[i]["name"], t)
    if worst and worst[1] < base_t:
        print(f"剔除 {worst[0]} 后平移偏差降到 {worst[1]:.3f}mm")

    # ---------------- 所有方法在数据上的输出 ----------------
    print("\n== 全量数据各方法输出（对照）==")
    for method in solver.METHODS:
        try:
            X = solver.calibrate_closed_form(F, C, method)
            errs = solver.sample_errors(F, C, X)
            t = np.median([e[0] for e in errs])
            rr = np.median([e[1] for e in errs])
            print(f"{method:<12} 平移偏差中位 {t:8.3f}mm  旋转偏差中位 {rr:7.3f}°")
        except Exception as exc:  # noqa: BLE001
            print(f"{method:<12} 失败: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
