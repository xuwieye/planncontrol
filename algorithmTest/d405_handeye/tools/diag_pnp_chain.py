# -*- coding: utf-8 -*-
"""PnP / 数据时序 深入诊断：找出相机侧与臂侧运动不一致的根源。

测试项：
  A. pose_to_matrix(flange_pose) 与 pose.json 里的 flange_matrix 是否一致
  B. 同一 pose 的 3 帧图像，PnP 结果是否一致（检出噪声 / 帧时序）
  C. 三种畸变模型假设（原样 / 取负 / 零畸变）下，运动一致性哪个更好
  D. 时序交叉相关：图像是否对应着"上一个位置"的臂位姿（缓冲帧滞后）
  E. 蒙特卡洛：角点加 0.3px 噪声后 PnP 姿态的散布（检出的理论噪声地板）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils import transforms  # noqa: E402
from calib.board import BoardDetector  # noqa: E402


def load_session(session: Path):
    meta = json.loads((session / "meta.json").read_text(encoding="utf-8"))
    intr = meta.get("color_intrinsics") or (meta.get("camera") or {}).get("color_intrinsics") or {}
    K = np.array([[intr["fx"], 0, intr["ppx"]], [0, intr["fy"], intr["ppy"]],
                  [0, 0, 1.0]], dtype=np.float64)
    D = np.array(intr["coeffs"][:5], dtype=np.float64)
    rows = []
    for sub in sorted((session / "samples").glob("pose_*")):
        pj = sub / "pose.json"
        if not pj.exists():
            continue
        payload = json.loads(pj.read_text(encoding="utf-8"))
        if not payload.get("flange_pose") or not payload.get("T_cam_board"):
            continue
        rows.append({
            "dir": sub, "payload": payload,
            "F": transforms.pose_to_matrix([float(v) for v in payload["flange_pose"]]),
            "C": np.asarray(payload["T_cam_board"], dtype=np.float64),
        })
    return meta, K, D, rows


def pnp_from_corners(detector, corners, ids, K, D, undistort=True):
    obj, img = detector.board.matchImagePoints(corners, ids)
    obj = np.asarray(obj, dtype=np.float64).reshape(-1, 1, 3)
    img = np.asarray(img, dtype=np.float64).reshape(-1, 1, 2)
    if undistort:
        pts = cv2.undistortPoints(img, K, D)
        ok, rvec, tvec = cv2.solvePnP(obj, pts, np.eye(3), None,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
    else:
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    return transforms.transform(rvec, tvec)


def rel_angle_deg(A, B):
    """A、B 为两个 4×4，返回二者旋转部分夹角。"""
    R = transforms.rotation_of(A) @ transforms.rotation_of(B).T
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def motion_stats(F, C):
    """相邻配对：臂转角、相机转角、差。"""
    arms, cams, mism = [], [], []
    for i in range(len(F) - 1):
        A = transforms.invert(F[i]) @ F[i + 1]
        B = C[i + 1] @ transforms.invert(C[i])
        aa = transforms.rotation_angle_deg(A)
        ca = transforms.rotation_angle_deg(B)
        arms.append(aa)
        cams.append(ca)
        mism.append(abs(aa - ca))
    return np.array(arms), np.array(cams), np.array(mism)


def main() -> int:
    session = Path(sys.argv[1] if len(sys.argv) > 1 else
                   "calib_data/session_20260929_100102")
    if not session.is_absolute():
        session = (ROOT / session).resolve()
    meta, K, D, rows = load_session(session)
    print(f"会话 {session.name}：{len(rows)} 样本")
    print(f"D(原样) = {np.round(D, 6).tolist()}")

    # ---------- A. 欧拉角约定验证 ----------
    print("\n== A. pose_to_matrix 与 pose.json flange_matrix 对照 ==")
    worst = 0.0
    for r in rows:
        stored = np.asarray(r["payload"]["flange_matrix"], dtype=np.float64)
        err = float(np.max(np.abs(stored - r["F"])))
        worst = max(worst, err)
    print(f"全部样本最大矩阵差: {worst:.3e}  （<1e-9 说明欧拉约定正确）")

    # ---------- 检出（只跑一次） ----------
    detector = BoardDetector()
    detector.set_camera(K, D)
    det_cache = {}
    for r in rows:
        det_cache[r["dir"]] = []
        for jpg in sorted(r["dir"].glob("color_*.jpg")):
            image = cv2.imread(str(jpg))
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            det = detector.detect(gray)
            det_cache[r["dir"]].append(det if det.ok else None)

    # ---------- B. 同点位 3 帧一致性 ----------
    print("\n== B. 同一点位 3 帧的 PnP 一致性（臂静止，差应 <0.2°/1mm）==")
    print(f"{'样本':<10} {'帧数':<5} {'最大转角差°':<12} {'最大平移差mm':<12} {'最大角度绝对值°':<10}")
    worst_frames = []
    for r in rows:
        ests = [pnp_from_corners(detector, d.corners, d.ids, K, D)
                for d in det_cache[r["dir"]] if d is not None]
        ests = [e for e in ests if e is not None]
        if len(ests) < 2:
            continue
        ang = max(rel_angle_deg(ests[a], ests[b])
                  for a in range(len(ests)) for b in range(a + 1, len(ests)))
        tr = max(float(np.linalg.norm(ests[a][:3, 3] - ests[b][:3, 3]) * 1000)
                 for a in range(len(ests)) for b in range(a + 1, len(ests)))
        # 相对首帧自身姿态变化（衡量帧间姿态抖动）
        worst_frames.append((ang, tr))
        print(f"{r['dir'].name:<10} {len(ests):<5} {ang:<12.3f} {tr:<12.3f}")
    if worst_frames:
        wa = np.array([w[0] for w in worst_frames])
        wt = np.array([w[1] for w in worst_frames])
        print(f"汇总: 转角差 中位 {np.median(wa):.3f}° 最大 {wa.max():.3f}°；"
              f"平移差 中位 {np.median(wt):.3f}mm 最大 {wt.max():.3f}mm")

    # ---------- C. 畸变模型假设对比 ----------
    print("\n== C. 畸变模型假设对比（运动一致性中位差，越小越好）==")
    configs = {
        "原样(undistort)": (D, True),
        "取负(undistort)": (-D, True),
        "零畸变(undistort)": (np.zeros(5), True),
        "原样(直投)": (D, False),
    }
    for name, (dd, undist) in configs.items():
        Cs = []
        ok = True
        for r in rows:
            got = None
            for d in det_cache[r["dir"]]:
                if d is None:
                    continue
                est = pnp_from_corners(detector, d.corners, d.ids, K, dd, undistort=undist)
                if est is not None:
                    got = est
                    break
            if got is None:
                ok = False
                break
            Cs.append(got)
        if not ok or len(Cs) != len(rows):
            print(f"{name:<18} 有帧解不出，跳过")
            continue
        F = [r["F"] for r in rows]
        arms, cams, mism = motion_stats(F, Cs)
        # 逐样本偏差（用 park 闭式解）
        from calib import solver
        try:
            X = solver.calibrate_closed_form(F, Cs, "park")
            errs = solver.sample_errors(F, Cs, X)
            dev_t = np.median([e[0] for e in errs])
            dev_r = np.median([e[1] for e in errs])
        except Exception as exc:  # noqa: BLE001
            dev_t, dev_r = float("nan"), float("nan")
        print(f"{name:<18} 臂/相机转角差 中位 {np.median(mism):6.3f}° 最大 {mism.max():6.3f}° | "
              f"park 逐样本偏差 {dev_t:8.2f}mm {dev_r:6.3f}°")

    # ---------- D. 时序交叉相关（帧滞后检测） ----------
    print("\n== D. 时序滞后检测（图像是否对应上一位置）==")
    F = [r["F"] for r in rows]
    C = [r["C"] for r in rows]
    arms = []
    for i in range(len(F) - 1):
        A = transforms.invert(F[i]) @ F[i + 1]
        arms.append(transforms.rotation_angle_deg(A))
    cams = []
    for i in range(len(C) - 1):
        B = C[i + 1] @ transforms.invert(C[i])
        cams.append(transforms.rotation_angle_deg(B))
    arms = np.array(arms)
    cams = np.array(cams)
    for lag in (-2, -1, 0, 1, 2):
        pairs_a = []
        pairs_c = []
        for k in range(max(0, -lag), min(len(arms), len(cams) - lag)):
            pairs_c.append(cams[k])
            pairs_a.append(arms[k + lag])
        if len(pairs_a) < 5:
            continue
        pa = np.array(pairs_a)
        pc = np.array(pairs_c)
        mm = np.median(np.abs(pa - pc))
        print(f"lag={lag:+d}: 中位转角差 {mm:6.3f}° (n={len(pa)})")

    # ---------- E. 蒙特卡洛：0.3px 角点噪声的理论散布 ----------
    print("\n== E. 蒙特卡洛：角点 0.3px 噪声下 PnP 姿态散布（理论噪声地板）==")
    rng = np.random.default_rng(0)
    r = rows[0]
    det = next((d for d in det_cache[r["dir"]] if d is not None), None)
    if det is not None:
        base = pnp_from_corners(detector, det.corners, det.ids, K, D)
        angles, trans = [], []
        for _ in range(200):
            noisy = det.corners.astype(np.float64) + rng.normal(0, 0.3, det.corners.shape)
            est = pnp_from_corners(detector, noisy.astype(np.float32), det.ids, K, D)
            if est is None:
                continue
            angles.append(rel_angle_deg(base, est))
            trans.append(float(np.linalg.norm(base[:3, 3] - est[:3, 3]) * 1000))
        if angles:
            print(f"200 次重采样: 转角散布中位 {np.median(angles):.3f}° "
                  f"p95 {np.percentile(angles, 95):.3f}°；"
                  f"平移散布中位 {np.median(trans):.3f}mm p95 {np.percentile(trans, 95):.3f}mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
