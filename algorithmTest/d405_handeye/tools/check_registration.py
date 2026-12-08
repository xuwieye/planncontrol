# -*- coding: utf-8 -*-
"""配准诊断：这次「配准拼接」到底有没有用？ICP 有没有在**滑**？（只读点云，不用开 GUI）

为什么要它（2026-09-24 真机发现）：点完「配准拼接」跟「直接拼接」看起来一模一样。原因必须分成两类
才能下手：

* **真没什么可改**：机械臂位姿 + 手眼 X 已经把点对到毫米级，ICP 只能微调 → 两个按钮本来就该一样；
* **ICP 在滑**：盒内表面若是光滑/低结构（大平面、球壳、釉面），point-to-plane 的代价对「沿表面滑动 /
  绕曲率中心转」几乎不惩罚 —— ICP 会漂出几十 mm，而 **fitness 依然很好看**。那不算精度提升。

本工具把这两类分开，输出三块：

1. **几何约束够不够**：盒内点云的 6×6 法方程（就是 point-to-plane ICP 在解的那个 Hessian）
   特征谱。最小特征值对应的运动 = **几乎自由的自由度**（往哪滑、绕哪转），
   再附一张法线各向异性表（法线全平行 = 约束差）；
2. **贴合度前后对比**：相邻对在「机械臂位姿」与「ICP 结果」下，**点到局部平面**距离的中位（mm）。
   只有后者明显更小，才叫配准有用（界面日志里那条「配对贴合度」就是同一个量）；
3. **一句话结论** + 建议。

用法::

    python tools/check_registration.py                       # 最新会话 + 会话里的 roi.json
    python tools/check_registration.py --list                 # 看有哪些会话
    python tools/check_registration.py --session scan_xxx --no-icp    # 只做几何分析（秒级）
    python tools/check_registration.py <会话> --indices 1 2 3         # 只看这几个样本

注：Hessian 的旋转列按「点云 RMS 半径」归一化，这样平移/旋转两类自由度可以放在一起比量级；
这是**必要条件**式判据（几何允许滑 ≠ 一定滑），但「约束比 <1e-3」时基本可以确定修正量不可信。
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import config                                       # noqa: E402
from calib import cloud, register, stitch          # noqa: E402

AXIS_NAMES = ("X", "Y", "Z")


def load_session_samples(session: Path, indices=None):
    """读会话里的样本（只读 scan.json + npz；坏样本跳过）。"""
    samples = []
    for folder in sorted((session / "samples").glob("scan_*")):
        suffix = folder.name.split("_")[-1]
        index = int(suffix) if suffix.isdigit() else 0
        if indices and index not in indices:
            continue
        try:
            scan = json.loads((folder / "scan.json").read_text(encoding="utf-8"))
        except Exception:                                  # noqa: BLE001
            continue
        if not scan.get("flange_matrix"):
            continue
        name = (scan.get("cloud") or {}).get("file") or "cloud_00.npz"
        try:
            data = cloud.load_npz(folder / name)
        except Exception:                                  # noqa: BLE001
            continue
        samples.append({"name": folder.name, "index": index, "xyz": data["xyz"],
                        "rgb": data.get("rgb"),
                        "flange_matrix": scan["flange_matrix"]})
    return samples


def box_points(sample, X, low, high) -> np.ndarray:
    """按**基座系**裁剪盒取出这个样本**相机系**里的那些点（与 register 内部同一套做法）。"""
    pose = np.asarray(sample["flange_matrix"], dtype=np.float64).reshape(4, 4)
    xyz = np.asarray(sample["xyz"], dtype=np.float64).reshape(-1, 3)
    inside = cloud.box_mask(cloud.transform(xyz, pose @ X), low, high)
    return xyz[inside]


def spectrum(points: np.ndarray, settings, o3d):
    """盒内点云的约束谱：``(λ 升序, 特征向量, 法线各向异性, 点数)``。

    ``J = [nᵀ, ((p-c)×n)ᵀ / r]``（r = 点云 RMS 半径，把旋转列归一化到和平移可比），
    ``H = JᵀJ / N`` 的 6 个特征值就是「沿 6 个方向动一下，表面被推离多少」：
    最小的那个方向几乎不改变代价 → ICP 会往那儿滑。
    """
    pcd = register.prepare_pcd(points, settings, o3d)       # 体素 + 法线（与配准同参）
    pts, normals = register.pcd_arrays(pcd)
    if len(pts) < 50 or normals is None:
        return None
    center = pts.mean(axis=0)
    radius = float(np.sqrt(np.mean(np.sum((pts - center) ** 2, axis=1)))) or 1.0
    jacobian = np.hstack([normals, np.cross(pts - center, normals) / radius])
    values, vectors = np.linalg.eigh(jacobian.T @ jacobian / len(pts))
    isotropy = np.linalg.eigvalsh(normals.T @ normals / len(normals))
    return values, vectors, isotropy, len(pts)


def describe_motion(vector: np.ndarray) -> str:
    """把一个 6 维运动拆成人话：平移占多少（方向）、旋转占多少（轴）。"""
    translation, rotation = vector[:3], vector[3:]
    t_norm, r_norm = float(np.linalg.norm(translation)), float(np.linalg.norm(rotation))
    total = t_norm + r_norm
    if total <= 0:
        return "（零向量）"
    bits = []
    if t_norm > 0.05 * total:
        axis = AXIS_NAMES[int(np.argmax(np.abs(translation)))]
        bits.append(f"平移 {100 * t_norm / total:.0f}%（主要沿 {axis}"
                    f"{'+' if translation[np.argmax(np.abs(translation))] > 0 else '-'}）")
    if r_norm > 0.05 * total:
        axis = AXIS_NAMES[int(np.argmax(np.abs(rotation)))]
        bits.append(f"旋转 {100 * r_norm / total:.0f}%（主要绕 {axis}）")
    return " + ".join(bits)


def verdict_for_ratio(ratio: float) -> str:
    if ratio < 1e-3:
        return "**几乎自由**（ICP 会沿这个方向滑）"
    if ratio < 1e-2:
        return "偏弱（容易滑一点）"
    return "够紧"


def print_geometry(samples, X, low, high, settings, o3d):
    print("== ① 盒内点云：够不够“立体”（约束够，ICP 才滑不动）")
    pooled = None
    for sample in samples:
        points = box_points(sample, X, low, high)
        total = np.asarray(sample["xyz"]).shape[0]
        result = spectrum(points, settings, o3d)
        if result is None:
            print(f"   {sample['name']}: 盒内 {len(points)} 点 —— 太少，跳过")
            continue
        values, _, isotropy, used = result
        ratio = float(values[0] / values[-1])
        print(f"   {sample['name']}: 盒内 {len(points):6,}/{total:,} 点 → 配准用 {used:6,} 点  "
              f"约束比 λmin/λmax = {ratio:.2e}  {verdict_for_ratio(ratio)}")
        pooled = values if pooled is None else pooled + values
    if pooled is not None:
        ratio = float(pooled[0] / pooled[-1])
        print(f"   合计（各样本相加，≈ 一对样本的约束）：λmin/λmax = {ratio:.2e}  "
              f"{verdict_for_ratio(ratio)}")

    # 只对第一个样本把细节摊开（最弱/最强方向 + 法线分布）
    first = samples[0]
    result = spectrum(box_points(first, X, low, high), settings, o3d)
    if result is None:
        return
    values, vectors, isotropy, used = result
    print(f"\n   细节（{first['name']}）：")
    for order, index in enumerate(range(len(values) - 1, -1, -1)):
        tag = "最强" if order == 0 else ("**最弱**" if order == len(values) - 1 else "　　")
        print(f"     {tag} λ{index + 1} = {values[index]:.3e}  "
              f"{describe_motion(vectors[:, index])}")
    print("     法线方向分布（三个特征值，和 = 1）："
          + " / ".join(f"{100 * value:.0f}%" for value in np.sort(isotropy)[::-1])
          + "（第一个接近 100% = 法线几乎全平行，约束最差）")
    print("     （旋转列按点云 RMS 半径归一化过，所以平移/旋转两类自由度可以直接比量级）")


def print_pairs(samples, X, low, high, settings, o3d):
    print("\n== ② 贴合度（相邻对·点到局部平面中位，mm）：机械臂位姿 vs 配准结果")
    log_lines = []
    report = register.register(samples, X, (low, high), settings=settings,
                               on_progress=lambda percent, text: None,
                               on_log=lambda level, message: log_lines.append((level, message)))
    arm_poses = [np.asarray(item["flange_matrix"]) @ X for item in samples]
    pcds = []
    for sample in samples:
        points = box_points(sample, X, low, high)
        pcds.append(register.prepare_pcd(points, settings, o3d) if len(points) else None)

    print("   对         机械臂位姿   ICP 之后      fit")
    for record in report["edges"]:
        i, j = int(record["i"]), int(record["j"])
        if pcds[i] is None or pcds[j] is None:
            continue
        before = register.fit_quality(pcds[j], pcds[i], register.relative_pose(arm_poses, i, j))
        after = register.fit_quality(pcds[j], pcds[i], np.asarray(record["matrix"]))
        print(f"   {samples[i]['name'][-3:]}-{samples[j]['name'][-3:]}      "
              f"{before.get('plane_mm', float('nan')):8.2f}   "
              f"{after.get('plane_mm', float('nan')):8.2f}   {record['fitness']:.3f}")
    for record in report["dropped"]:
        # 真实原因 + 真实结果：修正量闸拦下的边不再打印「fit < 门槛」的错误文案
        print("   " + register.describe_edge(record))

    overlap = report.get("overlap") or {}
    print(f"\n   中位修正：{report['median_mm']:.2f}mm / {report['median_deg']:.3f}°")
    if overlap:
        arm_mm, icp_mm = float(overlap["arm_mm"]), float(overlap["icp_mm"])
        print(f"   配对贴合度中位：机械臂位姿 {arm_mm:.2f}mm → 配准后 {icp_mm:.2f}mm")
        if icp_mm < arm_mm - 0.5:
            print(f"   → 配准**真的变好了**（少 {arm_mm - icp_mm:.2f}mm）")
        elif icp_mm < arm_mm + 0.5:
            print("   → 配准**基本没变**：机械臂位姿本来就在噪声尺度，那几个 mm 的修正"
                  "不是精度提升（光滑/对称物体上 point-to-plane 的解不止一个）")
        else:
            print("   → 配准后**反而更松**：这批边里有过配错的（看上面被丢弃的边）")
    return report, overlap


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="④页「配准拼接」诊断：有用吗？在滑吗？")
    parser.add_argument("session", nargs="?", help="会话目录或名字（默认最新）")
    parser.add_argument("--session", dest="session_opt", help="同上")
    parser.add_argument("--list", action="store_true", help="列出可用会话")
    parser.add_argument("--indices", type=int, nargs="+", help="只看这几个样本序号")
    parser.add_argument("--no-icp", action="store_true", help="只做几何分析（不跑 ICP，秒级）")
    args = parser.parse_args(argv)

    root = Path(config.STITCH_ROOT)
    sessions = sorted(item for item in root.glob("scan_*") if item.is_dir())
    if args.list:
        for item in sessions:
            roi = "有 roi.json" if (item / "roi.json").exists() else "无 roi.json"
            count = len(list((item / "samples").glob("scan_*")))
            print(f"  {item.name}   {count} 个样本   {roi}")
        return 0
    if not sessions:
        print(f"没有会话：{root}")
        return 1
    if args.session or args.session_opt:
        wanted = args.session or args.session_opt
        session = next((item for item in sessions
                        if item.name == wanted or str(item) == wanted), None)
        if session is None:
            print(f"找不到会话 {wanted!r}（--list 看有哪些）")
            return 1
    else:
        session = sessions[-1]

    try:
        o3d, _ = register.require_open3d()
    except register.RegisterError as error:
        print(error)
        return 1

    meta = json.loads((session / "meta.json").read_text(encoding="utf-8"))
    handeye = meta.get("handeye") or {}
    if not handeye.get("X"):
        print(f"{session.name} 的 meta.json 里没有手眼结果（handeye.X）—— 先在③页求解并存盘")
        return 1
    X = np.asarray(handeye["X"], dtype=np.float64).reshape(4, 4)
    archive = stitch.load_roi(session)
    if archive is None:
        print(f"{session.name} 里没有 roi.json —— 先在④页框好裁剪盒并「保存 ROI」")
        return 1
    low, high = np.asarray(archive["low"]), np.asarray(archive["high"])

    samples = load_session_samples(session, set(args.indices) if args.indices else None)
    if len(samples) < 2:
        print(f"可用样本不足（{len(samples)} 个）")
        return 1

    settings = register.RegisterSettings()
    print(f"会话：{session}")
    print(f"手眼：{handeye.get('session', '')} · {handeye.get('main_label', '')}")
    print(f"裁剪盒：{[round(v * 1000, 1) for v in low]} → {[round(v * 1000, 1) for v in high]} mm"
          f"（尺寸 {[round((b - a) * 1000) for a, b in zip(low, high)]} mm）")
    print(f"样本：{len(samples)} 个 · 配准参数：{settings.describe()}\n")

    print_geometry(samples, X, low, high, settings, o3d)
    if not args.no_icp:
        print_pairs(samples, X, low, high, settings, o3d)
    print("\n== ③ 结论怎么看")
    print("   · 约束比 ≥1e-2 且贴合度配准后明显变小 → 配准真生效；")
    print("   · 约束比 <1e-3（有几乎自由的自由度）→ 几十 mm 的修正量不可信；")
    print("   · 约束还行、贴合也没变好（真机现状）→ 机械臂位姿本来就在毫米级，")
    print("     ICP 找到的是另一个同样贴合的局部解；这时两个按钮看起来一样是正常的，")
    print("     而且修正量闸会把这类边拦下来（全被拦就整批沿用机械臂位姿）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
