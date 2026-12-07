# -*- coding: utf-8 -*-
"""自检：手眼解算链路（**合成数据，不需要相机/机械臂**）。

跑法（在 d405_handeye 目录，用 work 环境）::

    python tools/selftest_solver.py

这是 Phase A 的交付判据、也是 Phase E 正确性的地基 —— 它锁死三件事：

1. **调用约定**：合成已知 ``X``、固定 ``Y``，反生成 ``C_i = (F_i·X)⁻¹·Y``，
   断言 ``cv2.calibrateHandEye(F 直传, C 直传)`` 五个方法都能解回 ``X``；
2. **错误组合可识别**：把 ``F``/``C`` 对调或取逆，解出来的东西必须明显不对
   （否则说明我们的约定本身就在某个地方反着）；
3. **指标定义**：无噪声时逐样本偏差 ≈0；加噪声后 BA 精化不劣于闭式解；
   留出集/条件数/bootstrap/存盘导出都能跑通；
4. **重新检出**：``pose.json`` 里没存 PnP 时，用真图 + 真 cv2 检出重算 C。

**换 OpenCV 版本、改动 solver.py 之后都要先跑这个脚本再信结果。**
"""

from __future__ import annotations

import json
import math
import random
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import transforms  # noqa: E402

_RESULTS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    _RESULTS.append((name, bool(ok)))
    print(f"  [{'OK  ' if ok else 'FAIL'}] {name}" +
          (f"\n         → {detail}" if detail and not ok else ""), flush=True)


# ====================================================================== 合成
def random_pose(rng: random.Random, position_center=(0.30, 0.0, 0.30),
                position_spread_m=0.10, angle_range_deg=(8.0, 45.0),
                euler_center=(math.pi, 0.0, 0.0)) -> np.ndarray:
    """随机位姿（位置 + 指定幅度范围的随机旋转），单位米/弧度。"""
    position = [center + rng.uniform(-position_spread_m, position_spread_m)
                for center in position_center]
    angle = math.radians(rng.uniform(*angle_range_deg))
    axis = np.array([rng.gauss(0, 1) for _ in range(3)])
    axis /= np.linalg.norm(axis)
    rvec = axis * angle
    rotation, _ = transforms._rodrigues(rvec)  # noqa: SLF001 - 合成数据内部用
    return transforms.transform(rvec, position)


def make_observations(count: int, X: np.ndarray, Y: np.ndarray, seed: int = 2026,
                      noise: bool = False) -> tuple:
    """反生成 ``C_i = (F_i·X)⁻¹·Y``（可加噪声），返回 ``(F_list, C_list)``。"""
    rng = random.Random(seed)
    F_list, C_list = [], []
    for _ in range(count):
        F = random_pose(rng)
        C = transforms.invert(F @ X) @ Y
        if noise:
            F = F @ _noise_transform(rng, 0.0005, 0.05)   # 臂：0.5mm / 0.05°
            C = C @ _noise_transform(rng, 0.002, 0.30)    # 相机：2mm / 0.30°
        F_list.append(F)
        C_list.append(C)
    return F_list, C_list


def _noise_transform(rng: random.Random, translation_sigma_m: float,
                     rotation_sigma_deg: float) -> np.ndarray:
    rvec = np.array([rng.gauss(0, math.radians(rotation_sigma_deg)) for _ in range(3)])
    tvec = np.array([rng.gauss(0, translation_sigma_m) for _ in range(3)])
    return transforms.transform(rvec, tvec)


def _pose_error(left: np.ndarray, right: np.ndarray) -> tuple:
    """两个 4×4 的差 ``(mm, °)``。"""
    return transforms.difference(left, right)


# ====================================================================== 用例
def case_convention() -> tuple:
    """[1] 五个闭式解都能解回已知 X（无噪声）—— 这一条锁死调用约定。"""
    from calib.solver import METHODS, calibrate_closed_form

    X = transforms.pose_to_matrix([0.01, -0.02, 0.05, 0.3, -0.2, 0.1])   # 法兰←相机
    Y = transforms.pose_to_matrix([0.30, 0.05, 0.02, math.pi, 0.1, -0.3])  # 基座←板
    F_list, C_list = make_observations(14, X, Y)

    worst = {}
    for method in METHODS:
        try:
            solved = calibrate_closed_form(F_list, C_list, method)
        except Exception as exc:  # noqa: BLE001
            check(f"{method} 闭式解", False, str(exc))
            continue
        mm, deg = _pose_error(solved, X)
        worst[method] = (mm, deg)
        check(f"{method} 解回已知 X（平移 {mm * 1000:.2e}µm · 旋转 {deg:.2e}°）",
              mm < 1e-6 and deg < 1e-6, f"{mm:.3e} m / {deg:.3e} °")

    print("\n[2] 错误组合必须被识别（F/C 对调、取逆）")
    for label, (ff, cc) in {
        "F/C 对调": (C_list, F_list),
        "用 inv(F)": ([transforms.invert(item) for item in F_list], C_list),
        "用 inv(C)": (F_list, [transforms.invert(item) for item in C_list]),
    }.items():
        try:
            solved = calibrate_closed_form(ff, cc, "daniilidis")
        except Exception as exc:  # 解废了（NaN/非法矩阵）也算“被识别”
            check(f"{label} → 被拦住（{type(exc).__name__}）", True)
            continue
        mm, deg = _pose_error(solved, X)
        check(f"{label} → 结果明显不对（{mm:.1f}mm / {deg:.2f}°）",
              mm > 1e-3 or deg > 0.01, f"{mm:.3e} mm / {deg:.3e} °")

    print("\n[3] 指标定义：无噪声时逐样本偏差 ≈0")
    from calib.solver import mean_transform, sample_errors

    solved = calibrate_closed_form(F_list, C_list, "daniilidis")
    errors = sample_errors(F_list, C_list, solved)
    worst_mm = max(mm for mm, _ in errors)
    check(f"14 个样本的偏差都 <1µm（最大 {worst_mm * 1000:.2e}µm）",
          worst_mm < 1e-9, f"{worst_mm:.3e} m")
    Y_est = mean_transform([f @ solved @ c for f, c in zip(F_list, C_list)])
    check("副产物 Ȳ 与真值 Y 一致", _pose_error(Y_est, Y)[0] < 1e-9)
    return X, Y


def case_noise_and_ba() -> None:
    """[4] 加噪声：BA 精化不劣于闭式解，且都能大致找回 X。"""
    from calib.solver import (calibrate_closed_form, mean_transform, refine_two_stage,
                              sample_errors)

    X = transforms.pose_to_matrix([0.01, -0.02, 0.05, 0.3, -0.2, 0.1])
    Y = transforms.pose_to_matrix([0.30, 0.05, 0.02, math.pi, 0.1, -0.3])
    F_list, C_list = make_observations(20, X, Y, noise=True)

    closed = calibrate_closed_form(F_list, C_list, "daniilidis")
    X_ba, Y_ba, info = refine_two_stage(F_list, C_list, closed, huber=True)

    closed_mm = float(np.median([mm for mm, _ in sample_errors(F_list, C_list, closed)]))
    ba_mm = float(np.median([mm for mm, _ in sample_errors(F_list, C_list, X_ba)]))
    check(f"BA 的逐样本中位偏差不劣于闭式解（{ba_mm:.3f}mm vs {closed_mm:.3f}mm）",
          ba_mm <= closed_mm * 1.05, f"{ba_mm} vs {closed_mm}")

    truth_mm, truth_deg = _pose_error(X_ba, X)
    check(f"BA 解与真值接近（{truth_mm:.2f}mm / {truth_deg:.3f}°，噪声 0.5mm+2mm）",
          truth_mm < 10.0 and truth_deg < 0.5, f"{truth_mm} mm / {truth_deg} °")
    check("BA 回报成功与迭代数", bool(info.get("success")) and info.get("iterations", 0) > 0,
          str(info))

    linear_result = refine_two_stage(F_list, C_list, closed, huber=False)[0]
    linear_mm = float(np.median([mm for mm, _ in
                                 sample_errors(F_list, C_list, linear_result)]))
    check(f"Huber 与线性损失都在合理量级（Huber {ba_mm:.3f}mm / 线性 {linear_mm:.3f}mm）",
          linear_mm < 20.0, f"{linear_mm}")

    from calib.solver import mean_transform  # noqa: F811
    check("BA 同时给出的 Ȳ 与真值 Y 接近",
          _pose_error(Y_ba, Y)[0] < 10.0, f"{_pose_error(Y_ba, Y)[0]:.4f} mm")


def write_synthetic_session(root: Path, X: np.ndarray, Y: np.ndarray, *,
                            count: int = 16, noise: bool = True,
                            name: str = "session_20260921_120000",
                            manual_no_pose: bool = True,
                            seed: int = 2026) -> Path:
    """在 ``root`` 下造一个**真实结构**的会话目录（给端到端用例与界面联调复用）。

    结构与 ② 采集页落盘的一致：``meta.json`` + ``samples/pose_XXX/{pose.json}``
    （图不造：求解只读 ``pose.json`` 里的 ``T_cam_board``；要测「重新检出」
    得用真图，那属于相机链路的自检）。
    """
    F_list, C_list = make_observations(count, X, Y, seed=seed, noise=noise)
    session_dir = Path(root) / name
    samples_dir = session_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "meta.json").write_text(json.dumps({
        "session": session_dir.name,
        "board": {"params_hash": "selftest", "inner_corners": 20,
                  "describe": "ChArUco 6×5（selftest 合成）"},
        "settings": {"range_mm": [10.0, 10.0, 70.0], "target": count},
        "camera": {"color_intrinsics": {"fx": 600.0, "fy": 600.0, "ppx": 320.0,
                                        "ppy": 240.0, "coeffs": [0, 0, 0, 0, 0]}},
    }, ensure_ascii=False), encoding="utf-8")

    for index, (F, C) in enumerate(zip(F_list, C_list), start=1):
        folder = samples_dir / f"pose_{index:03d}"
        folder.mkdir(exist_ok=True)
        rvec, tvec = transforms.to_rvec_tvec(C)
        (folder / "pose.json").write_text(json.dumps({
            "index": index, "source": "auto",
            "flange_pose": transforms.matrix_to_pose(F),
            "flange_matrix": F.tolist(),
            "T_cam_board": C.tolist(),
            "board": {"rms_px": 0.3, "corners": 20},
            "board_tvec": [float(v) for v in np.asarray(tvec).reshape(3)],
            "board_rvec": [float(v) for v in np.asarray(rvec).reshape(3)],
        }, ensure_ascii=False), encoding="utf-8")

    if manual_no_pose:  # 无位姿的手动样本：应当被跳过而不是让求解崩掉
        manual = samples_dir / f"pose_{count + 1:03d}"
        manual.mkdir(exist_ok=True)
        (manual / "pose.json").write_text(json.dumps(
            {"index": count + 1, "source": "manual", "flange_pose": None,
             "T_cam_board": None}, ensure_ascii=False), encoding="utf-8")
    return session_dir


def case_full_solve(tmp: Path) -> None:
    """[5] 端到端：造一个会话目录 → solve_session → result.json / YAML。"""
    from calib import solver

    X = transforms.pose_to_matrix([0.012, -0.018, 0.051, 0.25, -0.15, 0.08])
    Y = transforms.pose_to_matrix([0.31, 0.04, 0.03, math.pi, 0.08, -0.25])
    session_dir = write_synthetic_session(tmp / "calib_data", X, Y, count=16, noise=True)

    settings = solver.SolverSettings(holdout=3, bootstrap=20, seed=7, huber=True,
                                     use_ba_as_main=True, redetect=False)
    logs = []
    progress = []
    result = solver.solve_session(session_dir, settings,
                                  on_log=lambda lv, msg: logs.append((lv, msg)),
                                  on_progress=lambda p, t: progress.append(p))

    check("16 个样本全部载入、无位姿样本被跳过",
          len(result.names) == 16, f"{len(result.names)} 个")
    check("主结果是 BA（初值 Daniilidis）",
          result.main_method.startswith("ba+"), result.main_method)
    median_mm, median_deg = result.median_error()
    check(f"逐样本中位偏差 {median_mm:.2f}mm / {median_deg:.3f}°"
          "（合成噪声：臂 0.5mm + 相机 2mm，量级相符即对）",
          median_mm < 5.0 and median_deg < 1.0, f"{median_mm} mm")
    check("五个方法都有行（含差值列）", len(result.method_rows()) == 5
          and all(len(row) == 6 for row in result.method_rows()),
          str(result.method_rows()))
    check("逐样本表 16 行", len(result.sample_rows()) == 16, str(len(result.sample_rows())))
    check("留出集复核有结果", bool(result.holdout) and result.holdout["count"] == 3,
          str(result.holdout))
    check("bootstrap 有结果", bool(result.bootstrap) and result.bootstrap["ok"] >= 15,
          str(result.bootstrap))
    check("进度回调走到了 100%", progress and progress[-1] == 100, str(progress))
    condition_text, diagnose_text, level = result.diagnose()
    check(f"诊断有结论（条件数 {condition_text} · 等级 {level}）",
          condition_text not in ("", "inf") and level in ("ok", "warn", "bad"),
          diagnose_text)
    check("随机轴合成数据的激发条件数应当很好（<15）",
          result.condition < 15.0, f"{result.condition}")

    # ---------------------------------------------------------- 存盘
    json_path = solver.save_result(result)
    yaml_path = solver.export_yaml(result)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    check("result.json 结构完整",
          payload["X"] and payload["pose_display"] and payload["metrics"]["samples"] == 16
          and len(payload["quaternion_xyzw"]) == 4 and payload["methods"], str(payload.keys()))
    matrix = np.asarray(payload["X"], dtype=np.float64)
    check("result.json 里的 X 是合法刚体变换", transforms.is_rotation(matrix))
    quat = payload["quaternion_xyzw"]
    check("四元数归一", abs(sum(v * v for v in quat) - 1.0) < 1e-9, str(quat))
    text = yaml_path.read_text(encoding="utf-8")
    check("YAML 导出含矩阵与指标",
          "flange_from_camera_optical" in text and "median_translation_mm" in text
          and text.count("- [") >= 4, text[:200])

    # ---------------------------------------------------------- 会话扫描
    found = solver.search_sessions(tmp / "calib_data")
    check("会话扫描能找到它并标出已有结果",
          len(found) == 1 and found[0]["samples"] == 17 and found[0]["has_result"],
          str(found))

    # ---------------------------------------------------------- 错误路径
    print("\n[6] 错误路径要有可读消息")
    F_list, C_list = make_observations(6, X, Y)  # 小集合，专门喂给错误分支
    try:
        solver.solve_session(tmp / "不存在", settings)
        check("不存在的会话应报错", False, "没有抛异常")
    except Exception as exc:  # noqa: BLE001
        check(f"不存在的会话 → {type(exc).__name__}", "meta.json" in str(exc) or "不存在" in str(exc),
              str(exc))
    try:
        solver.calibrate_closed_form(F_list[:2], C_list[:2], "daniilidis")
        check("样本不足应报错", False, "没有抛异常")
    except Exception as exc:  # noqa: BLE001
        check(f"样本不足 → {type(exc).__name__}", "样本太少" in str(exc), str(exc))
    try:
        solver.calibrate_closed_form(F_list, C_list, "不存在的法")
        check("未知方法应报错", False, "没有抛异常")
    except Exception as exc:  # noqa: BLE001
        check(f"未知方法 → {type(exc).__name__}", "未知的求解方法" in str(exc), str(exc))


def case_redetect(tmp: Path) -> None:
    """[8] 重新检出：勾选后**不用** ``pose.json`` 里存的 PnP，用图像 + 内参重算 C。

    这条路径在「换过板 / 改过检出参数 / 内参变了（混规格血案）」时用得上。
    回归锁定两件事：① 有存值也不拿来用（2026-09-29 修过一次“存值优先”
    的反转 bug —— 原来勾了重新检出也照用存值，坏会话修不动）；
    ② 真图（合成渲染的板）+ 真检出（cv2 ChArUco）算出的 C 与存值不同且合理。
    """
    import json as _json

    from calib.board import BoardDetector
    from calib.solver import SolverSettings, load_session, solve_session
    from selftest_capture import FakeCamera

    camera = FakeCamera(BoardDetector().spec, tmp / "preview_redetect")
    session_dir = tmp / "calib_data_redetect" / "session_redetect"
    samples_dir = session_dir / "samples"
    samples_dir.mkdir(parents=True)
    camera_meta = None
    stored_c = np.eye(4)
    stored_c[:3, 3] = [0.11, -0.07, 0.40]  # 故意存个错的 C —— 重检必须无视它

    for index in range(1, 7):
        captured = camera.capture(3)
        camera_meta = captured["meta"]
        folder = samples_dir / f"pose_{index:03d}"
        folder.mkdir()
        for source in sorted(captured["files"]):
            shutil.copy2(source, folder / Path(source).name)
        (folder / "pose.json").write_text(_json.dumps({
            "index": index,
            "flange_pose": transforms.matrix_to_pose(
                transforms.pose_to_matrix([0.30 + index * 0.002, 0.01 * index, 0.31,
                                           math.pi + 0.02 * index, 0.01, -0.01])),
            "board": {"rms_px": 0.0, "corners": 0},
            "T_cam_board": stored_c.tolist(),
        }, ensure_ascii=False), encoding="utf-8")

    (session_dir / "meta.json").write_text(_json.dumps({
        "session": session_dir.name, "board": {"params_hash": "selftest"},
        "camera": camera_meta,
    }, ensure_ascii=False), encoding="utf-8")

    logs = []
    session_stored = load_session(session_dir)
    check("不勾重新检出 → 照用 pose.json 里存的 C（哪怕它是错的）",
          len(session_stored.observations) == 6
          and all(item.source == "pose.json" and np.allclose(item.C, stored_c)
                  for item in session_stored.observations),
          f"{len(session_stored.observations)} 个")

    session = load_session(session_dir, settings=SolverSettings(redetect=True),
                           on_log=lambda lv, msg: logs.append((lv, msg)))
    check("勾了重新检出 → 6 个样本全部重算出 C（无视存的错值）",
          len(session.observations) == 6
          and all(item.source == "redetect" and not np.allclose(item.C, stored_c)
                  for item in session.observations),
          f"{len(session.observations)} 个")
    distances = [float(np.linalg.norm(item.C[:3, 3])) for item in session.observations]
    check(f"重算出的靶距在 20~45cm（实际 {min(distances) * 100:.0f}~"
          f"{max(distances) * 100:.0f}cm）",
          all(0.2 < value < 0.45 for value in distances), str(distances))
    check("重算的角点数都是 20（合成板整块在画面里）",
          all(item.corners == 20 for item in session.observations),
          str([item.corners for item in session.observations]))

    settings = SolverSettings(holdout=0, bootstrap=0, use_ba_as_main=False, redetect=True)
    result = solve_session(session_dir, settings, session=session,
                           on_log=lambda lv, msg: logs.append((lv, msg)))
    check("重新检出的数据能解出合法刚体变换",
          transforms.is_rotation(result.X) and np.all(np.isfinite(result.X)))
    check("逐样本一致性没炸（<50mm，合成图不含运动学一致性）",
          result.median_error()[0] < 50.0, f"{result.median_error()[0]:.2f}mm")


def case_settings() -> None:
    """[7] 界面参数 → SolverSettings（含非法输入）。"""
    from calib.solver import SolverSettings

    settings = SolverSettings.from_params({
        "methods": ["tsai", "daniilidis", "不存在的法"], "holdout": 4, "seed": 1,
        "bootstrap": 10, "huber": False, "undistort": False, "use_ba_as_main": False,
        "redetect": True,
    })
    check("界面参数能覆盖默认值（非法方法被丢掉）",
          settings.methods == ["tsai", "daniilidis"] and settings.holdout == 4
          and settings.huber is False and settings.redetect is True, str(settings.to_dict()))
    check("空方法列表回退到全部方法",
          len(SolverSettings.from_params({"methods": []}).methods) == 5)
    config_defaults = SolverSettings()
    import config as cfg
    check("默认值来自 config.py",
          config_defaults.holdout == cfg.SOLVE_HOLDOUT
          and config_defaults.seed == cfg.SOLVE_SEED
          and config_defaults.bootstrap == cfg.SOLVE_BOOTSTRAP,
          str(config_defaults.to_dict()))


# ====================================================================== 入口
def main() -> int:
    print("=" * 72)
    print("手眼解算自检（合成数据：约定锁定 + BA + 指标 + 存盘）")
    print("=" * 72)

    import cv2

    print(f"OpenCV {cv2.__version__} · numpy {np.__version__}")
    tmp = Path(tempfile.mkdtemp(prefix="selftest_solver_"))
    try:
        case_convention()
        case_noise_and_ba()
        case_full_solve(tmp)
        case_redetect(tmp)
        case_settings()
    except Exception as exc:  # noqa: BLE001 - 自检自己崩了也要报清楚
        import traceback

        traceback.print_exc()
        check("自检过程未抛异常", False, f"{type(exc).__name__}: {exc}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    failed = [name for name, ok in _RESULTS if not ok]
    print("\n" + "=" * 72)
    if failed:
        print(f"FAIL：{len(failed)} 项未通过")
        for name in failed:
            print(f"  - {name}")
        return 1
    print(f"PASS：{len(_RESULTS)} 项全部通过 —— 解算链路可以上真机数据了")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
