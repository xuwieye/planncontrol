# -*- coding: utf-8 -*-
"""③ 求解：eye-in-hand 手眼解算（**Qt-free**，可干跑测试）。

恒等式（每个点位）::

    F_i · X · C_i = Y = const

* ``F_i = T_base←flange``：**零工具系下实测**的法兰位姿（m/rad）
* ``C_i = T_cam←board``：ChArUco 检出 + PnP
* ``X   = T_flange←camera_optical``：待求
* ``Y   = T_base←board``：常量（副产物）

调用约定（**必须先跑 ``tools/selftest_solver.py`` 锁定，别凭文档猜**）：
``cv2.calibrateHandEye(gripper2base=F, target2cam=C)`` 返回的就是 ``X``。
传 ``inv(F)`` 之类的错误组合结果会明显不对 —— 自检里专门断言了这一点，
换 OpenCV 版本后先跑那个自检再信结果。

流程::

    list_sessions / load_session
      →（可选）detect_observations 用当前板参数 + 内参重新检出
      → 每个勾选的方法跑闭式解（cv2 全枚举）
      → refine_two_stage：X 与 Y 同时优化的 BA 精化（Huber 可选）
      → 指标：逐样本偏差（对均值 Ȳ）/ holdout / 运动一致性 / 激发条件数 / bootstrap
      → SolveResult（含 result.json 与 YAML 导出）

指标口径（与 docs/PLAN.md 一致）：

* **逐样本偏差**：``M_i = F_i·X·C_i`` 对它们的均值 ``Ȳ`` 的 ``(mm, °)`` ——
  衡量"解出来的 X 让所有点位是否自洽"，不需要知道真值；
* **holdout**：只用训练集解出 X，再让留出样本对"训练集算出的 Ȳ"算同一个偏差；
* **运动一致性**：相邻点位的臂运动转角 ``angle(A_k)``（中位值应 ≥5°）与相机运动
  转角 ``angle(B_k)`` 之差（``A = F_i⁻¹F_j``、``B = C_j·C_i⁻¹``，理论上相等）；
* **激发条件数**：把各次运动的旋转轴×转角拼成 3×N 矩阵取奇异值比
  （<15 好 / <50 警告）；
* **bootstrap**：有放回重采样若干次（每次用同一个快方法重解），给出 X 的散布。

单位：全链路**米**（PnP / BA），只在界面换 mm/°。
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import config
from utils import transforms, units

#: 闭式解方法：``id -> (cv2 常量名, 显示名)`` —— 与界面上的勾选框一一对应
METHODS: Dict[str, Tuple[str, str]] = {
    "tsai": ("CALIB_HAND_EYE_TSAI", "Tsai"),
    "park": ("CALIB_HAND_EYE_PARK", "Park"),
    "horaud": ("CALIB_HAND_EYE_HORAUD", "Horaud"),
    "andreff": ("CALIB_HAND_EYE_ANDREFF", "Andreff"),
    "daniilidis": ("CALIB_HAND_EYE_DANIILIDIS", "Daniilidis"),
}

#: 无 BA 时的主结果方法（四元数法，实测最稳）
DEFAULT_MAIN_METHOD = "daniilidis"

#: 样本数门限：少于 MIN 直接拒绝；少于 WARN 提示"数据偏少"
MIN_SAMPLES = 4
WARN_SAMPLES = 10

#: 激发条件数门限（<15 好 / <50 警告，见 PLAN §3）
COND_GOOD = 15.0
COND_WARN = 50.0

#: 验收判据（Phase F 的验证用；逐样本一致性表里也用它标 ✔）
ACCEPT_TRANSLATION_MM = 10.0
ACCEPT_ROTATION_DEG = 1.5

#: BA 残差里旋转项的权重（把 rad 折算成米）：≈典型靶距 30cm ——
#: 不加权的话"0.01rad 姿态误差"和"10mm 平移误差"在目标函数里差三个数量级
ROTATION_WEIGHT_M = 0.3

#: BA 的 Huber 尺度（米等效）：残差中位在 2~5mm 量级，取 5mm 作为内点界
HUBER_SCALE_M = 0.005

ProgressHook = Callable[[int, str], None]
LogHook = Callable[[str, str], None]


class SolverError(RuntimeError):
    """求解过程中的可读错误（会原样显示到日志面板）。"""


def require_handeye_backend():
    """返回可用的 ``cv2``，并在手眼 Python 绑定缺失时给出准确诊断。

    OpenCV 的方法枚举常量和 ``calibrateHandEye`` Python 函数并不总是一起出现：
    实测 ``opencv-python-headless 5.0.0.93``（Linux aarch64）有五个
    ``CALIB_HAND_EYE_*`` 常量，却没有函数本身。若不在闭式解前预检，五个方法会
    连续报同一个 ``AttributeError``，最后又被误报成“样本位姿/检出结果有问题”。
    """
    try:
        import cv2
    except Exception as exc:  # noqa: BLE001 - 转成界面可直接显示的环境诊断
        raise SolverError(f"OpenCV 导入失败：{exc} —— 请检查当前 Python/conda 环境") from exc

    if callable(getattr(cv2, "calibrateHandEye", None)):
        return cv2

    version = str(getattr(cv2, "__version__", "未知"))
    location = str(getattr(cv2, "__file__", "未知路径"))
    raise SolverError(
        "当前 OpenCV 缺少手眼标定 Python 接口 cv2.calibrateHandEye；"
        f"这不是样本或 ChArUco 检出问题。当前版本：{version}；加载位置：{location}。"
        "请在当前环境只保留一个兼容的 OpenCV 4.x 包"
        "（本项目建议 opencv-contrib-python-headless>=4.7,<5），"
        "修复后先运行 python tools/selftest_solver.py。")


# ====================================================================== 设置
@dataclass
class SolverSettings:
    """一次求解的全部选项（界面参数打包而来）。"""

    methods: List[str] = field(default_factory=lambda: list(METHODS))
    holdout: int = int(config.SOLVE_HOLDOUT)
    seed: int = int(config.SOLVE_SEED)
    bootstrap: int = int(config.SOLVE_BOOTSTRAP)
    huber: bool = True
    undistort: bool = True
    use_ba_as_main: bool = True
    #: 不用 ``pose.json`` 里存的 PnP 结果，改用当前板参数 + 内参重新检出
    redetect: bool = False

    @classmethod
    def from_params(cls, params: Optional[Dict] = None) -> "SolverSettings":
        params = dict(params or {})
        data = cls()

        methods = params.get("methods")
        if isinstance(methods, (list, tuple)):
            picked = [str(item) for item in methods if str(item) in METHODS]
            if picked:
                data.methods = picked

        def take(key: str, caster) -> None:
            if params.get(key) is None:
                return
            try:
                setattr(data, key, caster(params[key]))
            except (TypeError, ValueError):
                pass

        take("holdout", lambda v: max(0, int(v)))
        take("seed", lambda v: max(0, int(v)))
        take("bootstrap", lambda v: max(0, int(v)))
        take("huber", bool)
        take("undistort", bool)
        take("use_ba_as_main", bool)
        take("redetect", bool)
        return data

    def to_dict(self) -> Dict:
        return {
            "methods": list(self.methods), "holdout": self.holdout, "seed": self.seed,
            "bootstrap": self.bootstrap, "huber": self.huber, "undistort": self.undistort,
            "use_ba_as_main": self.use_ba_as_main, "redetect": self.redetect,
        }


# ====================================================================== 数据
@dataclass
class Observation:
    """一个点位：臂位姿 F + 相机视角 C（外加几个溯源字段）。"""

    index: int                 # 样本号（pose_XXX 里的 XXX）
    F: np.ndarray              # 4×4 基座←法兰
    C: np.ndarray              # 4×4 相机←板
    rms_px: float = 0.0        # PnP 重投影 RMS
    corners: int = 0           # 内角点数
    source: str = "pose.json"  # "pose.json" | "redetect"

    @property
    def name(self) -> str:
        return f"pose_{int(self.index):03d}"


@dataclass
class SessionData:
    """一个会话读进来的结果。"""

    directory: Path
    meta: Dict
    observations: List[Observation] = field(default_factory=list)
    skipped: List[Tuple[str, str]] = field(default_factory=list)  # (样本名, 原因)

    @property
    def name(self) -> str:
        return self.directory.name

    @property
    def F(self) -> List[np.ndarray]:
        return [item.F for item in self.observations]

    @property
    def C(self) -> List[np.ndarray]:
        return [item.C for item in self.observations]


# ====================================================================== 小工具
def matrix_from_rt(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """``(3×3 R, 3×1 t)`` → 4×4（cv2 的返回值形状）。"""
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    matrix[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return matrix


def mean_transform(matrices: Sequence[np.ndarray]) -> np.ndarray:
    """一组刚体变换的平均：平移取均值，旋转取 SVD 投影到 SO(3) 的均值。"""
    if not matrices:
        raise SolverError("空集合没有平均值")
    translation = np.mean([np.asarray(m, dtype=np.float64)[:3, 3] for m in matrices], axis=0)
    rotation_sum = np.mean([np.asarray(m, dtype=np.float64)[:3, :3] for m in matrices], axis=0)
    u, _, vt = np.linalg.svd(rotation_sum)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:  # 反射修正（两矩阵几乎反向时会撞上）
        u[:, -1] *= -1.0
        rotation = u @ vt
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


def quaternion_xyzw(matrix: np.ndarray) -> List[float]:
    """旋转矩阵 → 四元数 ``[x, y, z, w]``（scipy 懒导入：界面没 scipy 也能开）。"""
    from scipy.spatial.transform import Rotation

    rotation = np.asarray(matrix, dtype=np.float64)[:3, :3]
    return [float(v) for v in Rotation.from_matrix(rotation).as_quat()]


def pose_mm_deg(matrix: np.ndarray) -> List[float]:
    """4×4 → 界面读数 ``[x,y,z(mm), rx,ry,rz(°)]``（XYZ 欧拉序，与 SDK 一致）。"""
    return units.pose_to_display(transforms.matrix_to_pose(np.asarray(matrix, dtype=np.float64)))


def search_sessions(root=None) -> List[Dict]:
    """扫 ``calib_data/`` 里的会话（给界面的下拉框用）。

    每个会话给两个数：``samples``（样本目录总数）与 ``usable``（有位姿、
    真能参与标定的）—— 手动采集的"无位姿样本"只占目录不参与解算，
    界面上把两者分开显示，免得选完才发现实际样本比看到的少。
    """
    root = Path(root or config.DATA_ROOT)
    if not root.exists():
        return []
    found: List[Dict] = []
    for item in sorted(root.iterdir(), reverse=True):
        if not item.is_dir() or not item.name.startswith("session_"):
            continue
        samples = 0
        usable = 0
        samples_dir = item / "samples"
        if samples_dir.exists():
            for sub in samples_dir.iterdir():
                if not sub.is_dir():
                    continue
                samples += 1
                try:
                    payload = json.loads((sub / "pose.json").read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001 - 半截样本不算可用
                    continue
                if payload.get("flange_pose") and payload.get("T_cam_board"):
                    usable += 1
        found.append({
            "name": item.name,
            "path": str(item),
            "samples": samples,
            "usable": usable,
            "has_result": (item / "result.json").exists(),
        })
    return found


# ====================================================================== 载入
def load_sample(pose_path: Path, *, detector=None, camera_meta: Optional[Dict] = None,
                undistort: bool = True) -> Optional[Observation]:
    """读一个样本；给了 ``detector``（重新检出）就一律用图像重算 PnP，
    否则用 ``pose.json`` 里存的结果（没有且没检出器时报错）。

    2026-09-29 教训：这里原来写成“有存值就优先用存值”，勾了重新检出也白勾，
    坏会话（混规格内参算歪的 PnP）根本修不动。
    """
    try:
        payload = json.loads(Path(pose_path).read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - 半截/损坏样本跳过就好
        raise SolverError(f"读 {pose_path} 失败：{exc}") from exc

    index = int(payload.get("index") or 0)
    pose = payload.get("flange_pose")
    if not pose:
        raise SolverError("没有位姿（手动采集时的无位姿样本）")
    flange = transforms.pose_to_matrix([float(v) for v in pose])

    matrix = payload.get("T_cam_board")
    if matrix is not None and not isinstance(matrix, list):
        matrix = np.asarray(matrix).tolist()
    rms = float((payload.get("board") or {}).get("rms_px") or 0.0)
    corners = int((payload.get("board") or {}).get("corners") or 0)

    if matrix is not None and detector is None:
        return Observation(index=index, F=flange, C=np.asarray(matrix, dtype=np.float64),
                           rms_px=rms, corners=corners, source="pose.json")

    if detector is None:
        raise SolverError("pose.json 里没有 PnP 结果，且没给检出器（无法重新检出）")

    # 重新检出用**本样本自己**记录的内参（pose.json → camera；键名是 intrinsics），
    # 会话级 meta 只作兜底 —— 混分辨率的会话里两者不一样。2026-09-29 的教训：
    # 用错内参把 19 个样本的 PnP 全算歪，解算直接崩掉（详见仓库记忆）。
    sample_camera = payload.get("camera") or {}
    if sample_camera.get("intrinsics"):
        camera_meta = {"color_intrinsics": sample_camera.get("intrinsics"),
                       "color": sample_camera.get("color")}
    found = redetect_sample(Path(pose_path).parent, detector, camera_meta, undistort)
    if found is None:
        raise SolverError("重新检出失败（板不在画面里？板参数不对？）")
    return Observation(index=index, F=flange, C=found["C"], rms_px=found["rms_px"],
                       corners=found["corners"], source="redetect")


def redetect_sample(sample_dir: Path, detector, camera_meta: Optional[Dict],
                    undistort: bool = True) -> Optional[Dict]:
    """在一个样本目录里重新检出（逐帧检测选最佳帧 + PnP）。"""
    from camera.preview import PreviewDetector

    files = sorted(Path(sample_dir).glob("color_*.jpg"))
    if not files:
        return None
    analyzer = detector if isinstance(detector, PreviewDetector) else None
    if analyzer is None:
        analyzer = PreviewDetector()
    best = None
    for path in files:
        result = analyzer.analyze(str(path), camera_meta, solve=True)
        pnp = result.get("pnp") or {}
        if not result.get("ok") or not pnp.get("ok"):
            continue
        score = (int(result.get("corners") or 0), -float(pnp.get("rms_px") or 0.0))
        if best is None or score > best[0]:
            best = (score, result, pnp)
    if best is None:
        return None
    _, result, pnp = best
    matrix = pnp.get("T_cam_board")
    if matrix is None:
        return None
    return {
        "C": np.asarray(matrix, dtype=np.float64).reshape(4, 4),
        "rms_px": float(pnp.get("rms_px") or 0.0),
        "corners": int(result.get("corners") or 0),
    }


def load_session(directory, *, settings: Optional[SolverSettings] = None,
                 on_log: Optional[LogHook] = None) -> SessionData:
    """读一个会话目录（``meta.json`` + ``samples/pose_*/pose.json``）。

    :param settings: 用 ``redetect`` / ``undistort`` 决定要不要拿图像重算 PnP
    :raises SolverError: 目录不是会话 / 一个可用样本都没有
    """
    directory = Path(directory)
    settings = settings or SolverSettings()

    meta_path = directory / "meta.json"
    if not meta_path.exists():
        raise SolverError(f"{directory} 里没有 meta.json —— 不是一个采集会话目录？")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    samples_dir = directory / "samples"
    folders = sorted(item for item in samples_dir.iterdir()
                     if item.is_dir()) if samples_dir.exists() else []
    if not folders:
        raise SolverError(f"{directory} 里没有 samples/pose_* —— 还没采到样本")

    analyzer = None
    if settings.redetect:
        from camera.preview import PreviewDetector

        analyzer = PreviewDetector(on_log=on_log)
        spec = analyzer.spec
        meta = dict(meta)
        meta['pnp_board'] = {key: getattr(spec, key) for key in (
            'cols', 'rows', 'square_mm', 'marker_mm', 'dictionary', 'legacy_pattern')}
        if on_log:
            on_log("INFO", "重新检出：用当前板参数 + 每样本记录的内参重算 PnP "
                           f"（undistort={settings.undistort}）")

    session = SessionData(directory=directory, meta=meta)
    for folder in folders:
        pose_path = folder / "pose.json"
        if not pose_path.exists():
            session.skipped.append((folder.name, "没有 pose.json（半截样本）"))
            continue
        try:
            found = load_sample(pose_path, detector=analyzer,
                                camera_meta=(meta.get("camera") or {}),
                                undistort=settings.undistort)
        except SolverError as exc:
            session.skipped.append((folder.name, str(exc)))
            continue
        if found is None:
            session.skipped.append((folder.name, "没有可用的 PnP 结果"))
            continue
        session.observations.append(found)

    if on_log:
        on_log("INFO", f"会话 {session.name}：可用样本 {len(session.observations)} 个"
                       + (f"，跳过 {len(session.skipped)} 个" if session.skipped else ""))
        for name, reason in session.skipped[:5]:
            on_log("WARN", f"  跳过 {name}：{reason}")
        if len(session.skipped) > 5:
            on_log("WARN", f"  …另有 {len(session.skipped) - 5} 个被跳过（原因同上）")
    return session


# ====================================================================== 闭式解
def calibrate_closed_form(F: Sequence[np.ndarray], C: Sequence[np.ndarray],
                          method: str = DEFAULT_MAIN_METHOD) -> np.ndarray:
    """``cv2.calibrateHandEye`` 单方法闭式解，返回 ``X``（4×4）。

    **F 直传（gripper2base）、C 直传（target2cam）** —— 见模块 docstring。
    """
    method = str(method).lower()
    if method not in METHODS:
        raise SolverError(f"未知的求解方法：{method}（可选：{', '.join(METHODS)}）")
    if len(F) < MIN_SAMPLES:
        raise SolverError(f"样本太少：{len(F)} < {MIN_SAMPLES}")

    cv2 = require_handeye_backend()

    constant = getattr(cv2, METHODS[method][0], None)
    if constant is None:
        raise SolverError(f"当前 OpenCV 没有 {METHODS[method][0]}（版本过老？）")

    rotations = [np.asarray(item, dtype=np.float64)[:3, :3] for item in F]
    positions = [np.asarray(item, dtype=np.float64)[:3, 3].reshape(3, 1) for item in F]
    cam_rotations = [np.asarray(item, dtype=np.float64)[:3, :3] for item in C]
    cam_positions = [np.asarray(item, dtype=np.float64)[:3, 3].reshape(3, 1) for item in C]

    rotation, translation = cv2.calibrateHandEye(
        rotations, positions, cam_rotations, cam_positions, method=constant)
    matrix = matrix_from_rt(rotation, translation)
    # cv2 在退化数据上会静静地返回 NaN/非旋转矩阵（实测：传 inv(F) 就给 NaN）。
    # 这里当场拦住 —— 带着 NaN 往下跑，最后报的是“指标很好看但结果不能用”。
    if not np.all(np.isfinite(matrix)):
        raise SolverError(f"{METHODS[str(method).lower()][1]} 解出了非有限值（NaN/Inf）"
                          "—— 数据退化（位姿几乎不动 / 旋转轴共线），换个方法或补采样本")
    if not transforms.is_rotation(matrix):
        raise SolverError(f"{METHODS[str(method).lower()][1]} 解出来的不是合法刚体变换"
                          "—— 同上，先看指标里的运动一致性/条件数")
    return matrix


def refine_two_stage(F: Sequence[np.ndarray], C: Sequence[np.ndarray],
                     X0: np.ndarray, *, huber: bool = True,
                     on_log: Optional[LogHook] = None) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """两阶段 BA 精化：X 与 Y 同时优化（``least_squares``）。

    目标函数就是恒等式本身：让所有点位的 ``M_i = F_i·X·C_i`` 尽量靠拢到同一个
    ``Y``（即最小化 ``Y^{-1}M_i`` 的平移 + 加权旋转残差）。

    :returns: ``(X, Y, info)``；``info`` 含 ``cost / iterations / nfev / huber``
    :raises SolverError: scipy 缺失或优化器报错（调用方应降级到闭式解）
    """
    from scipy.optimize import least_squares  # 懒导入：只有真跑 BA 才需要 scipy

    F = [np.asarray(item, dtype=np.float64) for item in F]
    C = [np.asarray(item, dtype=np.float64) for item in C]

    X0 = np.asarray(X0, dtype=np.float64)
    if not transforms.is_rotation(X0):
        raise SolverError("初值不是合法刚体变换（闭式解不可用？）")
    Y0 = mean_transform([F[i] @ X0 @ C[i] for i in range(len(F))])

    def pack(matrix: np.ndarray) -> np.ndarray:
        rvec, tvec = transforms.to_rvec_tvec(matrix)
        return np.concatenate([np.asarray(rvec).reshape(3), np.asarray(tvec).reshape(3)])

    def unpack(values: np.ndarray) -> np.ndarray:
        return transforms.transform(values[:3], values[3:6])

    start = np.concatenate([pack(X0), pack(Y0)])

    def residuals(values: np.ndarray) -> np.ndarray:
        X = unpack(values[:6])
        Y_inv = transforms.invert(unpack(values[6:]))
        out = []
        for flange, cam in zip(F, C):
            delta = Y_inv @ (flange @ X @ cam)
            out.append(np.concatenate([
                delta[:3, 3],
                np.asarray(transforms.to_rvec_tvec(delta)[0]).reshape(3) * ROTATION_WEIGHT_M,
            ]))
        return np.concatenate(out)

    try:
        solution = least_squares(residuals, start,
                                 loss="huber" if huber else "linear",
                                 f_scale=HUBER_SCALE_M if huber else 1.0)
    except Exception as exc:  # noqa: BLE001 - 优化器失败不该让整轮求解失败
        raise SolverError(f"BA 精化失败：{exc}") from exc

    X = unpack(solution.x[:6])
    Y = unpack(solution.x[6:])
    info = {"cost": float(solution.cost), "iterations": int(solution.nfev),
            "huber": bool(huber), "success": bool(solution.success)}
    if on_log:
        on_log("INFO", f"BA 精化完成：nfev={info['iterations']} cost={info['cost']:.3e}"
                       f"（{'Huber' if huber else '线性'}）")
    return X, Y, info


# ====================================================================== 指标
def sample_errors(F: Sequence[np.ndarray], C: Sequence[np.ndarray],
                  X: np.ndarray, Y: Optional[np.ndarray] = None) -> List[Tuple[float, float]]:
    """逐样本 ``M_i`` 对 ``Ȳ`` 的偏差 ``[(mm, °), …]``。

    ``Y`` 传 ``None`` 时用 ``M_i`` 的均值（PLAN 的口径）；传了就作为参考位姿
    （holdout 复核用"训练集算出的 Ȳ"）。
    """
    matrices = [np.asarray(f, dtype=np.float64) @ X @ np.asarray(c, dtype=np.float64)
                for f, c in zip(F, C)]
    reference = Y if Y is not None else mean_transform(matrices)
    return [transforms.difference(reference, item) for item in matrices]


def motion_consistency(F: Sequence[np.ndarray],
                       C: Sequence[np.ndarray]) -> Tuple[float, float, np.ndarray]:
    """运动一致性：返回 ``(臂运动转角中位值 °, 臂/相机转角差中位值 °, 运动矩阵 3×N)``。

    ``A = F_i⁻¹F_j`` 与 ``B = C_j·C_i⁻¹`` 的转角理论上相等（AX = XB），
    差得越多说明检出/位姿里有问题。
    """
    arms: List[float] = []
    mismatch: List[float] = []
    vectors: List[np.ndarray] = []
    count = len(F)
    for i in range(count - 1):
        for j in (i + 1,):  # 只看相邻点位：相隔太远的点位运动本身就大，混进来没意义
            A = transforms.invert(np.asarray(F[i], dtype=np.float64)) @ np.asarray(F[j], dtype=np.float64)
            B = np.asarray(C[j], dtype=np.float64) @ transforms.invert(np.asarray(C[i], dtype=np.float64))
            arm_angle = transforms.rotation_angle_deg(A)
            cam_angle = transforms.rotation_angle_deg(B)
            arms.append(arm_angle)
            mismatch.append(abs(arm_angle - cam_angle))
            if arm_angle > 1e-6:
                rvec, _ = transforms.to_rvec_tvec(A)
                vectors.append(np.asarray(rvec).reshape(3))
    if not arms:
        return 0.0, 0.0, np.zeros((3, 0))
    matrix = np.stack(vectors, axis=1) if vectors else np.zeros((3, 0))
    return float(np.median(arms)), float(np.median(mismatch)), matrix


def excitation_condition(motion_matrix: np.ndarray) -> float:
    """激发条件数：运动旋转轴×转角矩阵的奇异值比（越小越好，<15 好 / <50 警告）。

    轴聚成一条线（比如只绕一个轴转手腕）时最小奇异值趋近 0 ⇒ 条件数爆炸 ⇒
    手眼标定在其余方向上没有约束。数据少于 3 个非零运动时返回 ``inf``。
    """
    if motion_matrix.size == 0 or motion_matrix.shape[1] < 3:
        return float("inf")
    singular = np.linalg.svd(motion_matrix.astype(np.float64), compute_uv=False)
    smallest = float(singular[2]) if singular.size >= 3 else 0.0
    if smallest < 1e-12:
        return float("inf")
    return float(singular[0] / smallest)


def bootstrap_spread(F: Sequence[np.ndarray], C: Sequence[np.ndarray], times: int,
                     *, seed: int = 0, method: str = DEFAULT_MAIN_METHOD,
                     on_log: Optional[LogHook] = None) -> Optional[Dict]:
    """有放回重采样 ``times`` 次，看解出来的 X 散布多大（只用快方法，不跑 BA）。"""
    times = int(times)
    if times <= 0:
        return None
    rng = random.Random(seed)
    count = len(F)
    poses: List[np.ndarray] = []
    for attempt in range(times):
        picked = [rng.randrange(count) for _ in range(count)]
        try:
            poses.append(calibrate_closed_form([F[i] for i in picked],
                                               [C[i] for i in picked], method))
        except Exception as exc:  # noqa: BLE001 - 个别重采样解不出来就算了
            if on_log and attempt == 0:
                on_log("WARN", f"bootstrap：重采样解失败（{exc}），这一轮统计可能偏乐观")
            continue
    if len(poses) < max(3, times // 4):
        if on_log:
            on_log("WARN", f"bootstrap：只成功了 {len(poses)}/{times} 次，跳过统计")
        return None

    translations = np.array([pose[:3, 3] for pose in poses]) * 1000.0  # mm
    reference = mean_transform(poses)
    rotations = [transforms.difference(reference, pose)[1] for pose in poses]
    result = {
        "times": times, "ok": len(poses),
        "translation_std_mm": [float(v) for v in translations.std(axis=0)],
        "translation_norm_std_mm": float(np.linalg.norm(translations.std(axis=0))),
        "rotation_std_deg": float(np.std(rotations)),
    }
    if on_log:
        on_log("INFO", f"bootstrap：{len(poses)}/{times} 次成功 · 平移散布 "
                       f"±{result['translation_norm_std_mm']:.2f}mm · 旋转散布 "
                       f"±{result['rotation_std_deg']:.2f}°")
    return result


# ====================================================================== 总流程
@dataclass
class SolveResult:
    """一次求解的全部产出（界面画图 + 存盘都用它）。"""

    session: str
    session_dir: Path
    X: np.ndarray
    Y: np.ndarray
    main_method: str
    main_label: str
    methods: List[Dict] = field(default_factory=list)
    errors_mm: List[float] = field(default_factory=list)
    errors_deg: List[float] = field(default_factory=list)
    names: List[str] = field(default_factory=list)
    rms_px: List[float] = field(default_factory=list)
    condition: float = float("inf")
    motion_median_deg: float = 0.0
    motion_mismatch_deg: float = 0.0
    bootstrap: Optional[Dict] = None
    holdout: Optional[Dict] = None
    ba: Optional[Dict] = None
    settings: Optional[SolverSettings] = None
    warnings: List[str] = field(default_factory=list)
    provenance: Optional[Dict] = None
    created: str = ""
    camera: Dict = field(default_factory=dict)

    # ---------------------------------------------------------------- 摘要
    @property
    def translation_mm(self) -> List[float]:
        return [float(v) for v in self.X[:3, 3] * 1000.0]

    def median_error(self) -> Tuple[float, float]:
        if not self.errors_mm:
            return 0.0, 0.0
        return float(np.median(self.errors_mm)), float(np.median(self.errors_deg))

    def diagnose(self) -> Tuple[str, str, str]:
        """返回 ``(条件数文本, 结论文本, 等级)``，等级取 ``ok/warn/bad``。"""
        parts = [
            f"运动一致性：相邻点位臂转角中位 {self.motion_median_deg:.1f}°、"
            f"与相机转角差中位 {self.motion_mismatch_deg:.3f}°"
            f"（差应远小于转角；≥5° 的运动才有信息量）",
            f"逐样本一致性：中位 {self.median_error()[0]:.2f}mm / "
            f"{self.median_error()[1]:.3f}°",
        ]
        if self.bootstrap:
            parts.append(f"bootstrap：平移 ±{self.bootstrap['translation_norm_std_mm']:.2f}mm · "
                         f"旋转 ±{self.bootstrap['rotation_std_deg']:.2f}°"
                         f"（{self.bootstrap['ok']}/{self.bootstrap['times']}）")
        if self.holdout:
            parts.append(f"留出集 {self.holdout['count']} 个：中位 "
                         f"{self.holdout['median_mm']:.2f}mm / {self.holdout['median_deg']:.3f}°")
        if self.ba:
            parts.append(f"主结果 {self.main_label}")
        if self.warnings:
            parts.append("注意：" + "；".join(self.warnings))

        level = "ok"
        if self.condition == float("inf") or self.condition >= COND_WARN:
            level = "bad"
        elif self.condition >= COND_GOOD:
            level = "warn"
        if len(self.errors_mm) < MIN_SAMPLES:
            level = "bad"
        elif len(self.errors_mm) < WARN_SAMPLES and level == "ok":
            level = "warn"
        return f"{self.condition:.2f}", "；".join(parts), level

    # ---------------------------------------------------------------- 行
    def sample_rows(self) -> List[List[str]]:
        """逐样本误差表（列见 ``ui/panels/solve_panel.SAMPLE_COLUMNS``）。"""
        if not self.errors_mm:
            return []
        median = max(float(np.median(self.errors_mm)), 1e-6)
        rows = []
        for index, name in enumerate(self.names):
            mm, deg = self.errors_mm[index], self.errors_deg[index]
            ratio = mm / median
            verdict = "✔ 正常" if ratio <= 1.5 else ("⚠ 偏大" if ratio <= 3.0 else "✖ 疑野值")
            rows.append([name, f"{mm:.2f}", f"{deg:.3f}",
                         f"{(self.rms_px[index] if index < len(self.rms_px) else 0.0):.2f}",
                         verdict])
        return rows

    def method_rows(self) -> List[List[str]]:
        """方法对比表（列见 ``ui/panels/solve_panel.METHOD_COLUMNS``）。"""
        rows = []
        for item in self.methods:
            if not item.get("ok"):
                rows.append([item["label"], "—", "—", "—", "—",
                             item.get("note") or "求解失败"])
                continue
            delta_mm, delta_deg = transforms.difference(self.X, item["X"])
            rows.append([
                item["label"],
                f"{delta_mm:.3f}",
                f"{delta_deg:.3f}",
                f"{item.get('median_mm', float('nan')):.2f}",
                (f"{item['holdout_mm']:.2f}" if item.get("holdout_mm") is not None else "—"),
                item.get("note") or "",
            ])
        return rows

    # ---------------------------------------------------------------- 存盘
    def to_dict(self) -> Dict:
        """``result.json`` 的内容（JSON 友好）。"""
        X = np.asarray(self.X, dtype=np.float64)
        Y = np.asarray(self.Y, dtype=np.float64)
        median_mm, median_deg = self.median_error()
        return {
            "session": self.session,
            "session_dir": str(self.session_dir),
            "created": self.created or time.strftime("%Y-%m-%d %H:%M:%S"),
            "kind": "eye-in-hand · X = T_flange←camera_optical（OpenCV 光轴系）",
            "identity": "F_i · X · C_i = Y = const（F=基座←法兰 m/rad，C=相机←板 m）",
            "units": "矩阵用米；pose_display 用 mm/°",
            "main_method": self.main_method,
            "main_label": self.main_label,
            "X": X.tolist(),
            "Y": Y.tolist(),
            "pose_display": pose_mm_deg(X),
            "quaternion_xyzw": quaternion_xyzw(X),
            "metrics": {
                "samples": len(self.errors_mm),
                "median_translation_mm": median_mm,
                "median_rotation_deg": median_deg,
                "max_translation_mm": float(np.max(self.errors_mm)) if self.errors_mm else 0.0,
                "condition": None if self.condition == float("inf") else self.condition,
                "motion_median_deg": self.motion_median_deg,
                "motion_mismatch_deg": self.motion_mismatch_deg,
                "holdout": self.holdout,
                "bootstrap": self.bootstrap,
                "ba": self.ba,
                "warnings": list(self.warnings),
                "acceptance": {"translation_mm": ACCEPT_TRANSLATION_MM,
                               "rotation_deg": ACCEPT_ROTATION_DEG},
            },
            "methods": [
                {key: value for key, value in {
                    "id": item.get("id"), "label": item.get("label"),
                    "ok": item.get("ok"), "note": item.get("note"),
                    "X": (np.asarray(item["X"]).tolist() if item.get("ok") else None),
                    "pose_display": (pose_mm_deg(item["X"]) if item.get("ok") else None),
                    "median_mm": item.get("median_mm"),
                    "holdout_mm": item.get("holdout_mm"),
                }.items()}
                for item in self.methods
            ],
            "samples": [
                {"name": name, "error_mm": self.errors_mm[i], "error_deg": self.errors_deg[i],
                 "rms_px": self.rms_px[i] if i < len(self.rms_px) else None}
                for i, name in enumerate(self.names)
            ],
            "settings": (self.settings.to_dict() if self.settings else {}),
            "provenance": self.provenance,
            "camera": dict(self.camera),
        }


def solve_session(directory, settings: Optional[SolverSettings] = None, *,
                  on_log: Optional[LogHook] = None,
                  on_progress: Optional[ProgressHook] = None,
                  session: Optional[SessionData] = None) -> SolveResult:
    """跑一整轮求解（会话目录 → :class:`SolveResult`）。

    :raises SolverError: 样本不足、全部方法都解不出来等（消息可直接显示）
    """
    settings = settings or SolverSettings()
    log = on_log or (lambda level, message: None)

    # 在读取/重新检出整批样本之前先查求解后端。缺 Python 绑定属于环境错误，
    # 不应跑完五种方法后再误报成“所有样本姿态不合格”。
    require_handeye_backend()

    def step(percent: int, text: str) -> None:
        if on_progress:
            on_progress(int(percent), text)
        log("INFO", text)

    step(5, f"读取会话：{Path(directory).name}")
    session = session or load_session(directory, settings=settings, on_log=on_log)
    F, C = session.F, session.C
    count = len(F)
    if count < MIN_SAMPLES:
        raise SolverError(
            f"可用样本只有 {count} 个（至少 {MIN_SAMPLES} 个才能解）——"
            "无位姿的手动样本不参与标定，先补齐采集")

    warnings: List[str] = []
    if count < WARN_SAMPLES:
        warnings.append(f"样本数 {count} < {WARN_SAMPLES}，建议再多采一些")
        log("WARN", f"样本数 {count} 偏少（<{WARN_SAMPLES}）：解能有，但对噪声更敏感")

    # ---------------------------------------------------------- 闭式解
    method_results: List[Dict] = []
    total = max(1, len(settings.methods))
    for order, method_id in enumerate(settings.methods):
        label = METHODS.get(method_id, (method_id, method_id))[1]
        step(10 + int(40 * order / total), f"闭式解：{label}")
        item: Dict = {"id": method_id, "label": label, "ok": False,
                      "X": None, "note": "", "median_mm": None, "holdout_mm": None}
        try:
            item["X"] = calibrate_closed_form(F, C, method_id)
            item["ok"] = True
            errors = sample_errors(F, C, item["X"])
            item["median_mm"] = float(np.median([mm for mm, _ in errors]))
        except Exception as exc:  # noqa: BLE001 - 某个方法解不出来不影响别的
            item["note"] = str(exc)
            log("WARN", f"{label} 求解失败：{exc}")
        method_results.append(item)

    ok_methods = [item for item in method_results if item["ok"]]
    if not ok_methods:
        raise SolverError("所有方法都解不出来 —— 检查样本位姿/检出结果（或先用「重新检出」）")

    fallback = next((item for item in ok_methods
                     if item["id"] == DEFAULT_MAIN_METHOD), ok_methods[0])

    # ---------------------------------------------------------- BA 精化
    ba_info = None
    X_main = fallback["X"]
    main_method, main_label = fallback["id"], fallback["label"]
    if settings.use_ba_as_main:
        step(60, "BA 精化（X 与 Y 同时优化）")
        try:
            X_main, _Y_ba, ba_info = refine_two_stage(
                F, C, fallback["X"], huber=settings.huber, on_log=on_log)
            main_method = f"ba+{fallback['id']}"
            main_label = f"BA（初值 {fallback['label']}）"
        except Exception as exc:  # noqa: BLE001 - 降级到闭式解
            warnings.append(f"BA 失败已降级到 {fallback['label']}")
            log("WARN", f"BA 精化失败，主结果改用 {fallback['label']}：{exc}")

    # ---------------------------------------------------------- 指标
    step(70, "计算指标（一致性 / 激发 / 留出集）")
    errors = sample_errors(F, C, X_main)
    Y_mean = mean_transform([np.asarray(f) @ X_main @ np.asarray(c) for f, c in zip(F, C)])
    motions_median, motion_mismatch, motion_matrix = motion_consistency(F, C)
    condition = excitation_condition(motion_matrix)
    if condition == float("inf"):
        warnings.append("运动不足以判激发（旋转轴共线或运动太少）")
    elif condition >= COND_WARN:
        warnings.append(f"激发条件数 {condition:.1f} ≥ {COND_WARN:g}：位姿变化太单一")
    elif condition >= COND_GOOD:
        warnings.append(f"激发条件数 {condition:.1f} ≥ {COND_GOOD:g}：勉强，建议姿态再散一些")

    holdout_info = None
    if settings.holdout > 0 and count - settings.holdout >= MIN_SAMPLES:
        rng = random.Random(settings.seed)
        order = list(range(count))
        rng.shuffle(order)
        test_idx, train_idx = order[:settings.holdout], order[settings.holdout:]
        try:
            X_train = calibrate_closed_form([F[i] for i in train_idx],
                                            [C[i] for i in train_idx], DEFAULT_MAIN_METHOD)
            train_matrices = [np.asarray(F[i]) @ X_train @ np.asarray(C[i]) for i in train_idx]
            Y_train = mean_transform(train_matrices)
            holdout_errors = [transforms.difference(Y_train,
                                                    np.asarray(F[i]) @ X_train @ np.asarray(C[i]))
                              for i in test_idx]
            holdout_info = {
                "count": len(test_idx), "seed": settings.seed,
                "names": [session.observations[i].name for i in test_idx],
                "median_mm": float(np.median([mm for mm, _ in holdout_errors])),
                "median_deg": float(np.median([deg for _, deg in holdout_errors])),
                "max_mm": float(np.max([mm for mm, _ in holdout_errors])),
                "method": DEFAULT_MAIN_METHOD,
            }
            log("INFO", f"留出集复核（{len(test_idx)} 个，只用 {len(train_idx)} 个训练）：中位 "
                        f"{holdout_info['median_mm']:.2f}mm / "
                        f"{holdout_info['median_deg']:.3f}°，最大 "
                        f"{holdout_info['max_mm']:.2f}mm")
        except Exception as exc:  # noqa: BLE001
            log("WARN", f"留出集复核失败：{exc}")
    elif settings.holdout > 0:
        log("WARN", f"留出集 {settings.holdout} 个会让训练集不足 {MIN_SAMPLES} 个，已跳过")

    for item in method_results:  # 各方法自己在留出集上的表现（同一个拆分口径）
        if not item["ok"] or not holdout_info:
            continue
        try:
            rng = random.Random(settings.seed)
            order = list(range(count))
            rng.shuffle(order)
            test_idx, train_idx = order[:settings.holdout], order[settings.holdout:]
            X_train = calibrate_closed_form([F[i] for i in train_idx],
                                            [C[i] for i in train_idx], item["id"])
            Y_train = mean_transform([np.asarray(F[i]) @ X_train @ np.asarray(C[i])
                                      for i in train_idx])
            item["holdout_mm"] = float(np.median([
                transforms.difference(Y_train, np.asarray(F[i]) @ X_train @ np.asarray(C[i]))[0]
                for i in test_idx]))
        except Exception:  # noqa: BLE001 - 某个方法留出集算不了就不显示
            item["holdout_mm"] = None

    bootstrap_info = None
    if settings.bootstrap > 0:
        step(85, f"bootstrap（{settings.bootstrap} 次重采样）")
        bootstrap_info = bootstrap_spread(F, C, settings.bootstrap, seed=settings.seed,
                                          on_log=on_log)

    step(95, "汇总结果")
    provenance = None
    try:
        from calib.handeye_validation import capture_provenance
        provenance = capture_provenance(session)
    except Exception as exc:
        warnings.append(f"训练样本溯源记录未完成，独立验证需原会话：{exc}")
    camera = session.meta.get("camera") or {}
    result = SolveResult(
        session=session.name, session_dir=Path(session.directory),
        X=X_main if isinstance(X_main, np.ndarray) else np.asarray(X_main),
        Y=Y_mean, main_method=main_method, main_label=main_label,
        methods=method_results,
        errors_mm=[mm for mm, _ in errors], errors_deg=[deg for _, deg in errors],
        names=[item.name for item in session.observations],
        rms_px=[item.rms_px for item in session.observations],
        condition=condition, motion_median_deg=motions_median,
        motion_mismatch_deg=motion_mismatch, bootstrap=bootstrap_info,
        holdout=holdout_info, ba=ba_info, settings=settings, warnings=warnings,
        provenance=provenance,
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        camera={key: camera[key] for key in ("backend", "serial", "device") if camera.get(key)},
    )
    median_mm, median_deg = result.median_error()
    step(100, f"求解完成：{main_label} · 逐样本中位 {median_mm:.2f}mm / {median_deg:.3f}°"
              f" · 条件数 {condition:.2f}" if condition != float("inf")
         else f"求解完成：{main_label} · 逐样本中位 {median_mm:.2f}mm / {median_deg:.3f}°")
    return result


# ====================================================================== 输出
def save_result(result: SolveResult, path=None) -> Path:
    """写 ``result.json``（默认落在会话目录里）。"""
    target = Path(path) if path else (Path(result.session_dir) / "result.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = result.to_dict()
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(target)
    return target


def export_yaml(result: SolveResult, path=None) -> Path:
    """导出通用 YAML（不依赖 PyYAML，手写格式化）。"""
    target = Path(path) if path else (Path(result.session_dir) / "handeye_result.yaml")
    target.parent.mkdir(parents=True, exist_ok=True)
    X = np.asarray(result.X, dtype=np.float64)
    pose = pose_mm_deg(X)
    quat = quaternion_xyzw(X)
    median_mm, median_deg = result.median_error()
    lines = [
        "# D405 手眼标定结果（eye-in-hand）",
        f"# 会话：{result.session}    时间：{result.created}",
        "# 约定：X = T_flange←camera_optical（OpenCV 光轴系）；矩阵单位 米；",
        "#       恒等式 F_i · X · C_i = Y（F=基座←法兰，C=相机←板）",
        "# 主结果方法：" + result.main_label,
        "handeye:",
        f"  session: {result.session}",
        f"  created: \"{result.created}\"",
        "  convention: flange_from_camera_optical",
        "  translation_mm: [" + ", ".join(f"{v:.4f}" for v in pose[:3]) + "]",
        "  rotation_deg: [" + ", ".join(f"{v:.4f}" for v in pose[3:]) + "]",
        "  quaternion_xyzw: [" + ", ".join(f"{v:.6f}" for v in quat) + "]",
        "  matrix:",
    ]
    for row in X:
        lines.append("    - [" + ", ".join(f"{value:.9f}" for value in row) + "]")
    lines += [
        "  metrics:",
        f"    samples: {len(result.errors_mm)}",
        f"    median_translation_mm: {median_mm:.4f}",
        f"    median_rotation_deg: {median_deg:.4f}",
        f"    condition: {'null' if result.condition == float('inf') else f'{result.condition:.4f}'}",
        f"    motion_median_deg: {result.motion_median_deg:.4f}",
        f"    motion_mismatch_deg: {result.motion_mismatch_deg:.4f}",
    ]
    if result.holdout:
        lines += [
            "    holdout:",
            f"      count: {result.holdout['count']}",
            f"      median_translation_mm: {result.holdout['median_mm']:.4f}",
            f"      median_rotation_deg: {result.holdout['median_deg']:.4f}",
        ]
    if result.bootstrap:
        lines += [
            "    bootstrap:",
            f"      times: {result.bootstrap['times']}",
            f"      translation_norm_std_mm: {result.bootstrap['translation_norm_std_mm']:.4f}",
            f"      rotation_std_deg: {result.bootstrap['rotation_std_deg']:.4f}",
        ]
    lines += [
        "    acceptance:",
        f"      translation_mm: {ACCEPT_TRANSLATION_MM:g}",
        f"      rotation_deg: {ACCEPT_ROTATION_DEG:g}",
        "",
    ]
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def format_result_matrix(matrix: np.ndarray, decimals: int = 6) -> str:
    """4×4 矩阵排版（界面主结果那块用）。"""
    return transforms.format_matrix(np.asarray(matrix, dtype=np.float64), decimals=decimals,
                                    indent="")
