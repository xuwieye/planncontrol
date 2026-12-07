# -*- coding: utf-8 -*-
"""④页「配准拼接」内核（Qt-free，可干跑）：ROI 裁切 → 多尺度 point-to-plane ICP → 位姿图优化。

与旁边工程 ``merge.py`` 的关系：**算法口径照搬**（多尺度 ICP、fitness/rmse 记账、位姿图 +
Levenberg-Marquardt 全局优化、固定第 0 个节点），只按本项目的场景改了两处：

1. merge.py 用「深度裁剪」把远处墙面/噪声切掉再配准；这里用**会话的裁剪盒（``roi.json``）**切
   —— 桌面、背景这些点数量占优、又跟工件不是一个刚体，不切掉会把 ICP 带偏；
2. merge.py 的画面是连续视频（相邻帧几乎重合，有里程计兜底）；我们的是手拖出来的离散视角，
   初值直接取机械臂位姿 + 手眼 X（``T_i^0 = F_i · X``）——**机械臂就是我们的"里程计"**。

坐标系约定（与 merge.py 一致，别反）::

    pose[i]    : T_cam_i→base（基座←样本，4×4）  初值 = F_i · X
    edge(i, j) : T_i→j，即 p_j = T_i→j @ p_i     —— o3d 的 ICP 返回值就是 src→tgt，可直接当边
    合并       : p_base = pose[i] @ p_cam_i

依赖：``open3d``（**可选**：只有本模块用得到）。没装时 :func:`require_open3d` 给可读报错，
界面把它显示在日志里，其余功能（直接拼接、采集、标定）完全不受影响。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import config
from calib import cloud
from utils import transforms

#: 没装 open3d 时的提示（照抄给用户就好）
OPEN3D_HINT = "配准拼接需要 open3d：pip install open3d（可选依赖，只有这个功能用得到）"

#: ④页「配准算法」四选一（键与界面单选一一对应）：
#: baseline=基线 / limited=受限（修正投影回预算内，推荐）/ feature=特征点加权 / coloricp=颜色梯度
ALGORITHMS = ("baseline", "limited", "feature", "coloricp")
ALGORITHM_LABELS = {"baseline": "基线 ICP", "limited": "受限 ICP（预算内）",
                    "feature": "特征 ICP", "coloricp": "ColorICP"}


class RegisterError(RuntimeError):
    """配准流程错误（缺依赖 / 没给裁剪盒 / 点数不足 / ICP 失败）。"""


def require_open3d():
    """延迟 import open3d；没装给可读错误。返回 ``(o3d, registration)``。"""
    try:
        import open3d as o3d
        from open3d.pipelines import registration as reg
    except Exception as exc:  # noqa: BLE001 - 缺依赖不该影响别的页面
        raise RegisterError(f"{OPEN3D_HINT} —— 实际加载失败：{exc}") from exc
    return o3d, reg


# ====================================================================== 设置
@dataclass
class RegisterSettings:
    """配准参数（界面/命令传进来的都落在这里，默认值 = ``config.STITCH_REG_*``）。"""

    voxel_m: float = config.STITCH_REG_VOXEL_M
    normal_radius_m: float = config.STITCH_REG_NORMAL_RADIUS_M
    normal_max_nn: int = config.STITCH_REG_NORMAL_MAX_NN
    scales_m: Tuple[float, ...] = tuple(config.STITCH_REG_SCALES_M)  # type: ignore[assignment]
    accept_scale_idx: int = config.STITCH_REG_ACCEPT_SCALE_IDX
    max_iter: int = config.STITCH_REG_MAX_ITER
    min_fitness: float = config.STITCH_REG_MIN_FITNESS
    skip: int = config.STITCH_REG_SKIP
    loop: bool = config.STITCH_REG_LOOP
    min_points: int = config.STITCH_REG_MIN_POINTS
    prior_sigma_mm: float = config.STITCH_REG_PRIOR_SIGMA_MM
    prior_sigma_deg: float = config.STITCH_REG_PRIOR_SIGMA_DEG
    #: 单条边允许的最大「修正量」（毫米 / 度）：超过就丢（`0` = 不闸，照 merge.py）
    max_fix_mm: float = config.STITCH_REG_MAX_FIX_MM
    max_fix_deg: float = config.STITCH_REG_MAX_FIX_DEG
    #: 配准算法（④页单选）：``ALGORITHMS`` 之一 —— baseline / limited / feature / coloricp
    algorithm: str = "baseline"
    #: 「受限」的信任域（毫米 / 度）：修正量每档结束都投影回这个半径内
    budget_mm: float = config.STITCH_REG_LIMIT_BUDGET_MM
    budget_deg: float = config.STITCH_REG_LIMIT_BUDGET_DEG
    #: 「特征」保留的曲率最高的源点比例（棱/角/边缘权重高，大平面不进代价）
    feature_top: float = config.STITCH_REG_FEATURE_TOP

    @classmethod
    def from_params(cls, params: Optional[Dict] = None) -> "RegisterSettings":
        """从命令参数建设置（只认这几个键，缺的用默认值）。"""
        params = dict(params or {})
        settings = cls()
        if params.get("reg_voxel_mm") is not None:
            settings.voxel_m = max(0.0, float(params["reg_voxel_mm"]) / 1000.0)
        if params.get("reg_scales_mm"):
            values = [float(value) / 1000.0 for value in params["reg_scales_mm"]]
            settings.scales_m = tuple(values)
        if params.get("reg_max_iter"):
            settings.max_iter = max(1, int(params["reg_max_iter"]))
        if params.get("reg_min_fitness") is not None:
            settings.min_fitness = float(params["reg_min_fitness"])
        if params.get("reg_max_fix_mm") is not None:
            settings.max_fix_mm = float(params["reg_max_fix_mm"])
        if params.get("reg_max_fix_deg") is not None:
            settings.max_fix_deg = float(params["reg_max_fix_deg"])
        if params.get("reg_algorithm") is not None:
            name = str(params["reg_algorithm"]).strip().lower()
            settings.algorithm = name if name in ALGORITHMS else "baseline"
        if params.get("reg_budget_mm") is not None:
            settings.budget_mm = max(0.0, float(params["reg_budget_mm"]))
        if params.get("reg_budget_deg") is not None:
            settings.budget_deg = max(0.0, float(params["reg_budget_deg"]))
        if params.get("reg_feature_top") is not None:
            settings.feature_top = float(min(1.0, max(0.01,
                                                      float(params["reg_feature_top"]))))
        settings.normal_radius_m = max(settings.voxel_m * 2.0, 1e-4)
        return settings

    def describe(self) -> str:
        scales = "/".join(f"{value * 1000:g}" for value in self.scales_m)
        gate = (f"修正上限 {self.max_fix_mm:g}mm/{self.max_fix_deg:g}°"
                if self.max_fix_mm > 0 else "修正上限 关")
        extra = ""
        if self.algorithm == "limited":
            extra = f" · 预算 {self.budget_mm:g}mm/{self.budget_deg:g}°"
        elif self.algorithm == "feature":
            extra = f" · 特征 top {self.feature_top:.0%}"
        return (f"算法 {ALGORITHM_LABELS.get(self.algorithm, self.algorithm)} · "
                f"体素 {self.voxel_m * 1000:g}mm · ICP {scales}mm · 迭代 {self.max_iter} · "
                f"fitness≥{self.min_fitness:.2f} · {gate} · 跳帧 {self.skip} · 回环 "
                f"{'开' if self.loop else '关'}{extra}")


# ====================================================================== 点云准备
def crop_to_roi(xyz: np.ndarray, roi_low, roi_high, *, min_points: int = 0) -> np.ndarray:
    """按裁剪盒裁点云（**这就是 merge.py「深度裁剪」的对应物**）。

    :param roi_low/roi_high: 基座系、米（④页裁剪盒）
    :raises RegisterError: 盒里点太少（框太小 / 没框住工件）
    """
    points = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    keep = cloud.box_mask(points, roi_low, roi_high)
    cropped = points[keep]
    if min_points and cropped.shape[0] < int(min_points):
        raise RegisterError(
            f"裁剪盒里只有 {cropped.shape[0]} 个点（少于 {int(min_points)}）—— "
            "先把框调大/挪到工件上（裁剪盒只影响显示与配准，不动点云文件）")
    return cropped


def to_open3d(points: np.ndarray, o3d):
    """numpy ``(N,3)`` → ``o3d.geometry.PointCloud``。"""
    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(
        np.asarray(points, dtype=np.float64).reshape(-1, 3)))


def from_open3d(pcd) -> np.ndarray:
    """``o3d.geometry.PointCloud`` → numpy ``(N,3)``。"""
    return np.asarray(pcd.points, dtype=np.float64).reshape(-1, 3)


def prepare_pcd(points: np.ndarray, settings: RegisterSettings, o3d):
    """降采样 + 估法线（point-to-plane ICP 要用法线；半径 = 2×体素，照 merge.py）。"""
    pcd = to_open3d(points, o3d)
    if settings.voxel_m > 0:
        pcd = pcd.voxel_down_sample(float(settings.voxel_m))
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
        radius=float(settings.normal_radius_m), max_nn=int(settings.normal_max_nn)))
    return pcd


def prepare_colored_pcd(points: np.ndarray, colors: np.ndarray,
                        settings: RegisterSettings, o3d):
    """带颜色的降采样 + 估法线（ColorICP 用；颜色要在体素降采样**之前**挂上）。"""
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(
        np.asarray(points, dtype=np.float64).reshape(-1, 3)))
    pcd.colors = o3d.utility.Vector3dVector(
        np.asarray(colors, dtype=np.float64).reshape(-1, 3) / 255.0)
    if settings.voxel_m > 0:
        pcd = pcd.voxel_down_sample(float(settings.voxel_m))
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
        radius=float(settings.normal_radius_m), max_nn=int(settings.normal_max_nn)))
    return pcd


def register_pair(src_pcd, tgt_pcd, init, settings: RegisterSettings, reg):
    """多尺度 point-to-plane ICP（照 merge.py 的 ``register_pair``）。

    :returns: ``(T_src→tgt, fits[], rmses[])``（每个尺度一个 fitness/rmse）
    """
    matrix = np.asarray(init, dtype=np.float64).copy()
    fits: List[float] = []
    rmses: List[float] = []
    for distance in settings.scales_m:
        result = reg.registration_icp(
            src_pcd, tgt_pcd, float(distance), matrix,
            reg.TransformationEstimationPointToPlane(),
            reg.ICPConvergenceCriteria(max_iteration=int(settings.max_iter)))
        matrix = np.asarray(result.transformation, dtype=np.float64)
        fits.append(float(result.fitness))
        rmses.append(float(result.inlier_rmse))
    return matrix, fits, rmses


def scale_correction(matrix, init, alpha: float) -> np.ndarray:
    """把 ``matrix`` 相对 ``init`` 的修正按比例缩到 ``alpha``（近似 SE(3) 缩放）。

    轴角 × α + 平移 × α；``alpha >= 1`` 原样返回。「受限 ICP」的"投影回预算"用它。
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    if alpha >= 1.0:
        return matrix
    delta = matrix @ np.linalg.inv(np.asarray(init, dtype=np.float64))
    rotation, translation = delta[:3, :3], delta[:3, 3]
    rot = Rotation.from_matrix(rotation)
    rotvec = rot.as_rotvec()
    angle = float(np.linalg.norm(rotvec))
    if angle > 1e-12:
        scaled = Rotation.from_rotvec(rotvec / angle * angle * alpha).as_matrix()
    else:
        scaled = rotation
    out = np.eye(4)
    out[:3, :3] = scaled
    out[:3, 3] = translation * alpha
    return out @ np.asarray(init, dtype=np.float64)


def register_pair_limited(src_pcd, tgt_pcd, init, settings: RegisterSettings, reg,
                          budget_mm: float, budget_deg: float):
    """同 :func:`register_pair`，但每档结束后把「相对初值的修正」投影回预算内。

    = "受限 / 先验" ICP：把事后那道修正量闸提前装进优化器，防止滑到远处的等价解。
    :returns: ``(T_src→tgt, fits[], rmses[])``（与 register_pair 同形）。
    """
    matrix = np.asarray(init, dtype=np.float64).copy()
    fits: List[float] = []
    rmses: List[float] = []
    for distance in settings.scales_m:
        result = reg.registration_icp(
            src_pcd, tgt_pcd, float(distance), matrix,
            reg.TransformationEstimationPointToPlane(),
            reg.ICPConvergenceCriteria(max_iteration=int(settings.max_iter)))
        candidate = np.asarray(result.transformation, dtype=np.float64)
        moved, turned = pose_delta(init, candidate)
        alpha = 1.0
        if budget_mm > 0 and moved > budget_mm:
            alpha = min(alpha, budget_mm / moved)
        if budget_deg > 0 and turned > budget_deg:
            alpha = min(alpha, budget_deg / turned)
        matrix = scale_correction(candidate, init, float(max(0.0, min(1.0, alpha))))
        fits.append(float(result.fitness))
        rmses.append(float(result.inlier_rmse))
    return matrix, fits, rmses


def curvature_proxy(pcd) -> np.ndarray:
    """局部曲率代理：邻域点沿本点法向的偏移均值（越大越"有棱角"）——特征 ICP 选点用。"""
    points = np.asarray(pcd.points, dtype=np.float64).reshape(-1, 3)
    normals = (np.asarray(pcd.normals, dtype=np.float64).reshape(-1, 3)
               if pcd.has_normals() else None)
    if normals is None or len(points) < 3:
        return np.zeros(len(points), dtype=np.float64)
    k = int(min(13, len(points)))
    _, index = cKDTree(points).query(points, k=k, workers=-1)
    offsets = points[index] - points[:, None, :]
    return np.mean(np.abs(np.einsum("nkj,nj->nk", offsets, normals)), axis=1)


def register_pair_feature(src_pcd, tgt_pcd, init, settings: RegisterSettings, reg, o3d,
                          top_frac: float = 0.30):
    """只用曲率最高的源点做 ICP（棱/角/边缘权重高，大平面不进代价）。

    :returns: ``(T_src→tgt, fits[], rmses[], kept)`` —— kept = 实际参与的特征点数。
    """
    proxy = curvature_proxy(src_pcd)
    keep = np.where(proxy >= float(np.quantile(proxy, 1.0 - float(top_frac))))[0]
    if len(keep) < 300:
        keep = np.argsort(proxy)[-300:]
    feature = o3d.geometry.PointCloud()
    feature.points = o3d.utility.Vector3dVector(np.asarray(src_pcd.points)[keep])
    feature.normals = o3d.utility.Vector3dVector(np.asarray(src_pcd.normals)[keep])
    matrix, fits, rmses = register_pair(feature, tgt_pcd, init, settings, reg)
    return matrix, fits, rmses, int(len(keep))


def register_pair_colored(src_pcd, tgt_pcd, init, settings: RegisterSettings, reg):
    """colored ICP（几何 + 颜色梯度；指望纹理把切向滑动钉住）。

    某一档失败（无对应点等）：已有好结果就停在那并把失败记进 ``notes``；第一档就失败则抛出。
    :returns: ``(T_src→tgt, fits[], rmses[], notes)``。
    """
    matrix = np.asarray(init, dtype=np.float64).copy()
    fits: List[float] = []
    rmses: List[float] = []
    notes: List[str] = []
    for index, distance in enumerate(settings.scales_m):
        try:
            result = reg.registration_colored_icp(
                src_pcd, tgt_pcd, float(distance), matrix,
                reg.TransformationEstimationForColoredICP(),
                reg.ICPConvergenceCriteria(max_iteration=int(settings.max_iter)))
        except Exception as exc:  # noqa: BLE001 - 某一档失败：能停就停
            if index == 0:
                raise
            notes.append(f"{distance * 1000:g}mm 档失败")
            break
        matrix = np.asarray(result.transformation, dtype=np.float64)
        fits.append(float(result.fitness))
        rmses.append(float(result.inlier_rmse))
    return matrix, fits, rmses, notes


def build_edges(count: int, *, skip: int = 2, loop: bool = True) -> List[Tuple]:
    """边表：相邻 + 跳帧 + 首尾回环（照 merge.py）。

    :returns: ``[(i, j, kind, uncertain), …]``，``kind`` ∈ ``odom/skip/loop``
    """
    edges: List[Tuple] = [(index, index + 1, "odom", False)
                          for index in range(max(0, count - 1))]
    if skip >= 2:
        edges += [(index, index + skip, "skip", False)
                  for index in range(max(0, count - skip))]
    if loop and count > 2:
        edges.append((count - 1, 0, "loop", True))
    return edges


# ====================================================================== 位姿工具
def relative_pose(poses: Sequence[np.ndarray], i: int, j: int) -> np.ndarray:
    """由位姿求边：``T_i→j = inv(pose[j]) @ pose[i]``（与 merge.py 同一约定）。"""
    return np.linalg.inv(np.asarray(poses[j], dtype=np.float64)) @ np.asarray(
        poses[i], dtype=np.float64)


def pose_delta(before: np.ndarray, after: np.ndarray) -> Tuple[float, float]:
    """两次位姿差多少：``(平移 mm, 旋转 °)`` —— 用来报告"ICP 把机械臂位姿改了多少"。"""
    delta = np.asarray(after, dtype=np.float64) @ np.linalg.inv(
        np.asarray(before, dtype=np.float64))
    translation = float(np.linalg.norm(delta[:3, 3]) * 1000.0)
    cosine = (float(np.trace(delta[:3, :3])) - 1.0) / 2.0
    angle = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
    return translation, angle


def pcd_arrays(pcd) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """取 open3d 点云的点与法线（点云没有法线时法线返回 ``None``）。"""
    points = np.asarray(pcd.points, dtype=np.float64).reshape(-1, 3)
    normals = (np.asarray(pcd.normals, dtype=np.float64).reshape(-1, 3)
               if pcd.has_normals() else None)
    return points, normals


def fit_quality(pcd_a, pcd_b, matrix_ab, *, limit: int = 20000) -> Dict[str, float]:
    """把 B 点云按 ``matrix_ab``（B→A）搬过去后，量它跟 A 点云**贴得多紧**。

    两个口径（都是中位数，毫米）：

    * ``nn_mm``   —— 最近邻**点**距：直观，但对「沿表面滑动」不敏感（曲面壳上滑几十 mm
      它也不怎么变），所以**不能**单独拿来判配准好坏；
    * ``plane_mm``—— 到 A 最近邻**局部平面**的距离 ``|n·Δ|``：这就是 point-to-plane ICP
      在优化的那个量，滑动会让它变差 —— **用它判「配准有没有变好」**。

    「同一个量、配准前后各算一次」才能说明问题：只有配准后明显更小，才叫 ICP 真的有用。
    """
    a_points, a_normals = pcd_arrays(pcd_a)
    b_points, _ = pcd_arrays(pcd_b)
    if len(a_points) == 0 or len(b_points) == 0:
        return {}
    if len(b_points) > limit:
        pick = np.random.default_rng(0).choice(len(b_points), int(limit), replace=False)
        b_points = b_points[pick]
    moved = cloud.transform(b_points, np.asarray(matrix_ab, dtype=np.float64).reshape(4, 4))
    distance, index = cKDTree(a_points).query(moved, k=1, workers=-1)
    out = {"nn_mm": float(np.median(distance) * 1000.0)}
    if a_normals is not None:
        plane = np.abs(np.einsum("ij,ij->i", a_normals[index], moved - a_points[index]))
        out["plane_mm"] = float(np.median(plane) * 1000.0)
        out["inside_5mm"] = float(np.mean(plane < 0.005))
    return out


def plane_tail(record: Dict) -> str:
    """配对贴合度短语：``" · 贴合 5.41→2.08mm（变好 3.33mm）"``；量不到时给空串。

    对采纳与丢弃的边都适用 —— 被修正量闸丢掉的边靠它看「ICP 结果到底亏不亏」。
    """
    arm, icp = record.get("overlap_arm_mm"), record.get("overlap_icp_mm")
    if arm is None or icp is None:
        return ""
    delta = float(arm) - float(icp)
    if delta > 0.5:
        verdict = f"变好 {delta:.2f}mm"
    elif delta < -0.5:
        verdict = f"变差 {-delta:.2f}mm"
    else:
        verdict = "基本没变"
    return f" · 贴合 {float(arm):.2f}→{float(icp):.2f}mm（{verdict}）"


def describe_edge(record: Dict) -> str:
    """一条边的单行完整结果（终端逐对打印 / GUI 完成报告共用）。

    采纳的也打（「只要做了配准的都打印」）；被丢弃的带上**真实原因**（``reason``，
    而不是「fit=0.6xx < 0.30」那种假不等式）与真实结果（ICP 想改的量、配准前后贴合度）。
    """
    names = (f"{record.get('name_i', record.get('i'))}–"
             f"{record.get('name_j', record.get('j'))}")
    verdict = "丢弃" if record.get("reason") else "采纳"
    text = (f"[{record.get('edge_index', '?')}/{record.get('edge_total', '?')}] "
            f"{record.get('kind', 'edge')} {names}"
            f" · fit={float(record['fitness']):.3f}"
            f" rmse={float(record['rmse_mm']):.2f}mm"
            f" · ICP 修正 {float(record['fix_mm']):.2f}mm/{float(record['fix_deg']):.3f}°"
            f" · {verdict}")
    if record.get("reason"):
        text += f" —— {record['reason']}"
    return text + plane_tail(record)


# ====================================================================== 主入口
def register(samples: Sequence[Dict], X, roi, *, settings: Optional[RegisterSettings] = None,
             on_progress: Optional[Callable[[int, str], None]] = None,
             on_log: Optional[Callable[[str, str], None]] = None,
             on_pair: Optional[Callable[[Dict], None]] = None) -> Dict:
    """把「机械臂位姿给的」各样本位姿精修成「ICP + 位姿图给的」。

    :param samples: 与 :func:`calib.cloud.stitch` 同一份输入
        （``{name, index, xyz(RGB 光轴系), flange_matrix, …}``）
    :param X: ③页 result.json 的 X（flange←camera_optical）
    :param roi: ``(low(3), high(3))`` 米、基座系 —— **必给**（对应 merge.py 的深度裁剪）
    :param on_pair: 每条**做了配准的边**（无论采纳/丢弃）回调一次，给该边的完整记账 dict
        （含 ``reason_kind``/``reason`` 真实原因、``overlap_arm_mm``/``overlap_icp_mm``
        配准前后贴合度）—— GUI 用它把逐对结果同步打印到终端；回调异常会被吞掉。
    :returns: ``{poses, corrections, edges, dropped, names, indices, median_mm, median_deg,
        overlap, settings, points_per_sample}``
    :raises RegisterError: 缺 open3d / 没给裁剪盒 / 样本不足 / 点数不足
    """
    o3d, reg = require_open3d()
    settings = settings or RegisterSettings()
    log = on_log or (lambda level, message: None)

    def progress(percent: int, text: str) -> None:
        if on_progress is not None:
            on_progress(int(percent), str(text))

    if roi is None or roi[0] is None:
        raise RegisterError("配准拼接：先在④页框一个**裁剪盒**（配准只用框里的点）—— "
                           "没有框的话桌面/背景会把 ICP 带偏")
    count = len(samples)
    if count < 2:
        raise RegisterError(f"配准拼接至少要 2 个样本（现在 {count} 个）")

    X = np.asarray(X, dtype=np.float64).reshape(4, 4)
    if not transforms.is_rotation(X):
        raise RegisterError("X 不是合法刚体变换（旋转部分不正交）")

    # ---------------------------------------------------------------- 逐样本：裁 ROI（在基座系里裁）
    # 注意：ICP 在**各自的相机系**里做（与 merge.py 一致）—— 裁剪盒是基座系的概念，
    # 所以先用初值把点放到基座系里判"在不在框内"，再把框内那部分拿回相机系去配准。
    progress(2, f"配准：裁裁剪盒 + 估法线（{count} 个样本）")
    poses: List[np.ndarray] = []
    pcds: List = []
    colored: List = []              # ColorICP 用的带颜色云（其它算法全 None）
    points_per_sample: List[int] = []
    names: List[str] = []
    usable: List[int] = []          # 能参与配准的样本（下标指向原始顺序）
    unusable: List[Dict] = []       # 裁剪盒里点太少的：不配准，但保留在机械臂位姿上
    for index, sample in enumerate(samples):
        pose = np.asarray(sample.get("flange_matrix"), dtype=np.float64).reshape(4, 4)
        base_from_cam = pose @ X                     # 初值：机械臂位姿 + 手眼 X
        xyz_cam = np.asarray(sample["xyz"], dtype=np.float64).reshape(-1, 3)
        in_base = cloud.transform(xyz_cam, base_from_cam)
        inside = cloud.box_mask(in_base, roi[0], roi[1])
        kept = int(inside.sum())
        poses.append(base_from_cam)
        points_per_sample.append(kept)
        names.append(str(sample.get("name") or f"#{index + 1}"))
        if kept < settings.min_points:
            unusable.append({"index": index, "name": names[-1], "points": kept,
                             "reason": f"裁剪盒里只有 {kept} 个点"})
            pcds.append(None)
            colored.append(None)
            log("WARN", f"配准准备 {names[-1]}：裁剪盒里只有 {kept} 个点"
                        f"（少于 {settings.min_points}）—— 这个样本**不参与配准**，"
                        "继续用机械臂位姿（想让它参与就把框挪到它拍到的区域）")
            continue
        rgb = sample.get("rgb")
        colored.append(None if (settings.algorithm != "coloricp" or rgb is None)
                       else prepare_colored_pcd(
                           xyz_cam[inside],
                           np.asarray(rgb, dtype=np.uint8).reshape(-1, 3)[inside],
                           settings, o3d))
        pcds.append(prepare_pcd(xyz_cam[inside], settings, o3d))
        usable.append(index)
        progress(2 + int(18 * (index + 1) / count),
                 f"配准：准备 {names[-1]}（框内 {kept:,} 点 → "
                 f"配准用 {len(pcds[-1].points):,} 点）")
        log("INFO", f"配准准备 {names[-1]}：框内 {kept:,} 点 → "
                    f"体素 {settings.voxel_m * 1000:g}mm 后 {len(pcds[-1].points):,} 点")
    if len(usable) < 2:
        raise RegisterError(
            f"裁剪盒里有足够点（≥{settings.min_points}）的样本只有 {len(usable)} 个，"
            "至少要有 2 个才能配准 —— 把框调大/挪到工件上再试")

    # ---------------------------------------------------------------- 逐边 ICP
    edge_list = build_edges(len(usable), skip=settings.skip, loop=settings.loop)
    accepted: List[Dict] = []
    dropped: List[Dict] = []
    for order, (first, second, kind, uncertain) in enumerate(edge_list):
        i, j = usable[first], usable[second]        # 映射回原始样本下标
        progress(20 + int(50 * order / max(1, len(edge_list))),
                 f"配准：{kind} 边 ({names[i]}, {names[j]}) 第 {order + 1}/{len(edge_list)} 对")
        # 边 = **相机系**里的相对位姿 T_i→j（o3d 的约定，也就是 merge.py 的用法）：
        # 初值由机械臂位姿复合而来（merge.py 的 odom_init），ICP 在它附近精修
        init = relative_pose(poses, i, j)
        matrix = None
        variant_note = ""
        if settings.algorithm == "limited":
            matrix, fits, rmses = register_pair_limited(
                pcds[i], pcds[j], init, settings, reg,
                settings.budget_mm, settings.budget_deg)
        elif settings.algorithm == "feature":
            matrix, fits, rmses, kept = register_pair_feature(
                pcds[i], pcds[j], init, settings, reg, o3d, settings.feature_top)
            variant_note = f"特征点 {kept:,}"
        elif settings.algorithm == "coloricp":
            if colored[i] is None or colored[j] is None:
                log("WARN", "  ColorICP：点云缺 rgb —— 本条边回退基线 ICP")
            else:
                try:
                    matrix, fits, rmses, notes = register_pair_colored(
                        colored[i], colored[j], init, settings, reg)
                    variant_note = "；".join(notes)
                except Exception as exc:  # noqa: BLE001 - 单边失败不该打断整批
                    lines = str(exc).splitlines()
                    log("WARN", f"  ColorICP 失败（{(lines[-1] if lines else str(exc))[-60:]}）"
                                "—— 本条边回退基线 ICP")
        used_algorithm = settings.algorithm if matrix is not None else "baseline"
        if matrix is None:
            matrix, fits, rmses = register_pair(pcds[i], pcds[j], init, settings, reg)
        scale = min(max(0, settings.accept_scale_idx), len(fits) - 1)
        fitness, rmse = fits[scale], rmses[scale]
        moved, turned = pose_delta(init, matrix)     # ICP 相对机械臂初值改了多少
        # 配准前后贴合度：同一把尺子量两次（按机械臂初值 vs 按 ICP 结果搬 j 的点）。
        # 对**每条边**都算 —— 被丢弃的边也要拿得出「真实结果」：被修正量闸拦下的边
        # 到底是滑了（贴合没变好）还是亏了（贴合其实变好却被闸挡），就看这两个数。
        before = fit_quality(pcds[j], pcds[i], init)
        after = fit_quality(pcds[j], pcds[i], matrix)
        record = {
            "i": i, "j": j, "kind": kind, "uncertain": bool(uncertain),
            "algorithm": used_algorithm,
            "name_i": names[i], "name_j": names[j],
            "edge_index": order + 1, "edge_total": len(edge_list),
            "fitness": float(fitness), "rmse_mm": float(rmse) * 1000.0,
            "fits": [float(value) for value in fits],
            "rmses_mm": [float(value) * 1000.0 for value in rmses],
            "fix_mm": float(moved), "fix_deg": float(turned),
            "overlap_arm_mm": before.get("plane_mm"),
            "overlap_icp_mm": after.get("plane_mm"),
            "matrix": matrix.tolist(),
        }
        ok = fitness >= settings.min_fitness
        if not ok:
            # 真实原因之一：重叠不足/配错 —— 文案带实测 fitness 与门槛（汇总/终端都用它）
            record["reason_kind"] = "fitness"
            record["reason"] = (f"fitness {fitness:.3f} 低于门槛 {settings.min_fitness:.2f}"
                                "（两帧重叠不足或配错了）")
        if ok and settings.max_fix_mm > 0 and (moved > settings.max_fix_mm
                                               or turned > settings.max_fix_deg):
            # 闸：手眼标定残差只有几 mm，一条边却想改几十 mm —— 不是精度，是滑到别的极小值了
            ok = False
            record["reason_kind"] = "fix_gate"
            record["reason"] = (f"ICP 想改 {moved:.1f}mm/{turned:.2f}°，超过手眼残差的合理量级"
                                f"（{settings.max_fix_mm:g}mm/{settings.max_fix_deg:g}°）—— "
                                "判为滑到另一个等价解，保持机械臂位姿")
        (accepted if ok else dropped).append(record)
        log("INFO" if ok else "WARN",
            f"  {'采纳' if ok else '丢弃'} {kind} ({names[i]},{names[j]}) "
            f"fit={fitness:.3f} rmse={record['rmse_mm']:.2f}mm "
            f"（ICP 修正 {moved:.2f}mm / {turned:.3f}°）"
            + (f" · {variant_note}" if variant_note else "")
            + (f" —— {record['reason']}" if record.get("reason") else "")
            + plane_tail(record))
        if on_pair is not None:
            try:
                on_pair(record)
            except Exception:  # noqa: BLE001 - 终端打印/回调失败不能打断配准
                pass
    by_reason = {name: sum(1 for item in dropped if item.get("reason_kind") == name)
                 for name in ("fitness", "fix_gate")}
    log("INFO", f"边统计：采纳 {len(accepted)} 条，丢弃 {len(dropped)} 条"
                f"（门槛 fitness ≥ {settings.min_fitness:.2f}"
                + (f"、修正 ≤ {settings.max_fix_mm:g}mm/{settings.max_fix_deg:g}°"
                   if settings.max_fix_mm > 0 else "")
                + (f"；其中 fitness 不达标 {by_reason['fitness']} 条、"
                   f"超修正量闸 {by_reason['fix_gate']} 条" if dropped else "")
                + "）")

    # ---------------------------------------------------------------- 贴合度：配准前 vs 配准后
    # 只看 fitness 不够（它只看"有多少点在对应距离内"，曲面壳上滑几十 mm 也照样高）。
    # 这里记同一个量、前后各算一次：把 j 的点分别按**机械臂初值**和**ICP 结果**搬到 i 系，
    # 量到 i 局部平面的中位距离。配准后明显变小才叫「ICP 有用」；两个数差不多就说明
    # 修正量是滑出来的，不是精度提升。
    # （每条边的贴合度已在逐边循环里算好 —— 那里对**采纳与丢弃**都算，被闸拦下的边也要
    #   拿得出"真实结果"；这里只做汇总，不再重复 cKDTree。）
    quality: List[Dict] = []
    for record in accepted:
        quality.append({"i": int(record["i"]), "j": int(record["j"]),
                        "arm": {"plane_mm": record.get("overlap_arm_mm")},
                        "icp": {"plane_mm": record.get("overlap_icp_mm")}})

    overlap: Dict[str, object] = {}
    arm_values = [item["arm"].get("plane_mm") for item in quality]
    icp_values = [item["icp"].get("plane_mm") for item in quality]
    arm_values = [float(value) for value in arm_values if value is not None]
    icp_values = [float(value) for value in icp_values if value is not None]
    if arm_values and icp_values:
        arm_mm = float(np.median(arm_values))
        icp_mm = float(np.median(icp_values))
        overlap = {
            "arm_mm": arm_mm,
            "icp_mm": icp_mm,
            "pairs": len(arm_values),
            "per_edge": [{"i": item["i"], "j": item["j"],
                           "arm_mm": item["arm"].get("plane_mm"),
                           "icp_mm": item["icp"].get("plane_mm")} for item in quality],
        }
        verdict = ("变好" if icp_mm < arm_mm - 0.5
                   else "变差" if icp_mm > arm_mm + 0.5 else "**基本没变**")
        log("INFO", f"  贴合度（相邻对中位·点到局部平面）：机械臂位姿 {arm_mm:.2f}mm → "
                    f"配准后 {icp_mm:.2f}mm（{verdict}）")
        if icp_mm >= arm_mm - 0.5:
            log("WARN", "  配准没有让贴合变好 —— 机械臂+手眼给出的位姿已经和 ICP 能到的"
                        "水平一样：这时几十 mm 的「修正」多半是在光滑/低结构表面上**滑**，"
                        "不是精度提升；要真配准就把裁剪盒贴着有角/棱/孔的部位框紧")

    # ---------------------------------------------------------------- 位姿图
    progress(72, "配准：位姿图全局优化")
    # 只把「有边连着的」样本放进图里：open3d 的 global_optimization 碰到不连通的图会**直接放弃**
    # （只在 stderr 提一句），而孤立的样本本来就该待在机械臂位姿上。
    linked = sorted({int(record["i"]) for record in accepted}
                    | {int(record["j"]) for record in accepted})
    refined = [np.asarray(pose, dtype=np.float64).copy() for pose in poses]
    if len(linked) < 2:
        # 一条边都不可信：**不报错**，全部沿用机械臂位姿（结果 = 直接拼接），把原因说清楚。
        # 场景太平滑/太单调（大平面、回转体、釉面）时 point-to-plane 有多个**几乎等价**的极小值，
        # 它们之间能差几十 mm 而 fitness/贴合度区分不出来 —— 硬拼不如不拼。
        log("WARN", "没有任何一条边可信（fitness 不达标，或修正量远超手眼残差量级）—— "
                    "本次**全部沿用机械臂位姿**（结果等同「直接拼接」）；要真的配准就把裁剪盒"
                    "贴着有角/棱/孔的部位框紧，或换一个表面有立体结构的工件重采")
        log("WARN", "配对贴合度：本次没有可信的边 —— 无法比较，结果按机械臂位姿算")

    slot_of = {sample: slot for slot, sample in enumerate(linked)}
    graph = reg.PoseGraph()
    for sample in linked:
        graph.nodes.append(reg.PoseGraphNode(np.asarray(poses[sample], dtype=np.float64).copy()))
    for record in accepted:
        info = np.eye(6) * (record["fitness"] / max(record["rmse_mm"] / 1000.0, 1e-4) ** 2)
        graph.edges.append(reg.PoseGraphEdge(
            slot_of[int(record["i"])], slot_of[int(record["j"])],
            np.asarray(record["matrix"], dtype=np.float64),
            info, bool(record["uncertain"])))
    if settings.prior_sigma_mm > 0:
        # 可选：把每个样本「拴」在机械臂位姿上（弱信息矩阵）——防止孤链整体漂走
        sigma_m = settings.prior_sigma_mm / 1000.0
        sigma_r = math.radians(max(settings.prior_sigma_deg, 1e-3))
        info = np.diag([1.0 / max(sigma_r, 1e-6) ** 2] * 3
                       + [1.0 / max(sigma_m, 1e-6) ** 2] * 3)
        anchor = linked[0]
        for sample in linked[1:]:
            graph.edges.append(reg.PoseGraphEdge(
                slot_of[anchor], slot_of[sample], relative_pose(poses, anchor, sample),
                info, False))
        log("INFO", f"  已加弱先验边：σ = {settings.prior_sigma_mm:g}mm / "
                    f"{settings.prior_sigma_deg:g}°（把样本拴在机械臂位姿附近）")

    option = reg.GlobalOptimizationOption(
        max_correspondence_distance=float(max(settings.voxel_m * 3.0, 0.005)),
        edge_prune_threshold=0.25, preference_loop_closure=1.0, reference_node=0)
    if len(linked) >= 2:
        reg.global_optimization(graph, reg.GlobalOptimizationLevenbergMarquardt(),
                                reg.GlobalOptimizationConvergenceCriteria(), option)
        for sample in linked:
            refined[sample] = np.asarray(graph.nodes[slot_of[sample]].pose,
                                         dtype=np.float64).copy()

    # ---------------------------------------------------------------- 修正量 + 诊断
    corrections: List[Dict] = []
    for index, name in enumerate(names):
        moved, turned = pose_delta(poses[index], refined[index])
        corrections.append({"index": index, "name": name,
                            "mm": float(moved), "deg": float(turned),
                            "touched": any(int(record["i"]) == index or int(record["j"]) == index
                                           for record in accepted)})
    connected = [item for item in corrections if item["touched"]]
    isolated = [item for item in corrections if not item["touched"]]
    moves = sorted(item["mm"] for item in connected) or [0.0]
    turns = sorted(item["deg"] for item in connected) or [0.0]
    median_mm = float(np.median(moves))
    median_deg = float(np.median(turns))
    for item in corrections:
        if item["touched"]:
            log("INFO", f"  修正 {item['name']}：平移 {item['mm']:.2f}mm · "
                        f"旋转 {item['deg']:.3f}°（相对机械臂+手眼的结果）")
        else:
            log("WARN", f"  修正 {item['name']}：一条达标的边都没有 —— "
                        "**沿用机械臂位姿**（它与别人重叠不足，或有错位没被发现）")
    for record in dropped:
        # 真实原因 + 真实结果：修正量闸拦下的边，也要说清 ICP 想改多少、改完贴不贴
        log("WARN", f"  丢弃的边 {names[record['i']]}–{names[record['j']]}："
                    f"{record.get('reason') or '原因未记录'}"
                    f" · fit={record['fitness']:.3f} rmse={record['rmse_mm']:.2f}mm"
                    f" · ICP 修正 {record['fix_mm']:.2f}mm/{record['fix_deg']:.3f}°"
                    + plane_tail(record))

    progress(80, f"配准完成：{len(accepted)}/{len(edge_list)} 条边"
                 f"（中位修正 {median_mm:.2f}mm / {median_deg:.3f}°）")
    return {
        "poses": refined,
        "poses_init": poses,
        "corrections": corrections,
        "edges": accepted,
        "dropped": dropped,
        "isolated": [item["name"] for item in isolated],
        "unusable": unusable,
        "usable": list(usable),
        "names": names,
        "points_per_sample": points_per_sample,
        "median_mm": median_mm,
        "median_deg": median_deg,
        "overlap": overlap,
        "settings": settings,
        "roi": (np.asarray(roi[0], dtype=np.float64).tolist(),
                np.asarray(roi[1], dtype=np.float64).tolist()),
    }
