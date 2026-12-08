# -*- coding: utf-8 -*-
"""同一个角点：双目三角化 3D ↔ 深度图读数 —— 离线对账工具。

用途（2026-09-23 用户要求）：从采集会话里挑一个样本，把**同一个 ChArUco 角点**
在左、右红外图里的 2D 坐标找出来 → 按双目原理算 3D 坐标 → 再把这个 3D 点投到
``depth_XX.png`` 上读同一点的深度 → 比较两者的差。

为什么这么比是有意义的
----------------------
* D405 的深度本来就是**它自己的双目**算出来的：``Z = fx·B/d``（B = 左右红外基线，
  本机实测 18.015mm）。本工具拿**留档的左右红外图**把这条式子重算一遍：
  深度图读到的是「管子出口」，三角化读到的是「手工重建」——两边对上，说明留档图、
  内参、基线、深度尺度这一整条链自洽；对不上，就是链条里某处不对。
* 深度图原点 = **左红外光心**（左红外内参与深度内参逐位相同，本机实测），所以
  左红外的像素 ≈ 深度图的像素；右图只提供**视差**，不直接给像素坐标。
* 视差灵敏度 ``|dZ/dd| = Z²/(fx·B)``：本机 0.35~0.4m 处 **≈ 12mm 每像素**
  （0.1px 视差误差 ≈ 1.2mm）—— 这决定「差多少算正常」，比任何硬阈值都可靠。

打法和产物
----------
在 ``d405_handeye`` 目录用 work 环境跑::

    python coordinateTest.py                        # 最新会话 · pose_001 · 第 0 帧 · 居中角点
    python coordinateTest.py --sample 7 --frame 2   # 指定样本/帧
    python coordinateTest.py --corner 11            # 指定角点 id（0..19）
    python coordinateTest.py --baseline-mm 18.0     # 换基线再算（敏感度试验）
    python coordinateTest.py --sample-dir calib_data/session_x/samples/pose_004
    python coordinateTest.py --upscale 2                  # 反光/发虚的帧先放大再检出
    python coordinateTest.py --list                 # 列会话/样本
    python coordinateTest.py --selftest             # 合成数据自检（不碰真实数据）

产物在 ``preview/coordtest_<会话>_<样本>_<帧>_<时间戳>/``：
``left_annotated.png`` / ``right_annotated.png`` / ``depth_annotated.png`` /
``depth_crop.png``（选中点的放大图）+ ``readout.json``（全部数字，便于事后比对）。
图上只写 ASCII（cv2.putText 不吃中文）。

约定与坑（照抄仓库既有结论，别在这里另发明）
--------------------------------------------
* 样本里 ``color_XX.jpg`` / ``depth_XX.png`` / ``ir_left_XX.png`` / ``ir_right_XX.png``
  是**同一个 frameset**（同一时刻），所以 ``_XX`` 帧号可以放心互相配。
* 红外与深度的畸变系数全 0（出厂已校正），角点可直接在像素上用；
  彩色是 ``inverse_brown_conrady``，别把彩色的畸变模型套到红外上。
* 左右红外是一对**已校正**图：同一个角点应在同一行（|Δv| 很小）。表里给 |Δv|，
  它明显大 = 图不是校正对（或匹配错了），此时 Z=fx·B/d 不成立。
* 红外图对比度低，严格档（``minMarkers=2``，与采集链路一致）常只出一半角点 ——
  本工具按 2→1→0 自动放宽，**选档前先过一道关**：左右共同角点够多、且 |Δv| 中位
  ≤ 1px（「像不像一对校正图」）。放宽只增加角点、不移动已有角点（实测同一 id
  位置逐位不变）；该帧板面反光/发虚、marker 在 raw 尺度解不出来时（外推角点会
  明显对不上行），工具会直接判「该帧不可信」，可用 ``--upscale 2`` 放大后再试。
* 深度是 16bit 原值 PNG，除以 ``meta.camera.depth_scale_m``（= 1e-4）才是米。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
except ImportError as exc:  # pragma: no cover - 环境缺件时给一句话
    raise SystemExit(f"需要 OpenCV（work 环境）：{exc}")

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from calib.board import DEFAULT_MIN_MARKERS, BoardDetector  # noqa: E402
from calib.dataset import SAMPLE_PREFIX, SESSION_PREFIX, sample_index  # noqa: E402

#: 左右红外基线（米）——D405 实测 18.015mm（设备自报 "Stereo Baseline" 18.0，相互印证）
DEFAULT_BASELINE_MM = 18.015

#: 深度取样窗口的扩大档位：先用 --window（默认 5×5），全是空洞就逐步放大
WINDOW_LADDER: Tuple[int, ...] = (11, 21)

#: 判定「左右两图像不像一对已校正图」：共同角点的 |Δv| 中位超过它就说明这帧不能信
#: （marker 反光/发虚、没检出几个时，外推出来的角点会明显对不上行）
PAIR_DV_TOL_PX = 1.0

#: 一次比对至少要有的共同角点数（与 config.CAPTURE_MIN_CORNERS 同口径）
PAIR_MIN_CORNERS = 8


# ====================================================================== 内参
class Intrinsics:
    """一路视频流的内参（读 ``meta.json`` 的 ``camera.streams.<name>``）。

    图片实际尺寸与 meta 记录的 ``w/h`` 不一致时按比例缩放（正常情况两者相同，
    系数=1；很老的会话 meta 里没有 w/h，就按「图片尺寸=原尺寸」处理，系数也=1）。
    """

    def __init__(self, fx: float, fy: float, cx: float, cy: float,
                 width: int, height: int, model: str = "",
                 coeffs: Optional[Sequence[float]] = None) -> None:
        self.fx = float(fx)
        self.fy = float(fy)
        self.cx = float(cx)
        self.cy = float(cy)
        self.width = int(width)
        self.height = int(height)
        self.model = str(model)
        self.coeffs = [float(v) for v in (coeffs or [])]

    # ---------------------------------------------------------------- 构造
    @classmethod
    def from_meta(cls, meta: dict, name: str, image_shape: Tuple[int, int]) -> "Intrinsics":
        """从会话 meta 取某路流内参，并按**图片实际尺寸**缩放。

        :param image_shape: ``(h, w)``（直接喂 ``image.shape`` 即可）
        """
        streams = ((meta.get("camera") or {}).get("streams") or {})
        data = streams.get(name) or {}
        if not data.get("fx"):
            raise KeyError(
                f"meta.json 里没有 streams.{name} 内参 —— 这个会话可能没留档该流"
                f"（camera.enabled_streams = {(meta.get('camera') or {}).get('enabled_streams')}）"
            )
        image_h, image_w = int(image_shape[0]), int(image_shape[1])
        meta_w = int(data.get("w") or image_w)
        meta_h = int(data.get("h") or image_h)
        sx = image_w / float(meta_w)
        sy = image_h / float(meta_h)
        return cls(fx=data["fx"] * sx, fy=data["fy"] * sy,
                   cx=data["ppx"] * sx, cy=data["ppy"] * sy,
                   width=image_w, height=image_h,
                   model=str(data.get("model", "")),
                   coeffs=data.get("coeffs"))

    # ---------------------------------------------------------------- 几何
    def matrix(self) -> np.ndarray:
        """3×3 内参矩阵（给 OpenCV 用，float64）。"""
        return np.array([[self.fx, 0.0, self.cx],
                         [0.0, self.fy, self.cy],
                         [0.0, 0.0, 1.0]], dtype=np.float64)

    def project(self, point_m: Sequence[float]) -> Tuple[float, float]:
        """相机系 3D 点（米）→ 像素 ``(u, v)``（针孔，无畸变 —— 红外/深度流）。"""
        x, y, z = (float(v) for v in point_m[:3])
        u = self.fx * x / z + self.cx
        v_ = self.fy * y / z + self.cy
        return u, v_

    def back_project(self, u: float, v: float, z_m: float) -> np.ndarray:
        """像素 + 深度（米）→ 相机系 3D 点（米）。"""
        z = float(z_m)
        return np.array([(float(u) - self.cx) * z / self.fx,
                         (float(v) - self.cy) * z / self.fy,
                         z], dtype=np.float64)

    def to_dict(self) -> Dict:
        return {"fx": self.fx, "fy": self.fy, "ppx": self.cx, "ppy": self.cy,
                "w": self.width, "h": self.height, "model": self.model}


# ====================================================================== 几何
def triangulate_rectified(u_l: float, v_l: float, u_r: float, v_r: float,
                          intr_left: Intrinsics, baseline_m: float
                          ) -> Tuple[Optional[np.ndarray], float]:
    """已校正双目对：由左右像素算 3D（左红外光心系，米）。

    ``Z = fx·B/d``，``X = (u_l-cx)·Z/fx``，``Y = (v_l-cy)·Z/fy``；
    ``d = u_l - u_r``（右相机在左相机 +X 方向 B 处，视差为正）。

    :returns: ``(点 或 None, 视差 d)``；``d <= 0`` 视为匹配有误，返回 ``None``
    """
    d = float(u_l) - float(u_r)
    if d <= 1e-9:
        return None, d
    z_m = intr_left.fx * float(baseline_m) / d
    return intr_left.back_project(u_l, v_l, z_m), d


def disparity_sensitivity_mm_per_px(z_m: float, intr_left: Intrinsics,
                                    baseline_m: float) -> float:
    """该距离下「1px 视差 ≈ 多少 mm 深度」：``Z²/(fx·B)``。"""
    return (float(z_m) ** 2) / (intr_left.fx * float(baseline_m)) * 1000.0


# ====================================================================== 深度取样
def sample_depth(depth: np.ndarray, scale_m: float, u: float, v: float,
                 window: int = 5, ladder: Sequence[int] = WINDOW_LADDER) -> Dict:
    """取 ``(u, v)`` 附近 window×window 的深度（Z16 原值 → 米）。

    用**中位**而不是中心单点：板上角点正好落在黑白交界，深度偶发空洞/毛刺，
    单点读数不稳；窗口里全无效就按 ``ladder`` 逐步放大窗口。

    :returns: dict（``ok=False`` 时 ``reason`` 说明原因，``raw_point`` 仍给出
        最近邻像素的原始值供排查）
    """
    h, w = depth.shape[:2]
    u0, v0 = int(round(float(u))), int(round(float(v)))
    info: Dict = {"ok": False, "u": u0, "v": v0, "reason": "", "raw_point": None,
                  "window": 0, "valid": 0, "total": 0,
                  "raw_min": None, "raw_max": None,
                  "median_raw": None, "depth_m": None}
    if not (0 <= u0 < w and 0 <= v0 < h):
        info["reason"] = f"投影点 ({u0}, {v0}) 不在深度图（{w}×{h}）内"
        return info
    info["raw_point"] = int(depth[v0, u0])

    sizes: List[int] = []
    for size in (max(1, int(window)), *ladder):
        if size not in sizes:
            sizes.append(size)
    for size in sorted(sizes):
        r = max(0, size // 2)
        block = depth[max(0, v0 - r):min(h, v0 + r + 1),
                      max(0, u0 - r):min(w, u0 + r + 1)]
        values = block[block > 0]
        if values.size:
            median_raw = float(np.median(values))
            info.update(ok=True, window=int(size),
                        valid=int(values.size), total=int(block.size),
                        raw_min=float(values.min()), raw_max=float(values.max()),
                        median_raw=median_raw, depth_m=median_raw * float(scale_m))
            return info
    info["reason"] = "窗口内没有有效深度（全是 0 / 空洞）"
    return info


# ====================================================================== 检出
def detect_map(detector: BoardDetector, gray: np.ndarray) -> Tuple[Dict[int, np.ndarray], "object"]:
    """检出 ChArUco 内角点 → ``{id: (u, v)}``（失败返回空 dict，原因在返回的 Detection 里）。"""
    detection = detector.detect(gray)
    if not detection.ok:
        return {}, detection
    ids = detection.ids.reshape(-1).astype(int)
    points = detection.corners.reshape(-1, 2).astype(np.float64)
    return {int(i): points[k] for k, i in enumerate(ids)}, detection


# ====================================================================== 单点核对
def measure_corner(corner_id: int, left_map: Dict[int, np.ndarray],
                   right_map: Dict[int, np.ndarray], intr_left: Intrinsics,
                   intr_depth: Intrinsics, depth: np.ndarray, scale_m: float,
                   baseline_m: float, window: int) -> Dict:
    """一个角点走完全程：左右像素 → 视差 → 三角化 3D → 投到深度图 → 读深度 → 对比。"""
    u_l, v_l = (float(x) for x in left_map[corner_id])
    u_r, v_r = (float(x) for x in right_map[corner_id])
    row: Dict = {"id": int(corner_id), "u_l": u_l, "v_l": v_l, "u_r": u_r, "v_r": v_r,
                 "dv_px": v_l - v_r, "ok": False, "note": ""}

    point, d = triangulate_rectified(u_l, v_l, u_r, v_r, intr_left, baseline_m)
    row["disparity_px"] = d
    if point is None:
        row["note"] = "视差 d <= 0（左右匹配有误？）"
        return row

    z_m = float(point[2])
    u_d, v_d = intr_depth.project(point)
    row.update(z_stereo_m=z_m, x_m=float(point[0]), y_m=float(point[1]),
               u_d=u_d, v_d=v_d)

    depth_info = sample_depth(depth, scale_m, u_d, v_d, window)
    row["depth"] = depth_info
    if not depth_info["ok"]:
        row["note"] = depth_info["reason"]
        return row

    z_d_m = float(depth_info["depth_m"])
    point_depth = intr_depth.back_project(u_d, v_d, z_d_m)
    row.update(z_depth_m=z_d_m,
               dz_mm=(z_d_m - z_m) * 1000.0,
               dist3d_mm=float(np.linalg.norm(point_depth - point)) * 1000.0,
               b_implied_mm=d * z_d_m / intr_left.fx * 1000.0,
               b_ratio=z_d_m / z_m)
    row["ok"] = True
    return row


# ====================================================================== 可视化
def depth_to_color(depth: np.ndarray, scale_m: float) -> np.ndarray:
    """Z16 原值深度 → 假彩色 BGR（显示区间取有效值的 2%~98%，0 画黑）。"""
    valid = depth > 0
    if not np.any(valid):
        return np.zeros((*depth.shape, 3), dtype="uint8")
    raw_lo, raw_hi = (float(x) for x in np.percentile(depth[valid], (2, 98)))
    span = max(1e-6, (raw_hi - raw_lo) * scale_m)
    norm = np.clip((depth.astype("float32") * scale_m - raw_lo * scale_m) / span, 0.0, 1.0)
    color_map = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
    color = cv2.applyColorMap((norm * 255).astype("uint8"), color_map)
    color[~valid] = 0
    return color


def annotate_ir(gray: np.ndarray, points: Dict[int, np.ndarray], selected_id: int,
                title: str, color=(0, 0, 255), line_y: Optional[float] = None) -> np.ndarray:
    """红外图 + 全部共同角点 + 选中点（含 id 与像素坐标，文字只用 ASCII）。"""
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for cid in sorted(points):
        u, v = (float(x) for x in points[cid])
        cv2.circle(vis, (int(round(u)), int(round(v))), 6, (0, 200, 0), 1, cv2.LINE_AA)
        cv2.putText(vis, str(cid), (int(round(u)) + 7, int(round(v)) - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 0), 1, cv2.LINE_AA)
    if line_y is not None:  # 极线：右图的同一角点应落在这一行上
        cv2.line(vis, (0, int(round(line_y))), (vis.shape[1] - 1, int(round(line_y))),
                 (0, 220, 220), 1, cv2.LINE_AA)
    u, v = (float(x) for x in points[selected_id])
    center = (int(round(u)), int(round(v)))
    cv2.circle(vis, center, 14, color, 2, cv2.LINE_AA)
    cv2.drawMarker(vis, center, color, cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
    cv2.putText(vis, f"{title} id={selected_id} u={u:.2f} v={v:.2f}",
                (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return vis


def annotate_depth(depth: np.ndarray, scale_m: float, corners_px: Dict[int, np.ndarray],
                   selected_id: int, lines: Sequence[str]) -> np.ndarray:
    """深度假彩色 + 所有角点的投影位置（绿）+ 选中点十字（红）+ 数值（ASCII）。"""
    vis = depth_to_color(depth, scale_m)
    for cid in sorted(corners_px):
        u, v = (float(x) for x in corners_px[cid])
        cv2.circle(vis, (int(round(u)), int(round(v))), 5, (0, 255, 0), 1, cv2.LINE_AA)
    u, v = (float(x) for x in corners_px[selected_id])
    center = (int(round(u)), int(round(v)))
    cv2.circle(vis, center, 16, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.drawMarker(vis, center, (0, 0, 255), cv2.MARKER_CROSS, 26, 2, cv2.LINE_AA)
    for index, text in enumerate(lines):
        cv2.putText(vis, text, (12, 34 + 30 * index), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def depth_crop(depth: np.ndarray, scale_m: float, u: float, v: float,
               half: int = 60, zoom: int = 4, window: int = 5) -> np.ndarray:
    """选中点附近的深度放大图（最近邻 4×），画窗口范围与十字。"""
    h, w = depth.shape[:2]
    u0, v0 = int(round(float(u))), int(round(float(v)))
    x0, x1 = max(0, u0 - half), min(w, u0 + half + 1)
    y0, y1 = max(0, v0 - half), min(h, v0 + half + 1)
    crop = depth[y0:y1, x0:x1]
    color = depth_to_color(crop, scale_m)
    big = cv2.resize(color, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    center = (int((u0 - x0) * zoom), int((v0 - y0) * zoom))
    cv2.drawMarker(big, center, (0, 0, 255), cv2.MARKER_CROSS, 24 * zoom // 2, 2,
                   cv2.LINE_AA)
    cv2.circle(big, center, max(2, int(window) // 2 * zoom), (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(big, f"({u}, {v}) window={window}px zoom={zoom}x",
                (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return big


# ====================================================================== 选会话/样本
def list_sessions(root: Path) -> List[Path]:
    if not root.exists():
        return []
    return sorted((item for item in root.iterdir()
                   if item.is_dir() and item.name.startswith(SESSION_PREFIX)),
                  key=lambda item: item.name)


def list_samples(session_dir: Path) -> List[Path]:
    samples = session_dir / "samples"
    if not samples.exists():
        return []
    return sorted((item for item in samples.iterdir()
                   if item.is_dir() and sample_index(item) is not None),
                  key=lambda item: sample_index(item) or 0)


def resolve_session(arg: Optional[str]) -> Path:
    if arg:
        candidate = Path(arg)
        if candidate.is_dir():
            return candidate.resolve()
        named = config.DATA_ROOT / str(arg)
        if named.is_dir():
            return named.resolve()
        raise SystemExit(f"找不到会话：{arg}")
    sessions = list_sessions(config.DATA_ROOT)
    if not sessions:
        raise SystemExit(f"{config.DATA_ROOT} 下没有 {SESSION_PREFIX}* 会话")
    return sessions[-1]


def resolve_sample(session_dir: Path, index: int, sample_dir_arg: Optional[str]) -> Path:
    if sample_dir_arg:
        candidate = Path(sample_dir_arg)
        if not candidate.is_dir():
            raise SystemExit(f"找不到样本目录：{sample_dir_arg}")
        return candidate.resolve()
    candidate = session_dir / "samples" / f"{SAMPLE_PREFIX}{int(index):03d}"
    if not candidate.is_dir():
        available = ", ".join(item.name for item in list_samples(session_dir)) or "（空）"
        raise SystemExit(f"会话里没有样本 {candidate.name}；现有：{available}")
    return candidate


def cmd_list() -> int:
    sessions = list_sessions(config.DATA_ROOT)
    if not sessions:
        print(f"（{config.DATA_ROOT} 下没有 {SESSION_PREFIX}* 会话）")
        return 1
    print(f"会话根目录：{config.DATA_ROOT}")
    for session in sessions:
        samples = list_samples(session)
        streams = "?"
        try:
            meta = json.loads((session / "meta.json").read_text(encoding="utf-8"))
            streams = "/".join((meta.get("camera") or {}).get("enabled_streams") or []) or "?"
        except Exception:  # noqa: BLE001 - 列表用法别被坏 meta 挡住
            pass
        usable = "可跑" if {"ir_left", "ir_right", "depth"} <= set(streams.split("/")) else "缺留档流"
        print(f"  {session.name}  样本 {len(samples):>2} 个 · 留档流 {streams}  [{usable}]")
    print(f"\n默认用最新的：{sessions[-1].name}")
    return 0


# ====================================================================== 主流程
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="同一个角点：双目三角化 3D ↔ 深度图读数（离线核对）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--session", help="会话目录名或路径（默认：calib_data 下最新）")
    parser.add_argument("--sample", type=int, default=1, help="样本序号（pose_XXX 的 XXX）")
    parser.add_argument("--sample-dir", help="直接指定样本目录（给了就忽略 --session/--sample）")
    parser.add_argument("--frame", type=int, default=0, help="帧号（与文件名的 _XX 对应）")
    parser.add_argument("--corner", type=int, default=None,
                        help="指定角点 id；默认选最靠近图心的共同角点")
    parser.add_argument("--baseline-mm", type=float, default=DEFAULT_BASELINE_MM,
                        help="左右红外基线（mm）")
    parser.add_argument("--min-markers", type=int, default=None,
                        help="ChArUco 角点的最少相邻 marker 数；默认自动 2→1→0 "
                             "取共同角点最多的一档")
    parser.add_argument("--window", type=int, default=5, help="深度取样窗口边长（像素）")
    parser.add_argument("--upscale", type=int, default=1,
                        help="做检出前把左右红外放大几倍（反光/发虚的帧用得上，"
                             "内参随图片尺寸自动缩放；放大后角点噪声也变大，别当真值）")
    parser.add_argument("--out", help="产物目录（默认 preview/coordtest_<会话>_<样本>_<帧>_<时间戳>）")
    parser.add_argument("--no-save", action="store_true", help="只打印，不存图/JSON")
    parser.add_argument("--list", action="store_true", help="列会话与样本后退出")
    parser.add_argument("--selftest", action="store_true", help="合成数据自检（不碰真实数据）")
    return parser


def _fmt(value: Optional[float], width: int, digits: int = 2) -> str:
    return f"{value:>{width}.{digits}f}" if value is not None else " " * width


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        return selftest()
    if args.list:
        return cmd_list()

    session_dir = resolve_session(args.session)
    sample_dir = resolve_sample(session_dir, args.sample, args.sample_dir)
    meta_path = session_dir / "meta.json"
    if not meta_path.exists():
        raise SystemExit(f"读不到 {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    baseline_m = float(args.baseline_mm) / 1000.0
    scale_m = (meta.get("camera") or {}).get("depth_scale_m")
    if not scale_m:
        raise SystemExit("meta.json 里没有 camera.depth_scale_m —— 没法把深度原值换成米")

    paths = {name: sample_dir / f"{name}_{args.frame:02d}.png"
             for name in ("depth", "ir_left", "ir_right")}
    for name, path in paths.items():
        if not path.exists():
            raise SystemExit(f"缺图 {path.name}（样本 {sample_dir.name} 里没有这一帧？）"
                             f"\n  {sorted(item.name for item in sample_dir.glob('*_*.png'))}")
    left = cv2.imread(str(paths["ir_left"]), cv2.IMREAD_GRAYSCALE)
    right = cv2.imread(str(paths["ir_right"]), cv2.IMREAD_GRAYSCALE)
    depth = cv2.imread(str(paths["depth"]), cv2.IMREAD_UNCHANGED)
    for image, path in ((left, paths["ir_left"]), (right, paths["ir_right"]),
                        (depth, paths["depth"])):
        if image is None:
            raise SystemExit(f"读图失败：{path}")
    if depth.dtype != np.uint16:
        raise SystemExit(f"depth_XX.png 应为 16bit 原值，实际 {depth.dtype} —— 是不是读成了对齐深度？")

    # 放大再检出：板被灯照得发白/marker 糊的时候，raw 尺度上 ArUco 解不出几个码
    upscale = max(1, int(args.upscale))
    if upscale > 1:
        left = cv2.resize(left, None, fx=upscale, fy=upscale,
                          interpolation=cv2.INTER_LINEAR)
        right = cv2.resize(right, None, fx=upscale, fy=upscale,
                           interpolation=cv2.INTER_LINEAR)

    intr_left = Intrinsics.from_meta(meta, "ir_left", left.shape)
    intr_right = Intrinsics.from_meta(meta, "ir_right", right.shape)
    intr_depth = Intrinsics.from_meta(meta, "depth", depth.shape)

    # ------------------------------------------------------------------ 检出
    # 红外图对比度低 → 严格档（minMarkers=2）常只出一半角点；按 2→1→0 自动放宽。
    # 放宽只增加角点、不移动已有角点（实测同一 id 位置逐位相同），但**外推出来的
    # 角点可能偏**，所以选用前先过一道关：左右图得像是同一对校正图
    # （共同角点够多 + |Δv| 中位 ≤ 容差）—— 运动模糊的帧会在这里现形。
    ladder = ((int(args.min_markers),) if args.min_markers is not None
              else (DEFAULT_MIN_MARKERS, 1, 0))
    spec = None
    attempts: List[Dict] = []
    for level in ladder:
        detector = BoardDetector(min_markers=level)   # 板参数只认 config.BOARD_JSON
        if spec is None:
            spec = detector.spec
        detector.set_camera(intr_left.matrix(), np.zeros(5, dtype=np.float64))
        level_left, level_det_left = detect_map(detector, left)
        level_right, level_det_right = detect_map(detector, right)
        ids = sorted(set(level_left) & set(level_right))
        dv = [abs(float(level_left[i][1]) - float(level_right[i][1])) for i in ids]
        attempts.append({"level": int(level), "count": len(ids),
                         "dv_median_px": float(np.median(dv)) if dv else float("inf"),
                         "left": level_left, "right": level_right,
                         "det_left": level_det_left, "det_right": level_det_right})
        if (len(ids) == spec.inner_corners
                and attempts[-1]["dv_median_px"] <= PAIR_DV_TOL_PX):
            break   # 已全检到且像一对校正图，再放宽没意义

    def _rank(item: Dict) -> Tuple:
        return (item["count"], -item["level"])   # 共同点多优先；同分挑更严格的档

    usable = [item for item in attempts if item["count"] >= PAIR_MIN_CORNERS
              and item["dv_median_px"] <= PAIR_DV_TOL_PX]
    chosen = max(usable or attempts, key=_rank)
    pair_ok = bool(usable)      # 别拿运动模糊帧的「外推角点」当深度不对
    used_min_markers = chosen["level"]
    left_map, right_map = chosen["left"], chosen["right"]
    det_left, det_right = chosen["det_left"], chosen["det_right"]
    common = sorted(set(left_map) & set(right_map))
    if not common:
        raise SystemExit(
            f"红外图没有共同角点（左 {det_left.count} 点：{det_left.reason or '—'}；"
            f"右 {det_right.count} 点：{det_right.reason or '—'}；"
            f"各档共同数 {[(item['level'], item['count']) for item in attempts]}）"
            "—— 板在视野里吗？外参/板参数对得上吗？")

    if args.corner is not None:
        if args.corner not in common:
            raise SystemExit(f"角点 id={args.corner} 不在共同检出里；可用：{common}")
        selected = int(args.corner)
    else:   # 默认选最靠近图心的角点：离边缘远，左右两边都更稳
        center = np.array([intr_left.width / 2.0, intr_left.height / 2.0])
        selected = min(common, key=lambda cid: float(np.linalg.norm(left_map[cid] - center)))

    # ------------------------------------------------------------------ 逐点核对
    rows = [measure_corner(cid, left_map, right_map, intr_left, intr_depth,
                           depth, scale_m, baseline_m, args.window)
            for cid in common]
    good = [row for row in rows if row["ok"]]
    pick = next(row for row in rows if row["id"] == selected)

    zs = np.array([row["z_stereo_m"] for row in rows if "z_stereo_m" in row])
    dz = np.array([row["dz_mm"] for row in good])
    b_imp = np.array([row["b_implied_mm"] for row in good])
    dv = np.array([abs(row["dv_px"]) for row in rows])

    # ------------------------------------------------------------------ 打印
    print("======== 双目三角化 vs 深度图（离线核对） ========")
    print(f"会话    : {session_dir}")
    print(f"样本    : {sample_dir.name}    帧: {args.frame:02d}"
          f"（color/depth/ir_left/ir_right 同一 frameset）")
    print(f"板      : {spec.describe()}（params_hash {spec.params_hash()}）")
    print(f"基线    : {args.baseline_mm:.3f} mm（名义值，--baseline-mm 可改）")
    print(f"内参    : 左红外 fx={intr_left.fx:.3f} fy={intr_left.fy:.3f} "
          f"p={intr_left.cx:.3f},{intr_left.cy:.3f}（{intr_left.width}×{intr_left.height}）")
    print(f"          深度   fx={intr_depth.fx:.3f} fy={intr_depth.fy:.3f} "
          f"p={intr_depth.cx:.3f},{intr_depth.cy:.3f}（{intr_depth.width}×{intr_depth.height}）"
          f"  尺度 {float(scale_m):.3e} m/单位")
    print(f"检出    : 左 {det_left.count} 点 · 右 {det_right.count} 点 → 共同 {len(common)} 点"
          f" · minMarkers={used_min_markers}" + (
              "（红外对比度低，已自动放宽）" if used_min_markers != DEFAULT_MIN_MARKERS
              else "") + (f" · 上采样×{upscale}" if upscale > 1 else ""))
    if len(attempts) > 1:
        detail = " · ".join(
            f"{item['level']}: {item['count']}点" + (
                f"(|Δv|{item['dv_median_px']:.2f}px)" if item["count"] else "")
            for item in attempts)
        print(f"          各档 minMarkers 共同点数: {detail}")
    if not pair_ok:
        print(f"  [警告] 这帧左右红外**对不上**：共同角点 {len(common)} 个、"
              f"|Δv| 中位 {chosen['dv_median_px']:.2f}px（容差 {PAIR_DV_TOL_PX}px）"
              " —— 多半是这帧 marker 没解出几个（反光/发虚），下面那些角点是外推的，"
              "数字不可信；换 --frame / --sample，或 --upscale 2 再试")

    print(f"\n[单点] 角点 id={selected}"
          f"{'（最靠近图心）' if args.corner is None else '（指定）'}")
    print(f"  左图 (u_l, v_l) = ({pick['u_l']:.2f}, {pick['v_l']:.2f}) px")
    print(f"  右图 (u_r, v_r) = ({pick['u_r']:.2f}, {pick['v_r']:.2f}) px"
          f"   |Δv| = {abs(pick['dv_px']):.2f} px（校正对水平性）")
    if pick["disparity_px"] is not None:
        print(f"  视差 d = {pick['disparity_px']:.3f} px")
    if "z_stereo_m" in pick:
        sens = disparity_sensitivity_mm_per_px(pick["z_stereo_m"], intr_left, baseline_m)
        print(f"  三角化 3D（左红外光心系，米）: "
              f"X={pick['x_m']:+.4f}  Y={pick['y_m']:+.4f}  Z={pick['z_stereo_m']:.4f}")
        print(f"    → 投影到深度图 ({pick['u_d']:.1f}, {pick['v_d']:.1f})"
              f" px（深度图原点=左红外光心，故≈左图像素）")
        info = pick["depth"]
        if info["ok"]:
            print(f"  深度读数（窗口 {info['window']}×{info['window']}，"
                  f"有效 {info['valid']}/{info['total']}，最近邻像素原值 "
                  f"{info['raw_point']}）:")
            print(f"    中位原值 {info['median_raw']:.0f} → **{pick['z_depth_m'] * 1000:.2f} mm**"
                  f"（原值范围 {info['raw_min']:.0f}~{info['raw_max']:.0f}）")
            print(f"  对比  : ΔZ = 深度 − 三角化 = {pick['dz_mm']:+.2f} mm"
                  f" · 三维距离差 {pick['dist3d_mm']:.2f} mm")
            print(f"          隐含基线 B = d·Z深度/fx = {pick['b_implied_mm']:.3f} mm"
                  f"（名义 {args.baseline_mm:.3f}）")
            print(f"  灵敏度: 该距离下 1px 视差 ≈ {sens:.2f} mm 深度"
                  f"（0.1px ≈ {sens / 10:.2f} mm）"
                  f"→ ΔZ 相当于 {pick['dz_mm'] / sens:.2f} px 视差")
        else:
            print(f"  深度读数: 无效 —— {info['reason']}（最近邻原值 {info['raw_point']}）")

    print(f"\n[全部共同角点] 单位 mm；ΔZ = 深度 − 三角化；B_imp = 隐含基线")
    print(f"{'id':>3} {'u_l':>8} {'v_l':>8} {'u_r':>8} {'v_r':>8} {'d(px)':>7} "
          f"{'|dv|':>6} {'Z_stereo':>9} {'Z_depth':>9} {'dZ':>7} {'B_imp':>8}  状态")
    for row in rows:
        line = (f"{row['id']:>3} {row['u_l']:>8.2f} {row['v_l']:>8.2f} "
                f"{row['u_r']:>8.2f} {row['v_r']:>8.2f} "
                f"{_fmt(row['disparity_px'], 7, 3)} {abs(row['dv_px']):>6.2f} ")
        if row["ok"]:
            line += (f"{_fmt(row['z_stereo_m'] * 1000, 9)} "
                     f"{_fmt(row['z_depth_m'] * 1000, 9)} "
                     f"{_fmt(row['dz_mm'], 7, 1)} {_fmt(row['b_implied_mm'], 8, 3)}"
                     f"  win{row['depth']['window']}")
        else:
            line += f"{'':>9} {'':>9} {'':>7} {'':>8}  {row['note']}"
        print(line)

    summary: Dict = {"corners_common": len(common), "corners_valid": len(good)}
    if len(dz):
        median_z = float(np.median(zs))
        sens = disparity_sensitivity_mm_per_px(median_z, intr_left, baseline_m)
        median_dz = float(np.median(dz))
        eq_px = median_dz / sens
        if abs(eq_px) < 0.3:
            verdict = "一致（差异可归因于角点亚像素误差与深度噪声）"
        elif abs(eq_px) < 1.0:
            verdict = "差异偏大：先看窗口/角点子像素，再怀疑基线或深度尺度"
        else:
            verdict = "明显不一致：查是不是同一帧、基线/内参是否用错、板参数是否对"
        if not pair_ok:
            verdict = (f"该帧不可信：左右红外 |Δv| 中位 {chosen['dv_median_px']:.2f}px"
                       f"（> {PAIR_DV_TOL_PX}px，角点是外推的）—— 换帧/换样本，"
                       "或 --upscale 2 再试；别拿上面的数字当深度问题")
        summary.update(
            z_stereo_median_mm=float(np.median(zs) * 1000.0) if len(zs) else 0.0,
            z_depth_median_mm=float(np.median([row["z_depth_m"] for row in good]) * 1000.0),
            pair_ok=pair_ok, min_markers=used_min_markers,
            min_markers_attempts=[
                {"min_markers": item["level"], "common": item["count"],
                 "dv_median_px": None if item["dv_median_px"] == float("inf")
                 else item["dv_median_px"]}
                for item in attempts],
            dz_median_mm=median_dz, dz_mean_mm=float(dz.mean()),
            dz_std_mm=float(dz.std()), dz_min_mm=float(dz.min()), dz_max_mm=float(dz.max()),
            b_implied_median_mm=float(np.median(b_imp)),
            b_implied_std_mm=float(b_imp.std()),
            b_ratio_median=float(np.median(b_imp) / args.baseline_mm),
            sensitivity_mm_per_px=sens, dz_equivalent_px=eq_px,
            dv_median_px=float(np.median(dv)), verdict=verdict)
        print(f"\n[汇总] 有效角点 {len(good)}/{len(common)}；角点距离中位 "
              f"{median_z * 1000:.1f} mm")
        print(f"  ΔZ      : 中位 {median_dz:+.2f} · 均值 {dz.mean():+.2f} · "
              f"标准差 {dz.std():.2f} · 范围 [{dz.min():+.2f}, {dz.max():+.2f}] mm")
        print(f"  隐含基线: 中位 {np.median(b_imp):.3f} ± {b_imp.std():.3f} mm"
              f"（名义 {args.baseline_mm:.3f}，比值 {np.median(b_imp) / args.baseline_mm:.4f}）")
        print(f"  折算    : 中位 ΔZ ≈ {eq_px:+.2f} px 视差当量"
              f"（灵敏度 {sens:.2f} mm/px）")
        print(f"  水平性  : |Δv| 中位 {np.median(dv):.2f} px（校正对应≈0）")
        print(f"[判读] {verdict}")

    # ------------------------------------------------------------------ 产物
    if not args.no_save:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        out_dir = Path(args.out) if args.out else (
            config.PREVIEW_DIR / f"coordtest_{session_dir.name}_{sample_dir.name}_"
                                 f"f{args.frame:02d}_{stamp}")
        out_dir.mkdir(parents=True, exist_ok=True)

        right_visible = {cid: right_map[cid] for cid in common}
        cv2.imwrite(str(out_dir / "left_annotated.png"),
                    annotate_ir(left, {cid: left_map[cid] for cid in common}, selected,
                                "LEFT IR"))
        cv2.imwrite(str(out_dir / "right_annotated.png"),
                    annotate_ir(right, right_visible, selected, "RIGHT IR",
                                color=(255, 0, 0),
                                line_y=float(left_map[selected][1])))
        depth_corners = {cid: np.array(intr_depth.project(row_point))
                         for cid, row_point in
                         ((row["id"], (row["x_m"], row["y_m"], row["z_stereo_m"]))
                          for row in rows if "z_stereo_m" in row)}
        if pick["ok"]:
            depth_lines = [
                f"id={selected}  depth={pick['z_depth_m'] * 1000:.2f} mm",
                f"stereo={pick['z_stereo_m'] * 1000:.2f} mm  diff={pick['dz_mm']:+.2f} mm",
                f"B_imp={pick['b_implied_mm']:.3f} mm  win={pick['depth']['window']}px",
            ]
        else:
            depth_lines = [f"id={selected}  depth=INVALID", pick["note"][:60]]
        cv2.imwrite(str(out_dir / "depth_annotated.png"),
                    annotate_depth(depth, float(scale_m), depth_corners, selected, depth_lines))
        if "z_stereo_m" in pick:
            crop = depth_crop(depth, float(scale_m), pick["u_d"], pick["v_d"],
                              window=pick["depth"]["window"] if pick["ok"] else args.window)
            cv2.imwrite(str(out_dir / "depth_crop.png"), crop)

        record = {
            "session": str(session_dir), "sample": sample_dir.name, "frame": args.frame,
            "board": spec.to_dict(), "baseline_mm": args.baseline_mm,
            "depth_scale_m": float(scale_m),
            "min_markers": used_min_markers, "pair_ok": pair_ok,
            "upscale": upscale,
            "intrinsics": {"ir_left": intr_left.to_dict(),
                           "ir_right": intr_right.to_dict(),
                           "depth": intr_depth.to_dict()},
            "selected_corner": pick, "corners": rows, "summary": summary,
        }
        (out_dir / "readout.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n产物目录: {out_dir}")
        print("  left/right_annotated.png · depth_annotated.png · depth_crop.png · readout.json")
    return 0


# ====================================================================== 自检
def selftest() -> int:
    """合成数据自检：三角化往返、内参缩放、深度取样、灵敏度公式（不碰任何真实数据）。"""
    print("== coordinateTest 自检（合成数据，不需要相机/图/机器人）==")
    failures: List[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"：{detail}" if detail else ""))
        if not ok:
            failures.append(name)

    intr = Intrinsics(648.77587890625, 648.77587890625, 641.8702392578125,
                      359.3544616699219, 1280, 720)
    baseline_m = 0.018015

    # 1) 投影 → 三角化 往返
    worst = 0.0
    for point in ((0.013, -0.007, 0.386), (-0.05, 0.04, 0.25), (0.0, 0.0, 0.9)):
        u_l, v_l = intr.project(point)
        u_r = intr.fx * (point[0] - baseline_m) / point[2] + intr.cx   # 右相机在 +X 方向
        v_r = intr.fy * point[1] / point[2] + intr.cy
        recovered, disparity = triangulate_rectified(u_l, v_l, u_r, v_r, intr, baseline_m)
        worst = max(worst, float(np.linalg.norm(recovered - np.asarray(point))))
    check("三角化往返（3 个点，误差 < 1e-9 m）", worst < 1e-9, f"最大误差 {worst:.2e} m")

    # 2) d <= 0 必须判无效
    point_or_none, _ = triangulate_rectified(600.0, 300.0, 600.0, 300.0, intr, baseline_m)
    check("视差 <= 0 → 拒绝", point_or_none is None)

    # 3) 灵敏度公式：0.386m 处应为 ≈12.75 mm/px
    sens = disparity_sensitivity_mm_per_px(0.386, intr, baseline_m)
    check("灵敏度 Z²/(fx·B) ≈ 12.75 mm/px", abs(sens - 12.75) < 0.05, f"{sens:.3f}")

    # 4) 内参按图片尺寸缩放（半分辨率 → 全部减半）
    meta = {"camera": {"streams": {"ir_left": {
        "fx": 648.77587890625, "fy": 648.77587890625,
        "ppx": 641.8702392578125, "ppy": 359.3544616699219,
        "model": "distortion.brown_conrady", "coeffs": [0.0] * 5,
        "w": 1280, "h": 720}}}}
    half = Intrinsics.from_meta(meta, "ir_left", (360, 640))
    check("内参按尺寸缩放（640×360）",
          abs(half.fx - 324.387939453125) < 1e-9 and abs(half.cx - 320.93511962890625) < 1e-9)

    # 5) 深度取样：中心挖洞时用窗口中位；全洞/越界要报无效
    depth = np.full((20, 20), 4000, dtype=np.uint16)
    depth[10, 10] = 0
    info = sample_depth(depth, 1e-4, 10.0, 10.0, window=5)
    check("深度窗口取中位（中心是洞也稳）",
          info["ok"] and abs(info["depth_m"] - 0.4) < 1e-12
          and info["valid"] == 24 and info["window"] == 5,
          f"depth={info['depth_m']} m · 有效 {info['valid']}/{info['total']}")

    info_hole = sample_depth(np.zeros((20, 20), dtype=np.uint16), 1e-4, 10.0, 10.0)
    check("全空洞 → 无效", not info_hole["ok"], info_hole["reason"])

    info_out = sample_depth(depth, 1e-4, -3.0, 5.0)
    check("越界 → 无效", not info_out["ok"], info_out["reason"])

    info_neigh = sample_depth(depth, 1e-4, 0.0, 0.0, window=5)
    check("贴边窗口不越界", info_neigh["ok"] and info_neigh["depth_m"] == 0.4)

    if failures:
        print("\nFAIL：")
        for item in failures:
            print(f"  - {item}")
        return 1
    print("\nPASS：三角化 / 内参缩放 / 深度取样 / 灵敏度 全部 OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
