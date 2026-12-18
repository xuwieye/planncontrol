# -*- coding: utf-8 -*-
"""⑤ 基准点云配准与法兰轨迹转换（Qt-free，可离线自检）。

坐标约定::

    source/base cloud   ④页 Base 拼接云，或按 F_i·X 变换到 Base 的单帧
    reference           数采 Mesh 或点云，处于数采/基准坐标系
    T_base_from_reference
                        本模块的主结果；``p_base = T @ p_reference``
    T_reference_from_base_manual
                        手动粗对齐配置；``p_reference = T @ p_base``，方向与主结果相反

手动粗对齐或 FPFH + RANSAC/FGR 提供初值。Mesh 由现场点云驱动可见区 Point-to-Mesh
优化，点云模板沿用多尺度 point-to-plane ICP。
``trajectory.poly`` 的空行表示分段；每行前三列是米制 XYZ。轨迹姿态由折线切线和基准
点云局部 PCA 法向组成，之后按 ``T_base_from_reference`` 进入基座系，并用
``T_base_flange = T_base_tool · inv(T_flange_tool)`` 换算为零工具系法兰位姿。

本模块只**计算/导出**轨迹，不连接、不驱动机械臂；碰撞、可达性和关节限位必须在后续
执行层单独检查。
"""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import config
from utils import transforms


class ReferenceRegistrationError(RuntimeError):
    """⑤页可直接显示的输入、配准或轨迹错误。"""


class UnresolvedTCPReferenceError(ReferenceRegistrationError):
    def __init__(self, message, *, declared_path, expected_sha256):
        super().__init__(message)
        self.declared_path = declared_path
        self.expected_sha256 = expected_sha256


ProgressHook = Callable[[int, str], None]
LogHook = Callable[[str, str], None]
POSE_ORIENTATION_MODES = ("original_tcp_z", "edited_tcp")


def _progress(hook: Optional[ProgressHook], percent: int, text: str) -> None:
    if hook is not None:
        hook(int(percent), str(text))


def _log(hook: Optional[LogHook], level: str, text: str) -> None:
    if hook is not None:
        hook(str(level), str(text))


def require_open3d():
    """延迟导入 Open3D，缺失时给出可执行的错误说明。"""
    try:
        import open3d as o3d
        from open3d.pipelines import registration as reg
    except Exception as exc:  # noqa: BLE001 - 环境错误转成界面消息
        raise ReferenceRegistrationError(
            f"点云配准需要 Open3D：{exc}；请在当前环境执行 python -m pip install open3d") from exc
    return o3d, reg


@dataclass
class RegistrationSettings:
    """基准云 → 基座系的全局+精配准参数。"""

    voxel_m: float = float(config.REFERENCE_REG_VOXEL_M)
    normal_radius_m: float = float(config.REFERENCE_REG_NORMAL_RADIUS_M)
    feature_radius_m: float = float(config.REFERENCE_REG_FEATURE_RADIUS_M)
    global_distance_m: float = float(config.REFERENCE_REG_GLOBAL_DISTANCE_M)
    icp_scales_m: Tuple[float, ...] = tuple(config.REFERENCE_REG_ICP_SCALES_M)
    max_iter: int = int(config.REFERENCE_REG_MAX_ITER)
    ransac_iter: int = int(config.REFERENCE_REG_RANSAC_ITER)
    ransac_confidence: float = float(config.REFERENCE_REG_RANSAC_CONFIDENCE)
    min_points: int = int(config.REFERENCE_REG_MIN_POINTS)
    source_unit: str = "auto"
    reference_unit: str = "auto"
    use_global: bool = True
    reference_sampling: str = "auto"
    reference_voxel_m: float = 0.004
    icp_voxels_m: Tuple[float, ...] = tuple(config.REFERENCE_REG_ICP_VOXELS_M)
    icp_normal_radii_m: Tuple[float, ...] = tuple(config.REFERENCE_REG_ICP_NORMAL_RADII_M)
    icp_iterations: Tuple[int, ...] = ()

    @classmethod
    def from_params(cls, params: Optional[Dict] = None) -> "RegistrationSettings":
        data = cls()
        params = dict(params or {})
        for key in ("voxel_m", "normal_radius_m", "feature_radius_m", "global_distance_m"):
            if params.get(key) is not None:
                setattr(data, key, max(1e-5, float(params[key])))
        if params.get("voxel_mm") is not None:
            data.voxel_m = max(1e-5, float(params["voxel_mm"]) / 1000.0)
        if params.get("normal_radius_mm") is not None:
            data.normal_radius_m = max(1e-5, float(params["normal_radius_mm"]) / 1000.0)
        if params.get("feature_radius_mm") is not None:
            data.feature_radius_m = max(1e-5, float(params["feature_radius_mm"]) / 1000.0)
        if params.get("global_distance_mm") is not None:
            data.global_distance_m = max(1e-5, float(params["global_distance_mm"]) / 1000.0)
        if params.get("icp_scales_mm"):
            values = [max(1e-5, float(value) / 1000.0)
                      for value in params["icp_scales_mm"]]
            if values:
                data.icp_scales_m = tuple(values)
        for key, attr in (("icp_voxels_mm", "icp_voxels_m"),
                          ("icp_normal_radii_mm", "icp_normal_radii_m")):
            if params.get(key):
                setattr(data, attr, tuple(float(value) / 1000.0 for value in params[key]))
        if params.get("icp_iterations"):
            data.icp_iterations = tuple(int(value) for value in params["icp_iterations"])
        if params.get("max_iter") is not None:
            data.max_iter = max(1, int(params["max_iter"]))
        if params.get("ransac_iter") is not None:
            data.ransac_iter = max(1000, int(params["ransac_iter"]))
        if params.get("source_unit"):
            data.source_unit = str(params["source_unit"])
        if params.get("reference_unit"):
            data.reference_unit = str(params["reference_unit"])
        if params.get("use_global") is not None:
            data.use_global = bool(params["use_global"])
        data.reference_sampling = params.get("reference_sampling", data.reference_sampling)
        if data.reference_sampling not in ("auto", "manual", "vertices"):
            raise ReferenceRegistrationError("未知的基准采样方式")
        if params.get("reference_voxel_mm") is not None:
            mm = float(params["reference_voxel_mm"])
            if not math.isfinite(mm) or not 0.5 <= mm <= 50:
                raise ReferenceRegistrationError("基准降采样体素须在 0.5–50 mm 内")
            data.reference_voxel_m = mm / 1000
        return data

    def fine_stages(self) -> Tuple["ICPStage", ...]:
        if not self.icp_voxels_m or not self.icp_normal_radii_m:
            raise ReferenceRegistrationError("请设置精配准的体素和法向半径")
        stages = []
        for i, distance in enumerate(self.icp_scales_m):
            voxel = self.icp_voxels_m[min(i, len(self.icp_voxels_m) - 1)]
            normal = self.icp_normal_radii_m[min(i, len(self.icp_normal_radii_m) - 1)]
            iterations = self.icp_iterations[min(i, len(self.icp_iterations) - 1)] if self.icp_iterations else self.max_iter
            if not all(math.isfinite(v) and v > 0 for v in (voxel, normal, distance)) or iterations < 1:
                raise ReferenceRegistrationError("每级精配准的体素、法向半径、对应距离和迭代上限须大于零")
            stages.append(ICPStage(float(voxel), float(normal), float(distance), int(iterations)))
        if not stages:
            raise ReferenceRegistrationError("至少需要一级精配准参数")
        return tuple(stages)

    def describe(self) -> str:
        stages = " / ".join(f"{stage.voxel_m*1000:g}/{stage.normal_radius_m*1000:g}/"
                            f"{stage.distance_m*1000:g} × {stage.max_iter}" for stage in self.fine_stages())
        sampling = {"auto": "自动基准采样", "manual": f"基准体素 {self.reference_voxel_m * 1000:g}mm",
                    "vertices": "原始基准顶点"}[self.reference_sampling]
        return (f"全局体素 {self.voxel_m * 1000:g}mm · FPFH {self.feature_radius_m * 1000:g}mm · "
                f"RANSAC {self.global_distance_m * 1000:g}mm/{self.ransac_iter:,} 次 · "
                f"ICP（体素/法向/对应 mm）{stages} · {sampling}")


@dataclass(frozen=True)
class ICPStage:
    voxel_m: float
    normal_radius_m: float
    distance_m: float
    max_iter: int


@dataclass
class TrajectorySettings:
    """基准折线 → 法兰位姿的参数。"""

    resample_m: float = float(config.REFERENCE_TRAJECTORY_RESAMPLE_M)
    normal_k: int = int(config.REFERENCE_TRAJECTORY_NORMAL_K)
    standoff_m: float = float(config.REFERENCE_TRAJECTORY_STANDOFF_M)
    orientation_mode: str = str(config.REFERENCE_TRAJECTORY_ORIENTATION_MODE)
    reverse_normal: bool = False
    tcp_pose: Tuple[float, float, float, float, float, float] = tuple(
        config.REFERENCE_TRAJECTORY_TCP_POSE)
    base_position_enabled: bool = False
    base_position_xyyaw: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    @classmethod
    def from_params(cls, params: Optional[Dict] = None) -> "TrajectorySettings":
        data = cls()
        params = dict(params or {})
        if params.get("resample_mm") is not None:
            data.resample_m = max(0.0, float(params["resample_mm"]) / 1000.0)
        if params.get("normal_k") is not None:
            data.normal_k = max(6, int(params["normal_k"]))
        if params.get("standoff_mm") is not None:
            data.standoff_m = float(params["standoff_mm"]) / 1000.0
        mode = str(params.get("orientation_mode", data.orientation_mode)).strip().lower()
        aliases = {
            "fixed": "base_negative_z",
            "fixed_base_negative_z": "base_negative_z",
            "normal": "surface_normal",
        }
        data.orientation_mode = aliases.get(mode, mode)
        if data.orientation_mode not in ("base_negative_z", "surface_normal", *POSE_ORIENTATION_MODES):
            raise ReferenceRegistrationError(
                f"未知轨迹姿态模式：{data.orientation_mode}；"
                "只支持 base_negative_z / surface_normal / original_tcp_z / edited_tcp")
        data.reverse_normal = bool(params.get("reverse_normal", data.reverse_normal))
        raw = params.get("tcp_pose")
        if raw is not None:
            values = _finite_pose(raw, 6, "TCP（XYZ mm / RXYZ °）")
            # 界面传 mm/deg，内核统一米/弧度。
            data.tcp_pose = tuple([value / 1000.0 for value in values[:3]]
                                  + [math.radians(value) for value in values[3:]])
        data.base_position_enabled = bool(params.get("base_position_enabled", False))
        if params.get("base_position_xyyaw_mm_deg") is not None:
            values = _finite_pose(params["base_position_xyyaw_mm_deg"], 3,
                                  "当前 Base 位移（XY mm / yaw °）")
            data.base_position_xyyaw = (values[0] / 1000.0, values[1] / 1000.0,
                                       math.radians(values[2]))
        return data


def _finite_pose(raw, count: int, label: str) -> List[float]:
    try:
        values = [float(value) for value in raw]
    except (ValueError, TypeError) as exc:
        raise ReferenceRegistrationError(f"{label} 必须是 {count} 个有限数字") from exc
    if len(values) != count or not all(math.isfinite(value) for value in values):
        raise ReferenceRegistrationError(f"{label} 必须是 {count} 个有限数字")
    return values


def _save_compensation_json(path, payload: Dict) -> Path:
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return path


def save_tool_tcp(path, pose_mm_deg: Sequence[float]) -> Dict:
    values = _finite_pose(pose_mm_deg, 6, "TCP（XYZ mm / RXYZ °）")
    payload = {"schema_version": 1, "kind": "tool_tcp",
               "convention": "T_flange_from_tool: tool point -> zero-tool flange",
               "units": {"translation": "mm", "rotation": "deg", "matrix_translation": "m"},
               "tcp_pose_mm_deg": values,
               "T_flange_from_tool": pose_mm_deg_to_matrix(values).tolist()}
    return load_tool_tcp(_save_compensation_json(path, payload))


def load_tool_tcp(path) -> Dict:
    path = Path(path).expanduser().resolve()
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("schema_version") != 1 or data.get("kind") != "tool_tcp":
        raise ReferenceRegistrationError("不是受支持的工具 TCP 配置")
    if data.get("units", {}).get("translation") != "mm" or data.get("units", {}).get("rotation") != "deg":
        raise ReferenceRegistrationError("工具 TCP 配置单位必须为 mm / deg")
    values = _finite_pose(data.get("tcp_pose_mm_deg"), 6, "TCP 配置")
    matrix = pose_mm_deg_to_matrix(values)
    if "T_flange_from_tool" in data and not np.allclose(
            validate_rigid_matrix(data["T_flange_from_tool"]), matrix, atol=1e-8):
        raise ReferenceRegistrationError("TCP 配置中的位姿和矩阵不一致")
    return {"path": str(path), "pose_mm_deg": values, "matrix": matrix}


def save_base_position(path, enabled: bool, xyyaw_mm_deg: Sequence[float], *, source_path: str = "") -> Dict:
    values = _finite_pose(xyyaw_mm_deg, 3, "当前 Base 位移（XY mm / yaw °）")
    matrix = pose_mm_deg_to_matrix([values[0], values[1], 0, 0, 0, values[2]])
    payload = {"schema_version": 1, "kind": "base_position_compensation", "enabled": bool(enabled),
               "convention": "T_capture_base_from_current_base: current Base pose in capture Base",
               "units": {"translation": "mm", "rotation": "deg", "matrix_translation": "m"},
               "xyyaw_mm_deg": values, "T_capture_base_from_current_base": matrix.tolist(),
               "source_cloud": str(source_path or "")}
    return load_base_position(_save_compensation_json(path, payload))


def load_base_position(path) -> Dict:
    path = Path(path).expanduser().resolve()
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("schema_version") != 1 or data.get("kind") != "base_position_compensation":
        raise ReferenceRegistrationError("不是受支持的底盘/Base 位移配置")
    if data.get("units", {}).get("translation") != "mm" or data.get("units", {}).get("rotation") != "deg":
        raise ReferenceRegistrationError("底盘/Base 位移配置单位必须为 mm / deg")
    if not isinstance(data.get("enabled"), bool):
        raise ReferenceRegistrationError("底盘/Base 位移 enabled 必须为布尔值")
    values = _finite_pose(data.get("xyyaw_mm_deg"), 3, "底盘/Base 位移配置")
    matrix = pose_mm_deg_to_matrix([values[0], values[1], 0, 0, 0, values[2]])
    if "T_capture_base_from_current_base" in data and not np.allclose(
            validate_rigid_matrix(data["T_capture_base_from_current_base"]), matrix, atol=1e-8):
        raise ReferenceRegistrationError("底盘/Base 位移配置中的位姿和矩阵不一致")
    return {"path": str(path), "enabled": data["enabled"], "xyyaw_mm_deg": values,
            "matrix": matrix, "source_cloud": str(data.get("source_cloud") or "")}


def base_position_matrices(settings: TrajectorySettings, capture_base_from_reference) -> Dict:
    capture_from_current = np.eye(4)
    if settings.base_position_enabled:
        dx, dy, yaw = _finite_pose(settings.base_position_xyyaw, 3, "Base 位移（m / rad）")
        capture_from_current = transforms.pose_to_matrix([dx, dy, 0, 0, 0, yaw])
    current_from_capture = transforms.invert(capture_from_current)
    original = validate_rigid_matrix(capture_base_from_reference, "T_capture_base_from_reference")
    return {"enabled": settings.base_position_enabled,
            "T_capture_base_from_current_base": capture_from_current,
            "T_current_base_from_capture_base": current_from_capture,
            "T_capture_base_from_reference": original,
            "T_current_base_from_reference": current_from_capture @ original}


def _unit_scale(points: np.ndarray, unit: str) -> Tuple[float, str]:
    unit = str(unit or "auto").lower()
    if unit in ("mm", "millimeter", "millimetre"):
        return 0.001, "mm"
    if unit in ("m", "meter", "metre"):
        return 1.0, "m"
    span = np.ptp(points, axis=0) if points.size else np.zeros(3)
    # 机器人/卫浴场景物体通常 <10m；包围盒几十到几千则大概率是毫米文件。
    if float(np.linalg.norm(span)) > 20.0:
        return 0.001, "mm(auto)"
    return 1.0, "m(auto)"


def _clean_points(points, colors=None, *, unit: str = "auto") -> Dict:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    finite = np.all(np.isfinite(points), axis=1)
    points = points[finite]
    rgb = None
    if colors is not None:
        colors = np.asarray(colors).reshape(-1, 3)
        if colors.shape[0] == finite.shape[0]:
            colors = colors[finite]
            if np.issubdtype(colors.dtype, np.floating) and colors.size \
                    and float(np.nanmax(colors)) <= 1.0:
                colors = colors * 255.0
            rgb = np.clip(colors, 0, 255).astype(np.uint8)
    if points.shape[0] < 3:
        raise ReferenceRegistrationError("点云有效点少于 3 个")
    scale, detected = _unit_scale(points, unit)
    points = points * scale
    return {"xyz": points, "rgb": rgb, "unit": detected, "scale": scale}


def _ply_has_faces(path: Path) -> bool:
    with path.open("rb") as stream:
        for line in iter(lambda: stream.readline(65536), b""):
            fields = line.split()
            if fields == [b"end_header"]:
                break
            if len(fields) == 3 and fields[:2] == [b"element", b"face"]:
                return int(fields[2]) > 0
            if stream.tell() > 1024 * 1024:
                break
    return False


def load_cloud(path, *, unit: str = "auto", load_mesh: bool = False) -> Dict:
    """Return metric XYZ and optional RGB, with triangles for reference meshes."""
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise ReferenceRegistrationError(f"点云文件不存在：{path}")
    suffix = path.suffix.lower()
    colors = None
    if suffix in (".obj", ".stl", ".off") or (load_mesh and suffix == ".ply" and _ply_has_faces(path)):
        o3d, _reg = require_open3d()
        mesh = o3d.io.read_triangle_mesh(str(path))
        points = np.asarray(mesh.vertices)
        triangles = np.asarray(mesh.triangles)
        if not len(triangles) or not np.isfinite(points).all():
            raise ReferenceRegistrationError(f"Mesh 没有可用的三角面或顶点含非有限值：{path}")
        if triangles.min() < 0 or triangles.max() >= len(points):
            raise ReferenceRegistrationError(f"Mesh 三角面引用了无效顶点：{path}")
        result = _clean_points(points, np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None,
                               unit=unit)
        result.update(path=str(path), name=path.name)
        if load_mesh:
            result["triangles"] = triangles.copy()
        return result
    if suffix == ".npz":
        try:
            with np.load(path, allow_pickle=False) as data:
                key = "xyz" if "xyz" in data.files else "points" if "points" in data.files else ""
                if not key:
                    raise ReferenceRegistrationError(f"NPZ 没有 xyz/points 数组：{path}")
                points = np.asarray(data[key])
                if "rgb" in data.files:
                    colors = np.asarray(data["rgb"])
        except ReferenceRegistrationError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ReferenceRegistrationError(f"NPZ 读取失败：{path}：{exc}") from exc
    elif suffix in (".xyz", ".txt", ".csv"):
        try:
            delimiter = "," if suffix == ".csv" else None
            values = np.loadtxt(path, dtype=np.float64, comments="#", delimiter=delimiter)
        except Exception as exc:  # noqa: BLE001
            raise ReferenceRegistrationError(f"文本点云读取失败：{path}：{exc}") from exc
        values = np.atleast_2d(values)
        if values.shape[1] < 3:
            raise ReferenceRegistrationError(f"点云至少要有 XYZ 三列：{path}")
        points = values[:, :3]
        if values.shape[1] >= 6:
            candidate = values[:, 3:6]
            if np.all(np.isfinite(candidate)) and float(np.nanmin(candidate)) >= 0 \
                    and float(np.nanmax(candidate)) <= 255:
                colors = candidate
    elif suffix in (".ply", ".pcd"):
        o3d, _reg = require_open3d()
        cloud = o3d.io.read_point_cloud(str(path))
        points = np.asarray(cloud.points)
        colors = np.asarray(cloud.colors) if cloud.has_colors() else None
    else:
        raise ReferenceRegistrationError(
            f"不支持的格式 {suffix or '（无扩展名）'}；支持 npz/xyz/txt/csv/ply/pcd/obj/stl/off")
    result = _clean_points(points, colors, unit=unit)
    result.update({"path": str(path), "name": path.name})
    return result


def load_poly(path, *, unit: str = "auto") -> Dict:
    """读取空行分段的 ``.poly``，每个非空行取前三个数字。"""
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise ReferenceRegistrationError(f"轨迹文件不存在：{path}")
    segments: List[np.ndarray] = []
    current: List[List[float]] = []
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except UnicodeDecodeError:
        lines = path.read_text(encoding="gb18030").splitlines()
    for number, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line:
            if current:
                segments.append(np.asarray(current, dtype=np.float64))
                current = []
            continue
        if line.startswith(("#", ";", "//")):
            continue
        pieces = line.replace(",", " ").split()
        if len(pieces) < 3:
            raise ReferenceRegistrationError(f"轨迹第 {number} 行不足 3 列：{raw}")
        try:
            current.append([float(pieces[0]), float(pieces[1]), float(pieces[2])])
        except ValueError as exc:
            raise ReferenceRegistrationError(f"轨迹第 {number} 行不是数字：{raw}") from exc
    if current:
        segments.append(np.asarray(current, dtype=np.float64))
    if not segments:
        raise ReferenceRegistrationError(f"轨迹里没有有效点：{path}")
    stacked = np.concatenate(segments, axis=0)
    scale, detected = _unit_scale(stacked, unit)
    segments = [segment * scale for segment in segments]
    return {"path": str(path), "segments": segments, "unit": detected,
            "scale": scale, "points": int(sum(len(item) for item in segments))}


def discover_latest_merged(root=None) -> Optional[Path]:
    """找④页最近写出的 ``stitched/merged.npz``。"""
    root = Path(root or config.STITCH_ROOT)
    found = list(root.glob("scan_*/stitched/merged.npz")) if root.exists() else []
    return max(found, key=lambda item: item.stat().st_mtime) if found else None


def load_reference_poly(path, reference_path, *, unit='auto'):
    """A POLY belongs to its own reference cloud, never to a directory name."""
    from trajectory_editor.poly_binding import read_binding, same_reference, require_reference_tcp
    binding = read_binding(path)
    if binding is not None:
        require_reference_tcp(binding)
        if not same_reference(binding, reference_path):
            raise ReferenceRegistrationError(
                '轨迹与当前⑤参考云坐标不同。轨迹配套云：' + binding['reference_cloud'] +
                '；当前参考云：' + str(reference_path) + '。请在⑥导入以切换配套云，再重新配准；不能把它当toilet1.xyz坐标。')
    result = load_poly(path, unit=binding['position_unit'] if binding else unit)
    if binding is not None:
        result['reference_binding'] = binding
        from trajectory_editor.poly_binding import load_bound_pose_project
        pose_project = load_bound_pose_project(path, binding)
        if pose_project is not None:
            project, doc = pose_project
            segments = [s for s in doc.segments if len(s.xyz)]
            if len(segments) != len(result['segments']) or any(
                    s.xyz.shape != xyz.shape or not np.allclose(s.xyz, xyz, atol=1e-12, rtol=1e-11)
                    for s, xyz in zip(segments, result['segments'])):
                raise ReferenceRegistrationError('POLY与配套TCP姿态的分段/点位不一致；请从同一工程重新导出')
            result.update(_tcp_segment_fields(project, doc, segments))
    return result


def _read_reference_tcp_project(path):
    from trajectory_editor.core import Document

    payload = json.loads(path.read_text(encoding='utf-8-sig'))
    doc = Document.from_payload(payload)
    frame = doc.frame.strip()
    if doc.pose_role != 'tool_tcp' or frame.casefold() in {'base', 'baselink', 'base_link', 'robot_base',
            'current_base', 'capture_base', 'current_robot_base', 'capture_robot_base',
            'world', 'map', 'flange', 'zero_tool_flange', 'camera', 'rgb_optical', 'depth_optical'}:
        raise ReferenceRegistrationError('只接受参考云坐标下的刷头TCP工程；Base/法兰等其他坐标不能套用参考云配准')
    expected = payload.get('reference_cloud_sha256')
    if expected is not None and (not isinstance(expected, str) or len(expected) != 64
            or any(c not in '0123456789abcdef' for c in expected)):
        raise ReferenceRegistrationError('TCP工程的参考云校验值无效')
    segments = [s for s in doc.segments if len(s.xyz)]
    if not segments:
        raise ReferenceRegistrationError('TCP工程中没有轨迹点')
    return payload, doc, frame, expected, segments


def _tcp_reference_path(project, cloud_path):
    from pathlib import PureWindowsPath

    if not cloud_path:
        return None
    declared = Path(cloud_path).expanduser()
    if not declared.is_absolute():
        windows = PureWindowsPath(cloud_path)
        if windows.drive or windows.root:
            return None
        declared = project.parent / cloud_path.replace('\\', '/')
    return declared.resolve() if declared.is_file() else None


def _tcp_segment_fields(path, doc, segments):
    return {'quaternions': [s.quat for s in segments], 'pose_path': str(path),
            'segment_names': [s.name for s in segments],
            'coverage_radii_m': [s.radius_m for s in segments],
            'default_coverage_radius_m': doc.default_radius_m}


def _reference_tcp_result(path, doc, frame, expected, segments, cloud):
    return {'path': str(path), 'segments': [s.xyz for s in segments], 'coordinate_frame': frame,
            'unit': 'm', 'scale': 1., 'points': sum(len(s.xyz) for s in segments),
            'reference_cloud': str(cloud) if cloud is not None else '',
            'reference_cloud_sha256': expected, 'reference_unit': doc.cloud_unit,
            **_tcp_segment_fields(path, doc, segments)}


def load_reference_tcp_project(path, reference_path=None, *, fallback_reference=None):
    """Load the editor's pose-bearing reference/PLY TCP JSON without rescaling it."""
    from trajectory_editor.poly_binding import digest

    path = Path(path).expanduser().resolve()
    _, doc, frame, expected, segments = _read_reference_tcp_project(path)
    cloud = _tcp_reference_path(path, doc.cloud_path)
    selected = Path(reference_path).expanduser().resolve() if reference_path else None
    if expected is not None and cloud is None:
        candidate = selected or (Path(fallback_reference).expanduser().resolve() if fallback_reference else None)
        if candidate is not None and candidate.is_file() and digest(candidate) == expected:
            cloud = candidate
    if (selected is not None and cloud is not None and selected != cloud and
            expected is not None and selected.is_file() and digest(selected) == expected):
        cloud = selected
    if doc.cloud_path and cloud is None:
        raise UnresolvedTCPReferenceError(f'TCP工程配套参考云路径在本机不可用：{doc.cloud_path}。'
            '请选择原工程对应的同一份参考云并另存重绑后的工程。',
            declared_path=doc.cloud_path, expected_sha256=expected)
    if expected is not None and (cloud is None or digest(cloud) != expected):
        raise UnresolvedTCPReferenceError('TCP工程与配套参考云内容不一致',
            declared_path=doc.cloud_path, expected_sha256=expected)
    if frame != 'reference' and cloud is None:
        raise UnresolvedTCPReferenceError(f'坐标标签 {frame} 的TCP工程缺少可核对的配套参考云',
            declared_path=doc.cloud_path, expected_sha256=expected)
    if selected is not None and cloud is not None and selected != cloud:
        raise ReferenceRegistrationError('TCP工程与当前⑤参考云不同；请一起载入工程的配套参考云')
    return _reference_tcp_result(path, doc, frame, expected, segments, cloud)


def relink_reference_tcp_project(project_path, cloud_path, output_path, *, confirm_unhashed=False):
    """Bind an explicitly chosen reference and publish a new TCP project copy."""
    from trajectory_editor.poly_binding import digest

    project = Path(project_path).expanduser().resolve()
    cloud = Path(cloud_path).expanduser().resolve()
    output = Path(output_path).expanduser()
    output = output.parent.resolve() / output.name
    if output.resolve() == project or output.exists() or output.is_symlink():
        raise ReferenceRegistrationError('请使用新的工程文件名；不能覆盖原工程或其他文件')
    if output.suffix.lower() != '.json':
        raise ReferenceRegistrationError('重绑后的TCP工程须保存为JSON')
    payload, doc, frame, expected, segments = _read_reference_tcp_project(project)
    if not cloud.is_file() or cloud.suffix.lower() not in ('.npz','.xyz','.txt','.csv','.ply','.pcd'):
        raise ReferenceRegistrationError(f'请选择可读取的配套参考点云：{cloud}')
    if expected is None and confirm_unhashed is not True:
        raise ReferenceRegistrationError('旧工程没有参考云校验值，须明确确认选择的是同一坐标系的原配套点云')
    fingerprint = digest(cloud)
    if expected is not None and fingerprint != expected:
        raise ReferenceRegistrationError('所选参考云与原工程的SHA-256不一致')
    try:
        payload['cloud_path'] = Path(os.path.relpath(cloud, output.parent)).as_posix()
    except ValueError:  # Different Windows drives cannot share a relative path.
        payload['cloud_path'] = str(cloud)
    payload['reference_cloud_sha256'] = fingerprint

    # Link the fully written copy into place without replacing a file created
    # after the destination was selected.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=output.parent,
                                         prefix=output.name+'.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, output)
    except FileExistsError as error:
        raise ReferenceRegistrationError('请使用新的工程文件名；不能覆盖其他文件') from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return _reference_tcp_result(output, doc, frame, fingerprint, segments, cloud)


def load_reference_trajectory(path, reference_path, *, unit='auto'):
    if Path(path).suffix.lower() == '.json':
        return load_reference_tcp_project(path, reference_path)
    return load_reference_poly(path, reference_path, unit=unit)


def require_base_source(source):
    """Reject known optical-frame samples before assigning any Base semantics.

    External clouds still follow the page's explicit Base input contract. Only
    metadata tied to this exact file (or its own PLY header) supplies evidence.
    """
    path = Path(source['path']) if source.get('path') else None
    frame = str(source.get('frame', '')).lower()
    if frame == 'capture_robot_base' and source.get('single_view_transform') is not None:
        validate_rigid_matrix(source['single_view_transform'], '单帧 Base←RGB')
        return source
    if path is not None:
        scan = path.parent / 'scan.json'
        if scan.is_file():
            try:
                record = json.loads(scan.read_text(encoding='utf-8-sig'))
                cloud = record.get('cloud') or {}
                optimized = record.get('lingbot') or {}
                names = [cloud.get(k) for k in ('file', 'ply_file')]
                names += [optimized.get(k) for k in ('cloud_file', 'ply_file')]
                if path.name in names:
                    frame = str(cloud.get('frame', record.get('frame', frame))).lower()
            except (OSError, ValueError, TypeError) as exc:
                raise ReferenceRegistrationError('源云scan.json无法核对：' + str(exc)) from exc
        if path.suffix.lower() == '.ply' and path.is_file():
            with path.open('rb') as handle:
                header = handle.read(8192).split(b'end_header', 1)[0].decode('ascii', 'ignore').lower()
            if 'rgb_optical' in header:
                frame = 'rgb_optical'
    if frame in ('rgb_optical', 'depth_optical', 'camera', 'camera_optical', 'color_optical'):
        raise ReferenceRegistrationError(
            '此源云处于相机光轴系（' + frame + '）。请在⑤载入带 scan.json、'
            '法兰位姿和手眼结果的④单帧（F_i @ X），或选择已经变换到 Base 的拼接云。')
    return source


def load_inputs(source_path, reference_path, trajectory_path=None, *,
                source_unit: str = "auto", reference_unit: str = "auto", handeye_path=None) -> Dict:
    from calib.cloud import CloudError
    from calib.reference_observations import ObservationError, source_context
    from trajectory_editor.poly_binding import digest
    source_path = Path(source_path).expanduser().resolve()
    if not source_path.is_file():
        require_base_source({'path': str(source_path)})
    try:
        source_hash = digest(source_path)
        context = source_context(source_path, selected_handeye=handeye_path)
        converted = context.get('base_from_camera')
        cloud_path = context.get('cloud_path', source_path)
        if converted is None:
            require_base_source({'path': str(source_path)})
        elif source_unit not in ('auto', 'm'):
            raise ReferenceRegistrationError('④单帧点云的单位固定为米，请选自动或米')
        cloud_hash = digest(cloud_path)
        source = load_cloud(cloud_path, unit='m' if converted is not None else source_unit)
        if digest(source_path) != source_hash or digest(cloud_path) != cloud_hash:
            raise ReferenceRegistrationError('源点云在加载期间发生变化，请重新加载')
    except (OSError, ValueError, ObservationError, CloudError) as error:
        raise ReferenceRegistrationError(f'无法读取源云：{error}') from error
    if converted is not None:
        source.update(xyz=transform_points(source['xyz'], converted), frame='capture_robot_base',
                      single_view_transform=converted, path=str(source_path), name=cloud_path.parent.name)
        context['observation_files'][str(cloud_path)] = cloud_hash
    source.update(sha256=source_hash, requested_unit=source_unit, views=context.get('views', ()),
                  expected_views=context.get('expected_views', 0), observation_files=context.get('observation_files', {}))
    requested_reference_unit = reference_unit
    path = Path(reference_path).expanduser().resolve()
    trajectory = (load_reference_trajectory(trajectory_path, path, unit=reference_unit)
                  if trajectory_path else None)
    binding = (trajectory or {}).get('reference_binding')
    declared_unit = binding['reference_unit'] if binding else (
        trajectory['reference_unit'] if trajectory and trajectory.get('reference_cloud') else None)
    if declared_unit is not None and reference_unit == 'auto':
        reference_unit = declared_unit
    try:
        fingerprint = digest(path)
        expected = (binding['reference_sha256'] if binding else
                    (trajectory or {}).get('reference_cloud_sha256'))
        if expected is not None and fingerprint != expected:
            raise ReferenceRegistrationError('参考云内容与轨迹绑定不一致；请重新加载')
        reference = load_cloud(path, unit=reference_unit, load_mesh=True)
        if digest(path) != fingerprint:
            raise ReferenceRegistrationError('参考点云在加载期间发生变化，请重新加载')
    except OSError as error:
        raise ReferenceRegistrationError(f'无法读取参考点云：{path}：{error}') from error
    reference.update(sha256=fingerprint, requested_unit=requested_reference_unit)
    if declared_unit is not None and reference['scale'] != (.001 if declared_unit == 'mm' else 1.):
        raise ReferenceRegistrationError('参考云加载单位与轨迹记录不一致；请核对单位后重新加载')
    return {"source": source, "reference": reference, "trajectory": trajectory}


def pose_mm_deg_to_matrix(values: Sequence[float]) -> np.ndarray:
    """界面用 ``XYZ(mm)+RXYZ(deg)`` → 刚体矩阵（欧拉顺序 XYZ）。"""
    values = [float(value) for value in values]
    if len(values) != 6:
        raise ReferenceRegistrationError("手动对齐位姿必须是 6 个数：XYZ(mm)+RXYZ(deg)")
    return transforms.pose_to_matrix(
        [value / 1000.0 for value in values[:3]]
        + [math.radians(value) for value in values[3:]])


def matrix_to_pose_mm_deg(matrix) -> List[float]:
    """刚体矩阵 → 界面用 ``XYZ(mm)+RXYZ(deg)``。"""
    pose = transforms.matrix_to_pose(validate_rigid_matrix(
        matrix, "T_reference_from_base"))
    return ([float(value * 1000.0) for value in pose[:3]]
            + [float(math.degrees(value)) for value in pose[3:]])


def validate_rigid_matrix(matrix, name: str = "matrix") -> np.ndarray:
    """规整并验证 4×4 齐次刚体矩阵。"""
    try:
        value = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
    except Exception as exc:  # noqa: BLE001 - 输入配置转可读错误
        raise ReferenceRegistrationError(f"{name} 必须是 4×4 数组") from exc
    if not np.all(np.isfinite(value)):
        raise ReferenceRegistrationError(f"{name} 含 NaN/Inf")
    if not np.allclose(value[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
        raise ReferenceRegistrationError(f"{name} 最后一行必须是 [0,0,0,1]")
    if not transforms.is_rotation(value):
        raise ReferenceRegistrationError(f"{name} 的 3×3 部分不是合法旋转矩阵")
    return value


def load_manual_alignment(path) -> Dict:
    """读取手动初值 JSON；方向只接受 ``T_reference_from_base``。"""
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise ReferenceRegistrationError(f"手动对齐配置不存在：{path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:  # noqa: BLE001
        raise ReferenceRegistrationError(f"手动对齐配置读取失败：{path}：{exc}") from exc
    if not isinstance(payload, dict):
        raise ReferenceRegistrationError("手动对齐配置根节点必须是 JSON 对象")
    if "T_reference_from_base" in payload:
        matrix = validate_rigid_matrix(payload["T_reference_from_base"],
                                       "T_reference_from_base")
    elif "pose_mm_deg" in payload:
        matrix = pose_mm_deg_to_matrix(payload["pose_mm_deg"])
    else:
        raise ReferenceRegistrationError(
            "配置缺少 T_reference_from_base（或 pose_mm_deg）；不会猜测/自动反转矩阵方向")
    convention = str(payload.get("convention") or "")
    if convention and "T_reference_from_base" not in convention:
        raise ReferenceRegistrationError(
            "配置 convention 与要求不符；必须是 p_reference = T_reference_from_base @ p_base")
    roi = payload.get("source_roi_base_m")
    if roi is not None:
        try:
            roi = np.asarray(roi, dtype=np.float64).reshape(2, 3)
        except Exception as exc:  # noqa: BLE001
            raise ReferenceRegistrationError(
                "source_roi_base_m 必须是 [[xmin,ymin,zmin],[xmax,ymax,zmax]]") from exc
        if not np.all(np.isfinite(roi)):
            raise ReferenceRegistrationError("source_roi_base_m 含 NaN/Inf")
        low, high = np.minimum(roi[0], roi[1]), np.maximum(roi[0], roi[1])
        if np.any(high - low <= 0):
            raise ReferenceRegistrationError("source_roi_base_m 每个轴的范围必须大于 0")
        roi = np.stack([low, high])
    return {
        "path": str(path),
        "configured": bool(payload.get("configured", True)),
        "matrix": matrix,
        "pose_mm_deg": matrix_to_pose_mm_deg(matrix),
        "source_roi_base_m": None if roi is None else roi.tolist(),
        "payload": payload,
    }


def save_manual_alignment(path, matrix, *, source_path: str = "",
                          reference_path: str = "", source_roi_base_m=None,
                          note: str = "", configured: bool = True) -> Dict:
    """原子保存 ``D405/base → reference`` 手动粗对齐配置。"""
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix = validate_rigid_matrix(matrix, "T_reference_from_base")
    roi = None
    if source_roi_base_m is not None:
        try:
            roi = np.asarray(source_roi_base_m, dtype=np.float64).reshape(2, 3)
        except Exception as exc:  # noqa: BLE001
            raise ReferenceRegistrationError(
                "ROI 必须是 [[xmin,ymin,zmin],[xmax,ymax,zmax]]，单位米") from exc
        if not np.all(np.isfinite(roi)):
            raise ReferenceRegistrationError("ROI 含 NaN/Inf")
        roi = np.stack([np.minimum(roi[0], roi[1]), np.maximum(roi[0], roi[1])])
        if np.any(roi[1] - roi[0] <= 0):
            raise ReferenceRegistrationError("ROI 每个轴的范围必须大于 0")
    payload = {
        "schema_version": 1,
        "configured": bool(configured),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "convention": "p_reference = T_reference_from_base @ p_base",
        "rotation": "Rz @ Ry @ Rx (XYZ Euler input)",
        "units": {"matrix_translation": "m", "pose_translation": "mm",
                  "pose_rotation": "deg"},
        "source_cloud": str(source_path or ""),
        "reference_cloud": str(reference_path or ""),
        "source_roi_base_m": None if roi is None else roi.tolist(),
        "source_roi_frame": "base",
        "note": str(note or ""),
        "T_reference_from_base": matrix.tolist(),
        "T_base_from_reference_initial": transforms.invert(matrix).tolist(),
        "pose_mm_deg": matrix_to_pose_mm_deg(matrix),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    temporary.replace(path)
    return {"path": str(path), "configured": bool(configured), "matrix": matrix,
            "pose_mm_deg": payload["pose_mm_deg"],
            "source_roi_base_m": payload["source_roi_base_m"], "payload": payload}


def _pcd(o3d, data: Dict, points: Optional[np.ndarray] = None):
    cloud = o3d.geometry.PointCloud()
    xyz = np.asarray(data["xyz"] if points is None else points, dtype=np.float64).reshape(-1, 3)
    cloud.points = o3d.utility.Vector3dVector(xyz)
    rgb = data.get("rgb") if points is None else None
    if rgb is not None and len(rgb) == len(xyz):
        cloud.colors = o3d.utility.Vector3dVector(np.asarray(rgb, dtype=np.float64) / 255.0)
    return cloud


def _median_point_spacing(points: np.ndarray) -> float:
    from scipy.spatial import cKDTree

    if len(points) < 2:
        raise ReferenceRegistrationError("点云没有足够的点，无法估计点距")
    # Query a deterministic subset against all points, so query subsampling
    # does not itself change the measured spatial resolution.
    rng = np.random.default_rng(37)
    sample = points[rng.choice(len(points), min(len(points), 12_000), replace=False)]
    distances, _ = cKDTree(points).query(sample, k=min(8, len(points)), workers=1)
    candidates = np.where(distances > 1e-8, distances, np.inf).min(axis=1)
    candidates = candidates[np.isfinite(candidates)]
    if not len(candidates):
        unique = np.unique(points, axis=0)
        if len(unique) == len(points) or len(unique) < 2:
            raise ReferenceRegistrationError("点云没有足够的不同坐标，无法估计点距")
        return _median_point_spacing(unique)
    return float(np.median(candidates))


def _sample_mesh_surface(reference: Dict, voxel_m: float) -> Tuple[np.ndarray, Dict]:
    vertices, triangles = reference["xyz"], reference["triangles"]
    a, b, c = (vertices[triangles[:, i]] for i in range(3))
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) * 0.5
    total = float(areas.sum())
    if not math.isfinite(total) or total <= 0:
        raise ReferenceRegistrationError("Mesh 表面积为零或无效，请核对输入模型")
    budget = 1_500_000
    ideal = 8.0 * total / voxel_m**2
    count = max(3, math.ceil(min(budget, ideal)))
    rng = np.random.default_rng(37)
    selected = np.searchsorted(np.cumsum(areas), rng.random(count) * total, side="right")
    selected = np.minimum(selected, len(triangles) - 1)
    u, v = rng.random((2, count, 1))
    u = np.sqrt(u)
    points = (1 - u) * a[selected] + (u * (1 - v)) * b[selected] + (u * v) * c[selected]
    return points, {
        "mesh_faces": len(triangles), "surface_area_m2": total,
        "surface_points_before_voxel": count, "surface_sampling_budget_reached": ideal > budget,
    }


def _voxel_reference(o3d, reference, voxel_m):
    points = reference["xyz"]
    details = {}
    if "triangles" in reference:
        points, details = _sample_mesh_surface(reference, voxel_m)
    working = _pcd(o3d, {"xyz": points}).voxel_down_sample(voxel_m)
    return np.asarray(working.points).copy(), details


def restore_sampled_reference(reference, sampling):
    """Rebuild a saved registration's deterministic sample at its recorded voxel size."""
    voxel_m = float(sampling["voxel_mm"]) / 1000.0
    if not math.isfinite(voxel_m) or not .0005 <= voxel_m <= .05:
        raise ReferenceRegistrationError("配准记录中的基准体素无效")
    expected_method = "mesh_surface_voxel" if "triangles" in reference else "point_cloud_voxel"
    if sampling.get("method") != expected_method:
        raise ReferenceRegistrationError("配准记录的基准采样方式与输入不一致")
    o3d, _ = require_open3d()
    points, _ = _voxel_reference(o3d, reference, voxel_m)
    if len(points) < 3:
        raise ReferenceRegistrationError("配准记录恢复后的基准采样点不足")
    return points


def registration_reference_view(reference, registration=None):
    """Use the registration sample for previews and keep original RGB on the original cloud."""
    sampled = (registration or {}).get("reference_points_used")
    if sampled is not None:
        return sampled, None
    return reference["xyz"], reference.get("rgb")


def prepare_registration_reference(o3d, source_points, reference, settings, on_log=None):
    """Build the working reference in its original coordinate frame."""
    points = reference["xyz"]
    mode = settings.reference_sampling
    is_mesh = "triangles" in reference
    if mode == "vertices" or (mode == "auto" and not is_mesh):
        return points, None
    d405_spacing = _median_point_spacing(source_points)
    # Voxel centroids can lie closer than one voxel edge. This factor targets
    # comparable median neighbour separation on a sampled surface.
    voxel_m = (float(np.clip(1.45 * d405_spacing, .0005, .050))
               if mode == "auto" else settings.reference_voxel_m)
    working, extra = _voxel_reference(o3d, reference, voxel_m)
    if len(working) < settings.min_points:
        raise ReferenceRegistrationError(
            f"基准降采样后只剩 {len(working):,} 点（至少 {settings.min_points}）；请调小基准体素")
    spacing = _median_point_spacing(working)
    report = dict(mode=mode, method="mesh_surface_voxel" if is_mesh else "point_cloud_voxel",
                  source_points=len(source_points), reference_input_points=len(reference["xyz"]),
                  reference_sampled_points=len(working), d405_spacing_mm=d405_spacing*1000,
                  sampled_spacing_mm=spacing*1000, voxel_mm=voxel_m*1000, **extra)
    _log(on_log, "INFO", f"基准采样：D405 点距 {d405_spacing*1000:.2f} mm；"
                         f"体素 {voxel_m*1000:.2f} mm，基准点距 {spacing*1000:.2f} mm，"
                         f"{len(reference['xyz']):,} → {len(working):,} 点")
    return working, report


def _prepare_feature(o3d, reg, points: np.ndarray, settings: RegistrationSettings):
    raw = _pcd(o3d, {"xyz": points})
    down = raw.voxel_down_sample(settings.voxel_m)
    if len(down.points) < settings.min_points:
        raise ReferenceRegistrationError(
            f"体素降采样后只有 {len(down.points)} 点（至少 {settings.min_points}）；"
            "减小体素或扩大源点云裁剪区域")
    down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
        radius=max(settings.normal_radius_m, settings.voxel_m * 2.0), max_nn=50))
    feature = reg.compute_fpfh_feature(
        down, o3d.geometry.KDTreeSearchParamHybrid(
            radius=max(settings.feature_radius_m, settings.voxel_m * 4.0), max_nn=100))
    return down, feature


def _candidate_score(reg, reference_down, source_down, distance: float,
                     matrix: np.ndarray) -> Tuple[float, float]:
    result = reg.evaluate_registration(reference_down, source_down, float(distance), matrix)
    return float(result.fitness), float(result.inlier_rmse)


def _global_candidates(o3d, reg, reference_down, source_down, reference_feature,
                       source_feature, settings: RegistrationSettings,
                       on_log: Optional[LogHook]) -> List[Dict]:
    candidates: List[Dict] = []
    distance = settings.global_distance_m
    estimation = reg.TransformationEstimationPointToPoint(False)
    checkers = [reg.CorrespondenceCheckerBasedOnEdgeLength(0.85),
                reg.CorrespondenceCheckerBasedOnDistance(distance)]
    criteria = reg.RANSACConvergenceCriteria(settings.ransac_iter,
                                             settings.ransac_confidence)
    seed = getattr(getattr(o3d.utility, "random", None), "seed", None)
    for mutual in (True, False):
        try:
            if seed is not None:
                seed(37 if mutual else 38)
            result = reg.registration_ransac_based_on_feature_matching(
                reference_down, source_down, reference_feature, source_feature,
                mutual, distance, estimation, 3, checkers, criteria)
            score = _candidate_score(reg, reference_down, source_down, distance,
                                     result.transformation)
            candidates.append({"name": f"RANSAC mutual={mutual}",
                               "matrix": np.asarray(result.transformation),
                               "fitness": score[0], "rmse": score[1]})
            _log(on_log, "INFO", f"全局候选 RANSAC mutual={mutual}："
                                  f"fitness={score[0]:.3f} rmse={score[1]*1000:.2f}mm")
            if score[0] >= 0.20:
                break
        except Exception as exc:  # noqa: BLE001 - 换下一个全局候选
            _log(on_log, "WARN", f"RANSAC mutual={mutual} 失败：{exc}")
    try:
        if seed is not None:
            seed(39)
        option = reg.FastGlobalRegistrationOption(
            maximum_correspondence_distance=distance,
            iteration_number=max(64, min(512, settings.max_iter * 4)))
        result = reg.registration_fgr_based_on_feature_matching(
            reference_down, source_down, reference_feature, source_feature, option)
        score = _candidate_score(reg, reference_down, source_down, distance,
                                 result.transformation)
        candidates.append({"name": "FGR", "matrix": np.asarray(result.transformation),
                           "fitness": score[0], "rmse": score[1]})
        _log(on_log, "INFO", f"全局候选 FGR：fitness={score[0]:.3f} "
                              f"rmse={score[1]*1000:.2f}mm")
    except Exception as exc:  # noqa: BLE001
        _log(on_log, "WARN", f"FGR 失败：{exc}")
    return candidates


def _multiscale_icp(o3d, reg, moving_points: np.ndarray, fixed_points: np.ndarray,
                    initial: np.ndarray, settings: RegistrationSettings,
                    on_progress: Optional[ProgressHook], on_log: Optional[LogHook]) -> Tuple[np.ndarray, List[Dict]]:
    matrix = np.asarray(initial, dtype=np.float64).reshape(4, 4)
    stages: List[Dict] = []
    stages_to_run = settings.fine_stages()
    for index, stage in enumerate(stages_to_run):
        voxel, radius, distance = stage.voxel_m, stage.normal_radius_m, stage.distance_m
        moving = _pcd(o3d, {"xyz": moving_points}).voxel_down_sample(voxel)
        fixed = _pcd(o3d, {"xyz": fixed_points}).voxel_down_sample(voxel)
        fixed.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=60))
        moving.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=60))
        result = reg.registration_icp(
            moving, fixed, float(distance), matrix,
            reg.TransformationEstimationPointToPlane(),
            reg.ICPConvergenceCriteria(max_iteration=stage.max_iter))
        matrix = np.asarray(result.transformation, dtype=np.float64)
        row = {"distance_m": float(distance), "voxel_m": float(voxel),
               "normal_radius_m": radius, "max_iter": stage.max_iter,
               "fitness": float(result.fitness), "rmse_m": float(result.inlier_rmse),
               "points_moving": len(moving.points), "points_fixed": len(fixed.points)}
        stages.append(row)
        _log(on_log, "INFO", f"ICP {distance*1000:g}mm：fitness={row['fitness']:.3f} "
                              f"rmse={row['rmse_m']*1000:.2f}mm")
        _progress(on_progress, 55 + int(35 * (index + 1) / len(stages_to_run)),
                  f"ICP {distance * 1000:g} mm")
    return matrix, stages


def transform_points(points, matrix) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    matrix = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def _nearest_metrics(reference_in_base: np.ndarray, source_base: np.ndarray) -> Dict:
    try:
        from scipy.spatial import cKDTree
    except Exception as exc:  # noqa: BLE001
        raise ReferenceRegistrationError(f"计算配准指标需要 scipy：{exc}") from exc
    tree = cKDTree(np.asarray(source_base, dtype=np.float64))
    distance, _index = tree.query(np.asarray(reference_in_base, dtype=np.float64), k=1,
                                  workers=-1)
    distance = np.asarray(distance, dtype=np.float64)
    return {
        "count": int(distance.size),
        "median_mm": float(np.median(distance) * 1000.0),
        "p90_mm": float(np.percentile(distance, 90) * 1000.0),
        "p95_mm": float(np.percentile(distance, 95) * 1000.0),
        "max_mm": float(np.max(distance) * 1000.0),
        "within_5mm": float(np.mean(distance <= 0.005)),
        "within_10mm": float(np.mean(distance <= 0.010)),
        "within_20mm": float(np.mean(distance <= 0.020)),
    }


def registration_fit_passed(metrics: Dict) -> bool:
    """The existing ⑤ fit criterion, also used to decide whether a result can be reused."""
    try:
        median = float(metrics["median_mm"])
        within = float(metrics["within_10mm"])
    except (KeyError, TypeError, ValueError):
        return False
    if metrics.get('kind') == 'visible_point_to_mesh':
        minimum = metrics.get('minimum_matches', 1)
        p95 = metrics.get('p95_mm')
        if (metrics.get('geometry_rank', 0) < 6 or metrics.get('count', 0) < minimum
                or (metrics.get('reverse_coverage') or {}).get('count', 0) < minimum
                or p95 is None or not 0 <= float(p95) <= 20.):
            return False
    return 0 <= median <= 10.0 and 0.5 <= within <= 1.0


def source_points_in_roi(points, source_roi):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if source_roi is None:
        return points
    low, high = np.sort(np.asarray(source_roi, dtype=np.float64).reshape(2, 3), axis=0)
    return points[np.all((points >= low) & (points <= high), axis=1)]


def _register_mesh(o3d, reg, source, reference, source_points, working_reference, settings,
                   source_roi, initial_transform, manual, on_progress, on_log):
    from calib.reference_mesh import MeshFitError, MeshMatcher

    views = source.get('views') or ()
    expected = source.get('expected_views') or len(views)
    if views:
        _log(on_log, 'INFO', f'Mesh 可见性使用原始深度和拼接相机位姿 {len(views)}/{expected} 帧')
    else:
        _log(on_log, 'WARN', '源云缺少原始深度或相机位姿，按现场点云支持区域匹配；理论可见率为未知')
    try:
        matcher = MeshMatcher(o3d, reference, source_points, views, source_roi, expected_views=expected)
    except MeshFitError as exc:
        raise ReferenceRegistrationError(str(exc)) from exc
    min_matches = max(20, min(100, settings.min_points // 3))
    if len(matcher.eval_points) < min_matches:
        raise ReferenceRegistrationError('当前源云区域的有效测量点不足，无法评价 Mesh 配准')

    candidates = []
    if manual is not None:
        manual = validate_rigid_matrix(manual, 'T_reference_from_base_manual')
        candidates.append({'name': '手动 T_reference_from_base', 'matrix': transforms.invert(manual)})
    else:
        if initial_transform is not None:
            matrix = validate_rigid_matrix(initial_transform, 'T_base_from_reference_initial')
            candidates.append({'name': '用户初值', 'matrix': matrix})
        if settings.use_global:
            _progress(on_progress, 16, 'FPFH 全局初值')
            reference_down, reference_feature = _prepare_feature(o3d, reg, working_reference, settings)
            source_down, source_feature = _prepare_feature(o3d, reg, source_points, settings)
            candidates.extend(_global_candidates(o3d, reg, reference_down, source_down,
                                                 reference_feature, source_feature, settings, on_log))
    if not candidates:
        raise ReferenceRegistrationError('请选择手动初值或启用 FPFH 全局粗配准')

    _progress(on_progress, 51, '检查现场点云与模板的可见重叠')
    for candidate in candidates:
        try:
            count, median = matcher.candidate_score(transforms.invert(candidate['matrix']),
                                                     settings.global_distance_m)
        except MeshFitError:
            count, median = 0, math.inf
        candidate['visible_matches'] = count
        candidate['visible_median_mm'] = median * 1000 if math.isfinite(median) else None
    candidates.sort(key=lambda item: (-item['visible_matches'],
                                      math.inf if item['visible_median_mm'] is None else item['visible_median_mm']))
    stages = settings.fine_stages()

    def on_step(i, row):
        _progress(on_progress, 55 + int(34 * (i + 1) / len(stages)), f'可见区 Point-to-Mesh 精配准 {i+1}/{len(stages)}')
        _log(on_log, 'INFO', f"Mesh 精配准第 {i+1} 级 · 对应 {row['matches']:,} · "
                            f"迭代 {row['iterations']} · 几何秩 {row['rank']}/6")

    best = None
    for candidate in candidates[:3]:
        if candidate['visible_matches'] < min_matches and manual is None:
            continue
        try:
            ref_from_base, report = matcher.refine(transforms.invert(candidate['matrix']), stages,
                                                   min_matches=min_matches, on_step=on_step)
            metrics, visible_points = matcher.evaluate(ref_from_base, report, min_matches=min_matches)
        except MeshFitError as exc:
            _log(on_log, 'WARN', f"{candidate['name']} · {exc}")
            continue
        candidate['final_metrics'] = metrics
        good = registration_fit_passed(metrics)
        score = (not good, -metrics['count'] * metrics['within_10mm'],
                 math.inf if metrics['p95_mm'] is None else metrics['p95_mm'])
        if best is None or score < best[0]:
            best = score, ref_from_base, report, metrics, visible_points, candidate
    if best is None:
        raise ReferenceRegistrationError('当前初值下没有足够的可见重叠，请先手动粗对齐或框出现场工件')
    _, ref_from_base, report, metrics, visible_points, chosen = best
    base_from_ref = transforms.invert(ref_from_base)
    correction = ref_from_base @ transforms.invert(manual) if manual is not None else None
    _progress(on_progress, 100, '可见区 Point-to-Mesh 配准完成')
    return {'mode': 'manual_visible_point_to_mesh' if manual is not None else 'automatic_visible_point_to_mesh',
            'T_base_from_reference': base_from_ref, 'T_reference_from_base': ref_from_base,
            'T_reference_from_base_manual': manual, 'T_reference_correction': correction,
            'reference_aligned': transform_points(reference['xyz'], base_from_ref),
            'reference_visible_aligned': transform_points(visible_points, base_from_ref),
            'source_aligned_reference': transform_points(source_points, ref_from_base),
            'source_points_used': source_points,
            'source_roi': None if source_roi is None else np.asarray(source_roi).tolist(),
            'coarse': {key: value for key, value in chosen.items() if key != 'matrix'},
            'candidates': [{key: value for key, value in item.items() if key != 'matrix'} for item in candidates],
            'icp': report, 'metrics': metrics, 'settings': settings}


def register_clouds(source: Dict, reference: Dict, *,
                    settings: Optional[RegistrationSettings] = None,
                    source_roi: Optional[Sequence[Sequence[float]]] = None,
                    initial_transform=None,
                    manual_transform_reference_from_base=None,
                    on_progress: Optional[ProgressHook] = None,
                    on_log: Optional[LogHook] = None) -> Dict:
    """配准 D405/base 与数采/reference，返回双向变换。

    ``manual_transform_reference_from_base`` 的方向固定为 base→reference。有它时先
    变换 D405，再在 reference 系精配准；没有它时保留自动全局配准路径。
    """
    require_base_source(source)
    settings = settings or RegistrationSettings()
    source_points = source_points_in_roi(source["xyz"], source_roi)
    reference_points = np.asarray(reference["xyz"], dtype=np.float64).reshape(-1, 3)
    if source_roi is not None:
        _log(on_log, "INFO", f"源云裁剪：保留 {len(source_points):,}/{len(source['xyz']):,} 点")
    if len(source_points) < settings.min_points:
        raise ReferenceRegistrationError(
            f"D405 源点云只有 {len(source_points)} 个可用点（至少 {settings.min_points}）")
    if len(reference_points) < settings.min_points and (
            "triangles" not in reference or settings.reference_sampling == "vertices"):
        raise ReferenceRegistrationError(
            f"基准点云只有 {len(reference_points)} 个可用点（至少 {settings.min_points}）")

    o3d, reg = require_open3d()
    started = time.monotonic()
    _progress(on_progress, 4, "准备配准用基准点云")
    working_reference, sampling = prepare_registration_reference(
        o3d, source_points, reference, settings, on_log)
    sampling_result = ({"reference_sampling": sampling, "reference_points_used": working_reference}
                       if sampling is not None else {})
    if 'triangles' in reference:
        result = _register_mesh(o3d, reg, source, reference, source_points, working_reference, settings,
                                source_roi, initial_transform, manual_transform_reference_from_base,
                                on_progress, on_log)
        return {**result, **sampling_result, 'elapsed_s': time.monotonic() - started}

    # 手动粗对齐路径：严格照用户定义，先把 D405/base 云搬进 reference 系，再 ICP。
    if manual_transform_reference_from_base is not None:
        manual = validate_rigid_matrix(manual_transform_reference_from_base,
                                       "T_reference_from_base_manual")
        _progress(on_progress, 8, "按手动矩阵把 D405/base 变换到 reference")
        source_manual_reference = transform_points(source_points, manual)
        pose = matrix_to_pose_mm_deg(manual)
        _log(on_log, "INFO", "手动初值 T_reference←base："
             f"XYZ=({pose[0]:.2f},{pose[1]:.2f},{pose[2]:.2f})mm · "
             f"RXYZ=({pose[3]:.3f},{pose[4]:.3f},{pose[5]:.3f})°")
        _progress(on_progress, 20, "在 reference 坐标系做多尺度 ICP")
        correction, stages = _multiscale_icp(
            o3d, reg, source_manual_reference, working_reference, np.eye(4),
            settings, on_progress, on_log)
        correction = validate_rigid_matrix(correction,
                                           "T_reference_correction")
        matrix_reference_from_base = validate_rigid_matrix(
            correction @ manual, "T_reference_from_base")
        matrix_base_from_reference = transforms.invert(matrix_reference_from_base)
        source_aligned_reference = transform_points(source_points,
                                                    matrix_reference_from_base)
        reference_aligned_base = transform_points(reference_points,
                                                  matrix_base_from_reference)
        _progress(on_progress, 93, "计算 reference 系贴合指标")
        metrics = _nearest_metrics(reference_points, source_aligned_reference)
        elapsed = time.monotonic() - started
        _log(on_log, "INFO", f"最终贴合：中位 {metrics['median_mm']:.2f}mm · "
             f"P90 {metrics['p90_mm']:.2f}mm · "
             f"10mm内 {metrics['within_10mm']*100:.1f}%")
        _progress(on_progress, 100, "手动初值 + ICP 配准完成")
        return {
            "mode": "manual_initial_icp",
            "T_base_from_reference": matrix_base_from_reference,
            "T_reference_from_base": matrix_reference_from_base,
            "T_reference_from_base_manual": manual,
            "T_reference_correction": correction,
            "reference_aligned": reference_aligned_base,
            "source_aligned_reference": source_aligned_reference,
            "source_points_used": source_points,
            "source_roi": None if source_roi is None else np.asarray(source_roi).tolist(),
            "coarse": {"name": "手动 T_reference_from_base", "configured": True},
            "candidates": [],
            "icp": stages,
            "metrics": metrics,
            "settings": settings,
            "elapsed_s": elapsed,
            **sampling_result,
        }

    # 无手动初值：reference → base 的全局特征配准路径。
    _progress(on_progress, 5, "预处理 D405 与基准点云")
    source_down, source_feature = _prepare_feature(o3d, reg, source_points, settings)
    reference_down, reference_feature = _prepare_feature(o3d, reg, working_reference, settings)
    _log(on_log, "INFO", f"特征点：D405 {len(source_down.points):,} · 基准 {len(reference_down.points):,}")

    candidates: List[Dict] = []
    if initial_transform is not None:
        matrix = validate_rigid_matrix(initial_transform, "T_base_from_reference_initial")
        score = _candidate_score(reg, reference_down, source_down,
                                 settings.global_distance_m, matrix)
        candidates.append({"name": "用户初值", "matrix": matrix,
                           "fitness": score[0], "rmse": score[1]})
    if settings.use_global:
        _progress(on_progress, 20, "FPFH 全局粗配准")
        candidates.extend(_global_candidates(o3d, reg, reference_down, source_down,
                                             reference_feature, source_feature,
                                             settings, on_log))
    if not candidates:
        raise ReferenceRegistrationError("没有可用配准初值；启用全局配准或导入初始 4×4 矩阵")
    candidates.sort(key=lambda item: (-item["fitness"], item["rmse"]))
    chosen = None
    _progress(on_progress, 55, "多尺度 point-to-plane ICP")
    for index, candidate in enumerate(candidates):
        _log(on_log, "INFO", f"精配准初值 {candidate['name']}：fitness={candidate['fitness']:.3f} "
                              f"rmse={candidate['rmse']*1000:.2f}mm")
        matrix, stages = _multiscale_icp(o3d, reg, working_reference, source_points,
                                        candidate["matrix"], settings,
                                        on_progress if index == 0 else None, on_log)
        if not transforms.is_rotation(matrix):
            _log(on_log, "WARN", f"{candidate['name']} 的精配准结果不是合法刚体变换")
            continue
        aligned = transform_points(reference_points, matrix)
        metrics = _nearest_metrics(aligned, source_points)
        candidate["final_metrics"] = metrics
        passed = registration_fit_passed(metrics)
        rank = (not passed, -metrics["within_10mm"], metrics["median_mm"])
        if chosen is None or rank < chosen[0]:
            chosen = rank, candidate, matrix, stages, aligned
        if passed:
            break
    if chosen is None:
        raise ReferenceRegistrationError("配准结果不是合法刚体变换")
    _, best, matrix, stages, aligned = chosen
    metrics = best["final_metrics"]
    _progress(on_progress, 93, "整理配准结果")
    elapsed = time.monotonic() - started
    _log(on_log, "INFO", f"最终采用 {best['name']}，中位 {metrics['median_mm']:.2f}mm · "
                          f"P90 {metrics['p90_mm']:.2f}mm · 10mm内 {metrics['within_10mm']*100:.1f}%")
    _progress(on_progress, 100, "配准完成")
    return {
        "mode": "automatic_global_icp",
        "T_base_from_reference": matrix,
        "T_reference_from_base": transforms.invert(matrix),
        "reference_aligned": aligned,
        "source_aligned_reference": transform_points(source_points,
                                                     transforms.invert(matrix)),
        "T_reference_from_base_manual": None,
        "T_reference_correction": None,
        "source_points_used": source_points,
        "source_roi": None if source_roi is None else np.asarray(source_roi).tolist(),
        "coarse": {key: value for key, value in best.items() if key != "matrix"},
        "candidates": [{key: value for key, value in item.items() if key != "matrix"}
                       for item in candidates],
        "icp": stages,
        "metrics": metrics,
        "settings": settings,
        "elapsed_s": elapsed,
        **sampling_result,
    }


def _resample_segment(points: np.ndarray, spacing: float) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if spacing <= 0 or len(points) < 2:
        return points.copy()
    delta = np.diff(points, axis=0)
    length = np.linalg.norm(delta, axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(length)])
    total = float(cumulative[-1])
    if total <= 1e-12:
        return points[:1].copy()
    query = np.arange(0.0, total, spacing)
    if query.size == 0 or total - query[-1] > spacing * 0.25:
        query = np.append(query, total)
    else:
        query[-1] = total
    out = np.column_stack([np.interp(query, cumulative, points[:, axis]) for axis in range(3)])
    return out


def _estimate_normals(reference_points: np.ndarray, query_points: np.ndarray,
                      k: int) -> np.ndarray:
    try:
        from scipy.spatial import cKDTree
    except Exception as exc:  # noqa: BLE001
        raise ReferenceRegistrationError(f"轨迹法向估计需要 scipy：{exc}") from exc
    reference_points = np.asarray(reference_points, dtype=np.float64).reshape(-1, 3)
    query_points = np.asarray(query_points, dtype=np.float64).reshape(-1, 3)
    k = min(max(6, int(k)), len(reference_points))
    tree = cKDTree(reference_points)
    _distance, indices = tree.query(query_points, k=k, workers=-1)
    normals = []
    center_all = np.median(reference_points, axis=0)
    for point, neighbors in zip(query_points, np.atleast_2d(indices)):
        local = reference_points[np.asarray(neighbors, dtype=np.int64)]
        centered = local - local.mean(axis=0)
        covariance = centered.T @ centered / max(1, len(local) - 1)
        _values, vectors = np.linalg.eigh(covariance)
        normal = vectors[:, 0]
        # 第一重定向：默认朝离开整体点云中位中心的方向；后续再做沿折线连续化。
        if float(np.dot(normal, point - center_all)) < 0:
            normal = -normal
        normals.append(normal / max(np.linalg.norm(normal), 1e-12))
    return np.asarray(normals, dtype=np.float64)


def _continuous_normals(normals: np.ndarray, reverse: bool) -> np.ndarray:
    out = np.asarray(normals, dtype=np.float64).copy()
    for index in range(1, len(out)):
        if float(np.dot(out[index - 1], out[index])) < 0:
            out[index] *= -1.0
    if reverse:
        out *= -1.0
    return out


def _tangents(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(points) == 1:
        return np.array([[1.0, 0.0, 0.0]])
    tangent = np.zeros_like(points)
    tangent[0] = points[1] - points[0]
    tangent[-1] = points[-1] - points[-2]
    if len(points) > 2:
        tangent[1:-1] = points[2:] - points[:-2]
    return tangent


def _frame_from_tangent_normal(tangent: np.ndarray, normal: np.ndarray,
                               previous_x: Optional[np.ndarray]) -> np.ndarray:
    z_axis = normal / max(np.linalg.norm(normal), 1e-12)
    x_axis = tangent - z_axis * float(np.dot(tangent, z_axis))
    if np.linalg.norm(x_axis) < 1e-8 and previous_x is not None:
        x_axis = previous_x - z_axis * float(np.dot(previous_x, z_axis))
    if np.linalg.norm(x_axis) < 1e-8:
        helper = np.array([1.0, 0.0, 0.0]) if abs(z_axis[0]) < 0.8 \
            else np.array([0.0, 1.0, 0.0])
        x_axis = helper - z_axis * float(np.dot(helper, z_axis))
    x_axis /= max(np.linalg.norm(x_axis), 1e-12)
    if previous_x is not None and float(np.dot(x_axis, previous_x)) < 0:
        x_axis *= -1.0
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= max(np.linalg.norm(y_axis), 1e-12)
    x_axis = np.cross(y_axis, z_axis)
    return np.column_stack([x_axis, y_axis, z_axis])


def build_flange_trajectory(reference_segments: Sequence[np.ndarray],
                            reference_points: np.ndarray,
                            T_base_from_reference: np.ndarray, *,
                            settings: Optional[TrajectorySettings] = None,
                            reference_quaternions=None) -> Dict:
    """由基准系折线生成基座系工具/法兰 6D 轨迹。

    默认 ``base_negative_z`` 直接约束最终法兰 Z 为 Base ``[0, 0, -1]``，
    法兰 X 取轨迹切向在 Base XY 平面的投影；即使 TCP 含旋转，约束仍作用于
    最终法兰而不是中间工具坐标系。``surface_normal`` 保留原来的局部 PCA 法向模式。
    """
    settings = settings or TrajectorySettings()
    if settings.orientation_mode in POSE_ORIENTATION_MODES:
        return _build_authored_tcp_trajectory(reference_segments, reference_quaternions,
                                            T_base_from_reference, settings)
    if settings.orientation_mode not in ("base_negative_z", "surface_normal"):
        raise ReferenceRegistrationError(
            f"未知轨迹姿态模式：{settings.orientation_mode}")
    compensation = base_position_matrices(settings, T_base_from_reference)
    matrix = compensation["T_current_base_from_reference"]
    segments = [_resample_segment(item, settings.resample_m)
                for item in reference_segments if len(item)]
    if not segments:
        raise ReferenceRegistrationError("没有可生成的轨迹点")
    tcp = transforms.pose_to_matrix(list(settings.tcp_pose))
    flange_from_tool_inv = transforms.invert(tcp)
    rotation_base_from_reference = matrix[:3, :3]
    fixed_flange_z_base = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    output_segments: List[Dict] = []
    all_flange: List[np.ndarray] = []
    all_tool: List[np.ndarray] = []
    all_normals_base: List[np.ndarray] = []

    for segment_index, points in enumerate(segments):
        tangents = _tangents(points)
        if settings.orientation_mode == "surface_normal":
            normals = _continuous_normals(
                _estimate_normals(reference_points, points, settings.normal_k),
                settings.reverse_normal)
        else:
            # 记录为 reference 系向量，实际构架在 base 系完成，避免数采坐标轴方向影响结果。
            fixed_z_reference = rotation_base_from_reference.T @ fixed_flange_z_base
            normals = np.repeat(fixed_z_reference.reshape(1, 3), len(points), axis=0)
        tool_matrices: List[np.ndarray] = []
        flange_matrices: List[np.ndarray] = []
        previous_x = None
        for point, tangent, normal in zip(points, tangents, normals):
            if settings.orientation_mode == "base_negative_z":
                point_base = rotation_base_from_reference @ point + matrix[:3, 3]
                tangent_base = rotation_base_from_reference @ tangent
                flange_rotation = _frame_from_tangent_normal(
                    tangent_base, fixed_flange_z_base, previous_x)
                previous_x = flange_rotation[:, 0]

                # 正退让量沿法兰 -Z，即 Base +Z，把工具目标从表面抬起。
                tool_origin_base = (point_base
                                    - fixed_flange_z_base * settings.standoff_m)
                flange_base = np.eye(4, dtype=np.float64)
                flange_base[:3, :3] = flange_rotation
                # tcp = T_flange<-tool；先解法兰原点，再正向恢复工具矩阵。
                flange_base[:3, 3] = (tool_origin_base
                                      - flange_rotation @ tcp[:3, 3])
                tool_base = flange_base @ tcp
                orientation_z_base = fixed_flange_z_base
            else:
                rotation = _frame_from_tangent_normal(tangent, normal, previous_x)
                previous_x = rotation[:, 0]
                tool_reference = np.eye(4, dtype=np.float64)
                tool_reference[:3, :3] = rotation
                tool_reference[:3, 3] = point + normal * settings.standoff_m
                tool_base = matrix @ tool_reference
                flange_base = tool_base @ flange_from_tool_inv
                orientation_z_base = rotation_base_from_reference @ normal
            tool_matrices.append(tool_base)
            flange_matrices.append(flange_base)
            all_tool.append(tool_base)
            all_flange.append(flange_base)
            all_normals_base.append(orientation_z_base)
        poses = np.asarray([transforms.matrix_to_pose(item) for item in flange_matrices])
        if len(poses):
            poses[:, 3:] = np.unwrap(poses[:, 3:], axis=0)
        output_segments.append({
            "segment": segment_index,
            "reference_points": points,
            "normals_reference": normals,
            "tool_matrices_base": np.asarray(tool_matrices),
            "flange_matrices_base": np.asarray(flange_matrices),
            "flange_poses": poses,
        })
    return {
        "segments": output_segments,
        "flange_matrices": np.asarray(all_flange),
        "tool_matrices": np.asarray(all_tool),
        "normals_base": np.asarray(all_normals_base),
        "orientation_mode": settings.orientation_mode,
        "count": len(all_flange),
        "settings": settings,
        "base_position_compensation": compensation,
    }


def _build_authored_tcp_trajectory(paths, rotations, matrix_base_reference, settings):
    """Keep the input TCP axes, or keep its Z and construct X from the path tangent."""
    from trajectory_editor.core import Segment, resample
    from scipy.spatial.transform import Rotation

    if rotations is None or len(paths) != len(rotations):
        raise ReferenceRegistrationError("缺少逐点原始姿态；仅XYZ的POLY无法沿用，请导入TCP位姿JSON或配套文件")
    compensation = base_position_matrices(settings, matrix_base_reference)
    matrix = compensation["T_current_base_from_reference"]
    inverse_tcp = transforms.invert(transforms.pose_to_matrix(list(settings.tcp_pose)))
    segments, all_tool, all_flange, all_z = [], [], [], []
    for index, (points, qs) in enumerate(zip(paths, rotations)):
        if qs is None:
            raise ReferenceRegistrationError(f"第 {index + 1} 段缺少逐点TCP姿态")
        s = Segment(points, qs)
        if not len(s.xyz):
            continue
        if settings.resample_m > 0 and len(s.xyz) >= 2:
            s, _ = resample(s, settings.resample_m)
        reference_tools = np.tile(np.eye(4), (len(s.xyz), 1, 1))
        source_rotations = Rotation.from_quat(s.quat).as_matrix()
        if settings.orientation_mode == "original_tcp_z" and len(s.xyz) > 1:
            frames = []
            previous_x = source_rotations[0, :, 0]
            for tangent, original in zip(_tangents(s.xyz), source_rotations):
                frame = _frame_from_tangent_normal(tangent, original[:, 2], previous_x)
                frames.append(frame)
                previous_x = frame[:, 0]
            reference_tools[:, :3, :3] = frames
        else:
            reference_tools[:, :3, :3] = source_rotations
        # Positive standoff retracts along authored TCP -Z. Positions remain surface contact points.
        reference_tools[:, :3, 3] = s.xyz - reference_tools[:, :3, 2] * settings.standoff_m
        tool = matrix @ reference_tools
        flange = tool @ inverse_tcp
        poses = np.asarray([transforms.matrix_to_pose(t) for t in flange])
        poses[:, 3:] = np.unwrap(poses[:, 3:], axis=0)
        segments.append({"segment": index, "reference_points": s.xyz,
                         "normals_reference": reference_tools[:, :3, 2],
                         "tool_matrices_base": tool, "flange_matrices_base": flange,
                         "flange_poses": poses})
        all_tool.extend(tool)
        all_flange.extend(flange)
        all_z.extend(tool[:, :3, 2])
    if not all_tool:
        raise ReferenceRegistrationError("没有可生成的编辑轨迹")
    return {"segments": segments, "tool_matrices": np.asarray(all_tool),
            "flange_matrices": np.asarray(all_flange), "normals_base": np.asarray(all_z),
            "orientation_mode": settings.orientation_mode, "count": len(all_tool), "settings": settings,
            "base_position_compensation": compensation}


def save_poly(path, segments: Sequence[np.ndarray]) -> Path:
    """保存空行分段的三列米制 ``.poly``。"""
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    for index, segment in enumerate(segments):
        if index:
            lines.append("")
        for point in np.asarray(segment, dtype=np.float64).reshape(-1, 3):
            lines.append(" ".join(f"{float(value):.12E}" for value in point))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if hasattr(value, "__dataclass_fields__"):
        return {key: _jsonable(getattr(value, key)) for key in value.__dataclass_fields__}
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def export_flange_trajectory(output_dir, trajectory: Dict,
                             T_base_from_reference,
                             created: Optional[str] = None) -> Dict[str, str]:
    """单独导出功能⑤法兰轨迹 JSON/CSV。

    用于姿态规则升级后复用已有配准矩阵重新生成法兰轨迹，避免为了改姿态再跑一次
    点云配准。返回值可直接并入 :func:`export_results` 的 ``files`` 字典。
    """
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    compensation = trajectory.get("base_position_compensation") or {}
    matrix = validate_rigid_matrix(compensation.get(
        "T_current_base_from_reference", T_base_from_reference), "T_base_from_reference")
    rows = []
    json_segments = []
    for segment in trajectory["segments"]:
        poses = np.asarray(segment["flange_poses"], dtype=np.float64)
        matrices = np.asarray(segment["flange_matrices_base"], dtype=np.float64)
        tool = np.asarray(segment["tool_matrices_base"], dtype=np.float64)
        records = []
        for index in range(len(poses)):
            pose = poses[index]
            record = {
                "index": index,
                "pose_m_rad": pose.tolist(),
                "pose_mm_deg": ([float(value * 1000.0) for value in pose[:3]]
                                + [float(math.degrees(value)) for value in pose[3:]]),
                "T_base_from_flange": matrices[index].tolist(),
                "T_base_from_tool": tool[index].tolist(),
            }
            records.append(record)
            rows.append([segment["segment"], index] + record["pose_m_rad"]
                        + record["pose_mm_deg"])
        json_segments.append({"segment": int(segment["segment"]), "poses": records})
    trajectory_payload = {
        "created": created or time.strftime("%Y-%m-%d %H:%M:%S"),
        "warning": "仅几何轨迹；执行前必须检查 IK、关节限位、碰撞、速度和 TCP 定义",
        "T_base_from_reference": matrix.tolist(),
        "settings": _jsonable(trajectory.get("settings")),
        "base_frame": "current_robot_base",
        "target_frame": "zero_tool_flange",
        "tcp_compensation_applied": True,
        "base_position_compensation": _jsonable(compensation),
        "segments": json_segments,
    }
    json_path = output_dir / "flange_trajectory.json"
    json_path.write_text(json.dumps(trajectory_payload, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    csv_path = output_dir / "flange_trajectory.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["segment", "index", "x_m", "y_m", "z_m",
                         "rx_rad", "ry_rad", "rz_rad", "x_mm", "y_mm", "z_mm",
                         "rx_deg", "ry_deg", "rz_deg"])
        writer.writerows(rows)
    return {"flange_json": str(json_path), "flange_csv": str(csv_path)}


def export_results(output_dir, *, source: Dict, reference: Dict, registration: Dict,
                   trajectory: Optional[Dict] = None,
                   reference_segments: Optional[Sequence[np.ndarray]] = None,
                   base_position_compensation: Optional[Dict] = None) -> Dict:
    """导出变换、对齐云、基座轨迹和法兰轨迹 JSON/CSV。"""
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    matrix = np.asarray(registration["T_base_from_reference"], dtype=np.float64)
    compensation = (trajectory or {}).get("base_position_compensation") or base_position_compensation or {}
    current_from_capture = np.asarray(compensation.get(
        "T_current_base_from_capture_base", np.eye(4)), dtype=np.float64)
    matrix = np.asarray(compensation.get("T_current_base_from_reference", matrix), dtype=np.float64)
    payload = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "convention": "p_base = T_base_from_reference @ p_reference",
        "mode": registration.get("mode", "automatic_global_icp"),
        "base_frame": "current_robot_base",
        "base_position_compensation": _jsonable(compensation),
        "source": source.get("path"),
        "reference": reference.get("path"),
        "reference_sha256": reference.get("sha256"),
        "reference_scale": reference.get("scale"),
        "T_base_from_reference": matrix.tolist(),
        "T_reference_from_base": transforms.invert(matrix).tolist(),
        "T_reference_from_base_manual": _jsonable(
            np.asarray(registration["T_reference_from_base_manual"]) @ transforms.invert(current_from_capture)
            if registration.get("T_reference_from_base_manual") is not None else None),
        "T_reference_correction": _jsonable(
            registration.get("T_reference_correction")),
        "metrics": _jsonable(registration.get("metrics") or {}),
        "coarse": _jsonable(registration.get("coarse") or {}),
        "icp": _jsonable(registration.get("icp") or []),
        "source_roi": _jsonable(registration.get("source_roi")),
        "source_roi_frame": "capture_robot_base",
        "elapsed_s": float(registration.get("elapsed_s") or 0.0),
    }
    if registration.get("reference_sampling") is not None:
        payload["reference_sampling"] = _jsonable(registration["reference_sampling"])
    transform_path = output_dir / "registration.json"
    transform_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    o3d, _reg = require_open3d()
    aligned = transform_points(registration["reference_aligned"], current_from_capture)
    aligned_cloud = _pcd(o3d, {"xyz": aligned, "rgb": reference.get("rgb")})
    aligned_path = output_dir / "reference_aligned_base.ply"
    o3d.io.write_point_cloud(str(aligned_path), aligned_cloud, write_ascii=False)

    files = {"registration": str(transform_path), "aligned_reference": str(aligned_path)}
    if "reference_points_used" in registration:
        sampled_path = output_dir / "reference_sampled_for_registration_m.ply"
        if not o3d.io.write_point_cloud(str(sampled_path),
                _pcd(o3d, {"xyz": registration["reference_points_used"]}), write_ascii=False):
            raise ReferenceRegistrationError(f"无法保存配准采样点云：{sampled_path}")
        files["sampled_reference"] = str(sampled_path)
    if reference_segments:
        base_segments = [transform_points(segment, matrix) for segment in reference_segments]
        files["trajectory_base_poly"] = str(save_poly(output_dir / "trajectory_base.poly",
                                                       base_segments))
    if trajectory is not None:
        files.update(export_flange_trajectory(
            output_dir, trajectory, matrix, created=payload["created"]))
    return {"directory": str(output_dir), "files": files}
