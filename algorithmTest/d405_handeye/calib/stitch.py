# -*- coding: utf-8 -*-
"""④ 拼接采图执行体（Qt-free）：抓图 → **RGB 光轴系**点云 → 落盘 → 按位姿拼接。

目录结构（与②页的会话一个思路：**先图后 json**，json 出现 = 本样本有效）::

    stitch_data/scan_20260923_160012/
      meta.json                     # 相机几何（各流内参 / 深度尺度 / depth→color 外参）+ 设置 + 用的哪份标定
      samples/
        scan_001/
          color_00.jpg …            # 每个点位的原始彩色帧（显示用 color_00）
          depth_00.png …            # 深度原值 Z16（多帧取中位后建云）
          cloud_00.npz              # **RGB 光轴系**点云（xyz float32 米 + rgb uint8）
          cloud_00.ply              # 同内容 PLY 副本（相机原色；直接拖进 CloudCompare/MeshLab 看）
          lingbot_depth.png         # （可选）LingBot 优化深度：uint16 × depth_scale = 米（彩色网格）
          lingbot_cloud_00.npz      # （可选）优化云（与 cloud_00.npz 同格式；按需生成，见 calib/lingbot.py）
          lingbot_cloud_00.ply      # （可选）优化云 PLY 副本（与 npz 同步落盘）
          scan.json                 # 位姿 + 点云说明（**最后写**）
      stitched/
        merged.npz                  # 基座系合并点云（xyz + rgb + sample_ids）
        meta.json                   # X 来源 / 样本清单 / 包围盒 / 重叠抽查

``stitched/`` 只在**整批**拼接（参与样本 = 会话里全部可用样本）时写：④页勾子集试拼
（“只想看看这几个样本拼起来什么样”）只在内存里算，不落盘、不动已有的 merged.npz。

两类点云来源（④页「LingBot 优化云」复选框 / ``source`` 参数）：``raw`` = ``cloud_00.npz``；
``lingbot`` = LingBot-Depth 精修后重建的 ``lingbot_cloud_00.npz``（缺的在拼接前自动生成，
见 :mod:`calib.lingbot`）。两者都在 RGB 光轴系，除了精度没有任何格式差别。

两条硬约定（沿用 ``calib/dataset.py``）：

* 点云 xyz **必须是 RGB 光轴系**（与③页 PnP 同一坐标系），geo-reference 只在拼接时做
  （``T_base←cam = F_i · X``）——这样以后换一份更准的 X 可以**重新拼**，而不用重采；
* 位姿必须是**法兰**位姿：读之前切零工具系，读完立刻恢复（``settings.auto_zero_tool``）。
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import config
from calib import cloud, lingbot, register
from calib.dataset import atomic_write_json
from camera import same_wrist_camera
from utils import transforms, units

#: 会话目录名前缀（``scan_20260923_160012``）
SCAN_PREFIX = "scan_"

#: 样本目录名前缀（``scan_001``）
SAMPLE_PREFIX = "scan_"

#: 样本里点云的文件名
CLOUD_FILE = "cloud_00.npz"

#: 每份采集同步落一份 PLY 副本（与 CLOUD_FILE 同数据、同坐标系；相机原色，给外部工具直接看）
CLOUD_PLY_FILE = "cloud_00.ply"

#: 样本有效标志（最后写）
SAMPLE_PAYLOAD = "scan.json"

#: 裁剪盒（ROI）存档文件名 —— 放在**会话目录**里（``scan_xxx/roi.json``，④页「保存/载入 ROI」）
ROI_FILE = "roi.json"


class StitchError(RuntimeError):
    """拼接采图流程错误（抓图/点云/存盘/缺标定）。"""


def scan_index(path) -> Optional[int]:
    """从 ``scan_007`` 这样的目录名里取序号；不是样本目录返回 ``None``。"""
    name = Path(path).name
    if not name.startswith(SAMPLE_PREFIX):
        return None
    text = name[len(SAMPLE_PREFIX):]
    return int(text) if text.isdigit() else None


# ====================================================================== 会话扫描
def read_session_samples(directory) -> List[Dict]:
    """读一个会话里**所有**样本的元信息 —— **不读点云**，所以很快。

    给④页的表格与「参与」勾选列用：即便样本拼不了，也要在表里露一行，
    让用户看到“为什么它没进结果”。判据与 :meth:`StitchRunner.load_samples`
    的跳过判据**同一套**（表里能勾的 = 拼接真能用的）：

    * ``ok`` —— 有位姿、点云文件也在；
    * ``warn`` —— 没有法兰位姿（只能单看点云，不能参与拼接）；
    * ``fail`` —— 半截样本（``scan.json`` 读不出来）或点云文件缺失。

    :returns: ``[{"index", "folder", "status", "points", "pose", "message"}, …]``，按序号升序
    """
    samples_dir = Path(directory) / "samples"
    rows: List[Dict] = []
    if not samples_dir.exists():
        return rows
    for folder in sorted(samples_dir.iterdir()):
        index = scan_index(folder)
        if index is None:
            continue
        row: Dict = {"index": int(index), "folder": str(folder), "status": "fail",
                     "points": None, "pose": None, "message": ""}
        try:
            payload = json.loads((folder / SAMPLE_PAYLOAD).read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - 半截样本不算数
            row["message"] = f"{SAMPLE_PAYLOAD} 读不出来（半截样本？）"
            rows.append(row)
            continue
        info = payload.get("cloud") or {}
        row["points"] = int(info["points"]) if info.get("points") else None
        npz = folder / str(info.get("file") or CLOUD_FILE)
        if not npz.exists():
            row["message"] = f"点云文件 {npz.name} 不在"
            rows.append(row)
            continue
        pose = payload.get("flange_pose")
        if not payload.get("flange_matrix") or not pose:
            row["status"] = "warn"
            row["message"] = "没有法兰位姿 —— 只能单看点云，不能参与拼接"
            rows.append(row)
            continue
        row["status"] = "ok"
        row["pose"] = [float(value) for value in pose]
        rows.append(row)
    return rows

def roi_path(session) -> Path:
    """ROI 存档路径 = ``<会话目录>/roi.json``（跟着会话走，不放到全局）。

    盒按**基座系**定义：一个会话（= 一轮实验、一个工作台）通常用同一套框。
    放会话目录里，「读取」这个旧会话之后就能把当时的框原样带回来；
    代价是新建会话是空的 —— 这符合"每轮实验一套口径"的习惯。
    """
    return Path(session) / ROI_FILE


def save_roi(session, low, high, *, note: str = "") -> Path:
    """把裁剪盒（米、基座系）存进会话目录，返回文件路径。

    同时写 ``*_m``（权威值，float 原样，写读往返逐位一致）与 ``*_mm``（给人看的，
    1 位小数）；两端给反了自动排序；原子写，断电不会留半个文件。
    """
    low = np.asarray(low, dtype=np.float64).reshape(3)
    high = np.asarray(high, dtype=np.float64).reshape(3)
    pair_low = np.minimum(low, high)          # 两端给反了也照存：自动排序
    pair_high = np.maximum(low, high)
    low, high = pair_low, pair_high
    target = roi_path(session)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(target, {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "session": Path(session).name,
        "frame": "base(robot)",
        "units": "meters",
        "low_m": [float(value) for value in low],
        "high_m": [float(value) for value in high],
        "low_mm": [round(float(value) * 1000.0, 1) for value in low],
        "high_mm": [round(float(value) * 1000.0, 1) for value in high],
        "note": str(note or "④页裁剪盒（ROI）：只影响显示，不改点云与落盘文件"),
    })
    return target


def load_roi(session) -> Optional[Dict]:
    """读会话里的 ROI 存档；文件不在返回 ``None``。

    存在但读不出来 / 缺字段 / 有非法数 → :class:`StitchError`（不静默用半个盒）。
    """
    target = roi_path(session)
    if not target.exists():
        return None
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - 手改坏了也要看见原因
        raise StitchError(f"ROI 存档读不出来（{target}）：{exc}") from exc
    low = payload.get("low_m") or [float(value) / 1000.0
                                    for value in (payload.get("low_mm") or [])]
    high = payload.get("high_m") or [float(value) / 1000.0
                                      for value in (payload.get("high_mm") or [])]
    if len(low) != 3 or len(high) != 3:
        raise StitchError(f"ROI 存档缺 low/high（{target}）")
    low = np.asarray(low, dtype=np.float64).reshape(3)
    high = np.asarray(high, dtype=np.float64).reshape(3)
    if not (np.all(np.isfinite(low)) and np.all(np.isfinite(high))):
        raise StitchError(f"ROI 存档里有非法数值（{target}）")
    return {"path": target, "low": np.minimum(low, high), "high": np.maximum(low, high),
            "created": str(payload.get("created") or ""),
            "session": str(payload.get("session") or ""), "raw": payload}

def search_sessions(root=None) -> List[Dict]:
    """扫 ``stitch_data/`` 里的拼接会话（给④页的会话下拉框用）。

    每个会话给 ``samples``（样本目录总数）与 ``usable``（有位姿、真能拼的）——
    与 :func:`read_session_samples` 同一判据，所以下拉里看到的就是实际能用的。
    """
    root = Path(root or config.STITCH_ROOT)
    if not root.exists():
        return []
    found: List[Dict] = []
    for item in sorted(root.iterdir(), reverse=True):
        if not item.is_dir() or not item.name.startswith(SCAN_PREFIX):
            continue
        rows = read_session_samples(item)
        usable = [row for row in rows if row["status"] == "ok"]
        created = ""
        try:
            created = str(json.loads((item / "meta.json").read_text(
                encoding="utf-8")).get("created") or "")
        except Exception:  # noqa: BLE001 - 没有 meta 也能读样本
            pass
        found.append({
            "name": item.name,
            "path": str(item),
            "created": created,
            "samples": len(rows),
            "usable": len(usable),
            "points": sum(int(row.get("points") or 0) for row in usable),
            "has_stitch": (item / "stitched" / "merged.npz").exists(),
        })
    return found


# ====================================================================== 设置
@dataclass
class StitchSettings:
    """④页采集参数（界面初值 = ``config.STITCH_*``，两边同源）。"""

    pixel_stride: int = config.STITCH_PIXEL_STRIDE
    depth_range_m: Tuple[float, float] = tuple(config.STITCH_DEPTH_RANGE_M)  # type: ignore[assignment]
    voxel_m: float = config.STITCH_VOXEL_M
    frames_per_pose: int = config.STITCH_CAPTURE_FRAMES
    auto_zero_tool: bool = config.STITCH_AUTO_ZERO_TOOL
    settle_check: bool = config.STITCH_SETTLE_CHECK
    lingbot_device: str = config.LINGBOT_DEVICE
    settle: Tuple[float, float, float, float] = (
        config.STITCH_SETTLE_MS, config.STITCH_SETTLE_SPEED_MM_S,
        config.STITCH_SETTLE_ANGLE_DEG_S, config.STITCH_SETTLE_TIMEOUT_S)

    @classmethod
    def from_params(cls, params: Optional[Dict] = None) -> "StitchSettings":
        """从界面参数建设置（缺的字段用默认值）。"""
        params = dict(params or {})
        settings = cls()
        if params.get("pixel_stride"):
            settings.pixel_stride = max(1, int(params["pixel_stride"]))
        if params.get("depth_range_m"):
            low, high = (float(value) for value in tuple(params["depth_range_m"])[:2])
            settings.depth_range_m = (min(low, high), max(low, high))
        if params.get("voxel_mm") is not None:
            settings.voxel_m = max(0.0, float(params["voxel_mm"]) / 1000.0)
        if params.get("frames_per_pose"):
            settings.frames_per_pose = max(1, int(params["frames_per_pose"]))
        if "auto_zero_tool" in params:
            settings.auto_zero_tool = bool(params["auto_zero_tool"])
        if "settle_check" in params:
            settings.settle_check = bool(params["settle_check"])
        if "lingbot_device" in params:
            device = str(params["lingbot_device"] or config.LINGBOT_DEVICE).lower()
            if device not in {"auto", "cpu", "cuda"}:
                raise StitchError(f"LingBot 推理设备无效：{device}")
            settings.lingbot_device = device
        return settings

    def to_dict(self) -> Dict:
        return {
            "pixel_stride": int(self.pixel_stride),
            "depth_range_m": [float(value) for value in self.depth_range_m],
            "voxel_m": float(self.voxel_m),
            "frames_per_pose": int(self.frames_per_pose),
            "auto_zero_tool": bool(self.auto_zero_tool),
            "settle_check": bool(self.settle_check),
            "lingbot_device": str(self.lingbot_device),
            "settle": [float(value) for value in self.settle],
        }

    def describe(self) -> str:
        low, high = self.depth_range_m
        voxel = f"{self.voxel_m * 1000:g}mm" if self.voxel_m else "关"
        return (f"步长 {self.pixel_stride}px · 深度 {low:g}~{high:g}m · 体素 {voxel} · "
                f"连抓 {self.frames_per_pose} 帧 · "
                f"零工具系 {'开' if self.auto_zero_tool else '关'} · "
                f"LingBot设备 {self.lingbot_device} · "
                f"静止检查 {'开' if self.settle_check else '关'}")


# ====================================================================== 会话落盘
class ScanWriter:
    """一个扫描会话的落盘器（在采集线程里调用，不做 Qt 操作）。"""

    def __init__(self, root=None, name: Optional[str] = None, meta: Optional[Dict] = None,
                 on_log: Optional[Callable[[str, str], None]] = None,
                 resume: bool = False) -> None:
        """
        :param name: 会话目录名（``None`` = 用当前时间戳新建）
        :param resume: 目录**已存在**时先载入它的 ``meta.json`` 再合并 ——
            ④页「读取会话」后接着往里采时必须开，否则本次 ``update_meta()``
            会把旧的相机几何/手眼记录冲掉
        """
        self.root = Path(root or config.STITCH_ROOT)
        self.name = name or (SCAN_PREFIX + time.strftime("%Y%m%d_%H%M%S"))
        self.directory = self.root / self.name
        self.samples_dir = self.directory / "samples"
        self.samples_dir.mkdir(parents=True, exist_ok=True)

        self.on_log = on_log
        self.meta: Dict = {}
        if resume:
            try:
                self.meta = json.loads((self.directory / "meta.json").read_text(
                    encoding="utf-8"))
            except Exception:  # noqa: BLE001 - 读不出来就当新会话（下面 setdefault 会补齐）
                self.meta = {}
        self.meta.update(meta or {})
        self.meta.setdefault("session", self.name)
        self.meta.setdefault("created", time.strftime("%Y-%m-%d %H:%M:%S"))
        self.meta.setdefault("purpose", "拼接采图（多视角点云 → 基座系）；不参与手眼标定解算")
        self.meta.setdefault(
            "convention",
            "点云 xyz 存 **彩色光轴系**（与③页 PnP 同一坐标系，米）；"
            "拼接时 T_base←cam = F_i · X（F_i = 法兰位姿，X = result.json）")
        self.update_meta()

    # ---------------------------------------------------------------- 日志
    def _log(self, level: str, message: str) -> None:
        if self.on_log is not None:
            try:
                self.on_log(level, message)
            except Exception:  # noqa: BLE001 - 日志通道坏了不能影响采图
                pass

    # ---------------------------------------------------------------- meta
    def update_meta(self, **updates) -> Dict:
        """合并写回 ``meta.json``（带 ``updated`` 时间戳）。"""
        self.meta.update(updates)
        self.meta["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        atomic_write_json(self.directory / "meta.json", self.meta)
        return self.meta

    def set_camera(self, camera_meta: Optional[Dict]) -> None:
        """记下相机几何（各流内参 / 深度尺度 / depth→color 外参）——只记一次。

        不记的话，以后想重算点云（改步长、改体素、重新取色）就只能回头去找当时的内参，
        而 ``preview/`` 是随时可清的临时目录。
        """
        if not camera_meta:
            return
        recorded = self.meta.get("camera")
        if (recorded or self.count_samples()) and not same_wrist_camera(recorded, camera_meta):
            raise StitchError("相机与本拼接会话不一致，请新建拼接会话再采图")
        if recorded:
            return
        intr = camera_meta.get("color_intrinsics") or {}
        size = camera_meta.get("color") or {}
        self.update_meta(camera={
            "backend": camera_meta.get("backend"),
            "device": camera_meta.get("device"),
            "serial": camera_meta.get("serial"),
            "firmware": camera_meta.get("firmware"),
            "color": size,
            "color_intrinsics": intr,
            "streams": camera_meta.get("streams"),
            "enabled_streams": camera_meta.get("enabled_streams"),
            "depth_scale_m": camera_meta.get("depth_scale_m"),
            "extrinsics": camera_meta.get("extrinsics"),
        })
        if intr:
            self._log("INFO", "会话相机几何已记录：彩色内参 + 深度内参 + 深度尺度 + "
                              "depth→color 外参（重算点云不用再找现场）")

    def set_handeye(self, handeye: Optional[cloud.Handeye]) -> None:
        """记下这次用的手眼结果（来源文件 + 摘要 + 矩阵）。"""
        if handeye is None:
            return
        self.update_meta(handeye={
            "path": str(handeye.path or ""),
            "session": handeye.session,
            "created": handeye.created,
            "main_label": handeye.main_label,
            "X": np.asarray(handeye.X, dtype=np.float64).tolist(),
            "summary": handeye.summary(),
        })

    # ---------------------------------------------------------------- 样本
    def count_samples(self) -> int:
        if not self.samples_dir.exists():
            return 0
        return sum(1 for item in self.samples_dir.iterdir()
                   if item.is_dir() and scan_index(item) is not None)

    def next_index(self) -> int:
        used = set()
        if self.samples_dir.exists():
            for item in self.samples_dir.iterdir():
                value = scan_index(item)
                if value is not None:
                    used.add(value)
        index = 1
        while index in used:
            index += 1
        return index

    def save_sample(self, index: int, payload: Dict,
                    copies: Sequence[Tuple[Path, str]]) -> Path:
        """把一个样本落盘，返回样本目录。

        :param copies: ``[(源文件, 目标文件名), …]``（从 ``preview/`` 临时目录拷进来）
        :raises OSError: 拷盘失败（磁盘满、源文件被删）—— 由调用方转成失败原因
        """
        folder = self.samples_dir / f"{SAMPLE_PREFIX}{int(index):03d}"
        folder.mkdir(parents=True, exist_ok=False)
        for source, name in copies:
            shutil.copy2(Path(source), folder / name)
        # **最后写** scan.json：它是"这个样本有效"的唯一标志
        atomic_write_json(folder / SAMPLE_PAYLOAD, payload)
        return folder


# ====================================================================== 执行体
class StitchRunner:
    """一次拼接采图会话的执行体（抓一个点位 / 拼一次）。

    :param settings: :class:`StitchSettings`
    :param camera: ``LocalD405`` 风格对象（``capture(frames, save_extra, align) -> dict``）
    :param writer: :class:`ScanWriter`
    :param robot: 机械臂客户端（``None`` = 不读位姿，只能看单帧点云、不能拼接）
    :param on_event: ``(kind, payload)`` 事件出口（GUI 侧转成 Qt 信号）
    """

    def __init__(self, *, settings: StitchSettings, camera, writer: ScanWriter,
                 robot=None, on_event: Optional[Callable[[str, Dict], None]] = None) -> None:
        self.settings = settings
        self.camera = camera
        self.writer = writer
        self.robot = robot
        self.on_event = on_event
        #: 进度出口 ``(percent, text)``；由线程包装接管（``calib/stitch_worker.py``）
        self.on_progress: Optional[Callable[[int, str], None]] = None

    # ---------------------------------------------------------------- 事件
    def _emit(self, kind: str, payload: Optional[Dict] = None) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(kind, dict(payload or {}))
        except Exception:  # noqa: BLE001 - 事件通道坏了不能影响采图
            pass

    def _log(self, level: str, message: str) -> None:
        self._emit("log", {"level": level, "message": message})

    def _state(self, text: str, level: str = "run") -> None:
        self._emit("state", {"text": text, "level": level})

    def _push_sample(self, data: Dict) -> None:
        self._emit("sample", data)

    # ---------------------------------------------------------------- 位姿
    def read_flange_pose(self, *, strict=False) -> Tuple[Optional[List[float]], Optional[List[float]]]:
        """读**法兰**位姿 + 关节角（``auto_zero_tool`` 时先切零工具系、读完立刻恢复）。"""
        if self.robot is None:
            return None, None
        previous = None
        if self.settings.auto_zero_tool:
            try:
                previous = self.robot.ensure_zero_tool_frame()
                self._log("INFO", f"已切零工具系 flange0（切换前：{previous or '无'}）"
                                  "—— 记录的位姿是法兰位姿，与手眼 X 同一参考")
            except Exception as exc:  # noqa: BLE001 - 切不过去宁愿不采，否则整批点云系统偏
                raise StitchError(f"切换零工具系失败：{exc}")
        try:
            state = self.robot.get_state()
            if strict and state.get("alarm") != []:
                raise StitchError("回读法兰位姿时机械臂报警")
            pose = [float(value) for value in (state.get("pose") or [])] or None
            joints = [float(value) for value in (state.get("joint") or [])] or None
        except Exception as exc:  # noqa: BLE001 - 读位姿失败只影响这一个样本
            if strict:
                raise StitchError(f"回读法兰位姿失败：{exc}") from exc
            self._log("WARN", f"回读位姿失败（{exc}）—— 本样本没有位姿，不能参与拼接")
            pose, joints = None, None
        finally:
            if previous:
                try:
                    self.robot.restore_tool_frame(previous)
                except Exception as exc:  # noqa: BLE001
                    if strict:
                        raise StitchError(f"恢复工具系 {previous} 失败：{exc}") from exc
                    self._log("WARN", f"恢复工具系 {previous} 失败（不影响已经读到的位姿）：{exc}")
        return pose, joints

    # ---------------------------------------------------------------- 采一个点
    @staticmethod
    def _median_depth(paths: Sequence[Path]):
        """多帧深度取中位（相机不动，无需配准；中位比均值抗飞点）。

        实现已上移到 :func:`calib.cloud.median_depth`（LingBot 建云也要用同一份，
        保证「优化云」的输入与原始云逐像素同源）；这里保留名字给自检/工具引用。
        """
        return cloud.median_depth(paths)

    def capture_once(self, pose: Optional[Sequence[float]] = None,
                     joints: Optional[Sequence[float]] = None, *, sequence=None, waypoint=None) -> Dict:
        """就地采一个点位（不动机械臂）：抓彩色+深度 → 点云 → 落盘。

        :raises StitchError: 抓图/深度/点云/存盘这类硬失败
        """
        index = self.writer.next_index()
        label = f"{SAMPLE_PREFIX}{index:03d}"
        frames = max(1, int(self.settings.frames_per_pose))

        # ---------------------------------------------------------- 静止检查
        if sequence is None and self.settings.settle_check and self.robot is not None:
            self._state(f"{label}：静止检查 …")
            try:
                settled = self.robot.wait_until_settled(*self.settings.settle)
            except Exception as exc:  # noqa: BLE001 - 检查本身失败不该挡采集
                settled = True
                self._log("WARN", f"{label}：静止检查不可用（{exc}）—— 直接拍")
            if not settled:
                self._log("WARN", f"{label}：机械臂还没停稳 —— 点云可能有拖影"
                                  "（下次等它静下来再点采集）")

        # ---------------------------------------------------------- 抓图（彩色 + 深度）
        self._state(f"{label}：抓彩色 + 深度（连抓 {frames} 帧）")
        if sequence is not None:
            number, target = waypoint
            captured, pose, joints, checks = sequence.capture_stationary(number, target, frames)
        else:
            try:
                captured = self.camera.capture(frames, save_extra=("depth",), align=False)
            except Exception as exc:
                raise StitchError(f"抓图失败：{exc}") from exc
        meta = captured.get("meta") or {}
        color_files = [Path(str(item)) for item in (captured.get("files") or [])]
        depth_files = [Path(str(item)) for item in
                       ((captured.get("extra") or {}).get("depth") or [])]
        if sequence is not None and (len(color_files) != frames or len(depth_files) != frames):
            raise StitchError("自动采图彩色帧或深度帧不完整")
        if not color_files:
            raise StitchError("抓图返回了 0 张彩色图")
        if not depth_files:
            raise StitchError("这次没抓到深度帧（相机降级成只开彩色了？）"
                              "—— 没有深度就生成不了点云")

        # 相机几何 + 本次采集参数记进会话 meta（重算点云/事后复现都靠它）
        if "settings" not in self.writer.meta:
            self.writer.update_meta(settings=self.settings.to_dict())
        self.writer.set_camera(meta)

        # ---------------------------------------------------------- 位姿（法兰）
        read_pose, read_joints = self.read_flange_pose() if self.robot is not None and sequence is None else (None, None)
        pose_sdk = read_pose or ([float(value) for value in pose] if pose else None)
        joints_sdk = read_joints or ([float(value) for value in joints] if joints else None)

        # ---------------------------------------------------------- 点云（多帧中位深度）
        streams = meta.get("streams") or {}
        depth_intrinsics = streams.get("depth") or {}
        color_intrinsics = streams.get("color") or meta.get("color_intrinsics") or {}
        size = meta.get("color") or {}
        color_size = (int(size.get("w") or 0), int(size.get("h") or 0))

        self._state(f"{label}：深度 {len(depth_files)} 帧取中位 → 点云（RGB 光轴系）")
        try:
            median = self._median_depth(depth_files)
            info = cloud.build_cloud(
                median, color_files[0],
                depth_intrinsics=depth_intrinsics, color_intrinsics=color_intrinsics,
                depth_scale_m=meta.get("depth_scale_m"), extrinsics=meta.get("extrinsics"),
                color_size=color_size, stride=self.settings.pixel_stride,
                depth_range_m=self.settings.depth_range_m, on_log=self._log)
        except cloud.CloudError as exc:
            raise StitchError(f"生成点云失败：{exc}") from exc

        # SDK 对账（真机上的"这链条没写反"保险）：20 个随机像素比差
        check = cloud.spot_check_sdk(median, depth_intrinsics, meta.get("depth_scale_m"),
                                     meta.get("extrinsics"))
        if check:
            level = "INFO" if check["max_mm"] <= 0.5 else "WARN"
            self._log(level, f"{label}：SDK 对账 {check['count']} 点，中位 "
                             f"{check['median_mm']:.4f}mm / 最大 {check['max_mm']:.4f}mm"
                             + ("" if level == "INFO" else
                                "（我们的反投影/外参链与 SDK 不一致，先别信这批点云）"))

        # ---------------------------------------------------------- 落盘（先图后 json）
        self._state(f"{label}：存盘")
        npz_path = Path(captured.get("dir") or color_files[0].parent) / CLOUD_FILE
        cloud.save_npz(npz_path, info["xyz"], info["rgb"])
        # 每份采集都另存一份 PLY 副本（同数据同坐标系，直接拖进 CloudCompare/MeshLab 看）
        ply_path = npz_path.with_name(CLOUD_PLY_FILE)
        cloud.save_ply(ply_path, info["xyz"], info["rgb"],
                       comment="d405_handeye sample cloud (rgb_optical frame, meters)")
        copies: List[Tuple[Path, str]] = [(path, path.name) for path in color_files]
        copies += [(path, path.name) for path in depth_files]
        copies.append((npz_path, CLOUD_FILE))
        copies.append((ply_path, CLOUD_PLY_FILE))

        payload = {
            "index": int(index),
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": "manual",
            "frame": "rgb_optical",
            "flange_pose": [float(value) for value in pose_sdk] if pose_sdk else None,
            "flange_pose_display": units.pose_to_display(list(pose_sdk)) if pose_sdk else None,
            "flange_matrix": (transforms.pose_to_matrix(list(pose_sdk)).tolist()
                              if pose_sdk else None),
            "joint_deg": [float(value) for value in joints_sdk] if joints_sdk else None,
            "cloud": {
                "file": CLOUD_FILE,
                "ply_file": CLOUD_PLY_FILE,
                "points": int(info["points"]),
                "frame": info["frame"],
                "pixel_stride": int(self.settings.pixel_stride),
                "depth_range_m": [float(value) for value in self.settings.depth_range_m],
                "median_frames": len(depth_files),
                "extrinsics_source": info["extrinsics_source"],
                "color_lookup": info["color_lookup"],
                "depth_stats": info["depth_stats"],
            },
            "camera": {
                "backend": meta.get("backend"),
                "serial": meta.get("serial"),
                "device": meta.get("device"),
                "color": meta.get("color"),
                "color_intrinsics": meta.get("color_intrinsics"),
                "streams": meta.get("streams"),
                "depth_scale_m": meta.get("depth_scale_m"),
                "extrinsics": meta.get("extrinsics"),
            },
            "sdk_check_mm": check,
            "note": ("" if pose_sdk else
                     "没有位姿（机械臂未连接/读失败）：本样本只能单独看点云，不能参与拼接"),
        }
        if sequence is not None:
            sequence.gate()
            if not info["points"]:
                raise StitchError("未获得有效点云，请检查深度范围")
            payload.update(source="auto_waypoint", waypoint_index=number,
                           capture_checks=checks,
                           target_joint_deg=list(target), speed_percent=sequence.speed,
                           note=f"自动点位 {number}")
        try:
            folder = self.writer.save_sample(index, payload, copies)
        except Exception as exc:  # noqa: BLE001 - 写盘失败没得救
            raise StitchError(f"存盘失败：{exc}") from exc

        self._push_sample({
            "index": int(index), "status": "ok" if pose_sdk else "warn",
            "points": int(info["points"]), "pose": pose_sdk, "folder": str(folder),
            "message": payload["note"], "color_path": str(folder / color_files[0].name),
        })
        self._log("INFO", f"{label} 完成：{info['points']:,} 点"
                          f"（{info['color_lookup']} 取色 · 外参 {info['extrinsics_source']}）"
                          + (" · 位姿 " + units.format_pose(list(pose_sdk)).splitlines()[0]
                             if pose_sdk else " · **没有位姿**"))
        return {"index": int(index), "folder": folder, "cloud": info, "pose": pose_sdk,
                "color": color_files[0], "points": int(info["points"]), "sdk_check": check,
                "camera": payload["camera"]}

    # ---------------------------------------------------------------- 拼接
    def available_indices(self) -> List[int]:
        """会话里**能拼**的样本序号（表里可勾的那些）—— 便宜（只读 json，不读点云）。"""
        return [row["index"] for row in read_session_samples(self.writer.directory)
                if row["status"] == "ok"]

    def load_samples(self, indices: Optional[Sequence[int]] = None,
                     source: str = "raw") -> List[Dict]:
        """读会话里的样本（坏样本/无位姿样本跳过并 WARN）。

        :param indices: 只要这些**样本序号**（``None`` = 全部）——④页「参与」勾选列的过滤入口；
            没被勾的样本直接不读（连 npz 都不碰）
        :param source: ``"raw"`` = 原始云 ``cloud_00.npz``；``"lingbot"`` = 优化云
            ``lingbot_cloud_00.npz``（正常流程会先 :meth:`ensure_lingbot` 生成好）
        """
        wanted = None if indices is None else {int(value) for value in indices}
        wanted_source = "lingbot" if str(source).lower() == "lingbot" else "raw"
        skipped = 0
        samples: List[Dict] = []
        if not self.writer.samples_dir.exists():
            return samples
        for folder in sorted(self.writer.samples_dir.iterdir()):
            index = scan_index(folder)
            if index is None:
                continue
            if wanted is not None and int(index) not in wanted:
                skipped += 1
                continue
            try:
                payload = json.loads((folder / SAMPLE_PAYLOAD).read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001 - 半截样本不算数
                self._log("WARN", f"{folder.name}：{SAMPLE_PAYLOAD} 读不出来（半截样本？）—— 跳过")
                continue
            if not payload.get("flange_matrix"):
                self._log("WARN", f"{folder.name}：没有法兰位姿 —— 跳过（拼不了）")
                continue
            if not same_wrist_camera(self.writer.meta.get("camera"), payload.get("camera")):
                raise StitchError(f"{folder.name} 的相机与本拼接会话不一致，请检查样本来源")
            if wanted_source == "lingbot":
                npz = folder / lingbot.LINGBOT_CLOUD_FILE
            else:
                npz = folder / str((payload.get("cloud") or {}).get("file") or CLOUD_FILE)
            if not npz.exists():
                hint = "（先勾「LingBot 优化云」生成一次）" if wanted_source == "lingbot" else ""
                self._log("WARN", f"{folder.name}：点云文件 {npz.name} 不在 —— 跳过{hint}")
                continue
            try:
                data = cloud.load_npz(npz)
            except Exception as exc:  # noqa: BLE001
                self._log("WARN", f"{folder.name}：点云读不出来（{exc}）—— 跳过")
                continue
            samples.append({
                "name": folder.name,
                "index": int(scan_index(folder) or 0),
                "xyz": data["xyz"],
                "rgb": data.get("rgb"),
                "flange_matrix": payload["flange_matrix"],
                "flange_pose": payload.get("flange_pose"),
                "sdk_check_mm": payload.get("sdk_check_mm"),
                "source": wanted_source,
            })
        if skipped:
            self._log("INFO", f"只并入勾选的 {len(samples)} 个样本（未勾选 {skipped} 个不参与）")
        return samples

    # ---------------------------------------------------------------- LingBot 优化云
    def ensure_lingbot(self, indices: Optional[Sequence[int]] = None,
                       force: bool = False, device: Optional[str] = None) -> Dict:
        """给（勾选的）样本生成 LingBot 优化云；已有两件套的直接复用。

        失败**整批中断**并点名样本（不静默跳过：悄悄少拼一个样本，比报错难查得多；
        真有坏样本就在④页把它从「参与」里去勾掉再拼）。

        :returns: ``{"samples", "generated", "cached", "folders"}``
        """
        wanted = None if indices is None else {int(value) for value in indices}
        folders: List[Tuple[int, Path]] = []
        if self.writer.samples_dir.exists():
            for folder in sorted(self.writer.samples_dir.iterdir()):
                index = scan_index(folder)
                if index is None or (wanted is not None and int(index) not in wanted):
                    continue
                folders.append((int(index), folder))
        if not folders:
            raise StitchError("没有可生成的样本"
                              + ("：勾选的样本不在会话里？" if wanted is not None
                                 else "：会话里还没有样本"))

        ok, reason = lingbot.available()
        if not ok:
            raise StitchError(f"LingBot 不可用：{reason}")

        if not lingbot.model_loaded():
            self._state("LingBot：加载模型（首次约 15s，之后单帧约 2s）…")
        else:
            self._state(f"LingBot 深度优化：{len(folders)} 个样本 …")
        progress = self.on_progress
        counts = {"generated": 0, "cached": 0}
        for slot, (index, folder) in enumerate(folders, 1):
            if progress is not None:
                progress(int((slot - 1) * 100 / len(folders)),
                         f"LingBot 优化 {slot}/{len(folders)}：{folder.name}")
            try:
                selected_device = device or self.settings.lingbot_device
                info = lingbot.ensure_sample(folder, force=force, on_log=self._log,
                                             device=selected_device)
            except lingbot.LingbotError as exc:
                raise StitchError(f"{folder.name}：{exc}") from exc
            status = str(info.get("status") or "generated")
            counts[status] = counts.get(status, 0) + 1
            if status == "cached":
                self._log("INFO", f"{folder.name}：已有 LingBot 优化云"
                                  f"（{int(info.get('points') or 0):,} 点）—— 直接复用")
            else:
                self._log("INFO", f"{folder.name}：LingBot 优化完成（level="
                                  f"{info.get('resolution_level')} · {info.get('seconds')}s · "
                                  f"{int(info.get('points') or 0):,} 点）")
        if progress is not None:
            progress(100, "LingBot 优化就绪")
        self._log("INFO", f"LingBot 优化云就绪：{len(folders)} 个样本（新生成 "
                          f"{counts.get('generated', 0)} · 复用 {counts.get('cached', 0)}）")
        return {"samples": len(folders), "generated": counts.get("generated", 0),
                "cached": counts.get("cached", 0),
                "folders": {int(index): str(folder) for index, folder in folders}}

    def _check_handeye(self, handeye: Optional[cloud.Handeye]) -> None:
        if handeye is None:
            raise StitchError("没有手眼结果：先在④页选一个带 result.json 的会话")
        if not same_wrist_camera(self.writer.meta.get("camera"), handeye.camera):
            raise StitchError("所选手眼结果与本拼接会话的相机不一致，请在③求解并选择同一台相机的标定结果")

    def merge(self, handeye: Optional[cloud.Handeye],
              indices: Optional[Sequence[int]] = None, *,
              poses: Optional[Sequence] = None, source: str = "raw",
              voxel_m: Optional[float] = None,
              on_progress: Optional[Callable[[int, str], None]] = None,
              announce: bool = True) -> Dict:
        """把（勾选的）样本并到基座系 —— **纯内存**（不写盘、不动会话 meta）。

        ④页切换「LingBot 优化云」时用它重渲染：直接拼接重算 ``F_i · X``；配准拼接把
        上次 ICP 的 ``poses`` 传进来复用（不重跑 ICP）。落盘与 meta 记录归 :meth:`stitch_all`。

        :param poses: 逐样本 ``T_base←cam``（4×4）；``None`` = 按机械臂位姿 ``F_i · X``
        :param source: ``"raw"`` / ``"lingbot"``
        :param announce: 是否往步骤条发「拼接 k/N」状态（切换重渲染时可保持安静）
        """
        self._check_handeye(handeye)
        wanted_source = "lingbot" if str(source).lower() == "lingbot" else "raw"
        samples = self.load_samples(indices, source=wanted_source)
        if not samples:
            raise StitchError("没有可用的点云样本（位姿/点云缺一不可）"
                              + ("：勾选的样本不在会话里？" if indices is not None else ""))
        used = [int(item["index"]) for item in samples]
        total = len(self.available_indices())
        if announce:
            suffix = "（LingBot 优化云）" if wanted_source == "lingbot" else ""
            self._state(f"拼接 {len(used)}/{total} 个样本（T_base←cam = F_i · X）{suffix}")
        try:
            summary = cloud.stitch(samples, handeye.X, poses=poses,
                                   voxel_m=self.settings.voxel_m if voxel_m is None
                                   else float(voxel_m),
                                   on_progress=on_progress or self.on_progress,
                                   on_log=self._log)
        except cloud.CloudError as exc:
            raise StitchError(f"拼接失败：{exc}") from exc
        summary.update({
            "indices": used,
            "names": [str(item["name"]) for item in samples],
            "total_available": int(total),
            "saved": False,
            "cloud_source": wanted_source,
        })
        return summary

    def stitch_all(self, handeye: Optional[cloud.Handeye], *,
                   indices: Optional[Sequence[int]] = None, save: bool = True,
                   source: str = "raw",
                   on_progress: Optional[Callable[[int, str], None]] = None) -> Dict:
        """把（勾选的）样本按 ``T_base←cam = F_i · X`` 拼到基座系。

        :param indices: 只拼这些**样本序号**（``None`` = 会话里全部可用样本）
        :param save: ``False`` = 只在内存里算（④页试拼子集）：不建 ``stitched/``、不写盘；
            传 ``True`` 但只勾了一部分时也自动降为不落盘（免得子集结果盖掉整批结果）
        :param source: ``"raw"`` = 原始云；``"lingbot"`` = LingBot 优化云
            （缺的优化文件先自动生成，见 :meth:`ensure_lingbot`）
        """
        self._check_handeye(handeye)
        wanted_source = "lingbot" if str(source).lower() == "lingbot" else "raw"
        if wanted_source == "lingbot":
            self.ensure_lingbot(indices)

        self.writer.set_handeye(handeye)
        summary = self.merge(handeye, indices, source=wanted_source,
                             on_progress=on_progress)
        used = summary["indices"]
        total = summary["total_available"]
        summary["saved"] = bool(save) and len(used) >= total > 0

        if summary["saved"]:
            out_dir = self.writer.directory / "stitched"
            out_dir.mkdir(parents=True, exist_ok=True)
            cloud.save_npz(out_dir / "merged.npz", summary["xyz"], summary["rgb"],
                           summary["sample_ids"])
            record = {
                "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "session": self.writer.name,
                "frame": "base(robot)",
                "cloud_source": summary.get("cloud_source", "raw"),
                "handeye": {"path": str(handeye.path or ""), "session": handeye.session,
                            "main_label": handeye.main_label, "created": handeye.created},
                "settings": self.settings.to_dict(),
                "samples": {"indices": used, "names": summary["names"],
                            "count": len(used), "available": int(total)},
                "points": int(summary["points"]),
                "points_before_voxel": int(summary["points_before_voxel"]),
                "bbox_min_m": [float(value) for value in summary["bbox_min"]],
                "bbox_max_m": [float(value) for value in summary["bbox_max"]],
                "size_mm": [float(value) * 1000.0 for value in summary["size_m"]],
                "overlap": summary["overlap"],
                "per_sample": summary["per_sample"],
                "elapsed_s": summary["elapsed_s"],
                "files": {"merged_npz": "merged.npz"},
            }
            atomic_write_json(out_dir / "meta.json", record)
            self.writer.update_meta(last_stitch={
                "created": record["created"], "points": record["points"],
                "size_mm": record["size_mm"], "handeye": record["handeye"],
                "elapsed_s": record["elapsed_s"],
                "samples": record["samples"]})
            suffix = "（LingBot 优化云）" if wanted_source == "lingbot" else ""
            self._state(f"拼接完成：{summary['points']:,} 点{suffix}", "done")
        else:
            suffix = "（LingBot 优化云）" if wanted_source == "lingbot" else ""
            self._log("INFO", f"子集试拼（{len(used)}/{total} 个样本{suffix}）：只在内存里算，"
                              "没写 stitched/merged.npz（想存档就勾上全部可用样本再拼一次）")
            self._state(f"试拼完成：{summary['points']:,} 点（子集 {len(used)}/{total}，未落盘）",
                        "done")
        return summary

    def stitch_registered(self, handeye: Optional[cloud.Handeye], *, indices=None,
                          roi_mm=None, settings=None, source: str = "raw",
                          on_progress: Optional[Callable[[int, str], None]] = None,
                          on_pair: Optional[Callable[[Dict], None]] = None) -> Dict:
        """**配准拼接**：先用裁剪盒（ROI）裁出工件 → 多尺度 ICP + 位姿图精修位姿 → 再拼到基座系。

        对应 merge.py 的那套算法（多尺度 point-to-plane ICP + 位姿图全局优化），两处改动：
        用裁剪盒代替它的深度裁剪；初值用机械臂位姿 + 手眼 X。

        :param roi_mm: ④页裁剪盒 ``[[x0,y0,z0], [x1,y1,z1]]``（毫米，基座系）——**必给**
        :param settings: :class:`calib.register.RegisterSettings`（None = 用 config 默认）
        :param source: ``"raw"`` = 原始云；``"lingbot"`` = LingBot 优化云（缺的先生成）
        :param on_pair: 每条做了配准的边回调一次（含真实原因与配准前后贴合度）——
            主窗口用它把逐对结果同步打印到终端；``None`` = 不回调。
        :raises StitchError: 缺 open3d / 没给裁剪盒 / 样本不足 / 点太少 / 边全没配上
        """
        self._check_handeye(handeye)
        if roi_mm is None:
            raise StitchError("配准拼接：先在④页框一个**裁剪盒**——配准只用框里的点，"
                              "不框的话桌面/背景会把 ICP 带偏")
        wanted_source = "lingbot" if str(source).lower() == "lingbot" else "raw"
        if wanted_source == "lingbot":
            self.ensure_lingbot(indices)
        roi = ([float(value) / 1000.0 for value in roi_mm[0]],
               [float(value) / 1000.0 for value in roi_mm[1]])
        samples = self.load_samples(indices, source=wanted_source)
        if len(samples) < 2:
            raise StitchError(f"配准拼接至少要 2 个能拼的样本（现在 {len(samples)} 个）")
        used = [int(item["index"]) for item in samples]
        total = len(self.available_indices())
        settings = settings or register.RegisterSettings()
        # 进度出口：没有订阅者（如干跑/自检）时给个空函数，免得调 None
        progress = on_progress or self.on_progress or (lambda percent, text: None)

        suffix = " · LingBot 优化云" if wanted_source == "lingbot" else ""
        self._state(f"配准拼接 {len(used)}/{total} 个样本（裁剪盒 → ICP → 位姿图{suffix}）")
        self.writer.set_handeye(handeye)          # 只更新会话 meta 里的「用的哪份 X」
        self._log("INFO", f"配准参数：{settings.describe()}")
        try:
            report = register.register(samples, handeye.X, roi, settings=settings,
                                       on_progress=lambda percent, text:
                                       progress(int(percent * 0.7), text),
                                       on_log=self._log, on_pair=on_pair)
        except register.RegisterError as exc:
            raise StitchError(str(exc)) from exc

        try:
            summary = cloud.stitch(samples, handeye.X, poses=report["poses"],
                                   voxel_m=self.settings.voxel_m,
                                   on_progress=lambda percent, text:
                                   progress(70 + int(percent * 0.3), text),
                                   on_log=self._log)
        except cloud.CloudError as exc:
            raise StitchError(f"合并失败：{exc}") from exc

        summary.update({
            "indices": used,
            "names": [str(item["name"]) for item in samples],
            "total_available": int(total),
            "saved": False,
            "cloud_source": wanted_source,
            "registration": {
                "settings": settings.describe(),
                "algorithm": settings.algorithm,
                "roi_m": report["roi"],
                "edges": report["edges"],
                "dropped": report["dropped"],
                "corrections": report["corrections"],
                "isolated": report["isolated"],
                "median_mm": report["median_mm"],
                "median_deg": report["median_deg"],
                "overlap": report.get("overlap") or {},
                "points_per_sample": report["points_per_sample"],
                # 逐样本 ICP 精修位姿（T_base←cam）——④页切换点云来源时拿它重拼，不重跑 ICP
                "poses_m": [np.asarray(item, dtype=np.float64).reshape(4, 4).tolist()
                            for item in report["poses"]],
            },
        })
        source_note = " · LingBot 优化云" if wanted_source == "lingbot" else ""
        self._log("INFO", f"配准拼接（{len(used)}/{total} 个样本{source_note}）：只做内存合并，"
                          "不写 stitched/merged.npz 与 meta.json（内核层不落盘；"
                          "按样本着色的对比 PLY 由界面完成后自动存档）")
        self._state(f"配准拼接完成：{summary['points']:,} 点"
                    f"（{len(used)}/{total} 个样本 · 中位修正 "
                    f"{report['median_mm']:.2f}mm/{report['median_deg']:.3f}°）", "done")
        return summary

    # ---------------------------------------------------------------- 表格行
    @staticmethod
    def row_for(data: Dict, columns: int) -> List[str]:
        """④页样本表的一行（列定义见 ``ui/panels/stitch_panel.SAMPLE_COLUMNS``）。"""
        row = ["—"] * int(columns)
        row[0] = f"{int(data.get('index') or 0):03d}"
        row[1] = {"ok": "✔ 完成", "warn": "⚠ 无位姿", "fail": "✖ 失败"}.get(
            str(data.get("status") or "ok"), str(data.get("status") or ""))
        points = data.get("points")
        if points:
            row[2] = f"{int(points):,}"
        pose = data.get("pose")
        if pose:
            display = units.pose_to_display([float(value) for value in pose])
            for offset, value in enumerate(display):
                if 3 + offset < len(row):
                    row[3 + offset] = f"{value:+.1f}"
        if len(row) > 9:
            row[9] = str(data.get("message") or "")
        return row
