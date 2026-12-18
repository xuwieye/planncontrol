# -*- coding: utf-8 -*-
"""采集会话存盘（Qt-free）：``calib_data/session_YYYYmmdd_HHMMSS/``。

目录结构（docs/PLAN.md Phase D）::

    session_20260921_164012/
      meta.json                     # 板参数哈希 / 机器人 / 工具系 / 内参 / 采集设置 / 计数
      samples/
        pose_001/
          color_00.jpg … color_02.jpg
          overlay.jpg               # 检出叠加（给评审看的那张）
          pose.json                 # 位姿 + PnP 结果（**最后写**）

两条硬约定：

* **先图后 ``pose.json``**：``pose.json`` 是「这个样本有效」的唯一标志。
  反过来（先写 pose.json 再拷图）中途断电会留下「有位姿没图」的坏样本 ——
  求解阶段会拿它去 PnP，失败原因还很难看出来。残留的「有图无 pose.json」
  目录则明显是半截，重采即可。
* **原子写**：``*.json.tmp`` + :func:`os.replace`，不留半截 JSON ——
  求解页读会话时不会撞上 "Expecting value: line 1"。

样本 ``pose.json`` 的键（Phase E 求解页按这些键读）::

    index          样本序号（= 目录名里的 XXX，也是采集页表格里的 #）
    source         "auto" / "manual"
    flange_pose    基座←法兰 位姿 ``[x,y,z(m), rx,ry,rz(rad)]`` —— 手眼标定里的 F_i
    flange_matrix  同一个位姿的 4×4（避免求解页重复实现欧拉角约定）
    joint_deg      停稳后回读的 7 个关节角（°）
    T_cam_board    相机←板 ``4×4``（PnP 结果）—— 手眼标定里的 C_i
    board          PnP 指标：角点数 / 重投影 rms / 最远点 / 距离 / 最佳帧
    frames         本样本的图像文件名（相对样本目录）
    overlay        叠加图文件名
    attempts       每帧的检测摘要（排查「为什么这帧没选上」）
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import config
from camera import same_wrist_camera

#: 会话目录名前缀
SESSION_PREFIX = "session_"

#: 样本目录名前缀（``pose_001``）
SAMPLE_PREFIX = "pose_"


def atomic_write_json(path: Path, payload: Dict) -> None:
    """原子写 JSON：先写 ``.tmp`` 再 ``os.replace``（同目录内替换是原子的）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def sample_index(path: Path) -> Optional[int]:
    """从 ``pose_007`` 这样的目录名里取序号；不是样本目录返回 ``None``。"""
    name = Path(path).name
    if not name.startswith(SAMPLE_PREFIX):
        return None
    text = name[len(SAMPLE_PREFIX):]
    return int(text) if text.isdigit() else None


class SessionWriter:
    """一个采集会话的落盘器（在采集线程里调用，不做任何 Qt 操作）。

    :param root: 会话根目录（默认 ``config.DATA_ROOT = <工程>/calib_data``）
    :param name: 会话目录名；默认 ``session_<时间戳>``
    :param meta: 写进 ``meta.json`` 的初始内容（板参数 / 机器人 / 设置…）
    :param on_log: ``(level, message)`` 日志出口
    """

    def __init__(
        self,
        root=None,
        name: Optional[str] = None,
        meta: Optional[Dict] = None,
        on_log: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self.root = Path(root or config.DATA_ROOT)
        self.name = name or (SESSION_PREFIX + time.strftime("%Y%m%d_%H%M%S"))
        self.directory = self.root / self.name
        self.samples_dir = self.directory / "samples"
        self.samples_dir.mkdir(parents=True, exist_ok=True)

        self.on_log = on_log
        self.meta: Dict = dict(meta or {})
        self.meta.setdefault("session", self.name)
        self.meta.setdefault("created", time.strftime("%Y-%m-%d %H:%M:%S"))
        self.meta.setdefault("purpose", "eye-in-hand 手眼标定采集（相机装法兰 / 板固定）")
        self.meta.setdefault(
            "identity",
            "F_i = 基座←法兰（SDK pose，m/rad，已切零工具系）; "
            "C_i = 相机←板（PnP，m）; 解 T_cam_flange 使 C_i = F_i^-1 · T_base_cam^-1",
        )
        self.update_meta()

    # ================================================================ 日志
    def _log(self, level: str, message: str) -> None:
        if self.on_log is None:
            return
        try:
            self.on_log(level, message)
        except Exception:  # noqa: BLE001 - 日志通道坏了不能影响采集
            pass

    # ================================================================ meta
    def update_meta(self, **updates) -> Dict:
        """合并写回 ``meta.json``（带 ``updated`` 时间戳），返回当前内容。"""
        self.meta.update(updates)
        self.meta["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        atomic_write_json(self.directory / "meta.json", self.meta)
        return self.meta

    def set_camera(self, camera_meta: Optional[Dict]) -> None:
        """记录相机信息与内参（同一会话内不换分辨率；留档流变多时补记）。

        除了**彩色内参**（检出与 PnP 用的就是它），还抄下**留档流的几何**：
        各流内参、深度尺度、``depth→color`` 外参、派生品说明。不抄的话，以后想把
        深度/红外用起来（比如拿深度独立复核板位姿）就只能回 ``preview/`` 里找——
        而那是随时会被清掉的临时目录。

        留档流没开全（``enabled_streams`` 少于 ``config.CAMERA_SAVE_STREAMS``）时
        打一条 WARN 点名缺了哪路；之后某个样本留档流补上了（偶发降级恢复）会
        **补记**并打 INFO —— 免得 meta 永远停在「只开了彩色」、用户却全然不知
        （2026-09-22 的会话正是没有任何提示，才悄悄丢了全部深度/红外）。
        """
        if not camera_meta:
            return
        recorded = self.meta.get("camera") or {}
        if ((recorded or self.count_samples()) and not same_wrist_camera(recorded, camera_meta)):
            raise ValueError("相机与本标定会话不一致，请新建采集会话")
        if (recorded.get("backend") == config.GEMINI_BACKEND
                and recorded.get("color_intrinsics") != camera_meta.get("color_intrinsics")):
            raise ValueError("Gemini 336L 彩色内参发生变化，请按统一规格新建标定会话")
        streams = [str(name) for name in (camera_meta.get("enabled_streams") or [])]
        old_streams = [str(name) for name in (recorded.get("enabled_streams") or [])]
        # 已经记过：只有「同分辨率下留档流变多」才值得补记（降分辨率/变少都不改）
        upgraded = bool(recorded) and (
            recorded.get("color") == camera_meta.get("color")
            and set(old_streams) < set(streams))
        if recorded and not upgraded:
            return
        self.update_meta(camera={
            "backend": camera_meta.get("backend"),
            "device": camera_meta.get("device"),
            "serial": camera_meta.get("serial"),
            "firmware": camera_meta.get("firmware"),
            "color": camera_meta.get("color"),
            "color_intrinsics": camera_meta.get("color_intrinsics"),
            "streams": camera_meta.get("streams"),
            "enabled_streams": camera_meta.get("enabled_streams"),
            "depth_scale_m": camera_meta.get("depth_scale_m"),
            "extrinsics": camera_meta.get("extrinsics"),
            "derived": camera_meta.get("derived"),
            "note": camera_meta.get("note"),
        })
        intr = camera_meta.get("color_intrinsics") or {}
        size = camera_meta.get("color") or {}
        if intr and not upgraded:
            self._log("INFO", "会话内参已记录："
                              f"fx={float(intr.get('fx', 0)):.1f} fy={float(intr.get('fy', 0)):.1f} "
                              f"（{size.get('w', '?')}×{size.get('h', '?')}）"
                              " —— 内参与分辨率一一对应，整轮不要换档")
        if upgraded:
            self._log("INFO", "留档流补上来了：" + "/".join(old_streams or ["color"])
                              + " → " + "/".join(streams)
                              + "（从本样本起才有这些图；更早的样本补不回来）")
        elif streams:
            detail = ["各流内参"]
            if camera_meta.get("depth_scale_m"):
                detail.append("深度尺度")
            if camera_meta.get("extrinsics"):
                detail.append("depth→color 外参")
            if camera_meta.get("derived"):
                detail.append("派生品说明")
            requested = [str(name) for name in
                         (getattr(config, "CAMERA_SAVE_STREAMS", None) or ())]
            missing = [name for name in requested if name not in streams]
            if missing:
                # 别让「本来该留档、结果没开出来」悄悄溜过去：样本里不会有这些图，
                # 越早知道越省事 —— 现在重开一轮，比事后发现 20 个点位没有深度好
                self._log("WARN", f"本会话留档流没开全：缺 {'/'.join(missing)}"
                                  f"（只存下 {'/'.join(streams)}）——"
                                  "样本里不会有这些图；先查 USB 是否直连 3.0 口、"
                                  "相机是否被预览抢占，修好后重开会话重采")
            else:
                self._log("INFO", f"会话留档流：{'/'.join(streams)}（已记下"
                                  + "、".join(detail) + "）")

    def count_samples(self) -> int:
        """会话里已经有几个样本目录（含手动的）。"""
        if not self.samples_dir.exists():
            return 0
        return sum(1 for item in self.samples_dir.iterdir()
                   if item.is_dir() and sample_index(item) is not None)

    def next_index(self) -> int:
        """下一个可用样本序号（目录名里的 XXX，从 1 开始、跳过已占用的）。"""
        used = set()
        if self.samples_dir.exists():
            for item in self.samples_dir.iterdir():
                value = sample_index(item)
                if value is not None:
                    used.add(value)
        index = 1
        while index in used:
            index += 1
        return index

    def existing_poses(self) -> List[List[float]]:
        """会话里已有样本的法兰位姿（重跑/补采时给抽点去重用，避免撞点位）。"""
        poses: List[List[float]] = []
        if not self.samples_dir.exists():
            return poses
        for item in sorted(self.samples_dir.iterdir()):
            if sample_index(item) is None:
                continue
            try:
                data = json.loads((item / "pose.json").read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001 - 半截/损坏的样本直接跳过
                continue
            pose = data.get("flange_pose")
            if pose:
                poses.append([float(v) for v in pose])
        return poses

    # ================================================================ 样本
    def save_sample(
        self,
        index: int,
        payload: Dict,
        frames: Sequence[Path],
        overlay: Optional[Path] = None,
        extra: Optional[Dict[str, Sequence[Path]]] = None,
    ) -> Path:
        """把一个样本落盘，返回样本目录。

        :param index: 样本序号（写进 ``pose_XXX`` 与 ``pose.json.index``）
        :param payload: ``pose.json`` 的内容（位姿 / PnP / 指标…）
        :param frames: 原始彩色帧（从 ``preview/`` 临时目录拷进来，
            ``preview/`` 是可随手清空的目录，样本必须自带图）
        :param overlay: 检出叠加图（没有就不拷）
        :param extra: 额外流留档 ``{流名: [路径…]}``（当前是 depth / ir_left /
            ir_right），按 ``<流名>_XX.png`` 拷进来；拷贝清单写进 ``pose.json``
            的 ``extra_files``。**不参与解算**，纯留档。
        :raises OSError: 拷贝失败（磁盘满、源文件被删）—— 采集层会转成失败原因
        """
        folder = self.samples_dir / f"{SAMPLE_PREFIX}{int(index):03d}"
        folder.mkdir(parents=True, exist_ok=True)

        names: List[str] = []
        for order, source in enumerate(sorted(str(item) for item in frames)):
            source_path = Path(source)
            if not source_path.exists():
                raise OSError(f"帧文件不存在：{source_path}")
            target = folder / f"color_{order:02d}.jpg"
            shutil.copy2(source_path, target)
            names.append(target.name)

        extra_names: Dict[str, List[str]] = {}
        for stream, paths in (extra or {}).items():
            copied: List[str] = []
            for order, source in enumerate(sorted(str(item) for item in paths)):
                source_path = Path(source)
                if not source_path.exists():  # 缺一张留档图不算样本失败
                    continue
                target = folder / f"{stream}_{order:02d}{source_path.suffix or '.png'}"
                shutil.copy2(source_path, target)
                copied.append(target.name)
            if copied:
                extra_names[str(stream)] = copied

        overlay_name = ""
        if overlay is not None and Path(overlay).exists():
            shutil.copy2(Path(overlay), folder / "overlay.jpg")
            overlay_name = "overlay.jpg"

        data = dict(payload)
        data["index"] = int(index)
        data["frames"] = names
        data["extra_files"] = extra_names
        data["overlay"] = overlay_name
        data["files_written"] = time.strftime("%Y-%m-%d %H:%M:%S")
        # **最后一步**：pose.json 出现 = 这个样本有效（见模块 docstring）
        atomic_write_json(folder / "pose.json", data)
        return folder

    # ================================================================ 收尾
    def finish(self, status: str, counts: Optional[Dict] = None,
               extra: Optional[Dict] = None) -> Dict:
        """写收尾状态（``finished`` / ``aborted`` / ``failed``）。"""
        payload = {"status": status, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "counts": dict(counts or {}), "samples": self.count_samples()}
        if extra:
            payload.update(extra)
        return self.update_meta(session_result=payload)


def load_session_meta(directory) -> Dict:
    """读一个会话的 ``meta.json``（求解页用；读不到就给空 dict）。"""
    path = Path(directory) / "meta.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - 会话目录被手工改动过也不该崩
        return {}
