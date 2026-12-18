# -*- coding: utf-8 -*-
"""LingBot-Depth 深度优化（Qt-free）：把样本的深度精修后重建「RGB 光轴系」点云。

挂钩在哪：④页「点云视图」的「LingBot 优化云」复选框 —— 勾上后**显示与拼接**都改用优化云。
每个样本目录里落两个文件（**按需生成、已在就复用**；点云另附一份 PLY 副本给外部工具）::

    stitch_data/scan_xxx/samples/scan_001/
      lingbot_depth.png        # 优化深度：uint16 × depth_scale = 米（**彩色网格**，如 1280×720）
      lingbot_cloud_00.npz     # 由它建的 RGB 光轴系点云（xyz float32 米 + rgb uint8，同 cloud_00.npz）
      lingbot_cloud_00.ply     # 同内容 PLY 副本（相机原色，直接拖进 CloudCompare/MeshLab 看）

输入与原始云**同源**：彩色取 ``color_00.jpg``、深度取 ``depth_0*.png`` 的逐像素中位
（与采集建云用同一份中位图，见 :func:`calib.cloud.median_depth`），所以逐像素可比。
模型在彩色网格上推理。Gemini 深度用标定参数投影到彩色，历史 D405 样本沿用最近邻缩放。
输出按彩色内参与各自的畸变模型反投影，取色按彩色像素索引。

与上游推理示例的差异（有意为之）：

* 深度网格 = 彩色网格（不缩回深度分辨率）；点云用彩色内参反投影（那边是深度网格 + 小孔）；
* 16bit 存盘换算与那边一致（raw = 米 / depth_scale，超范围截断）；
* OOM 按阶梯降 ``resolution_level`` 重试（照那边的做法）；
* 无 xformers（Jetson/aarch64 没有轮子）时启用 **B=1 嵌套块旁路**：单样本时块对角注意力
  退化成普通注意力（数学等价、零损失），见 :func:`_ensure_batch1_nested_block`；
* 模型进程内**懒加载单例**：点一次勾选只付一次加载成本（首次 ~15s，之后单帧 ~1.4s）。

依赖 torch + mdm（工作区 ``lingbot-depth/`` 那份，可编辑安装；
权重下载走 <config.LINGBOT_HF_ENDPOINT> 镜像 —— 本机连不上 huggingface.co）。
缺依赖时 :func:`available` 给可执行的安装指引，界面把复选框回弹、不崩。
"""

from __future__ import annotations

import gc
import json
import os
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import config

# 权重下载/查询端点：本机（Orin）连不上 huggingface.co，默认按 config 走镜像。
# 必须在 **huggingface_hub 第一次被 import 之前**设置（HF_ENDPOINT 是模块导入时读取的）。
if str(getattr(config, "LINGBOT_HF_ENDPOINT", "") or "").strip():
    os.environ.setdefault("HF_ENDPOINT", str(config.LINGBOT_HF_ENDPOINT).strip())

from calib import cloud
from calib.dataset import atomic_write_json
from camera import OPENCV_DISTORTION

#: 优化深度文件名（样本目录内；彩色网格、uint16 × depth_scale = 米）
LINGBOT_DEPTH_FILE = "lingbot_depth.png"

#: 优化云文件名（样本目录内；RGB 光轴系，与 ``cloud_00.npz`` 同格式）
LINGBOT_CLOUD_FILE = "lingbot_cloud_00.npz"

#: 优化云的 PLY 副本（与 npz 同数据、同坐标系；相机原色，给外部工具直接看）
LINGBOT_PLY_FILE = "lingbot_cloud_00.ply"

#: ``scan.json`` 里的溯源块 key（生成后追加；旧样本没有也不影响）
SCAN_KEY = "lingbot"

#: 模型单例缓存（key = "模型@设备"）——进程内只加载一次
_MODEL_CACHE: Dict[str, object] = {}


class LingbotError(RuntimeError):
    """LingBot 链路错误（缺依赖 / 缺输入 / 推理失败 / 写盘失败）。"""


# ====================================================================== 依赖与模型
def available() -> Tuple[bool, str]:
    """torch / mdm 能不能 import（**不加载模型、不碰显存**）。

    :returns: ``(可用, 不可用原因——可直接显示给用户的安装指引)``
    """
    try:
        import torch  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - 缺依赖只报原因，绝不崩
        return False, (f"没装 torch（{exc}）—— 在 GUI 所用环境里装 torch/torchvision；"
                       "Orin 用 NVIDIA 的 Jetson 轮子，本机 Windows 直接 pip install")
    try:
        # 真导入子模块（不加载权重、不碰显存）。只测 ``import mdm`` 会漏判：mdm 在可编辑
        # 安装里是命名空间包，源码目录被删/挪走后 ``import mdm`` 仍会“成功”，直到用的时候
        # 才炸（2026-09-29 踩过：报 “No module named 'mdm.model'”）。
        from mdm.model.v2 import MDMModel  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return False, (f"mdm 不可用（{exc}）—— 在 GUI 所用环境里做可编辑安装："
                       "pip install -e <工作区路径>/lingbot-depth --no-deps"
                       "（--no-deps 必须加：否则它会把 torch 降到 2.6.0）")
    return True, ""


def model_loaded() -> bool:
    """模型是否已在进程内加载（④页用来决定提示"首次约 15s"还是"直接算"）。"""
    return bool(_MODEL_CACHE)


def _is_jetson() -> bool:
    """识别 Jetson，避免 ``auto`` 把大模型加载到共享内存 GPU。"""
    if Path("/etc/nv_tegra_release").is_file():
        return True
    try:
        model = Path("/proc/device-tree/model").read_text(
            encoding="utf-8", errors="ignore").replace("\x00", "").lower()
    except OSError:
        return False
    return "nvidia" in model and "jetson" in model


def _resolve_device(device: Optional[str], torch) -> str:
    """Use CPU for Jetson's implicit ``auto`` selection; CUDA remains explicit."""
    wanted = str(device or config.LINGBOT_DEVICE or "auto")
    if wanted != "auto":
        return wanted
    if _is_jetson():
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _infer_depth(model, image, depth, intrinsics, resolution_level: int,
                 *, on_log: Optional[Callable[[str, str], None]] = None):
    """Run one depth prediction without allocating autograd state."""
    import torch

    finished = threading.Event()
    started = time.monotonic()

    def report_elapsed():
        while not finished.wait(30.0):
            elapsed = time.monotonic() - started
            if on_log is not None:
                on_log("INFO", f"LingBot 推理仍在运行（已用时 {elapsed:.0f}s · "
                       f"device={getattr(model, 'device', 'unknown')} · "
                       f"level={resolution_level}）")

    reporter = threading.Thread(target=report_elapsed, name="lingbot-inference-status", daemon=True)
    if on_log is not None:
        on_log("INFO", f"LingBot 开始推理（device={getattr(model, 'device', 'unknown')} · "
               f"level={resolution_level}）")
        reporter.start()
    try:
        with torch.inference_mode():
            return model.infer(image, depth_in=depth, intrinsics=intrinsics,
                               resolution_level=resolution_level)
    finally:
        finished.set()
        if reporter.is_alive():
            reporter.join(timeout=1.0)


def _resolution_level(requested: Optional[int], device_type: str) -> int:
    """Keep GPU quality settings and use the configured lower Jetson CPU budget."""
    if requested is not None:
        value = requested
    elif _is_jetson() and device_type == "cpu":
        value = getattr(config, "LINGBOT_JETSON_CPU_RESOLUTION_LEVEL", 3)
    else:
        value = config.LINGBOT_RESOLUTION_LEVEL
    return min(9, max(1, int(value)))


def _ensure_batch1_nested_block(*, on_log: Optional[Callable[[str, str], None]] = None) -> bool:
    """无 xformers 时给 ``NestedTensorBlock`` 装 **B=1 旁路**（aarch64 装不了 xformers）。

    depth-mask 路径把每个样本包成列表送进 Block（上游为「跨样本块对角注意力」而设，
    依赖 xformers 的 ``memory_efficient_attention``）。我们永远单样本（B=1）——
    此时块对角注意力**退化成一条普通注意力**，数学等价、零损失，所以直接拆包走
    ``Block.forward``；B>1 或带随机深度的训练模式保持原行为（仍报错，不掩盖问题）。
    只在**内存里改类**，不动上游源码（Repo 可随时更新/重克隆）。

    :returns: 是否装了旁路（False = 有 xformers / 结构不匹配，没动）
    """
    try:
        from mdm.model.dinov2_rgbd.layers import block as block_mod
    except Exception:  # noqa: BLE001 - 上游结构变了解放弃，别把链路搞崩
        return False
    if getattr(block_mod, "XFORMERS_AVAILABLE", False):
        return False  # 有 xformers 就走上游原路径
    cls = block_mod.NestedTensorBlock
    if getattr(cls.forward, "_batch1_splice", False):
        return False  # 已装过（保险，正常只会走一次）
    original = cls.forward

    def forward(self, x_or_x_list):
        # 只有「单样本 + eval」才展开：单样本时块对角注意力 = 一条完整序列的普通注意力，
        # 数学上没有任何差别（drop-path 等随机路径 eval 下本来就不参与）；
        # B>1 / 训练模式保持上游行为（仍会报错，不掩盖问题）。
        if (isinstance(x_or_x_list, list) and len(x_or_x_list) == 1
                and not self.training):
            return [block_mod.Block.forward(self, x_or_x_list[0])]
        return original(self, x_or_x_list)

    forward._batch1_splice = True  # type: ignore[attr-defined]
    cls.forward = forward
    if on_log is not None:
        on_log("INFO", "LingBot：未装 xformers（aarch64 无轮子）→ 启用 B=1 嵌套块旁路"
                       "（单样本时与上游原路径数学等价）")
    return True


def get_model(*, on_log: Optional[Callable[[str, str], None]] = None,
              device: Optional[str] = None):
    """懒加载 ``MDMModel``（进程内单例）；首次 ~15s，之后直接复用。

    :param device: ``auto`` / ``cuda`` / ``cpu``（默认取 :data:`config.LINGBOT_DEVICE`）
    """
    import torch
    from mdm.model.v2 import MDMModel

    wanted = _resolve_device(device, torch)
    key = f"{config.LINGBOT_MODEL}@{wanted}"
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached

    if wanted == "cuda":
        # 少一点碎片化 —— 8GB 卡上少几次冤OOM。新 torch（2.14）用
        # ``torch._C._accelerator_setAllocatorSettings``；旧版只有 ``cuda.memory._set_allocator_settings``
        # （调它会打弃用警告）；两个都没有就跳过，绝不把加载弄崩。
        for setter in (getattr(torch._C, "_accelerator_setAllocatorSettings", None),
                       getattr(torch.cuda.memory, "_set_allocator_settings", None)):
            if setter is None:
                continue
            try:
                setter("expandable_segments:True")
                break
            except Exception:  # noqa: BLE001
                continue

    _ensure_batch1_nested_block(on_log=on_log)
    started = time.monotonic()
    model = MDMModel.from_pretrained(str(config.LINGBOT_MODEL)).to(torch.device(wanted))
    model.eval()   # 推理模式：关掉任何 dropout/随机路径
    _MODEL_CACHE[key] = model
    if on_log is not None:
        on_log("INFO", f"LingBot 模型已加载（{wanted} · {time.monotonic() - started:.1f}s）："
                       f"{config.LINGBOT_MODEL}")
    return model


# ====================================================================== 样本状态
def status_of(sample_dir) -> str:
    """``"ok"``（两件套都在）/ ``"partial"``（缺一件）/ ``"missing"`` —— 只看文件，很快。"""
    folder = Path(sample_dir)
    depth_ok = (folder / LINGBOT_DEPTH_FILE).exists()
    cloud_ok = (folder / LINGBOT_CLOUD_FILE).exists()
    if depth_ok and cloud_ok:
        return "ok"
    return "partial" if (depth_ok or cloud_ok) else "missing"


def load_cloud(sample_dir) -> Dict:
    """读样本的优化云（``{"xyz", "rgb"}``，RGB 光轴系、米）；文件不在抛 :class:`LingbotError`。"""
    path = Path(sample_dir) / LINGBOT_CLOUD_FILE
    if not path.exists():
        raise LingbotError(f"优化云文件不在：{path}（先勾选「LingBot 优化云」生成一次）")
    return cloud.load_npz(path)


def ensure_sample(sample_dir, *, force: bool = False,
                  on_log: Optional[Callable[[str, str], None]] = None,
                  device: Optional[str] = None,
                  resolution_level: Optional[int] = None) -> Dict:
    """已有两件套 → 直接复用（不加载模型）；缺 → 现场生成。``force=True`` 强制重算。"""
    return refine_sample(sample_dir, overwrite=bool(force), on_log=on_log,
                         device=device, resolution_level=resolution_level)


# ====================================================================== 生成
def refine_sample(sample_dir, *, overwrite: bool = False,
                  on_log: Optional[Callable[[str, str], None]] = None,
                  device: Optional[str] = None,
                  resolution_level: Optional[int] = None,
                  model=None) -> Dict:
    """给一个样本生成「优化深度 + 优化云」（或复用已有）。

    流程：读 ``scan.json`` 相机几何 → 深度中位 → 彩色网格上推理 → 存 ``lingbot_depth.png``
    → 彩色内参反投影 + 同网格取色 → 存 ``lingbot_cloud_00.npz`` → ``scan.json`` 记溯源块。

    :param model: 只给自检/干跑用（注入假模型）；正常传 ``None`` 走进程内单例
    :raises LingbotError: 缺依赖 / 缺输入 / 推理失败 / 写盘失败（消息可直接显示）
    """
    folder = Path(sample_dir)
    if not overwrite and status_of(folder) == "ok":
        block = (_read_json(folder / "scan.json") or {}).get(SCAN_KEY) or {}
        return {"status": "cached", "folder": str(folder),
                "points": int(block.get("points") or 0), "seconds": 0.0,
                "depth_file": LINGBOT_DEPTH_FILE, "cloud_file": LINGBOT_CLOUD_FILE,
                "ply_file": LINGBOT_PLY_FILE,
                "resolution_level": int(block.get("resolution_level") or 0),
                "depth_stats": dict(block.get("depth_stats") or {})}

    ok, reason = available()
    if not ok:
        raise LingbotError(reason)

    import cv2
    import torch

    started = time.monotonic()
    scan, camera, colors, depths = _load_sample_inputs(folder, on_log=on_log)

    # ---------------------------------------------------------- 输入（与原始云同源）
    median = cloud.median_depth(depths)          # depth_0*.png 的逐像素中位

    color_bgr = cv2.imread(str(colors[0]), cv2.IMREAD_COLOR)
    if color_bgr is None:
        raise LingbotError(f"{cloud.IMAGE_ERROR}（彩色）：{colors[0]}")
    height, width = color_bgr.shape[:2]
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)

    intr = _color_intrinsics(camera, width, height, on_log=on_log)
    scale = float(camera.get("depth_scale_m") or 0.0)
    if intr.get("model") == OPENCV_DISTORTION:
        depth_m = _gemini_color_depth(median, camera, intr, width, height)
    else:
        if scale <= 0:
            scale = float(cloud.DEFAULT_DEPTH_SCALE_M)
            if on_log is not None:
                on_log("WARN", f"会话里没记 depth_scale_m，按 D405 常见值 {scale:g} m/单位算"
                               "（数值可能差 10 倍，请核对）")
        depth_m = median.astype(np.float32) * np.float32(scale)
        if depth_m.shape != (height, width):
            if on_log is not None:
                on_log("INFO", f"深度 {depth_m.shape[1]}x{depth_m.shape[0]} ≠ 彩色 "
                               f"{width}x{height} → 最近邻放大到彩色网格（模型输入口径）")
            depth_m = cv2.resize(depth_m, (width, height), interpolation=cv2.INTER_NEAREST)

    # ---------------------------------------------------------- 推理（OOM 阶梯降级）
    mdl = model if model is not None else get_model(on_log=on_log, device=device)
    torch_device = mdl.device
    image_t = torch.from_numpy(color_rgb.astype(np.float32)
                               * np.float32(1.0 / 255.0))
    image_t = image_t.permute(2, 0, 1).unsqueeze(0).to(torch_device)
    depth_t = torch.from_numpy(depth_m).unsqueeze(0).to(torch_device)
    intr_t = _intrinsics_tensor(intr, width, height, torch_device)

    base_level = _resolution_level(resolution_level, torch_device.type)
    levels = [base_level] + [level for level in
                             (base_level - 2, base_level - 4, base_level - 6) if level >= 1]
    output = None
    level_used = base_level
    for attempt, level in enumerate(levels):
        try:
            output = _infer_depth(mdl, image_t, depth_t, intr_t, level, on_log=on_log)
            level_used = level
            break
        except Exception as exc:  # noqa: BLE001 - 先判是不是可重试的显存类错误
            if attempt == len(levels) - 1 or not _is_oom(exc):
                raise LingbotError(f"{folder.name}：LingBot 推理失败（level={level}）："
                                   f"{exc}") from exc
            if on_log is not None:
                on_log("WARN", f"{folder.name}：{type(exc).__name__}（level={level}）"
                               f"→ 清显存后降到 level={levels[attempt + 1]} 重试")
            gc.collect()
            if torch_device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            time.sleep(2.0)
    if output is None or output.get("depth") is None:
        raise LingbotError(f"{folder.name}：LingBot 没有返回深度（mask 全 0？）")

    pred = output["depth"].detach().float().cpu().numpy().squeeze()
    del output, image_t, depth_t, intr_t

    # ---------------------------------------------------------- 存深度（uint16 × depth_scale）
    pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
    pred[pred < 0.0] = 0.0
    clipped = int((pred / scale > 65535.0).sum())
    raw = np.clip(np.round(pred / scale), 0, 65535).astype(np.uint16)
    depth_path = folder / LINGBOT_DEPTH_FILE
    tmp_path = depth_path.with_name(depth_path.name + ".tmp.png")
    if not cv2.imwrite(str(tmp_path), raw):
        raise LingbotError(f"写不了深度图：{tmp_path}")
    tmp_path.replace(depth_path)

    # ---------------------------------------------------------- 建云（彩色内参 + SDK 反投影）
    stride, depth_range = _cloud_params(scan)
    xyz, uv = _deproject_color_grid(pred, intr, stride=stride,
                                    depth_range_m=depth_range, on_log=on_log)
    if xyz.shape[0] == 0:
        raise LingbotError(f"{folder.name}：优化深度按范围 {depth_range} 过滤后一个点都不剩"
                           "（深度范围填错？）")
    rgb = cloud.sample_colors(uv, np.ones(uv.shape[0], dtype=bool), color_bgr)
    cloud.save_npz(folder / LINGBOT_CLOUD_FILE, xyz, rgb)
    cloud.save_ply(folder / LINGBOT_PLY_FILE, xyz, rgb,
                   comment="d405_handeye lingbot cloud (rgb_optical frame, meters)")

    # ---------------------------------------------------------- 溯源（atomic 重写 scan.json）
    valid = pred[pred > 0.0]
    seconds = time.monotonic() - started
    block = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": str(config.LINGBOT_MODEL),
        "device": str(torch_device),
        "resolution_level": int(level_used),
        "depth_file": LINGBOT_DEPTH_FILE,
        "cloud_file": LINGBOT_CLOUD_FILE,
        "ply_file": LINGBOT_PLY_FILE,
        "frame": "rgb_optical",
        "depth_frame": "color",
        "depth_grid": [int(width), int(height)],
        "pixel_stride": int(stride),
        "depth_range_m": [float(value) for value in depth_range],
        "points": int(xyz.shape[0]),
        "clipped": int(clipped),
        "seconds": round(float(seconds), 2),
        "depth_stats": {
            "min_m": float(valid.min()), "median_m": float(np.median(valid)),
            "max_m": float(valid.max()),
            "valid_fraction": round(float(valid.size) / max(1, pred.size), 4),
        },
        "note": "由 calib/lingbot.py 生成：深度=color 网格上的模型输出，"
                "点云按彩色内参及畸变模型反投影（RGB 光轴系，与 cloud_00.npz 同系）",
    }
    scan_path = folder / "scan.json"
    payload = _read_json(scan_path)
    if payload:
        payload[SCAN_KEY] = block
        atomic_write_json(scan_path, payload)

    return {"status": "generated", "folder": str(folder),
            "points": int(xyz.shape[0]), "seconds": round(float(seconds), 2),
            "depth_file": LINGBOT_DEPTH_FILE, "cloud_file": LINGBOT_CLOUD_FILE,
            "ply_file": LINGBOT_PLY_FILE,
            "resolution_level": int(level_used), "depth_stats": block["depth_stats"]}


# ====================================================================== 内部
def _read_json(path) -> Optional[Dict]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - 读不出来返回 None（调用方决定怎么兜底）
        return None


def _load_sample_inputs(folder: Path, on_log=None):
    """读一个样本的 ``(scan.json, camera 块, 彩色帧路径列表, 深度帧路径列表)``。

    ``camera`` 优先取样本 ``scan.json``（每个样本自足），旧样本没记时退回会话 ``meta.json``。
    """
    if not folder.is_dir():
        raise LingbotError(f"样本目录不存在：{folder}")
    scan = _read_json(folder / "scan.json") or {}
    camera = dict(scan.get("camera") or {})
    if not camera:
        session_meta = _read_json(folder.parent.parent / "meta.json") or {}
        camera = dict(session_meta.get("camera") or {})
        if camera and on_log is not None:
            on_log("INFO", "scan.json 没记相机几何 → 用会话 meta.json 里的（旧样本）")
    if not camera:
        raise LingbotError(f"{folder.name}：scan.json / meta.json 里都没有相机几何")
    colors = sorted(folder.glob("color_*.jpg")) or sorted(folder.glob("color_*"))
    depths = sorted(folder.glob("depth_*.png")) or sorted(folder.glob("depth_*"))
    if not colors:
        raise LingbotError(f"{folder.name}：找不到彩色帧（color_00.jpg）")
    if not depths:
        raise LingbotError(f"{folder.name}：找不到深度帧（depth_00.png …）")
    return scan, camera, colors, depths


def _color_intrinsics(camera: Dict, width: int, height: int,
                      on_log=None) -> Dict:
    """取彩色内参并把尺寸对齐到实际彩色图（缺 w/h 补上；不一致按比例缩放）。

    返回的 dict 可直接给 :func:`calib.cloud.rs_intrinsics` 用（SDK 反投影/投影的入参），
    也供 :func:`_intrinsics_tensor` 做归一化。
    """
    intr = dict(((camera.get("streams") or {}).get("color")
                 or camera.get("color_intrinsics") or {}))
    if not intr:
        raise LingbotError("会话/样本里没有彩色内参（streams.color）—— "
                           "这多半是旧格式会话，先在④页重新采一个样本")

    def pick(*keys):
        for key in keys:
            value = intr.get(key)
            if value is not None:
                return float(value)
        return None

    size = camera.get("color") or {}
    ref_w = int(pick("w") or size.get("w") or 0)
    ref_h = int(pick("h") or size.get("h") or 0)
    if ref_w > 0 and ref_h > 0 and (ref_w != width or ref_h != height):
        scale_x, scale_y = width / float(ref_w), height / float(ref_h)
        for key, factor in (("fx", scale_x), ("ppx", scale_x), ("cx", scale_x),
                            ("fy", scale_y), ("ppy", scale_y), ("cy", scale_y)):
            value = pick(key)
            if value is not None:
                intr[key] = value * factor
        if on_log is not None:
            on_log("INFO", f"彩色内参从 {ref_w}x{ref_h} 缩放到实际帧 {width}x{height}")

    fx, fy = pick("fx"), pick("fy")
    cx = pick("ppx", "cx")
    cy = pick("ppy", "cy")
    if not fx or not fy or cx is None or cy is None:
        raise LingbotError("彩色内参不完整（缺 fx/fy/ppx/ppy）")
    intr.update({"fx": fx, "fy": fy, "ppx": cx, "ppy": cy, "w": int(width), "h": int(height)})
    return intr


def _gemini_color_depth(median, camera: Dict, color: Dict, width: int, height: int) -> np.ndarray:
    """将原始深度映射到有畸变的彩色图，重合像素保留离相机最近的深度。"""
    matrix = cloud.depth_to_color_matrix(camera.get("extrinsics"))
    depth = (camera.get("streams") or {}).get("depth") or {}
    if matrix is None or depth.get("model") != OPENCV_DISTORTION:
        raise LingbotError("Gemini 336L 样本缺少深度内参或深度到彩色外参")
    try:
        xyz, _ = cloud.depth_points(median, depth, camera.get("depth_scale_m"))
    except cloud.CloudError as exc:
        raise LingbotError(str(exc)) from exc
    xyz = cloud.transform(xyz, matrix)
    uv, valid, _ = cloud.project_to_color(xyz, color)
    u, v = np.rint(uv[valid]).astype(np.int64).T
    keep = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    if not keep.any():
        raise LingbotError("Gemini 336L 深度未能投影到彩色画面")
    grid = np.full((height, width), np.inf, dtype=np.float32)
    np.minimum.at(grid, (v[keep], u[keep]), xyz[valid, 2][keep])
    grid[~np.isfinite(grid)] = 0.0
    return grid


def _cloud_params(scan: Dict) -> Tuple[int, Sequence[float]]:
    """样本建云参数（与原始 ``cloud_00.npz`` 对齐：像素步长、深度范围）。"""
    info = dict(scan.get("cloud") or {})
    stride = max(1, int(info.get("pixel_stride") or config.STITCH_PIXEL_STRIDE))
    depth_range = info.get("depth_range_m") or tuple(config.STITCH_DEPTH_RANGE_M)
    return stride, tuple(float(value) for value in list(depth_range)[:2])


def _intrinsics_tensor(intrinsics: Dict, width: int, height: int, device):
    """归一化内参张量 ``(1,3,3)``：模型要 ``fx/W`` 那种形式（与上游推理脚本一致）。"""
    import torch

    matrix = np.array([[float(intrinsics["fx"]), 0.0, float(intrinsics["ppx"])],
                       [0.0, float(intrinsics["fy"]), float(intrinsics["ppy"])],
                       [0.0, 0.0, 1.0]], dtype=np.float32)
    matrix[0] /= float(width)    # fx, cx
    matrix[1] /= float(height)   # fy, cy
    return torch.from_numpy(matrix).unsqueeze(0).to(device)


def _deproject_color_grid(depth_m: np.ndarray, intrinsics: Dict, *, stride: int,
                          depth_range_m: Optional[Sequence[float]], on_log=None
                          ) -> Tuple[np.ndarray, np.ndarray]:
    """彩色网格深度（米，H×W）→ RGB 光轴系点（N,3）+ 像素坐标（N,2）。

    去畸变反投影走 SDK ``rs2_deproject_pixel_to_point``（认得 ``inverse_brown_conrady``，
    与建云取色用的投影**同一个模型**，来回自洽）；SDK 不可用时退回小孔模型并 WARN ——
    彩色畸变在 1280×720 角落与纯小孔差 ~40px，退回只是不让功能挂掉，精度要自己心里有数。
    """
    depth_m = np.asarray(depth_m, dtype=np.float64)
    step = max(1, int(stride))
    sampled = depth_m[::step, ::step]
    rows, columns = np.mgrid[0:sampled.shape[0], 0:sampled.shape[1]]
    u = (columns * step).astype(np.float64).ravel()
    v = (rows * step).astype(np.float64).ravel()
    z = sampled.ravel()

    valid = np.isfinite(z) & (z > 0.0)
    if depth_range_m:
        low, high = float(depth_range_m[0]), float(depth_range_m[1])
        valid &= (z >= low) & (z <= high)
    u, v, z = u[valid], v[valid], z[valid]
    empty = (np.zeros((0, 3), dtype=np.float64), np.zeros((0, 2), dtype=np.float64))
    if z.size == 0:
        return empty

    if intrinsics.get("model") == OPENCV_DISTORTION:
        uv = np.column_stack((u, v))
        return cloud.deproject_opencv(uv, z, intrinsics), uv

    restored = cloud.rs_intrinsics(dict(intrinsics))
    if restored is not None:
        import pyrealsense2 as rs

        points: List = []
        keep_u: List[float] = []
        keep_v: List[float] = []
        for uu, vv, zz in zip(u.tolist(), v.tolist(), z.tolist()):
            try:
                point = rs.rs2_deproject_pixel_to_point(restored, [uu, vv], zz)
            except Exception:  # noqa: BLE001 - 个别像素 SDK 算不出来就丢
                continue
            if point is None:
                continue
            points.append(point)
            keep_u.append(uu)
            keep_v.append(vv)
        if not points:  # pragma: no cover - 正常数据到不了这里
            return empty
        return (np.asarray(points, dtype=np.float64).reshape(-1, 3),
                np.column_stack([np.asarray(keep_u, dtype=np.float64),
                                 np.asarray(keep_v, dtype=np.float64)]))

    if on_log is not None:
        on_log("WARN", "SDK/内参不全：优化云按小孔模型反投影彩色网格深度 —— "
                       "彩色畸变在画面角落会留残差（建议查 pyrealsense2 是否可用）")
    fx, fy = float(intrinsics["fx"]), float(intrinsics["fy"])
    cx, cy = float(intrinsics["ppx"]), float(intrinsics["ppy"])
    xyz = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], axis=1)
    return xyz, np.column_stack([u, v])


def _is_oom(exc: BaseException) -> bool:
    """可重试的显存/内存类错误（照 inference_D405_folder.py 的判据，放宽到不依赖 torch）。"""
    message = str(exc).lower()
    return ("out of memory" in message or "insufficient memory" in message
            or "unable to allocate" in message or "cuda error" in message)
