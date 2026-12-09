# -*- coding: utf-8 -*-
"""自检：④页「LingBot 优化云」链路（**stub 模型**干跑，不需要真权重；需 torch 建张量）。

跑法（在 d405_handeye 目录）::

    python tools/selftest_lingbot.py            # stub 干跑（秒级；真模型/权重都不需要）
    python tools/selftest_lingbot.py --real     # 用**真模型**跑一个真样本（首次 ~15s + 单帧 ~2s）

为什么要有它：这条链路把「彩色网格上的优化深度」反投影回 **RGB 光轴系点云**，
再经 ``T_base←cam = F_i · X`` 进拼接 —— 错了不会崩，只会「拼出来差一点点」。
stub 干跑用解析场景把三件事钉死：

1. **输入口径**：深度中位 → 彩色网格（不一致时 nearest 放大）、内参归一化（fx/W 那种）、
   图像张量形状 (1,3,H,W)、(1,H,W)；
2. **几何**：彩色网格深度用彩色内参 + SDK 反投影后，点必须落回解析平面（倾斜平面——
   正交平面测不出内参错误，所有点都会“恰好”落在平面上）；
3. **链路**：`ensure_lingbot` 的缓存语义（第二次直接复用）、`load_samples(source="lingbot")`、
   `merge()` 用上次位姿重拼（= 直接拼接的秒切路径）、`stitch_all(source="lingbot")` 落盘时
   ``stitched/meta.json`` 记 ``cloud_source``、``scan.json`` 的 lingbot 溯源块。

``--real`` 是端到端冒烟（会真写优化文件到样本目录）：建议先拿
``stitch_data/scan_*/samples/scan_001`` 这种真样本跑一次，看点数/耗时/深度范围是否合理。

全部通过退出码 0；任一失败退出码 1；依赖缺失（没 torch）打印 SKIP 并以 0 退出。
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for path in (str(ROOT), str(ROOT / "tools")):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np  # noqa: E402

import config  # noqa: E402
import selftest_stitch as fxi  # noqa: E402 - 复用合成场景（FakeScene / 平面 / 位姿）
from calib import cloud, lingbot  # noqa: E402
from calib.stitch import (CLOUD_FILE, SAMPLE_PAYLOAD, ScanWriter,  # noqa: E402
                          StitchRunner, StitchSettings)
from utils import transforms  # noqa: E402

_RESULTS: list = []

#: 测试用的手眼 X（与其它自检同一个值，量级贴近真机残差）
X_REF = transforms.pose_to_matrix([0.0082, -0.0039, 0.0208, 0.0076, 0.0188, 3.0175])

DEPTH_SCALE = 0.0001          # 与 D405 真机同量级（1e-4 m/单位）


def check(name: str, ok: bool, detail: str = "") -> None:
    _RESULTS.append((name, bool(ok)))
    print(f"  [{'OK  ' if ok else 'FAIL'}] {name}"
          + (f"\n         → {detail}" if detail and not ok else ""))


# ====================================================================== stub 模型
class StubModel:
    """假 MDMModel：输出 = 输入深度（恒等）。

    记录每次调用的实参（形状 / 归一化内参 / resolution_level），用来断言输入口径。
    """

    def __init__(self) -> None:
        import torch

        self.device = torch.device("cpu")
        self.calls: list = []

    def infer(self, image, depth_in=None, intrinsics=None, resolution_level=9):
        self.calls.append({
            "level": int(resolution_level),
            "image_shape": tuple(image.shape),
            "depth_shape": tuple(depth_in.shape),
            "intrinsics": intrinsics.detach().cpu().numpy().copy(),
            "depth_m": float(depth_in.detach().cpu().numpy().mean()),
        })
        return {"depth": depth_in.clone().detach()}


def patch_lingbot(stub: StubModel) -> None:
    """把模块里的模型/依赖探测换成 stub（进程内自检专用）。"""
    lingbot.get_model = lambda **kwargs: stub          # type: ignore[assignment]
    lingbot.available = lambda: (True, "")             # type: ignore[assignment]
    lingbot.model_loaded = lambda: True                # type: ignore[assignment]


# ====================================================================== 合成样本
def build_sample(sample_dir: Path, *, stride: int = 2, depth_size=None,
                 base_from_cam=None, flange=None, write_scan: bool = True) -> dict:
    """造一个「像真会话采出来」的样本目录（3 帧深度 + 彩色 + scan.json）。

    :param depth_size: 深度网格 ``(w, h)``；与彩色不一致时测「nearest 放大」路径
    """
    import cv2

    sample_dir.mkdir(parents=True, exist_ok=True)
    scene = fxi.FakeScene(width=640, height=360, fx=400.0, fy=400.0)
    # 10° 偏航：让平面**不垂直**于光轴（正交平面测不出内参错误 —— 所有点都会恰好落上去）
    pose = (fxi.camera_pose_looking_at(0.45) if base_from_cam is None else base_from_cam) \
        @ fxi.delta_pose(0.0, 0.0, 10.0)

    cv2.imwrite(str(sample_dir / "color_00.jpg"), scene.render_color(pose))
    rng = np.random.default_rng(7)
    for index in range(3):
        depth = scene.render_depth(pose, DEPTH_SCALE).astype(np.float64)
        depth += rng.normal(0.0, 0.3, depth.shape)          # 0.3 单位 = 0.03mm 抖动
        if depth_size is not None and (depth.shape != (depth_size[1], depth_size[0])):
            depth = cv2.resize(depth, (int(depth_size[0]), int(depth_size[1])),
                               interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(sample_dir / f"depth_{index:02d}.png"),
                    np.clip(depth, 0, 65535).astype(np.uint16))

    intr = scene.intrinsics()
    depth_intr = dict(intr)
    if depth_size is not None and (depth_size[0], depth_size[1]) != (scene.width, scene.height):
        scale_x = depth_size[0] / scene.width
        scale_y = depth_size[1] / scene.height
        depth_intr = dict(intr)
        for key, factor in (("fx", scale_x), ("ppx", scale_x), ("fy", scale_y), ("ppy", scale_y)):
            depth_intr[key] = float(intr[key]) * factor
        depth_intr["w"], depth_intr["h"] = int(depth_size[0]), int(depth_size[1])

    camera = {
        "color": {"w": scene.width, "h": scene.height},
        "color_intrinsics": {key: intr[key] for key in
                             ("fx", "fy", "ppx", "ppy", "model", "coeffs")},
        "streams": {"color": dict(intr), "depth": depth_intr},
        "depth_scale_m": DEPTH_SCALE,
    }
    scan = {
        "index": 1,
        "created": "2026-09-28 10:00:00",
        "frame": "rgb_optical",
        "flange_pose": None,
        "flange_matrix": (flange if flange is not None else np.eye(4)).tolist(),
        "cloud": {"file": CLOUD_FILE, "points": 0, "frame": "rgb_optical",
                  "pixel_stride": stride, "depth_range_m": [0.15, 1.5],
                  "median_frames": 3, "extrinsics_source": "test", "color_lookup": "test",
                  "depth_stats": {"min_m": 0.3, "median_m": 0.45, "max_m": 0.6}},
        "camera": camera,
    }
    if write_scan:
        (sample_dir / SAMPLE_PAYLOAD).write_text(json.dumps(scan, ensure_ascii=False),
                                                 encoding="utf-8")
    return {"scene": scene, "pose": pose, "scan": scan}


# ====================================================================== stub 干跑
def run_stub() -> int:
    import cv2

    try:
        import torch  # noqa: F401 - refine_sample 建张量要用
    except Exception as exc:  # noqa: BLE001
        print(f"[SKIP] torch 不在，跳过 stub 干跑（{exc}）—— 用 --real 需要在装了 torch 的环境跑")
        return 0

    stub = StubModel()
    patch_lingbot(stub)

    with tempfile.TemporaryDirectory(prefix="lingbot_selftest_") as temporary:
        root = Path(temporary)
        sample = root / "scan_001"

        print("\n[1] 生成（stub 恒等模型）：文件 / 输入口径 / 几何")
        build_sample(sample)
        info = lingbot.refine_sample(sample)
        check("三件套落盘", (sample / lingbot.LINGBOT_DEPTH_FILE).exists()
              and (sample / lingbot.LINGBOT_CLOUD_FILE).exists()
              and (sample / lingbot.LINGBOT_PLY_FILE).exists(), str(info))
        check("状态 = generated", info["status"] == "generated", str(info["status"]))

        raw_png = cv2.imread(str(sample / lingbot.LINGBOT_DEPTH_FILE), cv2.IMREAD_UNCHANGED)
        color_path = sample / "color_00.jpg"
        color_bgr = cv2.imread(str(color_path), cv2.IMREAD_COLOR)
        check("深度图 uint16 且与彩色同网格",
              raw_png is not None and raw_png.dtype == np.uint16
              and raw_png.shape == color_bgr.shape[:2],
              f"{None if raw_png is None else raw_png.shape} vs {color_bgr.shape[:2]}")

        # PNG 往返：raw × scale 应等于「中位深度（米）」——与采集建云用的是同一份中位图
        median = cloud.median_depth(sorted(sample.glob("depth_*.png")))
        expect_m = median.astype(np.float64) * DEPTH_SCALE
        got_m = raw_png.astype(np.float64) * DEPTH_SCALE
        diff_mm = np.abs(got_m - expect_m).max() * 1000.0
        check("PNG 往返（raw×scale = 中位深度，误差 ≤ 0.6 量化步）",
              diff_mm <= DEPTH_SCALE * 0.6 * 1000.0, f"max={diff_mm:.4f}mm")

        call = stub.calls[-1]
        expect_intr = np.array([[400.0 / 640.0, 0.0, 319.5 / 640.0],
                                [0.0, 400.0 / 360.0, 179.5 / 360.0],
                                [0.0, 0.0, 1.0]], dtype=np.float32)
        check("模型输入：图像 (1,3,360,640) / 深度 (1,360,640)",
              call["image_shape"] == (1, 3, 360, 640) and call["depth_shape"] == (1, 360, 640),
              f"{call['image_shape']} / {call['depth_shape']}")
        check("模型输入：归一化内参 = [[fx/W …]]",
              np.allclose(call["intrinsics"][0], expect_intr, atol=1e-6),
              f"{call['intrinsics'][0].tolist()}")
        expected_level = (config.LINGBOT_JETSON_CPU_RESOLUTION_LEVEL if lingbot._is_jetson()
                          else config.LINGBOT_RESOLUTION_LEVEL)
        check("resolution_level 使用当前平台的 CPU 默认值",
              call["level"] == int(expected_level), str(call["level"]))

        # 几何：优化云点必须落回解析平面（10° 倾斜 —— 内参错了会明显离面）
        data = lingbot.load_cloud(sample)
        scene = fxi.FakeScene(width=640, height=360, fx=400.0, fy=400.0)
        pose = fxi.camera_pose_looking_at(0.45) @ fxi.delta_pose(0.0, 0.0, 10.0)
        xyz_base = cloud.transform(data["xyz"], pose)
        err_mm = np.abs(fxi.plane_error(xyz_base)) * 1000.0
        check("几何：点落在解析平面上（中位 < 0.5mm）",
              float(np.median(err_mm)) < 0.5,
              f"median={np.median(err_mm):.3f}mm p90={np.percentile(err_mm, 90):.3f}mm "
              f"n={data['xyz'].shape[0]}")

        # 取色一致性：把云点投影回彩色像素，应回到同一批像素（同网格恒等映射）
        uv, valid, _method = cloud.project_to_color(data["xyz"], scene.intrinsics())
        colors = cloud.sample_colors(uv, valid, color_bgr)
        same = float(np.mean(np.all(colors[valid] == data["rgb"][valid], axis=1))) \
            if valid.any() else 0.0
        check("取色：投影回彩色像素后与原图一致（≥ 99%）", same >= 0.99, f"{same:.3f}")

        block = json.loads((sample / SAMPLE_PAYLOAD).read_text(encoding="utf-8"))[lingbot.SCAN_KEY]
        check("scan.json 溯源块（点数 = npz 点数 / 网格=color）",
              int(block["points"]) == int(data["xyz"].shape[0])
              and block["depth_frame"] == "color" and block["resolution_level"] == call["level"],
              json.dumps(block, ensure_ascii=False)[:160])

        print("\n[2] ensure 缓存：第二次直接复用（不再调模型）")
        calls_before = len(stub.calls)
        again = lingbot.ensure_sample(sample)
        check("cached 且未再推理",
              again["status"] == "cached" and len(stub.calls) == calls_before,
              f"{again['status']} calls={len(stub.calls) - calls_before}")

        print("\n[3] 深度网格 ≠ 彩色网格：nearest 放大路径照样成云")
        sample_b = root / "scan_mixed"
        build_sample(sample_b, depth_size=(320, 180))
        info_b = lingbot.refine_sample(sample_b)
        data_b = lingbot.load_cloud(sample_b)
        err_b_mm = np.abs(fxi.plane_error(cloud.transform(data_b["xyz"], pose))) * 1000.0
        call_b = stub.calls[-1]
        check("深度被放大到彩色网格后送模型",
              call_b["depth_shape"] == (1, 360, 640), str(call_b["depth_shape"]))
        check("混网格几何仍贴合平面（中位 < 2mm）",
              float(np.median(err_b_mm)) < 2.0,
              f"median={np.median(err_b_mm):.3f}mm · {info_b.get('points')} 点")

        print("\n[4] runner 链路：ensure → load_samples(source=lingbot) → merge → stitch_all 落盘")
        writer = ScanWriter(root=root / "stitch_data", name="scan_test",
                            on_log=lambda level, message: None)
        session_sample = writer.samples_dir / "scan_001"
        build_sample(session_sample)          # 全新样本：还没有 lingbot 文件（等着被生成）
        flange = transforms.pose_to_matrix([0.10, -0.05, 0.40, 0.10, -0.20, 0.30])
        payload = json.loads((session_sample / SAMPLE_PAYLOAD).read_text(encoding="utf-8"))
        payload["flange_matrix"] = flange.tolist()
        payload["flange_pose"] = [float(value) for value in transforms.matrix_to_pose(flange)]
        (session_sample / SAMPLE_PAYLOAD).write_text(json.dumps(payload, ensure_ascii=False),
                                                     encoding="utf-8")

        runner = StitchRunner(settings=StitchSettings(), camera=None, writer=writer, robot=None)
        handeye = cloud.Handeye(X=X_REF, session="selftest", main_label="stub-X")

        calls_before = len(stub.calls)
        result = runner.ensure_lingbot([1])
        check("ensure_lingbot：新生成 1 个（模型被调 1 次）",
              result["generated"] == 1 and result["cached"] == 0
              and len(stub.calls) == calls_before + 1, str(result))
        result2 = runner.ensure_lingbot([1])
        check("ensure_lingbot：再次调用全复用（模型零调用）",
              result2["cached"] == 1 and len(stub.calls) == calls_before + 1,
              f"{result2} calls={len(stub.calls) - calls_before}")

        data_session = lingbot.load_cloud(session_sample)
        # 原始云（占位）也要在：read_session_samples / available_indices 要求 cloud 文件存在
        cloud.save_npz(session_sample / CLOUD_FILE, data_session["xyz"], data_session["rgb"])
        samples = runner.load_samples([1], source="lingbot")
        check("load_samples(source=lingbot) 读到优化云",
              len(samples) == 1 and samples[0]["source"] == "lingbot"
              and samples[0]["xyz"].shape == data_session["xyz"].shape, str(len(samples)))

        summary = runner.merge(handeye, [1], poses=None, source="lingbot", voxel_m=0.0,
                               announce=False)
        expected = cloud.transform(np.asarray(data_session["xyz"], dtype=np.float64),
                                   flange @ X_REF)
        check("merge（切换开关的重拼路径）：位姿链 = F·X 且用优化云",
              summary["cloud_source"] == "lingbot"
              and summary["xyz"].shape == expected.shape
              and np.allclose(summary["xyz"], expected, atol=1e-8),
              f"{summary['xyz'].shape} vs {expected.shape}")

        summary2 = runner.stitch_all(handeye, indices=[1], save=True, source="lingbot")
        meta = json.loads((Path(writer.directory) / "stitched" / "meta.json").read_text(
            encoding="utf-8"))
        merged = cloud.load_npz(Path(writer.directory) / "stitched" / "merged.npz")
        check("stitch_all(source=lingbot) 落盘 + meta 记来源",
              summary2["saved"] and meta["cloud_source"] == "lingbot"
              and merged["xyz"].shape[0] == summary2["points"],
              f"saved={summary2['saved']} source={meta.get('cloud_source')}")

        raw = runner.load_samples([1], source="raw")
        check("原始来源不受影响（cloud_00.npz 仍是原始云）",
              len(raw) == 1 and raw[0]["source"] == "raw", str(len(raw)))

    print(f"\n{'=' * 60}")
    failed = [name for name, ok in _RESULTS if not ok]
    print(f"stub 自检：{len(_RESULTS) - len(failed)}/{len(_RESULTS)} 通过")
    for name in failed:
        print(f"  FAIL: {name}")
    return 1 if failed else 0


# ====================================================================== 真模型冒烟
def run_real(sample_dir: Path, overwrite: bool) -> int:
    ok, reason = lingbot.available()
    if not ok:
        print(f"[ERROR] LingBot 依赖不可用：{reason}")
        return 2
    started = time.monotonic()
    info = lingbot.refine_sample(sample_dir, overwrite=overwrite,
                                 on_log=lambda level, message: print(f"  [{level}] {message}"))
    import cv2

    data = lingbot.load_cloud(sample_dir)
    depth = cv2.imread(str(sample_dir / lingbot.LINGBOT_DEPTH_FILE), cv2.IMREAD_UNCHANGED)
    color = cv2.imread(str(sample_dir / "color_00.jpg"), cv2.IMREAD_COLOR)
    print(f"\n样本：{sample_dir}")
    print(f"  状态 {info['status']} · level={info['resolution_level']} · "
          f"耗时 {info['seconds']}s（进程总计 {time.monotonic() - started:.1f}s）")
    print(f"  云：{data['xyz'].shape[0]:,} 点 · 深度图 {None if depth is None else depth.shape}"
          f" · 彩色 {None if color is None else color.shape[:2]}")
    stats = info.get("depth_stats") or {}
    if stats:
        print(f"  深度：{stats.get('min_m'):.3f}~{stats.get('max_m'):.3f}m · "
              f"中位 {stats.get('median_m'):.3f}m · 有效 {stats.get('valid_fraction')}")
    bounds = data["xyz"].min(axis=0) * 1000.0, data["xyz"].max(axis=0) * 1000.0
    print(f"  包围盒（相机系）：{bounds[0].round(1)} … {bounds[1].round(1)} mm")
    checks = [
        ("三件套存在", (sample_dir / lingbot.LINGBOT_DEPTH_FILE).exists()
         and (sample_dir / lingbot.LINGBOT_CLOUD_FILE).exists()
         and (sample_dir / lingbot.LINGBOT_PLY_FILE).exists()),
        ("深度图与彩色同网格", depth is not None and color is not None
         and depth.shape == color.shape[:2]),
        ("点数 > 0", data["xyz"].shape[0] > 0),
    ]
    failed = [name for name, good in checks if not good]
    for name, good in checks:
        print(f"  [{'OK  ' if good else 'FAIL'}] {name}")
    return 1 if failed else 0


# ====================================================================== main
def main() -> int:
    parser = argparse.ArgumentParser(description="LingBot 优化云链路自检")
    parser.add_argument("--real", action="store_true",
                        help="用真模型跑一个真样本（会写优化文件进样本目录）")
    parser.add_argument("--sample", type=Path, default=None,
                        help="--real 用的样本目录（默认：stitch_data 里最新会话的 scan_001）")
    parser.add_argument("--overwrite", action="store_true", help="--real：已有也重算")
    args = parser.parse_args()

    if args.real:
        sample = args.sample
        if sample is None:
            sessions = sorted(Path(config.STITCH_ROOT).glob("scan_*"), reverse=True) \
                if Path(config.STITCH_ROOT).exists() else []
            for session in sessions:
                found = sorted((session / "samples").glob("scan_*"))
                if found:
                    sample = found[0]
                    break
        if sample is None or not Path(sample).is_dir():
            print("[ERROR] 找不到真样本目录 —— 用 --sample 指定一个 scan_XXX 目录")
            return 2
        print(f"[REAL] 真模型冒烟：{sample}")
        return run_real(Path(sample), args.overwrite)

    print("[STUB] 假模型干跑（不加载真权重）")
    return run_stub()


if __name__ == "__main__":
    sys.exit(main())
