# -*- coding: utf-8 -*-
"""自检：② 采集状态机干跑（**假机器人 + 假相机 + 真检出**，不需要硬件）。

跑法（在 d405_handeye 目录，用 work 环境）::

    python tools/selftest_capture.py

为什么要有这个脚本：自动采集是「走位 → 停稳 → 抓帧 → 检测 → 存盘」的长流程，
在真机上试错的成本很高（每个点位十几秒，跑 20 个点是几分钟）。这里用假机器人
把每个分支都跑一遍：

1. **正常 5 个样本** —— 存盘结构、板参数/内参进 meta、位姿是「回读值」、工具系恢复；
2. **检出失败 → 换点重抽** —— 重试点落在同一格（`retries` 计数正确）；
3. **连续失败超上限 → 整轮中止** —— 避免对着看不见的板空跑 20 个点位；
4. **运行中止** —— `abort()` 在点位之间生效，已采样本保留；
5. **手动单点采集（未连接机械臂）** —— 没有位姿的样本要明确标注、不能冒充标定数据；
6. **抽点去重** —— 位置近 **且** 姿态近才算重复；
7. **参数一致性** —— `CaptureSettings` 的默认值必须等于 `config.CAPTURE_*`；
8. **相机抓不到图** —— 整轮中止（这不是「点位不好」，换点救不了）；
9. **停稳超时** —— 换点重抽，不硬拍糊图；
10. **整场常驻流** —— 只开一次/每个样本走会话抓帧/收尾必关；
11. **掉流重开续跑** —— 按原规格重开一次继续，样本不丢；
12. **重开失败 → 整轮中止** —— 不混规格、不出坏数据，已采样本保留；
13. **开场开流失败** —— 一个点位都不走（预检不过不污染数据）；
14. **旧相机对象（无会话接口）** —— 自动回退每拍开关（向后兼容）。

相机是假的（渲染 ChArUco 板图 + 合成内参），但**检出与 PnP 是真的**
（走 `camera.preview.PreviewDetector` 的生产代码路径）。

全部通过退出码 0；任一失败打印原因并退出码 1。
"""

from __future__ import annotations

import json
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402

_RESULTS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    _RESULTS.append((name, bool(ok)))
    mark = "OK  " if ok else "FAIL"
    print(f"  [{mark}] {name}" + (f"\n         → {detail}" if detail and not ok else ""))


# ====================================================================== 假件
class FakeCamera:
    """假 D405：渲染板图（可故意给空图）并写 ``color_XX.jpg`` + ``meta.json``。

    检出与 PnP 用的是真代码，这里只负责「造一张能检出的图 + 一组内参」。
    """

    def __init__(self, spec, root: Path, *, blank_captures=(), size=(640, 480),
                 focal: float = 600.0) -> None:
        import cv2

        self.cv2 = cv2
        self.spec = spec
        self.root = Path(root)
        self.size = size
        self.focal = focal
        self.calls = 0
        self.blank_captures = set(blank_captures)
        # ---- 会话级常驻流的计数与注入开关（见 open_session/capture_session）
        self.session_opens = 0
        self.session_closes = 0
        self.session_captures = 0
        self.reopens = 0
        self.session_fail_times = 0      # >0 时 capture_session 先抛 N 次（注入掉流）
        self.reopen_fail = False         # True 时 reopen_session 抛（注入重开失败）
        self.open_session_fail = False   # True 时 open_session 抛（注入开场失败）
        self.session_wanted = ("depth", "ir_left", "ir_right")
        # 板宽 ~190px @ focal 600 ⇒ 靶距 ≈ 0.3m（与实机的 25–35cm 同量级）
        self.board_image = spec.build().generateImage((190, 160), marginSize=8)

    # ---------------------------------------------------------------- 内部
    def _canvas(self):
        import numpy as np

        return np.full((self.size[1], self.size[0]), 40, dtype="uint8")

    def _frame(self, seed: int):
        """把板贴进画面（随机平移 + 轻微旋转缩放）——每帧的位姿都不一样。"""
        cv2 = self.cv2
        rng = random.Random(seed)
        board = self.board_image
        height, width = board.shape[:2]
        scale = rng.uniform(0.75, 1.15)
        matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0),
                                         rng.uniform(-15.0, 15.0), scale)
        matrix[0, 2] += (self.size[0] - width * scale) / 2.0 + rng.uniform(-60, 60)
        matrix[1, 2] += (self.size[1] - height * scale) / 2.0 + rng.uniform(-40, 40)
        return cv2.warpAffine(board, matrix, self.size, borderValue=40)

    def _meta(self, stamp: str, saved: int) -> dict:
        return {
            "device": "FAKE D405",
            "serial": "selftest-0001",
            "firmware": "0.0.0",
            "stamp": stamp,
            "color": {"w": self.size[0], "h": self.size[1], "fps": 30},
            "frames": saved,
            "color_intrinsics": {
                "fx": self.focal, "fy": self.focal,
                "ppx": self.size[0] / 2.0, "ppy": self.size[1] / 2.0,
                "model": "brown_conrady",
                "coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
            },
            "note": "selftest 合成图（不是真相机）",
        }

    # ---------------------------------------------------------------- 接口
    def capture(self, frames: int = 1, save_extra=None) -> dict:
        """与 ``LocalD405.capture`` 同形：彩色 + （默认）深度/左右红外留档。"""
        self.calls += 1
        return self._do_capture(frames, save_extra)

    # ------------------------------------------------------------ 常驻流（会话级）
    def open_session(self, streams=None) -> dict:
        """与 ``LocalD405.open_session`` 同形：开场开一次、整场复用。"""
        self.session_opens += 1
        if self.open_session_fail:
            raise RuntimeError("selftest：开场开流失败（注入）")
        wanted = tuple(streams if streams is not None
                       else ("depth", "ir_left", "ir_right"))
        self.session_wanted = wanted
        return {
            "event": "open",
            "spec": [self.size[0], self.size[1], 30],
            "streams": list(wanted),
            "wanted": list(wanted),
            "degraded": False,
            "streams_degraded": False,
            "opened": "selftest",
            "reopens": 0,
        }

    def capture_session(self, frames: int = 1) -> dict:
        """与 ``LocalD405.capture_session`` 同形（掉流注入用 ``session_fail_times``）。"""
        if self.session_fail_times > 0:
            self.session_fail_times -= 1
            raise RuntimeError("selftest：常驻流掉线（注入）")
        self.session_captures += 1
        self.calls += 1
        return self._do_capture(frames, self.session_wanted)

    def close_session(self) -> None:
        self.session_closes += 1

    def reopen_session(self, retry=None) -> dict:
        """与 ``LocalD405.reopen_session`` 同形（重开失败注入用 ``reopen_fail``）。"""
        self.reopens += 1
        if self.reopen_fail:
            raise RuntimeError("selftest：原规格重开失败（注入）")
        return {
            "event": "reopen",
            "spec": [self.size[0], self.size[1], 30],
            "streams": list(self.session_wanted),
            "wanted": list(self.session_wanted),
            "degraded": False,
            "streams_degraded": False,
            "opened": "selftest",
            "reopens": self.reopens,
        }

    def _do_capture(self, frames: int, save_extra) -> dict:
        """真正造图 + 落盘（``capture`` 与 ``capture_session`` 共用）。"""
        cv2 = self.cv2
        blank = self.calls in self.blank_captures
        stamp = f"{time.strftime('%Y%m%d_%H%M%S')}_{self.calls:03d}"
        out_dir = self.root / stamp
        out_dir.mkdir(parents=True, exist_ok=True)
        wanted = tuple(save_extra if save_extra is not None
                       else ("depth", "ir_left", "ir_right"))

        files = []
        extra = {"depth": [], "ir_left": [], "ir_right": [], "depth_aligned": []}
        for index in range(max(1, int(frames))):
            image = self._canvas() if blank else self._frame(self.calls * 10 + index)
            path = out_dir / f"color_{index:02d}.jpg"
            cv2.imwrite(str(path), image)
            files.append(str(path))
            self._fake_extras(out_dir, index, extra, wanted)
        meta = self._meta(stamp, len(files))
        meta["enabled_streams"] = ["color", *wanted]
        meta["depth_scale_m"] = 0.0001
        meta["streams"] = {"color": meta["color_intrinsics"]}
        meta["extrinsics"] = {"depth_to_color": {
            "rotation": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            "translation_m": [0.015, 0.0, 0.0]}}
        if extra["depth_aligned"]:
            meta["derived"] = {"depth_aligned": {"from": "depth", "target": "color",
                                                    "method": "rs.align"}}
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {"files": files,
                "extra": {name: paths for name, paths in extra.items() if paths},
                "meta": meta, "stamp": stamp, "dir": out_dir,
                "local_dir": self.root}

    def _fake_extras(self, out_dir, index: int, store: dict, wanted) -> None:
        """造深度/红外假图（内容不重要：只验证「存没存、拷没拷」）。"""
        import numpy as np

        cv2 = self.cv2
        width, height = self.size
        if "depth" in wanted:  # 16bit 深度：列渐变（不同帧不一样）
            column = (np.arange(width, dtype="uint16") * 3 + index).astype("uint16")
            depth = np.repeat(column[None, :], height, axis=0)
            path = out_dir / f"depth_{index:02d}.png"
            cv2.imwrite(str(path), depth)
            store["depth"].append(str(path))
            aligned = out_dir / f"depth_aligned_{index:02d}.png"  # 派生品：对齐版
            cv2.imwrite(str(aligned), depth // 2)
            store["depth_aligned"].append(str(aligned))
        for name in ("ir_left", "ir_right"):  # 8bit 红外
            if name not in wanted:
                continue
            image = np.full((height, width), 60 if name == "ir_left" else 90, "uint8")
            image[:, : width // 2] = 200
            path = out_dir / f"{name}_{index:02d}.png"
            cv2.imwrite(str(path), image)
            store[name].append(str(path))


class FakeRobot:
    """假 RM75：只实现采集用到的那些方法（鸭子类型，不需要 SDK）。"""

    def __init__(self, start=(0.30, 0.0, 0.30, 3.14159, 0.0, 0.0)) -> None:
        self.pose = list(start)
        self.joints = [0.0] * 7
        self.tool = "tool1"
        self.commanded = []          # 收到过的 movej_p 目标
        self.ik_calls = 0
        self.zero_tool_calls = 0
        self.restores = []

    # ---------------------------------------------------------------- 工具系
    def ensure_zero_tool_frame(self, name="flange0"):
        self.zero_tool_calls += 1
        previous, self.tool = self.tool, name
        return previous

    def restore_tool_frame(self, name):
        self.restores.append(name)
        self.tool = name

    # ---------------------------------------------------------------- 状态
    def get_state(self):
        return {"joint": list(self.joints), "pose": list(self.pose), "alarm": []}

    def current_pose(self):
        return list(self.pose)

    # ---------------------------------------------------------------- 预检
    def inverse_kinematics(self, pose, reference=None):
        self.ik_calls += 1
        if pose[2] < 0.15:  # 模拟「太低够不到」：让抽点环节真的会遇到不可达点
            raise RuntimeError("目标位姿不可达（模拟）")
        return [pose[0] * 10.0, pose[1] * 10.0, 0.0, 0.0, 45.0, 0.0, 0.0]

    def joint_limit_violations(self, joints):
        return []

    # ---------------------------------------------------------------- 运动
    def movej_p(self, pose, speed, blend=0):
        self.pose = [float(v) for v in pose]
        self.commanded.append(list(self.pose))

    def wait_until_settled(self, settle_ms, speed_mm_s, angle_deg_s, timeout_s):
        return True


# ====================================================================== 用例
def _make_runner(tmp: Path, camera, robot, *, target=5, retry_limit=5, skip_limit=3,
                 on_event=None, rng_seed=2026):
    from calib.capture import CaptureRunner, CaptureSettings
    from calib.dataset import SessionWriter

    settings = CaptureSettings(target=target, retry_limit=retry_limit,
                               skip_limit=skip_limit, frames_per_pose=3)
    writer = SessionWriter(root=tmp, name="session_test")
    runner = CaptureRunner(settings=settings, camera=camera, writer=writer, robot=robot,
                           on_event=on_event, rng=random.Random(rng_seed))
    return runner, writer, settings


def _samples(session: Path) -> list:
    folder = session / "samples"
    return sorted(item for item in folder.iterdir() if item.is_dir()) if folder.exists() else []


def case_normal(tmp: Path, spec) -> None:
    print("\n[1] 正常 5 个样本（假机器人 + 假相机 + 真检出）")
    camera = FakeCamera(spec, tmp / "preview")
    robot = FakeRobot()
    events = []
    runner, writer, settings = _make_runner(
        tmp / "normal", camera, robot, target=5,
        on_event=lambda kind, payload: events.append((kind, payload)))
    summary = runner.run_auto([0.30, 0.0, 0.30, 3.14159, 0.0, 0.0])

    check("status = finished", summary["status"] == "finished", str(summary))
    check("成功 5 个、无跳过无重试",
          summary["done"] == 5 and summary["skipped"] == 0 and summary["retries"] == 0,
          str(summary))
    check("走位了 5 次（movej_p）", len(robot.commanded) == 5, f"{len(robot.commanded)} 次")
    check("切了零工具系并已恢复", robot.zero_tool_calls == 1 and robot.tool == "tool1",
          f"zero={robot.zero_tool_calls} tool={robot.tool}")
    check("IK 预检有被调用（含不可达点重抽）", robot.ik_calls >= 5, f"{robot.ik_calls} 次")

    samples = _samples(tmp / "normal" / "session_test")
    check("落了 5 个样本目录", len(samples) == 5, str([item.name for item in samples]))
    check("目录命名 pose_001…005",
          [item.name for item in samples] == [f"pose_{i:03d}" for i in range(1, 6)],
          str([item.name for item in samples]))

    first = samples[0]
    names = sorted(item.name for item in first.iterdir())
    core = {"color_00.jpg", "color_01.jpg", "color_02.jpg", "overlay.jpg", "pose.json"}
    check("样本含 3 帧彩色 + overlay + pose.json", core.issubset(set(names)), str(names))
    extras = sorted(name for name in names
                    if name.startswith(("depth_", "ir_left_", "ir_right_")))
    check("四路图各 3 张（原始深度 / 左右红外 / 对齐到彩色的深度）",
          all(f"{stream}_{index:02d}.png" in names
              for stream in ("depth", "ir_left", "ir_right", "depth_aligned")
              for index in range(3)),
          str(extras))
    payload = json.loads((first / "pose.json").read_text(encoding="utf-8"))
    check("pose.json 有位姿/PnP/角点",
          payload.get("flange_pose") and payload.get("T_cam_board")
          and payload["board"]["corners"] >= 8, json.dumps(payload["board"]))
    extra_files = payload.get("extra_files") or {}
    check("pose.json 的 extra_files 记全了留档流（含对齐深度）",
          set(extra_files) == {"depth", "ir_left", "ir_right", "depth_aligned"}
          and all(len(paths) == 3 for paths in extra_files.values()),
          str(extra_files))
    check("位姿是「停稳后回读」的目标值（与下发一致）",
          payload["flange_pose"] == [float(v) for v in robot.commanded[0]],
          f"{payload['flange_pose']} vs {robot.commanded[0]}")
    check("两个样本的位姿不相同（随机走位生效）",
          json.loads((samples[0] / "pose.json").read_text())["flange_pose"]
          != json.loads((samples[1] / "pose.json").read_text())["flange_pose"])
    check("没有残留 .tmp 文件", not list((tmp / "normal").rglob("*.tmp")))

    meta = json.loads((tmp / "normal" / "session_test" / "meta.json").read_text(encoding="utf-8"))
    check("meta.json 有板参数哈希 / 内参 / 设置 / 机器人",
          meta.get("board", {}).get("params_hash")
          and meta["camera"]["color_intrinsics"]["fx"]
          and meta["settings"]["target"] == 5 and meta.get("robot") is not None,
          json.dumps({k: bool(v) for k, v in meta.items()}))
    check("meta.json 抄下了留档流几何（内参/尺度/外参/派生品）",
          meta["camera"].get("streams") and meta["camera"].get("depth_scale_m")
          and meta["camera"].get("extrinsics", {}).get("depth_to_color")
          and meta["camera"].get("enabled_streams")
          and meta["camera"].get("derived", {}).get("depth_aligned"),
          json.dumps({k: bool(v) for k, v in meta["camera"].items()}))
    check("meta.json 记录了收尾状态", meta.get("session_result", {}).get("status") == "finished")
    check("事件流齐了 log/state/progress/sample",
          {"log", "state", "progress", "sample"}.issubset({kind for kind, _ in events}),
          str(sorted({kind for kind, _ in events})))


def case_retry(tmp: Path, spec) -> None:
    print("\n[2] 检出失败 → 换点重抽（前两次抓的是空图）")
    camera = FakeCamera(spec, tmp / "preview", blank_captures={1, 2})
    robot = FakeRobot()
    runner, writer, _ = _make_runner(tmp / "retry", camera, robot, target=3)
    summary = runner.run_auto([0.30, 0.0, 0.30, 3.14159, 0.0, 0.0])

    check("status = finished", summary["status"] == "finished", str(summary))
    check("成功 3 个、重试 2 次、无跳过",
          summary["done"] == 3 and summary["retries"] == 2 and summary["skipped"] == 0,
          str(summary))
    check("只走了 3+2 次位（每次重试换一个新点位）且只有 3 个样本目录",
          len(robot.commanded) == 3 + summary["retries"]
          and len(_samples(tmp / "retry" / "session_test")) == 3,
          f"moves={len(robot.commanded)}")


def case_skip_limit(tmp: Path, spec) -> None:
    print("\n[3] 连续失败超上限 → 整轮中止（相机永远给空图）")
    camera = FakeCamera(spec, tmp / "preview", blank_captures=set(range(1, 50)))
    robot = FakeRobot()
    runner, writer, _ = _make_runner(tmp / "skip", camera, robot,
                                     target=5, retry_limit=1, skip_limit=1)
    summary = runner.run_auto([0.30, 0.0, 0.30, 3.14159, 0.0, 0.0])

    check("status = failed", summary["status"] == "failed", str(summary))
    check("成功 0 个、跳过 2 个", summary["done"] == 0 and summary["skipped"] == 2, str(summary))
    check("提示指向「失败过多」而不是笼统报错",
          "失败过多" in summary.get("reason", ""), summary.get("reason", ""))
    check("没有留下半截样本目录", len(_samples(tmp / "skip" / "session_test")) == 0)
    check("工具系仍然恢复了", robot.tool == "tool1", robot.tool)


def case_abort(tmp: Path, spec) -> None:
    print("\n[4] 运行中止（采到第 3 个点位前按「中止」）")
    camera = FakeCamera(spec, tmp / "preview")
    robot = FakeRobot()
    holder = {}

    def hook(kind: str, payload: dict) -> None:
        if kind == "state" and "pose_003" in str(payload.get("text", "")):
            holder["runner"].abort("selftest 中止")

    runner, writer, _ = _make_runner(tmp / "abort", camera, robot, target=5, on_event=hook)
    holder["runner"] = runner
    summary = runner.run_auto([0.30, 0.0, 0.30, 3.14159, 0.0, 0.0])

    check("status = aborted", summary["status"] == "aborted", str(summary))
    check("已采的 2 个样本保留", summary["done"] == 2
          and len(_samples(tmp / "abort" / "session_test")) == 2, str(summary))
    check("中止后不再走位", len(robot.commanded) == 2, f"{len(robot.commanded)} 次")
    meta = json.loads((tmp / "abort" / "session_test" / "meta.json").read_text(encoding="utf-8"))
    check("meta.json 标了 aborted",
          meta.get("session_result", {}).get("status") == "aborted")


def case_manual(tmp: Path, spec) -> None:
    print("\n[5] 手动单点采集（未连接机械臂：只验证链路）")
    camera = FakeCamera(spec, tmp / "preview")
    runner, writer, _ = _make_runner(tmp / "manual", camera, None, target=1)
    summary = runner.run_manual(pose=None)

    check("status = finished（mode=manual）",
          summary["status"] == "finished" and summary.get("mode") == "manual",
          str(summary))
    samples = _samples(tmp / "manual" / "session_test")
    check("落了 1 个样本目录", len(samples) == 1, str([item.name for item in samples]))
    payload = json.loads((samples[0] / "pose.json").read_text(encoding="utf-8"))
    check("样本明确标注「没有位姿」",
          payload.get("flange_pose") is None and "没有位姿" in payload.get("note", ""),
          str(payload.get("note")))
    check("图像与 PnP 仍然完整但只用于验证",
          payload.get("T_cam_board") is not None and payload["board"]["corners"] >= 8)

    second = runner.run_manual(pose=[0.3, 0.0, 0.35, 3.14, 0.0, 0.0])
    samples = _samples(tmp / "manual" / "session_test")
    check("第二次手动采集接着编号（不覆盖）",
          second["status"] == "finished" and len(samples) == 2
          and samples[1].name == "pose_002", str([item.name for item in samples]))


def case_sampler(spec) -> None:
    print("\n[6] 抽点去重：位置近 **且** 姿态近才算重复")
    from calib.capture import CaptureSettings, PoseSampler, pose_distance

    base = [0.30, 0.0, 0.30, 3.14159, 0.0, 0.0]
    settings = CaptureSettings(target=20, range_mm=(100.0, 100.0, 70.0),
                               range_deg=(22.0, 22.0, 28.0),
                               min_distance_mm=60.0, min_angle_deg=12.0)
    sampler = PoseSampler(base, settings, rng=random.Random(7))
    poses = [sampler.draw()[0] for _ in range(12)]

    worst = min(pose_distance(left, right) for i, left in enumerate(poses)
                for right in poses[i + 1:])
    check("12 个点两两都过了去重判据", worst is not None)
    duplicated = [pose_distance(left, right) for i, left in enumerate(poses)
                  for right in poses[i + 1:]
                  if pose_distance(left, right)[0] < settings.min_distance_mm
                  and pose_distance(left, right)[1] < settings.min_angle_deg]
    check("没有「位置近且姿态近」的点对", not duplicated, str(duplicated[:3]))

    sampler2 = PoseSampler(base, settings, rng=random.Random(7))
    sampler2.seed([base])
    near = sampler2.draw()[0]
    distance, angle = pose_distance(base, near)
    check("与已采基准点的距离满足判据（不会撞点位）",
          distance >= settings.min_distance_mm or angle >= settings.min_angle_deg,
          f"{distance:.1f}mm / {angle:.1f}°")


def case_camera_fatal(tmp: Path, spec) -> None:
    print("\n[8] 相机抓不到图 → 整轮中止（换点重抽救不了）")
    robot = FakeRobot()

    class BrokenCamera:
        def capture(self, frames=1):
            raise RuntimeError("没装 pyrealsense2 —— pip install pyrealsense2")

    runner, writer, _ = _make_runner(tmp / "broken", BrokenCamera(), robot, target=5)
    summary = runner.run_auto([0.30, 0.0, 0.30, 3.14159, 0.0, 0.0])

    check("status = failed", summary["status"] == "failed", str(summary))
    check("只试了一次就走（没有白跑 5 个点位）", len(robot.commanded) == 1,
          f"{len(robot.commanded)} 次")
    check("原因是「抓图失败」而不是笼统报错",
          "抓图失败" in summary.get("reason", ""), summary.get("reason", ""))
    check("工具系仍然恢复了", robot.tool == "tool1", robot.tool)


def case_settle_timeout(tmp: Path, spec) -> None:
    print("\n[9] 停稳超时 → 换点重抽（位姿不好会换，不会硬拍糊图）")
    camera = FakeCamera(spec, tmp / "preview")
    robot = FakeRobot()
    robot.settle_calls = 0
    events = []

    def flaky_settle(settle_ms, speed_mm_s, angle_deg_s, timeout_s):
        robot.settle_calls += 1
        if robot.settle_calls > 2:   # 头两次判停稳超时
            robot.last_settle_stats = {"settled": True, "elapsed_s": 0.9}
            return True
        # 模拟真 ArmClient 超时时留下的诊断（capture 会把它拼进超时文案）
        robot.last_settle_stats = {
            "settled": False, "elapsed_s": 20.0, "samples": 401, "resets": 7,
            "max_linear_m_s": 0.00011, "max_angular_rad_s": 0.0017,
            "worst_ratio": 1.4, "lin_tol_m_s": 0.005, "ang_tol_rad_s": 0.052,
            "quantum_slack": 3.0, "spike_budget": 1,
        }
        return False

    robot.wait_until_settled = flaky_settle
    runner, writer, _ = _make_runner(
        tmp / "settle", camera, robot, target=1,
        on_event=lambda kind, payload: events.append((kind, payload)))
    summary = runner.run_auto([0.30, 0.0, 0.30, 3.14159, 0.0, 0.0])

    check("status = finished", summary["status"] == "finished", str(summary))
    check("重试了 2 次（对应 2 次停稳超时）",
          summary["retries"] == 2 and summary["done"] == 1, str(summary))
    check("走了 3 个不同点位，只存 1 个样本",
          len(robot.commanded) == 3
          and len(_samples(tmp / "settle" / "session_test")) == 1,
          f"moves={len(robot.commanded)}")

    messages = [payload.get("message", "") for kind, payload in events
                if kind == "sample" and payload.get("status") in ("retry", "fail")]
    check("超时文案带上峰值诊断（last_settle_stats 被采纳）",
          len(messages) >= 2
          and all("峰值" in text and "清零" in text for text in messages[:2]),
          str(messages[:2]))


def case_settings() -> None:
    print("\n[7] 参数一致性：CaptureSettings 默认值 = config.CAPTURE_*")
    from calib.capture import CaptureSettings

    settings = CaptureSettings()
    pairs = [
        ("target", settings.target, config.CAPTURE_TARGET),
        ("range_mm", tuple(settings.range_mm), tuple(config.CAPTURE_RANGE_MM)),
        ("range_deg", tuple(settings.range_deg), tuple(config.CAPTURE_RANGE_DEG)),
        ("min_distance_mm", settings.min_distance_mm, config.CAPTURE_MIN_DISTANCE_MM),
        ("min_angle_deg", settings.min_angle_deg, config.CAPTURE_MIN_ANGLE_DEG),
        ("frames_per_pose", settings.frames_per_pose, config.CAPTURE_FRAMES_PER_POSE),
        ("retry_limit", settings.retry_limit, config.CAPTURE_RETRY_LIMIT),
        ("skip_limit", settings.skip_limit, config.CAPTURE_SKIP_LIMIT),
        ("settle_ms", settings.settle_ms, config.CAPTURE_SETTLE_MS),
        ("min_corners", settings.min_corners, config.CAPTURE_MIN_CORNERS),
        ("auto_zero_tool", settings.auto_zero_tool, config.CAPTURE_AUTO_ZERO_TOOL),
    ]
    bad = [f"{name}: {got} != {want}" for name, got, want in pairs if got != want]
    check("默认值全部来自 config.py（唯一手改入口）", not bad, "；".join(bad))

    from_params = CaptureSettings.from_params(
        {"target": 7, "range_mm": [10, 20, 30], "range_deg": [1, 2, 3],
         "settle": [500, 3.0, 0.5], "min_corners": 6, "speed": 12})
    check("界面参数能覆盖默认值（含 settle 三元组）",
          from_params.target == 7 and from_params.range_mm == (10.0, 20.0, 30.0)
          and from_params.settle_ms == 500 and from_params.speed == 12)


# ====================================================================== 会话流用例
def case_session_stream(tmp: Path, spec) -> None:
    print("\n[10] 整场常驻流：只开一次、每样本走会话抓帧、收尾必关")
    camera = FakeCamera(spec, tmp / "preview")
    robot = FakeRobot()
    events = []
    runner, writer, _ = _make_runner(
        tmp / "session", camera, robot, target=3,
        on_event=lambda kind, payload: events.append((kind, payload)))
    summary = runner.run_auto([0.30, 0.0, 0.30, 3.14159, 0.0, 0.0])

    check("status = finished", summary["status"] == "finished", str(summary))
    check("整场只开一次流、关一次流、没重开",
          camera.session_opens == 1 and camera.session_closes == 1
          and camera.reopens == 0,
          f"opens={camera.session_opens} closes={camera.session_closes} "
          f"reopens={camera.reopens}")
    check("每个样本都走会话抓帧（3 个）", camera.session_captures == 3,
          str(camera.session_captures))
    check("没有走每拍开关的旧抓图（calls 只来自会话抓帧）", camera.calls == 3,
          str(camera.calls))
    check("样本照常落盘 3 个",
          len(_samples(tmp / "session" / "session_test")) == 3)

    meta = json.loads((tmp / "session" / "session_test" / "meta.json")
                      .read_text(encoding="utf-8"))
    stream = meta.get("capture_stream") or {}
    check("会话 meta 记了整场规格（event/spec/streams）",
          stream.get("event") == "open" and stream.get("spec")
          and stream.get("streams") and stream.get("degraded") is False,
          json.dumps(stream))
    messages = [payload.get("message", "") for kind, payload in events if kind == "log"]
    check("日志明说\"整场复用，不再每拍开关\"",
          any("整场复用" in text for text in messages), str(messages[:6]))


def case_session_recover(tmp: Path, spec) -> None:
    print("\n[11] 掉流 → 按原规格重开一次续跑，样本不丢")
    camera = FakeCamera(spec, tmp / "preview")
    camera.session_fail_times = 1
    robot = FakeRobot()
    events = []
    runner, writer, _ = _make_runner(
        tmp / "recover", camera, robot, target=2,
        on_event=lambda kind, payload: events.append((kind, payload)))
    summary = runner.run_auto([0.30, 0.0, 0.30, 3.14159, 0.0, 0.0])

    check("status = finished（重开后继续）", summary["status"] == "finished", str(summary))
    check("成功了 2 个样本、没跳过",
          summary["done"] == 2 and summary["skipped"] == 0, str(summary))
    check("重开了一次、收尾关了流",
          camera.reopens == 1 and camera.session_closes == 1,
          f"reopens={camera.reopens} closes={camera.session_closes}")
    warns = [payload.get("message", "") for kind, payload in events
             if kind == "log" and payload.get("level") == "WARN"]
    check("掉线时打了 WARN（含\"按原规格重开\"）",
          any("按原规格重开" in text for text in warns), str(warns[:4]))


def case_session_abort(tmp: Path, spec) -> None:
    print("\n[12] 掉流且原规格重开失败 → 整轮中止，已采样本保留")
    camera = FakeCamera(spec, tmp / "preview")
    camera.session_fail_times = 1
    camera.reopen_fail = True
    robot = FakeRobot()
    runner, writer, _ = _make_runner(tmp / "sabort", camera, robot, target=3)
    summary = runner.run_auto([0.30, 0.0, 0.30, 3.14159, 0.0, 0.0])

    check("status = failed", summary["status"] == "failed", str(summary))
    check("原因是会话流重开失败",
          "重开失败" in summary.get("reason", ""), summary.get("reason", ""))
    check("没有留下半截样本",
          len(_samples(tmp / "sabort" / "session_test")) == 0)
    check("收尾仍然关了流、工具系已恢复",
          camera.session_closes == 1 and robot.tool == "tool1",
          f"closes={camera.session_closes} tool={robot.tool}")


def case_session_open_fail(tmp: Path, spec) -> None:
    print("\n[13] 开场开流失败 → 一个点位都别走（预检不过不污染数据）")
    camera = FakeCamera(spec, tmp / "preview")
    camera.open_session_fail = True
    robot = FakeRobot()
    runner, writer, _ = _make_runner(tmp / "sopen", camera, robot, target=3)
    summary = runner.run_auto([0.30, 0.0, 0.30, 3.14159, 0.0, 0.0])

    check("status = failed", summary["status"] == "failed", str(summary))
    check("原因是开场开流失败", "开场开流失败" in summary.get("reason", ""),
          summary.get("reason", ""))
    check("没有走位、没有抓图、没有样本",
          len(robot.commanded) == 0 and camera.calls == 0
          and len(_samples(tmp / "sopen" / "session_test")) == 0,
          f"moves={len(robot.commanded)} calls={camera.calls}")
    check("工具系没被动过（提前失败）",
          robot.tool == "tool1" and robot.zero_tool_calls == 0,
          f"tool={robot.tool} zero={robot.zero_tool_calls}")


def case_legacy_camera(tmp: Path, spec) -> None:
    print("\n[14] 旧相机对象（无会话接口）→ 回退每拍开关，行为不变")
    inner = FakeCamera(spec, tmp / "preview")

    class LegacyCamera:
        """只有 capture() 的旧对象：验证采集端按特性探测回退。"""

        def capture(self, frames: int = 1, save_extra=None) -> dict:
            return inner.capture(frames, save_extra)

    robot = FakeRobot()
    runner, writer, _ = _make_runner(tmp / "legacy", LegacyCamera(), robot, target=2)
    summary = runner.run_auto([0.30, 0.0, 0.30, 3.14159, 0.0, 0.0])

    check("status = finished", summary["status"] == "finished", str(summary))
    check("两个样本都走每拍 capture()（calls=2）", inner.calls == 2, str(inner.calls))
    check("样本照常落盘 2 个",
          len(_samples(tmp / "legacy" / "session_test")) == 2)


# ====================================================================== 入口
def main() -> int:
    print("=" * 72)
    print("② 采集状态机干跑自检（假机器人 + 假相机 + 真检出/真 PnP）")
    print("=" * 72)

    from calib.board import BoardDetector

    spec = BoardDetector().spec
    print(f"标定板：{spec.describe()} · 参数哈希 {spec.params_hash()}")

    tmp = Path(tempfile.mkdtemp(prefix="selftest_capture_"))
    print(f"临时目录：{tmp}")
    try:
        case_normal(tmp, spec)
        case_retry(tmp, spec)
        case_skip_limit(tmp, spec)
        case_abort(tmp, spec)
        case_manual(tmp, spec)
        case_sampler(spec)
        case_settings()
        case_camera_fatal(tmp, spec)
        case_settle_timeout(tmp, spec)
        case_session_stream(tmp, spec)
        case_session_recover(tmp, spec)
        case_session_abort(tmp, spec)
        case_session_open_fail(tmp, spec)
        case_legacy_camera(tmp, spec)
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
    print(f"PASS：{len(_RESULTS)} 项全部通过 —— 采集状态机可以上真机了")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
