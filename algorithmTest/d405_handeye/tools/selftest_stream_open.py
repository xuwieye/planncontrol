# -*- coding: utf-8 -*-
"""自检：D405 开流降级顺序与「上次成功组合」缓存（**假 pyrealsense2，不需要硬件**）。

跑法（在 d405_handeye 目录，用 work 环境）::

    python tools/selftest_stream_open.py

为什么要有这个脚本：①页预览（只存彩色）与②页采集（要深度+红外）共用同一个
``LocalD405`` 实例，开流成功的组合又会被缓存；缓存一旦串味，采集会**在整个会话里
静默地**只存彩色 —— 2026-09-22 的会话正是这样丢掉了全部深度/红外（20 个点位只剩
``color_*.jpg`` + ``overlay.jpg``）。这种 bug 不用真机上试错：``_open`` 只依赖一个
``rs`` 对象，给个假模块就能把「先试什么、降级缓存插不插队」逐条断言住。

覆盖：

1. 预览（只存彩色）之后再采集 —— 第一个尝试必须是「彩色+深度+左右红外」四路全开
   （2026-09-22 bug 的回归测试）；
2. 四路真的开不出来 —— 按候选降级（去红外 → …），且**下个点位仍先试开全**
   （一次偶发失败不许把整个会话永久锁在降级状态）；
3. 「上次开全过」的组合仍会被优先复用（缓存的正作用：省下反复试开不出的一档）；
4. 缓存按键分开 —— 预览与采集互不干扰；预览自己的回退缓存也照常复用；
5. ``SessionWriter.set_camera``：留档流缺路打 WARN（点名缺哪路），开全打 INFO；
6. 会话常驻流：开场冻结规格（降级也整场一致）、重复开报错、**关流幂等**；
7. ``CAPTURE_SESSION_ON_DEGRADE="abort"``：降级直接放弃、不留会话状态；
8. 掉线重开**只许回冻结规格那一档**（拿不到就报错 —— 绝不混规格）；
9. 常驻抓帧排空积压、只留最新帧（一帧都没有时给 None）；
10. 会话抓帧完整落盘（取帧 → color_XX.jpg，内容来自排空后的最新帧）。

全部通过退出码 0；任一失败打印原因并退出码 1。
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from camera.local_d405 import LocalD405, LocalD405Error  # noqa: E402

_RESULTS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    _RESULTS.append((name, bool(ok)))
    mark = "OK  " if ok else "FAIL"
    print(f"  [{mark}] {name}" + (f"\n         → {detail}" if detail and not ok else ""))


# ====================================================================== 假件
class FakeFrame:
    """一帧假图：``_open`` 预热只检查非空；会话落盘测试用 ``get_data()`` 出真数组。"""

    def __init__(self, marker: int = 0) -> None:
        self.marker = int(marker)

    def get_data(self):
        import numpy as np

        return np.full((2, 2, 3), self.marker % 256, dtype="uint8")


class FakeFrameset:
    def __init__(self, names, marker: int = 0) -> None:
        self.names = set(names)
        self.marker = int(marker)

    def get_color_frame(self):
        return FakeFrame(self.marker) if "color" in self.names else None

    def get_depth_frame(self):
        return FakeFrame(self.marker) if "depth" in self.names else None

    def get_infrared_frame(self, index):
        name = "ir_left" if int(index) == 1 else "ir_right"
        return FakeFrame(self.marker) if name in self.names else None


class FakeConfig:
    """记录 ``enable_stream`` 都开过什么（流名字 + 彩色规格）。"""

    def __init__(self, rs) -> None:
        self.rs = rs
        self.names = []
        self.spec = None

    def enable_stream(self, stream, *args):
        if stream is self.rs.stream.color:
            # (width, height, format, fps)
            self.spec = (int(args[0]), int(args[1]), int(args[3]))
            self.names.append("color")
        elif stream is self.rs.stream.depth:
            self.names.append("depth")
        else:  # infrared：第二个参数是 idx（1 左 2 右）
            self.names.append("ir_left" if int(args[0]) == 1 else "ir_right")


class FakePipe:
    def __init__(self, rs) -> None:
        self.rs = rs
        self.cfg = None
        #: 会话测试用：非 None 时按队列发帧（模拟"常驻流里积压的旧帧"）；
        #: 队列空了以后由 ``live`` 继续产新帧（模拟"相机还在实时出帧"）
        self.queue = None
        self.live = None
        self._live_seq = 0
        self.stopped = False

    def start(self, cfg):
        self.cfg = cfg
        self.rs.started.append((cfg.spec, tuple(cfg.names)))
        return object()  # profile：本自检不经过 _build_meta，用不着

    def wait_for_frames(self, timeout_ms):
        if self.queue is not None:
            if self.queue:
                return self.queue.pop(0)
            if self.live is not None:
                self._live_seq += 1
                return self.live(self._live_seq)
            raise RuntimeError(f"Frame didn't arrive within {timeout_ms} ms（假件·队列空）")
        cfg = self.cfg
        if (cfg.spec, frozenset(cfg.names)) in self.rs.ok:
            return FakeFrameset(cfg.names)
        raise RuntimeError(f"Frame didn't arrive within {timeout_ms} ms（假件）")

    def poll_for_frames(self):
        if self.queue:
            return self.queue.pop(0)
        return None

    def stop(self):
        self.stopped = True


class FakeRS:
    """假 pyrealsense2：``ok`` 里列出「这台机器真的能开的 (规格, 流组合)」。"""

    def __init__(self, ok=()) -> None:
        self.ok = set(ok)
        #: 每次 ``pipe.start`` 的记录 ``(规格, 流名字元组)`` —— 断言「先试了什么」看它
        self.started = []
        self.stream = SimpleNamespace(color=object(), depth=object(), infrared=object())
        self.format = SimpleNamespace(bgr8=object(), z16=object(), y8=object())

    def context(self):
        # 故意抛：让 _open 走「问不到设备能力 → 按彩色尺寸兜底」这条路（与缺能力时一致）
        raise RuntimeError("selftest 假件不枚举设备")

    def pipeline(self):
        return FakePipe(self)

    def config(self):
        return FakeConfig(self)


#: 本自检用的规格档（只留两档，缩短候选列表）
SPECS = ((1280, 720, 30), (848, 480, 30))

#: 采集请求的额外流（= config.CAMERA_SAVE_STREAMS）
WANT = ("depth", "ir_left", "ir_right")

#: 四路全开时 pipe.start 记下的流名顺序（彩色在前，然后按 plan 的插入顺序）
FULL = ("color", "depth", "ir_left", "ir_right")


def _collect(store):
    """on_log 出口：把 (level, message) 收进列表，免得自检输出被日志淹没。"""
    return lambda level, message: store.append((str(level), str(message)))


# ====================================================================== 用例
def case_preview_then_capture(tmp: Path) -> None:
    """回归 2026-09-22：预览把缓存带偏 → 采集在整个会话里都少了深度/红外。"""
    logs = []
    rs = FakeRS([((1280, 720, 30), frozenset(("color",))),
                 ((1280, 720, 30), frozenset(FULL))])
    cam = LocalD405(specs=SPECS, local_dir=tmp, on_log=_collect(logs))
    cam._open(rs, ())                        # ①页预览 / 自动预览：只存彩色
    rs.started.clear()
    _, _, spec, streams = cam._open(rs, WANT)  # ②页采集样本
    check("预览后采集：第一个尝试就是四路全开",
          rs.started[0] == ((1280, 720, 30), FULL),
          f"实际先试了 {rs.started[:3]}")
    check("预览后采集：最终开出的含深度+左右红外",
          spec == (1280, 720, 30) and streams == WANT, f"{spec} / {streams}")
    check("缓存按请求分开记（预览与采集互不覆盖）",
          set(cam._last_ok.keys()) == {(), WANT}, str(list(cam._last_ok)))


def case_degraded_not_locked(tmp: Path) -> None:
    """四路真开不出来：降级到能力范围内，且下个点位仍先试开全。"""
    logs = []
    rs = FakeRS([((1280, 720, 30), frozenset(("color",))),
                 ((1280, 720, 30), frozenset(("color", "depth")))])
    cam = LocalD405(specs=SPECS, local_dir=tmp, on_log=_collect(logs))
    _, _, _, first = cam._open(rs, WANT)
    check("四路开不出来时按候选降级（这里降到彩色+深度）", first == ("depth",), str(first))
    check("降级时打 WARN 点名没开全",
          any(level == "WARN" and "没能全开" in message for level, message in logs),
          str(logs[:4]))

    rs.started.clear()
    logs.clear()
    _, _, _, second = cam._open(rs, WANT)
    check("下个点位仍先试开全（降级缓存不插队）",
          rs.started[0] == ((1280, 720, 30), FULL),
          f"实际先试了 {rs.started[:3]}")
    check("降级结果稳定复现（不会时好时坏）", second == first, str(second))


def case_full_cache_reused(tmp: Path) -> None:
    """1280 开不出四路、848 能开全：回退一次后，下次直接先试 848。"""
    logs = []
    rs = FakeRS([((848, 480, 30), frozenset(FULL))])
    cam = LocalD405(specs=SPECS, local_dir=tmp, on_log=_collect(logs))
    _, _, spec, streams = cam._open(rs, WANT)
    check("1280 四路开不出：回退到 848 并保持全开",
          spec == (848, 480, 30) and streams == WANT, f"{spec} / {streams}")
    rs.started.clear()
    _, _, spec2, _ = cam._open(rs, WANT)
    check("上次开全过的组合被优先复用（不用再等 1280 失败）",
          rs.started[0] == ((848, 480, 30), FULL),
          f"实际先试了 {rs.started[:3]}")
    check("复用后规格不变", spec2 == (848, 480, 30), str(spec2))


def case_preview_cache(tmp: Path) -> None:
    """预览自己的回退缓存也要照常复用（按键分开不等于丢掉缓存作用）。"""
    logs = []
    rs = FakeRS([((848, 480, 30), frozenset(("color",)))])
    cam = LocalD405(specs=SPECS, local_dir=tmp, on_log=_collect(logs))
    _, _, spec, streams = cam._open(rs, ())
    check("预览：1280 出不了帧时回退到 848", spec == (848, 480, 30) and streams == (),
          f"{spec} / {streams}")
    rs.started.clear()
    cam._open(rs, ())
    check("预览的缓存按自身请求复用",
          rs.started[0] == ((848, 480, 30), ("color",)), f"{rs.started[:3]}")


def case_session_warning(tmp: Path) -> None:
    """会话侧：留档流缺路要当场 WARN（2026-09-22 是悄悄少存的）。"""
    from calib.dataset import SessionWriter

    base = {"device": "FAKE", "color": {"w": 1280, "h": 720, "fps": 30},
            "color_intrinsics": {"fx": 1.0}}

    logs = []
    writer = SessionWriter(root=tmp, name="session_warn",
                           on_log=_collect(logs))
    writer.set_camera({**base, "enabled_streams": ["color"]})
    check("留档流缺路：WARN 点名缺什么、只存下什么",
          any(level == "WARN" and "缺 depth/ir_left/ir_right" in message
              and "只存下 color" in message for level, message in logs),
          str(logs))

    logs.clear()
    writer_ok = SessionWriter(root=tmp, name="session_ok", on_log=_collect(logs))
    writer_ok.set_camera({**base, "enabled_streams": ["color", "depth", "ir_left", "ir_right"]})
    check("留档流开全：INFO 而不是 WARN",
          any(level == "INFO" and "会话留档流" in message for level, message in logs)
          and not any(level == "WARN" for level, _ in logs), str(logs))

    logs.clear()
    writer_up = SessionWriter(root=tmp, name="session_upgrade", on_log=_collect(logs))
    writer_up.set_camera({**base, "enabled_streams": ["color"]})  # 第 1 个样本偶发降级
    writer_up.set_camera({**base,
                          "enabled_streams": ["color", "depth", "ir_left", "ir_right"]})
    check("留档流后来补上：meta 补记 + INFO 说明之前的样本没有",
          writer_up.meta.get("camera", {}).get("enabled_streams")
          == ["color", "depth", "ir_left", "ir_right"]
          and any(level == "INFO" and "留档流补上来了" in message
                  for level, message in logs), str(logs[:6]))
    writer_up.set_camera({**base, "enabled_streams": ["color"]})  # 之后再降级
    check("之后再降级不改已记的相机信息",
          writer_up.meta.get("camera", {}).get("enabled_streams")
          == ["color", "depth", "ir_left", "ir_right"],
          str(writer_up.meta.get("camera", {}).get("enabled_streams")))


def case_session_open_close(tmp: Path) -> None:
    """会话流：开场冻结规格（降级也整场一致）、重复开报错、关流幂等。"""
    logs = []
    rs = FakeRS([((848, 480, 30), frozenset(FULL))])   # 1280 开不出来 → 降到 848
    cam = LocalD405(specs=SPECS, local_dir=tmp, on_log=_collect(logs), rs=rs)
    summary = cam.open_session(retry=0, retry_interval_s=0)
    check("会话流落到回退档 848×480（整场统一下调）",
          summary["spec"] == [848, 480, 30] and summary["degraded"] is True,
          str(summary))
    check("降级打 WARN：整场一致、精度略降",
          any(level == "WARN" and "整场将以" in message for level, message in logs),
          str(logs[:4]))
    held_pipe = cam._held["pipe"]
    try:
        cam.open_session(retry=0, retry_interval_s=0)
        check("已有会话流时再开要报错", False, "居然开成功了")
    except LocalD405Error:
        check("已有会话流时再开要报错", True)
    cam.close_session()
    check("close 之后 pipe 真的停了", held_pipe.stopped)
    cam.close_session()  # 幂等
    check("重复 close 不抛（幂等）", True)


def case_session_degrade_abort(tmp: Path) -> None:
    """CAPTURE_SESSION_ON_DEGRADE="abort"：降级直接放弃（宁可不采）。"""
    old = config.CAPTURE_SESSION_ON_DEGRADE
    config.CAPTURE_SESSION_ON_DEGRADE = "abort"
    try:
        rs = FakeRS([((848, 480, 30), frozenset(FULL))])
        cam = LocalD405(specs=SPECS, local_dir=tmp, on_log=_collect([]), rs=rs)
        try:
            cam.open_session(retry=0, retry_interval_s=0)
            check("abort 策略下：降级开流要直接报错", False, "居然开成功了")
        except LocalD405Error as exc:
            check("abort 策略下：降级开流要直接报错",
                  "abort" in str(exc) and "848" in str(exc), str(exc))
        check("报错后没有残留会话状态", cam._held is None)
    finally:
        config.CAPTURE_SESSION_ON_DEGRADE = old


def case_session_reopen(tmp: Path) -> None:
    """掉线重开：**只许回冻结规格那一档**；拿不到就报错（不混规格）。"""
    rs = FakeRS([((848, 480, 30), frozenset(FULL))])
    cam = LocalD405(specs=SPECS, local_dir=tmp, on_log=_collect([]), rs=rs)
    cam.open_session(retry=0, retry_interval_s=0)
    old_pipe = cam._held["pipe"]

    rs.ok = {((1280, 720, 30), frozenset(FULL))}   # 848 不可得、1280 却可以
    try:
        cam.reopen_session(retry=0, retry_interval_s=0)
        check("重开拿不到冻结规格就要报错（不许换档）", False, "居然开成功了")
    except LocalD405Error as exc:
        check("重开拿不到冻结规格就要报错（不许换档）", "848" in str(exc), str(exc))
    check("坏管线已先停掉", old_pipe.stopped)

    rs.ok = {((848, 480, 30), frozenset(FULL))}    # 848 恢复可得
    summary = cam.reopen_session(retry=0, retry_interval_s=0)
    check("规格恢复后按原规格重开成功（reopens 计数）",
          summary["spec"] == [848, 480, 30] and summary["reopens"] == 1,
          str(summary))
    cam.close_session()


def case_grab_latest(tmp: Path) -> None:
    """常驻抓帧：排空积压、只留最新帧；一帧都没有时给 None 而不是旧帧。"""
    rs = FakeRS([])
    cam = LocalD405(specs=SPECS, local_dir=tmp, on_log=_collect([]))
    pipe = rs.pipeline()
    pipe.queue = [FakeFrameset(("color",), marker=10),
                  FakeFrameset(("color",), marker=11),
                  FakeFrameset(("color",), marker=12)]
    frames = cam._grab_latest(pipe)
    check("排空积压后取到的是最新帧（marker=12）",
          frames is not None and frames.marker == 12,
          str(getattr(frames, "marker", None)))
    check("积压已被全部排空", pipe.queue == [], str(pipe.queue))

    empty = rs.pipeline()
    empty.queue = []
    frames = cam._grab_latest(empty)
    check("一帧都拿不到时返回 None（不拿旧帧凑数）", frames is None)


def case_capture_session_roundtrip(tmp: Path) -> None:
    """会话抓帧完整落盘：color_XX.jpg 写出、且内容来自排空后的最新帧。"""
    rs = FakeRS([((848, 480, 30), frozenset(("color",)))])
    cam = LocalD405(specs=SPECS, local_dir=tmp, on_log=_collect([]), rs=rs)
    cam.open_session(streams=(), retry=0, retry_interval_s=0)
    # 本用例只验证"取帧→落盘"；meta 用桩件（真 _build_meta 需要真设备对象）
    cam._build_meta = lambda *args, **kwargs: {  # type: ignore[method-assign]
        "color": {"w": 848, "h": 480, "fps": 30},
        "color_intrinsics": {"fx": 600.0},
        "enabled_streams": ["color"],
    }
    pipe = cam._held["pipe"]
    pipe.queue = [FakeFrameset(("color",), marker=1),
                  FakeFrameset(("color",), marker=2),
                  FakeFrameset(("color",), marker=250)]
    pipe.live = lambda seq: FakeFrameset(("color",), marker=200 + seq)

    result = cam.capture_session(frames=2)
    check("会话抓帧落盘 2 张彩色图", len(result["files"]) == 2, str(result["files"]))

    import cv2

    first = cv2.imread(str(result["files"][0]))
    second = cv2.imread(str(result["files"][1]))
    check("第 1 帧来自排空后的最新积压帧（≈250）",
          first is not None and abs(int(first[0, 0, 0]) - 250) <= 30,
          str(None if first is None else int(first[0, 0, 0])))
    check("第 2 帧来自实时新帧（≈201）",
          second is not None and abs(int(second[0, 0, 0]) - 201) <= 30,
          str(None if second is None else int(second[0, 0, 0])))
    check("会话流在抓帧期间没被关掉", pipe.stopped is False)
    cam.close_session()
    check("收尾 close 后管线停止", pipe.stopped is True)
    try:
        cam.capture_session(frames=1)
        check("关掉后再抓帧要报错（先 open_session）", False, "居然能抓")
    except LocalD405Error:
        check("关掉后再抓帧要报错（先 open_session）", True)


# ====================================================================== 入口
def main() -> int:
    print("=" * 64)
    print("自检：D405 开流降级顺序与缓存（假 pyrealsense2，不需要硬件）")
    print("=" * 64)
    with tempfile.TemporaryDirectory(prefix="selftest_stream_open_") as tmp:
        root = Path(tmp)
        print("\n[1] 预览（只存彩色）之后再采集 —— 2026-09-22 bug 回归")
        case_preview_then_capture(root / "case1")
        print("\n[2] 四路真的开不出来：降级但不锁死")
        case_degraded_not_locked(root / "case2")
        print("\n[3] 开全过的组合被优先复用（缓存仍然有用）")
        case_full_cache_reused(root / "case3")
        print("\n[4] 预览自己的回退缓存照常复用")
        case_preview_cache(root / "case4")
        print("\n[5] 会话留档流缺路的 WARN")
        case_session_warning(root / "case5")
        print("\n[6] 会话流：开场冻结规格 / 重复开报错 / 关流幂等")
        case_session_open_close(root / "case6")
        print("\n[7] CAPTURE_SESSION_ON_DEGRADE=abort：降级直接放弃")
        case_session_degrade_abort(root / "case7")
        print("\n[8] 掉线重开：只许回冻结规格（不混规格）")
        case_session_reopen(root / "case8")
        print("\n[9] 常驻抓帧：排空积压、只留最新帧")
        case_grab_latest(root / "case9")
        print("\n[10] 会话抓帧完整落盘（取帧→写图）")
        case_capture_session_roundtrip(root / "case10")

    failed = [name for name, ok in _RESULTS if not ok]
    print("\n" + "-" * 64)
    if failed:
        print(f"失败 {len(failed)}/{len(_RESULTS)} 项：")
        for name in failed:
            print(f"  - {name}")
        return 1
    print(f"全部通过：{len(_RESULTS)} 项")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
