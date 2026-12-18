# -*- coding: utf-8 -*-
"""② 采集状态机（**Qt-free**）：随机走位 → 停稳 → 抓帧 → 检板 → 存盘。

一个样本（slot）的完整流程::

    抽点 + 可达性预检（IK + 关节限位）
      → movej_p 走位 → 等待停稳（连续静止，不是 movej_p 返回）
      → 停稳后回读「实际位姿」→ 连抓 N 帧
      → 逐帧 ChArUco 检测（选角点最多、重投影最小的一帧）→ PnP
      → 存盘（先图后 pose.json，原子写）

失败处理：

* **检出失败 / 停稳超时** ⇒ 换点重抽（每个 slot 最多 ``retry_limit`` 次）；
  用完全部重试 ⇒ 这个 slot 跳过（``skipped``），继续下一个 slot；
* **累计跳过 > ``skip_limit``** ⇒ 整轮中止（说明视野/距离设置根本不对，
  再跑下去只是白耗时间，应当停下来让人调板/调范围）；
* **相机抓不到图** ⇒ 直接中止整轮：这不是「点位不好」的问题
  （USB 掉了 / 被别的程序占用），换点重抽救不了。

为什么机器人用「鸭子类型」而不是直接依赖 :class:`robot.arm_client.ArmClient`：
``tools/selftest_capture.py`` 用假机器人 + 假相机把上面每一步都干跑一遍，
这类逻辑错误（去重算错、重试次数算错、存盘顺序反了、中止信号没生效）
必须在真机动 20 个点位之前就抓出来。

线程模型：本模块的所有调用都发生在**采集线程**里（GUI 侧是
:class:`calib.capture_worker.CaptureWorker`）。相机走的是进程内 pyrealsense2，
不经过 GUI 的 ``FrameWorker`` —— 采集期间自动预览会被关掉，避免两边抢 USB。
"""

from __future__ import annotations

import math
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import config
from utils import transforms, units

#: 单个 slot 抽点的最大尝试次数（去重 + IK 预检都不过时一直抽，兜住死循环）
MAX_DRAW_ATTEMPTS = 200

#: 事件回调：``(kind, payload)``，kind ∈ {log, state, progress, sample, session}
EventHook = Callable[[str, Dict], None]


class CaptureError(RuntimeError):
    """采集过程中的可读错误（会原样显示到日志面板）。"""


class CaptureAborted(CaptureError):
    """用户中止（或关闭窗口）—— 收尾按「中止」而不是「失败」处理。"""


class CaptureUnreachable(CaptureError):
    """抽到的位姿不可达（IK 无解 / 关节越限）—— 抽点环节内部消化，不打扰用户。"""


# ====================================================================== 设置
@dataclass
class CaptureSettings:
    """采集参数（界面上的那一堆数字，默认值全部来自 ``config.py``）。"""

    target: int = int(config.CAPTURE_TARGET)
    range_mm: Tuple[float, float, float] = tuple(config.CAPTURE_RANGE_MM)      # type: ignore[assignment]
    range_deg: Tuple[float, float, float] = tuple(config.CAPTURE_RANGE_DEG)    # type: ignore[assignment]
    min_distance_mm: float = float(config.CAPTURE_MIN_DISTANCE_MM)
    min_angle_deg: float = float(config.CAPTURE_MIN_ANGLE_DEG)
    frames_per_pose: int = int(config.CAPTURE_FRAMES_PER_POSE)
    retry_limit: int = int(config.CAPTURE_RETRY_LIMIT)
    skip_limit: int = int(config.CAPTURE_SKIP_LIMIT)
    settle_ms: int = int(config.CAPTURE_SETTLE_MS)
    settle_speed_mm_s: float = float(config.CAPTURE_SETTLE_SPEED_MM_S)
    settle_angle_deg_s: float = float(config.CAPTURE_SETTLE_ANGLE_DEG_S)
    settle_timeout_s: float = float(config.CAPTURE_SETTLE_TIMEOUT_S)
    min_corners: int = int(config.CAPTURE_MIN_CORNERS)
    auto_zero_tool: bool = bool(config.CAPTURE_AUTO_ZERO_TOOL)
    use_current_as_base: bool = bool(config.CAPTURE_USE_CURRENT_AS_BASE)
    #: 走位速度百分比（来自急停条的倍率；采集建议 ≤20%）
    speed: int = 15

    # ---------------------------------------------------------------- 构造
    @classmethod
    def from_params(cls, params: Optional[Dict] = None) -> "CaptureSettings":
        """从界面参数字典构造（``capture_panel.settings()`` + 主窗口补的 speed）。

        认不出的键直接忽略 —— 界面加控件不该让采集层崩。
        """
        params = dict(params or {})
        data = cls()

        def take(key: str, caster) -> None:
            if params.get(key) is None:
                return
            try:
                setattr(data, key, caster(params[key]))
            except (TypeError, ValueError):
                pass

        take("target", lambda v: max(1, int(v)))
        take("min_distance_mm", float)
        take("min_angle_deg", float)
        take("frames_per_pose", lambda v: max(1, int(v)))
        take("retry_limit", lambda v: max(0, int(v)))
        take("skip_limit", lambda v: max(0, int(v)))
        take("min_corners", lambda v: max(4, int(v)))
        take("auto_zero_tool", bool)
        take("use_current_as_base", bool)
        take("speed", lambda v: min(100, max(1, int(v))))

        for key, size in (("range_mm", 3), ("range_deg", 3)):
            value = params.get(key)
            if isinstance(value, (list, tuple)) and len(value) == size:
                setattr(data, key, tuple(float(v) for v in value))

        settle = params.get("settle")
        if isinstance(settle, (list, tuple)) and len(settle) == 3:
            data.settle_ms = max(0, int(settle[0]))
            data.settle_speed_mm_s = max(0.0, float(settle[1]))
            data.settle_angle_deg_s = max(0.0, float(settle[2]))
        return data

    def to_dict(self) -> Dict:
        """JSON 友好（写进会话 ``meta.json``，事后复盘「这轮是什么参数」）。"""
        return {
            "target": self.target,
            "range_mm": list(self.range_mm),
            "range_deg": list(self.range_deg),
            "min_distance_mm": self.min_distance_mm,
            "min_angle_deg": self.min_angle_deg,
            "frames_per_pose": self.frames_per_pose,
            "retry_limit": self.retry_limit,
            "skip_limit": self.skip_limit,
            "settle": [self.settle_ms, self.settle_speed_mm_s, self.settle_angle_deg_s],
            "settle_timeout_s": self.settle_timeout_s,
            "min_corners": self.min_corners,
            "auto_zero_tool": self.auto_zero_tool,
            "use_current_as_base": self.use_current_as_base,
            "speed_percent": self.speed,
        }

    def describe(self) -> str:
        return (f"目标 {self.target} 个 · 位置 ±({self.range_mm[0]:g},{self.range_mm[1]:g},"
                f"{self.range_mm[2]:g})mm · 姿态 ±({self.range_deg[0]:g},{self.range_deg[1]:g},"
                f"{self.range_deg[2]:g})° · 每点 {self.frames_per_pose} 帧 · "
                f"速度 {self.speed}%")


# ====================================================================== 抽点
def pose_distance(left: Sequence[float], right: Sequence[float]) -> Tuple[float, float]:
    """两个 SDK 位姿的差 ``(平移 mm, 旋转 °)``。"""
    return transforms.difference(transforms.pose_to_matrix(list(left)),
                                transforms.pose_to_matrix(list(right)))


class PoseSampler:
    """围绕基准位姿抽随机点：均匀随机 + 轻量去重 + 可达性预检。

    去重规则与界面一致：**位置近于 ``min_distance_mm`` 且**姿态近于
    ``min_angle_deg`` 才算重复（只贴近一个不算 —— 位置不动、纯转手腕同样是
    有效样本，这正是手眼标定最需要的姿态激发）。
    """

    def __init__(
        self,
        base_pose: Sequence[float],
        settings: CaptureSettings,
        rng: Optional[random.Random] = None,
        validate: Optional[Callable[[Sequence[float]], List[float]]] = None,
    ) -> None:
        self.base = [float(v) for v in base_pose]
        self.settings = settings
        self.rng = rng or random.Random()
        self.validate = validate
        self.accepted: List[List[float]] = []
        self.rejected = 0

    # ---------------------------------------------------------------- 内部
    def _random_pose(self) -> List[float]:
        chance = self.rng.uniform
        dx, dy, dz = self.settings.range_mm
        drx, dry, drz = self.settings.range_deg
        pose = list(self.base)
        pose[0] += units.mm_to_m(chance(-dx, dx))
        pose[1] += units.mm_to_m(chance(-dy, dy))
        pose[2] += units.mm_to_m(chance(-dz, dz))
        pose[3] += units.deg_to_rad(chance(-drx, drx))
        pose[4] += units.deg_to_rad(chance(-dry, dry))
        pose[5] += units.deg_to_rad(chance(-drz, drz))
        return pose

    def _duplicate(self, pose: Sequence[float]) -> bool:
        """与已接受的样本「位置近 **且** 姿态近」⇒ 重复。"""
        for other in self.accepted:
            translation_mm, angle_deg = pose_distance(pose, other)
            if (translation_mm < self.settings.min_distance_mm
                    and angle_deg < self.settings.min_angle_deg):
                return True
        return False

    # ---------------------------------------------------------------- 接口
    def seed(self, poses: Sequence[Sequence[float]]) -> None:
        """把会话里已有的样本位姿喂进来（重跑/手动补采后继续采时不撞点位）。"""
        for pose in poses:
            if pose:
                self.accepted.append([float(v) for v in pose])

    def draw(self) -> Tuple[List[float], Optional[List[float]]]:
        """抽一个点，返回 ``(位姿, 关节角 | None)``。

        :raises CaptureError: 抽满 ``MAX_DRAW_ATTEMPTS`` 次仍不可用
            （范围太窄导致去重永远不过，或工作空间里没有可达点）
        """
        for _ in range(MAX_DRAW_ATTEMPTS):
            pose = self._random_pose()
            if self._duplicate(pose):
                self.rejected += 1
                continue
            joints = None
            if self.validate is not None:
                try:
                    joints = self.validate(pose)
                except CaptureUnreachable:
                    self.rejected += 1
                    continue
            self.accepted.append(pose)
            return pose, joints
        raise CaptureError(
            f"连续抽了 {MAX_DRAW_ATTEMPTS} 个点都不可用（去重挡掉 {self.rejected} 个）——"
            "随机范围可能太窄，或机械臂够不到这片区域；换个基准位姿/放大范围再试"
        )


# ====================================================================== 采集
class CaptureRunner:
    """一轮采集的执行体（自动 N 点 / 手动单点共用同一套抓取-检测-存盘流程）。

    :param settings: :class:`CaptureSettings`
    :param camera: ``LocalD405`` 风格对象（``capture(frames) -> dict``）
    :param writer: :class:`calib.dataset.SessionWriter`
    :param robot: 机械臂客户端（可传 ``None`` ⇒ 手动模式且未连接机械臂）
    :param analyzer: ``camera.preview.PreviewDetector`` 风格对象；``None`` 时懒建
    :param on_event: ``(kind, payload)`` 事件出口（GUI 侧转成 Qt 信号）
    :param rng: 随机数发生器（干跑测试传固定种子）
    """

    def __init__(
        self,
        *,
        settings: CaptureSettings,
        camera: Any,
        writer: Any,
        robot: Any = None,
        analyzer: Any = None,
        on_event: Optional[EventHook] = None,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.settings = settings
        self.camera = camera
        self.writer = writer
        self.robot = robot
        self._analyzer = analyzer
        self.on_event = on_event
        self.rng = rng or random.Random()

        self._paused = threading.Event()
        self._abort_reason = ""
        #: IK 的参考关节角（逆解收敛到哪一组解）。每次抽点都去读一次当前位姿太贵，
        #: 这里缓存最近一次用过的关节角，解出来的姿态更连续、也不会突然翻腕
        self._ik_reference: Optional[List[float]] = None
        #: ②页"整场常驻流"的规格摘要（``open_session()`` 成功后非 None）。
        #: 见 :meth:`_open_session_stream` / :meth:`_capture_frames`
        self._session_stream: Optional[Dict] = None
        self.counts: Dict[str, int] = {"done": 0, "failed": 0, "retries": 0,
                                       "skipped": 0, "target": settings.target}

    # ---------------------------------------------------------------- 控制
    def request_pause(self, paused: bool) -> None:
        """暂停 / 继续。**只落在点位之间**：走位、抓帧中途不会停。"""
        if paused:
            self._paused.set()
        else:
            self._paused.clear()

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    def abort(self, reason: str = "用户中止") -> None:
        """请求中止（在下一个安全点生效；不会把正在走的轨迹打断）。"""
        self._abort_reason = reason or "用户中止"
        self._paused.clear()  # 暂停中也能中止

    @property
    def aborted(self) -> bool:
        return bool(self._abort_reason)

    def _gate(self) -> None:
        """安全点：暂停等待 + 中止检查。"""
        while self._paused.is_set():
            if self._abort_reason:
                raise CaptureAborted(self._abort_reason)
            time.sleep(0.1)
        if self._abort_reason:
            raise CaptureAborted(self._abort_reason)

    # ---------------------------------------------------------------- 事件
    def _emit(self, kind: str, payload: Optional[Dict] = None) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(kind, dict(payload or {}))
        except Exception:  # noqa: BLE001 - 事件通道坏了不能影响采集
            pass

    def _log(self, level: str, message: str) -> None:
        self._emit("log", {"level": level, "message": message})
        # 顺带落一份到会话目录：2026-09-29 复盘时 GUI 日志没落盘，
        # "已回退到 848×480" 这种关键 WARN 事后查不到，只能靠逐帧反推
        try:
            directory = getattr(self.writer, "directory", None)
            if not directory:
                return
            line = f"[{time.strftime('%H:%M:%S')}] [{level}] {message}\n"
            with open(Path(directory) / "capture.log", "a", encoding="utf-8") as handle:
                handle.write(line)
        except Exception:  # noqa: BLE001 - 日志落盘失败不影响采集
            pass

    def _state(self, text: str, level: str = "run") -> None:
        self._emit("state", {"text": text, "level": level})

    def _push_progress(self) -> None:
        self._emit("progress", dict(self.counts))

    def _push_sample(self, data: Dict) -> None:
        self._emit("sample", data)

    # ---------------------------------------------------------------- 依赖
    def _detector(self):
        """检出器（懒建：没装 cv2 / 板 json 缺失时在这里给一次清楚的报错）。"""
        if self._analyzer is None:
            from camera.preview import PreviewDetector

            self._analyzer = PreviewDetector(
                on_log=lambda level, message: self._log(level, f"[检出] {message}"))
        return self._analyzer

    # ---------------------------------------------------------------- 会话常驻流
    def _open_session_stream(self) -> None:
        """开场把"整场常驻流"开起来（相机不支持/未启用时静默回退每拍开关）。"""
        if not bool(getattr(config, "CAPTURE_SESSION_HOLD_STREAM", True)):
            return
        opener = getattr(self.camera, "open_session", None)
        if opener is None:
            return  # 假相机/旧对象没有会话接口：回退每拍 capture()（行为与从前一致）
        self._state("准备（开整场常驻流）", "run")
        try:
            summary = opener()
        except Exception as exc:  # noqa: BLE001 - 开不出来别硬采（宁可不出数据）
            raise CaptureError(f"开场开流失败：{exc}") from exc
        self._session_stream = dict(summary or {})
        spec = tuple(self._session_stream.get("spec") or ())
        streams = tuple(self._session_stream.get("streams") or ())
        if spec:
            self._log("INFO", f"整场常驻流：{spec[0]}×{spec[1]}@{spec[2]} + "
                              f"{'/'.join(streams) if streams else '仅彩色'}"
                              "（整场复用，不再每拍开关）")
        if self._session_stream.get("degraded"):
            self._log("WARN", "本场是首选出不了帧后的**整场统一下调**：所有样本规格"
                              "一致（仍可标定，精度略降；详见相机侧 WARN）")
        try:
            self.writer.update_meta(capture_stream=self._session_stream)
        except Exception as exc:  # noqa: BLE001 - 纯记录信息，失败不影响采集
            self._log("WARN", f"常驻流信息写入 meta 失败：{exc}")

    def _close_session_stream(self) -> None:
        """收尾关掉常驻流（中止/异常路径也必须走到）。"""
        if self._session_stream is None:
            return
        self._session_stream = None
        closer = getattr(self.camera, "close_session", None)
        if closer is None:
            return
        try:
            closer()
        except Exception as exc:  # noqa: BLE001 - 关闭失败只提示（数据已采完）
            self._log("WARN", f"常驻流关闭失败：{exc}")

    def _capture_frames(self, frames_n: int) -> Dict:
        """抓一组图：有常驻流走会话通道；掉流先按"原规格重开"再重试一次。"""
        session_capture = (getattr(self.camera, "capture_session", None)
                           if self._session_stream is not None else None)
        if session_capture is None:
            return self.camera.capture(frames_n)
        try:
            return session_capture(frames_n)
        except Exception as exc:  # noqa: BLE001 - 常驻流可能掉线：按原规格重开
            self._log("WARN", f"常驻流抓帧失败（{exc}）—— 尝试按原规格重开")
        reopener = getattr(self.camera, "reopen_session", None)
        if reopener is None:
            raise CaptureError("常驻流抓帧失败，且相机对象不支持重开")
        try:
            summary = reopener()
        except Exception as exc:  # noqa: BLE001 - 重开也失败：按致命处理
            raise CaptureError(f"会话流重开失败：{exc}") from exc
        self._session_stream = dict(summary or {})
        try:
            self.writer.update_meta(capture_stream=self._session_stream)
        except Exception as exc:  # noqa: BLE001
            self._log("WARN", f"会话流信息补写 meta 失败：{exc}")
        return session_capture(frames_n)

    def _note_session(self) -> None:
        """把板参数（含哈希）与采集设置写进会话 ``meta.json``。

        这两样东西决定了「这批数据是怎么来的」，Phase E 复盘时必须能追溯到；
        放在采集层写（而不是交给界面拼）—— 无论谁调 runner，会话都是完整的。
        """
        update: Dict[str, Any] = {"settings": self.settings.to_dict()}
        try:
            spec = getattr(self._detector(), "spec", None)
            if spec is not None:
                update["board"] = spec.to_dict()
        except Exception as exc:  # noqa: BLE001 - 纯记录信息，失败不影响采集
            self._log("WARN", f"板参数写入会话 meta 失败：{exc}")
        if self.robot is not None:
            # 只补地址：型号/轴数/力传感器由界面层连接时拿到，这里不覆盖
            robot_meta = dict(self.writer.meta.get("robot") or {})
            robot_meta.setdefault("address", getattr(self.robot, "address", ""))
            update["robot"] = robot_meta
        try:
            self.writer.update_meta(**update)
        except Exception as exc:  # noqa: BLE001
            self._log("WARN", f"会话 meta 更新失败：{exc}")

    def _warn_if_over_tight(self) -> None:
        """去重阈值 ≥ 随机范围时提醒一句。

        去重规则是「位置近 **且** 姿态近才算重复」，所以只有当**所有**方向的
        行程都比阈值小时才会抽不出点（表现为「连续抽了 200 个点都不可用」）。
        提前说一句，比让人对着那条报错猜要省事。
        """
        settings = self.settings
        translation_tight = max(settings.range_mm) <= settings.min_distance_mm
        rotation_tight = max(settings.range_deg) <= settings.min_angle_deg
        if translation_tight and rotation_tight:
            self._log("WARN",
                      f"去重阈值（{settings.min_distance_mm:g}mm 且 "
                      f"{settings.min_angle_deg:g}°）不小于随机范围"
                      f"（±{settings.range_mm[0]:g}/{settings.range_mm[1]:g}/"
                      f"{settings.range_mm[2]:g}mm、"
                      f"±{settings.range_deg[0]:g}/{settings.range_deg[1]:g}/"
                      f"{settings.range_deg[2]:g}°）—— 抽点会大量判重，"
                      "建议把去重调小或把范围放宽")
        elif translation_tight or rotation_tight:
            self._log("INFO", "去重阈值接近随机范围：样本会更稀疏（不行就把去重调小）")

    def _validate_pose(self, pose: Sequence[float]) -> Optional[List[float]]:
        """可达性预检：IK + 关节限位。不可达抛 :class:`CaptureUnreachable`。"""
        if self.robot is None:
            return None
        try:
            joints = self.robot.inverse_kinematics(list(pose), self._ik_reference)
        except Exception as exc:  # noqa: BLE001 - 无解/奇异点都算「这个点不行」
            raise CaptureUnreachable(f"逆解失败：{exc}") from exc
        try:
            violations = self.robot.joint_limit_violations(joints)
        except Exception:  # noqa: BLE001 - 限位读不到不该挡住抽点
            violations = []
        if violations:
            raise CaptureUnreachable("关节越限：" + "；".join(violations[:2]))
        self._ik_reference = [float(v) for v in joints]
        return joints

    # ---------------------------------------------------------------- 单样本
    def _analyze_best(self, files: Sequence[Path], meta: Optional[Dict]) -> Dict:
        """逐帧检测 + PnP，选「角点最多、重投影最小」的一帧。

        :returns: ``{ok, reason, best:{analysis…}, attempts:[每帧摘要…]}``
        """
        analyzer = self._detector()
        attempts: List[Dict] = []
        best: Optional[Dict] = None

        for path in files:
            try:
                result = analyzer.analyze(str(path), meta, solve=True)
            except Exception as exc:  # noqa: BLE001 - 单帧检测失败换下一帧
                attempts.append({"file": Path(path).name, "ok": False,
                                 "message": f"检测异常：{exc}"})
                continue
            attempts.append({
                "file": Path(path).name,
                "ok": bool(result.get("ok")),
                "corners": int(result.get("corners") or 0),
                "markers": int(result.get("markers") or 0),
                "message": result.get("message", ""),
                "pnp": (result.get("pnp") or {}).get("ok"),
                "rms_px": (result.get("pnp") or {}).get("rms_px"),
            })
            if not result.get("ok"):
                continue
            if int(result.get("corners") or 0) < self.settings.min_corners:
                continue
            pnp = result.get("pnp") or {}
            if not pnp.get("ok"):
                continue
            score = (int(result.get("corners") or 0), -float(pnp.get("rms_px") or 0.0))
            if best is None or score > best["score"]:
                best = {"score": score, "path": path, "analysis": result, "pnp": pnp}

        if best is None:
            hint = attempts[-1]["message"] if attempts else "没有可用帧"
            return {"ok": False, "reason": f"没有可用帧（{hint}）", "attempts": attempts}
        return {"ok": True, "reason": "", "best": best["analysis"],
                "pnp": best["pnp"], "path": str(best["path"]), "attempts": attempts}

    def _capture_at(
        self,
        index: int,
        pose: Optional[Sequence[float]],
        *,
        source: str,
        move: bool,
        speed: int,
    ) -> Dict:
        """走位（可选）+ 抓帧 + 检测 + 存盘，返回 ``{ok, fatal, reason, ...}``。"""
        started = time.monotonic()
        label = f"pose_{int(index):03d}"
        actual_pose: Optional[List[float]] = None
        joints: Optional[List[float]] = None

        # ---------------------------------------------------------- 走位
        if move:
            if self.robot is None:
                raise CaptureError("自动采集需要机械臂连接（robot=None）")
            self._state(f"{label}：移动到目标位姿（速度 {speed}%）")
            try:
                self.robot.movej_p([float(v) for v in pose], speed)
            except Exception as exc:  # noqa: BLE001 - 规划失败 ⇒ 换点重抽
                return {"ok": False, "fatal": False, "reason": f"走位失败：{exc}"}

            self._state(f"{label}：等待停稳（静止 {self.settings.settle_ms}ms）")
            try:
                settled = self.robot.wait_until_settled(
                    self.settings.settle_ms,
                    self.settings.settle_speed_mm_s,
                    self.settings.settle_angle_deg_s,
                    self.settings.settle_timeout_s,
                )
            except Exception as exc:  # noqa: BLE001
                return {"ok": False, "fatal": False, "reason": f"停稳判定失败：{exc}"}
            if not settled:
                return {"ok": False, "fatal": False,
                        "reason": self._settle_timeout_reason()}

        # ---------------------------------------------------------- 回读位姿
        if self.robot is not None:
            try:
                state = self.robot.get_state()
                actual_pose = [float(v) for v in (state.get("pose") or [])] or None
                joints = [float(v) for v in (state.get("joint") or [])] or None
            except Exception as exc:  # noqa: BLE001 - 读位姿失败不该毁掉这一轮的图
                self._log("WARN", f"{label}：回读位姿失败（{exc}）—— 本样本没有位姿")
        if actual_pose is None and pose is not None:
            actual_pose = [float(v) for v in pose]

        # ---------------------------------------------------------- 抓帧
        frames_n = max(1, int(self.settings.frames_per_pose))
        self._state(f"{label}：连抓 {frames_n} 帧")
        try:
            captured = self._capture_frames(frames_n)
        except Exception as exc:  # noqa: BLE001 - 相机问题 ⇒ 整轮中止（换点救不了）
            return {"ok": False, "fatal": True, "reason": f"抓图失败：{exc}"}
        files = [Path(str(item)) for item in (captured.get("files") or [])]
        if not files:
            return {"ok": False, "fatal": True, "reason": "抓图返回了 0 个文件"}
        try:
            self.writer.set_camera(captured.get("meta"))
        except ValueError as exc:
            return {"ok": False, "fatal": True, "reason": str(exc)}

        # ---------------------------------------------------------- 检测
        self._state(f"{label}：ChArUco 检测 + PnP")
        found = self._analyze_best(files, captured.get("meta"))
        if not found["ok"]:
            return {"ok": False, "fatal": False, "reason": found["reason"],
                    "attempts": found.get("attempts"), "files": files,
                    "actual_pose": actual_pose, "joints": joints,
                    "captured": captured}

        pnp = found["pnp"]
        analysis = found["best"]
        elapsed = time.monotonic() - started

        # ---------------------------------------------------------- 存盘
        self._state(f"{label}：存盘")
        payload = self._sample_payload(
            source=source, pose=actual_pose, joints=joints, pnp=pnp,
            analysis=analysis, attempts=found.get("attempts") or [],
            elapsed=elapsed, camera_meta=captured.get("meta") or {},
            note=self._pose_note(source, actual_pose),
        )
        try:
            folder = self.writer.save_sample(
                index, payload, frames=files,
                overlay=Path(str(analysis.get("overlay"))) if analysis.get("overlay") else None,
                extra=captured.get("extra"),
            )
        except Exception as exc:  # noqa: BLE001 - 写盘失败 ⇒ 换点没用，先报出来
            return {"ok": False, "fatal": True, "reason": f"存盘失败：{exc}"}

        return {
            "ok": True, "fatal": False, "reason": "",
            "index": int(index), "folder": folder,
            "actual_pose": actual_pose, "joints": joints,
            "pnp": pnp, "analysis": analysis, "elapsed": elapsed,
            "overlay": str(folder / "overlay.jpg") if analysis.get("overlay") else "",
            "source": source,
        }

    # ---------------------------------------------------------------- 载荷
    def _settle_timeout_reason(self) -> str:
        """停稳超时的原因文案：有诊断数据时带上峰值与清零次数，便于事后定位。

        ``last_settle_stats`` 只有真 :class:`~robot.arm_client.ArmClient` 才有
        （假机器人/替身没有）—— 读不到就退回基础文案，自检不受影响。
        """
        base = f"停稳超时（>{self.settings.settle_timeout_s:g}s）"
        stats = getattr(self.robot, "last_settle_stats", None)
        if not isinstance(stats, dict):
            return base
        try:
            peak_lin = float(stats.get("max_linear_m_s") or 0.0) * 1000.0
            peak_ang = math.degrees(float(stats.get("max_angular_rad_s") or 0.0))
            resets = int(stats.get("resets") or 0)
        except (TypeError, ValueError):
            return base
        return (f"停稳超时（>{self.settings.settle_timeout_s:g}s"
                f" · 峰值 线 {peak_lin:.2f}mm/s · 角 {peak_ang:.2f}°/s"
                f" · 清零 {resets} 次）")

    @staticmethod
    def _pose_note(source: str, pose: Optional[Sequence[float]]) -> str:
        if pose is None:
            return ("采集时机械臂未连接：本样本只有图像 + 检测结果，"
                    "**没有位姿**，不能参与手眼标定")
        if source == "manual":
            return "手动单点采集（不做随机走位；位姿为触发那一刻的回读值）"
        return ""

    @staticmethod
    def _sample_payload(
        *, source: str, pose: Optional[Sequence[float]], joints: Optional[Sequence[float]],
        pnp: Dict, analysis: Dict, attempts: Sequence[Dict], elapsed: float,
        camera_meta: Dict, note: str = "",
    ) -> Dict:
        """拼 ``pose.json``（键名见 calib/dataset.py 的模块 docstring）。"""
        payload: Dict[str, Any] = {
            "source": source,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "flange_pose": [float(v) for v in pose] if pose else None,
            "flange_pose_display": units.pose_to_display(list(pose)) if pose else None,
            "flange_matrix": transforms.pose_to_matrix(list(pose)).tolist() if pose else None,
            "joint_deg": [float(v) for v in joints] if joints else None,
            "T_cam_board": (pnp.get("T_cam_board").tolist()
                            if hasattr(pnp.get("T_cam_board"), "tolist") else pnp.get("T_cam_board")),
            "board": {
                "corners": int(pnp.get("count") or 0),
                "markers": int(pnp.get("markers") or 0),
                "rms_px": float(pnp.get("rms_px") or 0.0),
                "max_px": float(pnp.get("max_px") or 0.0),
                "distance_m": float(pnp.get("distance_m") or 0.0),
                "inner_corners": int(analysis.get("inner") or 0),
                "tvec": list(pnp.get("tvec") or []),
                "rvec": list(pnp.get("rvec") or []),
            },
            "camera": {
                "color": camera_meta.get("color"),
                "intrinsics": camera_meta.get("color_intrinsics"),
                "streams": camera_meta.get("enabled_streams"),
                "depth_scale_m": camera_meta.get("depth_scale_m"),
            },
            "detect_message": analysis.get("message", ""),
            "attempts": list(attempts),
            "elapsed_s": round(float(elapsed), 3),
            "note": note,
        }
        return payload

    def _row_for(self, index: int, sample: Dict) -> List[str]:
        """采集页样本表的一行（列定义见 ``ui/panels/capture_panel.SAMPLE_COLUMNS``）。"""
        row = [f"{int(index):03d}", "", "—", "—", "—", "—", "—", "—", "—", "—", "—"]
        pose = sample.get("actual_pose")
        if pose:
            for offset, value in enumerate(units.pose_to_display(list(pose))):
                row[2 + offset] = f"{value:+.1f}"
        pnp = sample.get("pnp") or {}
        if pnp:
            row[8] = str(int(pnp.get("count") or 0))
            row[9] = f"{float(pnp.get('rms_px') or 0.0):.2f}"
        row[10] = f"{float(sample.get('elapsed') or 0.0):.1f}"
        return row

    # ---------------------------------------------------------------- 自动
    def _enter_zero_tool(self) -> Optional[str]:
        """切零工具系（标定必须记法兰位姿），返回切换前的名字用于恢复。"""
        if not self.settings.auto_zero_tool or self.robot is None:
            return None
        try:
            previous = self.robot.ensure_zero_tool_frame()
        except Exception as exc:  # noqa: BLE001 - 切不过去就别采（否则整批数据偏）
            raise CaptureError(f"切换零工具系失败：{exc}") from exc
        self._log("INFO", f"已切到零工具系 flange0（切换前：{previous or '无'}）"
                          "—— 采集记录的是法兰位姿")
        return previous

    def _restore_tool(self, previous: Optional[str]) -> None:
        if not previous or self.robot is None:
            return
        try:
            self.robot.restore_tool_frame(previous)
            self._log("INFO", f"已恢复工具系：{previous}")
        except Exception as exc:  # noqa: BLE001 - 恢复失败只提示（数据已经采完）
            self._log("WARN", f"恢复工具系失败（不影响已采数据）：{exc}")

    def run_auto(self, base_pose: Sequence[float], speed: Optional[int] = None) -> Dict:
        """自动采 N 个样本：以 ``base_pose``（SDK 单位 m/rad）为中心随机走位。

        开场先开一条**整场常驻**的相机流（相机支持时）——整场复用同一条管线，
        避免"每拍开流偶发 → 中途降级 → 一场里混分辨率"（2026-09-29 教训）；
        收尾/中止/异常路径统一关流（:meth:`_close_session_stream`）。

        :returns: 收尾摘要 ``{status, done, failed, retries, skipped, target, reason}``
        :raises CaptureError: 相机/存盘这类致命问题（整轮中止）
        """
        if self.robot is None:
            raise CaptureError("自动采集需要连接机械臂")
        speed = int(speed or self.settings.speed)

        self._log("INFO", f"开始自动采集：{self.settings.describe()}")
        self._log("INFO", "基准位姿（随机中心）：" + units.format_pose(list(base_pose)))
        self._state("准备（切零工具系 + 抽点）", "run")
        self._push_progress()

        previous_tool = None
        status = "finished"
        reason = ""
        try:
            # 板参数读不到 / 没装 cv2：在走第一个点位之前就失败（否则白跑一轮）
            self._detector()
            self._note_session()
            self._open_session_stream()
            self._warn_if_over_tight()
            previous_tool = self._enter_zero_tool()
            try:  # IK 参考角：从当前关节角起步（解出的姿态更连续）
                self._ik_reference = [float(v) for v in
                                      (self.robot.get_state().get("joint") or [])] or None
            except Exception:  # noqa: BLE001 - 读不到就让 SDK 用自己的默认参考
                self._ik_reference = None
            sampler = PoseSampler(base_pose, self.settings, self.rng,
                                  validate=self._validate_pose)
            sampler.seed(self.writer.existing_poses())

            while self.counts["done"] < self.settings.target:
                self._gate()
                self._run_slot(sampler, speed)
                self._push_progress()

            self._state(f"采集完成：成功 {self.counts['done']} 个", "done")
            self._log("INFO", f"采集完成：成功 {self.counts['done']} · "
                              f"跳过 {self.counts['skipped']} · "
                              f"重试 {self.counts['retries']}")
        except CaptureAborted as exc:
            status, reason = "aborted", str(exc)
            self._state(f"采集已中止：{reason}", "warn")
            self._log("WARN", f"采集已中止：{reason}（已采到的样本保留在会话目录里）")
        except CaptureError as exc:
            status, reason = "failed", str(exc)
            self._state(f"采集失败：{reason}", "error")
            self._log("ERROR", f"采集失败：{reason}")
        except Exception as exc:  # noqa: BLE001 - 板 json / cv2 / SDK 这类初始化问题
            status, reason = "failed", f"{type(exc).__name__}: {exc}"
            self._state(f"采集失败：{reason}", "error")
            self._log("ERROR", f"采集失败（未预期异常）：{reason}")
        finally:
            self._close_session_stream()
            self._restore_tool(previous_tool)

        summary = {"status": status, "mode": "auto", "reason": reason, **self.counts}
        try:
            self.writer.finish(status, self.counts, extra={"reason": reason})
        except Exception as exc:  # noqa: BLE001 - 收尾写不进去不影响数据
            self._log("WARN", f"会话收尾状态写入失败：{exc}")
        return summary

    def _run_slot(self, sampler: PoseSampler, speed: int) -> None:
        """跑一个 slot（抽点 → 采集 → 失败重抽 → 超限跳过）。"""
        index = self.writer.next_index()
        self._state(f"pose_{index:03d}：抽点 + 可达性预检", "run")
        try:
            pose, joints = sampler.draw()
        except CaptureError as exc:
            # 抽不出点：整个工作区都不可用，再采下去没有意义
            raise CaptureError(str(exc)) from exc

        if joints:
            self._log("INFO", f"pose_{index:03d} 目标位姿 " + units.format_pose(list(pose))
                              + f"（逆解 J1={joints[0]:+.1f}°…）")

        attempts = 0
        while True:
            attempts += 1
            self._gate()
            result = self._capture_at(index, pose, source="auto", move=True, speed=speed)
            if result["ok"]:
                self.counts["done"] += 1
                self._log("INFO",
                          f"pose_{index:03d} 完成：角点 {int(result['pnp'].get('count') or 0)} · "
                          f"重投影 {float(result['pnp'].get('rms_px') or 0):.2f}px · "
                          f"{result['elapsed']:.1f}s → {Path(result['folder']).name}")
                self._push_sample({
                    "index": index, "status": "ok",
                    "row": self._row_for(index, result),
                    "overlay": result.get("overlay") or "",
                    "message": "",
                })
                return

            if result.get("fatal"):
                # 相机/存盘问题：不是点位不好，换点救不了 ⇒ 整轮中止
                raise CaptureError(result["reason"])
            if result.get("files"):
                # 图抓到了但没检出：帧留在 preview/ 里备查（不占会话样本目录）
                self._log("WARN", f"pose_{index:03d} 检出失败：{result['reason']}"
                                  "（帧留在 preview/ 里，可先看图再调范围）")
            else:
                self._log("WARN", f"pose_{index:03d} 采集失败：{result['reason']}")

            if attempts > self.settings.retry_limit:
                self.counts["failed"] += 1
                self.counts["skipped"] += 1
                self._push_sample({"index": index, "status": "fail",
                                   "row": self._row_for(index, {}), "message": result["reason"]})
                self._log("WARN", f"pose_{index:03d} 重试 {attempts - 1} 次仍失败，跳过"
                                  f"（累计跳过 {self.counts['skipped']}/{self.settings.skip_limit}）")
                if self.counts["skipped"] > self.settings.skip_limit:
                    raise CaptureError(
                        f"连续失败过多：本 slot 跳过 {self.counts['skipped']} 个 > 上限 "
                        f"{self.settings.skip_limit} —— 停下来说明天花板/距离/范围要调"
                        "（相机能不能看到板？建议先开①页自动预览看一眼）"
                    )
                return

            self.counts["retries"] += 1
            self._push_sample({"index": index, "status": "retry",
                               "row": self._row_for(index, {}), "message": result["reason"]})
            self._state(f"pose_{index:03d}：换点重抽（第 {attempts} 次重试）", "warn")
            self._push_progress()
            pose, joints = sampler.draw()

    # ---------------------------------------------------------------- 手动
    def run_manual(self, pose: Optional[Sequence[float]] = None,
                   joints: Optional[Sequence[float]] = None) -> Dict:
        """手动单点采集：不动机械臂，就地抓帧 → 检测 → 存盘。

        机械臂没连接也能用（只验证「抓图 + 检测 + 存盘」链路）；
        这种情况下样本没有位姿，日志与表格里都会明说。
        """
        try:
            self._detector()  # 板参数读不到 / 没装 cv2：给一条能照着修的错误
        except Exception as exc:  # noqa: BLE001
            raise CaptureError(f"检出器初始化失败：{exc}") from exc
        self._note_session()
        index = self.writer.next_index()
        pose = [float(v) for v in pose] if pose else None
        joints = [float(v) for v in joints] if joints else None
        if pose:
            self._log("INFO", f"手动单点采集 pose_{index:03d} 位姿 " + units.format_pose(pose))
        else:
            self._log("WARN", "手动单点采集：拿不到位姿（机械臂未连接）——"
                              "本样本只验证链路，不参与标定")

        self._state(f"pose_{index:03d}：抓帧 + 检测（手动，不走位）", "run")
        result = self._capture_at(index, pose, source="manual", move=False,
                                  speed=self.settings.speed)
        if not result["ok"]:
            if result.get("fatal"):
                raise CaptureError(result["reason"])
            self._state(f"pose_{index:03d} 未检出：{result['reason']}", "error")
            self._push_sample({"index": index, "status": "fail",
                               "row": self._row_for(index, {}), "message": result["reason"]})
            self._log("WARN", f"手动单点采集失败：{result['reason']}")
            return {"status": "failed", "mode": "manual", "reason": result["reason"],
                    **self.counts}

        self.counts["done"] += 1
        status = "ok" if pose else "warn"
        self._push_sample({
            "index": index, "status": status,
            "row": self._row_for(index, result),
            "overlay": result.get("overlay") or "", "message": "",
        })
        self._log("INFO", f"手动单点采集完成 pose_{index:03d}："
                          f"角点 {int(result['pnp'].get('count') or 0)} · "
                          f"重投影 {float(result['pnp'].get('rms_px') or 0):.2f}px")
        self._state(f"手动单点采集完成（pose_{index:03d}）", "done")
        self.writer.finish("manual", self.counts)
        return {"status": "finished", "mode": "manual", "index": index, **self.counts}
