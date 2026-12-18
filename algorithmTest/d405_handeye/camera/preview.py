# -*- coding: utf-8 -*-
"""预览检出：在刚抓回来的彩色图上做 ChArUco 检测，并输出叠加图。

用途是**对位**（连接与示教页）：拖动/点动时打开自动预览，看到板被检出、
角点数稳定，就说明位置合适，可以「记录基准位姿」了。

设计：
* ``cv2`` 与 ``calib.board`` 都**延迟导入** —— 没装 OpenCV 或板 json 缺失时，
  抓图看画面仍然可用，只是检出降级成一句提示；
* 首次拿到 ``meta.json`` 后把内参交给检测器（角点细化更准）；
* 叠加图存成 ``overlay.jpg``（与 color_XX.jpg 同目录），界面直接显示它。
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from camera import OPENCV_DISTORTION


class PreviewDetector:
    """ChArUco 检出 + 叠加图（Qt-free，在工作线程里跑）。

    :meth:`annotate` 给「连接与示教」页的对位预览用（只要检出 + 叠加图）；
    :meth:`analyze` 在此基础上多给一份 PnP（``C = 相机←板``），采集页每个点位
    就是用它挑帧、算重投影误差 —— 两条路径共用同一份检出代码，避免「预览能
    检出、采集却检不出」这类只在一条路径上出现的怪问题。
    """

    def __init__(self, on_log: Optional[Callable[[str, str], None]] = None) -> None:
        self.on_log = on_log
        self._detector = None
        self._camera_set = False
        #: 已应用内参的"指纹"（fx/fy/ppx/ppy/coeffs）—— meta 变化就重建检出器
        self._intr_fingerprint = None
        #: 内参（``analyze(solve=True)`` 做 PnP 用；没内参时为 ``None``）
        self._matrix = None
        self._dist = None

    # ================================================================ 内部
    def _log(self, level: str, message: str) -> None:
        if self.on_log is not None:
            try:
                self.on_log(level, message)
                return
            except Exception:  # noqa: BLE001
                pass

    def _ensure_detector(self):
        """懒加载 BoardDetector（第一次检出时才需要 cv2 与板 json）。"""
        if self._detector is None:
            from calib.board import BoardDetector  # 延迟导入：见模块 docstring

            self._detector = BoardDetector()
            self._log("INFO", f"预览检出已就绪：{self._detector.spec.describe()}")
        return self._detector

    def _apply_intrinsics(self, meta: Optional[dict]) -> None:
        """把 meta.json 里的彩色内参交给检测器（**按内参指纹变化更新**）。

        为什么不是"只设一次"：一场采集里相机流可能回退/重开后分辨率变化，
        每个样本的 meta 都带当时真实的内参。2026-09-29 的会话就是首帧把
        848×480 内参锁死，后面 19 个 1280×720 样本全用它解 PnP，解算直接崩掉。
        """
        if not meta:
            return
        intr = meta.get("color_intrinsics") or {}
        fx = intr.get("fx")
        if not fx:
            return
        import numpy as np

        coeffs = [float(v) for v in (intr.get("coeffs") or [])]
        if intr.get("model") != OPENCV_DISTORTION or len(coeffs) not in (5, 8):
            coeffs = coeffs[:5] if len(coeffs) >= 5 else [0.0] * 5
        fingerprint = (
            float(intr["fx"]), float(intr.get("fy", 0.0)),
            float(intr.get("ppx", 0.0)), float(intr.get("ppy", 0.0)),
            tuple(coeffs),
        )
        if self._camera_set and fingerprint == self._intr_fingerprint:
            return

        matrix = np.array(
            [[float(intr["fx"]), 0.0, float(intr.get("ppx", 0.0))],
             [0.0, float(intr.get("fy", 0.0)), float(intr.get("ppy", 0.0))],
             [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        dist = np.array(coeffs, dtype=np.float64)
        first = not self._camera_set
        self._ensure_detector().set_camera(matrix, dist)
        self._matrix = matrix
        self._dist = dist
        self._camera_set = True
        self._intr_fingerprint = fingerprint
        self._log("INFO", "检出器已加载相机内参（来自 meta.json，角点细化更准）" if first
                  else f"检出器相机内参已更新（fx={fingerprint[0]:.1f} —— meta 变化，"
                       "通常是分辨率切换）")

    # ================================================================ 公开接口
    @property
    def spec(self):
        """当前标定板参数（懒建检出器后可取）。

        采集页用它把板参数哈希写进会话 ``meta.json`` —— 事后能确认这批数据
        用的是哪块板（换板不改参数 = 系统性误差，必须可追溯）。
        """
        return self._ensure_detector().spec

    def analyze(self, jpg_path: str, meta: Optional[dict] = None,
                solve: bool = False) -> dict:
        """检出 ``jpg_path`` 里的板，写 ``overlay.jpg``。

        :param solve: ``True`` 时对最佳帧做 PnP（需要 meta 里带内参）
        :returns: ``{ok, corners, inner, markers, message, overlay?, pnp?}``
            —— ``pnp`` 是 :meth:`calib.board.BoardDetector.solve_pnp` 的结果
            （``{ok, T_cam_board, rms_px, …}``）；没有内参时给 ``ok=False`` 的提示
        """
        import cv2

        detector = self._ensure_detector()
        self._apply_intrinsics(meta)

        image = cv2.imread(str(jpg_path))
        if image is None:
            return {"ok": False, "message": f"读图失败：{jpg_path}"}

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        detection = detector.detect(gray)
        inner = detector.spec.inner_corners

        if detection.ok:
            message = (f"角点 {detection.count}/{inner} · ArUco 码 {detection.markers}")
        else:
            message = f"未检出（{detection.reason}）"

        # 画在图上的文字只能用 ASCII：cv2.putText 不支持中文（会变成 ????），
        # 中文说明留给界面标签（set_detect_text）
        ascii_info = (f"corners {detection.count}/{inner}  aruco {detection.markers}"
                      if detection.ok else f"no board (aruco {detection.markers})")
        overlay_path = Path(jpg_path).with_name("overlay.jpg")
        canvas = detector.draw_overlay(image, detection, ascii_info)
        cv2.imwrite(str(overlay_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        result = {
            "ok": bool(detection.ok),
            "corners": int(detection.count),
            "inner": int(inner),
            "markers": int(detection.markers),
            "message": message,
            "overlay": str(overlay_path),
        }

        if solve:
            if self._matrix is None or self._dist is None:
                result["pnp"] = {"ok": False,
                                 "reason": "没有相机内参（meta.json 缺 color_intrinsics），无法 PnP"}
            elif not detection.ok:
                result["pnp"] = {"ok": False, "reason": detection.reason or "未检出"}
            else:
                pnp = detector.solve_pnp(detection, self._matrix, self._dist)
                result["pnp"] = pnp or {"ok": False, "reason": "solve_pnp 返回空"}
        return result

    def annotate(self, jpg_path: str, meta: Optional[dict] = None) -> dict:
        """检出 + 写叠加图（对位预览用；不做 PnP）。"""
        return self.analyze(jpg_path, meta, solve=False)
