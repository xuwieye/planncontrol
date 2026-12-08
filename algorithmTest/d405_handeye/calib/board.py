# -*- coding: utf-8 -*-
"""标定板：参数、ChArUco 检测、PnP、叠加绘制。

标定板坐标系（OpenCV 约定）：板平面上 ``z = 0``，原点在**左上角第一个方格的外角**，
``x`` 向右、``y`` 向下；本模块一律用**米**，这样 PnP 出来的 ``tvec`` 直接就是米，
和机械臂位姿单位一致。

计划书 §七 的坑：``squareLength`` / ``markerLength`` 填错会**系统性污染结果**，
而且看起来一切正常。所以板参数不写死在代码里 —— 只从 **``config.BOARD_JSON`` 指定的
那份 json**（打印时生成）读，并把参数哈希写进每次采集的 ``meta.json``，事后能追溯
用的是哪块板。**换板只改 ``config.py`` 那一行**，本文件里没有任何板参数的第二份副本。
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

import config
from utils import transforms

#: 检测到多少个字符码以上才尝试 PnP（少于 4 个角点解不出来，给点余量）
MIN_CORNERS_FOR_PNP = 6

#: ChArUco 内角点判定的「最少相邻 marker 数」（OpenCV 默认也是 2）。
#: 红外等低对比度图上 marker 检出少 → 内角点数跟着骤降；诊断工具
#: （``coordinateTest.py``）会在 IR 图上自动放宽到 1/0 多拿几个角点，
#: 采集/求解链路仍走默认 2（实测放宽**只增加角点**，已有角点位置逐位不变）。
DEFAULT_MIN_MARKERS = 2


# ====================================================================== 参数
@dataclass(frozen=True)
class BoardSpec:
    """一块 ChArUco 标定板的全部参数（长度单位 mm，只在文件里用）。"""

    #: 板参数**只有一处来源**：``config.BOARD_JSON`` 指向的 json。这里故意不给默认值 ——
    #: 写死一套「兜底板」会在 json 读不到时悄悄生效，变成系统性的标定误差
    cols: int
    rows: int
    square_mm: float
    marker_mm: float
    dictionary: str
    legacy_pattern: bool = False
    source_path: str = ""
    #: 建议工作距离（来自 json 的 ``print.advise_distance``）。纯提示：不参与计算、
    #: 也不进参数哈希（只有换板/换打印尺寸时才知道要不要改它）
    advise_distance: str = ""

    # ---------------------------------------------------------------- 派生量
    @property
    def inner_corners(self) -> int:
        """内角点总数（= (cols-1) × (rows-1)）。"""
        return (self.cols - 1) * (self.rows - 1)

    @property
    def physical_size_mm(self) -> Tuple[float, float]:
        return (self.cols * self.square_mm, self.rows * self.square_mm)

    @property
    def square_m(self) -> float:
        return self.square_mm / 1000.0

    @property
    def marker_m(self) -> float:
        return self.marker_mm / 1000.0

    def describe(self) -> str:
        return (f"ChArUco {self.cols}×{self.rows} · 方格 {self.square_mm:g}mm · "
                f"marker {self.marker_mm:g}mm · {self.dictionary}")

    def params_hash(self) -> str:
        """参数哈希：写进 meta.json，用来追溯当次标定用的是哪块板。"""
        payload = json.dumps({
            "cols": self.cols, "rows": self.rows,
            "square_mm": round(self.square_mm, 6), "marker_mm": round(self.marker_mm, 6),
            "dictionary": self.dictionary, "legacy_pattern": self.legacy_pattern,
        }, sort_keys=True, ensure_ascii=False)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]

    def to_dict(self) -> Dict:
        return {
            "cols": self.cols, "rows": self.rows,
            "square_mm": self.square_mm, "marker_mm": self.marker_mm,
            "dictionary": self.dictionary, "legacy_pattern": self.legacy_pattern,
            "inner_corners": self.inner_corners,
            "physical_size_mm": list(self.physical_size_mm),
            "params_hash": self.params_hash(),
            "describe": self.describe(),
            "advise_distance": self.advise_distance,
        }

    # ---------------------------------------------------------------- 构造
    @classmethod
    def from_dict(cls, data: Dict) -> "BoardSpec":
        """从 json 的 ``board`` 段构造。缺键**直接报错**（不猜、不兜底）。"""
        try:
            return cls(
                cols=int(data["cols"]),
                rows=int(data["rows"]),
                square_mm=float(data["square_mm"]),
                marker_mm=float(data["marker_mm"]),
                dictionary=str(data["dictionary"]),
                legacy_pattern=bool(data.get("legacy_pattern", False)),
                source_path=str(data.get("source_path", "")),
            )
        except KeyError as exc:
            raise ValueError(
                f"板参数 json 缺字段 {exc}（至少要 cols / rows / square_mm / "
                f"marker_mm / dictionary）"
            ) from exc

    @classmethod
    def from_json(cls, path) -> "BoardSpec":
        """从 ``config.BOARD_JSON`` 指向的那份 json（由标定板生成器产出）读参数。"""
        path = Path(path)
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        spec = cls.from_dict(data.get("board", data))
        advise = str((data.get("print") or {}).get("advise_distance", "") or "")
        return BoardSpec(**{**spec.__dict__, "source_path": str(path),
                            "advise_distance": advise})

    # ---------------------------------------------------------------- OpenCV
    def build(self) -> "cv2.aruco.CharucoBoard":
        """构造 OpenCV 的 ChArUco 板对象（单位用米）。"""
        identifier = getattr(cv2.aruco, self.dictionary, None)
        if identifier is None:
            raise ValueError(f"OpenCV 里没有这个字典：{self.dictionary}")
        # 注意：`cv2.aruco.DICT_5X5_100` 只是个枚举常量，
        # 要先用 getPredefinedDictionary 换成真正的字典对象
        dictionary = cv2.aruco.getPredefinedDictionary(identifier)
        board = cv2.aruco.CharucoBoard(
            (self.cols, self.rows), self.square_m, self.marker_m, dictionary
        )
        if self.legacy_pattern and hasattr(board, "setLegacyPattern"):
            board.setLegacyPattern(True)
        return board


class BoardConfigError(RuntimeError):
    """板参数读不到 / 不合法。采集必须因此停下（不能带着错的板参数继续跑）。"""


def default_spec() -> Optional[BoardSpec]:
    """当前正在用的板 = ``config.BOARD_JSON`` 指向的那份 json。

    以前是「扫 ``boards/*.json`` 取 mtime 最新」—— 太隐晦：谁碰一下旧文件就会静默
    换板，而板参数错 = 系统性标定误差。现在换板只改 ``config.py`` 一行。

    :returns: 读成功返回 spec；读不到返回 ``None``（并往 stderr 打一行原因）。
        调用方要么明确报错（``BoardDetector`` 会抛 ``BoardConfigError``），
        要么降级 —— 但**绝不编造一套参数**。
    """
    try:
        return BoardSpec.from_json(config.BOARD_JSON)
    except Exception as exc:  # noqa: BLE001 - 转成「看得见的失败」，不静默兜底
        print(f"[board] 读不到 config.BOARD_JSON={config.BOARD_JSON}："
              f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return None


# ====================================================================== 检测
@dataclass
class Detection:
    """一次检测的结果。"""

    ok: bool = False
    corners: Optional[np.ndarray] = None      # (N,1,2) float32 像素
    ids: Optional[np.ndarray] = None          # (N,1) int32
    markers: int = 0                          # 检出的 ArUco 码数量
    reason: str = ""                          # 失败原因（给人看）

    @property
    def count(self) -> int:
        return 0 if self.corners is None else int(len(self.corners))


class BoardDetector:
    """ChArUco 检测 + PnP。

    用法::

        detector = BoardDetector(BoardSpec.from_json("boards/xxx.json"))
        detection = detector.detect(gray)                  # 8bit 灰度图
        pose = detector.solve_pnp(detection, K, D)         # cam ← board
    """

    def __init__(self, spec: Optional[BoardSpec] = None,
                 min_markers: int = DEFAULT_MIN_MARKERS) -> None:
        spec = spec or default_spec()
        if spec is None:
            raise BoardConfigError(
                f"标定板参数读不到：config.BOARD_JSON = {config.BOARD_JSON}。"
                "先修好这份 json（板参数只有这一个来源）再采集。"
            )
        self.spec = spec
        self.board = self.spec.build()
        #: 内角点判定的最少相邻 marker 数（默认 :data:`DEFAULT_MIN_MARKERS`；
        #: 低对比度场景 —— 比如留档的红外图 —— 可放宽，见模块注释）
        self.min_markers = int(min_markers)
        self._build_detector()

    def _build_detector(self, camera_matrix=None, dist_coeffs=None) -> None:
        """建检测器；给了内参就一起交给它做角点细化。"""
        charuco_params = cv2.aruco.CharucoParameters()
        # 这几个字段在 4.7~4.11 之间名字没变，但都用 hasattr 兜一层，缺了也不该崩
        if hasattr(charuco_params, "tryRefineMarkers"):
            charuco_params.tryRefineMarkers = True
        if hasattr(charuco_params, "minMarkers"):
            charuco_params.minMarkers = self.min_markers
        if camera_matrix is not None:
            if hasattr(charuco_params, "cameraMatrix"):
                charuco_params.cameraMatrix = camera_matrix
            if hasattr(charuco_params, "distCoeffs") and dist_coeffs is not None:
                charuco_params.distCoeffs = dist_coeffs

        detector_params = cv2.aruco.DetectorParameters()
        for name in ("CORNER_REFINE_SUBPIX", "CORNER_REFINE_CONTOUR"):
            refine = getattr(cv2.aruco, name, None)
            if refine is not None and hasattr(detector_params, "cornerRefinementMethod"):
                detector_params.cornerRefinementMethod = refine
                break

        self._detector = cv2.aruco.CharucoDetector(self.board, charuco_params, detector_params)

    def set_camera(self, camera_matrix: np.ndarray, dist_coeffs: np.ndarray) -> None:
        """带上内参重建检测器（角点细化会更准）。"""
        self._build_detector(camera_matrix, dist_coeffs)

    # ---------------------------------------------------------------- 检测
    def detect(self, gray: np.ndarray) -> Detection:
        """在一张 8bit 灰度图上检测（IR 图直接用）。"""
        if gray is None or gray.size == 0:
            return Detection(reason="空图")
        if gray.dtype != np.uint8:
            gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        try:
            corners, ids, _marker_corners, marker_ids = self._detector.detectBoard(gray)
        except Exception as exc:  # noqa: BLE001 - 检测失败不该把采集流程打断
            return Detection(reason=f"检测异常：{exc}")

        markers = 0 if marker_ids is None else int(len(marker_ids))
        if corners is None or ids is None or len(corners) == 0:
            return Detection(ok=False, markers=markers,
                             reason=f"没检到内角点（ArUco 码 {markers} 个）")

        # OpenCV 5 may expose ChArUco corners as (N, 2), while OpenCV 4.x
        # normally returns (N, 1, 2).  The drawing and matchImagePoints APIs
        # require the canonical (N, 1, 2)/(N, 1) pair.
        corner_array = np.asarray(corners, dtype=np.float32)
        id_array = np.asarray(ids, dtype=np.int32).reshape(-1)
        if corner_array.size % 2 != 0:
            return Detection(ok=False, markers=markers,
                             reason=f"角点数组形状异常：{corner_array.shape}")
        corner_array = corner_array.reshape(-1, 1, 2)
        if len(corner_array) != len(id_array):
            return Detection(
                ok=False,
                markers=markers,
                reason=(f"角点与 ID 数量不一致："
                        f"{len(corner_array)} != {len(id_array)}"),
            )

        return Detection(ok=True, corners=corner_array,
                         ids=id_array.reshape(-1, 1), markers=markers)

    # ---------------------------------------------------------------- PnP
    def solve_pnp(self, detection: Detection, camera_matrix: np.ndarray,
                  dist_coeffs: np.ndarray, undistort: bool = True) -> Optional[Dict]:
        """解 ``T_cam←board``。

        .. note::
           按计划书要求**先 undistortPoints 再 PnP**（``undistort=True``，默认）：把像素点
           换算到归一化平面后，用单位内参求解。这样畸变误差在一次换算里处理干净，
           而不是让 PnP 在带畸变的像素上去拟合。
           关掉它（求解页的对照选项）就退回「带畸变的像素 + K/dist 直接 PnP」，
           重投影误差的算法两种情况下一致（都用 K/dist 投回原始像素比）。

        :returns: ``{ok, T_cam_board, rvec, tvec, rms_px, max_px, distance_m, count}``；
                  解不出来时 ``ok=False``
        """
        if detection is None or not detection.ok:
            return None
        if detection.count < MIN_CORNERS_FOR_PNP:
            return {"ok": False, "count": detection.count,
                    "reason": f"角点太少（{detection.count} < {MIN_CORNERS_FOR_PNP}）"}

        object_points, image_points = self.board.matchImagePoints(detection.corners,
                                                                 detection.ids)
        if object_points is None or len(object_points) < MIN_CORNERS_FOR_PNP:
            return {"ok": False, "count": detection.count, "reason": "matchImagePoints 失败"}

        object_points = np.asarray(object_points, dtype=np.float64).reshape(-1, 1, 3)
        image_points = np.asarray(image_points, dtype=np.float64).reshape(-1, 1, 2)

        if undistort:
            pnp_points = cv2.undistortPoints(image_points, camera_matrix, dist_coeffs)
            pnp_inputs = (np.eye(3), None)
        else:
            pnp_points = image_points
            pnp_inputs = (camera_matrix, dist_coeffs)
        ok, rvec, tvec = cv2.solvePnP(object_points, pnp_points, *pnp_inputs,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return {"ok": False, "count": detection.count, "reason": "solvePnP 失败"}

        # 重投影误差用**原始像素点**算（报告给用户看的就是这个）
        projected, _ = cv2.projectPoints(object_points, rvec, tvec, camera_matrix, dist_coeffs)
        error = np.linalg.norm(projected.reshape(-1, 2) - image_points.reshape(-1, 2), axis=1)

        matrix = transforms.transform(rvec, tvec)
        return {
            "ok": True,
            "count": detection.count,
            "markers": detection.markers,
            "rvec": [float(v) for v in np.asarray(rvec).reshape(3)],
            "tvec": [float(v) for v in np.asarray(tvec).reshape(3)],
            "T_cam_board": matrix,
            "distance_m": float(np.linalg.norm(tvec)),
            "rms_px": float(np.sqrt(np.mean(error ** 2))),
            "max_px": float(np.max(error)),
        }

    # ---------------------------------------------------------------- 出图
    def draw_overlay(self, image: np.ndarray, detection: Detection,
                     info: str = "") -> np.ndarray:
        """把检测结果画在图上（存 ``overlay.png`` 用）。"""
        canvas = image.copy()
        if canvas.ndim == 2:
            canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

        if detection is not None and detection.ok:
            cv2.aruco.drawDetectedCornersCharuco(canvas, detection.corners,
                                                 detection.ids, (0, 255, 0))

        line = info or (f"corners {detection.count}/{self.spec.inner_corners}"
                        if detection is not None else "")
        if line:
            color = (0, 255, 0) if detection is not None and detection.ok else (0, 0, 255)
            cv2.putText(canvas, line, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(canvas, line, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        color, 1, cv2.LINE_AA)
        return canvas
