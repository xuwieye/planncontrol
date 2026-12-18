# -*- coding: utf-8 -*-
"""本机末端相机取流、预览和标定元数据。"""

from config import GEMINI_BACKEND

OPENCV_DISTORTION = "opencv.brown_conrady"


def same_wrist_camera(first, second) -> bool:
    """336L 数据必须与同序列号的采集会话或手眼结果配对。旧数据沿用既有约定。"""
    first, second = first or {}, second or {}
    first_backend, second_backend = first.get("backend"), second.get("backend")
    if GEMINI_BACKEND not in (first_backend, second_backend):
        return True
    return bool(first_backend == second_backend and first.get("serial")
                and first["serial"] == second.get("serial"))
