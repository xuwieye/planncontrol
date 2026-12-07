# -*- coding: utf-8 -*-
"""自检：标定板配置 + ChArUco 检出链路（不需要相机/机械臂）。

跑法（在 d405_handeye 目录，用 work 环境）::

    D:\\ProgramData\\Miniconda3\\envs\\work\\python.exe tools\\selftest_board.py

检查三件事：
1. ``config.BOARD_JSON`` 能读出来，OpenCV 里有这个字典（DICT_5X5_100）；
2. 把板渲染成图后能检出 **全部内角点**（验证字典/格数/marker 比例一致）；
3. ``PreviewDetector`` 能在落盘的 jpg 上出检出结果并写 overlay.jpg
   （与「连接与示教」页预览走的完全同一条代码路径）；
4. ``PreviewDetector`` 的内参**随 meta 变化而更新**（不锁死首帧）——
   2026-09-29 回归：锁死首帧内参把后面 19 个样本的 PnP 全算歪了。

全部通过退出码 0；任一失败打印原因并退出码 1。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402


def main() -> int:
    failures = []

    # ------------------------------------------------------------ 1) 板配置
    try:
        import cv2
        from calib.board import BoardDetector

        detector = BoardDetector()
        spec = detector.spec
        print(f"[1] 板配置 OK：{spec.describe()}")
        print(f"    内角点 {spec.inner_corners} 个 · 参数哈希 {spec.params_hash()}")
        if spec.inner_corners != 20:
            failures.append(f"内角点数不是 20（实际 {spec.inner_corners}），json 或格数不对？")
    except Exception as exc:  # noqa: BLE001
        print(f"[1] 板配置失败：{type(exc).__name__}: {exc}")
        print(f"    config.BOARD_JSON = {config.BOARD_JSON}")
        return 1

    # ------------------------------------------------------------ 2) 渲染图检出
    try:
        image = spec.build().generateImage((960, 800), marginSize=40)
        detection = detector.detect(image)
        ok = detection.ok and detection.count == spec.inner_corners
        print(f"[2] 检出{'OK' if ok else '异常'}：角点 {detection.count}/{spec.inner_corners}"
              f" · ArUco 码 {detection.markers} · 说明 {detection.reason or '—'}")
        if not ok:
            failures.append("渲染图检出角点不全（字典/格数/marker 比例可能不一致）")
    except Exception as exc:  # noqa: BLE001
        print(f"[2] 渲染/检出失败：{type(exc).__name__}: {exc}")
        failures.append("渲染或检出异常")

    # ------------------------------------------------------------ 3) 预览链路
    try:
        from camera.preview import PreviewDetector

        config.PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        test_jpg = config.PREVIEW_DIR / "selftest_board.jpg"
        cv2.imwrite(str(test_jpg), image)
        preview = PreviewDetector()
        result = preview.annotate(str(test_jpg), meta=None)
        overlay = result.get("overlay", "")
        print(f"[3] 预览链路{'OK' if result.get('ok') else '异常'}：{result.get('message')}")
        print(f"    overlay = {overlay}")
        if not result.get("ok"):
            failures.append("PreviewDetector 检出失败")
        if not overlay or not Path(overlay).exists():
            failures.append("overlay.jpg 没有生成")
    except Exception as exc:  # noqa: BLE001
        print(f"[3] 预览链路失败：{type(exc).__name__}: {exc}")
        failures.append("预览检出异常")

    # ------------------------------------------------------------ 4) 内参随 meta 更新
    try:
        from camera.preview import PreviewDetector

        preview2 = PreviewDetector()
        meta_a = {"color_intrinsics": {"fx": 434.51, "fy": 433.22,
                                       "ppx": 421.14, "ppy": 243.19,
                                       "coeffs": [0.0] * 5}}
        meta_b = {"color_intrinsics": {"fx": 651.77, "fy": 649.83,
                                       "ppx": 635.71, "ppy": 364.78,
                                       "coeffs": [0.0] * 5}}
        preview2._apply_intrinsics(meta_a)
        first_fx = float(preview2._matrix[0, 0])
        preview2._apply_intrinsics(meta_b)
        second_fx = float(preview2._matrix[0, 0])
        ok = abs(first_fx - 434.51) < 1e-6 and abs(second_fx - 651.77) < 1e-6
        print(f"[4] 内参指纹更新{'OK' if ok else '异常'}："
              f"434.51 → {second_fx:.2f}（换分辨率必须重建，不能再锁死首帧）")
        if not ok:
            failures.append("PreviewDetector 内参没有随 meta 更新（2026-09-29 回归）")
    except Exception as exc:  # noqa: BLE001
        print(f"[4] 内参指纹更新失败：{type(exc).__name__}: {exc}")
        failures.append("内参指纹更新异常")

    if failures:
        print("\nFAIL：")
        for item in failures:
            print(f"  - {item}")
        return 1
    print("\nPASS：板配置 + 检出 + 预览叠加 全链路 OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
