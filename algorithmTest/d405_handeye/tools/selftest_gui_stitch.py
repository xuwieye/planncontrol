# -*- coding: utf-8 -*-
"""④页 UI 冒烟（offscreen + 假相机 + 假机器人 + 合成场景）：勾选子集 / 裁剪盒 / ROI 存档。

跑法（在 d405_handeye 目录、用 work 环境）::

    python tools/selftest_gui_stitch.py

**不需要相机与机械臂**：假件直接复用 ``tools/selftest_stitch.py``（同一套合成场景与内参），
但跑的是**真 Qt 控件 + 真事件分发 + 真数学** —— 这些页面逻辑（拾取、轴拖动、子集勾选、
存档往返）光靠纯函数自检是盖不住的，而它们在真机上出问题又很难查。

覆盖的场景：

1. 采集 3 个点位 → 新样本自动勾上「参与」；
2. 只勾 001/003 → **子集试拼**（只在内存里算、不落盘）；
3. 全选 → 整批拼接（写 stitched/merged.npz + meta 样本清单）；
4. 全不选 → 拼接被挡下并提示；
5. 读取已有会话（含一个「无位姿」坏样本：行留着但勾不上）；
6. 读会话后不重采也能拼（resume 写入器，旧 meta 不被冲掉）；
7. 裁剪盒：用点云填充 → 拖面（**只动该面**）→ 拖盒心（平移、尺寸不变）→ 换勾选重拼
   （**盒逐位不变**）→ 适应视图/复位视角/转视角（盒不动）→ 彩色光轴系不套用 → 清除；
8. ROI 存档：保存到 ``<会话>/roi.json`` → 清除 → 载入（**盒逐位相同**）→ 两个边界（没盒保存被挡 / 坏存档给可读报错）；
9. **（[13]）LingBot 优化云开关**：勾选现场生成（stub 模型，不加载真权重）→ 视图原地
   换成优化云 → 取消勾选秒切回原始 → 再勾选命中缓存 → 拼接吃优化云（meta 记 cloud_source）→
   切换开关时用上次位姿在内存重拼（直接拼接；配准拼接复用上次 ICP 位姿，不重跑 ICP）。

全部通过退出码 0；任一失败退出码 1（并列出失败项）。没 torch 时 [13] 自动 SKIP。
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
for path in (str(ROOT), str(ROOT / "tools")):
    if path not in sys.path:
        sys.path.insert(0, path)

import config  # noqa: E402

# 数据目录先挪到临时目录：这条冒烟会真的写盘（会话 / 点云 / ROI），不能碰工程里的 stitch_data
TMP = Path(tempfile.mkdtemp(prefix="stitch_gui_"))
config.STITCH_ROOT = TMP / "stitch_data"
config.DATA_ROOT = TMP / "calib_data"

import numpy as np  # noqa: E402
import selftest_stitch as fx  # noqa: E402 - 复用纯函数自检里的假件
from calib import cloud  # noqa: E402
from utils import cloud_render, transforms  # noqa: E402

from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PyQt5.QtGui import QMouseEvent  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402
from ui.main_window import MainWindow  # noqa: E402

_RESULTS: list = []


def check(name: str, ok: bool, detail: str = "") -> None:
    _RESULTS.append((name, bool(ok)))
    print(f"  [{'OK  ' if ok else 'FAIL'}] {name}"
          + (f"\n         → {detail}" if detail and not ok else ""))


# ====================================================================== 假硬件
X_TRUE = transforms.pose_to_matrix([0.0082, -0.0039, 0.0208, 0.0076, 0.0188, 3.0175])
_result_dir = Path(config.DATA_ROOT) / "session_x"
_result_dir.mkdir(parents=True)
(_result_dir / "result.json").write_text(json.dumps({
    "session": "session_x", "created": "2026-09-23 15:27:11",
    "main_label": "BA（初值 Daniilidis）", "X": X_TRUE.tolist()}), encoding="utf-8")

SCENE = fx.FakeScene()
POSES = [fx.camera_pose_looking_at(0.45) @ fx.delta_pose(0.0, 0.0, 0.0),
         fx.camera_pose_looking_at(0.45) @ fx.delta_pose(25.0, 10.0, 3.0),
         fx.camera_pose_looking_at(0.45) @ fx.delta_pose(-20.0, -15.0, -2.5)]
FIXTURE = fx.FakeSession(SCENE, X_TRUE, POSES)
CAMERA = fx.FakeCamera(FIXTURE, TMP / "preview", frames=2)
ROBOT = fx.FakeRobot(FIXTURE)


def send(widget, kind, pos: QPoint, button=Qt.LeftButton) -> None:
    """直接给控件发鼠标事件（offscreen 下比 QTest 更确定）。"""
    buttons = Qt.NoButton if kind == QEvent.MouseButtonRelease else Qt.LeftButton
    event = QMouseEvent(kind, QPointF(pos), QPointF(widget.mapToGlobal(pos)),
                        button, buttons, Qt.NoModifier)
    if kind == QEvent.MouseButtonPress:
        widget.mousePressEvent(event)
    elif kind == QEvent.MouseMove:
        widget.mouseMoveEvent(event)
    else:
        widget.mouseReleaseEvent(event)


def read_ply_rgb(path) -> np.ndarray:
    """读回 ``cloud.save_ply`` 写的 binary PLY 的 per-point 颜色（自检用）。"""
    body = Path(path).read_bytes().split(b"end_header\n", 1)[-1]
    rows = np.frombuffer(body, dtype=np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                               ("r", "u1"), ("g", "u1"), ("b", "u1")]))
    return np.stack([rows["r"], rows["g"], rows["b"]], axis=1)


# ====================================================================== 主流程
def main() -> int:
    app = QApplication(sys.argv)
    win = MainWindow()
    win.resize(1400, 980)
    win.show()
    win.tabs.setCurrentIndex(3)

    logs: list = []
    original_log = win.log
    win.log = lambda level, message: (logs.append(f"{level}|{message}"),
                                      original_log(level, message))[1]

    ROBOT.connected = True
    ROBOT.address = "fake:8080"
    ROBOT.stop_drag_teach = lambda: True
    ROBOT.disconnect = lambda: None
    win.client = ROBOT                    # 位姿回读走假机器人（StatePoller 握着原客户端）
    win._camera_client = lambda: CAMERA
    win._arm_powered = True
    win._do_dataset_refresh({})
    app.processEvents()

    panel = win.stitch_panel
    view = panel.cloud

    def pump(seconds: float = 0.4) -> None:
        end = time.time() + seconds
        while time.time() < end:
            app.processEvents()
            time.sleep(0.01)

    def wait_idle(timeout: float = 120.0) -> None:
        end = time.time() + timeout
        while time.time() < end:
            app.processEvents()
            worker = win._stitch_worker
            if worker is None or not worker.isRunning():
                break
            time.sleep(0.02)
        pump(0.6)                          # 让排队的结果信号落地

    def act(cmd: str, label: str, **params) -> None:
        win._on_action(cmd, label, params)
        wait_idle()

    def stitch(indices=None) -> None:
        act("stitch.stitch", "拼接", **panel.settings(),
            indices=panel.checked_indices() if indices is None else indices)

    def box_values() -> list:
        box = view.box()
        return [] if box is None else [float(value) for value in np.concatenate(box)]

    print("\n[1] 采 3 个点位（新样本自动勾上）")
    for index in range(3):
        FIXTURE.index = index
        act("stitch.capture", "采集当前点位", **panel.settings())
    check("样本表 3 行且默认全勾",
          panel.table_samples.row_count() == 3 and panel.checked_indices() == [1, 2, 3],
          f"{panel.table_samples.row_count()} 行 / {panel.checked_indices()}")
    check("计数标签 = 参与 3/3", panel.lbl_pick.text() == "参与 3/3", panel.lbl_pick.text())
    session_dir = Path(win._stitch_session.directory)
    check("每份采集都带 PLY 副本（cloud_00.ply）",
          all((session_dir / "samples" / f"scan_{index:03d}" / "cloud_00.ply").exists()
              for index in (1, 2, 3)))

    print("\n[2] 只勾 001/003 → 子集试拼（只看这两个、不落盘）")
    panel.table_samples.set_row_checked(1, False)
    check("勾选变成 001/003", panel.checked_indices() == [1, 3], panel.checked_indices())
    stitch()
    check("3D 里只有 2 个样本", view.sample_count() == 2, view.sample_count())
    check("summary.saved = False 且没写 merged.npz",
          win._stitch_result.get("saved") is False
          and not (session_dir / "stitched" / "merged.npz").exists())
    act("stitch.export_ply", "导出 PLY")
    check("导出 PLY 用子集文件名（不盖整批）",
          (session_dir / "stitched" / "merged_subset_001-003.ply").exists()
          and not (session_dir / "stitched" / "merged.ply").exists())

    print("\n[3] 全选 → 整批拼接（落盘）")
    panel.table_samples.set_all_checked(True)
    stitch()
    stitched_meta = json.loads((session_dir / "stitched" / "meta.json")
                               .read_text(encoding="utf-8"))
    check("3 个样本 + saved=True + merged.npz 落盘",
          view.sample_count() == 3 and win._stitch_result.get("saved") is True
          and (session_dir / "stitched" / "merged.npz").exists())
    check("meta 记了参与清单", stitched_meta["samples"]["indices"] == [1, 2, 3],
          str(stitched_meta.get("samples")))

    print("\n[4] 全不选 → 拼接必须被挡下")
    panel.table_samples.set_all_checked(False)
    mark = len(logs)
    stitch()
    check("提示「一个样本都没勾」", any("一个样本都没勾" in line for line in logs[mark:]),
          logs[mark:])
    check("没动 3D 视图", view.sample_count() == 3)

    print("\n[5] 读取已有会话（含一个无位姿坏样本）")
    win._do_stitch_new_session({})
    check("新建会话后表格已清空", panel.table_samples.row_count() == 0)
    bad = session_dir / "samples" / "scan_004"
    shutil.copytree(session_dir / "samples" / "scan_001", bad)
    payload = json.loads((bad / "scan.json").read_text(encoding="utf-8"))
    payload["flange_matrix"] = None
    (bad / "scan.json").write_text(json.dumps(payload), encoding="utf-8")
    act("stitch.refresh_sessions", "刷新拼接会话")
    act("stitch.read_session", "读取拼接会话", session=str(session_dir))
    check("表格读回 4 行、能拼的 3 个自动勾上、无位姿的勾不上",
          panel.table_samples.row_count() == 4
          and panel.checked_indices() == [1, 2, 3]
          and panel.selection_summary() == (3, 3, 1), str(panel.selection_summary()))
    check("接着采会续用旧会话", win._stitch_resume_dir == str(session_dir))

    print("\n[6] 读会话后不重采也能拼（resume 写入器）")
    stitch()
    check("拼成功且落盘", win._stitch_result.get("saved") is True and view.sample_count() == 3)
    meta_after = json.loads((session_dir / "meta.json").read_text(encoding="utf-8"))
    check("旧会话 meta 的相机几何没被冲掉",
          (meta_after.get("camera") or {}).get("depth_scale_m") is not None)

    print("\n[7] 裁剪盒：填充 / 拖面 / 拖盒心 / 与勾选解耦 / 清除")
    check("一开始没有过滤", view.box() is None and panel.lbl_box.text() == "未过滤",
          panel.lbl_box.text())
    panel.btn_box_fill.click()
    pump(0.2)
    box = view.box()
    low_bounds, high_bounds = cloud_render.bounds_of(view._points)
    check("用点云填充 = 包围盒（盒内 = 全部点）",
          box is not None
          and bool(np.allclose(0.5 * (box[0] + box[1]), 0.5 * (low_bounds + high_bounds),
                               atol=1e-9))
          and view.box_stats()[0] == view.box_stats()[1] == view.point_count(),
          f"{None if box is None else (box[0], box[1])}")
    check("6 个数字框出现且与盒一致",
          all(spin.isEnabled() for spin in panel._box_spins)
          and abs(panel._box_spins[2].value() - box[0][1] * 1000.0) < 0.05,
          [round(spin.value(), 1) for spin in panel._box_spins])

    panel.btn_box_edit.click()
    pump(0.2)
    check("进入编辑模式", view.edit_mode() and panel.btn_box_edit.text() == "完成编辑")
    center = view._face_center(2, True)
    pos = view._project(center)
    start = QPoint(int(pos[0]), int(pos[1]))
    check("命中测试认出 z+ 面", view._hit_box(start) == "z+", str(view._hit_box(start)))
    uv, _depth, _valid = view._project_many(
        np.stack([center, center + np.array([0.0, 0.0, 0.01])]))
    unit = (uv[1] - uv[0]) / float(np.linalg.norm(uv[1] - uv[0]))
    end = QPoint(int(pos[0] - unit[0] * 60.0), int(pos[1] - unit[1] * 60.0))
    before = box_values()
    send(view, QEvent.MouseButtonPress, start)
    send(view, QEvent.MouseMove, end)
    send(view, QEvent.MouseButtonRelease, end)
    pump(0.2)
    after = box_values()
    check("拖面：z 的 high 变小", after[5] < before[5] - 1e-6, f"{before[5]:.4f}→{after[5]:.4f}")
    check("拖面：其余 5 个数逐位不变",
          [after[i] for i in (0, 1, 2, 3, 4)] == [before[i] for i in (0, 1, 2, 3, 4)])
    check("拖面：没有翻面（high > low）", after[5] > after[2],
          f"low_z={after[2]:.4f} high_z={after[5]:.4f}")
    check("拖面：盒内点数变少 + 数字框同步",
          view.box_stats()[0] < view.point_count()
          and abs(panel._box_spins[5].value() - after[5] * 1000.0) < 0.05)

    center = view._box_center()
    pos = view._project(center)
    start = QPoint(int(pos[0]), int(pos[1]))
    check("盒心命中手柄", view._hit_box(start) == "center", str(view._hit_box(start)))
    size_before = np.array(view.box()[1]) - np.array(view.box()[0])
    send(view, QEvent.MouseButtonPress, start)
    send(view, QEvent.MouseMove, QPoint(start.x() + 45, start.y() - 30))
    send(view, QEvent.MouseButtonRelease, QPoint(start.x() + 45, start.y() - 30))
    pump(0.2)
    check("拖盒心：尺寸不变、盒心动了",
          bool(np.allclose(size_before, np.array(view.box()[1]) - np.array(view.box()[0]),
                           atol=1e-9))
          and not bool(np.allclose(center, view._box_center(), atol=1e-9)))

    print("\n[8] 换勾选重拼 → 盒 6 个数字一字不变（用户强调的不变量）")
    box_before = box_values()
    total_before = view.box_stats()[1]
    panel.table_samples.set_row_checked(1, False)
    stitch()
    check("点云换成子集（2 个样本）", view.sample_count() == 2, view.sample_count())
    check("盒 6 个数字逐位不变", box_values() == box_before, f"{box_values()} vs {box_before}")
    check("掩码按新点云重算（分母变小）",
          view.box_stats()[1] < total_before and view.box_stats()[1] == view.point_count())
    view.fit_view()
    view.reset_view()
    pump(0.2)
    check("适应视图/复位视角后盒不变", box_values() == box_before)
    panel.btn_box_edit.click()
    pump(0.2)
    yaw_before = view._camera.yaw_deg
    send(view, QEvent.MouseButtonPress, QPoint(120, 140))
    send(view, QEvent.MouseMove, QPoint(200, 160))
    send(view, QEvent.MouseButtonRelease, QPoint(200, 160))
    pump(0.2)
    check("编辑模式外的左键拖动仍是转视角、盒不变",
          abs(view._camera.yaw_deg - yaw_before) > 1.0 and box_values() == box_before)
    view.set_cloud(np.zeros((10, 3)), None, None, frame="camera")
    pump(0.1)
    check("彩色光轴系视图不套用盒（并注明）",
          view.box_stats() == (10, 10) and "不适用" in view.stats_text())

    print("\n[9] ROI 存档：保存 → 清除 → 载入（盒逐位相同）")
    panel.table_samples.set_all_checked(True)
    stitch()
    panel.btn_box_fill.click()
    pump(0.2)
    saved_box = box_values()
    act("stitch.roi_save", "保存 ROI")
    roi_file = session_dir / "roi.json"
    check("roi.json 写进了会话目录", roi_file.exists(), str(roi_file))
    payload = json.loads(roi_file.read_text(encoding="utf-8"))
    check("文件里带坐标系/单位/两套单位值/会话名",
          payload["frame"] == "base(robot)" and payload["units"] == "meters"
          and len(payload["low_mm"]) == 3 and payload["session"] == session_dir.name,
          str(payload)[:120])
    panel.btn_box_clear.click()
    pump(0.1)
    check("清除只清显示，不删存档", view.box() is None and roi_file.exists())
    act("stitch.roi_load", "载入 ROI")
    check("载入后盒与保存时逐位相同", box_values() == saved_box,
          f"{box_values()} vs {saved_box}")
    check("标签与数字框也回来了",
          "盒内" in panel.lbl_box.text()
          and abs(panel._box_spins[5].value() - saved_box[5] * 1000.0) < 0.05,
          panel.lbl_box.text())

    print("\n[10] 存档的两个边界：没盒保存被挡 / 坏存档给可读报错")
    panel.btn_box_clear.click()
    mark = len(logs)
    act("stitch.roi_save", "保存 ROI")
    check("没盒时保存被挡下并提示", any("没有裁剪盒" in line for line in logs[mark:]),
          logs[mark:])
    roi_file.write_text("{ 这不是 json", encoding="utf-8")
    mark = len(logs)
    act("stitch.roi_load", "载入 ROI")
    check("坏存档给可读报错（不静默）",
          any("ROI 存档读不出来" in line for line in logs[mark:]), logs[mark:])
    roi_file.unlink()
    mark = len(logs)
    act("stitch.roi_load", "载入 ROI")
    check("没有存档时提示去保存", any("还没有存档" in line for line in logs[mark:]),
          logs[mark:])

    print("\n[11] 读取会话时提示「本会话有 ROI 存档」，但**不自动套用**")
    panel.btn_box_clear.click()
    panel.btn_box_fill.click()                    # 有盒才能存
    pump(0.2)
    act("stitch.roi_save", "保存 ROI")
    check("存档已重建", roi_file.exists(), str(roi_file))
    panel.btn_box_clear.click()                   # 先把显示上的盒清掉，验证"不自动"
    pump(0.1)
    mark = len(logs)
    act("stitch.read_session", "读取拼接会话", session=str(session_dir))
    check("读取会话后提示可以载入 ROI",
          any("本会话有一份 ROI 存档" in line for line in logs[mark:]), logs[mark:][-3:])
    check("读取会话不自动套用（盒还是空的）", view.box() is None, str(view.box()))
    act("stitch.roi_load", "载入 ROI")
    archived = json.loads(roi_file.read_text(encoding="utf-8"))
    check("手动点一下才套上（盒 = 存档里的 6 个数）",
          view.box() is not None
          and bool(np.allclose(np.concatenate(view.box()),
                               archived["low_m"] + archived["high_m"])),
          str(view.box()))
    check("此刻还没点云：标签写「盒内 —」且不报错",
          panel.lbl_box.text() == "盒内 —", panel.lbl_box.text())

    print("\n[12] 配准拼接：按钮名 / 守卫 / 跑通 / 导出命名")
    check("按钮名 = 直接拼接 + 配准拼接",
          panel.btn_stitch.text() == "直接拼接"
          and panel.btn_stitch_registered.text() == "配准拼接",
          f"{panel.btn_stitch.text()} / {panel.btn_stitch_registered.text()}")
    stitch()                                      # 先把点云拼出来（后面配准要用）
    panel.table_samples.set_all_checked(True)
    panel.btn_box_clear.click()                   # 故意先不框 ROI
    pump(0.1)
    mark = len(logs)
    act("stitch.stitch_registered", "配准拼接", roi_mm=panel.roi_bounds_mm(),
        indices=panel.checked_indices(), **panel.settings())
    check("没框裁剪盒 → 被挡并说明原因",
          any("还没框裁剪盒" in line for line in logs[mark:]), logs[mark:])
    panel.btn_box_fill.click()                    # 框住整片点云 → 配准可以跑
    pump(0.2)
    low, high = view.box()                        # 再收 60%：验证自动存档只留盒内的点
    center, half = 0.5 * (low + high), 0.3 * (high - low)
    view.set_box(center - half, center + half)
    pump(0.1)
    mark = len(logs)
    act("stitch.stitch_registered", "配准拼接", roi_mm=panel.roi_bounds_mm(),
        indices=panel.checked_indices(), **panel.settings())
    check("跑通并把结果标记为 registered", win._stitch_result_kind == "registered")
    check("日志里有配准诊断（开始 / 边 / 修正）",
          any("开始配准拼接" in line for line in logs[mark:])
          and any("边 " in line and "fit " in line for line in logs[mark:]),
          logs[mark:][-3:])
    check("日志里给了「配对贴合度」（机械臂位姿 vs 配准后）",
          any("配对贴合度" in line for line in logs[mark:]), logs[mark:][-3:])
    check("步骤条写了中位修正与「已自动存档」",
          "配准拼接完成" in panel.lbl_step.text() and "中位修正" in panel.lbl_step.text()
          and "已自动存档" in panel.lbl_step.text(),
          panel.lbl_step.text())
    check("内核不落盘：会话目录里没有 registered.npz",
          not (session_dir / "stitched" / "registered.npz").exists())
    auto_ply = sorted((session_dir / "stitched").glob("registered_limited_*.ply"))
    colors = read_ply_rgb(auto_ply[0]) if auto_ply else np.zeros((0, 3), np.uint8)
    unique = [tuple(int(value) for value in row) for row in np.unique(colors, axis=0)]
    xyz_all = np.asarray(win._stitch_result["xyz"])
    ids_all = np.asarray(win._stitch_result["sample_ids"])
    roi_low, roi_high = [np.asarray(part, dtype=np.float64)
                         for part in win._stitch_result["registration"]["roi_m"]]
    inside = cloud.box_mask(xyz_all, roi_low, roi_high)
    palette_all = cloud_render.sample_palette(int(ids_all.max()) + 1)
    kept_palette = sorted(tuple(int(value) for value in row)
                          for row in palette_all[np.unique(ids_all[inside])])
    check("自动存档对比 PLY（文件名带算法 + 时间戳）",
          len(auto_ply) == 1 and auto_ply[0].stat().st_size > 0,
          str([item.name for item in auto_ply]))
    check("对比 PLY 只保留裁剪盒（ROI）内的点（盒收过 → 比全云少）",
          colors.shape[0] == int(inside.sum()) and 0 < int(inside.sum()) < len(xyz_all),
          f"盒内 {colors.shape[0]} / 期望 {int(inside.sum())} / 全云 {len(xyz_all)}")
    check("对比 PLY 按样本着色（盒内各样本一种颜色，与 3D 图例同一套调色板）",
          sorted(unique) == kept_palette and len(unique) >= 2,
          f"{len(unique)} 种颜色 / 期望 {len(kept_palette)} 种")
    panel.btn_box_fill.click()                    # 还原整片盒，别影响 [13] 的配准
    pump(0.1)
    act("stitch.export_ply", "导出 PLY")
    check("导出走 registered.ply（不产生 merged.ply）",
          (session_dir / "stitched" / "registered.ply").exists()
          and not (session_dir / "stitched" / "merged.ply").exists(),
          str(sorted(item.name for item in (session_dir / "stitched").glob("*.ply"))))

    print("\n[13] LingBot 优化云：现场生成 / 来源切换 / 拼接吃优化云（stub 模型）")
    try:
        import selftest_lingbot as lbt
        import torch  # noqa: F401 - refine 建张量要用；stub 不加载真权重

        lbt_stub = lbt.StubModel()
        lbt.patch_lingbot(lbt_stub)
        lingbot_ok = True
    except Exception as exc:  # noqa: BLE001 - 没 torch 就跳过这一段
        print(f"  [SKIP] {exc}")
        lingbot_ok = False
    if lingbot_ok:
        panel.chk_lingbot.setChecked(False)
        pump(0.1)
        check("复选框存在且默认不勾", not panel.lingbot_enabled()
              and "LingBot" in panel.chk_lingbot.text(), panel.chk_lingbot.text())

        FIXTURE.index = 0
        act("stitch.capture", "采集当前点位", **panel.settings())
        last_sample = Path(win._stitch_last["result"]["folder"])
        check("单样本视图 = 原始云（还没 LingBot 字样）",
              "LingBot" not in view._note, view._note)
        check("还没生成优化文件",
              not (last_sample / "lingbot_cloud_00.npz").exists())

        panel.chk_lingbot.setChecked(True)          # 勾选 → 现场生成（worker）
        wait_idle()
        payload = json.loads((last_sample / "scan.json").read_text(encoding="utf-8"))
        check("勾选后三件套落盘（lingbot_depth.png / lingbot_cloud_00.npz / .ply）",
              (last_sample / "lingbot_depth.png").exists()
              and (last_sample / "lingbot_cloud_00.npz").exists()
              and (last_sample / "lingbot_cloud_00.ply").exists())
        check("视图原地换成 LingBot 版（note 带「LingBot」）",
              "LingBot" in view._note, view._note)
        check("scan.json 记了 lingbot 溯源块（color 网格 + PLY 副本）",
              "lingbot" in payload and payload["lingbot"]["depth_frame"] == "color"
              and int(payload["lingbot"]["points"]) > 0
              and payload["lingbot"].get("ply_file") == "lingbot_cloud_00.ply",
              str(payload.get("lingbot"))[:120])

        panel.chk_lingbot.setChecked(False)         # 取消 → 秒切回原始（不开 worker）
        pump(0.2)
        check("取消勾选切回原始云（note 无 LingBot）",
              "LingBot" not in view._note, view._note)
        panel.chk_lingbot.setChecked(True)          # 再勾 → 命中文档缓存
        pump(0.2)
        check("再勾选命中缓存（秒切，note 又带 LingBot）",
              "LingBot" in view._note and not win._stitch_running(), view._note)

        panel.table_samples.set_all_checked(True)
        stitch()                                    # 直接拼接：源 = LingBot
        meta_lb = json.loads((session_dir / "stitched" / "meta.json")
                             .read_text(encoding="utf-8"))
        check("直接拼接吃优化云：落盘 meta.cloud_source = lingbot",
              win._stitch_result.get("cloud_source") == "lingbot"
              and meta_lb["cloud_source"] == "lingbot"
              and "LingBot" in view._note,
              f"{win._stitch_result.get('cloud_source')} / {meta_lb.get('cloud_source')}")

        panel.chk_lingbot.setChecked(False)         # 合并视图切回原始：缓存没有 → worker 重拼
        wait_idle()
        check("合并视图切回原始：重拼完成且 note 无 LingBot",
              "LingBot" not in view._note
              and (win._stitch_last.get("variants") or {}).get("raw") is not None,
              view._note)
        check("导出结果跟着显示走（_stitch_result 已换成原始版）",
              win._stitch_result.get("cloud_source") == "raw",
              str(win._stitch_result.get("cloud_source")))
        panel.chk_lingbot.setChecked(True)          # 再切回：缓存命中
        pump(0.2)
        check("再切回 LingBot 命中缓存", "LingBot" in view._note, view._note)

        act("stitch.stitch_registered", "配准拼接", roi_mm=panel.roi_bounds_mm(),
            indices=panel.checked_indices(), **panel.settings())
        registered = dict(win._stitch_last or {})
        check("配准拼接跑通且记了 ICP 位姿（供切换复用）",
              registered.get("mode") == "registered"
              and isinstance(registered.get("poses"), list)
              and len(registered.get("poses") or []) >= 2
              and "LingBot" in view._note,
              f"poses={None if registered.get('poses') is None else len(registered['poses'])}")
        panel.chk_lingbot.setChecked(False)         # 配准版切回原始：用上次位姿重拼（不重跑 ICP）
        wait_idle()
        check("配准版切回原始：用上次 ICP 位姿秒级重拼（不重跑 ICP）",
              "LingBot" not in view._note
              and (win._stitch_last.get("variants") or {}).get("raw") is not None
              and view.sample_count() >= 2,
              view._note)
        check("重拼不动 stitched/（没多出文件）",
              not (session_dir / "stitched" / "registered.npz").exists())
        panel.chk_lingbot.setChecked(True)
        pump(0.2)
        check("配准版切回 LingBot 命中缓存", "LingBot" in view._note, view._note)

    win.close()
    app.processEvents()

    failed = [name for name, ok in _RESULTS if not ok]
    print(f"\n{'=' * 66}")
    if failed:
        print(f"失败 {len(failed)}/{len(_RESULTS)}：")
        for name in failed:
            print(f"  ✗ {name}")
        return 1
    print(f"全部通过：{len(_RESULTS)} 项")
    return 0


if __name__ == "__main__":
    sys.exit(main())
