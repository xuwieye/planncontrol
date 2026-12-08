# -*- coding: utf-8 -*-
"""链路探针：本机 D405（可加实拍一帧）+ 机械臂（TCP 预检），不动机器人。

跑法（在 d405_handeye 目录，用 work 环境）::

    python tools/probe_links.py
    python tools/probe_links.py --grab
    python tools/probe_links.py --options      # 列出传感器支持的全部选项（含投影开关）

不加参数：只探活（相机几台、机械臂端口可不可达）。
加 ``--grab``：真抓一帧（进程内直接抓图 → ChArUco 检出），结果落在 ``preview/`` 下
（机械臂不通不影响这一步），用来证明整条抓图链路通。
加 ``--options``：把每个传感器支持的选项（当前值 + 范围）打出来 ——
查「有没有投影仪模式」这类问题时看它。

用途：接线后第一次跑「连接与示教」页之前，先确认链路，
免得在界面上把「相机没插」当成「代码有问题」。
"""

from __future__ import annotations

import argparse
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from camera.local_d405 import LocalD405, LocalD405Error  # noqa: E402

#: 投影（点阵发射器）相关选项：D415/D435/D455 一定带这几项；
#: 一个都不支持 = 本机型没给投影开关（2026-09-21 实测：本机 D405 全不支持）。
PROJECTOR_OPTIONS = ("emitter_enabled", "emitter_on_off", "laser_power")


def report_sensor_options() -> int:
    """列出每个传感器支持的全部选项（当前值 + 范围），并给出投影结论。

    不开流也能查（``supports()`` 是静态能力）；个别项的当前值要开流才准，
    读不到的行会直接标出来。返回发现到的「投影开关」条目数。
    """
    import pyrealsense2 as rs

    devices = rs.context().query_devices()
    if not len(devices):
        print("    没有设备，跳过")
        return 0
    hits = []
    for sensor in devices[0].sensors:
        try:
            name = str(sensor.get_info(rs.camera_info.name))
        except Exception:  # noqa: BLE001 - 名字读不到不影响看选项
            name = "?"
        options = sorted(sensor.get_supported_options(), key=lambda item: str(item))
        print(f"    {name}（{len(options)} 项）：")
        for option in options:
            label = str(option).split(".")[-1]
            try:
                value = sensor.get_option(option)
                option_range = sensor.get_option_range(option)
            except Exception as exc:  # noqa: BLE001 - 个别项要开流才有真实值
                print(f"      {label:34s} <读不到：{exc}>")
                continue
            print(f"      {label:34s} 当前={value:>9.1f}  "
                  f"范围=[{option_range.min:g}, {option_range.max:g}]")
            if label in PROJECTOR_OPTIONS:
                hits.append((label, value, option_range))
    if hits:
        print("    投影（点阵发射器）：")
        for label, value, option_range in hits:
            print(f"      {label:16s} 当前={value:g}  "
                  f"范围=[{option_range.min:g}, {option_range.max:g}]")
    else:
        print("    投影（点阵发射器）：本机型不提供开关 —— "
              + " / ".join(PROJECTOR_OPTIONS) + " 一个都不支持")
        print("      → 参考：D415/D435/D455 一定带这几项；本机（D405 短距机型）没有。")
        print("        IR 图上看不到投影光斑是正常的，没有可开的「投影仪模式」；")
        print("        想调深度画质看 visual_preset（用 tools/depth_quality.py 现场比）。")
    return len(hits)


def main() -> int:
    parser = argparse.ArgumentParser(description="链路探针（不动机器人）")
    parser.add_argument("--grab", action="store_true",
                        help="额外真抓一帧并检出（落在 preview/ 下）")
    parser.add_argument("--options", action="store_true",
                        help="列出传感器支持的全部选项（含投影开关是否存在）")
    args = parser.parse_args()

    failures = 0

    # ------------------------------------------------------------ 本机 D405
    print("[1] 本机 D405（GUI 同款：进程内直接 pyrealsense2）")
    camera_ok = False
    try:
        result = LocalD405().probe()
        camera_ok = bool(result.get("ok"))
        state = "OK" if camera_ok else "失败"
        print(f"    {state}：{result.get('detail')}")
        if not camera_ok:
            failures += 1
    except LocalD405Error as exc:
        print(f"    失败：{exc}")
        failures += 1

    # ------------------------------------------------------- 传感器选项（可选）
    if args.options:
        print("[1b] 传感器选项（投影开关/预设/曝光等；个别项要开流才有真实值）")
        try:
            report_sensor_options()
        except Exception as exc:  # noqa: BLE001
            print(f"    失败：{type(exc).__name__}: {exc}")
            failures += 1

    # ------------------------------------------------------------ 机械臂 TCP
    print(f"[2] 机械臂 {config.ROBOT_IP}:{config.ROBOT_PORT}（只做 TCP 预检，不建 SDK 连接）")
    try:
        with socket.create_connection((config.ROBOT_IP, config.ROBOT_PORT), timeout=2.0):
            pass
        print("    OK：端口可达（界面里点「连接」即可）")
    except OSError as exc:
        print(f"    失败：{exc}")
        print("    检查：机械臂是否开机、网线/网段、config.py 里的 ROBOT_IP/ROBOT_PORT")
        failures += 1

    # ------------------------------------------------------------ 实抓一帧
    # 真抓只在相机探活通过时做；机械臂不通不影响这一步
    if args.grab and camera_ok:
        print("[3] 真抓一帧（进程内直接抓图 → ChArUco 检出）")
        try:
            captured = LocalD405().capture(1)
            print(f"    已落盘：{captured['files']}")
            meta = captured.get("meta") or {}
            extra = captured.get("extra") or {}
            print(f"    实际开的流：{meta.get('enabled_streams')}")
            if extra:
                print("    留档流：" + "、".join(
                    f"{name} {len(paths)} 张" for name, paths in extra.items()))
                print(f"    深度尺度：{meta.get('depth_scale_m')} m/单位"
                      f" · depth→color 外参："
                      f"{'有' if meta.get('extrinsics') else '无'}")
            else:
                print("    ⚠ 没有留档流（配置或硬件带宽不够，已降级到彩色）")
            intr = meta.get("color_intrinsics") or {}
            if intr:
                print(f"    内参：fx={intr.get('fx'):.1f} fy={intr.get('fy'):.1f} "
                      f"cx={intr.get('ppx'):.1f} cy={intr.get('ppy'):.1f}")
            from camera.preview import PreviewDetector

            detect = PreviewDetector().annotate(captured["files"][0], meta)
            print(f"    检出：{'✔' if detect.get('ok') else '✖'} {detect.get('message')}")
            print(f"    叠加图：{detect.get('overlay')}")
        except Exception as exc:  # noqa: BLE001
            print(f"    失败：{type(exc).__name__}: {exc}")
            failures += 1
    elif args.grab:
        print("[3] 真抓跳过：相机探活没通过")

    if failures:
        print(f"\n{failures} 条链路不通 —— 按上面的提示排查")
        return 1

    print("\nPASS：链路检查完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
