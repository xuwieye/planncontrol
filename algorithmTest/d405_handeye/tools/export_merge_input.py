# -*- coding: utf-8 -*-
"""把 ④页采集会话导出成 ``merge.py`` 认的数据格式（``captures2/``）。

为什么需要它
------------
``merge.py``（仓库根目录那一份，纯几何 ICP + 位姿图的参考实现）读的是**它自己那套**
采集管线的产物：

    captures2/intrinsics.json            # fx fy cx cy width height depth_scale
    captures2/<名字>_rgb.png             # 彩色帧
    captures2/<名字>_depth_refined.png   # 深度帧（uint16 × depth_scale = 米）

本机没有这套数据（整个 home 里一个 ``intrinsics.json`` 都没有），所以直接

    python merge.py
    -> FileNotFoundError: 'captures2/intrinsics.json'

是**缺数据**，不是代码有错。本工具把 ④页的会话

    stitch_data/scan_*/samples/scan_XXX/{color_0*.jpg, depth_0*.png, scan.json}

翻译成上面那套格式，于是 ``merge.py`` 能**原样跑我们自己的真实数据** —— 用来跟
④页「配准拼接」（``calib/register.py``，同一套算法的移植版，额外用了机械臂位姿当
初值）对照着看。

翻译规则（都记在 ``export_meta.json`` 里）
-----------------------------------------
* 彩色取 ``color_00.jpg`` → ``<名字>_rgb.png``（PNG，无损）；
* 深度把 3 帧 ``depth_0*.png`` **逐像素取中位**（与④页建点云时的做法一致；
  ``--no-median`` 则只用第 1 帧）→ ``<名字>_depth_refined.png``；
* 内参用 ``scan.json`` 里的**深度**内参：raw 深度图在深度/左红外网格上，用它反投影
  才正确（套彩色内参会有主点差 ~6px 的系统性形变）；
* 名字沿用样本目录名（``scan_001``…），排序 = 采集顺序 —— ``merge.py`` 的相邻边是
  **单位阵初值**，靠的就是「相邻帧有重叠」，顺序不能乱。

用法::

    python tools/export_merge_input.py                     # 最新会话 -> <repo>/captures2
    python tools/export_merge_input.py --list              # 看有哪些会话
    python tools/export_merge_input.py --session <名字> --out /tmp/cap
    python tools/export_merge_input.py --indices 1 3 5     # 只导这几个样本
    python tools/export_merge_input.py --dry-run           # 只说要写什么

导出之后（参数按我们场景调过；``merge.py`` 默认 MAX_DEPTH=0.5 会把 0.8~1.1m 的场面裁光）::

    cd /path/to/handeye_realsense
    python merge.py \\
        --min-depth 0.15 --max-depth 1.5 --voxel 0.004 \\
        --scales 0.02 0.008 0.003 --fitness 0.30
"""

import argparse
import glob
import json
import os
import sys
import warnings

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)                       # .../d405_handeye
REPO = os.path.dirname(PROJECT)                       # .../handeye_realsense（merge.py 所在）
STITCH_ROOT = os.path.join(PROJECT, "stitch_data")
DEFAULT_OUT = os.path.join(REPO, "captures2")         # merge.py 的 CAPTURE_DIR 默认值

# 我们生成的文件名（重复导出时按这两个模式清旧文件，免得 merge.py 的 glob 把上一批也读进去）
RGB_PAT = "*_rgb.png"
DEPTH_PAT = "*_depth_refined.png"


def load_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return default


def list_sessions():
    return sorted(d for d in glob.glob(os.path.join(STITCH_ROOT, "scan_*"))
                  if os.path.isdir(d))


def pick_session(name=None):
    sessions = list_sessions()
    if not sessions:
        raise SystemExit(f"stitch_data/ 下没有 scan_* 会话：{STITCH_ROOT}")
    if not name:
        return sessions[-1]
    for path in sessions:
        if os.path.basename(path) == name or path == name:
            return path
    raise SystemExit(f"找不到会话 {name!r}（用 --list 看有哪些）")


def sample_dirs(session_dir):
    base = os.path.join(session_dir, "samples")
    out = []
    for path in sorted(glob.glob(os.path.join(base, "scan_*"))):
        suffix = os.path.basename(path).split("_")[-1]
        out.append((int(suffix) if suffix.isdigit() else -1, path))
    return [path for _, path in sorted(out)]


def depth_median(paths):
    """多帧深度逐像素取中位：无效点（0）不参与；全无效 -> 0。返回 uint16。"""
    frames = []
    for path in paths:
        image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise RuntimeError(f"读不了深度图：{path}")
        frames.append(image.astype(np.float32))
    if not frames:
        raise RuntimeError("没有深度帧")
    if len(frames) == 1:
        return np.clip(frames[0], 0, 65535).astype(np.uint16)
    stack = np.stack(frames)
    stack[stack <= 0] = np.nan                        # 0 = 无效，别拉低中位数
    with np.errstate(all="ignore"), warnings.catch_warnings():
        # 全无效的像素会出「All-NaN slice」警告，下面 nan_to_num 会补 0，不必刷屏
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(stack, axis=0)
    median = np.nan_to_num(median, nan=0.0)
    return np.clip(np.round(median), 0, 65535).astype(np.uint16)


def intrinsics_of(scan, session_meta, sample_dir):
    """从 scan.json（其次会话 meta.json）里取**深度**内参 + depth_scale。"""
    camera = scan.get("camera") or {}
    depth = (camera.get("streams") or {}).get("depth") or {}
    source = "scan.json:camera.streams.depth"
    if not depth:
        meta_cam = (session_meta or {}).get("camera") or {}
        depth = (meta_cam.get("streams") or {}).get("depth") or {}
        source = "meta.json:camera.streams.depth（scan.json 没记）"
    if not depth:
        raise RuntimeError(f"{os.path.basename(sample_dir)}：scan.json 里没有深度内参")

    scale = camera.get("depth_scale_m")
    if not scale:
        scale = ((session_meta or {}).get("camera") or {}).get("depth_scale_m")
    if not scale:
        raise RuntimeError(f"{os.path.basename(sample_dir)}：没有 depth_scale_m")

    return {
        "fx": float(depth["fx"]),
        "fy": float(depth["fy"]),
        "cx": float(depth["ppx"]),
        "cy": float(depth["ppy"]),
        "width": int(depth.get("w") or 0),
        "height": int(depth.get("h") or 0),
        "depth_scale": float(scale),
    }, source


def describe(intr):
    return (f"fx={intr['fx']:.2f} fy={intr['fy']:.2f} cx={intr['cx']:.2f} "
            f"cy={intr['cy']:.2f} {intr['width']}x{intr['height']} "
            f"depth_scale={intr['depth_scale']:.3g}")


def export(session_dir, out_dir, indices=None, use_median=True, dry_run=False):
    meta = load_json(os.path.join(session_dir, "meta.json")) or {}
    rows, problems = [], []

    for sample_dir in sample_dirs(session_dir):
        name = os.path.basename(sample_dir)
        index = int(name.split("_")[-1]) if name.split("_")[-1].isdigit() else -1
        if indices and index not in indices:
            continue
        scan = load_json(os.path.join(sample_dir, "scan.json"))
        if not scan:
            problems.append(f"{name}: 没有 scan.json（采样没完成？跳过）")
            continue
        colors = sorted(glob.glob(os.path.join(sample_dir, "color_*.jpg")))
        depths = sorted(glob.glob(os.path.join(sample_dir, "depth_*.png")))
        if not colors or not depths:
            problems.append(f"{name}: 缺彩色({len(colors)})/深度({len(depths)})帧（跳过）")
            continue
        try:
            intr, source = intrinsics_of(scan, meta, sample_dir)
        except RuntimeError as error:
            problems.append(f"{name}: {error}（跳过）")
            continue
        if not intr["width"] or not intr["height"]:
            size = cv2.imread(depths[0], cv2.IMREAD_UNCHANGED)
            intr["height"], intr["width"] = size.shape[:2]
        rows.append({
            "name": name, "index": index, "color": colors[0],
            "depths": depths if use_median else depths[:1],
            "intr": intr, "intr_source": source,
            "point_count": (scan.get("cloud") or {}).get("points"),
        })

    if not rows:
        raise SystemExit("没有可导出的样本" + ("；" + "；".join(problems) if problems else ""))

    # 各样本记的内参必须一致，否则拼出来会有系统性形变
    first = rows[0]["intr"]
    for row in rows[1:]:
        if any(abs(row["intr"][k] - first[k]) > 1e-6
               for k in ("fx", "fy", "cx", "cy", "width", "height", "depth_scale")):
            problems.append(f"{row['name']}: 内参与 {rows[0]['name']} 不一致（仍按各自的写？"
                            "——不会，统一用第一份；请检查会话）")
    for row in rows:
        row["intr"] = first

    print(f"会话：{session_dir}")
    print(f"内参（{rows[0]['intr_source']}）：{describe(first)}")
    print(f"深度合成：{'3 帧逐像素中位' if len(rows[0]['depths']) > 1 else '只取第 1 帧'}"
          f" · 内参统一用第一份")
    for note in problems:
        print(f"  [注意] {note}")
    print(f"输出目录：{out_dir}")
    for row in rows:
        print(f"  {row['name']}: {os.path.basename(row['color'])} + "
              f"{len(row['depths'])} 帧深度 -> {row['name']}_rgb.png / "
              f"{row['name']}_depth_refined.png")
    if dry_run:
        print("\n--dry-run：什么都没写。")
        return rows

    os.makedirs(out_dir, exist_ok=True)
    # 清掉上一批我们生成的成对文件（否则 merge.py 的 glob 会把它们也读进去）
    stale = set(glob.glob(os.path.join(out_dir, RGB_PAT)))
    stale |= set(glob.glob(os.path.join(out_dir, DEPTH_PAT)))
    for path in sorted(stale):
        os.remove(path)
    if stale:
        print(f"\n清掉旧批次 {len(stale)} 个文件（*_rgb.png / *_depth_refined.png）")

    for row in rows:
        color = cv2.imread(row["color"])
        if color is None:
            raise SystemExit(f"读不了彩色图：{row['color']}")
        cv2.imwrite(os.path.join(out_dir, f"{row['name']}_rgb.png"), color)
        cv2.imwrite(os.path.join(out_dir, f"{row['name']}_depth_refined.png"),
                    depth_median(row["depths"]))

    intr_out = dict(first)
    intr_out.update({
        "source": rows[0]["intr_source"],
        "convention": "deproject in the depth/left-IR optical frame; "
                      "depth images are raw uint16 x depth_scale",
    })
    with open(os.path.join(out_dir, "intrinsics.json"), "w", encoding="utf-8") as handle:
        json.dump(intr_out, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    with open(os.path.join(out_dir, "export_meta.json"), "w", encoding="utf-8") as handle:
        json.dump({
            "from_session": session_dir,
            "samples": [os.path.basename(row["color"]) for row in rows],
            "names": [row["name"] for row in rows],
            "depth_median": len(rows[0]["depths"]) > 1,
            "intrinsics_source": rows[0]["intr_source"],
            "note": "由 d405_handeye/tools/export_merge_input.py 生成，供仓库根目录的 "
                    "merge.py 当输入；彩色是 color_00.jpg，深度是 depth_0*.png 的逐像素中位。",
        }, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(f"\n写好 {len(rows)} 帧 + intrinsics.json + export_meta.json -> {out_dir}")
    rel = os.path.relpath(out_dir, REPO)
    print("接着跑（参数按我们场景调过：默认 MAX_DEPTH=0.5 会把点裁光）：")
    print(f"  cd {REPO}")
    print(f"  python merge.py --dir {rel} \\")
    print("      --min-depth 0.15 --max-depth 1.5 --voxel 0.004 \\")
    print("      --scales 0.02 0.008 0.003 --fitness 0.30")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="把 ④页会话导出成 merge.py 的输入格式（captures2/）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("session", nargs="?", help="会话目录或名字（默认最新）")
    parser.add_argument("--session", dest="session_opt", help="会话目录或名字（同上）")
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"输出目录（默认 {DEFAULT_OUT}）")
    parser.add_argument("--indices", type=int, nargs="+", help="只导这几个样本序号")
    parser.add_argument("--no-median", action="store_true", help="深度只用第 1 帧，不取中位")
    parser.add_argument("--dry-run", action="store_true", help="只打印将写什么，不落盘")
    parser.add_argument("--list", action="store_true", help="列出可用会话")
    args = parser.parse_args(argv)

    if args.list:
        for path in list_sessions():
            count = len(sample_dirs(path))
            roi = "有 roi.json" if os.path.exists(os.path.join(path, "roi.json")) else "无 roi.json"
            print(f"  {os.path.basename(path)}   {count} 个样本   {roi}")
        return 0

    export(pick_session(args.session or args.session_opt), os.path.abspath(args.out),
           indices=set(args.indices) if args.indices else None,
           use_median=not args.no_median, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
