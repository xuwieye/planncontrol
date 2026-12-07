# -*- coding: utf-8 -*-
"""把功能⑤法兰位姿生成/上传为睿尔曼官方在线工程。

默认行为只连接控制器做连续逆解并生成 ``.txt``，不会上传、切模式或运动。
传 ``--save-id`` 才只保存到控制器；再传 ``--run-simulation`` 才切到仿真模式
并运行。任何运行动作前都会回读 mode=0，真实模式绝不执行。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from calib import realman_program as rp  # noqa: E402
from robot.arm_client import ArmClient, RobotError  # noqa: E402


def parser() -> argparse.ArgumentParser:
    default_input = Path(config.REFERENCE_OUTPUT_ROOT) / "flange_trajectory.json"
    cli = argparse.ArgumentParser(
        description="功能⑤ flange_trajectory.json → 睿尔曼官方在线工程 TXT")
    cli.add_argument("--input", default=str(default_input),
                     help="功能⑤导出的 flange_trajectory.json")
    cli.add_argument("--output", default="",
                     help="输出 TXT；默认放在输入文件旁的 realman_flange_program.txt")
    cli.add_argument("--ip", default=config.ROBOT_IP, help="睿尔曼控制器 IP")
    cli.add_argument("--port", type=int, default=config.ROBOT_PORT, help="控制器端口")
    cli.add_argument("--speed", type=int, default=10, help="官方工程速度比例 1~100")
    cli.add_argument("--max-joint-step-deg", type=float, default=35.0,
                     help="相邻轨迹点允许的最大单关节变化，超过即拒绝导出")
    cli.add_argument("--z-tolerance-deg", type=float, default=1.0,
                     help="法兰 Z 相对 Base -Z 的最大允许偏差")
    cli.add_argument("--max-reach-m", type=float, default=0.732,
                     help="法兰到 Base 原点的标称最大工作半径；RX75 视觉版默认 0.732 m")
    cli.add_argument("--seed-joints", type=float, nargs="+",
                     help="逆解种子关节（°）；默认读取控制器当前 7 关节")
    cli.add_argument("--save-id", type=int,
                     help="上传并保存到控制器的在线工程编号 1~100；不填则只生成本地 TXT")
    cli.add_argument("--overwrite", action="store_true",
                     help="若 save-id 已存在，先删除再上传")
    cli.add_argument("--run-simulation", action="store_true",
                     help="切换 mode=0 并在官方仿真模型中运行；必须同时给 --save-id")
    cli.add_argument("--skip-z-check", action="store_true",
                     help="跳过 Base -Z 检查（仅调试老文件，不推荐）")
    return cli


def _existing_program(client: ArmClient, save_id: int) -> dict | None:
    for item in client.online_programs():
        if int(item.get("id", -1)) == int(save_id):
            return item
    return None


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    if not 1 <= int(args.speed) <= 100:
        raise SystemExit("--speed 必须在 1~100 之间")
    if args.run_simulation and args.save_id is None:
        raise SystemExit("--run-simulation 必须同时指定 --save-id")
    if args.save_id is not None and not 1 <= int(args.save_id) <= 100:
        raise SystemExit("--save-id 必须在 1~100 之间")

    records, source_info = rp.load_flange_trajectory(args.input)
    if args.skip_z_check:
        z_deviation = None
        print("[WARN] 已跳过法兰 Z 朝 Base -Z 检查", flush=True)
    else:
        z_deviation = rp.validate_base_negative_z(records, args.z_tolerance_deg)
        print(f"[OK] 法兰 Z 朝 Base -Z，最大偏差 {z_deviation:.6f}°", flush=True)
    print(f"[INFO] 读入 {source_info['pose_count']} 点 / "
          f"{source_info['segment_count']} 段：{source_info['path']}", flush=True)

    output = (Path(args.output).expanduser().resolve() if args.output
              else Path(args.input).expanduser().resolve().with_name(
                  "realman_flange_program.txt"))
    client = ArmClient()
    client.on_log = lambda level, text: print(f"[{level}] {text}", flush=True)
    started = time.monotonic()
    try:
        info = client.connect(args.ip, args.port)
        dof = int(info.get("arm_dof") or client.dof)
        if dof != 7:
            raise rp.RealManProgramError(
                f"当前连接的是 {dof} 轴机械臂；本轨迹目标为 RM75 7 轴，拒绝转换")

        reach = rp.validate_reach_upper_bound(records, args.max_reach_m)
        print(f"[OK] 球面距离必要条件：{reach['minimum_m']:.3f}~"
              f"{reach['maximum_m']:.3f} m，均不超过 {args.max_reach_m:.3f} m；"
              "仍需连续逆解确认实际可达", flush=True)

        state = client.get_state()
        seed = list(args.seed_joints) if args.seed_joints is not None else state["joint"]
        if len(seed) != dof:
            raise rp.RealManProgramError(
                f"逆解种子应为 {dof} 个关节角，实际 {len(seed)} 个")
        low, high = client.joint_limits()

        def progress(done, total, record):
            if done == 1 or done == total or done % max(1, total // 20) == 0:
                print(f"[IK] {done}/{total} · {record.label}", flush=True)

        joints, metrics = rp.solve_joint_path(
            records,
            lambda pose, reference: client.inverse_kinematics(pose, reference),
            seed, low, high,
            max_joint_step_deg=args.max_joint_step_deg,
            on_progress=progress,
        )
        program = rp.write_official_project(output, joints, dof)

        manifest = {
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": source_info,
            "program": str(program),
            "format": {
                "name": "RealMan online program / joint trajectory",
                "joint_unit": "0.001 degree",
                "line_ending": "CRLF",
            },
            "robot": {
                "ip": args.ip,
                "port": args.port,
                "model": info.get("arm_model"),
                "dof": dof,
            },
            "seed_joints_deg": [float(value) for value in seed],
            "joint_limits_deg": {"low": low, "high": high},
            "metrics": metrics,
            "radial_workspace": reach,
            "z_max_deviation_deg": z_deviation,
            "speed_percent": int(args.speed),
        }
        manifest_path = program.with_suffix(".manifest.json")
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[OK] 官方工程已生成：{program}", flush=True)
        print(f"[OK] 校验清单：{manifest_path}", flush=True)
        print(f"[INFO] 轨迹内最大相邻关节步长："
              f"{metrics['path_max_joint_step_deg']:.3f}°；"
              f"当前姿态到起点最大关节变化：{metrics['start_joint_step_deg']:.3f}°",
              flush=True)

        if args.save_id is not None:
            existing = _existing_program(client, args.save_id)
            if existing is not None:
                if not args.overwrite:
                    name = existing.get("trajectory_name", "")
                    raise rp.RealManProgramError(
                        f"控制器在线工程 ID {args.save_id} 已存在（{name}）；"
                        "换一个 --save-id，或明确加 --overwrite")
                print(f"[WARN] 删除已有在线工程 ID {args.save_id}", flush=True)
                client.delete_online_program(args.save_id)

            if args.run_simulation:
                print("[WARN] 切换控制器到仿真模式 mode=0", flush=True)
                client.set_run_mode(0)
                if client.run_mode() != 0:
                    raise RobotError("仿真模式回读失败，拒绝执行")
                client.upload_online_program(
                    str(program), save_id=args.save_id, speed=args.speed, run=True)
                print(f"[OK] 已上传 ID {args.save_id} 并在官方仿真模型运行；"
                      "控制器保持仿真模式", flush=True)
            else:
                client.upload_online_program(
                    str(program), save_id=args.save_id, speed=args.speed, run=False)
                print(f"[OK] 已只保存到控制器 ID {args.save_id}，未运行；"
                      "可在官方示教器“数据管理/图形化编程”中查看", flush=True)
    finally:
        client.disconnect()

    print(f"[DONE] 用时 {time.monotonic() - started:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (rp.RealManProgramError, RobotError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2)
