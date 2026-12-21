# Gemini 336L 四阶段流程

入口脚本是 `scripts/run_algorithm_workflow.py`。它把现有模块串成四个可续跑阶段

1. `capture-stitch` 读取 `vis1.json`，使用 Gemini 336L 连接和 ④ `ScanSequence` 逐点停稳采图，再用 `F_i @ X` 保存整批 `stitched/merged.npz`。
2. `register` 以拼接点云为源，以 `812.ply` 为三角 Mesh 参考，读取 `manual_alignment.json` 的 `T_reference_from_base`，走可见区域 Point-to-Mesh 配准并写入绑定摘要。
3. `solve` 将配准结果绑定到名义法兰轨迹，载入限制点和工具尺寸，使用首轮 `ik_report.json` 做单点 warm-start。单点报告通过后，会用同一批关节解做整条路径、插值、碰撞和参考云复核。只有完整路径报告通过才导出 `joint_program.json`。
4. `execute` 导入审核后的关节程序，设置 CANFD 频率和速度，并通过 `GuiService.execute_checked()` 做实时设备预检后执行。普通轨迹的 Gemini 观测可在 `visual_servo.mode=observe` 开启。观测不会修改关节目标。

## 运行

在 Orin 工程目录执行。先保存并正常关闭已打开的手眼窗口，避免两份 GUI 同时占用相机或机械臂。Orin 的 base Python 没有 PyQt5，需要使用手眼应用的 `work` Conda 环境。若当前终端没有 `DISPLAY`，设置为手眼窗口使用的 X11 转发显示。

```bash
export DISPLAY="${DISPLAY:-localhost:10.0}"
/home/hw01/miniconda3/envs/work/bin/python scripts/run_algorithm_workflow.py --config d405_handeye/workflow_config.json all \
  --confirm-capture RUN_REAL_CAPTURE \
  --confirm-operator RUN_REAL_HARDWARE \
  --confirm-controller CONTROLLER_ID_CONFIRMED
```

这个命令会依次完成④、⑤、⑥和⑧。④每个点都会真实走位，⑧会在审核通过后执行 CANFD 轨迹。任一阶段失败会立即停止，不会跳过检查继续运动。三项确认需要在本次命令中全部提供，不能只靠配置文件授权。

单独调试时仍可逐阶段运行 `capture-stitch`、`register`、`solve` 和 `execute`。只想验证算法时运行 `register` 和 `solve`，这两步不会连接机械臂。

只执行采图拼接阶段的命令是

```bash
/home/hw01/miniconda3/envs/work/bin/python scripts/run_algorithm_workflow.py --config d405_handeye/workflow_config.json capture-stitch \
  --confirm-capture RUN_REAL_CAPTURE
```

`execute` 不接受配置文件里的 `allow_motion` 作为授权。每次执行都必须同时传入操作者授权和现场控制器身份核对字符串。

如果要用带 `scan.json`、法兰位姿和手眼溯源的单帧点云，可以覆盖源文件

```bash
python3 scripts/run_algorithm_workflow.py --config d405_handeye/workflow_config.json register \
  --source /mnt/data/.../samples/scan_003/cloud_00.npz
```

没有这些观测溯源的裸光轴点云会被⑤拒绝，避免把相机坐标误当成机器人 Base。

`trajectory_geometry` 为空时，`solve` 会从首轮报告所在目录寻找报告绑定的名义轨迹副本。若首轮报告没有携带该副本，必须在配置中填写一个明确的法兰几何 JSON。`merged_cloud=latest` 会从 `positions_file` 所在目录下寻找最新的整批 `scan_*/stitched/merged.npz`。

## 产物

阶段目录中的 `stage.json` 是续跑摘要。⑤保存 `registration.json`、配准对齐 Mesh 与指标。⑥保存 `nominal_geometry.json`、`ik_point_warm_start.json`、`ik_path_report.json` 和执行程序目录。任何输入摘要、模型摘要、轨迹点序、TCP、工具几何或限制点不一致时，后续阶段会停止。
