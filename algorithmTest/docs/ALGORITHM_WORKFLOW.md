# Gemini 336L 四阶段流程

入口脚本是 `scripts/run_algorithm_workflow.py`。它把现有模块串成四个可续跑阶段

1. `capture-stitch` 读取 `vis1.json`，使用 Gemini 336L 连接和 ④ `ScanSequence` 逐点停稳采图，再用 `F_i @ X` 保存整批 `stitched/merged.npz`。
2. `register` 以拼接点云为源，以 `812.ply` 为三角 Mesh 参考，读取 `manual_alignment.json` 的 `T_reference_from_base`，走可见区域 Point-to-Mesh 配准并写入绑定摘要。
3. `solve` 将配准结果绑定到名义法兰轨迹，载入限制点和工具尺寸，使用首轮 `ik_report.json` 做单点 warm-start。单点报告通过后，会用同一批关节解做整条路径、插值、碰撞和参考云复核。只有完整路径报告通过才导出 `joint_program.json`。
4. `execute` 导入审核后的关节程序，设置 CANFD 频率和速度，并通过 `GuiService.execute_checked()` 做实时设备预检后执行。普通轨迹的 Gemini 观测可在 `visual_servo.mode=observe` 开启。观测不会修改关节目标。

## 运行

在 Orin 工程目录执行

```bash
python3 scripts/run_algorithm_workflow.py --config d405_handeye/workflow_config.json register
python3 scripts/run_algorithm_workflow.py --config d405_handeye/workflow_config.json solve
python3 scripts/run_algorithm_workflow.py --config d405_handeye/workflow_config.json execute \
  --confirm-operator RUN_REAL_HARDWARE \
  --confirm-controller CONTROLLER_ID_CONFIRMED
```

④ 会真实走位，必须单独确认

```bash
python3 scripts/run_algorithm_workflow.py --config d405_handeye/workflow_config.json capture-stitch \
  --confirm-capture RUN_REAL_CAPTURE
```

`execute` 不接受配置文件里的 `allow_motion` 作为授权。每次执行都必须同时传入操作者授权和现场控制器身份核对字符串。普通测试只运行 `register`、`solve`，不会连接控制器或调用相机。

如果要用带 `scan.json`、法兰位姿和手眼溯源的单帧点云，可以覆盖源文件

```bash
python3 scripts/run_algorithm_workflow.py --config d405_handeye/workflow_config.json register \
  --source /mnt/data/.../samples/scan_003/cloud_00.npz
```

没有这些观测溯源的裸光轴点云会被⑤拒绝，避免把相机坐标误当成机器人 Base。

`trajectory_geometry` 为空时，`solve` 会从首轮报告所在目录寻找报告绑定的名义轨迹副本。若首轮报告没有携带该副本，必须在配置中填写一个明确的法兰几何 JSON。`merged_cloud=latest` 会从 `positions_file` 所在目录下寻找最新的整批 `scan_*/stitched/merged.npz`。

## 产物

阶段目录中的 `stage.json` 是续跑摘要。⑤保存 `registration.json`、配准对齐 Mesh 与指标。⑥保存 `nominal_geometry.json`、`ik_point_warm_start.json`、`ik_path_report.json` 和执行程序目录。任何输入摘要、模型摘要、轨迹点序、TCP、工具几何或限制点不一致时，后续阶段会停止。
