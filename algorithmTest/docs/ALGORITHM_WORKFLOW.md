# Gemini 336L 四阶段流程

⑨流程页依序调用现有模块完成四个阶段

1. `capture-stitch` 读取 `vis1.json`，使用 Gemini 336L 连接和 ④ `ScanSequence` 逐点停稳采图，再用 `F_i @ X` 保存整批 `stitched/merged.npz`。
2. `register` 以拼接点云为源，以 `812.ply` 为三角 Mesh 参考，读取 `manual_alignment.json` 的 `T_reference_from_base`，走可见区域 Point-to-Mesh 配准并写入绑定摘要。
3. `solve` 将配准结果绑定到名义法兰轨迹，载入限制点和工具尺寸，使用首轮 `ik_report.json` 做单点 warm-start。单点报告通过后，会用同一批关节解做整条路径、插值、碰撞和参考云复核。只有完整路径报告通过才导出 `joint_program.json`。
4. `execute` 导入审核后的关节程序，设置 CANFD 频率和速度，并通过 `GuiService.execute_checked()` 做实时设备预检后执行。普通轨迹的 Gemini 观测可在 `visual_servo.mode=observe` 开启。观测不会修改关节目标。

## 运行

打开手眼工具的⑨「流程串联」页。配置路径区读取 `d405_handeye/workflow_config.json`，可浏览和修改点位、拼接云、Gemini 336L 手眼结果、Mesh、手动配准初值、首轮 IK 报告、限制点、IK 结果和待执行程序。可分别点击④、⑤、⑥或⑧按钮，也可点击「执行全部」串联运行。单独完成④、⑤、⑥后，配置会记录拼接云、配准文件和生成程序，供下一阶段继续使用。⑧可使用显式填写的程序路径；留空时会从 IK 输出目录和流程输出目录选择最新导出的程序。每阶段成功后，⑨会重新读取配置，确保自动写入的产物路径用于后续阶段。点击「从④⑤⑧页面读取当前选择」可同步当前 GUI 中选择的标定、已加载 Mesh、已启用且存在的手动初值、采图参数、工具参数、控制器连接、速度和 CANFD 频率。

④和⑧会复用①的机械臂连接。⑤和⑥支持离线单独运行。运行期间可在⑨页停止当前自动采图，⑧页保持禁用，顶部急停条仍可用。

运行结束后，配置文件记录本次使用的④采图参数、⑧轨迹速度、CANFD 频率和现场工具参数。`trajectory_geometry` 为空时，⑥会从首轮报告所在目录寻找报告绑定的名义轨迹副本。`merged_cloud=latest` 由本次④刚生成的 `merged.npz` 直接传给⑤。

## 产物

阶段目录中的 `stage.json` 是续跑摘要。⑤保存 `registration.json`、配准对齐 Mesh 与指标。⑥保存 `nominal_geometry.json`、`ik_point_warm_start.json`、`ik_path_report.json` 和执行程序目录。任何输入摘要、模型摘要、轨迹点序、TCP、工具几何或限制点不一致时，后续阶段会停止。
