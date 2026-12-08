> 历史项目记录。当前交付和页面编号见[新版操作手册](../../docs/USER_GUIDE.zh-CN.md)。

# ⑤ 工具头补偿与底盘位置补偿

打开 **⑤ 基准配准与轨迹**，在“工具头补偿”和“底盘位置补偿”两张卡片配置。

## 工具头 TCP

当前刷头沿法兰 +Z 伸出 373mm，填写：

```text
X=0 mm，Y=0 mm，Z=373 mm
RX=0°，RY=0°，RZ=0°
```

点击“保存 TCP”。默认文件：`stitch_data/baselink/tool_tcp.json`。
程序启动会自动载入；点击“生成法兰轨迹”或“导出”也会自动保存当前设置。
更换刷头时，修改 XYZ/旋转再保存。界面使用 mm/°，内核与导出 settings 使用 m/rad。

输入的是 `T_flange_from_tool`（刷头接触点相对零工具法兰），计算：

```text
T_base_from_flange = T_base_from_tool @ inverse(T_flange_from_tool)
```

法兰 Z 朝 Base -Z 时，+Z 373mm TCP 会使法兰原点比刷头接触点高 373mm；接触轨迹不动。
导出的矩阵已经完成 TCP 补偿，不应在仿真或执行端再加一遍 373mm。

## 底盘/Base 位移

输入的是**当前机械臂 Base 在采图时机械臂 Base 下的位置和朝向**，不是导航地图中的绝对坐标：

```text
ΔX、ΔY：当前 Base 原点相对采图时 Base 原点的位置（采图时 Base 的 XY 轴，mm）
Δyaw：当前 Base 相对采图时 Base 绕 +Z 的右手转角（°）
```

例如实车确实沿旧 Base -X 移动了 300mm，填 `ΔX=-300，ΔY=0，Δyaw=0`，再启用补偿。
同一固定物体在新 Base 下的 X 会增加 300mm。这里只计算坐标变化，不控制底盘移动；
未实际移动的数值只能用于试算，不能作为实物执行坐标。

默认关闭、全零。点击“保存位移”，文件为 `stitch_data/baselink/base_position_compensation.json`。
位移配置绑定当前 D405 源云；切换源云时关闭旧补偿。重新采图后点击“归零并关闭”并保存，避免重复补偿。

机械臂 Base 和底盘中心不重合时，尤其旋转底盘后，不能直接拿底盘中心的 ΔX/ΔY 代入。
已知底盘到机械臂安装变换 A、采图和当前底盘地图位姿 P0/P1 时：

```text
T_captureBase_from_currentBase = inverse(P0 @ A) @ (P1 @ A)
T_currentBase_from_reference = inverse(T_captureBase_from_currentBase) @ T_captureBase_from_reference
```

从该矩阵提取 XY/yaw 填入界面。此功能用于正装、平地上的 XY/yaw 位移；900mm 安装高度不填在这里。
仅在目标保持静止、已知实际位移的前提下复用旧采图关系；有导航定位误差时应重新采图配准。

## 使用顺序

1. 加载 D405 源云、数采云和 `.poly`，完成手动对齐/配准。
2. 确认工具 TCP；若采图后实车移动过，填写并启用底盘/Base 位移。
3. 点击“生成法兰轨迹”，在“最终法兰”视图看补偿后的轨迹；点云也显示在相同的当前 Base 下。
4. 点击“导出矩阵、对齐云和法兰轨迹”。导出会重新使用当前参数生成，避免旧预览导致过期结果。
5. 在仿真中继续做 IK、真实关节限位、连续性及刷头碰撞检查。

导出的 `registration.json`、`reference_aligned_base.ply`、`trajectory_base.poly` 和 `flange_trajectory.json`
统一使用当前 Base。JSON 同时保留采图 Base、当前 Base 和数采系之间的变换，便于追溯。
这些是真实机械臂 Base/零工具法兰几何目标；仿真的 Base/tool0 差异仍需由仿真适配层处理。
