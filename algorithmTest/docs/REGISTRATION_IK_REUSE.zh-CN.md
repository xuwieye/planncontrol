# ⑥ 配准复用逆解

「用首轮报告快速逆解」用于采用同一份参考云、重新定位 Base 或更新工具 TCP 后的离线逆解。首轮对应点的关节角作为数值种子，候选按本轮几何、容差和碰撞条件验收。

## 操作步骤

1. 在首轮⑥完成逐点逆解，保留 `ik_report.json`、它所绑定的几何文件及⑤使用的原始参考云。首轮报告要有全部点的有效关节解。
2. 在⑤核对当前配准绑定的参考云及单位。在⑥按当前 Base 和工具 TCP 生成并保存法兰轨迹。段数、每段点数和点序要与首轮对应。若重新绘制、增删点或改变点序，使用普通逐点逆解生成新一轮报告。
3. 在⑥点击「用首轮报告快速逆解」，选择首轮的 `ik_report.json`。程序核对机械臂模型摘要、报告绑定的几何摘要、参考云内容与单位，以及两轮轨迹的配准与 TCP 变换关系。
4. 查看「并行换算通过」「常规重解」和单点通过数。单点全部通过后可应用候选到编辑器。「用当前解做路径测试」可复用这组关节角，检查相邻关节连线、奇异区和参考插值路径。

参考云文件路径变化时，先在⑤绑定内容和单位一致的原文件。更换工具 TCP 时先更新⑥保存的法兰几何。报告中的 `geometry_match` 记录代码采纳的位姿对应关系。

## 输入准备与计时

`timing.preparation_seconds` 从进入 `audit_geometry()` 开始，结束于调用求解器前。代码按顺序处理以下工作。

1. 读取并校验当前几何，构建有序的名义法兰位姿及逐点容差，核对当前 Base、TCP、工具实体尺寸和模型。
2. 自动点云检查模式下，读取参考云并校验 SHA-256。按文件单位转成米，应用⑤已有的参考云到当前 Base 矩阵，保存为同目录的 `point_cloud_current_base.npy`，并记录快照摘要。
3. `registration_ik.prepare()` 读取首轮 IK，逐点形成旧关节种子、当前目标和容差内偏移。
4. 创建本地 SDK 和 URDF 运动学后端、地面和限制区模型。有参考云快照时构造 `cKDTree`，供后面查询各状态的碰撞距离。

一份 363 个轨迹点、543,339 个参考云点的 Orin 报告，输入准备为 3.04 秒。用相同输入复测准备阶段为 3.26 秒，其中轨迹处理约 0.71 秒、参考云与快照约 1.89 秒、首轮 IK 绑定和换算约 0.23 秒、后端初始化约 0.43 秒。后端初始化的约 0.39 秒用于建树。这些子阶段用时来自复测，会随平台、数据、库初始化和缓存改变。

## TCP 换算与并行通道

在保留 TCP 位姿的分支，当前目标法兰按以下顺序换算。`F1` 是首轮法兰位姿，`K_old` 与 `K_new` 是两轮法兰到 TCP 的偏置。

```text
delta_base = T_B2_from_reference @ inverse(T_B1_from_reference)
F2 = delta_base @ F1 @ K_old @ inverse(K_new)
```

例如两轮 Base 对齐且 TCP 的法兰 Z 偏置从 373 mm 改为 350 mm 时，名义法兰沿自身 +Z 补偿 23 mm，以保留原 TCP 位姿。位姿偏移按当前点的容差裁剪，再形成当前目标。

`candidates()` 使用 `min(4, available_cores, max(1, point_count // 64))` 决定通道数，可用核数读取 CPU 亲和性。多通道时使用 `ThreadPoolExecutor` 和 `np.array_split` 划分连续的点号区间，线程由操作系统调度。363 点且可用核数不少于 4 时，四块分别为 91、91、91、90 点，线程结果按提交顺序拼接。

`_solve_batch()` 在每个区块内批量做阻尼最小二乘修正。每点保留其旧 J4 正负分支，关节求解边界预留 3.21°，最多迭代 12 轮，每轮的最大关节修正限制为 5°。合并候选后，调用方按原轨迹顺序验收。

## 逐点验收和回退

1. 对同一段内已有前一点解的候选，先核对关节步差。SDK 正解复核要求法兰与 TCP 的位置误差均不超过 0.02 mm，姿态误差不超过 0.02°。
2. 正解通过后，按当前设置检查关节限位、SDK 自碰撞、地面、限制几何和参考点云。自动点云检查按机械臂连杆和已启用的相机包围盒查询近邻点。
3. 快速候选未通过时，按轨迹顺序用上一个已通过的关节解作种子做本地有界求解。回退候选使用同样的验收。未通过的点在报告中有对应的失败记录。

一次 363 点实测采用 355 个快速候选，第 1 段第 12 至 19 点因快速候选的 FK 残差超限进入本地重解。最终 363 点均通过单点检查，官方 SDK 逆解调用为 0。候选并行计算约 0.04 秒，单点碰撞与限位约 1.32 秒，总计约 4.92 秒。

## 报告字段和源码

- `registration_warm_start.worker_count` 记录实际并行通道数。`mapped_points` 统计采用快速候选且通过检查的点。`fallback_points` 是总点数减去 `mapped_points`，最终通过状态看 `point_checked_points` 和 `failures`。
- `rows[].reference_kind` 记录候选来源，常见值为 `registration_warm_start` 或 `local_continuation`。`rows[].tcp_error_mm` 和 `rotation_error_deg` 为离线 SDK 正解误差。
- `timing.phase_seconds` 分开记录并行候选、本地逐点重解、官方正解与单点验收。`timing.audit_wall_seconds` 是准备、求解与报告整理的总墙钟计时。
- `verification_mode=point_only` 的验收范围是单点姿态。`continuous_validation.checked_adjacent_edges` 和 `check_scope` 说明路径测试的实际范围。

- [⑥ 的操作入口与报告显示](../d405_handeye/ui/panels/trajectory_ik_panel.py)
- [准备阶段、运动学后端与计时](../d405_handeye/calib/geometry_ik_audit.py)
- [配准校验、TCP 换算和并行候选](../d405_handeye/calib/registration_ik.py)
- [逐点验收、回退与路径测试](../d405_handeye/calib/continuous_ik.py)
- [参考点云快照及碰撞索引](../d405_handeye/cleanbot_hardware/point_cloud_collision.py)
