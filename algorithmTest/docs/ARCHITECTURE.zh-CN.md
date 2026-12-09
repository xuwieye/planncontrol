# D405 工作流架构与算法

## 1. 模块边界

- `d405_handeye/main.py` 建立 Qt 应用与窗口。 `ui/main_window.py` 编排①至⑧，面板负责用户操作和状态。窗口启动后等待操作。
- `camera/`、`robot/` 和 `calib/` 负责观察数据、外参、拼接、参考云配准、几何轨迹以及离线逆解。Qt 后台任务用信号回传进度、结果与取消状态。
- `trajectory_editor/` 保存分段点、四元数和关联云，提供编辑、姿态显示、几何重采样、Mesh 绘制与覆盖路径相关功能。
- `cleanbot_hardware/` 负责模型检查、关节程序绑定、运行入口、运动方式、力控配置和报告。 `cleanbot_hardware/native/` 含定时透传与反馈保护的 C++ 实现。
- `tests/` 测试坐标、轨迹、逆解、碰撞、程序绑定、运行门禁和 UI 状态。SDK 和设备接入所需文件见 [安装说明](INSTALL.zh-CN.md)。

一个常规数据流为 `相机与法兰采样 → 手眼与 Base 拼接云 → 参考云配准 → TCP 几何与法兰位姿 → 离线检查报告 → 关节程序 → ⑧ 运行预检与执行`。⑦生成独立力控配置，供⑧的首点定位和擦拭使用。底盘导航按钮打开既有控制台，控制台负责自身认证、地图和导航。

## 2. 坐标链

`T_A_from_B` 将 B 系的列向量变换到 A 系。齐次矩阵平移及算法输入云统一为米，界面显示可转换为 mm／°。机械臂 Base 指模型根坐标以及与控制器法兰反馈所对应的实际基座坐标。

### 相机 → 采图 Base

设手眼外参 `X = T_flange_from_camera_optical`，第 k 帧法兰位姿 `F_k = T_captureBase_from_flange(k)`，则：

```text
p_captureBase = F_k @ X @ p_camera(k)
```

单帧云通常属于相机光学坐标。④输出拼接云已经处于采图 Base。采样法兰反馈的坐标角色须与外参一致。

### 数采参考系 → 当前 Base

⑤手动粗配准为 `A = T_reference_from_captureBase`，ICP 修正为 `C`，保存映射 `M = inv(C @ A) = T_captureBase_from_reference`。设 `D = T_captureBase_from_currentBase` 为采图后底盘实测位姿变化，则：

```text
T_currentBase_from_reference = inv(D) @ M
T_currentBase_from_TCP = T_currentBase_from_reference @ T_reference_from_TCP
T_currentBase_from_flange = T_currentBase_from_TCP @ inv(T_flange_from_TCP)
```

背景参考云与 TCP 轨迹共享前两轮坐标变换。当生成策略固定法兰轴向时，先生成该姿态，再按同一 TCP 偏置反算满足刷头位置的法兰原点。几何导出保留法兰和 TCP 的完整矩阵。⑧执行经绑定的关节目标。 `T_world_from_base` 表达安装与地面关系，供模型显示和地面检查使用。

高精 Mesh 可选按 D405 点距采样或指定体素。配准工作集与用于绘制的原始表面共享参考系。参考云变更时，文件摘要、单位和配准变换共同用于核对几何来源。

## 3. 连续逆解和约束

### 单点候选

`calib/geometry_ik_audit.py` 准备快照、SDK/URDF 后端和碰撞上下文。 `calib/continuous_ik.py` 按段点序生成候选，首点用输入的七轴关节种子，后续优先用上一个通过的解。程序在点级容差内调整目标，通过局部模型求解，并按模式使用 SDK 备用 IK 或官方 FK。成功候选经过限位、正解残差、自碰撞、工具和已启用场景检查。碰撞时可继续在相同约束和调用预算内尝试其他候选。

XYZ 增量沿当前 Base 轴。旋转增量乘到名义法兰姿态 `R_candidate = R_nominal @ Rz(ΔRZ) @ Ry(ΔRY) @ Rx(ΔRX)`。容差基准为刷头 TCP 时，保留指定 TCP 位置并计算 `p_flange = p_TCP − R_candidate @ p_flange_from_TCP`。容差属于目标搜索空间，实测误差和跟踪边界分别由运行阶段处理。

### 首轮解复用

`calib/registration_ik.py` 核对首轮报告及名义几何摘要、同一模型、参考云内容和单位、段点顺序与允许的位姿变换。用当前和首轮的执行 Base 配准矩阵计算 `Δ = T_B2_from_reference @ inv(T_B1_from_reference)`。TCP 改变且保持刷头目标时，首轮选定的法兰候选变换为：

```text
F2 = Δ @ F1 @ K_old @ inv(K_new)
K_old = T_flange_from_TCP_old
K_new = T_flange_from_TCP_new
```

固定 Base −Z 生成方式也支持保持接触位置及当前名义法兰朝向的变换关系。几何本身保持法兰位姿的情况可按相应身份核验。映射后的偏差按当前点容差构造候选，首轮对应点的关节角作为种子，经批量阻尼最小二乘和可用的并行分块计算。新候选逐点按本轮条件核验；失效候选进入连续求解的回退流程。并行通道和逐点验收的交界、准备阶段的计时和报告字段见 [配准复用逆解](REGISTRATION_IK_REUSE.zh-CN.md)。

### 模型和路径范围

- `restriction_points.py` 使用当前机械臂 Base 下的禁区配置，支持球、盒、有限圆柱以及附着在法兰的相机盒。机器人连杆和工具实体采用保守包络。禁区覆盖底座时，即使机械臂关节转动也可能报 `base_link` 碰撞。
- `point_cloud_collision.py` 对配准参考云在当前 Base 下冻结快照。点云检查采用已配置的机器人连杆与相机包络，范围包含基座和启用的法兰相机，刷杆与刷头在点云检查范围外。自碰撞、工具实体与环境禁区是独立检查。
- 选用「用当前解做路径测试」时，复用已求关节目标，检查端点、相邻连线和离线参考插值。根据点云配置，在同次测试或单独手动测试中检查配准云。离线模型仅覆盖其几何、配置和采样范围。
- 「关闭完整路径检查（本轨迹）」采用通过的逐点报告，关节程序记录 `sampled_path_policy = operator_disabled`。导出仍检查几何与模型绑定、FK、端点报告、连续关节步差和解析奇异性。已启用点云端点证据时保持绑定。完整审核结果和关闭标记使用不同的报告条件。

## 4. 几何、报告与运行程序

1. 几何源保存编辑后的有序法兰位姿、TCP、点级容差、站位与配准来源，供离线报告绑定。
2. IK 报告保存候选、选解、失败原因、时间统计、检查范围及摘要。选择取消时，测试结果不替代先前有效的逐点解。
3. `editor_program.py` 将关节程序和该次证据一起导出。 `program_snapshot.py` 加载并冻结可校验的程序、报告、几何和模型。改变轨迹、工具、模型或配置时，应根据当前设置重新生成或校验。
4. 运行入口使用当前实测关节姿态进行进场检查。 `runtime_entry.py` 评估从当前姿态到所选段首点的进场，校验程序身份以及运行条件。设备、工位、净空和一次运动需在⑧确认。
5. 反馈视图订阅实际机械臂状态，将计划目标与当前反馈画在同一场景。可视化几何与已绑定模型一起审核，运动判断使用实际反馈和对应控制入口。

## 5. 普通 CANFD 与力位混合

普通 CANFD 的插值用五次 C² 关节参考，保留原目标顺序，为速度、加速度和 jerk 做时间参数化后按发送周期采样。直发模式每周期使用一个原始目标，并在发送前检查有限差分动力学约束。10、50 或 200 Hz 决定普通 CANFD 插值的规划时间网格。启用插值时，默认将规划曲线按 200 Hz 高跟随发送，可在 10 或 50 Hz 显式选择实际低跟随发送。关闭插值时，按所选频率直发原始点。规划速度、反馈估算速度和启动检查范围分别记录，见 [CANFD 说明](../d405_handeye/docs/CANFD_STREAM.md)。

⑦力控配置绑定工具和标定证据。⑧按所选模式使用规划式 MoveL，或通过关节力位接口发送 `q_ref(t)`。关节力位透传先检查控制器启动返回，再按绝对单调时钟发送。接触门槛满足后推进参考，并用 `FK(q_ref(t)) @ T_flange_from_TCP` 作为位姿监视参考。控制器处理物理力位闭环。主机接收工具力、力矩和机器人状态，检查时效、接触、偏移和配置的保护范围。工具 Z 方案对当前样本计算：

```text
offset_in_tool = R_ref.T @ (p_actual − p_ref)
compensation_along_tool_z = offset_in_tool[2]
```

模式结束或失败后通过配对接口退出力位透传，并记录退出结果。比较报告时区分控制器返回码、原生反馈保护与应用监视异常。启用运行限制点的路径可包含 Python 监视，线程超过更新期限与控制器 UDP 反馈过期属于不同信号。

## 6. 开发验证

- 改坐标和导入时，覆盖单位、参考云路径变更、角色切换、配准迁移和工具 TCP 改动。相关测试为 `test_registration_alignment.py`、`test_registration_ik.py`。
- 改逆解、点云或交接时，覆盖失败候选、取消、逐点证据、显式关闭标志和出现新几何后的旧授权失效。相关测试为 `test_continuous_ik.py`、`test_point_cloud_collision.py`、`test_optional_path_scan.py`、`test_editor_handoff.py`。
- 改执行时，先运行 `test_runtime_entry.py`、`test_canfd_stream.py`、`test_force_stream.py` 等离线测试和相应 Qt 冒烟测试。离线通过记录代码、模型和运行环境。真实设备的起点、力传感方向、固件行为和现场碰撞空间独立验收。
