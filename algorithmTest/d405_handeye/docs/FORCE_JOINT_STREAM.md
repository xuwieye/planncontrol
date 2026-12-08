# ⑦六轴方案 → ⑧连续关节力位混合透传

本入口复用①现有SDK连接和⑦实物工具标定配置，以官方 `Force_Position_Move` 执行连续七关节参考。它复用原CANFD执行器的原生定时、UDP反馈和停止通道；发送接口是力位混合接口，不是普通 `rm_movej_canfd`，也不表示主机改为直接接线CAN总线。

## 页面操作

1. ①连接机械臂；⑥载入/求解当前刷头TCP的关节轨迹。⑤⑥已经完成的坐标转换和TCP反算保持原结果，⑧不再叠加底盘或373 mm偏置。
2. ⑦选用当前实物工具，完成重量/重心写入回读、官方六维力标定、无接触清零及不同姿态残余力验证，保存对应配置。不同刷头分别建配置；仅打开历史配置不会恢复控制器内部传感器标定。
3. ⑦“六轴控制方案”选择“工具Z力跟踪，其余五轴弹簧”。工具坐标顺序X/Y/Z/Rx/Ry/Rz，对应 `[2,2,4,2,2,2]`。填写目标力、工具Z正负方向和补偿速度。5 N只是待测试候选值，需要用固定测试板核实方向和效果。
4. ⑧展开“真实力位混合擦拭”，选择⑦配置和一个明确的接触段，选择“CANFD时序 · 关节力位混合透传”。用“擦拭执行速度”（1～100%）调参考轨迹的时间规划，再独立选择50 Hz（20 ms）或200 Hz（5 ms）。擦拭速度不改变发送频率或⑦的补偿速度，报告记录实际采用的 `speed_percent`。
5. 使用首点定位功能将刷头放到所选接触段首点附近。启动时核对首点位置和姿态。核对本次参数后，点击专用力控执行按钮。
6. ⑦实测曲线和⑧机械臂姿态窗使用本次UDP真实反馈。结束后查看 `motion_data/force_stream_runs/<时间_ID>/result.json` 和 `force_feedback.jsonl`，包含开启结果、接触状态、实际力、位姿、定时结果和退出错误。

在⑧高级设置可勾选「验收末点工具 XY（3 mm）」。默认关闭这一项。参考发完后按实测力和关节停稳结束，报告记录末点位置验收状态。勾选后，结束条件还要求工具平面内的末点误差在 3 mm 内。

「简化Z恒力」直接设置目标力及允许压力区间。⑧的「工具坐标力与力矩保护」在两种模式中都显示，可分别设置补偿外力绝对值 |Fx|、|Fy|、|Fz|，以及合力矩上限。MoveL 和 CANFD 共用这些值，默认每轴 15 N、合力矩 2 N·m。允许接触压力上限须小于或等于 Z 向力保护上限。高级设置提供位移和姿态上限、建立接触时限，以及 CANFD 末点验收。

以上步骤不自动执行，安装和启动窗口不会连接或运动。未完成⑦真实标定及验证时可以准备方案和检查界面，不能将离线测试当成恒力擦拭验收。

## 两种弹簧方案

“工具Z力跟踪，其余五轴弹簧”使用 `[2,2,4,2,2,2]`，落实工具Z力跟踪、其他五轴弹簧的要求。公开文档没有明确保证弹簧平衡位置会随移动关节参考更新，因此需要在当前固件实测切向跟踪；程序不会只凭参考发送结束就报告到达末点。

“XY运动、Z力跟踪、旋转三轴弹簧（截图）”使用 `[3,3,4,2,2,2]`。若希望XY明确沿参考轨迹移动、旋转方向柔顺，选择这个方案。它与“其他五轴全弹簧”的行为不同。

保留的“原曲面模式”可使用工具Z模式8自适应，或者模式4按参考姿态。模式8会忽略旋转三轴独立模式，不能同时声称旋转三轴独立弹簧已经生效。模式2是官方弹簧，模式3是运动，模式4是力跟踪；当前API没有公开可设置的质量M、阻尼B或刚度K，因此工具Z使用控制器内部力位闭环，不冒称实现了自定义M/B/K导纳算法。

## 规划、发送和反馈

连续关节参考采用既有五次多项式/C2曲线和速度、加速度、加加速度时间参数化，保留原关节目标及顺序。根据50/200 Hz采样出 `q_ref(t)`，预先正解得到 `T_Base_TCP(t)=FK(q_ref(t))·T_Flange_TCP`，仅用于监视力补偿的位姿偏离。此正解计算不恢复已删除的逐样本碰撞审查或计算缓存。

发送前首帧参考衔接真实当前关节。调用 `rm_start_force_position_move` 并检查SDK返回0后，原生线程按绝对单调时钟周期发送 `rm_force_position_move`。先保持首帧，确认目标力在容差内稳定后才推进后续参考，避免尚未建立接触就进行切向擦拭。力补偿会改变实际关节角，因此不使用普通关节透传的“实际关节必须等于参考”作为运行和末点判据。

UDP请求工具坐标补偿外力（`force_coordinate=2`），使用 `six_force_sensor.zero_force`，控制器运动状态应为 `move_through_force_pose`。启动时用同一组实测关节核对控制器 TCP 与刷头正解，需要时验证回读坐标转换。该核对独立于用户设置的轨迹偏移和姿态上限。

原生层监视反馈时效、力、力矩、TCP偏移和倾角。普通运行的接触建立、失去接触、目标力带超时、关节正解复核和末点确认直接处理原生 UDP 帧。发完全部参考后，实测力和关节速度须满足停稳要求。启用末点位置验收时，工具 XY 误差也须在 3 mm 内。日志和 Qt 刷新由独立线程处理。配置运行中限制点时，限制点检查继续依赖 Python 监视线程及其 100 ms 更新检查。报告的 `contact_guard_source` 记录本次采用的路径。

工具 Z 恒力且其余方向随轨迹运动时，运行中的位移限制取实测 TCP 与当前参考点在参考姿态工具 Z 轴上的投影绝对值。接触放行后参考点随发送样本推进。其他力控方案按 TCP 三维距离判断。原生位置、姿态和力越界会保留触发帧、参考样本编号、工具 XY 偏移及带符号的 Z 偏移。

正常结束、取消或异常均使用对应的 `rm_stop_force_position_move` 退出，再停止机械臂；开启失败或响应超时也尝试成对退出，记录每个退出错误。不会混用普通 `rm_stop_force_position`，也不会与普通关节透传交错发送。UDP配置在结束后恢复，不自动重连或续发。

## 单位与官方依据

本程序调用API2 SDK：关节角用°，力用N，力矩用Nm，线速度用m/s，角速度用°/s。不要将JSON协议的整数缩放再套到SDK参数上。原始JSON里的 `joint` 为0.001°、`desired_force` 为0.1 N/Nm、`limit_vel` 按协议整数精度；SDK结构接收物理浮点量。UDP六轴整数读数按0.001 N/Nm还原，与JSON下发缩放不同。

SDK调用链为 `rm_start_force_position_move → rm_force_position_move → rm_stop_force_position_move`。原始JSON对应 `Start_Force_Position_Move → Force_Position_Move → Stop_Force_Position_Move`；JSON开启须 `set_state=true`，SDK开启须返回0。七轴结构、按值传参ABI及本机SDK导出符号经隔离测试核对，不以六轴示例推断七轴数组长度。

官方资料：[JSON运动配置](https://develop.realman-robotics.com/robot/json/motionConfig/)、[UDP配置](https://develop.realman-robotics.com/robot/json/udpConfig/)、[Python力位接口](https://develop.realman-robotics.com/robot/apipython/classes/forcePositionControl/)、[透传参数结构](https://develop.realman-robotics.com/robot/apipython/struct/forcePositionMove/)、[C力位接口与物理单位示例](https://develop.realman-robotics.com/robot/apic/classes/forcePositionControl/)、[自主曲面打磨案例](https://develop.realman-robotics.com/symbiosis/demo/selfServicePolishing/)。软件实现和假SDK/原生UDP测试不代表当前工具已完成真实恒力或完整曲面验收。
