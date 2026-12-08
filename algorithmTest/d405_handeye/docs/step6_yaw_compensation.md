> 历史项目记录。当前交付和页面编号见[新版操作手册](../../docs/USER_GUIDE.zh-CN.md)。

# 实际Base顺时针90°：2026-10-20确认

用户确认：从机械臂上方沿Z向下看，当前Base相对采图Base顺时针90°；原点仍为
ΔX=-625mm、ΔY=+300mm。因此第⑤、⑥页的当前站位是 **[-625,300,-90] mm/mm/deg**。

使用右手系，`T_capture_from_current = [Rz(-90°), (-.625,.300,0)]`。
目标必须取逆：

`T_current_from_flange = inv(T_capture_from_current) @ T_capture_from_flange`

即位置 `x_current=.300-y_capture, y_current=.625+x_capture, z_current=z_capture`。
姿态同样左乘Rz(+90°)。相对此前已经应用[-625,300,0]补偿的目标，只左乘Rz(+90°)，
不要再加一次平移，也不要直接对J1或欧拉RZ加减90°。

配置位置（项目根目录下）：

- `stitch_data/baselink/base_position_compensation.json`：第⑤页，启用并保存上述站位。
- `motion_data/operator_settings.json`：第⑥页同一站位；安装位姿沿用原world原点和900mm高度，
  仅安装RZ改为-90°。此world安装值用于模型核对，不会再次补偿Base下的目标。
- `motion_data/config.json`：CLI也同步站位，清除运动授权及旧批准摘要。

新法兰JSON/CSV在 `stitch_data/baselink/registration/tcp373_base_dx-625_dy300_yaw-90_*/`。
仍为45点、两段17+28；法兰Z朝当前Base负Z；TCP为法兰+Z373mm，已应用一次。
900mm是world→Base高度，**不再加进Base相对位姿**。

已补齐新站位的逆解和完整进退场采样检查：45个接触点保留、46条关节指令（含返回）。
官方Algo与安装角-90°的MoveIt/FCL各检查5846个状态，最小限位余量约3.5°；
最大接触位置数值误差约0.0051mm。这不是实机标定精度、连续碰撞或动力学认证。

第⑥页启动时按当前配置选择程序，不再固定加载yaw=0的旧文件。
修改站位/TCP时，新增位姿表立即从采图原始目标重算，不累计补偿。
点击“按当前配置更新位姿 / 逆解 / 对应程序（不运动）”：

- 对当前已检查配置，验证摘要、接触点和参数匹配后，导出位姿并加载匹配的IK程序。
- 对新的配置，导出新的目标位姿，运行离线IK/SDK检查并报告失败点；生成候选不代表审核通过，
  不复用另一份轨迹的FCL证据，也不自动授权运动。
- 下表在程序匹配时显示实际IK法兰位姿；否则显示补偿目标位姿并明确标“待IK”。
- 当前本地IK/工具包络仅支持已建模的直刷杆20mm、头50mm、TCP+Z373mm、正装+yaw；
  其他TCP仍可几何补偿，但须同步工具模型后完成审核。

新文件（相对motion_data）：

- `air_run_45_yaw_minus90.json`：默认1%、上限5%的新关节程序。
- `air_run_45_yaw_minus90_operator20.json`：沿用用户先前明确选择的1～20%空地调试范围；
  6%以上需单独勾选会话模式。负载/动力学仍未知，未重新声称通过速度安全认证。
- `reviewed_flange_poses.csv`：与新关节解对应的实际法兰位姿及关节角，含返回共46行。
- `capture_targets.json`：采图Base下的固定45点源；新采图/新轨迹需更新源并重新审核，不能假定源已自动切换。

入场J1约135°，最后返回J1约184°，都已采样检查，但现场底盘、支架、相机和线缆未建模。
必须先可视化完整扫掠，核对现场净空和控制器身份。此文件只用于无马桶空地回放，不用于接触刷洗。
旧46条/2370条关节文件及原模型保留，新模型为独立文件，不覆盖正在运行的仿真或GUI。
未连接机械臂、未改控制器工作/工具坐标、安装角、负载、全局倍率，未下发运动。

旧窗口会缓存旧参数。确认运动已停止后，关闭旧窗口并重新启动：

```bash
python d405_handeye/main.py
```

第⑤页可重新生成/预览，或在“位移配置”处载入保存的JSON；更换采图源会按原有设计关闭旧补偿，需重新核对。

## 新站位的独立RViz回放（服务器）

```bash
cd /path/to/operator-home/桌面/zhq/realman_ros2_sim
docker compose exec -e DISPLAY=:1 -e XAUTHORITY=/tmp/gdm-Xauthority sim bash -lc 'source /opt/ros/humble/setup.bash; source /workspace/install/setup.bash; export ROS_DOMAIN_ID=24 ROS_LOCALHOST_ONLY=1; ros2 launch /data/trajectory_runs/yaw_minus90_20261020/view_configured.launch.py play:=true'
```

`play:=false`只显示起始姿态与目标路径。独立localhost域24，无SDK、控制器/运动action节点。
回放速度为显示用20deg/s，并非控制器执行时间预测。绿/蓝为目标点连线，紫色为关节插值产生的实际TCP曲线。
关节点到点的中间TCP不会严格沿目标点连线运动；本版本仅空载，不用于接触刷洗。
