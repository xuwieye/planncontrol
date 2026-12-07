> 历史项目记录。当前交付和页面编号见[新版操作手册](../../docs/USER_GUIDE.zh-CN.md)。

# D405 手眼标定工具 —— 实施计划

- 日期：2026-09-21
- 工程根：本机 `/path/to/d405_handeye/`（开发已搬到 Orin 本机）
- 参考工程：`..\..\handeye`（PyQt5 标定工具，eye-to-hand）、`..\..\realmanTest`（RM75 控制 GUI）
- 状态：实施中（① 连接与示教已接线；相机链路 2026-09-21 改为本机直连，见 §3）

---

## 1. 目标（TL;DR)

做一个 PyQt5 桌面工具，完成 **eye-in-hand 手眼标定**（D405 装 RM75 法兰上，ChArUco 板固定在工作台），三个核心能力：

1. **连接机械臂 + 示教**：连接/上电、拖动示教（含灵敏度、六维力复合模式）、回零（七关节→0°）、相机预览找板、记录基准位姿；
2. **随机走 20 个点位采集**：以基准位姿为中心均匀随机采样，每点停稳后抓图（本机 D405）并本地检板；
3. **求解相机与法兰末端关系**：cv2 五种闭式解 + 可选 BA 精化，输出 $X = T_{flange \leftarrow camera\_optical}$，带一致性/精度指标与验证。

架构、线程模型、安全模式镜像 `..\..\handeye`；机器人 SDK 封装复用 `..\..\realmanTest`；相机直插本机 USB，GUI 进程内直接跑 pyrealsense2（2026-09-21 起；原 ssh/scp、子进程两条旧链路已相继移除）。

---

## 2. 已确认决策（与用户对齐）

| 项 | 决定 |
|---|---|
| 标定模式 | eye-in-hand：相机装法兰，板固定工作台（建议距离 25–35cm） |
| 相机链路 | D405 直插本机（Jetson AGX Orin）USB → GUI 进程内直接抓图（pyrealsense2；2026-09-21 起，原 ssh/scp、子进程旧链路已移除） |
| 机械臂地址 | 默认 `192.168.200.1:8080`（界面可改，QSettings 记忆） |
| 标定板 | 已有 mini 6×5 sq16（96×80mm，方格 16mm / marker 12.5mm，DICT_5X5_100，20 内角点） |
| 代码位置 | 子文件夹 `d405_handeye/`（不动 `hw_robot/`、根目录 3 个脚本、两个参考工程） |
| UI | 中文、PyQt5、conda 环境 `work`（`D:\ProgramData\Miniconda3\envs\work\python.exe`） |
| 结果坐标系 | $X = T_{flange \leftarrow camera\_optical}$，米/弧度（OpenCV 光轴系） |

---

## 3. 关键事实（已核实）

- **参考工程 ../handeye**：5 页 Tab + 左侧日志停靠 + 顶部急停条；panel 发 `action_requested(cmd,label,params)`，主窗口 `IMPLEMENTED`/`DANGEROUS` 分发表；Qt-free 逻辑核 + QThread 薄包装；`config.py` 单一手改入口；`calib/solver.py` 有完整解算/指标/BA；`calib/capture.py` 有随机点位采集状态机；`calib/board.py` 有 BoardSpec/BoardDetector。
- **../handeye 实测锁定的约定**：SDK 位姿 = `[x,y,z 米, rx,ry,rz 弧度]`，欧拉序 **XYZ**（$R = R_z R_y R_x$，用历史数据反推验证）；该项**不要凭文档猜**，新工程也必须用合成自测锁定。
- **../realmanTest**：同款 RM75 SDK 封装 `robot/arm_client.py` —— 连接前必须 `socket` 预检（否则 SDK 连接失败会 C 层崩整个进程）；拖动示教 `rm_start_drag_teach` / `rm_start_multi_drag_teach(mode=3, 六维力)` / 灵敏度 0–100；`movej`/`movej_p`；急停族 `_immediate` 绕队列。
- **../handeye/robot/arm_client.py** 有采集必需的扩展：`ensure_zero_tool_frame("flange0")`/`restore_tool_frame`、`wait_until_settled`（速度阈值停稳判定）、`joint_limit_violations`、IK。
- **D405**：SN 262622273607，FW 5.15.1.55；相机直插本机（Jetson AGX Orin，IP <orin-host>）USB。抓图链路：GUI（conda work）进程内直接 `import pyrealsense2` 开流抓图（1280×720 首选，不稳自动回退）；免 sudo。
- **板可检测性**（D405 彩色 1280 宽，fx≈676 估算）：marker 12.5mm 在 30cm ≈ 28px（≥18px 即可靠）。
- **参考阈值**：MIN_SAMPLES=4、WARN<10；运动一致性（中位臂旋转 ≥5° 且角比匹配）；激发条件数 <15 好 / <50 警告；验收 ≤10mm 通过、≤5mm 理想。
- **环境**：conda `work`（Python 3.9）已有 PyQt5 / opencv≥4.7 / numpy / scipy / pyrealsense2；`Robotic_Arm` 需确认（缺则 `pip install Robotic-Arm==1.1.6`）。

---

## 4. 数学约定（eye-in-hand）

恒等式（每个点位）：

$$F_i \cdot X \cdot C_i = Y = const$$

- $F_i = T_{base \leftarrow flange}$：**零工具系下实测**的法兰位姿（注意：必须切零工具系，否则记的不是法兰）；
- $C_i = T_{cam \leftarrow board}$：ChArUco 检出 + PnP；
- $X = T_{flange \leftarrow camera\_optical}$：待求；
- $Y = T_{base \leftarrow board}$：常量（副产物）。

求解：`cv2.calibrateHandEye` —— **F 直传**（gripper2base）、**C 直传**（target2cam），应得 X。该调用约定必须先用合成自测锁定（Phase A），并覆盖"传 inv(F) 的错误组合会被识别"。

指标：逐样本 $M_i = F_i X C_i$ 对均值 $\bar{Y}$ 的偏差（mm, °）；holdout 留出样本同指标复核；验证时预测 $C_i^{pred} = (F_i X)^{-1} \bar{Y}$ 与实测 $C_i$ 对比。

单位：全链路用**米**（PnP / BA），只在界面换 mm/°。

---

## 5. 总体架构（镜像 ../handeye）

- **分层**（Qt-free 逻辑核 + QThread 薄包装）：
  - `robot/`：`ArmClient`（SDK 唯一入口）+ `MotionWorker`（FIFO 队列跑阻塞调用）+ `StatePoller`（100ms 轮询，急停族绕队列）；
  - `camera/`：`LocalD405`（Qt-free，进程内直接抓图）+ `FrameWorker`（QThread 命令包装）；
  - `calib/`：`board.py` / `capture.py` / `dataset.py` / `solver.py` + 对应 `*_worker.py`；
  - `ui/`：panels / widgets / style；`utils/`：transforms / units；`tools/`：自测与硬件探针。
- **全局 UI**：MotionBar 急停条（急停/缓停/暂停/速度倍率）、LogPanel 停靠日志、StatusLed、ScrollPage。
- **安全**：Esc=急停；危险操作（上下电/启停拖动/回零/采集）二次确认；拖动中锁运动指令；连接前 TCP 预检；SDK 日志落 `Log/`。

### 页面设计

| 页 | 内容 |
|---|---|
| ① 连接与示教 | 连接卡片（IP/端口/连接/断开/上电/下电/清报警/信息+报警）、状态（7 关节 + TCP mm/°）、拖动示教（开始/停止/灵敏度/六维力复合[仅 6F]/拖动中锁运动）、回零（七关节→0°，限速+二次确认）、相机预览卡片（检测连接/抓一帧/自动预览 ~3s/检板叠加/内参）、基准卡片（记录基准位姿） |
| ② 采集 | 设置区（目标数/范围/去重/帧数/重试/停稳/速度）、开始/暂停/继续/中止、进度、样本表、最新叠加图、**手动单点采集**（不动、可不给电） |
| ③ 求解 | 会话选择、方法勾选（5 法）+ BA/Huber、开始/取消、主结果（4×4 + mm/° + 四元数）、方法对比表、诊断区（运动一致性/激发条件数/bootstrap）、逐样本误差表、保存 `result.json`、导出 YAML、验证分区（走 5 个新点位） |
| ④ 拼接采图 | 标定结果选择（③页带 `result.json` 的会话 + X 摘要）、手动采集（就地抓彩色+深度 → **RGB 光轴系**点云 + 法兰位姿）、采集参数（深度范围/像素步长/体素/连抓帧数/零工具系）、拼接按钮（$T_{base\leftarrow cam}=F_i X$）、自写 3D 视图（旋转/缩放/平移；按样本·高度·原色上色）、样本表、彩色预览、导出 PLY |

---

## 6. 实施步骤

### Phase A — 骨架 + 约定锁定（无硬件）

1. 建包结构 + `config.py`（唯一手改入口：`ROBOT_IP/PORT`、`CAMERA_COLOR_W/H/FPS`、`CAMERA_FALLBACK_SPECS`、`BOARD_JSON`、`CAPTURE_*`、`DATA_ROOT`、`LOG_DIR`）+ `requirements.txt` + `.gitignore`；
2. 移植 `utils/transforms.py`（XYZ 欧拉 $R=R_z R_y R_x$、位姿↔矩阵、逆）、`utils/units.py`（来自 realmanTest）；
3. 移植 `calib/board.py`（BoardSpec / BoardDetector / `solve_pnp`：undistortPoints + 单位 K PnP、MIN_CORNERS_FOR_PNP=6）；
4. 拷贝板文件 from `..\..\handeye\boards\mini\`（json/png/docx）+ README；
5. 写 `tools/selftest_solver.py`：合成随机 $F_i$、已知 $X$、固定 $Y$ → 反生成 $C_i = (F_i X)^{-1} Y$；断言 `calibrateHandEye(F 直传, C 直传) = X`（<1e-6）；确认错误组合可识别；锁定残差指标定义；
6. 环境验证（`work`）：import PyQt5 / cv2 / numpy / scipy / Robotic_Arm，缺装 `Robotic-Arm==1.1.6`。

**交付判据**：`selftest_solver.py` PASS（这是 Phase E 正确性的地基）。

### Phase B — 机器人层 + 相机层（Qt-free，CLI 冒烟）

1. `robot/arm_client.py`：`realmanTest` 版为基线（`precheck_tcp`、连接、上下电、状态、`movej`/`movej_p`、`pose_offset`、IK/限位、拖动示教+灵敏度、tool frame 管理、急停族 `_immediate`），并入 `..\..\handeye` 的 `ensure_zero_tool_frame`/`restore_tool_frame`、`wait_until_settled`、`joint_limit_violations`；（2026-09-28 补充：`wait_until_settled` 带**量子感知容差** —— 控制器上报位姿是量化的〔姿态 1e-3 rad、位置 1e-6 m〕，固定角阈值比一个上报台阶还小会冤杀停着的臂；容差 = max(物理阈值, k×台阶/dt) + 孤立尖峰去抖；回归锚点 `tools/selftest_settle.py`、现场探针 `tools/check_pose_quantum.py`）
2. `robot/motion_worker.py` + `robot/state_poller.py`（FIFO、100ms、`state_ready` 信号）；
3. `camera/local_d405.py`（Qt-free）：**进程内直接抓图** —— probe=import pyrealsense2 + 枚举设备；capture=开流（1280×720 首选 + 分辨率回退）→ 预热 → 连拍 → 落盘 `preview/<stamp>/`（color_XX.jpg + meta.json）；未装 pyrealsense2、出不了帧、写图失败都给可读中文错误；
4. （链路演进备注）抓图先后三版：ssh/scp 远端版（`remote_d405.py`，已删）→ 子进程版（`rs_capture_calib.py` 脚本，已删）→ **进程内版（现行，2026-09-21）**；
5. `camera/frame_worker.py`：QThread 包装（open/capture/close 命令，`opened/captured/failed` 信号）；
6. `tools/probe_robot.py`（连 200.1 打印 info/pose）、`tools/probe_links.py`（本机 import pyrealsense2 + 枚举 D405 + 机械臂 TCP 预检，`--grab` 实拍一帧）。

**交付判据**：两条 CLI 冒烟全绿（不动 UI）。

### Phase C — UI 骨架 + ①连接与示教页

1. `main.py`（error_hook 先装、UTF-8 reconfigure、`--screenshot` 模式）、`ui/style.py`、widgets（Section/ScrollPage、StatusLed、MotionBar、SafetyDialog、ImageView、PoseTable、LogPanel）；
2. `ui/main_window.py`：分发表接线；QSettings 记 IP/端口；
3. `ui/panels/connection_panel.py`：连接卡片、状态显示、拖动示教、回零、相机预览卡片、基准卡片（内容见页面设计表）；
4. 安全：Esc 急停、危险命令二次确认、大关节差移动确认。

**交付判据**：真机：上电 → 拖动示教 → 灵敏度调节 → 拖到位对板 → 预览里板被检出 → 记录基准，全程 UI 不卡。

### Phase D — ②采集页（随机 20 点位）—— ✅ 已实施（2026-09-21）

1. `calib/dataset.py`（SessionWriter：`meta.json` 板哈希/机器人信息/工具系/内参/settings；`samples/pose_XXX/{pose.json, color_00..02.jpg, overlay.jpg}`；先图后 pose.json、原子写）；
2. `calib/capture.py`：`CaptureSettings` 默认见下表；`generate_poses` 均匀随机 + 可达性校验；`CaptureRunner` 单点流程：**零工具系 → IK+限位预检 → movej_p → 停稳 → 远端抓 3 帧 → 本地 ChArUco 检测选最佳帧 PnP → 保存 → 换点重试/跳过**，收尾恢复工具系；pause/resume/abort 事件；emit 事件流（log/state/progress/sample/finished）；
3. `calib/capture_worker.py` + `ui/panels/capture_panel.py`（设置、控制、进度、样本表、叠加图、手动单点采集）；
4. `tools/selftest_capture.py`：假机器人+假相机干跑（去重/重试/跳过/存盘顺序/中止）+ 配置重复扫描。

**采集默认参数**（初始值，界面可调，实机微调）：

| 参数 | 默认 |
|---|---|
| 目标样本数 | 20 |
| 位置随机范围（相对基准） | ±(10, 10, 70) mm（横向收窄保视野，ΔZ 保留大行程） |
| 姿态随机范围 | ±(2, 5, 5)° |
| 去重阈值 | 10 mm 且 2°（两者都近才算重复；**必须小于随机范围**） |
| 每点位帧数 | 3 |
| 单点重试 / 连跳中止 | 5 / 3 |
| 停稳判定 | 静止 800ms，速度 <5 mm/s、<1°/s，超时 20s（容差含量子地板：角 ≈3°/s@50ms） |
| 走位速度 | 15%（运行时倍率覆盖） |
| 最少角点数 | 8（板共 20） |

**交付判据**：干跑全绿；实机先跑 5 个样本核对（叠加图/位姿表/日志），再跑满 20。

### Phase E — ③求解页 —— ✅ 已实施（2026-09-21）

> 说明：约定自检（本阶段的前置）落在 `tools/selftest_solver.py`，已绿；
> 验证分区（走 5 个新点位）仍属 Phase F，尚未接线。

1. `calib/solver.py` 适配：`load_session`；`detect_observations`（重新检出 + PnP）；`calibrate_closed_form` 五法（F/C 直传，约定由 Phase A 锁定）；`refine_two_stage`（scipy least_squares，X 与 Y 同优化，Huber）；指标 = $M_i$ 对 $\bar{Y}$ 的（mm, °）+ holdout + 运动一致性 + 激发条件数 + bootstrap；主结果 = BA（可用时）否则 daniilidis；门限 MIN_SAMPLES=4 / WARN<10；
2. `calib/solve_worker.py` + `ui/panels/solve_panel.py`（内容见页面设计表）。

**交付判据**：20 样本解出 X：PnP rms ≤1px、五法互差 ≲3mm、残差中位 ≤10mm（目标 ≤5mm）。

### Phase F — 验证与收尾

1. 求解页"验证"分区：随机走 **5 个新点位**（无关采样本集）→ $C^{pred}$ vs 实测（mm/°），判据 ≤10mm / ≤1.5°；
2. README（流程/打印/验收/硬件事实）+ 收尾。

**交付判据**：验证通过 + 结果文件可交付。

### Phase G — ④拼接采图 —— ✅ 已实施（2026-09-23）

> **为什么要有这一页**：③页解出的 $X$ 是**彩色光轴系**下的关系（PnP 用彩色图），所以本页的点云
> 必须先在**同一个 RGB 光轴系**下生成（深度点先经 `extrinsics.depth_to_color`），再乘 $X$ 进法兰系、
> 乘 $F_i$ 进基座系 —— 一页走通「拍 → 拼」，靠 3D 视图直接看重合对不对。

1. **点云内核** `calib/cloud.py`（Qt-free）：`result.json` → $X$（刚体校验）；深度 → 点（depth 内参 + 尺度）
   → **depth→color 外参** → RGB 光轴系；取色（SDK `rs2_project_point_to_pixel`，认得
   `inverse_brown_conrady`；退化同像素 + WARN）；体素抽稀；npz / binary PLY 读写；
   `spot_check_sdk`（拿 SDK 单点函数抽查反投影+外参链，>0.5mm 当场 WARN）；`overlap_spread`（KDTree 抽查贴合度）。
2. **执行体** `calib/stitch.py`：`ScanWriter`（`stitch_data/scan_<时间戳>/`，**先图后 `scan.json`**、
   原子写、会话 meta 记相机几何/设置/用的哪份标定）+ `StitchRunner`（`capture_once`：静止检查 →
   抓彩色 + 3 帧深度取中位 → 建云 → 存盘；`stitch_all`：$T_{base\leftarrow cam}=F_i X$ → 可选体素
   → 合并 → `stitched/{merged.npz, meta.json}`）；采集前切零工具系、读完位姿立刻恢复。
3. **线程与界面**：`calib/stitch_worker.py`；`ui/panels/stitch_panel.py` + `ui/widgets/cloud_view.py` +
   `utils/cloud_render.py`（自写软件渲染核，Qt-free）；主窗口命令 `stitch.capture / stitch.stitch /
   stitch.export_ply / stitch.new_session / stitch.read_session / stitch.refresh_sessions`，
   并与①自动预览、②采集/手动单点**互斥相机**；
   ④页还带**手拖示教**开关（`arm.drag_start/drag_stop`）与「采集时自动暂停拖动、采完恢复」，
   以及「最近一帧彩色」的常驻开流实时预览（间隔可调，默认 300ms）。
3b. **子集拼接（只拼/只看某几个样本）**：样本表首列「参与」复选框（`PoseTable.checkable_first`）
   ＋全选/全不选/反选＋「参与 k/N」计数 → `stitch.stitch` 带 `indices=[样本序号]` →
   `StitchRunner.load_samples(indices)` 只读勾上的、`stitch_all(..., save=)` 把它拼到基座系。
   **勾满才落盘**（`stitched/merged.*`，meta 记样本清单）；只勾一部分 = **子集试拼**，
   只在内存里算/显示（避免子集结果盖掉整批），导出 PLY 另起名 `merged_subset_001-003.ply`。
   拼不了的样本（无位姿/缺点云）行还在但**勾不上**（`set_row_checkable`），一眼看出它为什么没进结果。
   磁盘上的旧会话也能用：`stitch.search_sessions` + `stitch.read_session` 只读 `scan.json` 读进表格；
   之后再采集会**接着写进该会话**（`ScanWriter(resume=True)`：编号续排、不冲掉旧 meta）。
3c. **裁剪盒（ROI，只影响显示）**：`calib/cloud.box_mask / box_bounds_from_points` + `CloudView` 的
   编辑模式（`_hit_box` 拾取 6 个面、`_update_box_drag` 轴拖动、`_draw_box` 线框）+ ④页「裁剪盒」一行控件
   （编辑 / 用点云填充 / 清除 + 6 个 mm 数字框，双向同步）。拖面 = 只动该面；拖盒心 = 整盒平移；
   空白处拖仍是转视角。**不改任何点云/落盘文件、不自动持久化**（要留档就显式「保存 ROI」，见 3d），
   且与「参与」勾选完全解耦（换勾选重拼后盒逐位不变）；彩色光轴系视图不套用。
3d. **ROI 存档（跟会话走）**：`calib/stitch.roi_path/save_roi/load_roi`（`<会话>/roi.json`，
   原子写，同时存 `*_m` 权威值与 `*_mm` 可读值 + `frame/units/created/session/note`；
   坏文件/缺字段/NaN 一律 `StitchError`）。④页 `ROI 存档` 行 = `stitch.roi_save / stitch.roi_load`，
   经主窗口分发（有落盘副作用，要进日志）；「清除」只取消过滤、不删存档。
   **只手动载入**（开机与读取会话都不自动套用，但读取会话时会提示这个会话有存档可载）。
3e. **配准拼接（ICP + 位姿图，算法嫡系 `merge.py`）**：按钮行 = 「直接拼接 | **配准拼接**」。
   内核 `calib/register.py`（Qt-free，**open3d 延迟导入**，`OPEN3D_HINT` 缺件提示）：
   `require_open3d / RegisterSettings.from_params / crop_to_roi / prepare_pcd / register_pair /
   build_edges / relative_pose / pose_delta / register`。
   流程：盒子**掩码在基座系算**（点云是基座系的），但**喂给 ICP 的点转到彩色光轴系**，
   初值 `init = inv(pose_j) @ pose_i`（即 merge.py 的 odom 初值），多尺度 point-to-plane
   （`STITCH_REG_SCALES_M=(0.02,0.008,0.003)`、体素 4mm、法向 8mm/30NN、`ACCEPT_SCALE_IDX=1`），
   每边记 `fit_mm/rmse_mm`（< `MIN_FITNESS` 的边丢弃）；边进 `o3d.pipelines.registration.PoseGraph`
   （**只连至少有一条边的样本** —— 图不连通时 `global_optimization` 会静默返回原值），
   返回每样本 `pose_old/pose_new/pose_corr/fix_mm/fix_deg/touched` + 边清单 + `isolated/unusable` + 中位修正量。
   `StitchRunner.stitch_registered(handeye, *, indices, roi_mm, settings, on_progress, on_pair)`：
   只拼**勾上**的样本，盒内点数 < `STITCH_REG_MIN_POINTS` 的判 **unusable**（排除 + WARN，不中断）；
   进度 70% 配准 / 30% 拼合；内核**永不写 `stitched/`**（纯内存，任何调用者都没有写盘副作用）。
   界面层 `MainWindow._on_stitch_registered` 在每次跑完后自动存档**按样本着色 · 只留裁剪盒
   （ROI）内**的对比 PLY：`stitched/registered_<算法键>[_lingbot]_<YYYYmmdd_HHMMSS>.ply`
   （算法键 ∈ baseline/limited/feature/coloricp；同一算法重跑也不覆盖，方便多算法 / 多趟并排比较；
   `_auto_save_registered_ply` —— ROI 取 summary 的 `registration.roi_m`，盒外点不写入）。
   `stitch.export_ply` 按结果来源命名：配准 → `registered.ply`（相机原色）。
   主窗口 `_do_stitch_registered` 6 道守卫（忙/采集/无 X/**无裁剪盒**/无会话/<2 样本）
3f. **真机首跑（2026-09-24）：“配准前后看不出区别”→ 查清机制（结论与最初猜想不同）**：拿旧会话
   `scan_20260923_165855`（8 样本，马桶+地面场景）＋它自己的 `roi.json`（670×460×425mm）跑：
   13 条边 fit 0.57~0.99，但**逐边修正 0.7~80mm / 0.3~15°、中位 195mm/18°**。用
   `tools/check_registration.py` 量化后：
   * **盒内几何约束是够的**：6×6 法方程 λmin/λmax = 0.30~0.45，法线各向 40/37/23%
     → **不是**最初猜的“大平面退化”（那条说法已作废）；
   * **机械臂+手眼本来就把点对到了噪声尺度**：点-面贴合中位 2.99~11.00mm，
     ICP 之后 2.95~8.19mm（中位 4.31 → 4.18mm，**基本没变**）；
   * → 所以 ICP 找到的是**另一个同样贴合、但位姿差几十 mm 的极小值**（光滑/回转体上
     point-to-plane 的解不唯一）；既换不来更小的贴合，也看不出变化（视图每次自动 fit）。
3g. **防御性收尾（2026-09-24，同一轮）**：
   * `calib/register.fit_quality`（点到局部平面中位，配准前后各算一次）+ `report["overlap"]`
     → 界面日志多一行「配对贴合度：机械臂位姿 X.XXmm → 配准后 Y.YYmm（变好/基本没变）」，
     这是“配准有没有用”的**灵敏判据**（比最近邻点距灵敏）；没变好就 WARN；
   * **修正量闸** `STITCH_REG_MAX_FIX_MM/DEG`（默认 15mm / 2°）：单条边想改的量超过它 → 丢弃
     （日志/终端写明**真实原因**：fit 不达标还是超闸，并附 ICP 想改的量与配准前后贴合度；
     `on_pair` 回调把逐对结果同步打印到启动 GUI 的终端）；**一条边都不剩时不报错**，全部沿用机械臂位姿（= 直接拼接）+ WARN 说明；
   * 自检阈值 `STITCH_REG_WARN_FIX_MM/DEG`（20mm / 2°）：中位修正超了就 WARN“按可能滑了处理”；
   * 新工具 `tools/check_registration.py`（只读点云）：几何约束谱 + 逐边贴合度前后对比 + 结论；
     `.vscode/tasks.json` 里放了一键任务（两个自检 + 配准诊断快/慢两条）。
   同轮还加了参考实现桥接：`tools/export_merge_input.py`（④页会话 → `captures2/`：彩色取第 1 帧、
   深度取 3 帧逐像素中位、内参用**深度**内参）+ `merge.py` 的**可选** CLI 覆盖
   （`--dir/--voxel/--scales/--min-depth/--max-depth/--fitness/…`，不传 = 原行为；否则它的
   MAX_DEPTH=0.5 会把 0.8~1.1m 的场面裁光）。实测 merge.py 能跑通，但它相邻边是**单位阵初值**
   （为转台小基线设计）：给出 T_7→0 = 46.1°/290.3mm，而机械臂链是 20.5°/185.1mm —— 假设不适用，
   不是它算错；我们的移植版用机械臂位姿当初值正是为此。
4. **自检**：`tools/selftest_stitch.py` **120 项** —— 解析合成场景（平面可解析算）+ **非平凡** depth→color
   外参（5°/20mm）+ “漏外参必须明显变差” 的负例断言 + 端到端 3 点位拼接 + npz/PLY 往返 +
   坏样本跳过 + **会话扫描/样本清单（ok|warn|fail）** + **子集试拼（不落盘/不覆盖整批）** +
   **resume 写入器（旧 meta 不丢）** + **裁剪盒掩膜（含 40 万点耗时）** + **ROI 存档往返** +
   **ICP/位姿图配准**（结构化合成场景 `tools/registration_fixture.py`，相对位姿误差 3.99mm → 0.04mm；
   盒子外点被真裁掉（按 `cloud.box_mask` 点数复核）；盒内点数不足 → unusable；孤立样本保持原样；
   **贴合度配准前后对比**；**修正量闸拉紧 → 全部边被丢 + 退回机械臂位姿，不报错**）；
   另有 `tools/selftest_gui_stitch.py`（offscreen + 假硬件，**53 项**）盖④页的界面逻辑：
   勾选子集/裁剪盒拖动（只动该面、拖心平移）/换勾选盒逐位不变/ROI 存→清→取往返/
   配准按钮名与守卫/配准跑通并显示/日志诊断（含配对贴合度）/内核不落盘/
   自动存档对比 PLY（文件名带算法 + 时间戳、按样本着色）/`registered.ply` 导出。
   **向用户报告时必须诚实的两点**：
   （i）「裁剪盒” 不是质量提升的必要条件：合成场景里 per-view 噪声是刚性的，不裁也不变差；
   裁切的实际收益是**速度与被桌面/背景带偏的风险**，不是调通了精度；
   （ii）配准的**真值校验只能上真机**：合成场景只证明了数学链路，手眼残差要靠在真机上看中位修正量。
   回归 `selftest_capture`（47）/`selftest_solver`（42）/`selftest_stream_open`（16）全绿。
5. **2026-09-23 真机修正（对账抓到的）**：`extrinsics.depth_to_color.rotation` 是**列主序**存的
   （librealsense 约定），按行主序读会差**一个转置**（反向 0.363° → 1.4m 处 20mm、5m 处 90mm）。
   真机对账 `tools/check_color_chain.py`（用 SDK 单点函数当仲裁，读盘上样本、不需要相机）实测：
   列主序误差 **0.0001mm**、行主序 **21.3mm**；已采样本 `--rebuild` 离线重算即可，**不用重采**。
   自检同时补三个断言（转置往返 / 按设备约定读回真值 / 旧读法确实不等）：拿旧读法跑会当场 FAIL 7 项。

**交付判据**：多角度采同一场景 → 拼接后重叠区厚度 mm 级；导出 PLY 可被外部工具打开。
合成自测实测：单帧与拼接后平面距离中位 0.12mm / 最大 0.92mm（量化极限 0.05mm 量级）。

**依赖关系**：A → B → C → D → E → F → G 顺序推进；阶段内各文件可并行。

---

## 7. 关键文件清单

工程根 = `c:\Users\Passnro\Desktop\Project\handeye_realsense\d405_handeye\`

**新写**：`main.py`、`config.py`、`requirements.txt`、`README.md`、`.gitignore`、`utils/{transforms,units}.py`、`robot/{arm_client,motion_worker,state_poller}.py`、`camera/{local_d405,frame_worker}.py`、`calib/{board,capture,dataset,solver,capture_worker,solve_worker}.py`、`ui/{style,error_hook,main_window}.py`、`ui/panels/{connection_panel,capture_panel,solve_panel,log_panel}.py`、`ui/widgets/{section,motion_bar,status_led,safety_dialog,pose_table,image_view}.py`、`tools/{selftest_solver,selftest_capture,probe_robot,probe_orin}.py`、`boards/mini/*`（拷贝）、`calib_data/` 与 `Log/`（运行时生成）。

**移植来源**：

| 来源 | 内容 |
|---|---|
| `..\..\handeye\utils\transforms.py` | 位姿↔矩阵（XYZ 欧拉，实测锁定） |
| `..\..\handeye\calib\{board,solver,capture,dataset,capture_worker,solve_worker}.py` | 解算/指标/采集状态机/存盘骨架（改为 eye-in-hand 恒等式） |
| `..\..\handeye\robot\arm_client.py` | `ensure_zero_tool_frame`/`restore_tool_frame`、`wait_until_settled`、IK/限位 |
| `..\..\handeye\ui\`、`main.py` | UI 骨架、异常兜底、截图模式 |
| `..\..\realmanTest\robot\{arm_client,motion_worker,state_poller}.py` | SDK 封装基线（预检/拖动示教/急停） |
| `..\..\realmanTest\ui\panels\{connection_panel,joint_panel,cartesian_panel,drag_teach_panel}.py` | 压缩合并成 `connection_panel` |
| `..\..\realmanTest\ui\widgets\motion_bar.py`、`utils\units.py` | 急停条、单位换算 |
| `..\..\handeye_realsense\rs_grab.py` | 彩色流使用方式参考（现行抓图实现见 `camera/local_d405.py`） |
| `..\..\handeye\boards\mini\mini_6x5_sq16_mk12p5_DICT_5X5_100.{json,png,docx}` | 板文件拷贝 |

---

## 8. 验证计划

| 阶段 | 命令 / 操作 | 判据 |
|---|---|---|
| A | `work` 跑 `tools\selftest_solver.py` | 合成 X 恢复 PASS（含错误组合识别） |
| B | `tools\probe_robot.py` | 显示 RM_75 / 7 dof / 力传感器类型，位姿可读 |
| B | `tools\probe_links.py --grab` | 本机可导入 pyrealsense2 + 枚举到 D405 + 实拍一帧检出板 |
| C | `main.py --screenshot ui_review` | 每页截图无异常 |
| C | 实机演示 | 上电→拖动→回零→预览检出板→记录基准 |
| D | `tools\selftest_capture.py` | 干跑全绿 |
| D | 实机 5→20 样本 | 叠加图正确、位姿互异、日志无异常 |
| E | 20 样本解算 | rms ≤1px、五法互差 ≲3mm、残差中位 ≤10mm |
| F | 5 新点位验证 | ≤10mm / ≤1.5°；整轮重标定两次 X 差 <5mm（可选重复性） |

---

## 9. 范围边界（明确不做）

- 不动 `hw_robot/`、根目录 `pic.py`/`rs_grab.py`/`rs_pic.py`、`..\..\handeye`、`..\..\realmanTest`（只读复制/借鉴）；
- 不做 Gemini/Orbbec eye-to-hand、不做 ROS 集成、**不用深度参与解算**（深度/红外只留档，另存一份对齐到彩色的深度派生品仅供查看，见 Phase D）、不做实时视频流（预览 = 按需单帧 + 可选 3s 自动刷新）、不做 ../handeye 的 A–E 对比实验页；
- 相机只做**本机直连且进程内抓图**（2026-09-21 起）；原 ssh/scp 与子进程后端均已移除。

---

## 10. 风险与注意

- `calibrateHandEye` 参数约定**必须** Phase A 合成自测锁定后再做 Phase E；
- 采集前必须切零工具系（flange0），否则 $F$ 不是法兰位姿；
- SDK 连接前必做 socket 预检（否则连接失败可能 C 层崩进程）；相机不可用（拔掉/被占用）要可读报错并中止；
- 拖动示教需上电；拖动中禁发运动指令；
- 随机范围要保证板在视野内（默认 ±10/10/70mm、±2/5/5°）：靠"检出失败→换点重试"兜底，范围在采集页可调；
- D405 若 1280×720 取帧不稳，可加分辨率回退（参考 D405Test 的 (848,480,30)），**内参一律以 meta.json 实测为准**。
- **D405 传感器几何（2026-09-21 实测）**：深度图原点 = **左红外光心**，左右红外基线 18.015mm（设备自报 Stereo Baseline 18.0，互相印证）；彩色模组与左红外**几乎共光心**（平移 0.017mm、旋转 0.371°）—— 所以深度与彩色之间没有大视差，代码里不要照搬 D435 的 15mm 基线假设。留档的 `depth_aligned_*.png` 只是 `rs.align` 重投影的便利品（整体平移约 5～6px、边缘有重采样空洞），**测量一律用原始 `depth_*.png` + meta 的 `streams.depth` / `extrinsics.depth_to_color`**。
- **D405 没有可开的投影仪（2026-09-21 实测）**：深度传感器 29 个选项里 `emitter_enabled` / `emitter_on_off` / `laser_power` 一个都不支持（D415/D435/D455 一定有），所以不存在「投影仪模式」，IR 图上没有光斑是正常的；不要再为此加配置项（会变成走不到的死代码）。
- **留档流缓存必须按“请求”分开（2026-09-23 修复）**：①页预览（`save_extra=()`）与②页采集共用同一个 `LocalD405`，旧实现只有一个 `_last_ok` 缓存槽——预览成功后它把「彩色-only@1280×720」提到采集候选列表最前（采集的降级档里也有这一项），四路全开永远轮不到，整个会话静默只剩 color+overlay（2026-09-22 的会话就是这样丢了全部深度/红外）。现在：缓存按请求的流组合分开记、**降级结果不插队**（下个点位仍先试开全），没开全会 WARN 点名缺哪路；回归手段 `tools/selftest_stream_open.py`（假 `rs`，不需要硬件）。
- **一场采集里“相机规格必须唯一”（2026-09-29 血案 + 三层修复）**：②页 20 连拍原为每拍“开流→抓→关流”；首拍遇偶发开流失败会按候选链**降到 848×480**，第二个点位又回到 1280×720 —— 而 PnP 检出器当时“只认第一帧内参”，后面 19 个 1280 样本全用 848 内参解算，位姿物理上全错（解算残差 30～104mm、五方法互差上百 mm；好会话基线 0.26°/0.44mm）。修复：① ②页采集改**整场常驻流**（开场开一次、整场复用；掉线只能按原规格重开，收尾/中止必关；`config.CAPTURE_SESSION_*` 控制重试与降级策略；`capture.log` 落盘）；② `PreviewDetector._apply_intrinsics` 改为**按内参指纹变化更新**；③ 求解页 redetect 改传**每样本** `pose.json → camera` 内参；④ `solver.load_sample` 修掉“有存值就优先用存值”的**反转 bug** —— 勾了重新检出必须**无视** `pose.json` 的 `T_cam_board` 重算（此前勾了也白勾，坏会话修不动），`selftest_solver.py` 用例 [8] 已改成“存了错值也必须被无视”锁定。回归：`selftest_stream_open.py`（35 项）+ `selftest_capture.py`（70 项，含掉流/重开/开场失败注入）+ `selftest_board.py` 第 4 项（内参指纹）+ `selftest_solver.py` [8]。**结论：混规格才是灾难；单场规格一致（即便整场降级）仍可标定。** 离线复验：坏会话 100102 重检出后运动一致性 2.5°→**0.44°**、park 中位 30.1mm→**2.37mm**（好会话 park 0.63mm）——坏会话可救回。⚠️ 注意 **tsai 在 0923/100102 两个会话上都报 OpenCV “Not enough informative motions”**（相对转角中位仅 4.7~5.8°、转轴集中），五方法互差的大头是 tsai 自己 —— **下一轮采集请加入更大（≥15~20°）且轴向更分散的旋转**，并优先看 park/horaud/andreff/daniilidis 四项的互差。
- **深度画质旋钮是 Visual Preset（0–5）**：`tools/depth_quality.py` 逐档拍同一场景出 compare.png + summary.json。实测：preset 1/4 有效像素最多（～79%），preset 3 时域最稳（3.2mm）但像素少；**preset 5 在 1280×720@30 下切完后收不到帧**（工具会自动跳过并记进 `failed_presets`）。这些只影响留档/后续 3D 核对，**不影响标定解算**。

---

## 11. 待确认事项（Further Considerations）

1. **验证分区**：A) 按计划含 5 新点位验证（推荐） B) 先只用 holdout 指标，验证后补 C) 不做验证；
2. **结果导出**：A) 通用 YAML（推荐） B) 对齐 walle `config/calibration` 字段格式 C) 两种都出（需先确认对方期望格式）；
3. **本机 USB 后端**：已实施（2026-09-21：开发搬到 Orin 本机，改为直连抓图，ssh/scp 链路移除）。
