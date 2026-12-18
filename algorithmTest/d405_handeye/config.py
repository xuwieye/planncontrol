# -*- coding: utf-8 -*-
"""全工程「需要人工决定」的参数 —— **唯一手改入口**。

原则（沿用 ``../handeye`` 的约定）：

* 只放「换硬件 / 换板 / 换目录 / 换默认值」这类**人工决定**的值；算法内部常数
  （阈值、迭代次数、滤波窗口…）留在各自模块里。
* **同一个值只允许在这里定义一次**：其他模块一律 ``import config`` 读。
* 只依赖标准库、不 import 本工程任何包 —— 它会被 ``robot/``、``camera/``、
  ``calib/``、``ui/`` 各层导入，一旦形成循环导入，无界面脚本就跑不起来。
* 路径一律用 ``__file__`` 推出**绝对路径**（程序可能从任意工作目录启动）。

谁说了算：

* ``config.py`` = **定义点**（出厂默认）。
* ``QSettings("d405_handeye", "d405_handeye")`` = **运行时记忆**：记下机械臂
  IP/端口、页面参数和导航控制台地址，启动时用记下的值覆盖这里的默认（想恢复默认就清注册表
  ``HKCU\\Software\\d405_handeye``）。
"""

import os
from pathlib import Path

# ============================================================ 路径
#: 工程根目录
ROOT_DIR = Path(__file__).resolve().parent

#: CleanBot 控制台默认监听地址，导航仍由独立运行的原服务处理。
CHASSIS_CONSOLE_URL = "http://127.0.0.1:8765/"

#: 标定板库（板图 PNG / 参数 JSON / 打印用 Word；从 ``../handeye/boards/`` 拷入）
BOARDS_DIR = ROOT_DIR / "boards"

#: 采集会话根目录（``session_YYYYmmdd_HHMMSS`` 建在这下面）
DATA_ROOT = ROOT_DIR / "calib_data"

#: 日志目录（SDK 日志、导出的文本）
LOG_DIR = ROOT_DIR / "Log"

# ============================================================ 标定板
#: 当前正在用的板（板参数以这份 json 为**唯一来源**，随打印件一起走）：
#: mini 6×5，方格 16mm / marker 12.5mm / DICT_5X5_100，板 96×80mm，内角点 20 个。
#: D405 建议基准距离 25–35cm（marker 在 30cm 处约 28px）。
#: ⚠ 实测打印尺寸和 json 对不上时（打印机缩放），改的是 **json 里的
#: ``square_mm`` / ``marker_mm``**（marker 按同一比例），不是在这里换文件。
BOARD_JSON = BOARDS_DIR / "mini" / "mini_6x5_sq16_mk12p5_DICT_5X5_100.json"

# ============================================================ 机械臂
#: RM75 控制器出厂默认连接参数（``../realmanTest`` 用的直连地址；界面里改过会被记住）
ROBOT_IP = "192.168.200.1"
ROBOT_PORT = 8080

# ============================================================ 末端相机（本机 USB）
GEMINI_BACKEND = "gemini336l"
CAMERA_BACKEND = os.environ.get("CLEANBOT_WRIST_CAMERA", GEMINI_BACKEND).strip().lower()
if CAMERA_BACKEND not in (GEMINI_BACKEND, "d405"):
    raise ValueError("CLEANBOT_WRIST_CAMERA 必须是 gemini336l 或 d405")
CAMERA_NAME = "Gemini 336L" if CAMERA_BACKEND == GEMINI_BACKEND else "D405"
GEMINI_SERIAL = os.environ.get("CLEANBOT_GEMINI_SERIAL", "").strip()

# D405 兼容模式的流规格。
#: 抓图链路（2026-09-21 起）：D405 直插本机 USB，GUI 与相机**同进程** —— 直接
#: ``import pyrealsense2`` 开流抓图（不起子进程、不走 ssh/scp）。
#: 前置条件：GUI 所用环境（conda ``work``）已装 pyrealsense2（见 requirements.txt）。

#: 彩色流**首选**规格（bgr8 @30fps；与 rs_grab.py 一致）。
#: D405 高分辨率偶发 "Frame didn't arrive"，首选出不了帧时按 CAMERA_FALLBACK_SPECS
#: 依次回退；内参一律以 meta.json 的实测值为准。
CAMERA_COLOR_W = 1280
CAMERA_COLOR_H = 720
CAMERA_FPS = 30

#: 回退规格（首选不稳时依次尝试；(宽, 高, fps)）
CAMERA_FALLBACK_SPECS = ((848, 480, 30), (640, 480, 30), (424, 240, 30))

#: 另存一份**对齐到彩色**的深度（``depth_aligned_XX.png``）：把深度重投影到彩色
#: 像素网格，之后 ``depth[y, x]`` 直接就是彩色像素 (x, y) 的深度，不用再算外参。
#: **原始 ``depth_XX.png`` 永远同时保留**：对齐版是重采样的（边缘前景膨胀、
#: 空洞变多、视场被裁成彩色的），适合看图/粗查，不适合计量。
CAMERA_ALIGN_DEPTH = True

#: 采集样本时除彩色外还要留档的流（名字由 ``camera/local_d405.py`` 认）。
#: 用途是事后排查：板在深度里长什么样、红外里图案对不对 —— **不参与检出与解算**。
#: 同时开会占 USB 带宽，开不出来会自动降级（去红外 → 去深度 → 只要彩色），
#: 彩色永远保住。嫌文件大/写盘慢就改成 ``()``（回到只存彩色）。
#: ①页「抓一帧」与自动预览**不**存这些（每 1.5 秒一张，不值得写 4 个文件）。
CAMERA_SAVE_STREAMS = ("depth", "ir_left", "ir_right")

#: ②页采集的"整场常驻流"（2026-09-29 起）：开场开一次、整场复用同一条管线，
#: 不再每个点位"开→抓→关"。解决的是：每拍开流偶发失败会按候选降级，一场里
#: 混进 848×480/1280×720 两种分辨率后（首帧内参被沿用），整批 PnP 全算歪。
#: 关掉它（False）就回到旧行为（每拍开关流）—— 只作应急退路。
CAPTURE_SESSION_HOLD_STREAM = True
#: 开场开流失败的重试次数与间隔（秒）
CAPTURE_SESSION_OPEN_RETRY = 3
CAPTURE_SESSION_RETRY_S = 0.5
#: 开场重试后仍只能降级（首选 1280×720 开不出来）时：
#: "warn" = 整场统一下调并继续（所有样本规格一致，仍可标定，精度略降）；
#: "abort" = 直接放弃本次采集（宁可不采，也不错规格混跑）。
#: 注意：**无论哪种，一场内规格不会变**（掉线重开也只回原规格那一档）。
CAPTURE_SESSION_ON_DEGRADE = "warn"
#: 常驻流掉线后按原规格重开的次数（间隔同 CAPTURE_SESSION_RETRY_S）
CAPTURE_SESSION_REOPEN_RETRY = 1

#: 相机预览/临时抓图的目录（每次抓图建一个时间戳子目录；可随时清空）
PREVIEW_DIR = ROOT_DIR / "preview"

#: ④页「最近一帧彩色」实时预览：**常驻开流**、按间隔取最新一帧，**不写盘**。
#: 为什么不能沿用「每次抓一张」的老路：那条路每张都要开流 + 预热 + 关流（约 1 秒）——
#: 想 300ms 一张只能常驻开流。实测本机 D405 彩色 1280×720@30 给帧 33ms/帧（上限 30fps），
#: 所以间隔设多少都跟得上。代价：开着的时候**占用相机**（②页采集 / ①页抓图会先暂停它）。
CAMERA_LIVE_INTERVAL_MS = 300

#: 实时预览单帧等待超时（毫秒）：超时=没帧，记一次失败（连续失败会自动关流并关闭预览）
CAMERA_LIVE_TIMEOUT_MS = 1000

#: 回零（七关节 → 0°）的速度上限百分比：即使急停条倍率拉到 100%，回零也按它算
#: —— 关节空间大步长运动，快了很吓人
HOME_SPEED_CAP = 20

# ============================================================ 采集默认
#: 采集页控件的初值 = ``calib/capture.py: CaptureSettings`` 的字段默认值（同一份）、
#: 也是界面上的出厂值（2026-09-21 与实机讨论后定档：**板必须留在视野里**）
CAPTURE_TARGET = 20                       # 目标成功样本数
#: 位置随机范围（相对基准位姿，±mm）：横向 ±10mm 就够 —— 开大了只会换来一堆
#: 「没检出」（虽然会换点重抽，但白跑时间）；ΔZ 保留 ±70mm，深度方向在
#: eye-in-hand 里最出信息量
CAPTURE_RANGE_MM = (10.0, 10.0, 70.0)
#: 姿态随机范围（±°）：同样收窄（RX ±2°、RY/RZ ±5°），别把板转出视野
CAPTURE_RANGE_DEG = (2.0, 5.0, 5.0)
#: 去重阈值：位置近于它「且」姿态近于下一条才算重复。
#: ⚠ 它必须**明显小于**上面的随机范围，否则抽点会一直判重、抽不出点
CAPTURE_MIN_DISTANCE_MM = 10.0
CAPTURE_MIN_ANGLE_DEG = 2.0
CAPTURE_FRAMES_PER_POSE = 3               # 每个点位连抓几帧（一次抓图内连拍完成）
CAPTURE_RETRY_LIMIT = 5                   # 单点重试上限（检出失败换点重抽）
CAPTURE_SKIP_LIMIT = 3                    # 总跳过上限（超过中止）
# 停稳判定。阈值是**速度**不是位移/角度：1°/s × 50ms 轮询 ⇒ 每拍只允许 0.05°。
# ⚠ 控制器上报位姿带量化台阶（姿态 0.001 rad≈0.0573°、位置 1μm；2026-09-28 实测），
# 固定姿态阈值折算到每拍比一个台阶还小 ⇒ 停着的臂也会被误判「在动」。所以
# arm_client.wait_until_settled 里有「量子感知容差」（自动放宽到覆盖数个上报
# 台阶）与去抖预算；这里填的是**物理意图**，真机以上面的地板为准。
CAPTURE_SETTLE_MS = 800                   # 停稳判定：静止时长（连续低速度窗口）
CAPTURE_SETTLE_SPEED_MM_S = 5.0           # 停稳判定：线速度阈值（位置有 250 台阶余量）
CAPTURE_SETTLE_ANGLE_DEG_S = 1.0          # 停稳判定：角速度阈值（会被量子地板抬到 ~3°/s）
CAPTURE_SETTLE_TIMEOUT_S = 20.0           # 等停稳的超时
CAPTURE_AUTO_ZERO_TOOL = True             # 采集前自动切零工具系（结束后恢复）
CAPTURE_USE_CURRENT_AS_BASE = True        # 以「开始采集那一刻」的位姿作随机基准
#: 一次采样至少要检出多少个内角点。当前板 6×5 ⇒ 内角点共 **20** 个，取 8（≈40%）
CAPTURE_MIN_CORNERS = 8

# ============================================================ 拼接采图默认（④ 页）
#: 拼接采图的会话根目录（``stitch_data/scan_YYYYmmdd_HHMMSS``）。
#: 与标定会话（``calib_data/``）分开：这里存的是「彩色图 + 深度图 + 点云 + 法兰位姿」，
#: **不参与手眼解算**，用途是把多视角点云按位姿拼到一个坐标系下看。
STITCH_ROOT = ROOT_DIR / "stitch_data"

#: 深度有效区间（米）：区间外的点直接丢（太近多半是噪点、太远信噪比差）
STITCH_DEPTH_RANGE_M = (0.15, 1.50)

#: 像素步长：隔几个像素取一个点。1280×720 步长 2 ≈ 23 万点/帧（npz ≈3.5MB/帧）；
#: 调大更轻更稀，调小更密更慢
STITCH_PIXEL_STRIDE = 2

#: 拼接时的体素下采样（米）：0 = 关闭。3mm 通常既轻又看不出损失
STITCH_VOXEL_M = 0.003

#: 每个点位连抓几帧（同一次停顿内）：深度取中位降噪，相机不动，不需要配准
STITCH_CAPTURE_FRAMES = 3

#: 采集前自动切零工具系：拼接用的位姿必须是**法兰**位姿（与手眼标定 X 同一参考）
STITCH_AUTO_ZERO_TOOL = True

#: 采集前的静止检查（只提醒不阻塞）：机械臂还在动就拍，点云会拖影
STITCH_SETTLE_CHECK = True
STITCH_SETTLE_MS = 300
STITCH_SETTLE_SPEED_MM_S = 5.0
STITCH_SETTLE_ANGLE_DEG_S = 1.0
STITCH_SETTLE_TIMEOUT_S = 3.0

#: 拼接后做一次「重叠贴合度」抽查（各样本到其它样本的最近邻距离中位，mm）——
#: 只报数不判定：它的下界是采样间距（点稀时天生就大），错位才会明显变大
STITCH_OVERLAP_PROBE = True

#: 3D 视图一次渲染的点数上限（只影响画面流畅度，不改数据）
STITCH_VIEW_MAX_POINTS = 400_000

# ============================================================ 基准点云配准与轨迹转换（⑤ 页）
# ⑤页把④页的基座系 D405 拼接云，与数采设备输出的基准点云做跨传感器配准。
# 配准结果固定定义为 ``T_base_from_reference``：左乘基准点即可进入机器人基座系。
REFERENCE_ROOT = STITCH_ROOT / "baselink"
# The operator's 1361-point editor path was drawn on this PLY, whose coordinates
# differ from toilet1.xyz. Keep this pair and its registration outputs together.
REFERENCE_EDITOR_ROOT = STITCH_ROOT / "trajectortEditor"
REFERENCE_CLOUD = REFERENCE_ROOT / "toilet1_45front_mv_visual.ply"
REFERENCE_TRAJECTORY = REFERENCE_EDITOR_ROOT / "trajectory.poly"
REFERENCE_OUTPUT_ROOT = REFERENCE_EDITOR_ROOT / "registration"
# 手动粗对齐配置。方向固定为 D405/base → 数采/reference：
# p_reference = T_reference_from_base @ p_base。configured=false 的模板不会参与配准。
REFERENCE_MANUAL_ALIGNMENT = REFERENCE_EDITOR_ROOT / "manual_alignment.json"
# ⑤页独立保存工具头与采图后底盘/Base 的位移配置，便于下次启动及迁移。
REFERENCE_TOOL_TCP = REFERENCE_ROOT / "tool_tcp.json"
REFERENCE_BASE_POSITION = REFERENCE_ROOT / "base_position_compensation.json"

# 全局 FPFH + RANSAC 的体素与特征半径。数采云约 1mm、D405 云约几 mm，10mm 体素用于
# 跨传感器粗配准；之后再用 30/15/7mm 的 point-to-plane ICP 逐级收细。
REFERENCE_REG_VOXEL_M = 0.008
REFERENCE_REG_NORMAL_RADIUS_M = 0.020
REFERENCE_REG_FEATURE_RADIUS_M = 0.040
REFERENCE_REG_GLOBAL_DISTANCE_M = 0.025
# 每级精配准的对应距离、体素和法向半径独立于 FPFH。
REFERENCE_REG_ICP_SCALES_M = (0.015, 0.007, 0.004)
REFERENCE_REG_ICP_VOXELS_M = (0.004, 0.002, 0.0015)
REFERENCE_REG_ICP_NORMAL_RADII_M = (0.012, 0.007, 0.005)
REFERENCE_REG_MAX_ITER = 80
REFERENCE_REG_RANSAC_ITER = 100_000
REFERENCE_REG_RANSAC_CONFIDENCE = 0.999
REFERENCE_REG_MIN_POINTS = 300

# 从 .poly 的位置点生成法兰姿态：默认保留原始折线点，不插值；默认把最终法兰 Z 轴
# 固定为机器人 Base -Z，消除点云 PCA 法向正负号导致的段间翻转。surface_normal 可在
# ⑤页手动选择，用于后续确实需要沿曲面法向的工况。当前刷头实测沿法兰 +Z 伸出
# 373mm；⑤页可修改并保存独立 JSON。这里只计算几何关系，可达性仍需后续检查。
REFERENCE_TRAJECTORY_RESAMPLE_M = 0.0
REFERENCE_TRAJECTORY_NORMAL_K = 30
REFERENCE_TRAJECTORY_STANDOFF_M = 0.0
REFERENCE_TRAJECTORY_ORIENTATION_MODE = "base_negative_z"
REFERENCE_TRAJECTORY_TCP_POSE = (0.0, 0.0, 0.373, 0.0, 0.0, 0.0)

# ============================================================ LingBot-Depth 深度优化（④ 页「LingBot 优化云」）
# ④页勾选「LingBot 优化云」后：显示/拼接改用 LingBot-Depth 精修后的深度点云。
# 推理在 **GUI 进程内**跑（懒加载，首次 ~15s；单帧 ~1.4s，见 lingbot-depth/）。
# 前置条件：GUI 所用环境已装 torch + mdm（可编辑安装工作区 lingbot-depth/：
# `pip install -e lingbot-depth --no-deps`，--no-deps 必须加，否则它把 torch 降到 2.6.0）；
# 缺依赖时勾选会自动回弹并在日志里给出安装指引（不会崩）。
#: HF 模型 id 或本地 checkpoint（与 lingbot-depth 的推理脚本同一份权重，缓存在 ~/.cache/huggingface）
LINGBOT_MODEL = "robbyant/lingbot-depth-pretrain-vitl-14-v0.5"
#: 权重下载/查询用的 HF 端点（本机 huggingface.co 不可达，默认走镜像）；
#: 留空 = 不设置，用环境变量 HF_ENDPOINT 或官方站点
LINGBOT_HF_ENDPOINT = "https://hf-mirror.com"
#: ViT token 预算 1..9：越低越快，精度略降。CUDA 默认用 9
LINGBOT_RESOLUTION_LEVEL = 9
#: Jetson CPU 推理默认预算。大幅减少单帧计算量；可按现场精度需求提高到 1..9
LINGBOT_JETSON_CPU_RESOLUTION_LEVEL = 3
#: 推理设备：默认恢复 CUDA；可在④页手动切换 auto / cpu / cuda
LINGBOT_DEVICE = "cuda"

# ============================================================ 配准拼接默认（④ 页「配准拼接」）
# 口径参考旁边工程 merge.py 的多尺度 point-to-plane ICP + 位姿图（那边跑在 Windows 的 open3d 上）。
# 两处按本场景改动：① merge.py 用**深度裁剪**切掉远处噪声，这里用**会话的裁剪盒（roi.json）**切；
# ② merge.py 是连续视频（相邻帧几乎重合），我们是手拖的离散视角，初值取机械臂位姿 F_i·X。
#
# 装 open3d（可选依赖，只有「配准拼接」用得到）：pip install open3d
#: 配准用体素（米）：先降采样再估法线，既快又抑制噪声。4mm 与点云本身的采样间距同量级
STITCH_REG_VOXEL_M = 0.004
#: 法线估计半径（米）与近邻上限：merge.py 的经验值是「半径 = 2×体素」
STITCH_REG_NORMAL_RADIUS_M = 0.008
STITCH_REG_NORMAL_MAX_NN = 30
#: 多尺度 ICP 的对应点距离（米，由粗到细）。初值只差手眼残差量级（几毫米），
#: 所以比 merge.py 的 0.10/0.05/0.03 细一档，避免把不同部位拉到一起
STITCH_REG_SCALES_M = (0.02, 0.008, 0.003)
#: 用第几档尺度判 fitness（0=最粗）。1 = 中间那档，与 merge.py 的做法一致
STITCH_REG_ACCEPT_SCALE_IDX = 1
#: 每档尺度的 ICP 迭代上限
STITCH_REG_MAX_ITER = 60
#: 采纳门槛：fitness 低于此值的边丢弃（重叠不足/配错）。
#: merge.py 实测相邻边 0.24~0.65 后取 0.20；本工程真机第一轮要按日志里的实测值校准
STITCH_REG_MIN_FITNESS = 0.30
#: 边构造：相邻 + 跳 2 帧 + 首尾回环（照 merge.py）
STITCH_REG_SKIP = 2
STITCH_REG_LOOP = True
#: 裁剪盒里少于这么多个点就不配准（框太小/没框住东西）
STITCH_REG_MIN_POINTS = 500
#: 弱先验的 σ（毫米 / 度）：>0 时给每个样本加一条「拴在机械臂位姿上」的弱边，
#: 防止孤链漂移；=0 则完全照 merge.py（只有相对约束 + 固定第 0 个样本）。
#: 手眼残差有多大就用多大，先用 0（不干预），真机上发现漂就调成 10~20 试试
STITCH_REG_PRIOR_SIGMA_MM = 0.0
STITCH_REG_PRIOR_SIGMA_DEG = 0.5
#: 配准自检：中位修正超过这几个数就打 WARN。手眼标定残差通常只有几 mm，
#: 修正量却到几十 mm，基本是 ICP 在光滑/低结构表面上「滑」，不是精度提升
STITCH_REG_WARN_FIX_MM = 20.0
STITCH_REG_WARN_FIX_DEG = 2.0
#: 单条边的「修正量」上限（毫米 / 度）：超过就判为 ICP 滑到了另一个**几乎等价**的极小值，
#: 丢弃这条边（保持机械臂位姿）。依据（2026-09-24 真机实测，会话 scan_20260923_165855）：
#: 机械臂先验的点-面贴合已经是 3~5mm（= 噪声底），而 ICP 给出 0~80mm / 0~15° 的“修正”却
#: **换不来更小的贴合**（中位 4.31 → 4.18mm）—— 光滑/回转体（马桶釉面）上有多个等深极小值。
#: 手眼标定残差只有几 mm，所以几十 mm 的“修正”不可信。0 = 关掉这道闸（照 merge.py 原样）
STITCH_REG_MAX_FIX_MM = 15.0
STITCH_REG_MAX_FIX_DEG = 2.0
#: 「受限 ICP」的信任域（毫米 / 度）：每档结束后把修正量投影回这个半径内 ——
#: 等于把事后那道「修正量闸」提前装进优化器，防滑。手眼残差几 mm 就设几 mm。
STITCH_REG_LIMIT_BUDGET_MM = 5.0
STITCH_REG_LIMIT_BUDGET_DEG = 1.0
#: 「特征 ICP」保留的曲率最高的源点比例（棱/角/边缘权重高，大平面不进代价）
STITCH_REG_FEATURE_TOP = 0.30

# ============================================================ 求解默认
SOLVE_HOLDOUT = 3        # 留出样本数（只用训练集解，留出集复核）
SOLVE_SEED = 2026        # 固定随机种子（拆分可复现）
SOLVE_BOOTSTRAP = 50     # bootstrap 重采样次数（置信区间）
