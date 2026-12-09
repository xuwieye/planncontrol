> 历史项目记录。当前交付和页面编号见[新版操作手册](../docs/USER_GUIDE.zh-CN.md)。

# d405_handeye —— D405 手眼标定工具（eye-in-hand）

RM75 + RealSense D405：相机装在法兰上、ChArUco 板固定在工作台上，解出
$X = T_{flange \leftarrow camera\_optical}$。

五个页面：**① 连接与示教**（连接/上电/拖动示教/回零/相机预览/记录基准）·
**② 采集**（随机走 20 个点位，停稳后抓图（本机 D405）并检板）·
**③ 求解**（5 种闭式解 + BA，输出与一致性/精度指标）·
**④ 拼接采图**（把多视角点云拼到基座系并 3D 显示；手动采点云；可按机械臂位姿「直接拼接」，
也可用裁剪盒内的点做 ICP + 位姿图「配准拼接」）·
**⑤ 基准配准与轨迹**（D405 基座系拼接云与数采基准云配准，在基准云导入/点选轨迹，
转换并导出对应的法兰几何轨迹）。

> **当前阶段：①②③④⑤ 均已接线；③页的「验证分区」属 Phase F。**
> ① 连接与示教、② 采集、④ 拼接采图会真的操作机械臂与相机；③ 求解读盘上的会话解 X，不碰硬件。
> ⑤只做离线配准/轨迹计算和导出，不向机械臂下发运动。
> 实施步骤与验收判据见 `docs/PLAN.md`。

## 运行

在本机（Jetson AGX Orin）上跑，用 conda 环境 `work`（依赖见 `requirements.txt`，D405 抓图需要其中的 `pyrealsense2`）：

```text
python main.py                  # 打开界面（无显示器时先启 Xvfb/VNC）
python main.py -v               # 界面操作同步打到控制台（无头调试）
python main.py --screenshot ui_review   # 每页渲染 PNG（评审/回归）
```

## ② 采集怎么跑

自动采集 = **以基准位姿为中心随机走 N 个点位**，每个点位：

```
抽点 + IK/限位预检 → movej_p 走位 → 等待停稳（静止 800ms）
  → 停稳后回读位姿 → 连抓 3 帧 → ChArUco 检测选最佳帧 + PnP
  → 存盘（先图后 pose.json）
```

失败处理：检出/停稳失败 → **换点重抽**（单点上限 5 次）；用完重试 → 跳过；
累计跳过超上限 → 整轮中止（说明板不在视野，该停下调范围）。

> 停稳判定对「上报量化抖动」免疫（2026-09-28 修复）：控制器位姿上报带台阶
> （姿态 0.001 rad≈0.0573°、位置 1μm），判定的每拍容差取「物理阈值」与
> 「数个上报台阶」的较大者，并允许孤立尖峰不打断窗口 —— 否则停着的臂也会被
> 判「在动」，日志里会刷 `停稳超时（>20s）`（回归锚点见 `tools/selftest_settle.py`）。

采集期间会**自动关掉①页的自动预览**（同一个相机，两边抢 USB），
并挡住拖动/下电/断开/回零。

手动单点采集（「手动」按钮）不动机械臂：手拖到位点一下即可，
机械臂没连接也能用（只验证「抓图 + 检测 + 存盘」链路，此时样本没有位姿）。

落盘结构（**采集样本时会一并留档深度与左/右红外**，方便事后排查；
除对齐深度外都不参与检出与解算，解算只读 `color_*.jpg`）：

```text
calib_data/session_YYYYmmdd_HHMMSS/
  meta.json                 板参数哈希 / 机器人 / 各流内参 / 深度尺度 / depth→color 外参
                            / 采集设置 / 收尾计数
  samples/pose_001/
    color_00.jpg … color_02.jpg      彩色（每个点位连拍 3 帧，选区中最清晰的一帧）
    depth_00.png … depth_02.png      深度 Z16 原值（测量用这份；尺度见 depth_scale_m）
    depth_aligned_00.png …           同一帧深度重投影到彩色网格（逐像素与彩色对应，
                                     仅方便查看/粗查；有重采样与空洞，别用它做测量）
    ir_left_00.png …                 左红外 Y8
    ir_right_00.png …                右红外 Y8
    overlay.jpg                      检出叠加图（评审看这张）
    pose.json                        法兰位姿 + 关节角 + PnP 结果 + extra_files
                                     （最后写，出现即代表样本有效）
```

四路同时开不出来会自动降级（去红外 → 去深度 → 只要彩色），彩色永远保住；
实际开了哪几路记在 `pose.json → camera.streams` 与每帧的 `meta.json → enabled_streams` 里。
预览（只存彩色）与采集的成功组合是**分开缓存**的，互不影响；一旦没开全，会话开始时会
**当场打 WARN 点名缺哪路** —— 看到警告先别接着采，查 USB / 相机占用（重采比事后发现
20 个点位都没有深度/红外便宜得多）。

②页连拍（自动会话）从 2026-09-29 起走"**整场常驻流**"：开场开一次（失败重试 3 次），
整场所有点位**复用同一条管线** —— 不再每拍"开→抓→关"。好处：① 每拍开流的偶发失败
不再可能把后半场"降"到别的分辨率（一场内规格**冻结**，掉线重开也只回同一档）；
② 每样本省 ~0.5～1s；③ 位姿回读→抓帧间隔更短。开场若首选出不了帧：默认**整场统一
降级 + 显著告警**（所有样本规格一致，仍可标定、精度略降），
`config.CAPTURE_SESSION_ON_DEGRADE="abort"` 可改成直接放弃。会话目录新增
`capture.log`（采集日志落盘，事后可复盘）。①页抓一帧 / ④页采图 / ②页手动单点
仍走每拍开关，不受影响。
对齐深度用 `config.CAMERA_ALIGN_DEPTH` 控制（默认开），嫌文件大就把
`config.CAMERA_SAVE_STREAMS` 改成 `()`（连对齐深度一起关）。

> **关于 D405 的深度坐标系**：深度来自左右红外双目（18mm 基线），深度图的原点是
> **左红外光心**；而 D405 的彩色模组与左红外几乎共光心（实测只差 0.017mm / 0.371°，
> 存储的 `extrinsics.depth_to_color` 就是它），所以对齐图与原始图差别很小：
> 主要是主点差 + 那 0.371° 旋转带来的约 5～6 像素整体平移，边缘会有红/绿镟边式空洞差异。

上真机前先干跑一遍（不需要硬件：假机器人 + 假相机 + 真检出）：

```text
python tools/selftest_capture.py       # 采集状态机：重试/跳过/中止/存盘
python tools/selftest_stream_open.py   # 开流降级/缓存 + ②页整场常驻流（假 pyrealsense2）
```

## ③ 求解怎么跑

求解**完全离线**：读 `calib_data/` 里已采的会话，解出
$X = T_{flange \leftarrow camera\_optical}$（米/弧度，OpenCV 光轴系）。

```
选会话 → 勾方法（5 个闭式法，默认全选）→ 「开始求解」
  → 闭式解（cv2.calibrateHandEye 全枚举）
  → BA 精化（X 与 Y 同时优化，可选 Huber）
  → 指标：逐样本一致性 / 留出集 / 运动一致性 / 激发条件数 / bootstrap
  → 主结果（4×4 + mm/° + 四元数）→ 保存 result.json → 导出 YAML
```

几个关键口径（详见 `calib/solver.py` 模块说明）：

| 指标 | 含义 | 好/坏 |
|---|---|---|
| 逐样本一致性 | $M_i=F_iXC_i$ 对它们均值 $\bar Y$ 的偏差（mm, °） | 中位越小越好，目标 ≤5mm |
| 留出集 | 只用训练集解 X，再让留出样本复核 | 与逐样本量级相当即可 |
| 运动一致性 | 相邻点位臂转角（中位）与相机转角之差 | 转角 ≥5° 才有信息量；差应 ≪ 转角 |
| 激发条件数 | 运动旋转轴矩阵的奇异值比 | <15 好 / <30 留意 / ≥50 警告 |
| bootstrap | 重采样若干次重解，看 X 散布 | 越小越稳 |

**调用约定已用合成自测锁死**（Phase A 交付判据）：

```text
python tools/selftest_solver.py     # 42 项：约定锁定 + BA + 指标 + 存盘 + 重新检出
```

换 OpenCV 版本、改动 `calib/solver.py` 之后都要先跑它再信结果。

## ④ 拼接采图怎么跑

把多个视角采到的点云按机械臂位姿拼到**基座系**，用自写的 3D 视图直接看拼得对不对。

```
拖到位（①页拖动示教 / ②页运动）→ 停稳 → 「采集当前点位」
  → 抓彩色 + 3 帧深度（取中位降噪）→ 反投影 + depth→color 外参 → **RGB 光轴系点云** + 法兰位姿
  → 落盘 stitch_data/scan_<时间戳>/samples/scan_XXX/{color_00.jpg, depth_0*.png, cloud_00.npz, cloud_00.ply, scan.json}
  （cloud_00.ply 与 npz 同数据、同坐标系（RGB 光轴系、米）：相机原色，直接拖进 CloudCompare/MeshLab 看）
换位姿再来（相邻位姿要**有重叠**）→ 全采完点「直接拼接」
  → T_基座←相机 = F_i · X（X 取③页的 result.json）→ 体素抽稀 → stitched/merged.npz(+meta.json)
  → 3D 视图按样本着色，重叠区应严丝合缝 → 「导出 PLY」给 MeshLab / CloudCompare 看
```

**只拼/只看某几个样本（「参与」勾选列）**：右栏那张「点云视图（3D）+ 采样样本」卡片里，
顶部有「参与拼接」一行（全选 / 全不选 / 反选 + 「参与 3/5」计数），下面样本表的最左列就是
「**参与**」复选框 —— **只把勾上的样本拼进结果**（没位姿/缺点云的样本拼不了，行还在但**勾不上**）。

* 勾满（= 会话里全部能拼的样本）→ 与以前一样：写 `stitched/merged.npz` + `meta.json`
  （meta 里额外记了本次参与的样本清单）；
* 只勾一部分 → **子集试拼**：只在内存里算并显示，**不落盘**，免得子集结果盖掉整批结果；
  这时「导出 PLY」会另起名字 `merged_subset_001-003.ply`（不盖 `merged.ply`）。

典型用法：拼完觉得某个位姿拖影/错位 → 把它去勾 → 重按「拼接」→ 看剩下几个对不对得上；
或者只勾两三个看局部重合。（3D 图例里的「样本 1/2…」是按参与顺序重编的，对照日志里
`参与 003、005` 那行看。）

**读取已有会话**：同一张卡片里有「会话」下拉 + 「读取 / 刷新」——把 `stitch_data/` 里已有会话的
样本读进表格（只读 `scan.json`，不读点云，很快），于是**重开程序不用重采**也能勾子集试拼；
读进来之后再点「采集当前点位」会**接着写进这个会话**（编号续排、旧 `meta.json` 不被覆盖）。

**坐标系铁律**：③页的 X 是**彩色光轴系**下的关系（PnP 用的是彩色图），所以 ④ 的点云必须先在
同一个 RGB 光轴系下生成 —— 深度点要经 `extrinsics.depth_to_color` 转到彩色系，再乘 X、乘法兰位姿。
D405 的深度原点在左红外光心（与彩色差 0.017mm / 0.371°，0.4m 处约 2~3mm），省掉这一步会系统性偏、
且看不出来。每个点位都会拿 SDK 单点函数抽查对账（>0.5mm 就 WARN，日志里能看到具体数字）。

> ⚠ **2026-09-23 真机修正**：`extrinsics.depth_to_color.rotation` 那 9 个数是**列主序**存的
> （librealsense 约定），按行主序读会差**一个转置**（= 反向 0.363°）——1.4m 处偏 20mm、5m 处偏 90mm，
> 而且看起来完全正常。对账工具（读盘上样本，不需要相机）：
>
> ```text
> python tools/check_color_chain.py               # 用 SDK 当仲裁：实测列主序 0.0001mm vs 行主序 21.3mm
> python tools/check_color_chain.py --rebuild     # 按当前代码重算已采样本的点云（**改完读法不用重采**）
> ```

**手拖摆位**：操作卡片里有「开始拖动 / 停止拖动」（不用回①页；灵敏度与六维力复合拖动仍在①页调）。
勾着「**采集时自动暂停拖动（采完恢复）**」时，点「采集当前点位」会先自动停拖（手臂变刚性，免得点云拖影），
采完自动恢复柔顺 —— 手不用离开末端；不勾则要求先自己点「停止拖动」。拖动/采集期间运动指令互相挡着，
拖 Unsafe 时按 Esc 急停也能退出拖动。

3D 视图：左键拖=旋转 · 滚轮=缩放 · 右键拖=平移 · 双击=适应视图 · R 复位 · F 适应；
「显示」可在**按样本 / 按高度 / 按原色**之间切换（看重合用「按样本」最直观）；
「演示数据」只灌一组合成点云，用来试手感，不接相机。

**LingBot 优化云（深度精修）**：「显示」行还有一个「**LingBot 优化云**」复选框 —— 勾上后
**显示与拼接**都改用 LingBot-Depth 精修深度重建的点云。关闭后使用原始深度云 `cloud_00.npz`。
「LingBot 设备」支持 GPU / CUDA、CPU 或自动，首次默认 GPU。GPU 默认 level 9，Jetson CPU 默认 level 3。详见 [LingBot 使用与 Orin GPU 排查](../docs/LINGBOT_ORIN.zh-CN.md)。

* 样本目录里没有优化两件套（`lingbot_depth.png` + `lingbot_cloud_00.npz`）时**现场生成**
  （首次需要加载模型。后续推理速度取决于设备、等级和输入；生成物保存在样本目录。点云同步写一份
  `lingbot_cloud_00.ply` 副本，相机原色、直接拖进 CloudCompare/MeshLab 看）——
  即「有就直接用、没有就生成一份」；
* 勾选那一瞬间就把当前画面换过来：单样本直接换；合并结果用**上次的位姿**在内存里重拼
  （「直接拼接」重算 F·X；「配准拼接」复用上次 ICP 精修位姿，**不重跑 ICP**）；
* 勾着的状态下点「直接拼接 / 配准拼接」：参与样本缺优化文件的**先生成再拼**；
  `stitched/meta.json` 记 `cloud_source`（raw / lingbot）——重新去勾再拼可还原原始版；
  「导出 PLY」导出的永远是**当前显示**那版；
* 深度 = **彩色网格**上的模型输出，点云用彩色内参 + SDK 畸变模型反投影（RGB 光轴系，
  与原始云同一坐标系，直接经 F·X 拼接）；`scan.json` 里有 `lingbot` 溯源块
  （模型/等级/点数/耗时/深度统计）。

前置条件：GUI 环境已装 torch + mdm（工作区 `lingbot-depth/` 那份可编辑安装：
`pip install -e lingbot-depth --no-deps`，保留目标平台中已经兼容的 Torch）。
在没有 xformers 的 Jetson 环境，单样本推理走 B=1 兼容实现。加载与推理各有日志，可分别核对。
权重首次从 HF 下载（`huggingface.co` 不可达时自动走 `config.LINGBOT_HF_ENDPOINT` 镜像）；
源码目录被删/挪走会报 `No module named 'mdm.model'` —— 放回原路径，或重新 `pip install -e`。
缺依赖时勾选会自动回弹并在日志里给出安装指引（不会崩）。模型与推理参数在 `config.py` 的
`LINGBOT_*`（分辨率等级从 9 降到 7 更省显存、稍快，代价是精度略降）。

**去掉不需要的点（裁剪盒）**：3D 卡片里有一行「裁剪盒」——点「**编辑裁剪盒**」进编辑模式
（还没有盒时会自动用当前点云的包围盒作初值），然后在 3D 里：

* **拖盒子的某个面** = 这个面收/放（只动这一个面，最小 1 mm）
* **拖盒心的小圆点** = 整盒平移（尺寸不变）
* **空白处拖** = 照旧转视角（盒是基座系坐标，转视角它不动）
* 6 个数字框（mm，设了盒才出现）与拖动**双向同步** —— 想精确输入就直接填；「清除」回到全量显示

只看不切：盒**只影响显示** —— `samples/`、`stitched/merged.npz`、导出 PLY 全都不动，随时清除、随时重来。
标签「盒内 5,579/20,100（28%）」实时告诉你切掉了多少。盒还与「参与」勾选**完全解耦**：
换勾选重拼后盒的 6 个数字**一字不变**（掩码按新点云重算）；盒也不跨重启记忆（每次开机 = 无过滤）。
彩色光轴系的单帧视图（没选到标定结果时）不套用盒，统计行会注明。

「最近一帧彩色」支持**实时预览**：勾上后 **常驻开流**，按「刷新」旁边的间隔（默认 **300 ms**）取最新一帧，
**不写盘**。实测本机 D405 彩色 1280×720@30 给帧 **33 ms/帧**（上限 30 fps），所以 300 ms 轻松稳。
开着的时候相机被预览占着 —— ②/④页采集、①页抓图会**先自动暂停实时预览、跑完再自动恢复**；
①页的自动预览（每次开流抓一张、带板检出）与它**互斥**，界面上会自动二选一（都存日志）。

**把 ROI 存起来（跟着会话走）**：「裁剪盒」下面还有一行 `ROI 存档` —— `[保存 ROI] [载入 ROI]`。

* 「保存 ROI」→ 写进**本会话目录** `stitch_data/scan_xxx/roi.json`（只存盒的 6 个数，不动点云）：
  里面同时有 `low_m/high_m`（米，权威值）与 `low_mm/high_mm`（毫米，给人看）+ 坐标系/时间/会话名，
  原子写，手改坏了会明确报错；
* 「载入 ROI」→ 把该会话的框读回来套上（**只手动生效**：开机不自动、读取会话也不自动套用，
  但读取会话时如果发现这个会话有 `roi.json`，日志会提示一句「可以点载入 ROI」）；
* 「清除」只取消过滤，**不删存档**；存档坏了/没盒/还没会话，都会给出具体提示而不是静默失败。

所以换会话时 ROI 不会串：想用哪个会话的框，就读哪个会话 + 载入一次。

**配准拼接（用点云自己算位姿，不再全信机械臂）**：「直接拼接」右边还有一个「**配准拼接**」——
先用裁剪盒把每个样本裁到只看工件/重叠区，再做**多尺度 point-to-plane ICP**（`config.STITCH_REG_SCALES_M`
三级：20→8→3mm，体素 4mm、法向半径 8mm，逐对求相对位姿），最后用**位姿图全局优化**把误差摊平
（算法与参数从 `merge.py` 抄来，见 `config.STITCH_REG_*` 的注释）。

```
框好裁剪盒 → 勾上要参与且有重叠的样本（≥2 个）→ 「配准拼接」
  → 盒内的点在**彩色光轴系**里两两 ICP（初值 = 机械臂相对位姿 F_i⁻¹F_j，等价 merge.py 的 odom 初值）
  → 位姿图（Levenberg–Marquardt，只连**拼上的**样本）→ 逐样本修正量 → 基座系拼合显示
  → 日志逐边打 fit/rmse 与配准前后贴合度、逐样本打「相对机械臂初值改 X mm / Y°」；
    **逐对结果同步打印到终端**（每条边的 采纳/丢弃 + 真实原因，见下「修正量闸」）；步骤条给**中位修正量**
```

* **必须先框裁剪盒**（没框会被挡下并说明原因）：盒是**配准的输入**——只喂盒内的点，
  桌面/地板这些「不动的东西」不参与 ICP，既快又不会被它们把位姿拽偏。盒怎么框见上一节；
  注意：盒**只影响配准**，不影响拼合与导出（那两者用完整点云）；
* 至少要 **2 个「参与」样本**，且都要有 X（③页 result.json）与点云；
  盒内点数太少的样本（< `STITCH_REG_MIN_POINTS`，默认 500）被判**不可用**：排除 + 日志点名，
  其余样本照常拼（不再整个中断）；一条边都没连上的**孤立样本**保持机械臂位姿，日志/步骤条会点名；
* **自动存档 + 手动导出**：配准结果不写 `stitched/merged.*`（那是「直接拼接」整批落盘的产物），
  但**每次点「配准拼接」都会自动存一份按样本着色、只留裁剪盒（ROI）内的对比 PLY** →
  `stitched/registered_<算法>[_lingbot]_<时间戳>.ply`（一个样本一种颜色，与 3D 图例同款；
  盒外点不写入，跟配准同一口径）；
  换算法 / 换点云来源 / 重跑都不覆盖，直接扔进 CloudCompare 并排看）；
  想拿**相机原色**版就「导出 PLY」→ `stitched/registered.ply`（不盖 `merged.ply`）；
* **配准算法四选一**（④页「配准算法」单选；悬停按钮看各自特点）：`基线` = 多尺度
  point-to-plane ICP；`受限`（**推荐**）= 同一个 ICP 但把修正投影回 5mm/1° 预算内（防滑）；
  `特征` = 只用曲率高的源点；`ColorICP` = 颜色梯度约束（需点云带 rgb，实测不稳，
  失败/缺颜色时自动回退基线）。参数键 `reg_algorithm`。
* **修正量闸**（`STITCH_REG_MAX_FIX_MM/DEG`，默认 15mm / 2°）：单条边想改的位姿超过它，
  就判为「滑到另一个等价解」直接丢弃（日志/终端写明**真实原因**：是 fit 不达标还是超闸，
  并附 ICP 想改的量与配准前后贴合度）；**若一条边都没剩下**，
  不报错、**全部沿用机械臂位姿**（结果等同「直接拼接」）并在日志/步骤条说明原因。
  依据：手眼标定残差只有几 mm，几十 mm 的「修正」不可能是精度。

> ⚠ **2026-09-24 真机实测（会话 scan_20260923_165855，8 个样本 / 马桶+地面场景）**
> —— 也是“配准前后看不出区别”这个问题的答案：
>
> | 量 | 数值 |
> |---|---|
> | 盒内几何约束比 λmin/λmax（6×6 法方程） | **0.30 ~ 0.45（够紧）** + 法线各向 40/37/23%（不是平面） |
> | 机械臂位姿的点-面贴合（相邻对中位） | **2.99 ~ 11.00mm**（≈ 深度噪声底） |
> | ICP 之后同一量 | **2.95 ~ 8.19mm**（中位 4.31 → 4.18mm，**基本没变**） |
> | 逐边“修正” | 0.7 ~ 80mm / 0.3 ~ 15°，中位 **195mm / 18°** |
>
> 所以：**盒内几何不是退化平面，机械臂+手眼本来就把点对到了噪声尺度**，而 ICP 找到的是
> 另外一些**同样贴合、但位姿差几十 mm**的局部解（光滑/对称表面上 point-to-plane 的极小值不止一个）。
> 这些“修正”既换不来更小的贴合，也看不出变化（视图每次会自动 fit，整片漂移被吃掉）。
> **结论：修正量只有几 mm 属正常；几十 mm 请当“不可信”处理，不要拿去改手眼标定。**
> 想自己验：`python tools/check_registration.py --session scan_xxx`（见下）。

> 想跟原参考实现对照：仓库根目录的 `merge.py` 读的是另一套采集格式
> （`captures2/{intrinsics.json, *_rgb.png, *_depth_refined.png}`），本机没有那份数据，直接跑会
> `FileNotFoundError: captures2/intrinsics.json`。用 `python tools/export_merge_input.py` 把 ④页会话
> 翻译成那个格式（内参用**深度**内参、深度取 3 帧中位），再跑
> `python merge.py --min-depth 0.15 --max-depth 1.5 --voxel 0.004 --scales 0.02 0.008 0.003`。
> 注意它相邻边用**单位阵初值**（为转台小基线设计）：我们这种相邻位姿差 20°/80mm 的采集，
> 它跑出来的首尾相对位姿（46.1°/290.3mm）跟机械臂链（20.5°/185.1mm）对不上——那是它的假设不适用，
> 不是它算错了；我们的移植版用机械臂位姿当 ICP 初值正是为此。

> open3d 是**可选依赖**（只有「配准拼接」用得到，界面与「直接拼接」不需要）：
> `pip install open3d`（本机已装 0.20.0；400MB 轮子，无显卡/无显示器也能跑）。没装就点，日志会提示怎么装。

自检（不需要硬件；含“漏掉 depth→color 外参必须明显变差”的负例断言）：

```text
python tools/selftest_stitch.py       # 120 项：合成场景 + 坐标链 + 外参读法 + 拼接 + 抽稀 + npz/PLY +
                                      #         坏样本 + 会话扫描 + 子集试拼 + resume + 裁剪盒掩膜 +
                                      #         ROI 存档 + ICP/位姿图配准（贴合度前后对比 / 修正量闸 /
                                      #         盒内点数 / 孤立样本 / 降级不报错 / 负例）
python tools/selftest_gui_stitch.py   # 69 项：④页 UI 冒烟（offscreen + 假硬件）：勾选子集 / 裁剪盒拖动 /
                                      #         换勾选盒不变 / ROI 存→清→取往返 / 配准按钮与守卫/导出命名 /
                                      #         LingBot 开关（stub 模型：生成→换视图→切回→拼接吃优化云）
python tools/selftest_lingbot.py      # 19 项：LingBot 链路干跑（stub 模型，不加载真权重）：输入口径 /
                                      #         PNG 往返 / 彩色网格几何（解析平面）/ 缓存 / 拼接来源与落盘
python tools/selftest_lingbot.py --real   # 真模型端到端冒烟（写优化文件进真样本，首次 ~15s+单帧）
```

配准诊断工具（只读点云，不开 GUI；回答“配准到底有没有用、ICP 是不是在滑”）：

```text
python tools/check_registration.py                  # 最新会话 + 会话里的 roi.json
python tools/check_registration.py --no-icp         # 只做几何约束分析（秒级）
python tools/check_registration.py <会话> --indices 1 2 3
```

它给三块：① 每样本盒内点数 + **6×6 法方程特征谱**（最弱自由度 = ICP 容易“白滑”的方向）+ 法线分布；
② 逐边「机械臂位姿 vs ICP」的**点到局部平面**中位距离（这才是“配准有没有变好”的灵敏判据）；
③ 一句结论。仓库根目录 `.vscode/tasks.json` 里也放了对应的任务，可以一键跑。

## ⑤ 基准点云配准与法兰轨迹

默认输入：

```text
stitch_data/scan_<最近会话>/stitched/merged.npz   D405 拼接云，base 坐标系，米
stitch_data/baselink/toilet1.xyz                  数采基准云，reference 坐标系
stitch_data/baselink/trajectory.poly              与基准云同坐标系，空行分段的 XYZ 折线
stitch_data/baselink/manual_alignment.json        手动 base→reference 粗对齐配置
```

手动矩阵方向只允许这一种，不能混用：

```text
p_reference = T_reference_from_base @ p_base
```

界面输入 `XYZ(mm)+RXYZ(deg)`（XYZ 欧拉：`Rz @ Ry @ Rx`）。程序会把 D405/base 云先
乘这个矩阵搬到 reference 系；ICP 也在 reference 系里运行。最终同时输出
`T_reference_from_base` 及其逆矩阵 `T_base_from_reference`，后者用于把基准轨迹转换到机器人基座。
编辑 D405 ROI 后点“保存 ROI 到配置”，同一个 JSON 会记录
`source_roi_base_m=[[xmin,ymin,zmin],[xmax,ymax,zmax]]`；下次启动点“从配置载入 ROI”即可恢复。
ROI 始终属于 D405/base 坐标系，先裁剪、再乘手动矩阵，不能填 reference 系边界。

操作顺序：

```text
加载并预览
  → （源云背景较多时）切到 D405 源云、框 ROI、勾“只使用 ROI”
  → 输入手动 T_reference←base 的 XYZ/RXYZ → “预览手动对齐”
  → 两片云大体重合后“保存配置”，再勾“使用手动初值”
  → D405 先进入 reference 系 → 多尺度 point-to-plane ICP 精配准
     （未启用手动初值时才使用 FPFH/RANSAC/FGR 自动粗配准）
  → 检查双色叠加和中位/P90/10mm 内比例，得到双向矩阵
  → 导入 .poly，或切到基准云开启“点选”重新画分段轨迹
  → 选择法兰 Z 方向（默认固定 Base -Z），填写 TCP（T_flange←tool）和退让量
  → 生成法兰轨迹（自动切到“最终法兰轨迹”三维视图）→ 导出
```

轨迹姿态默认约定：最终法兰 Z 严格固定为 Base `[0,0,-1]`，法兰 X 由轨迹切线在
Base XY 平面的投影确定；正“表面退让”沿 Base +Z 抬起。约束直接作用于最终法兰，
所以即使 `T_flange←tool` 含旋转也不会改变法兰 Z。需要贴合曲面时可切换为“沿基准云
表面法向”，这时折线切线定义工具 X，局部 PCA 法向定义工具 Z，并可整体反向。
每个轨迹点先由 `T_base←reference` 转进基座系，再结合 TCP 得到工具与法兰位姿。

最终法兰视图以 D405/基准点云叠加结果为背景：黄线是各段法兰原点中心线，`S1/E1`、
`S2/E2`…标记每段起点/终点，稀疏坐标架按 X 红、Y 绿、Z 蓝显示法兰姿态；下方表格保留
逐点 `XYZ(mm)+RXYZ(deg)` 数值。该视图只显示计算结果，不下发机械臂运动。

输出目录默认 `stitch_data/baselink/registration/`：

```text
registration.json             T_base←reference、逆矩阵、配准参数与指标
reference_aligned_base.ply    变换到 base 后的数采基准云
trajectory_base.poly          变换到 base 后的工具路径点
flange_trajectory.json        分段的 4×4 矩阵与 m/rad、mm/deg 位姿
flange_trajectory.csv         便于检查/二次转换的法兰位姿表
```

这些是**几何结果**，⑤页不会执行机械臂。实际执行前还必须做 TCP 实测、逐点 IK、关节限位、
自碰/环境碰撞、奇异点、速度和急停验证；建议先离线仿真，再低速空跑。

同一套内核也有命令行入口与无硬件回归：

```text
python tools/reference_register.py --help
python tools/reference_register.py                    # 用最近 merged.npz + 默认基准文件
python tools/selftest_reference_registration.py       # 合成真值配准 + 轨迹/导出回归
QT_QPA_PLATFORM=offscreen python tools/selftest_reference_panel.py  # 最终法兰轨迹三维视图回归
```

### 导入睿尔曼官方仿真/在线编程

功能⑤的 `flange_trajectory.json` 是 Base 系法兰笛卡尔位姿，不能冒充拖动示教关节文件。
`tools/realman_official_import.py` 会连接控制器、以当前 RM75 关节为第一点逆解种子，逐点连续
逆解并检查软限位与相邻构型跳变，然后生成睿尔曼官方 `RMDemo_OnlineProgram` 同格式的 7 轴
在线工程 TXT（关节单位 0.001°、CRLF）。它还会再次校验每个法兰 Z 是否朝 Base -Z。

```bash
cd /path/to/d405_handeye
conda activate work

# 1. 只生成本地官方工程；会读状态/做 IK，不上传、不切模式、不运动
python tools/realman_official_import.py \
  --input stitch_data/baselink/registration/flange_trajectory.json

# 如果安全检查提示旧 JSON 的法兰 Z 不是 Base -Z：复用原配准矩阵重生成，不重跑 ICP
python tools/regenerate_fixed_z_trajectory.py

# 2. 只保存到控制器 ID 31，不运行；随后可在官方示教器的数据管理/图形化编程查看
python tools/realman_official_import.py \
  --input stitch_data/baselink/registration/flange_trajectory.json \
  --save-id 31

# 3. 显式切换 mode=0，并在官方网页三维模型里运行（不会驱动真机）
python tools/realman_official_import.py \
  --input stitch_data/baselink/registration/flange_trajectory.json \
  --save-id 31 --overwrite --run-simulation --speed 5

# 无硬件格式/约束回归
python tools/selftest_realman_official_import.py
```

第一条命令输出 `realman_flange_program.txt` 和同名 `.manifest.json`。也可在官方网页
“在线编程 → 文件导入”手动选择 TXT。上传默认是 `only_save=1`；只有同时提供
`--save-id --run-simulation` 才会切换并运行，而且运行前强制回读 `mode=0`。若编号已存在，
必须换编号或显式 `--overwrite`。仿真结束后控制器会保持仿真模式，恢复真机前应人工检查环境、
TCP、碰撞及急停，再由现场人员切回真实模式。

## 硬件链路（已核实）

| 项 | 值 |
|---|---|
| 机械臂 | RM75 控制器 `192.168.200.1:8080`（`Robotic-Arm` SDK，连接前必须 TCP 预检） |
| 相机 | D405（SN 262622273607）直插本机（Jetson AGX Orin）USB |
| 抓图 | GUI 进程内直接 `import pyrealsense2` 开流抓图（彩色 1280×720，出不了帧自动回退），落盘 `preview/<时间戳>/`；采集样本时彩色 + 深度 + 左/右红外四路一起存（规格按设备自报能力选，开不出来逐级降级）；无子进程 / ssh / scp |
| 标定板 | mini 6×5 sq16 mk12.5 DICT_5X5_100（96×80mm，20 内角点，建议距离 25–35cm） |

**关于「投影仪模式」（2026-09-21 实测）**：Orbbec 那套「开投影、IR 打光斑、深度更好看」
在 RealSense 里对应 `emitter_enabled` / `laser_power`（D415/D435/D455 默认就是开着的）。
但本机 D405 深度传感器**不支持这几个选项**（29 项里一个都没有，见
`python tools/probe_links.py --options`）—— 也就是说本机没有可开的投影，
IR 图上看不到点阵光斑是正常的。想调深度画质，用现成的 **Visual Preset**（0–5 档）：

```text
python tools/depth_quality.py             # 逐档拍同一场景，出 compare.png + summary.json
python tools/depth_quality.py --preset 1 4
```

本场景实测：preset 1 / 4 有效像素最多（～79%），preset 3 时域最稳（3.2mm）但像素偏少
（64.5%），preset 5 在 1280×720@30 下切完后收不到帧（工具会自动跳过并记在 summary 里）。

## 目录

```text
d405_handeye/
  main.py            启动入口（含 --screenshot 评审模式）
  config.py          唯一手改入口（地址/板/采集默认值/拼接采图默认值/LingBot 模型参数）
  ui/                主窗口 + 五个页面板 + 通用控件（①②③④⑤ 均已接线；cloud_view = 自写 3D 视图）
  camera/            本机 D405 抓图（local_d405.py：进程内 pyrealsense2）与预览/检出
  robot/             机械臂 SDK 封装 + 串行命令线程 + 状态轮询
  calib/             板与检出（board）、采集（capture）、存盘（dataset）、解算（solver）
                     点云内核（cloud：反投影/外参/取色/体素/npz+PLY）与④页执行体（stitch）
                     ⑤页数采基准配准与法兰轨迹（reference_registration）
                     睿尔曼官方在线工程转换（realman_program：连续 IK / 格式 / 安全校验）
                     LingBot-Depth 深度精修（lingbot：模型懒加载 / 优化云生成与复用）
  tools/             selftest_{board,capture,solver,stitch,gui_stitch,lingbot} / probe_links（干跑与探活）
                     / depth_quality（深度画质逐档对比）
                     / check_color_chain（depth→color 外参行/列主序对账 + 重算已采点云）
  utils/             单位换算与位姿矩阵 + cloud_render（Qt-free 点云软件渲染核）
  calib_data/        手眼标定会话（②页采集 → ③页 result.json）
  stitch_data/       拼接采图会话（④页点云 + 拼接结果 + 会话自己的 roi.json；**不参与手眼解算**）
  docs/PLAN.md       实施计划（阶段 A–G 与验收判据）
```
