# ④ LingBot 优化云与 Orin GPU 排查

LingBot 根据 D405 样本的彩色帧和深度帧精修深度，再用彩色内参生成 RGB 光轴系优化云。直接拼接与配准拼接共用优化样本的生成入口。

## 环境准备

在运行 D405 的 Python 环境中准备与平台匹配的 PyTorch、LingBot-Depth 的 `mdm` 包和模型权重。Orin 的 PyTorch 与 CUDA 应匹配实际 Jetson Linux 版本。已有可用的 PyTorch 时，可在同一环境安装本地 LingBot 源码并保留现有依赖。

```bash
python -m pip install --no-deps -e /path/to/lingbot-depth
python -c "import torch; from mdm.model.v2 import MDMModel; print(torch.__version__, torch.version.cuda)"
```

默认权重为 `robbyant/lingbot-depth-pretrain-vitl-14-v0.5`。可在有网环境提前准备权重缓存。模型 ID 和 Hugging Face 端点见 `d405_handeye/config.py`。

## ④ 设备与操作

1. 在④加载带彩色、深度和相机内参的样本，再选择参与显示或拼接的点位。
2. 在「LingBot 设备」选 **GPU / CUDA**、**CPU** 或**自动**。首次默认 GPU / CUDA，之后记忆人工选择。GPU 默认从分辨率 level 9 开始。Jetson 使用 CPU 时默认 level 3。自动模式在 Jetson 上选 CPU，在其他平台按 CUDA 可用性选择设备。
3. 勾选「LingBot 优化云」。样本缺少优化结果时，程序依次执行模型加载、推理、深度保存、彩色内参反投影和点云保存。`lingbot_depth.png` 与 `lingbot_cloud_00.npz` 已存在时直接复用。要验收实际推理设备，选一份缺优化结果的已保存样本副本。
4. 完成后在样本 `scan.json` 的 `lingbot` 块核对 `device`、`resolution_level`、`seconds`、`points` 和输出文件。合并结果的 `stitched/meta.json` 通过 `cloud_source` 记录原始云或 LingBot 云。

模型加载和首帧推理分别计时。「LingBot 模型已加载」表示加载完成。开始推理的日志带设备和等级，单帧计算较久时每 30 秒报告经过时间。推理出现可捕获的内存分配异常后可尝试较低等级，最终等级以 `scan.json` 为准。

## 常见现象

- **未装 xformers，启用 B=1 旁路**。当前环境的一帧输入走单样本注意力兼容实现，后续仍可完成 CUDA 加载与推理。
- **`nvmlDeviceGetGpuFabricInfoV` 或 `sm90+` 提示**。这是 PyTorch 查询 GPU 互联能力的信息。可用完成日志及新输出确认本次推理状态，小型 CUDA 计算和完整单帧测试均曾在出现该提示后通过。
- **显示了优化云，日志没有重新推理**。已有结果会直接复用。设备切换作用于后续生成，测试时使用缺优化文件的独立样本副本。
- **SSH 中断或系统复位**。重连后对照 boot ID、系统日志和复位寄存器。用 `tegrastats` 观察共享 RAM、GPU 利用率和温度。Jetson 的集成 GPU 与 CPU 共用 SoC DRAM。

## AGX Orin 已验证对照

一台 AGX Orin 64 GB 使用此前成功的同一份 1280×720 样本、同一模型与 CUDA level 9 对照。MAXN 下模型已搬到 GPU，首帧推理开始后整机复位。切回 30 W 后单帧推理约 2.12 秒，重新生成 227,152 点。30 W 测试确认 8 核在线、GPU 上限 612 MHz，测试前后启动 ID 一致。该结果支持故障与 MAXN 运行条件相关，供电瞬态、驱动与分配器路径仍需额外证据区分。

切换性能模式前保存工作，并按现场条件安排重启。先在目标机确认模式名称及 ID，再经 Jetson 系统菜单或 `nvpmodel` 切换。重新上线后核对实际功耗模式、在线 CPU 与 GPU 上限。不同型号的模式和 ID 可能不同。若开机日志有 `Golden image context is already created`，同时核对实际 GPU 核心掩码。本次对照的掩码读数为 `0`，与该机先前成功运行前的开机现象一致。

```bash
sudo nvpmodel -q --verbose
cat /proc/sys/kernel/random/boot_id
tegrastats --interval 500
```

参考 [NVIDIA 性能模式](https://docs.nvidia.com/jetson/archives/r39.2/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html#power-mode-controls) 和 [CUDA for Tegra 共享内存](https://docs.nvidia.com/cuda/cuda-for-tegra-appnote/index.html#memory-management)。

## 开发核对

在 `algorithmTest` 目录运行下列测试可用模拟设备验证选择规则、等级到推理入口的传递。

```bash
python tests/test_lingbot_device.py
```

在 `d405_handeye` 下可使用已有的假模型几何自检。真模型选项会写入样本目录的优化文件，使用独立样本副本。

```bash
python tools/selftest_lingbot.py
python tools/selftest_lingbot.py --real --sample /path/to/sample-copy
```

对应源码见 [设备与深度精修](../d405_handeye/calib/lingbot.py)、[拼接任务](../d405_handeye/calib/stitch.py) 和 [④ 页设置](../d405_handeye/ui/panels/stitch_panel.py)。
