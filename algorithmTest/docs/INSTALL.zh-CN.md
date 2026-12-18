# 安装与验证

在仓库中的 `algorithmTest` 目录运行以下命令。建议使用 Python 3.12。已部署的 Orin 使用 Linux AArch64 和 Python 3.12，开发环境可在有兼容依赖的 Linux 或 Windows 上离线运行。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r d405_handeye/requirements.txt
python scripts/setup_local_models.py
python scripts/run_offline.py
python d405_handeye/main.py
```

在 PowerShell 中使用 `& .\.venv\Scripts\python.exe` 代替上面每行的 `python`，或先运行 `& .\.venv\Scripts\Activate.ps1`。图形启动需要桌面会话或 X11 转发。离线回归设置 Qt offscreen。Linux 上若 Qt 缺少 XCB 或 OpenGL 系统库，先用发行版的软件包管理器补齐。Orin 上若 Open3D 或 RealSense 没有匹配系统和 Python ABI 的 wheel，使用为相同平台构建的版本。保留一套 OpenCV，确认 `cv2.aruco` 与 `cv2.calibrateHandEye` 均可用。

`setup_local_models.py` 将随模块提供的 RM75 模型和检查表复制到当前应用的 `motion_data/`，并写出与当前规划器、模型摘要绑定的 `planner_manifest.json`。同一份文件可重复安装，存在不同版本时脚本会提示。现场使用前核对实机型号、安装变换、工具与环境模型。

默认的 `CLEANBOT_WRIST_CAMERA=gemini336l` 使用 Gemini 336L，可设置 `CLEANBOT_GEMINI_SERIAL` 指定序列号。D405 用户请在启动前设置 `CLEANBOT_WRIST_CAMERA=d405`。切换相机后请重新核对③手眼标定和相机安装。

## 真机与原生模块

1. 根据平台安装 `d405_handeye/requirements-hardware.txt`。Gemini 336L 使用 Orbbec SDK v2 的 `pyorbbecsdk2` 包，导入名为 `pyorbbecsdk`。D405 使用 RealSense 驱动。请按平台配置 USB 权限和 RealMan SDK。
2. Linux 上需要 CANFD 或关节力位透传时，安装支持 C++17 的编译器，运行 `bash scripts/build_native.sh`。构建会产生平台专用的 `libcanfd_stream.so`。可用 `--with-test-stub` 额外构建测试替身。
3. 若要做含 SDK 的本地运动学分析，在离线回归前安装同版本 RealMan SDK。测试中的 SDK 算法调用可在无控制器的环境运行。
4. 在①页配置控制器地址或导航控制台地址，在⑤页选择站位、参考点云和对应项目。导航控制台是独立进程。LingBot 深度优化需要同一环境中的兼容 Torch、LingBot `mdm` 包及权重，见 [LingBot 安装与 GPU 排查](LINGBOT_ORIN.zh-CN.md)。ROS 只读状态桥需要 ROS 2 的 `rclpy` 与 `sensor_msgs`。

`run_offline.py` 运行移植后可复现的回归基线。可用 `python tests/test_lingbot_device.py` 单独检查模拟设备选择及等级传递。在 `tests/` 中还有原生、性能和现场历史重放入口，按对应脚本参数提供 C++ 替身或本地模型、轨迹报告。真机接入与逐阶段操作见 [操作手册](USER_GUIDE.zh-CN.md)。

## 配置和数据位置

- 应用默认值位于 `d405_handeye/config.py`。Qt 会保存部分软件设置，换设备时在界面逐项核对。
- 采集与标定、拼接、程序和日志分别使用应用目录下的 `calib_data/`、`stitch_data/`、`motion_data/` 与 `Log/`。同步源码前备份现场数据，移植工程时同时携带它绑定的参考云。
- 标定板图和参数位于 `d405_handeye/boards/mini/`。打印后量实际棋格边长，按实际值核对参数。
- `models/rm75/` 保存随 D405 使用的模型参考。模型来源见 [资产溯源](../models/rm75/README.md)。已有 SDK、驱动、现场凭据、点云、采集会话和控制器程序由各部署环境单独管理。
