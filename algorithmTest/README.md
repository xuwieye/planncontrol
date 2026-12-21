# algorithmTest

Gemini 336L / D405 与七轴机械臂的采集、手眼标定、点云配准、轨迹编辑、离线逆解和执行验证模块。适用于在独立运行环境中开发和验证算法，以及在具备标定、模型和授权的现场将轨迹交给控制器。

默认使用 Gemini 336L。沿用 D405 时请在启动前设置 `CLEANBOT_WRIST_CAMERA=d405`。更换相机或安装位置后需要重新标定。④支持按点位采图，⑤支持单帧和多视角可见区配准，⑧支持[视觉观测、力控纠偏及检测报告](d405_handeye/docs/VISUAL_SERVO.md)。

## 目录

- `d405_handeye/` 包含桌面应用、手眼与点云算法、轨迹数据模型、机器人适配和运行时。
- `tests/` 包含离线回归及界面冒烟测试。
- `scripts/` 存放项目提供的运行或验证脚本。
- `docs/` 存放安装、操作、数据格式与架构说明。

## 从哪里开始

1. 准备所用平台的 Python 环境、Qt 运行环境、所需 SDK 和本地模型文件，见 [安装说明](docs/INSTALL.zh-CN.md)。
2. 在 `algorithmTest` 目录运行 `python d405_handeye/main.py`。应用打开后默认处于等待状态。已有几何轨迹时，可直接在⑥导入并离线验证。
3. 从末端相机采集到轨迹交接的完整步骤见 [操作手册](docs/USER_GUIDE.zh-CN.md)。
4. 开发、维护和移植时参阅 [架构与算法](docs/ARCHITECTURE.zh-CN.md) 和 [文件格式与项目迁移](docs/DATA_FORMATS.zh-CN.md)。
5. 专题说明见 [④ LingBot 优化云与 Orin GPU 排查](docs/LINGBOT_ORIN.zh-CN.md)、[⑥ 配准复用逆解与并行通道](docs/REGISTRATION_IK_REUSE.zh-CN.md) 和 [⑧ CANFD 规划与发送](d405_handeye/docs/CANFD_STREAM.md)。
6. ④→⑤→⑥→⑧ 的可续跑串联入口见 [Gemini 336L 四阶段流程](docs/ALGORITHM_WORKFLOW.md)。入口脚本是 `scripts/run_algorithm_workflow.py`，静态配置样例是 `d405_handeye/workflow_config.example.json`。

现场输入包括同坐标系的参考云和轨迹、正确的手眼外参、机械臂型号与碰撞模型，以及现场工具 TCP。几何文件、逆解报告和关节程序分别对应编辑、验证和⑧加载。导入任一文件都不会触发运动。
