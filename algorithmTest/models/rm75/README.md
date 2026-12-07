# RM75 模型来源

- `physical_model.urdf` 来自项目使用的 RealMan RXR-6F-C3 导出文件。文件保留 SolidWorks URDF Exporter 标记。
- `model_bounds.json` 由项目的机械臂仿真 URDF 生成，用于关节、地面和几何碰撞模型。源 URDF 摘要位于文件内。
- `d405_handeye/viewer_assets/robot_meshes.json` 是同一机械臂 STL 网格的简化显示数据。它记录网格和配套 URDF 摘要。运行几何模型独立于显示网格。

这组参考文件对应原项目已使用的模型版本。使用时要核对现场机械臂、基座和工具。厂商资产保留其原始归属。
