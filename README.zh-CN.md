# ByteDrive JEPAGenie

[English](README.md)

## 索引

### 项目

- [项目概览、演示与许可](Doc/overview.zh-CN.md)

### 数据

- [3DWS 双臂数据采集](Doc/data/world3d.zh-CN.md)
- [复杂环境 Push T 数据采集](Doc/data/push-t.zh-CN.md)
- [HDF5 归档与数值编码](Doc/data/archives.zh-CN.md)

### 模型

- [Push T MeanFlow 世界模型](Doc/models/push-t-meanflow.zh-CN.md)
- [3DWS 点云自编码器](Doc/models/3dws-autoencoder.zh-CN.md)
- [3DWS 动作条件预测器](Doc/models/3dws-predictor.zh-CN.md)
- [ByteDrive-Robotic 标定 3D 视觉模型](Doc/models/robotic-vision.zh-CN.md)

### 使用

- [环境准备与验证](Doc/usage/setup.zh-CN.md)
- [检查与重建回合](Doc/usage/reconstruction.zh-CN.md)
- [导出数值与视频](Doc/usage/export.zh-CN.md)
- [3DWS 渲染后端](Doc/usage/rendering.zh-CN.md)
- [外部 Python 程序接入](Doc/usage/python-integration.zh-CN.md)

### 开发参考

- [开发规范](Doc/开发规范.md)
- [项目文件职责索引](Doc/Index.md)
- [架构与数据契约](Doc/架构与数据契约.md)
- [模型架构与训练技术参考](Doc/模型与训练.md)
- [渲染管线参考](Doc/渲染管线.md)
- [验收记录](Doc/验收记录.md)
- [重建与导出性能](Doc/重建与导出性能.md)

## 致谢

本项目的 3DWS 世界模型基于论文《[Hybrid Particle-Voxel Dynamics for Multimodal 3D World Simulation](https://arxiv.org/abs/2611.04492)》中提出的 [3D World Simulator](https://jwang771.github.io/3dworldsimulator/)。
