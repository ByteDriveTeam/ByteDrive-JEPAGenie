# 项目概览、演示与许可

[文档索引](../README.zh-CN.md) · [English](overview.md)

ByteDrive JEPAGenie 使用 MuJoCo 采集和重建机器人交互数据。独立的复杂环境 Push T 管线提供多模态数据及 MeanFlow 世界模型的训练、验证和采样。3DWS 管线支持六项 ALOHA 2 双臂任务，提供彩色点云自编码器和动作条件预测器。同仓并入的 `ByteDrive-Robotic/` 子项目复用 `world3d` 回合，面向机器人控制训练三视角标定 3D 视觉特征。

[Push T 数据](data/push-t.zh-CN.md) · [3DWS 数据](data/world3d.zh-CN.md) · [MeanFlow 模型](models/push-t-meanflow.zh-CN.md) · [3DWS 自编码器](models/3dws-autoencoder.zh-CN.md) · [3DWS 预测器](models/3dws-predictor.zh-CN.md) · [ByteDrive-Robotic 视觉模型](models/robotic-vision.zh-CN.md)

## 3DWS 演示

[![3D 世界仿真宣传片封面，显示 ALOHA 2 双臂工作台的点云](media/3dws-promo-cover.jpg)](media/3dws-promo.mp4?raw=true)

[观看或下载宣传片（1080p MP4）](media/3dws-promo.mp4?raw=true)

视频展示六项双臂任务、多模态传感，以及 Godot、MuJoCo OpenGL 和 Blender EEVEE 三种渲染后端。片中的模型图反映制作时的设计。[当前模型架构与接口](模型与训练.md)

## 许可

本项目采用 Apache License 2.0。[许可全文](../LICENSE)
