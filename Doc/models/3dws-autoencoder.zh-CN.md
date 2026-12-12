# 3DWS 点云自编码器

[文档索引](../../README.zh-CN.md) · [English](3dws-autoencoder.md)

3DWS 自编码器读取已完成的 `world3d` 原始回合。每个样本使用米制世界坐标 `point_cloud/xyz`、逐点 `uint8` RGB `point_cloud/color` 和回合保存的工作区边界。

**体素占用。** 将叠布任务的单帧点云映射到 48 × 48 × 24 的体素网格，并沿三个坐标轴投影。

![叠布场景的体素占用和三轴正交投影](../media/3dws-cloth-voxel-occupancy.png)

## 模型输入与输出

`PointCloudAutoencoder.encode(xyz, rgb, bounds)` 将变长点云映射为逐体素单位归一化 latent，默认形状 `[B,32,6,6,3]`。`decode(latent, bounds)` 接收 `[B,2,3]` 工作区边界张量，预测四级占用，并在最高分辨率输出带纹理的 Gaussian。中心与局部标准差以米计，旋转定义在世界坐标系中。

占用标签由各体素的实际落点决定。在最高分辨率，`3×3×3` 邻域只要有点，锚体素的 Gaussian 就参与重建。整个邻域无点的锚体素只受 GS 背景监督，目标是近零不透明度和白色纹理。

## 训练与检查点

坐标损失对以最短体素边长为单位的匹配残差计算 Smooth L1。推理使用自编码器 v8 检查点，续训还要求训练目标与检查点一致。使用 `train-3dws-encoder-decoder` 从原始点云归档训练 v8，再生成匹配的 latent 缓存，并从第 1 阶段训练预测器。参见[训练依赖](../usage/setup.zh-CN.md#训练依赖)和[默认配置](../../config/default.yaml)。

```powershell
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-encoder-decoder --data output/3dworldsimulator --output output/training/3dws-encoder-decoder --device cpu
```

[结构、损失与续训](3dws-autoencoder-reference.md) · [采集点云](../data/world3d.zh-CN.md) · [训练预测器](3dws-predictor.zh-CN.md)
