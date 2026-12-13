# 3DWS 点云自编码器

[文档索引](../../README.zh-CN.md) · [English](3dws-autoencoder.md)

3DWS 自编码器读取已完成的 `world3d` 原始回合。每个样本使用米制世界坐标 `point_cloud/xyz`、逐点 `uint8` RGB `point_cloud/color` 和回合保存的工作区边界。

**体素占用。** 将叠布任务的单帧点云映射到 48 × 48 × 24 的体素网格，并沿三个坐标轴投影。

![叠布场景的体素占用和三轴正交投影](../media/3dws-cloth-voxel-occupancy.png)

## 模型输入与输出

`PointCloudAutoencoder.encode(xyz, rgb, bounds)` 将打包变长点云按双序 3D 莫顿空间填充曲线逐样本独立序列化并补齐为 32 点局部块，结合基于双序高斯加权矩的无特征分解 10 维局部几何描述符，经四层宽度 `16→16→32→32` 的序列化局部注意力块（含 QK-Norm、3D 连续 RoPE 与多尺度各向同性高斯距离衰减偏置）编码逐点特征；各非空体素内对点特征做均值与最大值池化、各自经过独立 32 维 RMSNorm 拼接后线性投影至 32 维，送入 `32→64→96→128` 稀疏主干和最粗网格的三层 Pre-Norm 残差融合卷积，最后在 latent 投影后做逐体素 RMSNorm。默认输出形状为 `[B,64,6,6,3]`。`decode(latent, bounds)` 接收 `[B,2,3]` 工作区边界张量，经 3D ICNR 初始化的卷积与像素洗牌上采样并在每级精细化后做逐体素 `LayerNorm`，预测四级占用，并在最高分辨率输出带纹理的 Gaussian（每 Gaussian 25 通道）。中心与局部标准差以米计，旋转为世界坐标系下的连续 6D 朝向（经 Gram-Schmidt 正交化的局部轴矩阵前两列）。

Encoder 将每个视图的点云打包，通过样本前缀偏移和带批索引的体素键严格隔离各样本。序列化量化、局部几何统计、3D RoPE 与多尺度高斯衰减均按各样本最短米制体素边长 `e` 缩放至各向同性坐标，消除非立方工作区下的各向异性畸变并保持等比缩放不变性，且无需 16-NN 邻域搜索或边级检查点重算。

占用标签由各体素的实际落点决定。在最高分辨率，`3×3×3` 邻域只要有点，锚体素的 Gaussian 就参与重建。整个邻域无点的锚体素只受 GS 背景监督，目标是近零不透明度和白色纹理。

## 训练与检查点

坐标损失在局部邻域内双向查找最近邻，多个点可以选同一个 Gaussian，多个 Gaussian 也可以选同一个点。两个方向均以最短体素边长为单位计算 Smooth L1，同锚体素的中心间距损失约束 Gaussian 聚集。颜色和连续性复用坐标距离，为每点选出至多 `color_top_k` 个 Gaussian，默认 16 个。训练目标 v6 保持增强视图均匀随机遮蔽不变，在纯损失侧通过类别平衡 Focal + Soft Dice 占用、重标定 `loss_weights` 与余弦权重课程 `loss_curriculum`、周期性梯度范数监控 `grad_norm_log_every`，以及高度前景（$z > z_{\text{table}} + \epsilon$）与相邻帧体素变化动态加权来均衡各分项和交互区梯度。

使用 `train-3dws-encoder-decoder` 从原始点云归档训练。v13 检查点保存用于验证的 EMA 权重，以及供精确续训使用的在线权重。每轮保存检查点并保留最近五份，轮内使用滚动 `last.pt`，`best.pt` 对应以最终目标权重计量的最低验证损失。同一训练用 `--resume latest` 续训。v13 检查点用于推理及生成 v4 latent 缓存（`encoding_revision: 4`），精确续训要求训练目标 v6。

CUDA 默认使用 BF16 autocast，几何、6D 旋转正交化与损失使用 FP32。CPU 使用 FP32。学习率在计划优化器更新步数的前 5% 预热，随后余弦衰减。可用 YAML 中每 rank 的 `accumulation_steps` 增大有效批量。训练默认打乱每回合的 64 帧块，再混洗每组 8 块内的帧。每 rank 有 4 个持久 worker，各预取 2 批。设 `num_workers: 0` 可同步加载，新训练可设 `shuffle_mode: global` 做全局置换。[训练依赖](../usage/setup.zh-CN.md#训练依赖) · [默认配置](../../config/default.yaml)

```powershell
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-encoder-decoder --data output/3dworldsimulator --output output/training/3dws-encoder-decoder --device cpu
```

在支持 CUDA/NCCL 的机器上，运行 `python -m torch.distributed.run --standalone --nproc-per-node=2 -m src.cli train-3dws-encoder-decoder --device cuda` 可启动两个 rank。两个 rank 使用相同的数据和输出路径。

[结构、损失与续训](3dws-autoencoder-reference.md) · [采集点云](../data/world3d.zh-CN.md) · [训练预测器](3dws-predictor.zh-CN.md)
