# 3DWS 点云自编码器

[文档索引](../../README.zh-CN.md) · [English](3dws-autoencoder.md)

5. **已采集视角与点云输入。** 3DWS 自编码器读取已完成的 `world3d` 原始回合：输入端使用米制世界坐标 `point_cloud/xyz`、逐点 `uint8` RGB `point_cloud/color` 与回合工作区边界；渲染监督端读取同帧多相机 `rgb`、`depth`、`depth_valid`、`seg_class` 与相机标定（[4 小时采集预设](../../config/world3d-cloth-4h.yaml) 以 `every: 5` 归档全部五路相机）。

**体素占用。** 将叠布任务的单帧点云映射到 48 × 48 × 24 的体素网格，并沿三个坐标轴投影。

![叠布场景的体素占用和三轴正交投影](../media/3dws-cloth-voxel-occupancy.png)

## 模型输入与输出

`PointCloudAutoencoder.encode(xyz, rgb, bounds)` 将打包变长点云按双序 3D 莫顿空间填充曲线逐样本独立序列化并补齐为 32 点局部块，结合基于双序高斯加权矩的无特征分解 10 维局部几何描述符，经四层宽度 `16→16→32→32` 的序列化局部注意力块（含 QK-Norm、3D 连续 RoPE 与多尺度各向同性高斯距离衰减偏置）编码逐点特征；各非空体素内对点特征做均值与最大值池化、各自经过独立 32 维 RMSNorm 拼接后线性投影至 32 维，送入 `32→64→96→128` 稀疏主干和最粗网格的三层 Pre-Norm 残差融合卷积，最后在 latent 投影后做逐体素 RMSNorm。默认输出形状为 `[B,96,6,6,3]`。`decode(latent, bounds)` 接收 `[B,2,3]` 工作区边界张量，经 3D ICNR 初始化的卷积与像素洗牌上采样，从粗到细以 `256→256→128→128` 通道精细化，并逐体素做 `LayerNorm` 后预测四级占用。最细级的逐体素 MLP 用两层 `1×1×1` 卷积和 128 通道 GELU 隐藏层输出 3D Gaussian 场（默认每体素 32 个、每 Gaussian 29 通道）：米制中心、`0.05e–0.75e` 独立三轴标准差、世界系连续 6D 朝向、平移缩放截断的精确 `[0,1]` 不透明度（`opacity_margin: 0.05`、`opacity_init: 0.05`）、1 阶球谐颜色系数（`sh_degree: 1`）及 4 类前景语义概率（`table`、`left_arm`、`right_arm`、`object`）。

最粗网格用全模型共享的 128 维可学习向量与体素位置编码拼接，经填充 MLP 生成空体素特征。三层融合卷积可将占用体素的变化传播至最远三格。

Encoder 将每个视图的点云打包，通过样本前缀偏移和带批索引的体素键严格隔离各样本。序列化量化、局部几何统计、3D RoPE 与多尺度高斯衰减均按各样本最短米制体素边长 `e` 缩放至各向同性坐标，消除非立方工作区下的各向异性畸变并保持等比缩放不变性，且无需 16-NN 邻域搜索或边级检查点重算。

推理和训练渲染均按精确 `opacity > 0` 筛选活跃 Gaussian，只为投影剔除后保留的相机与 Gaussian 配对计算 SH。CUDA 使用 gsplat 的 packed 投影和光栅化，CPU 使用 PyTorch 可微 EWA 参考光栅化器，两个后端统一在 `alpha <= 1e-6` 时将期望深度置零以消除低覆盖边缘噪点。渲染复用解码器的正交 6D 朝向，模型缓存固定网格的体素中心。

## 训练与检查点

训练目标 v13 直接以多视角 3DGS 可微渲染监督几何、外观与语义：RGB 采用 `L1 + (1 - SSIM)` 并在训练期对背景区合成随机纯色抑制黑背景漂浮物；期望深度在有效前景像素掩码 `depth_mask` 内按可见前景四类等权、并乘以 `alpha.detach()` 调制后计算对数深度 Smooth L1，消除大面积桌面稀释小物体梯度及低 `alpha` 处的 $1/\alpha$ 梯度尖峰；语义使用包含 `1 - alpha` 背景概率（去掉下界截断）的 5 类交叉熵，并在概率 $\le 10^{-6}$ 处改用 $C^1$ 切线线性外推避免 $\alpha \to 1$ 梯度截断为零；四级占用保持为类别平衡 Focal + Soft Dice 辅助损失，并辅以全网格不透明度 L1 稀疏正则、双视图一致性、解码前潜空间去噪扰动（`latent_noise_max: 0.15`、`latent_noise_prob: 0.75`，按样本以 75% 概率注入体素 RMS 尺度高斯噪声并经 `normalize_latent` 重归一化，25% 保持严格干净，增强 Decoder 对下游预测器 rollout 漂移的鲁棒性）、余弦课程 `loss_curriculum` 与周期梯度范数记录 `grad_norm_log_every`。默认 `depth_smooth_l1_beta: 0.01`，约 1% 相对深度误差时进入线性区。RGB、深度、语义、占用和不透明度的权重在前 20% 计划优化步内逐步达到目标值 `1.0`、`0.10`、`0.05`、`0.15`、`0.01`。不透明度稀疏权重从零起步。训练期对不透明度截断使用 STE，渲染重建时将点云占用体素内的低不透明度提高至至少 `2.5 / 255`。验证和推理使用截断后的解码不透明度。RGB 和语义损失按每帧所选相机中的可见真值类别等权，深度损失按 `depth_mask` 内可见前景类等权。训练与验证报告物体和双臂的 `rgb_psnr_foreground`，以及背景、桌面、左右臂和物体的逐类 IoU。训练日志还记录每体素活跃 Gaussian 数分布与不透明度偏置分位数。

使用 `train-3dws-encoder-decoder` 从兼具点云与多视角图像的原始归档训练（默认 `render_size: [424, 240]`）。`last.pt` 保存完整训练状态，用 `--resume latest` 精确续训。最近十份 `epoch_XXXXXX.pt` 和 `best.pt` 保存用于验证的 EMA 权重及元数据。默认每轮保存一次（`checkpoint_every_epochs: 1`），常规权重独立于验证成绩保存。`best.pt` 依据以最终目标权重计量的最低验证损失更新，选优包含启用的周期验证和 `--max-steps` 停止时的验证。推理和 v4 latent 缓存生成（`encoding_revision: 5`）使用 v16 检查点。更早的检查点使用对应版本代码加载。使用原始点云归档训练 v16 自编码器后，可重新生成匹配的 latent 缓存。训练目标 v13 从原始归档启动新训练。精确续训要求 v13 训练检查点及匹配的训练配置。`cameras_per_step > 0` 时，每帧在读盘前确定性抽取相机，两份增强视图共用该子集。验证及 `cameras_per_step: 0` 使用全部可用相机。

CUDA 默认使用 BF16 autocast，几何、6D 旋转正交化与损失使用 FP32。CPU 使用 FP32。学习率在计划优化器更新步数的前 5% 预热，随后余弦衰减。可用 YAML 中每 rank 的 `accumulation_steps` 增大有效批量。训练默认打乱每回合的 64 帧块，再混洗每组 8 块内的帧。每 rank 有 4 个持久 worker，各预取 2 批。设 `num_workers: 0` 可同步加载，新训练可设 `shuffle_mode: global` 做全局置换。[训练依赖](../usage/setup.zh-CN.md#训练依赖) · [默认配置](../../config/default.yaml)

验证使用 FP32。CUDA BF16 运行期间，训练和验证中的 FP32 算子遵循进程现有的 TF32 设置。CUDA 配置为 `precision: fp32` 时，训练和验证均关闭 TF32。

```powershell
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-encoder-decoder --data output/3dworldsimulator --output output/training/3dws-encoder-decoder --device cpu
```

在支持 CUDA/NCCL 的机器上，运行 `python -m torch.distributed.run --standalone --nproc-per-node=2 -m src.cli train-3dws-encoder-decoder --device cuda` 可启动两个 rank。两个 rank 使用相同的数据和输出路径。

多卡满批可让解码器梯度归约与编码器反传重叠，尾组按全局实有帧数加权。周期性 `grad_norms` 从训练反传中读取归约后、裁剪前的全模型和 `decoder_input.weight` 梯度 L2 范数。不透明度直方图采样首个增强视图的第一帧。

[结构、损失与续训](3dws-autoencoder-reference.md) · [采集点云](../data/world3d.zh-CN.md) · [训练预测器](3dws-predictor.zh-CN.md)
