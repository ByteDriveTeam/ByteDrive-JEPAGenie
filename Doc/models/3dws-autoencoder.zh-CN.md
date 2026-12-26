# 3DWS 点云自编码器

[文档索引](../../README.zh-CN.md) · [English](3dws-autoencoder.md)

**已采集视角与点云输入。** 3DWS 自编码器读取已完成的 `world3d` 原始回合：输入端使用米制世界坐标 `point_cloud/xyz`、逐点 `uint8` RGB `point_cloud/color` 与回合工作区边界；渲染监督端读取同帧多相机 `rgb`、`depth`、`depth_valid`、`seg_class` 与相机标定（[4 小时采集预设](../../config/world3d-cloth-4h.yaml) 按配置间隔归档全部五路相机）。

**体素占用。** 将叠布任务的单帧点云映射到 48 × 48 × 24 的体素网格，并沿三个坐标轴投影。

![叠布场景的体素占用和三轴正交投影](../media/3dws-cloth-voxel-occupancy.png)

## 模型输入与输出

`PointCloudAutoencoder.encode(xyz, rgb, bounds)` 将打包变长点云按双序 3D 莫顿空间填充曲线逐样本独立序列化并补齐为 32 点局部块，结合基于双序高斯加权矩的无特征分解 10 维局部几何描述符，经四层宽度 `16→16→32→32` 的序列化局部注意力块（含 QK-Norm、3D 连续 RoPE 与多尺度各向同性高斯距离衰减偏置）编码逐点特征；各非空体素内对点特征做均值与最大值池化、各自经过独立 32 维 RMSNorm 拼接后线性投影至 32 维，送入 `32→64→96→128` 稀疏主干和最粗网格的三层 Pre-Norm 残差融合卷积，最后在 latent 投影后做逐体素 RMSNorm。默认输出形状为 `[B,96,6,6,3]`。`decode(latent, bounds)` 接收 `[B,2,3]` 工作区边界张量，经 3D ICNR 初始化的卷积与像素洗牌上采样，从粗到细以 `256→256→128→128` 通道精细化，并逐体素做 `LayerNorm` 后预测四级占用。最细级先选出占用体素，再以两层线性投影对每个选中体素生成 8 个 GS。每帧输出变长米制 Gaussian 字段，包含几何、SH 颜色、语义和 `0.5 + 0.5 * sigmoid(logit)` 不透明度。

最粗网格用全模型共享的 128 维可学习向量与体素位置编码拼接，经填充 MLP 生成空体素特征。三层融合卷积可将占用体素的变化传播至最远三格。

Encoder 将每个视图的点云打包，通过样本前缀偏移和带批索引的体素键严格隔离各样本。序列化量化、局部几何统计、3D RoPE 与多尺度高斯衰减均按各样本最短米制体素边长 `e` 缩放至各向同性坐标，消除非立方工作区下的各向异性畸变并保持等比缩放不变性，且无需 16-NN 邻域搜索或边级检查点重算。

训练和推理都把生成的 GS 送入相机投影，仅为可见配对计算 SH。CUDA 使用 gsplat 的 packed 投影和光栅化，CPU 使用 PyTorch 可微 EWA 参考光栅化器，两个后端统一在 `alpha <= 1e-6` 时将期望深度置零以消除低覆盖边缘噪点。渲染复用解码器的正交 6D 朝向，模型缓存固定网格的体素中心。

## 训练与检查点

启动时校验多视角归档的帧标定、数组形状和 dtype，并在 `output/cache/3dws-view-index` 复用逐归档索引。文件元数据或相机筛选规则改变时重扫相应归档。分布式训练由 rank 0 建立划分并广播，错误信息指向文件及出错的帧和字段。压缩载荷在读取时校验。

训练目标 v16 包含 RGB、深度、语义、四级占用、双视图一致性、覆盖损失和不透明度软边界正则。覆盖损失惩罚漏画有效前景和向背景多画。期望深度回归使用可靠命中像素，日志按类别报告深度覆盖率与命中 MAE。默认前 10% 用真值占用，10%–40% 按帧增加预测网格概率，随后使用预测网格。验证和推理始终使用预测网格。

使用 `train-3dws-encoder-decoder` 从兼具点云与多视角图像的原始归档训练（默认 `render_size: null`，各路相机保持原尺寸）。训练预算支持按轮数（`epochs`）或按优化器步数（`total_steps` / `--total-steps`，优先于 `epochs`，允许同时将 `epochs: null`），两者均可用 `--max-steps` 设置运行期提前停止上限；预热、占用过渡与损失课程分别支持 `warmup_steps`、`gs_grid_schedule.{warmup_steps, full_prediction_steps}` 与 `loss_curriculum.ramp_steps`。`last.pt` 保存完整训练状态，用 `--resume latest` 精确续训。最近十份 `epoch_XXXXXX.pt` / `step_XXXXXX.pt` 和 `best.pt` 保存用于验证的 EMA 权重及元数据。默认每轮保存一次（`checkpoint_every_epochs: 1`，设 `0` 关闭），也可设置 `checkpoint_every_steps` 按步保存 `last.pt` 与 `step_XXXXXX.pt`；步数模式下不强制在轮末触发验证或写 `epoch_XXXXXX.pt`。`best.pt` 依据以最终目标权重计量的最低验证损失更新，选优包含启用的周期验证和 `--max-steps` 停止时的验证。推理和 v4 latent 缓存生成（`encoding_revision: 6`）支持 v17 和 v18 检查点。v17 沿用原尺度，v18 按世界 XYZ 对旋转后的高斯做协方差变换。精确续训要求 v18 检查点、v16 训练目标及匹配的训练配置。`cameras_per_step > 0` 时，每帧在读盘前确定性抽取相机，两份增强视图共用该子集。验证及 `cameras_per_step: 0` 使用全部可用相机。

CUDA 默认使用 BF16 autocast，几何、6D 旋转正交化与损失使用 FP32。CPU 使用 FP32。学习率在计划优化器更新步数的前 5% 预热，随后余弦衰减至峰值的 5%（`min_lr_ratio: 0.05`）。可用 YAML 中每 rank 的 `accumulation_steps` 增大有效批量。训练默认打乱每回合的 64 帧块，再混洗每组 8 块内的帧。每 rank 有 4 个持久 worker，各预取 2 批。设 `num_workers: 0` 可同步加载，用 `validation_num_workers` 覆盖验证进程数（默认 `null` 时上限为 `min(2, num_workers)`），设 `prefetch_validation: true` 在首个训练批后预启动首轮验证迭代器，新训练可设 `shuffle_mode: global` 做全局置换。可选运行时开关（`packed_gaussians`、`sparse_depthwise_backend`、`point_qk_backend`、`gaussian_feature_backend`、`ssim_backend`）默认均为保守的 `false`/`torch`，不支持的设备自动回退 PyTorch，且允许在续训时调整。[训练依赖](../usage/setup.zh-CN.md#训练依赖) · [默认配置](../../config/default.yaml)

验证使用 FP32。CUDA BF16 运行期间，训练和验证中的 FP32 算子遵循进程现有的 TF32 设置。CUDA 配置为 `precision: fp32` 时，训练和验证均关闭 TF32。

单卡 CUDA 四小时训练可传入 `--config config/world3d-train-4h.yaml`，使用微批 2、累积 16 及高斯打包、Triton 和 CUDA 后端。[L4 训练对照](../performance/world3d.md#cuda-训练预设对照)

```powershell
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-encoder-decoder --data output/3dworldsimulator --output output/training/3dws-encoder-decoder --device cpu
```

在支持 CUDA/NCCL 的机器上，运行 `python -m torch.distributed.run --standalone --nproc-per-node=2 -m src.cli train-3dws-encoder-decoder --device cuda` 可启动两个 rank。两个 rank 使用相同的数据和输出路径。

多卡满批可让解码器梯度归约与编码器反传重叠，尾组按全局实有帧数加权。周期性 `grad_norms` 从训练反传中读取归约后、裁剪前的全模型和 `decoder_input.weight` 梯度 L2 范数。日志记录每帧平均生成体素数和 GS 数。

[结构、损失与续训](3dws-autoencoder-reference.md) · [采集点云](../data/world3d.zh-CN.md) · [训练预测器](3dws-predictor.zh-CN.md)
