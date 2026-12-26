# 3DWS 动作条件预测器

[文档索引](../../README.zh-CN.md) · [English](3dws-predictor.md)

## 输入与预测

预测器读取连续八帧 latent，以及用相邻双臂命令构造的一组 `[B,2,7]` 动作条件，在冻结 Encoder 的网格上预测下一帧 latent。每臂输入六维归一化位姿差和当前积分区间的夹爪二值目标。准备数据要求连续等间隔的点云帧和同一源时间轴上的有效动作。深度点云应设 `world3d.point_cloud.depth_every: 1`，也可使用 `geometry`，两者都需保留 `robot/` 数组。

预测器默认使用 384 维特征和 12 个 32 维注意力头，注意力在旋转前先对 Q、K 施加逐头 FP32 累加的 RMSNorm（QK-Norm），其中 10 个头使用按 T、X、Y、Z 分轴基数 `[32.0, 16.0, 16.0, 4.0]` 配置的联合时空 RoPE，2 个头直接做内容匹配。每帧可读取本帧和过去帧的全部体素；在具备 Triton 的 CUDA 上自动编译并启用 `flex_attention` 块稀疏因果掩码。可用 `--config` 覆盖 `world3d_world_model` 下的 `dim`、`heads`、`ffn_mult`、`film_hidden`、`no_rope_heads` 和 `rope_base`。

预测器使用 π、4π、16π 三档 Fourier 频带编码位姿差，并在偶数层使用两级时序记忆，两级状态均由首个实际输入初始化，门控偏置按对数均匀多时间尺度初始化（低级 1.5–8 帧、高级 8–64 步）。窗口首帧跳过记忆调制，每条流的首窗跳过高级调制，低级与高级记忆以严格对称的并联加性 FiLM 直接调制第 2–8 帧与查询。预测头投影后做逐体素 RMSNorm，使用默认 v17 自编码器时输出 96 通道。`forward_step` 返回预测和可传给下一步的记忆，新流起始时传入 `None`。已知历史的多个窗口可用 `forward_windows` 处理。

[帧时间与动作对齐](../architecture/world3d-latents.md#动作与观测时间轴)

## 缓存与四阶段训练

预测器从第 1 阶段开始训练，使用 `encoding_revision: 6` 的 v4 latent manifest。使用原始回合与 v17 自编码器检查点运行 `prepare-3dws-world-model` 可生成该 manifest。离线编码默认 `encoding_precision: fp32`，在 CUDA 上可选 `bf16`（分片仍保存为 FP32，但 manifest 身份字段独立区分）。第 1、2 阶段用教师强制，第 2 阶段在历史帧上注入逐帧独立采样强度与 AR(1) 时间相关漂移的噪声并重归一化回单位 RMS 流形。第 3、4 阶段在块间继承高级记忆、最近八帧预测和上一块最后一帧真实 latent。

四个阶段都按相邻真实 latent 的逐体素通道 RMS 差值对半 MSE 加权，每帧除以体素权重之和。`dynamic_voxel_alpha` 默认为 `4.0`，设为 `0.0` 时体素等权。模型误差和复制末帧基线使用同一组权重。

准备命令在 manifest 同级目录下构建连续缓存。已有 v4 manifest 在首次训练时自动打包。`latent_cache_dtype: auto` 在 CUDA BF16 训练下以 FP16 存储和驻留（半字节占位），在 FP32 验证及阶段 4 `fp32_epochs` 退火期间自动回退读取 `v4/` 原始 FP32 分片。`world3d_world_model.latent_residency: auto` 先校验 CUDA 训练预算，再检查物理内存，最后使用只读映射。`host` 从 RAM 开始检查，`mmap` 直接使用映射。训练结果的 `latent_io` 记录实际驻留层级、数据大小与 `fp32_source`。[缓存契约](../architecture/world3d-latents.md)

将缓存准备命令返回的 manifest 路径传给 `train-3dws-world-model --stage 1`。四个阶段的独立训练流每隔 4 帧启动，首段历史依次为第 1–8、5–12、9–16 帧。各流逐帧预测，同一目标帧可以出现在相邻流中。每次优化器更新为每条活跃流处理一个块，第 1–3 阶段每块 8 步，第 4 阶段默认每块 16 步。默认每条流连续四块，分别覆盖最多 32 或 64 个预测步。默认每 8 个预测步截断反传，并启用激活检查点。第 3、4 阶段在每轮结束时报告留出数据第 16、32、64 步的误差和有效样本数。[`world3d_world_model`](../../config/default.yaml)

每个阶段独立预热并余弦衰减，默认峰值依次为 `3e-4`、`3e-4`、`1.5e-4` 和 `7.5e-5`。训练预算支持按轮数（`epochs`）或按优化器步数（`total_steps` / `--total-steps`，优先于 `epochs`，允许 `epochs: null`），并支持 `warmup_steps`、`noise_ramp_steps` 与按阶段 `fp32_steps`（替代 `fp32_epochs`，支持轮中精确切入 FP32 尾部）。`last.pt` 保存完整训练状态，供 `--resume latest` 精确续训。最近十份 `epoch_XXXXXX.pt` / `step_XXXXXX.pt` 和 `best.pt` 保存推理与阶段迁移所需的权重和元数据。默认每轮保存一次（`checkpoint_every_epochs: 1`，设 `0` 关闭），也可设 `checkpoint_every_steps` 按步保存 `last.pt` 与 `step_XXXXXX.pt`。第 2 阶段在轮末、达到 `total_steps`、`--max-steps` 停止及 `validate_every` 周期验证时，均在最多 32 个固定留出窗口上做 16 步开环验证，按最低的 `validation_open_loop.loss` 保存 `best.pt`，并在 `validation` 中记录干净教师强制损失。留出集没有完整窗口时，仍保存常规检查点。第 1、3、4 阶段按最低的 `validation.loss` 选优，包含启用的周期验证和 `--max-steps` 停止时的验证。第 3、4 阶段在轮数模式每轮末和达到 `total_steps` 时报告 16、32、64 步开环指标。

`min_lr_ratio: 0.05` 将各阶段的余弦终点设为各自峰值的 5%，第 4 阶段默认下限为 `3.75e-6`。在 `fp32_epochs` 或 `fp32_steps` 指定的尾部区间，`fp32_ema_decay: 0.99` 限制 EMA 衰减率，使验证权重更快跟踪近期更新。第 4 阶段默认使用最后四轮，4 小时预设使用最后 2,000 次优化器更新。[调度与续训兼容性](3dws-predictor-reference.md#四阶段训练检查点与续训)

检查点的推理权重来自验证时使用的 EMA。用 `--resume latest` 恢复当前阶段的在线权重、优化器、随机状态及活跃流。下一阶段用 `--init-from` 继承上阶段保存的推理权重，并沿用同一 manifest 和架构。阶段迁移和精确续训要求 v16 检查点。精确续训校验训练流起点步长和 `dynamic_voxel_alpha`，阶段 2 还校验选优规则。旧训练调度的 v16 权重可用于推理或阶段迁移。推理加载也支持在匹配的 v15 自编码器 latent 上使用 v15 预测器。

以下示例读取四小时叠布预设产出的回合。使用其他采集结果时，将 `$data` 改为相应的原始回合目录。

```powershell
$data = 'datasets_output/world3d-cloth-4h'
$encoder = 'path/to/encoder/best.pt'  # 改为自编码器检查点路径
$manifest = (.\.venv\Scripts\python.exe -B -m src.cli prepare-3dws-world-model --data $data --encoder-checkpoint $encoder | ConvertFrom-Json).manifest
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-world-model --stage 1 --manifest $manifest --output output/training/3dws/stage1
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-world-model --stage 2 --manifest $manifest --init-from output/training/3dws/stage1/last.pt --output output/training/3dws/stage2
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-world-model --stage 3 --manifest $manifest --init-from output/training/3dws/stage2/best.pt --output output/training/3dws/stage3
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-world-model --stage 4 --manifest $manifest --init-from output/training/3dws/stage3/last.pt --output output/training/3dws/stage4
```

在支持 CUDA/NCCL 的机器上，运行 `python -m torch.distributed.run --standalone --nproc-per-node=2 -m src.cli train-3dws-world-model --stage 1 --manifest $manifest --device cuda` 可用两个 rank 训练 Stage 1。批量和累积步数按 rank 配置。

多卡满组在最后一个 TBPTT 段反传期间即可提交已就绪的梯度。尾组在本地反传结束后归约。两条路径均按全局实有预测目标数加权。启用编译时，多卡训练按 Transformer 块编译，让梯度可以在其余块反传时进入归约。

[训练细节与记忆接口](3dws-predictor-reference.md) · [训练自编码器](3dws-autoencoder.zh-CN.md) · [CPU 验收记录](../validation/3dws-predictor.md#阶段-2-开环选优)
