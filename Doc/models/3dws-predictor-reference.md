# 3DWS 动作条件预测器结构与训练参考

[模型与训练索引](../模型与训练.md)

## 历史、动作与预测查询

`WorldModel(history, actions)` 使用 `[B,8,C,X,Y,Z]` 的历史 latent 和 `[B,2,7]` 的当前动作预测 `[B,C,X,Y,Z]`。每臂条件依次是归一化平移差、归一化旋转差和当前积分区间的夹爪二值目标。通道数和网格取自冻结 Encoder。

八帧历史 latent 经线性投影后，与第九个时刻的可学习查询拼接。每个体素的独立查询宽度为 `dim`，默认有 108 个 384 维查询，供所有样本和预测步骤共用。每层把窗口按 `(T,X,Y,Z)` 展平，使用一组 QKV 和一次 SDPA。每帧可读取本帧和所有过去帧的全部体素，因此查询可以读取 972 个 token，历史只能读取各自的因果前缀。

默认前 10 个注意力头对 Q、K 应用联合时空 RoPE。注意力在旋转前先对 Q、K 全部头的每头 `head_dim` 通道施加 FP32 累加的 `RMSNorm(head_dim, eps=1e-6)`（QK-Norm），保留 RoPE 的相对位置平移不变性。每头的 T、X、Y、Z 依次各分配 `(dim // heads) // 8` 个旋转对，余下通道原样传递。默认每头 32 维，每轴 4 对，`rope_base` 设为 `[32.0, 16.0, 16.0, 4.0]`（依次对应 T、X、Y、Z），使默认 `(9,6,6,3)` 网格下 Z 轴最低频带满跨度旋转角从 `0.063 rad` 提升至 `0.707 rad`（四轴最低频带均处于 `34°–41°` 区间）。最后 `no_rope_heads` 个头在 QK-Norm 后直接做内容匹配，默认 2 个，所有头共用帧级因果掩码。

使用 `world3d_world_model` 配置节和训练命令的 `--config` 覆盖实验参数。默认 12 层、`dim: 384`、`heads: 12`、`ffn_mult: 2` 和 `film_hidden: 96`。注意力与 FFN 使用 Pre-Norm。主干 FFN 和预测头的 SwiGLU 各分支宽度为 `int(dim * ffn_mult)`，默认 768。每个注意力头至少 8 维，且至少保留一个 RoPE 头。

默认第 1、3、5、7、9、11 层在注意力前应用动作 FiLM。六个位姿分量各使用 π、4π、16π 三档 Fourier 频带的正弦与余弦，每臂共 36 维。归一化位移为 0.031 时，最高频带的相位约为 1.56 rad。每臂再拼接两维夹爪目标编码，闭合为 `[1,0]`，张开为 `[0,1]`，双臂合计 76 维。FiLM 通过 `Linear(76, film_hidden) → SiLU → Linear(film_hidden, 2 * dim)` 生成缩放和平移，再广播到整个窗口。末层权重和偏置从零初始化，初始调制为恒等变换。时空查询经 SwiGLU 预测头回到 Encoder 通道数，默认 v17 自编码器为 96 通道，再逐体素使用与 Encoder 相同的 FP32 无仿射 RMSNorm。结果可直接交给对应的 Decoder 或回填历史。

## 两级时序记忆与推理接口

第 2、4、6…层在注意力后、SwiGLU FFN 前加入两级记忆。每层、每体素各有独立的 `dim` 维状态。低级记忆用窗口首帧建立状态并跳过该帧的记忆调制，第 2–8 帧读包含本帧的低级状态，查询读第 8 帧写入后的低级状态。高级记忆用每个窗口的低级末态更新，调制时读取上一窗口的高级状态；每条流的首窗跳过高级调制，直接用该窗低级末态建立高级状态。两级各用独立的 `LayerNorm(dim) → Linear(dim, dim)`，在 FP32 中计算 `write = sigmoid(logit)` 和 `forget = 1 - write`，用关联前缀扫描更新状态（在 `torch.compile(..., dynamic=True)` 路径下对常规与 `tbptt_steps` 范围内步长采用固定轮数无分支索引扫描，避免变步长导致重编译）。低级与高级门控偏置按对数均匀时间尺度初始化（`low_gate` 覆盖 1.5–8 帧，`high_gate` 覆盖 8–64 步），使各通道初始遗忘因子满足 `exp(-1 / tau)`。

低级和高级状态通过严格对称的并联加性 FiLM 直接调制第 2–8 个历史位置和查询。每个记忆 FiLM 分别对源和目标使用独立的 `LayerNorm(dim)` 和 `dim` 维投影，求和后经过 SiLU 和 `2 * dim` 维输出投影（权重按 `0.1 * dim ** -0.5` 初始化）生成各自的缩放与平移增量，最终以 `(1 + scale_low + scale_high) * target + (shift_low + shift_high)` 调制原始目标（首窗仅应用低级增量）。两路投影求和等价于将归一化结果拼接后做一次线性投影。高级状态每窗投影一次，末个低级状态的源投影供最后一帧和查询共用。

`model.forward_step(history, actions, memory=None)` 返回预测和按偶数层顺序排列的 FP32 状态元组，每项形状为 `[B,体素数,dim]`，默认有六项 384 维状态。传回该元组可连续预测，开始新轨迹时使用 `None`。`forward_windows` 接受在批大小之后另带预测步轴的历史和动作，在层内并行处理已知历史的多个窗口，并返回末步状态。

## 四阶段训练、检查点与续训

默认 384 维预测器从第 1 阶段开始训练，四个阶段共用同一份 `encoding_revision: 6` 的 v4 latent 缓存。使用 v17 自编码器检查点运行 `prepare-3dws-world-model` 可从原始点云归档生成该缓存。离线编码支持 `world3d_world_model.encoding_precision`（默认 `fp32`，CUDA 设备可选 `bf16`；在 CUDA 上通过 `_encode_cloud_batch` 先在主机端校验点云再打包为三项字段异步传输，使用 `bf16` 时在缓存 `identity` 中写入 `encoding_precision: "bf16"` 以与 `fp32` manifest 隔离，但落盘分片仍保持 FP32）。阶段迁移与精确续训要求 v16 检查点。推理加载也支持在对应旧 latent 上使用 v15 预测器。

[离线编码与四阶段训练命令](3dws-predictor.zh-CN.md#缓存与四阶段训练)

第 1、2 阶段每块 8 步，采用教师强制并使用真实历史。第 2 阶段默认在前 25% 计划优化步将噪声比例上限从零线性升到 `noise_max: 0.25`，此后保持上限不变（可用 `noise_ramp_steps` 直接指定绝对升温步数，`0` 表示从第 0 步起即满噪）；每步每帧按 Diffusion Forcing 风格独立采样 `σ_{b,t} ∈ [0, ceiling]`，沿时间轴叠加单位方差 AR(1) 相关漂移（`noise_ar_rho: 0.7`，`0` 退化为帧间独立白噪声），标准差按体素通道 RMS 缩放，并在加噪后立即调用 `normalize_latent` 重投影回单位 RMS 流形（全零体素保持为零）。第 3 阶段每块自回归 8 步，第 4 阶段由 `world3d_world_model.stage4_rollout_steps` 设置，默认 16 步。

训练从每个有效连续段的首帧开始，每隔 4 帧创建一条独立流。相邻起始历史分别为第 1–8、5–12、9–16 帧，同一目标可在相邻流中重复监督。每次优化器更新对每条活跃流最多处理一个块。流内目标逐帧读取，新流从真实历史和空记忆开始。默认 `stream_chunks: 4`，因此高级状态最多跨三次优化器更新。常规验证按整流跨度切分，`stream_non_overlapping: true` 时完整流包含历史在内互不重叠。第 3、4 阶段也继承最近八帧预测，直到重置时重新读取真实历史。每块按 `tbptt_steps` 截断反传，默认 8 步。分离计算图后继续传递状态值和预测历史。默认逐层启用 `activation_checkpointing`，验证与推理直接前向。

四个阶段的 `loss` 与 `copy_last` 均报告 FP32 加权半 MSE。每个体素先对通道求半 MSE，权重为 `1 + dynamic_voxel_alpha × RMS_channels(z[t+1] − z[t])`。`dynamic_voxel_alpha` 是有限非负数，默认 `4.0`，设为 `0.0` 时体素等权。帧差来自相邻真实 latent 并停止梯度。每个目标帧按该帧的权重和归一化，再按有效目标等权汇总。相邻帧完全相同时，各体素等权。教师强制基线每步复制最新真实观测，自回归基线在整条流中复制初始历史的最后一帧。自回归续块从活跃流状态取得上一块的最后一个真实目标，用于块首加权。常规验证遵循训练流长度。第 3、4 阶段每个完整 epoch 结束时另在最多八个留出回合的连续段执行开环验证，`long_validation` 给出第 16、32、64 步的误差、复制初始末帧基线与有效样本数。缺少该长度的连续段时，样本数为零，误差为 `null`。

`world3d_world_model` 控制训练默认值。训练预算支持轮数模式（`epochs`）与步数模式（`total_steps` / `--total-steps`，设为正整数时优先于 `epochs`，也允许同时将 `epochs: null`），`warmup_steps` 可覆盖 `warmup_fraction`。`AdamW` 将 2D+ 线性权重与免衰减参数（`query` 嵌入、所有 `bias` 含 `low_gate.bias`/`high_gate.bias` 及全部 `LayerNorm`/`RMSNorm` 缩放）分离。`stage_learning_rate_scales` 将基础学习率缩放为各阶段峰值，每阶段按计划优化器步数独立预热并余弦衰减。`--max-steps` 只限制当前运行的提前停止点。阶段迁移加载上一阶段检查点的 `model` 并新建优化器、EMA（按 `min(decay, (1 + step) / (10 + step))` 从零步预热）和调度器。同阶段用 `--resume latest` 恢复在线权重、AdamW、调度器、随机状态、数据划分、游标和各 rank 的活跃流，要求相同的 world size、优化器参数组与生效的训练日程（步数/轮数模式、`fp32_steps`/`fp32_epochs`、`warmup_steps`/`warmup_fraction`、`noise_ramp_steps`/`noise_ramp_fraction`、`noise_ar_rho` 和 `dynamic_voxel_alpha`）。

余弦段学习率相对峰值的倍率为 `r + (1 - r) * cosine_factor`，其中 `r` 为 `min_lr_ratio`，默认 `0.05`。第 4 阶段默认峰值 `7.5e-5`，终点 `3.75e-6`。从 `fp32_epochs` 或按阶段 `fp32_steps`（非空时优先于 `fp32_epochs`，支持轮中精确按步切入）指定的第一步尾部训练开始，EMA 的每步实际衰减率取常规预热衰减率与 `fp32_ema_decay` 的较小值，沿用已有 EMA 权重和步数。默认上限 `0.99` 对应约 69 个优化器步的半衰期，4 小时预设继承这两个设置。尾部按配置的轮数或步数判断，CPU 全程使用 FP32 时也只在这些轮次/步区间应用上限。

`min_lr_ratio` 和 `fp32_ema_decay` 均支持有限的 `[0, 1]` 数值。生效的学习率下限和 EMA 上限参与精确续训校验。`min_lr_ratio: 0.0` 将余弦衰减终点设为零，`fp32_ema_decay: 1.0` 使用常规 EMA 上限。采用新日程时，第 1 阶段直接启动训练，后续阶段从上一阶段的 v16 检查点用 `--init-from` 开始。

CUDA 默认用 BF16 autocast，参数、优化器和损失为 FP32；`latent_cache_dtype: auto` 同步以 FP16（10-bit 尾数）存储并驻留 latent 缓存，且仅在送入模型前向时将输入转为 BF16，目标与相邻帧差保持 FP16（显式 `bf16` 同理），多卡 DDP 时每卡仅驻留本 rank 训练流所属分片。默认第 4 阶段最后 4 个 epoch 切到完整 FP32 运算（4 小时预设为最后 2,000 次优化器更新），关闭 TF32，按 `stage_microbatch` 直接将微批减半为常规 `batch_size` 的一半（至少为 1 且整除单卡有效批量，显式全 FP32 与 CPU 路径保持原微批）；若派生缓存为半精度（`fp16` 或 `bf16`），进入 FP32 尾部前自动释放半精度驻留显存，并连同所有 FP32 验证直接回退读取 `v4/` 分片中的精确 FP32 真值（经有界 LRU 句柄池与页锁定传输）。`compile: auto` 在具备 Triton 的 CUDA 设备上启用动态形状 `torch.compile(..., dynamic=True)`。单卡训练和验证编译 `forward_windows`/`forward_step`，多卡训练逐个编译 Transformer 块，保留梯度归约所需的反传边界。在 `head_dim` 为 `[16, 256]` 范围内的 2 的幂次时为双方同步启用 `flex_attention` 块稀疏因果掩码（`BlockMask` 在驻留探测之前构建并在 CUDA 非外层编译路径下经独立动态编译调用；常规、第 2 阶段开环与第 3/4 阶段长程验证均走编译与 `flex_attention` 路径）；启用编译时 CUDA 驻留探测额外预留可用显存的 5%（上限 1 GiB）作为编译安全余量，并按各阶段对应微批评估驻留预算（半精度缓存进入 FP32 尾部前释放驻留，故仅按 BF16 阶段探测）。多卡按流分片和全局有效预测目标数汇总梯度。全部流位置齐备且各窗口达到当前阶段长度时，最后一个本地微批的最后一个 TBPTT 段可在反传中提交已就绪的梯度桶。尾组在本地反传结束后提交。通信桶在 latent 驻留探测前分配，其常驻显存计入探测预算。

完整 epoch、`--max-steps` 提前停止及启用的 `validate_every` 周期验证使用 FP32 评估 EMA，`ema_decay: 0` 时评估在线权重。第 1、3、4 阶段按最低的 `validation.loss` 更新 `best.pt`。普通轮内验证触发的权重保存仅限更新 `best.pt`。

第 2 阶段在每个完整 epoch、达到 `total_steps`、`--max-steps` 提前停止以及 `validate_every` 周期验证时额外做 16 步开环验证。用 `seed` 从留出集各连续段的有效起点无放回抽取最多 32 个窗口，所有 epoch 及续训使用同一批窗口。每窗从八帧真实历史和空记忆开始，随后连续回填预测。`validation_open_loop` 在指标文件和训练结果中报告帧差加权半 MSE、逐步计数及复制初始末帧基线，DDP 汇总全局损失和计数。`best.pt` 只按有效的 `validation_open_loop.loss` 创新低时更新，`validation` 继续报告干净教师强制结果。没有完整窗口时开环指标为 `null`，跳过选优。第 2 阶段精确续训要求检查点的 `best_metric` 为 `validation_open_loop.loss`。第 3、4 阶段在轮数模式的每个完整 epoch 末及达到 `total_steps` 时运行 `long_validation`。

`checkpoint_every_epochs` 默认是 `1`（设 `0` 关闭按轮归档），按完整 epoch 原子更新 `last.pt` 与 `epoch_XXXXXX.pt`；`checkpoint_every_steps` 默认是 `0`，设为正整数时按优化器步更新 `last.pt` 并归档 `step_XXXXXX.pt`。步数模式下不强制写 `epoch_XXXXXX.pt`，而在 `checkpoint_every_steps` 和达到 `total_steps` 时归档 `step_XXXXXX.pt`。`last.pt` 保存在线权重、优化器、调度器、各 rank 随机状态和活跃流。`epoch_XXXXXX.pt` 与 `step_XXXXXX.pt` 各自按整数序号只保留最近十份，与 `best.pt` 一样保存参与验证的权重及推理和阶段迁移的元数据。旧 YAML 的步级 `checkpoint_every` 改为 `checkpoint_every_epochs` 或 `checkpoint_every_steps`。

`metrics.jsonl` 中的 `train` 在轮内验证或提前停止时记录当前优化器步的 loss、逐步分量、基线和计数，完整 epoch 则汇总这一轮的所有有效目标。`src.training.world3d.world_model.load_model` 提供推理加载，返回模型的 `encoder_sha256` 对应其训练用 Encoder。逐帧对齐、动作布局及缓存身份见 [动作对齐与 latent 缓存契约](../architecture/world3d-latents.md)。

[当前预测器 CPU 验收](../validation/3dws-predictor.md#v16-真实帧差加权)
### 在线推理编译

调用 `load_model(path, device="cuda", compile_online=True)` 可在支持 Triton 和 FlexAttention 的 CUDA 上按固定输入形状编译在线 `forward_step`。参数默认关闭，CPU 或不满足 FlexAttention 前提时使用原推理路径。调用方可在 `torch.inference_mode()` 和 CUDA BF16 autocast 下执行预热。L4 合成数据上，八步递推中的热态单步中位耗时约 7 ms，初次八步递推约 63 秒，输入形状变化可能触发重新编译。
