# ByteDrive-Robotic 三视角 3D 视觉技术参考

[模型与训练索引](../模型与训练.md) · [使用指南](robotic-vision.zh-CN.md)

## 数据契约与主项目复用

通过 `collector_root` 复用 ByteDrive-JEPAGenie 的已完成 `world3d` 紧凑 v3 回合。训练与验证的数据切分、固定步长抽帧和采样策略完全复用主项目共享接口（`data.world3d.split_episode_groups`、`data.world3d.stride_episode_entries`、`src.training.episode_sampling.EpisodeFrameOrder`）：按任务与回合种子确定性划分（允许 `training.validation_fraction: 0` 或单身份归档训练，此时验证集留空），可选 `training.frame_stride` 同步切片 `frames` 与 `frame_cameras`（默认 `1`），训练期默认采用 `shuffle_mode: episode_blocks`（64 帧连续块、8 块缓冲混洗，可选 `global`）并使用与 3DWS 一致的 0 起始轮次种子偏移（第 1 轮对应 `seed + 0`）。样本要求同一源帧的融合 XYZ/RGB 点云及五路标准相机（`wrist_left`、`wrist_right`、`overhead`、`front_left`、`front_right`）的 `rgb`、`depth`、`depth_valid`、`seg_class` 和标定。同帧其他提供四个模态及标定的相机也参与 GS 监督。同一帧可包含不同原始分辨率的相机，归档读取按每路原尺寸和标定配对。

归档和 3DWS 模块在与 `collector_root` 对应的私有 Python 命名空间中加载（`robotic_vision/collector.py`）。宿主进程可继续使用自己的顶层 `config`、`data` 和 `src`，子项目配置通过 `robotic_vision.config` 访问。

帧键使用采集器的 `{frame:08d}` 格式，发现归档时按数值帧号排序，超过 8 位的帧号同样按数值排列。恢复已保存划分时按帧号核对相机列表，并沿用检查点保存的帧顺序。

训练和验证复用 `ByteDrive-Robotic/output/cache/archive-index` 下的逐归档索引。修改文件后重扫该归档，`check-data` 每次重检并更新索引。检查使用编码包头确认数组形状和 dtype，压缩载荷在读取时校验。缺模态帧继续计数并跳过，归档损坏或数组契约错误会报告文件、帧及字段。

每个 worker 共用一套归档句柄。编码原图和缩放后的渲染监督来自同一次 RGB 解码，同帧只读取一次标定。句柄上限由 `training.open_files_per_worker` 控制。

归档内参以整数像素中心记录，读取器转换为以 `(0.5, 0.5)` 表示左上像素中心的内参。归档 OpenGL 相机到世界位姿转换成 OpenCV 世界到相机变换。工作区与轴向深度均为米。DINO 以原尺寸 RGB 和原始尺度的内参按分辨率组运行单次前向，仅保留完全落在原图内的 16×16 patch，特征中心为 8、24、40… px。训练和推理在各视角原生特征图采样。原图内超出最外特征中心的坐标取最近中心，原图外坐标由掩码屏蔽。GS 监督复用主项目的 `ViewCloudFrames`，默认 `training.render_size: null`。各路保持原尺寸与原尺度内参，按尺寸组光栅化，逐帧合并各组的真实像素统计。

## 模型结构与接口

`VisionModel.encode(rgb, K, world_to_camera, near_far, bounds)` 接收按左腕、右腕、顶视排列的三个 `[B,3,H,W]` 浮点 RGB 张量，值域为 `[0,1]`，各路高宽可不同。标定形状分别为 `[B,3,3,3]`、`[B,3,4,4]`、`[B,3,2]`，工作区形状为 `[B,2,3]`。输出为逐体素无仿射 RMSNorm（`eps=1e-5`）之后的 FP32 Level 3 特征 `[B,256,12,12,6]`，也用于 Decoder。每轮注意力的偏移和权重投影共用按通道归一化的查询，残差路径传递原始查询。初始化时使用 `robotic_vision.config.load_config()`。训练后通过检查点的 `model` 字段加载 `model.volume` 的 EMA 权重。

可以在推理前用 `.half()` 或 `.to(torch.bfloat16)` 转换模型权重。体素中心、DINO 图像均值和标准差会在目标设备上以 FP32 重建。相机投影、LayerNorm 计算、Level 3 输出和 GS 参数化也使用 FP32。传入的相机标定和工作区应保留 FP32，梯度关闭的推理由调用方使用 `torch.no_grad()` 或 `torch.inference_mode()`。

| Level | XYZ 尺寸 | 特征通道 | 模型路径 |
| --- | --- | --- | --- |
| 1 | 48×48×24 | 128 | 解码器高分辨率特征和稀疏 GS |
| 2 | 24×24×12 | 192 | 三轮标定查询，每轮 3 层 3D ConvNeXt |
| 3 | 12×12×6 | 256 | 一次压缩后的 6 层 3D ConvNeXt，输出给控制模型和解码器 |

每个查询在每轮预测 4 头 × 3 相机 × 4 点的二维偏移和基础分数。偏移经 tanh 后按 `model.offset_fractions` 与各路短边相乘，默认双腕每轴上限 32 px，顶视上限 35.07 px。四向采样的初始偏移为上限的四分之一。每头在三路共 12 个候选点上联合做 softmax。三轮共用从标定计算的相机中心、朝向、世界坐标视线和归一化对数轴向深度。每个采样点的图像特征投影与查询、几何投影做缩放点积，在 softmax 前加入注意力分数。

### 可选 Triton CUDA 后端

- `model.attention_backend`：默认 `torch`；可选 `cuda`（通过 `robotic_vision/attention_cuda.py` 的 `aggregate_values` 融合采样后加权聚合）或 `cuda_fused`（通过 `robotic_vision/attention_sampling_cuda.py` 的 `sample_weighted_values` 融合双线性采样与加权归约，键向量仍按采样位置读取）。当张量不在 CUDA、通道数超过 128 或批量/体素为空时自动回退到 `torch`。
- `supervision.ssim_backend`（`torch` / `cuda`）与 `supervision.gaussian_feature_backend`（`torch` / `triton`）：透传至主项目 `src/model/world3d/encoder_decoder` 的对应可选算子。
- `supervision.gaussian_covariance_backend: triton`：支持 Triton 的 CUDA 设备对各向异性工作区中的高斯直接计算 FP32 上三角协方差及梯度。默认 `torch`。
- `model.compile_encoder: true`：在支持 Triton 的 CUDA 设备按输入形状编译体素编码器。默认关闭。训练和验证中，小于配置批大小的尾批或分辨率子组使用 eager，继续处理全部样本。首次使用或切换完整批的形状时会产生编译开销。
- `model.dino_weight_dtype: bf16`：在 CUDA 上以 BF16 常驻冻结的 DINO 权重，训练和验证入口会校验设备能力。直接构造模型时通过 `VisionModel(settings, device="cuda")` 启用。默认为 FP32，BF16 使用独立的特征缓存命名空间。

第三轮 Level 2 用单层卷积直接预测每个体素的 8 个子体素 logit，经 3D PixelShuffle 得到独立的 Level 1 辅助 Occ。Decoder 只接收 Level 3 特征并逐级上采样。每级使用 3D ICNR 初始化的卷积、PixelShuffle 和 GELU，再执行两层 3D ConvNeXt。每级的输出做逐体素通道 LayerNorm，供 Occ 头和后续解码使用。完整前向按 Level 3、Level 2、Level 1、辅助 Level 1 返回四组 logits。最终 Level 1 筛选体素后，GS head 在每个已选体素生成 8 个一阶球谐、四类前景语义的 Gaussian。

`VolumeModel._gaussians`、`decode` 与 `forward` 均支持 `packed_gaussians=True`，复用主项目 `PackedGaussianGrid` 按设备帧索引组织批量高斯；`collector_root` 中的主项目未提供 `PackedGaussianGrid` 时明确报错。

## 训练、预取、缓存与产物

子项目 `robotic_vision/rendering.py` 直接调用主项目 `renderer.render_gaussian_group`（按分辨率分组并保留空帧零梯度路径）或 `losses.reconstruction_terms` 的 `PackedGaussianGrid` 渲染路径，不再在子项目内重复维护独立的 `gsplat` 批光栅化实现。

- 默认每微批 2 帧、累积 4 次，按更新实际包含的帧数平均梯度，末尾不足 8 帧仍执行更新。
- 数据加载支持 `training.prefetch_batches`（默认 `2`）、`training.validation_num_workers`（默认 `null`，沿用 `num_workers`）与 `training.prefetch_validation`（默认 `false`，复用主项目 `src.training.validation_prefetch.prefetch_first_validation` 在首个训练批到达后提前启动首轮验证持久迭代器）。
- 每 50 次优化更新写入 `steps.jsonl`，每 500 次更新及轮数模式的每轮训练阶段完成时更新 `last.pt`。可用 `training.log_every` 与 `training.checkpoint_every` 调整，设为 `0` 关闭。
- 训练预算支持轮数模式（`training.epochs`）与步数模式（`training.total_steps` / `--total-steps`，设为正整数时优先于 `epochs`，也允许同时将 `epochs: null`），并支持运行期提前停止上限 `training.max_steps` / `--max-steps`；支持 `training.warmup_steps`、`supervision.gs_grid_schedule.{warmup_steps, full_prediction_steps}`、`supervision.loss_curriculum.ramp_steps` 覆盖对应比例。
- 支持 `training.validate_every`（按优化器步周期验证并更新 `best.pt`）、`training.checkpoint_every_epochs`（设 `0` 关闭按轮归档）与 `training.checkpoint_every_steps`（正整数按优化器步保存 `last.pt` 并归档最近 10 份 `step_XXXXXX.pt`）。步数模式下仅在 `checkpoint_every_steps` 和达到 `total_steps` 时归档 `step_XXXXXX.pt`，不强制生成 `epoch_XXXXXX.pt`。
- 训练的三路编码 RGB 共用一个 `[0.8, 1.2]` 亮度增益，再乘各视角各通道的 `[0.95, 1.05]` 独立增益，每帧以 20% 概率屏蔽一只随机腕部相机。GS 监督与验证不使用增强。
- `training.dino_cache_dir` 默认关闭。`DinoCache.encode_missing` 仅在缓存未命中时调用预处理生成 RGB 输入，并将新编码张量转为连续内存布局以匹配命中张量内核路径。在亮度和颜色增益均为 0 时，训练与同精度验证共享缓存，同时保留两次随机数抽取以确保腕部 dropout 随机流一致。
- `training.precision`（`fp32` / `bf16`）同时用于 CUDA 训练与逐轮验证；独立验证可通过 `--precision` 覆盖，并可通过 `--num-workers` 覆盖验证 DataLoader 进程数。
- 新训练使用 v8 权重与训练目标版本 3，复用主项目 3DWS v18 的世界三轴缩放协方差。16 px DINO 特征以格式 5 独立缓存。`AdamW` 复用主项目 `src.training.optimizer.adamw_param_groups`，分离 2D+ 权重与免衰减参数（`query`、所有 `bias` 含注意力采样偏移和 GS 不透明度/八分区偏置，以及全部 `LayerNorm`/`FP32LayerNorm` 权重）。已有训练目标版本 2 的 v8 检查点可继续推理与验证，但续训需在新目录重新开始。
- 单个 Gaussian 不透明度为 `0.5 + 0.5 * sigmoid(logit)`，默认初值 `0.52`，软边界 `[0.505, 0.999]` 在 logit 空间以权重 `0.001` 惩罚越界平方。

## 迁移、扩训与指标口径

- 验证集为空（`training.validation_fraction: 0` 或仅含单个任务/种子身份）时跳过逐轮验证，日志 `validation` 记为 `null`，不发布 `best.pt`。
- 续训契约 `_resume_settings` 排除运行路径（`data`、`output`、`collector_root`、`dino_weights`）以及以下运行时选项，调整它们不阻断恢复：`epochs`、`total_steps`、`max_steps`、`validate_every`、`num_workers`、`validation_num_workers`、`prefetch_validation`、`prefetch_batches`、`open_files_per_worker`、`log_every`、`checkpoint_every`、`checkpoint_every_epochs`、`checkpoint_every_steps`、`packed_gaussians`、`dino_cache_dir`、`shuffle_mode`、`shuffle_block_frames`、`shuffle_buffer_blocks`、`model.attention_backend`、`model.compile_encoder`、`supervision.ssim_backend`、`supervision.gaussian_feature_backend`、`supervision.gaussian_covariance_backend`。新训练将冻结的 `sampling` 策略写入检查点，续训沿用检查点内保存的 `sampling` 以保证游标精确恢复；不含 `sampling` 的旧版 v8 检查点回退至保留的 `_LegacyFrameOrder` 并默认补齐 `frame_stride: 1`。`frame_stride` 变更会拒绝续训。续训不允许在轮数模式与步数模式间切换；被 `*_steps` 覆盖的对应比例字段不阻断恢复。冻结权重精度参与 DINO 身份校验，续训使用检查点记录的精度。

学习率复用主项目 3DWS 预测器的预热及余弦调度，`training.min_lr_ratio` 默认 `0.05`，两组 `AdamW` 参数共享同一学习率日程与下限。轮数模式延长 `epochs` 或步数模式延长 `total_steps` 时均保留首次计划优化步数，后续步数在 LR 下限训练；已移除缺少 `min_lr_ratio` 或 `schedule_total_steps` 的旧版参数兼容分支。`validate` 默认读取保存的验证划分（按检查点 `frame_stride` 抽帧匹配）；无已保存验证回合的检查点须显式传入外部 `--data DIR`。迁移数据后使用 `--data DIR --saved-split` 匹配原验证回合，只传 `--data DIR` 则评估全部合格回合。

`metrics.jsonl` 的新行及独立验证报告标记为 `metrics_version: 3`。占用指标按头累计 TP、FP、FN 后计算 `precision`、`recall` 和 `iou`（分母为零时报告 `0`）：

| 指标前缀 | 对应输出 |
| --- | --- |
| `occupancy_decoder_level3_*` | Decoder Level 3 |
| `occupancy_decoder_level2_*` | Decoder Level 2 |
| `occupancy_decoder_level1_*` | 最细 Decoder Level 1，预测 GS 选格使用这一头 |
| `occupancy_encoder_aux_level1_*` | Encoder 第三轮的 Level 1 辅助头 |

比较训练与验证重建损失时使用 `reconstruction_total`（按固定 `loss_weights` 加权 `rgb`、`depth`、`coverage`、`seg`、`occupancy`）；`training.total` 包含 `opacity_bounds` 和课程缩放，`validation.total` 为固定权重评估目标和 `best.pt` 选优依据。

[验收记录](../validation/robotic-vision.md)
