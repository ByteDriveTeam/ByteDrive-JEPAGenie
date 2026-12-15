# 3DWS 点云自编码器结构与训练参考

[模型与训练索引](../模型与训练.md)

## 点云输入与体素编码

3DWS 和 MeanFlow 使用独立训练入口。3DWS 读取已完成的原始 v3 回合，仅使用同一采样帧中的 `point_cloud/xyz` 和 `point_cloud/color`。XYZ 为米制世界坐标，RGB 为逐点 `uint8`。归档工作区逐轴映射到 `[-1,1]`，最大边界点归入末端体素。模型入口 `PointCloudAutoencoder.encode(xyz, rgb, bounds)` 按样本接收 `[N,3]` 变长点云及 `[2,3]` 边界；三个参数均为等长批序列。

点云前端采用基于 3D 空间填充曲线（莫顿码）的序列化局部注意力，彻底替代 16-NN 邻域搜索与逐边卷积重算。每个样本的点云按所在样本的最短米制体素边长 `e = min((upper - lower) / grid_size)` 缩放到各向同性坐标，使三轴物理尺度一致并在工作区等比缩放下保持不变。前端交替使用两套莫顿序列化顺序：Order 0 按量化精度 `0.25e`（对应默认体素约 `2.8 mm`）编码 `(qx, qy, qz)`，Order 1 按偏置 `21`（错开各级八叉树边界）并轮换轴顺序编码 `(qy+21, qz+21, qx+21)`；每个样本独立向上取整补齐至 `P = 32` 点块，批内不同样本绝不混块。补齐槽清零且注意力键掩码置 `-inf`，保证打包批次与逐样本编码的前反向等价。

基于双序块内各向同性高斯加权一/二阶矩（无特征分解），直接提取 10 维局部几何描述符：局部质心偏移（3 维）、按迹归一化的局部 `3×3` 协方差上三角（6 维）与局部尺度 `log1p(trace)`（1 维），与归一化 RGB、工作区坐标、体素内局部坐标和 24 维 Fourier 位置编码拼接（共 43 维）后投影至 16 维。随后四层 `SerializedPointBlock` 按宽度 `16、16、32、32`（头数 `2、2、4、4`，每头 `8` 维）与序列化顺序 `0、1、0、1` 交替执行，第 2 块之后线性升宽至 32 维。每块采用 Pre-Norm 结构、QK-Norm、前 6 维 3D 连续 RoPE、固定多尺度各向同性高斯距离衰减偏置（`H=2` 对应特征半径 `0.75e, 2.0e`；`H=4` 对应 `0.5e, 1.0e, 2.0e, 4.0e`）与 `2×` 宽度的 `GELU` FFN，直接调用 PyTorch 原生 `scaled_dot_product_attention`。

各非空体素对落在本体素内的 32 维点特征分别做逐通道均值与最大值归约，两路各经独立的 32 维 FP32 累加可学习 `RMSNorm`（`eps=1e-5`）归一化拼接为 64 维，再经线性层投影到 32 维送入 `32→64→96→128` 稀疏 ConvNeXt。每个视图在每一级按当前打包体素键构建一次执行描述：常规网格预算（64M 元素）内直接采用零同步的散射-稠密深度 `conv3d`-聚集等价执行，超大网格退回按点对预算分块的稀疏规则表，同级块共用。三次核和步长均为 2 的稀疏下采样通过槽位 `index_copy` 与单次线性投影生成非空父体素，将默认 `48×48×24` 网格压到 `6×6×3`。先将零初始化的共享 128 维可学习向量与位置编码拼接，通过填充 MLP 为整个最粗网格生成位置相关的特征，再写入非空体素的实际特征。全空点云复用同一填充网格。融合前，同一位置的空体素特征与帧内容无关。三层 Pre-Norm 融合块（逐体素 `LayerNorm` → `GELU` → 1 格零填充 `3×3×3` 卷积 + 残差）对齐非空与填充体素尺度，并将局部特征传播至最远三格。

`1×1×1` 投影后，沿各体素自身的通道做 FP32 RMSNorm。它使用 `eps=1e-5` 和无仿射参数，分母为通道平方均值加 epsilon 后的平方根。零向量保持为零并具有有限梯度，常规幅值的向量被缩放至接近单位 RMS。`world3d_encoder_decoder.latent_channels` 设置通道数，默认为 96。

## Gaussian 解码与多视角 3DGS 渲染监督

`decode(latent, bounds)` 接收 latent（默认形状 `[B,96,6,6,3]`）和每个样本的米制工作区边界 `[B,2,3]`，经三次应用 3D ICNR 初始化（子核 Kaiming 正态初始化并按 `repeat_interleave(8)` 复制、零偏置）的 `1×1×1` 卷积与 3D 像素洗牌预测四级占用。Decoder 的四级特征通道从粗到细为 `256→256→128→128`，各级 `DenseBlock` 精细化后执行逐体素 `LayerNorm`，将结果送入本级占用头和后续上采样层。各层 logits 依次对应 `6×6×3`、`12×12×6`、`24×24×12` 和 `48×48×24`，大于零判为占用。

最细级归一化特征进入逐体素 GS MLP，依次执行 `1×1×1` 卷积（128→128）、GELU 和 `1×1×1` 卷积（128→`K×G`）。两层卷积在 `[B,C,X,Y,Z]` 上完成，再把输出整理为 `[B,X,Y,Z,K,G]`。两层沿用原 GS 投影的精度策略，在自动混合精度训练下使用 FP32 权重和输入。各 Gaussian 字段采用 `[B,X,Y,Z,K,...]`，其中 `K` 为 `gaussians_per_voxel`（默认 `32`），每 Gaussian 默认预测 `29` 通道（`3 + 3 + 6 + 1 + 3*(sh_degree+1)^2 + semantic_classes`，默认 `sh_degree: 1` 即 12 维球谐系数、`semantic_classes: 4`）：`center` 是米制世界坐标，`scale` 是三个独立局部轴的米制标准差（均由 `0.05e + 0.70e * sigmoid` 给出），`rotation` 是经二次 Gram-Schmidt 正交化后的世界系 6D 朝向 `[...,6]`（旋转矩阵前两列按列展开，与 `robot/cartesian_action` 一致）。用 `rotation_matrix` 构造的局部轴矩阵 `R`（`b₃ = b₁ × b₂`）和尺度 `s` 直接构成世界系协方差 `R diag(s²) Rᵀ`。不透明度采用平移缩放并截断：`((1 + 2 * opacity_margin) * sigmoid(raw) - opacity_margin).clamp(0, 1)`（默认 `opacity_margin: 0.05`），输出精确闭区间 `[0, 1]`，并将 `splat_head` 不透明度偏置初始化为对应 `opacity_init: 0.05`，避免冷启动全量不透明墙或被光栅化器预剔除。训练反向通过 STE 使用未截断曲线的梯度。`color` 为 `[(sh_degree+1)^2, 3]` 球谐系数，按观察方向求值后经 `sigmoid` 落入 `[0, 1]`；`semantic` 对四类跨任务前景语义（`1=table`、`2=left_arm`、`3=right_arm`、`4=object`）做 `softmax`，与渲染背景概率 `1 - alpha` 共同组成 `[1 - alpha, P_1..P_4]` 精确概率单纯形。

设实际体素边长为 `d = (upper - lower) / grid_size`，尺度基准 `e = min(d)` 对三个局部轴共用。三轴标准差均独立在 `0.05e` 至 `0.75e` 范围内参数化，不再施加强行对称或人工厚度上限。默认工作区的三轴体素边长约为 `12.08、11.25、12.92 mm`，因此 `e = 11.25 mm`。

| 阶段与执行方向 | 每级 ConvNeXt 块数 | 每级深度卷积核边长 | 每级点卷积扩展倍率 |
| --- | --- | --- | --- |
| Encoder 从高到低 | 1、1、4、1 | 7、7、3、3 | 2、2、4、4 |
| Decoder 从低到高 | 2、4、3、2 | 3、3、7、7 | 4、4、2、2 |

Decoder 的各级块在该级上采样之后、逐体素 `LayerNorm` 与占用预测之前执行。最高级输出按预测体素索引，每个 Gaussian 的中心可在该体素和相邻 26 格组成的 `3×3×3` 区域内连续移动。边缘区域限于工作区，正负方向分别按可达距离映射。

每个点云生成两份独立遮蔽和加噪视图（`augmented_view` 保持均匀随机遮蔽与加噪），分别通过编码器产出干净 `latent`，在解码前于 FP32 下调用 `perturb_latent` 对送入解码器的叶节点副本按样本以概率 `latent_noise_prob`（默认 `0.75`，其余 `25%` 保持严格干净恒等映射）独立采样 $\sigma \sim \text{Uniform}(0, \text{latent\_noise\_max})$（默认 `0.15`）并按分离体素 RMS 尺度注入各向同性高斯噪声、随后经 `normalize_latent` 投回单位 RMS 球面，再完成视角内解码与反向并经重参数化将梯度汇总至编码器（`latent_noise_max: 0` 或 `latent_noise_prob: 0` 关闭；验证期始终不加噪保持确定性评估；两份增强视图共享同一组训练相机）。`render_gaussians` 按 `opacity > 0` 统一过滤活跃 Gaussian。CUDA 使用 gsplat 的 `fully_fused_projection(packed=True)` 得到通过视锥剔除的相机和 Gaussian 索引，以同一投影结果完成 tile 相交及像素光栅化。RGB 保留项目的 SH 公式与 sigmoid，和语义、累计深度一起渲染。累计深度在 `alpha > 1e-6` 像素处除以 `alpha.clamp_min(1e-6)` 得到期望深度，低于或等于 `1e-6` 时统一置零以消除低覆盖边缘极值噪点（gsplat 与 CPU 参考光栅化器保持同一阈值）。CPU 参考光栅化器在投影屏幕覆盖筛选后计算 SH。几何及光栅化使用 FP32。解码器已经正交化的 6D 朝向以两轴叉积补齐第三轴。编码端最粗网格和解码端最细网格的中心缓冲区独立于检查点。训练在过滤前，将干净点云最高分辨率占用体素的渲染输入不透明度提升至至少 `2.5 / 255`，反传对解码不透明度采用恒等梯度。下限为参考光栅化器的 `1 / 255` 像素 alpha 门槛预留投影衰减余量。空体素、验证和推理均使用解码不透明度。

训练目标 v13 沿用 RGB 和语义损失的逐类等权归约，并对有效前景深度同样施加逐类等权与 `alpha` 调制。RGB 和语义每帧汇总选中相机像素，按真值分别计算背景、桌面、左臂、右臂、物体的类内平均，再对该帧可见类别求均值，最后按帧平均（五类齐全时各类占 20%）。

- **RGB 重建（`rgb`）** 使用 `(1 - ssim_weight) * L1 + ssim_weight * (1 - SSIM)`（默认 `ssim_weight: 0.2`）。SSIM 使用原图窗口，按窗口中心的真值类别归约。训练期在 `random_background: true` 下为预测和真值同步合成每相机随机纯色背景，验证期及关闭开关时在 `seg == 0` 背景区清零真值。
- **期望深度（`depth`）**：在有效前景像素掩码 `depth_valid & (seg > 0) & (alpha > 1e-4) & (depth > 0)` 上将预测与真值深度截取至 `[depth_near_m, depth_far_m]`（默认 `[0.01, 3.0]`）计算对数深度 Smooth L1 损失（`depth_smooth_l1_beta` 默认 `0.01`，约 1% 相对误差时进入线性区），按 `depth_mask` 内可见前景 4 类（`table`、`left_arm`、`right_arm`、`object`）像素数与可见前景类数等权归一化，并乘以分离后的 `alpha.detach().clamp(0, 1)` 调制权重，抵消 `acc_depth / alpha` 反传在低 `alpha` 处的 $1/\alpha$ 梯度放大并避免产生压低 `alpha` 的捷径梯度。
- **统一前景/背景语义（`seg`）**：将实体元数据统一重映射至 4 类跨任务前景类（`1..4`）与背景类 `0`，对 `[1 - alpha, sem]`（`bg_prob = (1 - alpha).clamp_max(1.0)`，保留 $\alpha \ge 1$ 处回传到 `alpha` 的梯度）在 `p > 1e-6` 时计算精确负对数似然、`p <= 1e-6` 时在 `1e-6` 处做 $C^1$ 切线线性外推（$-\log(10^{-6}) + (10^{-6} - p) / 10^{-6}$），防止饱和 $\alpha \to 1$ 或低概率处梯度截断为零。
- **辅助占用、不透明度稀疏与双视图一致性（`occupancy`、`opacity`、`consistency`）**：四级占用标签由干净点云在该级网格实际落点生成，使用类别平衡 Focal BCE（默认 `occupancy_focal_gamma: 2.0`）与非空层 Soft Dice（默认 `occupancy_dice_weight: 0.5`）作为轻量辅助几何引导；`opacity` 为全网格解码不透明度的绝对值均值，精确零值采用零次梯度。双视图一致性按最粗网格真实占用分别在占用与空体素内均方对齐。

目标损失权重 `loss_weights` 默认为 `{rgb: 1.0, depth: 0.10, seg: 0.05, occupancy: 0.15, opacity: 0.01, consistency: 0.1}`。训练期通过 `loss_curriculum` 在前 `ramp_fraction`（默认 `0.2`）计划优化步内从起始倍率（默认 `{occupancy: 0.75, rgb: 0.5, depth: 0.125, seg: 0.5, opacity: 0.0}`）余弦平滑过渡到 `1.0`。深度首步权重为 `0.0125`，用于降低初期大残差在共享梯度中的占比。不透明度首步权重为 `0.0`，逐步提高至 `0.01`。验证始终使用最终目标 `loss_weights`，保证跨步可比与 `best.pt` 选优一致性。

配置 `grad_norm_log_every > 0` 时，rank 0 在第 1 步及该周期的整数倍步上，从实际训练梯度读取归约后、裁剪前的 L2 范数。`grad_norms` 在 `metrics.jsonl` 与训练返回值中记录 `step`、全模型的 `total_pre_clip` 以及 `decoder_input.weight` 的 `decoder_input_pre_clip`。该权重梯度全局缺失时记录 `null`。历史逐损失项范数使用各自当时的口径，续训从下一次采样起写入新字段。

同周期在 rank 0 的首个微批、首个增强视图采集更新前的 `opacity_diagnostics`，直方图只统计第一个样本。日志和训练返回值保存最近一次采样。其 `step` 为 1 起算的优化步，`active_gaussians_per_voxel` 的第 `i` 项为恰有 `i` 个解码 opacity 大于零的体素数，覆盖 `0..K`。`opacity_bias_quantiles` 记录 `splat_head.bias.reshape(K, -1)[:, 12]` 的 `p0/p10/p50/p90/p100`。

## 训练与检查点

[训练命令](3dws-autoencoder.zh-CN.md#训练与检查点)支持显式 `--data`、`--output` 和 `--device cpu`。同一次训练可用 `--resume latest` 恢复。

模型推理和 v4 latent 缓存（`encoding_revision: 5`）使用 **v16** 模型检查点。更早的检查点可在对应版本代码中加载，新结构从原始点云归档重新训练并生成对应 latent 缓存。当前训练目标为 **v13**，从原始归档启动新训练。精确续训接受 v13 训练检查点，并校验 `depth_smooth_l1_beta`、`loss_weights`、`loss_curriculum` 等训练配置。优化器将 2D+ 权重与免衰减参数（所有 `bias` 含 `splat_head.bias` 及 1D Norm 缩放）分离为两组 `AdamW` 参数组，并采用 EMA 预热衰减率 `min(decay, (1 + step) / (10 + step))`。v16 检查点的 `model` 是验证和推理使用的 EMA 权重，`online_model` 连同 AdamW、调度器、各 rank 随机状态、源回合清单及全局样本游标用于精确续训，续训需保持相同的训练日程、相机选择和 world size。从较早检查点恢复时指定另一个输出目录。可用 `src.training.world3d.encoder_decoder.load_model` 加载推理权重，再发布 v4 latent 缓存并[从第 1 阶段训练预测器](3dws-predictor.zh-CN.md#缓存与四阶段训练)。

训练使用 `view_episodes` / `split_view_episodes` 与 `ViewCloudFrames` 按回合划分验证集，同任务同种子的多个渲染版本进入同一组；相机内参由 `camera_matrices` 按标定尺寸与 `render_size` 的缩放比同步调整半像素主点，RGB 采用双线性重采样，Depth/Valid/Seg 采用像素中心对齐最近邻重采样。可通过 `frame_stride` 设置固定步长抽帧（默认 `1` 保留全部采样帧；大规模 4 小时 10 Hz 预设 [world3d-train-4h.yaml](../../config/world3d-train-4h.yaml) 设为 `5` 并设 `render_size: [424, 240]`）。帧与可用相机清单保存在完整续训点的 `manifest` 中。训练时 `cameras_per_step > 0` 以训练种子、epoch 和全局帧索引确定无放回子集，在读取和重采样相机数组前完成选择。配置为 `0`、达到可用相机数或处于验证期时，读取全部可用相机；验证加载器在非空验证集上允许使用轻量多进程预取（`min(2, num_workers)`）加速多视角读盘与缩放。组批按分辨率拼接相机轴上的六种监督张量，每组各字段只进行一次设备传输，再按相机计数还原为逐帧张量视图。

`checkpoint_every_epochs` 默认是 `1`，按完整 epoch 更新 `last.pt` 与 `epoch_XXXXXX.pt`。最后一轮和 `--max-steps` 停止也保存 `last.pt`，停止步恰好完成一轮时同时保存该轮权重。`last.pt` 包含精确续训所需的在线权重、优化器、调度器、游标及各 rank 随机状态。只保留最近十份常规 `epoch_XXXXXX.pt`，与 `best.pt` 一样保存用于验证的模型权重和元数据。使用旧 YAML 时，删除按优化器步计的 `checkpoint_every`，通过 `checkpoint_every_epochs` 设置常规保存间隔。

完整 epoch 及 `--max-steps` 提前停止时运行 FP32 验证。`validate_every > 0` 额外按优化器步执行轮内验证。验证使用 EMA，`ema_decay: 0` 时使用在线权重。`best.pt` 只在有效 `validation.total` 严格降低时更新。普通轮内验证触发的权重保存仅限更新 `best.pt`。`metrics.jsonl` 中带 `partial: true` 的记录汇总当前优化器步的 loss 和分量，完整 epoch 记录汇总这一轮的所有有效样本。`compile: auto` 在具备 Triton 的 CUDA 设备上对在线模型与 EMA 模型的 `decode` 同步启用动态批量 `torch.compile(..., dynamic=True)`，同时保持模型权重键名不变；深度监督与深度误差统计全程使用无同步稠密张量掩码算子，仅在优化器步边界与评估末尾一次性执行有限性检查和指标汇总回传（CUDA 训练同步关闭每微批同步分段计时，并在已于 CPU 端校验的训练/验证作用域内跳过重复 GPU 边界值同步）。日志记录学习率、精度、有效 `loss_weights`、周期性 `grad_norms`、各损失、四级占用指标及渲染指标（`rgb_psnr`、`depth_mae_mm`、`seg_acc`、`active_gaussian_fraction`）。

CUDA 的 BF16 autocast 覆盖编码器与解码器主干。归一化坐标、体素索引、Gaussian 解码/SH 求值、6D 旋转 Gram-Schmidt 正交化、3DGS 光栅化与损失保持 FP32。训练在每个 rank 上累计实际微批，DDP 按全局实有样本数缩放梯度，尾组和验证均使用真实帧计数。

多卡训练在优化器步之间复用通信桶。满批的最后一个微批在第二视图反传时提交就绪的解码器梯度桶，并在编码器反传前补交其余解码器桶。通信可继续与编码器反传重叠。尾组在各 rank 完成本地反传后归约，桶内的梯度存在标记用于空 rank 参与更新并保留全局缺失梯度的 `None` 状态。

CUDA 配置为 `precision: bf16` 时，splat head、SSIM 等 FP32 算子及 FP32 验证沿用进程的矩阵乘法和 cuDNN 卷积 TF32 设置。配置为 `precision: fp32` 时，两项 TF32 开关在训练和验证期间均关闭，退出时恢复原值。

### 前景渲染指标

训练、周期验证和完整或部分 epoch 报告都输出以下指标。`rgb_psnr` 和 `seg_acc` 可用于整图历史对照。

- `rgb_psnr_foreground` 只使用物体和双臂的真值像素（`seg` 为 `2`、`3` 或 `4`）。从随机背景合成前的渲染 RGB 累计平方误差与通道值数量，用总体 MSE 计算 dB，最高为 80 dB。没有前景像素时记为 `null`。
- `seg_iou_background`、`seg_iou_table`、`seg_iou_left_arm`、`seg_iou_right_arm`、`seg_iou_object` 使用五类渲染概率 `argmax`，先累计各类交集和并集像素数，再相除。并集为零时记为 `null`，并集非零且交集为零时记为 `0`。
- 两类指标都跨相机、帧、微批与 rank 汇总统计量后再计算。`best.pt` 以加权 `validation.total` 选优。

[原始点云与相机字段](../architecture/world3d-modalities.md#归档字段) · [自编码器 CPU 验收](../validation/3dws-autoencoder.md)
