# 3DWS 点云自编码器结构与训练参考

[模型与训练索引](../模型与训练.md)

## 点云输入与体素编码

3DWS 和 MeanFlow 使用独立训练入口。3DWS 读取已完成的原始 v3 回合，仅使用同一采样帧中的 `point_cloud/xyz` 和 `point_cloud/color`。XYZ 为米制世界坐标，RGB 为逐点 `uint8`。归档工作区逐轴映射到 `[-1,1]`，最大边界点归入末端体素。模型入口 `PointCloudAutoencoder.encode(xyz, rgb, bounds)` 按样本接收 `[N,3]` 变长点云及 `[2,3]` 边界；三个参数均为等长批序列。

点云前端采用基于 3D 空间填充曲线（莫顿码）的序列化局部注意力，彻底替代 16-NN 邻域搜索与逐边卷积重算。每个样本的点云按所在样本的最短米制体素边长 `e = min((upper - lower) / grid_size)` 缩放到各向同性坐标，使三轴物理尺度一致并在工作区等比缩放下保持不变。前端交替使用两套莫顿序列化顺序：Order 0 按量化精度 `0.25e`（对应默认体素约 `2.8 mm`）编码 `(qx, qy, qz)`，Order 1 按偏置 `21`（错开各级八叉树边界）并轮换轴顺序编码 `(qy+21, qz+21, qx+21)`；每个样本独立向上取整补齐至 `P = 32` 点块，批内不同样本绝不混块。补齐槽清零且注意力键掩码置 `-inf`，保证打包批次与逐样本编码的前反向等价。

基于双序块内各向同性高斯加权一/二阶矩（无特征分解），直接提取 10 维局部几何描述符：局部质心偏移（3 维）、按迹归一化的局部 `3×3` 协方差上三角（6 维）与局部尺度 `log1p(trace)`（1 维），与归一化 RGB、工作区坐标、体素内局部坐标和 24 维 Fourier 位置编码拼接（共 43 维）后投影至 16 维。随后四层 `SerializedPointBlock` 按宽度 `16、16、32、32`（头数 `2、2、4、4`，每头 `8` 维）与序列化顺序 `0、1、0、1` 交替执行，第 2 块之后线性升宽至 32 维。每块采用 Pre-Norm 结构、QK-Norm、前 6 维 3D 连续 RoPE、固定多尺度各向同性高斯距离衰减偏置（`H=2` 对应特征半径 `0.75e, 2.0e`；`H=4` 对应 `0.5e, 1.0e, 2.0e, 4.0e`）与 `2×` 宽度的 `GELU` FFN，直接调用 PyTorch 原生 `scaled_dot_product_attention`。

各非空体素对落在本体素内的 32 维点特征分别做逐通道均值与最大值归约，两路各经独立的 32 维 FP32 累加可学习 `RMSNorm`（`eps=1e-5`）归一化拼接为 64 维，再经线性层投影到 32 维送入 `32→64→96→128` 稀疏 ConvNeXt。每个视图在每一级按当前打包体素键构建一次执行描述：常规网格预算（64M 元素）内直接采用零同步的散射-稠密深度 `conv3d`-聚集等价执行，超大网格退回按点对预算分块的稀疏规则表，同级块共用。三次核和步长均为 2 的稀疏下采样通过槽位 `index_copy` 与单次线性投影生成非空父体素，将默认 `48×48×24` 网格压到 `6×6×3`。每帧非空 128 维特征的 GAP 与位置编码用于填充空体素。三层 Pre-Norm 融合块（逐体素 `LayerNorm` → `GELU` → 1 格零填充 `3×3×3` 卷积 + 残差）对齐非空与填充体素尺度，并将局部特征传播至最远三格。

`1×1×1` 投影后，沿各体素自身的通道做 FP32 RMSNorm。它使用 `eps=1e-5` 和无仿射参数，分母为通道平方均值加 epsilon 后的平方根。零向量保持为零并具有有限梯度，常规幅值的向量被缩放至接近单位 RMS。`world3d_encoder_decoder.latent_channels` 设置通道数，默认为 64。

## Gaussian 解码与训练监督

`decode(latent, bounds)` 接收 latent（默认形状 `[B,64,6,6,3]`）和每个样本的米制工作区边界 `[B,2,3]`，经三次应用 3D ICNR 初始化（子核 Kaiming 正态初始化并按 `repeat_interleave(8)` 复制、零偏置）的 `1×1×1` 卷积与 3D 像素洗牌预测四级占用，并在每级 `DenseBlock` 精细化后执行逐体素 `LayerNorm` 再输入占用头、上采样层和 `splat_head`。各层 logits 依次对应 `6×6×3`、`12×12×6`、`24×24×12` 和 `48×48×24`，大于零判为占用。各 Gaussian 字段采用 `[B,X,Y,Z,K,...]`，其中 `K` 为 `gaussians_per_voxel`（每 Gaussian 预测 25 通道）。`center` 是米制世界坐标，`scale` 是三个局部轴的米制标准差，`rotation` 是经二次 Gram-Schmidt 正交化后的世界系 6D 朝向 `[...,6]`（旋转矩阵前两列按列展开，与 `robot/cartesian_action` 一致）。用 `rotation_matrix` 构造的局部轴矩阵 `R`（`b₃ = b₁ × b₂`）和尺度 `s` 直接构成世界系协方差 `R diag(s²) Rᵀ`。同时输出不透明度和 `[2,2,3]` RGB 纹理。两条切向轴用于双线性纹理采样，第三条轴定义厚度。局部纹理采样参考 [A²TG](https://arxiv.org/html/2601.09243v2#S4.SS1)。

设实际体素边长为 `d = (upper - lower) / grid_size`，尺度基准 `e = min(d)` 对三个局部轴共用。两条切向标准差各在 `0.05e` 至 `0.75e` 范围内，厚度标准差上限为两条切向标准差的较小值，下限为 `0.05e`。默认工作区的三轴体素边长约为 `12.08、11.25、12.92 mm`，因此 `e = 11.25 mm`。

| 阶段与执行方向 | 每级 ConvNeXt 块数 | 每级深度卷积核边长 | 每级点卷积扩展倍率 |
| --- | --- | --- | --- |
| Encoder 从高到低 | 1、1、4、1 | 7、7、3、3 | 2、2、4、4 |
| Decoder 从低到高 | 2、4、3、2 | 3、3、7、7 | 4、4、2、2 |

Decoder 的各级块在该级上采样之后、逐体素 `LayerNorm` 与占用预测之前执行。最高级输出按预测体素索引，每个 Gaussian 的中心可在该体素和相邻 26 格组成的 `3×3×3` 区域内连续移动。边缘区域限于工作区，正负方向分别按可达距离映射。

每个点云生成两份独立遮蔽和加噪视图（`augmented_view` 保持均匀随机遮蔽与加噪，不改变输入点密度分布），分别重建干净点云。Decoder 使用从 Encoder 图分离的 latent 逐视图反传重建损失，释放该视图的激活并收集 latent 梯度。两份重建梯度与加权一致性损失通过一次反传更新 Encoder。双视图一致性按最粗网格的真实占用，将逐体素通道半均方误差分别在加权占用体素与空体素内平均，再等权平均可用组别。四级占用标签均由干净点云在该级网格的实际落点生成，正负体素分别在类别平衡框架下使用 Focal BCE（默认 `occupancy_focal_gamma: 2.0`）并在非空层叠加 Soft Dice（默认 `occupancy_dice_weight: 0.5`）；设两者为 `0.0` 可退化为原类别平衡 BCE。同时按 `foreground` 配置在**纯损失侧**执行前景与动态区域加权：非桌面点（世界坐标 $z > z_{\text{table}} + \epsilon$，默认 `table_height_m: 0.0`、`height_margin_m: 0.001`，保留贴桌沉降布料）叠乘 `foreground_weight`（默认 `4.0`），同回合相邻采样帧在最高分辨率网格新增占用的体素叠乘 `dynamic_weight`（默认 `2.0`，设为 `1.0` 时免读前帧），并在各分辨率体素上取落入点权重的最大值（空体素为 `1.0`）加权占用正类与 Soft Dice。Gaussian 监督在最高分辨率使用两种互斥的掩码。

- 锚体素的 `3×3×3` 邻域有真实点时，Gaussian 和真实点在邻域内按米制平方距离双向选择最近邻，两个方向都允许多个源选同一个目标。分块距离计算和归约在当前训练设备执行，反向传播只使用选中的坐标对。残差逐轴除以 `e` 后，对两个方向分别计算 `beta=1` 的 Smooth L1 并按点/匹配点权重归一化加权，再等权平均。三个坐标轴共用 `e`，因此相同的米制偏差得到相同惩罚。同锚体素的中心间距也按 `e` 归一化、受上下界惩罚并按各锚点最大匹配权重加权平均。本身无落点但邻域有点的锚体素仍参与重建，其占用标签为负类。
- 颜色和连续性从同一个平方距离分块中为每个真实点保留最近的至多 `color_top_k` 个 Gaussian。距离并列时可选任一等距候选。点差在所选 Gaussian 的局部轴上投影后除以对应标准差，随后执行纹理双线性采样、颜色 softmax 加权和连续性核质量累加，最后按逐点权重加权汇总并除以点权重总和。整个批次的非空样本通过打包隔离索引合并执行，选择索引在反向中复用，非重入检查点每次跨 batch 处理至多 `color_chunk` 个点。两项默认分别为 16 个 Gaussian 和 16,384 个真实点。将 `color_top_k` 设为至少 `27 × gaussians_per_voxel` 可进行全候选对照。
- 锚体素的整个邻域无真实点时，仅对该锚体素的 Gaussian 使用背景损失，密度强度由不透明度监督，目标默认为 `0.01`，纹理目标为白色。邻域在工作区边界裁剪。整帧点云为空时，四级均为占用负类，跳过 Dice，所有 Gaussian 均走背景监督。

目标损失权重 `loss_weights` 默认为 `{occupancy: 0.25, coordinates: 2.0, color: 2.0, uniformity: 0.1, continuity: 0.1, background: 0.5, consistency: 0.1}`，使各主损失项在共享解码器入口处于同量级；训练期支持通过 `loss_curriculum` 在前 `ramp_fraction`（默认 `0.2`）计划优化步内从起始倍率（默认 `{occupancy: 2.0, coordinates: 0.5, color: 0.25}`）余弦平滑过渡到 `1.0`。验证始终使用最终目标 `loss_weights`，保证跨步可比与 `best.pt` 选优一致性。配置 `grad_norm_log_every > 0` 时，在第 1 步及每隔相应优化器步于首个微批首视图无副作用探测各损失项在 `decoder_input.weight` 与 `latent` 上的加权梯度 L2 范数及相对 `occupancy` 比值，写入 `metrics.jsonl` 与训练返回值。

## 训练与检查点

[训练命令](3dws-autoencoder.zh-CN.md#训练与检查点)支持显式 `--data`、`--output` 和 `--device cpu`。同一次训练可用 `--resume latest` 恢复。

模型推理、v4 latent 缓存与精确续训均要求 v13（`encoding_revision: 4`；拒绝 v12 及更早版本检查点），精确续训要求训练目标 v6。v13 检查点的 `model` 是验证和推理使用的权重，`online_model` 连同 AdamW、调度器、各 rank 随机状态、源回合清单及全局样本游标用于精确续训，续训需保持相同的训练日程和 world size。从较早检查点恢复时指定另一个输出目录。可用 `src.training.world3d.encoder_decoder.load_model` 加载推理权重，再发布 v4 latent 缓存并[从第 1 阶段训练预测器](3dws-predictor.zh-CN.md#缓存与四阶段训练)。

训练按回合划分验证集，同任务同种子的多个渲染版本进入同一组。可通过 `frame_stride` 设置固定步长抽帧（默认 `1` 保留全部采样帧；大规模 4 小时 10 Hz 预设 [world3d-train-4h.yaml](../../config/world3d-train-4h.yaml) 设为 `5`），抽帧结果冻结在检查点 `manifest` 中。每个完整 epoch 保存 `epoch_XXXXXX.pt`，保留最近五份。轮内每隔 `checkpoint_every` 个优化器步或提前停止时保存 `last.pt`；配置 `validate_every > 0` 时按优化器步周期执行验证并追加 `partial: true` 记录。验证用 FP32 运行保存的 EMA 权重，`ema_decay: 0` 时使用在线权重。`best.pt` 记录历次验证（含轮内周期验证与完整 epoch 验证）的最低 `validation.total`，无验证样本时跳过。`compile: auto` 在具备 Triton 的 CUDA 设备上对 `decode` 静态内核启用 `torch.compile`，同时保持模型权重键名不变。日志记录学习率、精度、有效 `loss_weights`、周期性 `grad_norms`、各损失、四级占用指标及前景/桌面分项重建指标（`foreground_color`、`table_color`、`foreground_coordinates`、`table_coordinates`、`foreground_occupancy_recall`、`foreground_fraction`、`dynamic_fraction`）。`coordinates` 为权重乘入前的坐标损失。

CUDA 的 BF16 autocast 覆盖编码器与解码器主干。归一化坐标、体素索引、Gaussian 输出与 6D 旋转 Gram-Schmidt 正交化、重建和一致性损失保持 FP32。训练在每个 rank 上累计实际微批，DDP 按全局实有样本数缩放梯度，尾组和验证均使用真实帧计数。

[原始点云字段](../architecture/world3d-modalities.md#归档字段) · [自编码器 CPU 验收](../validation/3dws-autoencoder.md)
