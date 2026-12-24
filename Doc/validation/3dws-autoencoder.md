# 3DWS 点云自编码器 CPU 验收

[验收记录索引](../验收记录.md)

各条记录沿用对应版本的配置、样本和验证环境。`output/` 路径指历史运行的本地产物。

## v17 稀疏 Gaussian 解码、占用过渡与覆盖监督

- `tests/world3d` 与 `tests/test_config_loading.py` 的完整 CPU 回归中，251 项通过，1 项 CUDA gsplat 对齐测试跳过，1 项测试因旧版拒绝信息的断言失败。更新断言后单独复跑通过，合计覆盖 252 项通过项。包括变长和空 GS、非对称网格与米制几何、饱和 logit 梯度、逐帧过渡、前景漏覆盖与背景多覆盖的梯度方向、分布式空 GS 批次、EMA 和预测器缓存重新生成。
- 深度覆盖和命中 MAE 分别由有效真值数、命中数与命中误差和汇总。有真值无命中时，覆盖率为零，命中 MAE 为 `null`。两项均不替代训练和验证中的双侧 alpha 覆盖损失。
- 历史 Godot 叠布归档 `cloth-godot.h5` 的第 5 帧含 24,576 点。Core Ultra 5 125H 上用 PyTorch CPU FP32、两线程、单帧批量、`48×48×24`、`K=8` 和单路 `32×18` 渲染，交替比较全体素与真值占用生成。相同随机初始权重、增强种子和零学习率下，每视图生成量由 442,368 降至 23,640。包含双视图前向、反向和 AdamW 的整步中位数由 137.86 秒降至 44.10 秒，三次范围分别为 90.71–150.60 秒与 41.61–77.65 秒。计时期间另有回归进程，结果仅反映该 CPU 样本。各路径独立峰值显存、纯预测占用训练后的重建质量和目标 CUDA 吞吐待实测。
- 同帧改用随机初始模型的预测占用时生成 376,592 个 GS。真值网格对照的减量取决于训练后预测网格的筛选效果。

## 多卡梯度桶与裁剪前梯度日志

- 项目环境 Python 3.12.9、PyTorch 2.15.0 的 CPU 路径运行 `tests/world3d` 和 `tests/test_config_loading.py`，250 项通过。当前环境没有 CUDA 后端，跳过 1 项 gsplat 对齐测试。MeanFlow 独立回归 78 项通过。
- 双进程 Gloo 用合成数据验证满批在后续梯度就绪前提交首桶、多步复用同一缓冲区、尾组空 rank、全局缺失梯度、不同桶布局的启动失败和单 rank 异常后的通信收尾。自编码器集成测试保留分视图释放解码图与跨 rank 精确续训。梯度日志测试验证两项裁剪前范数的实值、首样本不透明度直方图，以及开启日志前后权重、AdamW、调度器和 RNG 逐值相同。
- CUDA/NCCL 待在目标双卡上以相同配置和数据对比。预热后在满批时间线检查解码器归约与编码器反传的实际重叠，并记录稳态吞吐、采样与普通步耗时，以及各 rank 峰值显存。当前 Gloo 结果验证提交顺序与数值行为。

## 3DWS 点云自编码器 CPU 验收

- 项目全量回归通过 331 项，文件索引覆盖 130 个文件，`git diff --check` 通过。
- 合成测试覆盖稀疏卷积与稠密参考的数值及梯度、像素洗牌、体素内坐标、非空 GAP、全空点云、双向匹配邻域边界、Gaussian 纹理插值与空体素监督。完成六个 epoch 后保留第 2 至第 6 个检查点。第一个 epoch 中途恢复的最终模型参数与不中断运行逐值相同。验证集划分把同任务同种子的多个归档保留在同一侧。
- 使用两个独立种子的叠布归档 `3884055042`、`901243215`，在 CPU 上以默认 `48×48×24` 网格、每体素 16 个 Gaussian 完成一次优化器更新、验证与权重重载。进程峰值工作集为 1.52 GiB。该次更新的两份增强视图累计编码 1.58 秒、解码 0.92 秒、监督构造 16.05 秒、重建反向 53.59 秒。线性分配占监督构造中的 4.02 秒。
- 重载后的纹理形状为 `[1,48,48,24,16,2,2,3]`。同一验证帧上，将该检查点的四个纹素替换成各 Gaussian 的均值后，RGB L1 由 0.10951 变为 0.11020，坐标损失一致。这是一帧的同权重对照，训练收敛与独立训练基线仍待验证。报告位于 `output/3dws-encoder-decoder-cpu-independent/report.json`。
- latent 扩至 16 通道后，4 项定向测试通过，覆盖单位模长、形状校验、v1 检查点拒绝和 CPU 续训。使用相同的两条叠布归档在 CPU 上重新完成一次优化器更新、验证与 v2 检查点重载。完整网格的纹理输出形状仍为 `[1,48,48,24,16,2,2,3]`。
- latent 通道参数化后，6 项定向测试通过，覆盖 32 通道训练与重载、16 通道早期 v2 检查点续训及跨通道配置拒绝。在 24,576 点实采叠布帧上，默认模型和重载的早期模型均完成 CPU 编解码，latent 分别为 `[1,32,6,6,3]` 与 `[1,16,6,6,3]`。

### ConvNeXt 骨干 v3 计算量

在相同的 24,576 点叠布帧上，对改动前后的默认 `48×48×24` 网格、32 通道 latent、每体素 32 个 Gaussian 做 CPU 前向。参数量取模型的参数张量元素数。MAC 统计单帧卷积、线性层和点卷积的加权累加，稀疏深度卷积按实际有效连接数计算。邻域查询、归一化、激活、损失和反向均在核算范围之外。

| 模块 | v2 参数 | v3 参数 | v2 GMAC/帧 | v3 GMAC/帧 |
| --- | ---: | ---: | ---: | ---: |
| Encoder | 230,272 | 844,480 | 0.173 | 0.243 |
| Decoder | 392,516 | 2,134,468 | 1.567 | 4.545 |
| 合计 | 622,788 | 2,978,948 | 1.740 | 4.788 |

Decoder 从低到高四级 ConvNeXt 堆栈分别使用 0.115、0.465、0.795、1.667 GMAC/帧。其余 Decoder 计算来自输入投影、上采样投影、占用头和 Gaussian 预测头。7 项定向测试通过，覆盖两种稀疏核的稠密参考、各级块数、单步训练、v3 续训与旧结构检查点拒绝。

使用两个独立叠布回合，以批大小 1 在 CPU 完成默认网格的一步训练、验证及 v3 检查点重载。训练和验证总损失均为有限值，重载后纹理输出为 `[1,48,48,24,32,2,2,3]`。检查点在 `output/3dws-encoder-decoder-convnext-v3-cpu/last.pt`。

### 四块点云卷积 v4 计算量、内存与梯度

在同一 24,576 点叠布帧上比较 v3 和 v4，使用默认网格、32 通道 latent、每体素 32 个 Gaussian。MAC 口径与上节相同。内存为两个独立 CPU 进程采到的 Windows 峰值工作集，使用 FP32、批大小 1 和四线程。推理后释放输出，再测包含两个增强视图和优化器更新的完整训练步。工作集是单次实测，受进程分配和系统工作集策略影响。

| 指标 | v3 | v4 |
| --- | ---: | ---: |
| 点云前端参数量 | 1,760 | 5,064 |
| 全网参数量 | 2,978,948 | 2,982,252 |
| 点云前端 GMAC/帧 | 0.151 | 0.441 |
| Encoder GMAC/帧 | 0.243 | 0.533 |
| 全网 GMAC/帧 | 4.788 | 5.078 |
| 推理峰值工作集 | 801.4 MiB | 752.9 MiB |
| 单步训练峰值工作集 | 2.226 GiB | 2.560 GiB |

首个训练步在裁剪前记录全网 114 个参数层和 218 个参数张量的梯度。全局 L2 为 0.7052，低于裁剪阈值 1.0。四个点卷积权重预测末层的 L2 分别为 0.05214、0.04947、0.26507、0.19405，首层梯度均为零。8 和 16 通道的合成回归确认末层更新后，下一次反向可训练首层。完整逐层 L2 和逐张量 L2、RMS、绝对最大值及非零数见 `output/3dws-encoder-decoder-point-conv-v4/report.json`。9 项定向测试通过。

### v5 Gaussian 中心跨体素

10 项定向测试通过，覆盖相邻体素交换中心后的双向匹配、偏移饱和后的工作区与邻域边界、v5 加载及续训、推理及续训拒绝旧检查点。在同一 24,576 点实采帧以默认模型执行 CPU 前向和坐标损失反传，100,672 个来自有效预测体素的 Gaussian 中有 34,629 个中心进入相邻体素，全部位于各自的 `3×3×3` 范围内。随机初始化下的跨体素计数用于验证可达性，训练后的 Gaussian 利用率待实测。

### v6 点卷积 7×7×7 邻域

使用实采叠布回合 `901243215` 的归档第 5 帧，24,576 点，默认 `48×48×24` 网格和每体素 32 个 Gaussian。点级卷积使用最近的至多 16 点，四层共用邻接。参数量为 2,982,252。单帧卷积和线性层按 MAC 统计，稀疏卷积使用实际有效连接，点级卷积按 `2952 × 点数 + 1616 × 边数` 计入逐点投影、权重预测和加权累加。搜索用候选点对数和实测时间衡量。

| 单帧前向指标 | v5 同体素 | v6 7×7×7 |
| --- | ---: | ---: |
| 有效候选点对 | 234,706 | 10,601,262 |
| 点卷积边数 | 234,689 | 393,216 |
| 点卷积及逐点投影（GMAC） | 0.452 | 0.708 |
| 完整 Encoder（GMAC） | 0.542 | 0.798 |
| 完整自编码器（GMAC） | 5.087 | 5.344 |

默认随机遮蔽和加噪生成两份各 20,890 点的视图，种子为 0。两份视图的编解码前向共 9.956→10.476 GMAC。用 autograd 保存张量钩子核对，每条边的共享索引、位移和四个点块保存张量合计 1,372 字节。单原始视图对应 307.08→514.50 MiB。按该帧两份增强视图和默认批量 8 估算，边相关保存张量为 3.55→6.83 GiB。整步显存还需计入点级激活、骨干、解码、损失、参数、梯度和优化器。GPU 峰值和吞吐待实测。

同一机器以 4 个 CPU 线程、FP32、批量 1 分进程运行。单步训练包含两份增强视图的编码、重建损失和反向、latent 一致性反向及一次 AdamW 更新。原始视图推理记录预热后 5 次的中位数。

| CPU 实测指标 | v5 | v6 |
| --- | ---: | ---: |
| 距离计算点对，含批次补齐 | 234,706 | 15,145,728 |
| 单帧邻域搜索（秒） | 0.024 | 1.356 |
| 单帧点卷积阶段，含搜索（秒） | 0.253 | 1.669 |
| 单帧完整 Encoder（秒） | 0.391 | 1.806 |
| 完整训练步（秒，单次） | 98.27 | 93.09 |
| 训练进程峰值工作集（GiB） | 2.48 | 2.91 |

单次整步计时受反向耗时波动影响。CPU 工作集为进程常驻内存口径。两版训练损失均有限。24 项 3DWS 回归通过，覆盖暴力最近邻参考、距离分块合并、跨体素位移、v6 检查点及 latent 缓存。原始报告和复测脚本在 `output/3dws-point-neighborhood-v6-cpu/`。

### v7 Gaussian 邻域监督

- CPU 合成回归覆盖跨体素双向匹配、角点裁边、邻接空锚的负类占用与重建梯度、远处空锚的不透明度和纹理背景梯度、全空点云、v6 拒载及 v7 精确续训。
- 读取 `output/world3d-cloth-required-archive-20261130` 的一帧 24,576 点实采叠布点云。默认 `48×48×24` 网格中，3,213 个体素有点，10,084 个锚体素参与重建，其余 45,212 个锚体素采用背景监督。使用随机初始化模型和 4 个 CPU 线程，完成 Encoder 前向、Decoder 前向和重建损失反传。加权重建损失为 1.330738，Gaussian 头权重梯度有限且非零。真实数据长程训练和 GPU 路径待验证。

### v8 米制 Gaussian

- 46 项 3DWS 模型与配置 CPU 测试通过，覆盖倾斜 Gaussian 的米制协方差、纹理和覆盖，混合工作区批次、等米制距离损失、v7 拒载及 v8 精确续训。
- 读取同一归档目录下 `expert_00000_3964924996.h5` 的第 5 帧，使用默认 `48×48×24` 网格、每体素 32 个 Gaussian 和 4 个 CPU 线程。24,576 个点的体素索引与原归一化索引逐点一致，3,016 个体素有点，9,493 个锚参与重建。随机初始化模型完成编码、解码与重建反传，抽样旋转矩阵的 `RᵀR` 最大绝对误差为 `9.54×10⁻⁷`，Gaussian 头和点输入权重的梯度均有限且非零。真实数据长程训练和 GPU 路径待验证。

### v8 体素单位坐标损失

使用 `expert_00000_3964924996.h5` 和 `expert_mixed_00000_901243215.h5` 的第 5 帧，每帧 24,576 点。以相同随机初始化、默认网格和 4 个 CPU 线程，在同一解码输出上比较两种坐标损失。梯度取共享解码器输入卷积 `decoder_input.weight` 的 L2 范数。表中数值使用各自的默认权重，范围来自两帧。

| 项目 | 加权损失 | 加权梯度 L2 |
| --- | ---: | ---: |
| 工作区尺度 MSE，权重 1.0 | 0.000399–0.000403 | 6.13–6.16 × 10⁻⁷ |
| 体素单位 Smooth L1，权重 0.1 | 0.01225–0.01234 | 1.87 × 10⁻⁵ |
| Occupancy | 0.711 | 2.19–2.20 × 10⁻² |
| Color | 0.110–0.117 | 1.40–1.43 × 10⁻⁴ |
| Background | 0.493 | 1.50–1.52 × 10⁻⁴ |

48 项 3DWS 模型与配置测试在 CPU 上通过，覆盖 Smooth L1 两个区间的数值和梯度、空点云、跨体素匹配及检查点恢复。真实帧对照衡量初始化时的损失和梯度。长程收敛和 GPU 路径待验证。

### v9 体素聚合与 RMSNorm

CPU 合成回归覆盖体素内 mean 和 max 的数值与梯度、空点云、最粗网格三格传播、末端 RMSNorm、Gaussian 旋转、v8 拒载和 v9 精确续训。

实采对照使用叠布归档 `expert_00000_3964924996.h5` 的第 5 帧，共 24,576 点，采用默认网格与 Gaussian 数、FP32、CPU 4 线程、批大小 1 和随机种子 0。两版各预热两次，再交替测五次端到端编码。反向使用同一干净视图的加权重建损失，含权重为 0.1 的坐标项。

| 指标 | v8 | v9 |
| --- | ---: | ---: |
| 自编码器参数量 | 2,982,252 | 4,181,124 |
| 编码中位耗时（秒） | 0.473 | 0.491 |
| 单视图重建前向及反向（秒） | 37.60 | 35.03 |
| 点输入权重梯度 L2 | 0.00501 | 0.06711 |
| latent 投影权重梯度 L2 | 0.04840 | 0.23182 |

两版全部可训练参数梯度均为有限值。重建耗时为单次测量。长程训练后的褶皱重建质量和 GPU 性能仍待验证。

### v9 训练目标 v4 的局部双向 Chamfer

80 项 3DWS 和配置 CPU 测试通过，覆盖双向共享目标、边界裁剪、跨块归约与并列、坐标梯度、空点云和精确续训。训练目标 v3 的 v9 检查点可用于推理，续训要求 v4。

实采对照沿用上节的叠布帧、模型设置和线程数，共 24,576 点、9,493 个有效锚、每锚 32 个 Gaussian。Hungarian 基线来自提交 `b7762668`。单视图坐标损失使用同一个解码输出，两版交替执行各一次预热和三次计时。双视图使用种子 0 生成独立遮挡和噪声，整步包含反向传播与一次 AdamW 更新。

| CPU 指标 | Hungarian | 局部双向 Chamfer |
| --- | ---: | ---: |
| 单视图坐标损失中位耗时（秒） | 3.54 | 2.32 |
| 坐标损失对中心的反传中位耗时（毫秒） | 7.60 | 2.42 |
| 双视图坐标损失耗时（秒，单步） | 4.57 | 4.23 |
| 双视图监督构造耗时（秒，单步） | 16.49 | 16.61 |
| 完整训练步（秒，单次） | 76.52 | 99.69 |

坐标项的反传单独从同一个解码输出测量，两版各预热一次并交替计时五次。两版实采梯度均有限，Gaussian 头的梯度范数均约为 0.0204。整步计时的反向阶段分别为 54.19 和 75.99 秒，双视图监督耗时在这两次运行中接近。本地 PyTorch 构建的 `torch.version.cuda` 为 `None`，CUDA 同步、耗时与峰值显存待在目标设备验证。

### v9 点邻域分级搜索与打包编码

使用实采叠布回合 `901243215` 第 5 帧，默认 `48×48×24` 网格、64 通道 latent、FP32、CPU 4 线程。旧实现取自 `bd93f30`，两版共用权重。原始帧耗时各预热两次后取五次中位数。双视图各有 20,890 点，由种子 0 生成，保存量按 autograd 保存张量的底层存储去重。

| CPU 指标 | 固定 343 格 | 分级搜索与打包 |
| --- | ---: | ---: |
| 原始帧有效候选点对 | 10,601,262 | 2,089,069 |
| 原始帧实际距离计算量，含补齐 | 15,145,728 | 2,632,992 |
| 原始帧点卷积边数 | 393,216 | 393,216 |
| 原始帧搜索中位耗时（秒） | 1.183 | 0.419 |
| 原始帧 Encoder 中位耗时（秒） | 1.511 | 0.978 |
| 双视图 Encoder 边相关保存量，批大小 1（MiB） | 874.67 | 5.10 |
| 双视图 Encoder 边相关保存量，批大小 8，外推（MiB） | 6,997.33 | 40.80 |
| 双视图 Encoder 前向／反向（秒，各一次） | 2.39／1.12 | 1.51／2.23 |

原始帧有 458 点进入 `5×5×5`，8 点进入 `7×7×7`。三份视图的各点前 16 个近邻距离逐值一致。原始帧有 132 个查询在等距截断处选到不同索引。同权重的单帧对照中，原始帧 latent 最大绝对差约 0.021，固定同一邻接时约 `2.0×10⁻⁶`。两份增强视图的邻接索引一致，latent 最大绝对差约 `2.1×10⁻⁶`。

合成批大小 2 的训练对照从同一个旧实现 v9 检查点恢复，各执行一次完整双视图更新。参数更新的最大绝对差为 `2.53×10⁻⁷`，AdamW 一阶矩的最大绝对差为 `1.02×10⁻⁸`，重载后抽查 latent 的最大绝对差为 `1.07×10⁻⁶`。本地基准脚本及报告在 `output/3dws-packed-encoder-cpu/`。保存量仅覆盖点卷积的边相关张量。目标 CUDA 上的整步峰值显存、吞吐和长程训练质量待实测。

3DWS 模型测试和其余测试分两组运行，分别通过 82 项和 327 项。覆盖分级搜索、打包编码、逐块重算、v9 检查点和 v4 缓存。两组分别收集以避免同名的 `test_world_model.py` 冲突。文件索引和 `git diff --check` 通过。

### v9 训练目标 v5 的 Gaussian 粗筛与分视图反传

使用实采叠布回合 `901243215` 第 5 帧，共 24,576 点。两版在独立 Windows CPU 进程中，以 FP32、4 线程、批大小 1、`48×48×24` 网格和每体素 16 个 Gaussian 各执行一次完整训练步。同用种子 0 初始化权重并生成双视图，基线取提交 `5251ac5`。耗时涵盖 `_step` 的双视图编码、解码、损失、反传及 AdamW 更新。内存使用 Windows 进程峰值工作集。

| 指标 | 基线 | K=16 与分视图反传 |
| --- | ---: | ---: |
| 单视图有效颜色投影候选对 | 10,347,936 | 393,216 |
| 单视图颜色检查点 | 96 | 24 |
| 双视图训练步（秒） | 30.30 | 16.08 |
| 峰值工作集（GiB） | 1.77 | 1.66 |
| 颜色 L1 | 0.114952 | 0.115008 |
| 连续性损失 | 0 | 0 |

单帧的有效颜色投影数量缩至原来的约 `1/26.3`，坐标损失在该步逐值一致。稀疏规则表的建表次数由合成测试覆盖，第三层级的四个块共用一次构建。合成测试同时覆盖跨分块与批隔离、Top-K 与全候选参考、梯度与 Decoder 激活释放，以及 v5 精确续训和 v4 目标检查点推理。CPU 对照脚本与报告位于 `output/compare_3dws_sparse_color.py` 和 `output/3dws-sparse-color-*.json`。目标 CUDA 的峰值显存、吞吐和长程重建质量待验证。

3DWS 模型和配置测试通过 92 项，其余测试通过 325 项。文件索引覆盖 189 个文件，`git diff --check` 通过。

### 点云分块混洗与预取

Windows、Python 3.12、PyTorch 2.15 CPU 读取基准。使用 128 个独立 HDF5 路径、共 4,096 帧的合成归档，每帧 2,048–4,096 点，批大小 8。每种策略遍历三轮并记录中位数，首批单独记录首次启动。数据等待计时覆盖采样、读取和批次整理，基准未运行模型计算。

| 读取策略 | 首批秒数 | 每轮数据等待秒数 | 稳态帧/秒 | 每轮打开次数 |
| --- | ---: | ---: | ---: | ---: |
| 原始同步全局混洗 | 0.020 | 9.867 | 415 | 4,065 |
| 全局混洗，4 worker，LRU | 10.759 | 7.615 | 634 | 3,631 |
| 分块混洗，4 worker，LRU | 10.489 | 3.199 | 1,337 | 512 |

两份真实叠布归档的 47 帧读取冒烟中，原始同步、全局预取和分块预取分别耗时 0.25、6.95、5.28 秒。小数据集的总耗时主要受 worker 启动影响。合成训练回归覆盖变长点云、尾批、Windows spawn、预取中断后的资源释放和旧全局采样检查点的精确续训。真实四小时训练的端到端吞吐和 CUDA 传输待验证。

3DWS、配置和归档的 123 项 CPU 回归通过。训练结果通过 `seconds.data_wait` 报告进程等待训练批次的累计时间。

### v10 混合精度、梯度累积与分布式训练

项目环境 Python 3.12.9、PyTorch 2.15.0 的 CPU 路径通过 111 项 3DWS 与配置回归。合成小网格下，CPU BF16 autocast 对非空和空点云完成双视图前后向，坐标、单位四元数和重建损失为 FP32。FP32 不足批次累积与完整批次梯度相符，仍按视图释放解码图。

双进程 CPU/Gloo 在合成归档上覆盖不足累积组和空验证分片。中断恢复训练与连续训练的在线权重、EMA、AdamW、调度器和随机状态逐值一致。单进程重载 `best.pt`、最新 epoch 检查点和提前停止的 `last.pt` 可复算各自的验证分数。测试也覆盖检查点轮转、空验证集、EMA 关闭和最优点发布中断后的恢复。CUDA BF16、NCCL、默认网格的显存和吞吐及真实数据长训待验证。

### v11 各向同性点邻域与相对位移

3DWS 核心回归测试集（`test_encoder_decoder.py`、`test_world_model.py`、`test_training_io.py`、`test_training_ddp.py`）在 CPU 上通过 112 项（78.87 秒），覆盖混合各向异性比例与精确截断并列的分级近邻暴力参考、默认工作区（12.08 / 11.25 / 12.92 mm 体素边长）下基于最短体素边长 `e` 的米制各向同性邻域选择与 `PointBlock` 相对位移、工作区等比缩放不变性、`encode_normalized` 边界校验、v11 检查点（拒绝 v10）与 `encoding_revision: 2` v4 缓存身份、以及双进程 CPU/Gloo EMA 续训。文件索引（`tools/check_index.py`，199 个文件）与 `git diff --check` 通过。CUDA 路径与真实数据长程训练未在本地验证。

### v11 稀疏前端与编码器同步及小核优化

3DWS 与配置回归测试集（`test_encoder_decoder.py`、`test_training_io.py`、`test_training_ddp.py`、`test_world_model.py`、`test_config_loading.py`）在 CPU 上通过 116 项（103.12 秒），新增覆盖 `SparseBlock` 稠密快速路径与分块稀疏回退双路径的前反向梯度一致性、空张量与连续 `NCDHW` 聚集路径、以及编码器同步/小核计数回归断言（`point_neighborhood` 内部 `unique` 为 0、`SparseBlock.build_rulebook` 单参 `torch.where` 为 0、`SparseDownsample.forward` 布尔掩码索引为 0）。

在本地 CPU（FP32，合成表面点云 `B=8`，每样本 20,890 点，默认 `48×48×24` 网格）上，同一权重与输入的单视图 `encode_normalized` 对比优化前后（含预热后的计次）：`Tensor.unique` 由 113 次降至 4 次（仅体素化 1 次 + 下采样 3 次），单参 `torch.where` 由 61 次降至 1 次（仅最粗层空体素填充），`_merge_shell`/`_point_distances` 循环调用由 107 次降至 14 次，`SparseDownsample` 布尔掩码索引完全消除；CPU 实测耗时中 `sparse_backbone` 由 2.13 秒降至 0.44 秒、`point_convolution` 由 7.51 秒降至 5.75 秒（总耗时 9.69 秒→6.25 秒），输出 latent 与分块稀疏规则表参考的最大绝对差为 `3.46×10⁻⁶`。本机无 CUDA GPU，目标 CUDA 训练机的吞吐、峰值显存及 `cudaStreamSynchronize` 表现待在目标环境实测。

### v12 6D 旋转、双路池化 RMSNorm、瓶颈/解码器 Pre-Norm 与 3D ICNR 初始化

3DWS 核心回归测试集（`test_encoder_decoder.py`、`test_world_model.py`、`test_training_io.py`、`test_training_ddp.py`）在项目环境 Python 3.12.9、PyTorch 2.15.0 CPU 路径上通过 118 项（79.23 秒），覆盖：

- 连续 6D 旋转表示（每 Gaussian 25 通道，经二次 Gram-Schmidt 正交化并构造 $SO(3)$ 局部轴矩阵 `R`），验证随机输入、零输入（严格等于单位阵）、轴向/共线退化与 `1e-9` 极小残差下的正交性（误差 ≤ `2.68e-6`）、$\det(R)=+1$、与 `robot/cartesian_action` 一致的列优先前两列约定及全分支有限梯度；
- 体素池化 `mean` / `maximum` 两路独立 16 维 FP32 累加可学习 `RMSNorm` 的通道隔离与单位 RMS 缩放；
- 最粗网格 `FuseBlock` 三层 Pre-Norm `LayerNorm` + `GELU` + `3×3×3` 残差卷积的局部 3 跳传递与尺度稳定性，以及 Decoder 每级 `refine` 出口 4 处 `decoder_norm` 逐体素 `LayerNorm`；
- Decoder `self.up`（×3）3D ICNR 初始化：与 `pixel_shuffle_3d` 精确对齐（初始输出严格等于子核卷积后 2×2×2 最近邻插值，且反向传播各子体素槽获得独立梯度）；
- v12 检查点（拒绝 v11）与 `encoding_revision: 3` v4 缓存身份、BF16 autocast 下几何/6D 正交化与损失保持 FP32、以及双进程 CPU/Gloo EMA 续训。

在 `16×16×16` 合成局域点云（同时含非空与空最粗体素）的 FP32 两步对照中，完整 v12 模型（含全部新增 Norm）在第 0 步所有层梯度 L2 范数为旁路新增 Norm 基线的 `1.18×–7.06×`（`point_input` `0.965 vs 0.330`，`fill` `3.025 vs 0.767`，`fuse` `10.130 vs 1.435`），一次 AdamW 更新后（损失由 `1.64859` 降至 `1.18080`，基线为 `1.51864 → 1.33121`）第 1 步各层仍保持 `0.27×–2.11×` 的健康有限梯度，未发生梯度衰减或坍塌。文件索引（`tools/check_index.py`，199 个文件）与 `git diff --check` 通过。CUDA 路径与真实数据长程训练未在本地验证。

### v13 空间填充曲线序列化点注意力与局部几何前端

3DWS 与配置回归测试集（`test_encoder_decoder.py`、`test_training_io.py`、`test_training_ddp.py`、`test_world_model.py`、`test_config_loading.py`）在项目环境 Python 3.12.9、PyTorch 2.15.0 CPU 路径上通过 156 项（131.19 秒），文件索引（`tools/check_index.py`，201 个文件）与 `git diff --check` 通过，新增并更新覆盖：

- 3D 莫顿码交错编码、双序（移位轴轮换）逐样本独立补齐 `P=32` 序列化与批隔离、零多余 `unique`/同步与全空批次；
- 基于双序高斯加权一/二阶矩的无特征分解 10 维局部几何描述符（质心偏移 3D + 归一化协方差上三角 6D + 尺度 1D），验证孤立单点零输出、平移与等比缩放不变性、平面法向零方差与 1D 线段各向异性；
- `(16, 16, 32, 32)` `SerializedPointBlock`（QK-Norm + 前 6 维 3D 连续 RoPE + 固定多尺度各向同性高斯距离衰减偏置 + `2×` FFN）的补齐长度不变性、补齐槽零梯度泄漏、远距衰减抑制、CPU BF16 autocast 无 NaN，以及双路 32 维池化 `RMSNorm` + `64→32` 投影；
- v13 检查点（拒绝 v12）、`encoding_revision: 4` v4 缓存身份及双进程 CPU/Gloo EMA 精确续训。

在本地 CPU（FP32，4 线程，默认 `48×48×24` 网格，合成点云 `B=8`，每样本 20,890 点，预热 2 次后取 5 次中位数）上，前端参数量由 5,064（全网 0.12%）提升至 **24,704**（全网 4,191,540 的 **0.59%**），单视图 `encode_normalized` 耗时从同机 v12 基线（前端 `3.489s`、稀疏骨干 `0.618s`、总编码 `4.163s`）降至前端 **`1.472s`**（**2.37×** 提速，相比 v11 历史 `5.75s` 为 **3.91×**）、稀疏骨干 **`0.406s`**、总编码 **`2.244s`**（**1.86×** 提速）。在 `16×16×16` 合成两步 FP32 训练中，第 0 步与第 1 步前端全部参数均获得健康有限非零梯度（`point_input` 权重梯度 L2 分别为 `2.32464` 和 `0.20320`，前端总体梯度 L2 分别为 `5.80941` 和 `0.67279`）。CUDA SDPA 融合内核吞吐、峰值显存及真实数据长程重建收敛待在目标 GPU 环境验证。

### v12 训练目标 v6 梯度均衡与前景/动态加权

3DWS 与配置回归测试集（`tests/world3d/test_encoder_decoder.py`、`tests/world3d/test_training_io.py`、`tests/world3d/test_training_ddp.py`、`tests/test_config_loading.py`）在项目环境 CPU 路径通过 **85 项**（217.28 秒），覆盖：

- 类别平衡 Focal BCE（`occupancy_focal_gamma: 2.0`）+ 非空层加权 Soft Dice（`occupancy_dice_weight: 0.5`）的数值与梯度参考对照，以及全 0 参数退化、空点云跳过 Dice 和前景体素正类权重传播；
- 纯损失侧高度前景（$z > 0.001\text{ m}$、`foreground_weight: 4.0`）与相邻帧最高分辨率网格新增占用动态加权（`dynamic_weight: 2.0`）对 `occupancy`、`coordinates`、`color`、`continuity`、`uniformity`、`consistency` 的精确加权及前景/桌面分项指标（全部保持 `requires_grad=False`）；
- `augmented_view` 保持均匀随机遮蔽与输入点数不变；
- 余弦权重课程 `loss_curriculum`（前 20% 步由 `{occupancy: 2.0, coordinates: 0.5, color: 0.25}` 过渡至 `1.0`）及验证固定使用最终目标权重；
- `grad_norm_log_every` 周期性梯度范数探测与 `grad_norm_log_every=0` 的零副作用逐位等价性、`CloudFrames(..., include_previous=True)` 与 6 元组多进程预取、以及新配置项校验和 v5 目标拒绝续训。

在实采叠布归档 `output/3dws-encoder-decoder-cpu-independent/episodes/expert_mixed_00000_901243215.h5`（默认 `48×48×24` 网格、每体素 16 个 Gaussian、FP32、CPU 4 线程、种子 0）上实测，总点数中 80.3% 位于静态桌面（$z \le 0.001\text{ m}$），开启前景/动态加权后第 1 帧（24,576 点）前景权重占比由 `19.69%` 提升至 `60.90%`、动态区（`11.67%` 点）权重占比达 `45.25%`；共享解码器入口 `decoder_input.weight` 的加权梯度 L2 范数如下：

| 损失项 | v5 基线（第 0 帧）`g_dec` | v6 课程起点（第 1 帧）`g_dec`（相对 `occ`） | v6 目标权重（第 1 帧）`g_dec`（相对 `occ`） | v6 目标权重 `g_lat` |
| --- | ---: | ---: | ---: | ---: |
| `occupancy` | `5.252×10⁻¹` (`1.00×`) | `2.360×10⁻¹` (`1.000×`) | `1.180×10⁻¹` (`1.000×`) | `4.376×10⁻³` |
| `coordinates` | `5.687×10⁻³` (`1/92.4×`) | `6.549×10⁻²` (`0.278×`) | `1.310×10⁻¹` (`1.110×`) | `8.408×10⁻³` |
| `color` | `8.452×10⁻²` (`1/6.2×`) | `4.089×10⁻²` (`0.173×`) | `1.636×10⁻¹` (`1.386×`) | `7.583×10⁻³` |
| `background` | `1.621×10⁻¹` (`0.31×`) | `9.232×10⁻²` (`0.391×`) | `9.232×10⁻²` (`0.782×`) | `2.287×10⁻³` |
| `uniformity` | `2.863×10⁻²` (`5.0× > coord`) | `5.002×10⁻²` (`0.212×`) | `5.002×10⁻²` (`0.424×`) | `2.916×10⁻³` |

在两条实采叠布归档上进行 `48×48×24` 网格（`gaussians_per_voxel=4`、`batch_size=1`、`grad_norm_log_every=1`）CPU 两步训练与第 1 步中断续训冒烟验证：第 2 步 `decoder_input` 加权梯度 `occupancy=0.0791`、`coordinates=0.1630`（`2.06×`）、`color=0.1432`（`1.81×`）、`background=0.1198`（`1.51×`）、`continuity=2.32×10⁻⁴`，验证 `total=1.12678`（`foreground_occupancy_recall=0.56603`、`foreground_color=0.2532`、`table_color=0.09042`）。文件索引（`tools/check_index.py`，201 个文件）与 `git diff --check` 通过。本机无 CUDA GPU，CUDA BF16 路径、吞吐及长程收敛效果仍待目标 GPU 环境实测。

### v13 `reconstruction_terms` 跨 Batch 向量化合并

3DWS 与配置回归测试集（`tests/world3d/test_encoder_decoder.py`、`tests/world3d/test_training_io.py`、`tests/world3d/test_training_ddp.py`、`tests/test_config_loading.py`）在项目环境 CPU 路径通过 **83 项**（133.03 秒），新增覆盖：

- 变长混合批次（含空点云、不同工作区边界 `bounds` / 体素边长 `edge`、跨样本 `color_chunk` 分块，分别在开启与关闭 `Focal/Dice` + 前景/动态加权下）的 6 项损失、全部占用/前景分项指标及 4 级占用 + 5 个 Gaussian 字段完整反向梯度与逐样本平均的严格等价性，以及全空批次零同步/有限梯度；
- 跨 batch 合并后的调用计数断言（`_coordinate_matches`、4 级 `binary_cross_entropy_with_logits`、`rotation_matrix`、打包 `color_chunk` 次数及 `profile["matching"]`）与带权 `point_color` 验证。

在本地 CPU（FP32，4 线程，默认 `48×48×24` 网格、`gaussians_per_voxel=16`、`color_top_k=16`、开启前景/动态加权与 Focal/Dice）上将优化前后（`_COORDINATE_PAIR_BUDGET: 1_048_576 → 4_194_304`，`color_chunk: 1024 → 16384`）对比：

- **`B=8, N=2048` 数值与梯度等价及耗时**：损失项最大绝对差 `5.960×10⁻⁸`、指标最大绝对差 `1.490×10⁻⁸`、全部输入叶节点梯度最大绝对差 `2.328×10⁻¹⁰`；CPU 前向+反向耗时由 `6.973s` 降至 `3.939s`（**1.77×**）。
- **`B=8, N=24576` 单视图调用次数对比（双视图单步再乘 2）**：`_coordinate_matches` 由 `8` 次降至 **`1`** 次（匹配分块由 `88` 降至 **`21`**）、`binary_cross_entropy_with_logits` 由 `32` 次降至 **`4`** 次、`rotation_matrix` 由 `8` 次降至 **`1`** 次、颜色/连续性 checkpoint 块数由 `192`（双视图 `384`）降至 **`12`**（双视图 **`24`**，减少 **16×**）。

本机无 CUDA GPU，目标 CUDA 训练机上 `B=8, N=24576, precision=bf16` 的实际 GPU 利用率、单步加速比与峰值显存待实测验证。

### v14 多视角 3DGS 可微渲染与训练目标 v7

在项目环境 Python 3.12.9、PyTorch CPU 路径运行 3DWS、配置与采集回归测试集（`tests/world3d/test_encoder_decoder.py`、`tests/world3d/test_training_io.py`、`tests/world3d/test_training_ddp.py`、`tests/world3d/test_world_model.py`、`tests/test_config_loading.py`、`tests/test_world3d.py`），CPU 路径全部通过（仅 CUDA 对齐测试 `test_gsplat_matches_torch_reference` 因本地无 GPU / 未安装 `gsplat` 跳过），覆盖：

- 无 STE 平移缩放截断 `[0,1]` 不透明度（`opacity_margin: 0.05`、`opacity_init: 0.05`）、独立三轴尺度、`sh_degree: 1`（每体素 32 个 Gaussian，每 Gaussian 29 通道）及四分支 `matrix_to_quaternion`；
- 纯 PyTorch 可微 EWA 3DGS 参考光栅化器与精确 `opacity > 0` 统一剔除、`rgb`/`depth`/`semantic` 反向有限梯度、`seg == 0` 背景清零与有效前景深度掩码一致性、随机纯色背景训练开关与 1-SSIM；
- 跨任务 4 类前景语义（`table`、`left_arm`、`right_arm`、`object`）+ 背景 `1 - alpha` 概率单纯形、`ViewCloudFrames` 双线性 RGB 与像素中心对齐最近邻 Depth/Valid/Seg 重采样及 `camera_matrices`；
- v14 检查点与训练目标 v7 契约（拒绝 v13 检查点与 v6 目标）、确定性 `cameras_per_step` 采样、`encoding_revision: 4` 与双进程 CPU/Gloo 精确续训。

两项实测基准如下（均在本机 CPU FP32 执行）：

1. **合成 18 步 3DGS 场直接优化收敛对照（`8×8×8` 网格、`K=2`、2 视角 `16×16`、`random_background=False`、`ssim_weight=0.0`）**：总损失由 `1.3228` 降至 `0.0526`，`rgb_psnr` 由 `10.2764 dB` 升至 `30.7683 dB`，`depth_mae_mm` 由 `255.0427 mm` 降至 `73.8786 mm`，`seg_acc` 由 `0.4492` 升至 `0.9961`，`active_gaussian_fraction` 由 `1.0000` 稀疏化至 `0.3633`，四级占用 IoU 均由 `0.0000` 升至 `1.0000`。
2. **实采叠布归档冒烟（`output/3dws-encoder-decoder-cpu-final/episodes/cloth-godot.h5` 第 0 帧，5 相机、`24,576` 点）**：
   - `camera_matrices` 与 `point_cloud/xyz` 反投影一致性：`424×240` 与 `64×36` 下全 5 路前景有效像素反投影至点云的最近邻中位距离均为 `1.63–1.92 mm`（涵盖 5 类语义 `[0, 1, 2, 3, 4]`）；
   - 默认 v14 结构（`48×48×24` 网格、`K=32`、`sh_degree=1`）：参数量 `4,208,964`，单帧 `encode + decode` 耗时 `1.61 s`，初始均值不透明度 `0.0735`（`active_frac=0.9213`）；
   - CPU 可微光栅化单步前反向（`16×16×8` 网格、`K=4`、2 相机 `64×36`）：单步耗时 `5.84 s`，全部损失（`total=1.1628`，`rgb=0.1255`、`depth=0.7710`、`seg=1.1236`、`occupancy=0.4453`、`opacity=0.0920`）与参数梯度（`point_input=5.5695`、`decoder_input=6.4339`、`splat_head=3.1159`）均有限健康。

已知限制：本地无 CUDA GPU 且未安装 `gsplat`，`_rasterize_gsplat`（`gsplat.rasterization(..., render_mode="RGB+ED", packed=True)`）的 CUDA 内核等价性、默认 `48×48×24`（`K=32`、177 万候选 Gaussian、`424×240` 分辨率）CUDA BF16 显存与单步吞吐及长程重建收敛效果待在目标 GPU 环境实测。

### v14 Decoder Latent Denoising（解码前潜空间去噪）

在项目环境 Python 3.12.9、PyTorch CPU 路径运行 3DWS 与配置回归测试集（`tests/world3d/test_encoder_decoder.py`、`tests/world3d/test_training_ddp.py`、`tests/world3d/test_training_io.py`、`tests/world3d/test_world_model.py`、`tests/test_config_loading.py`），通过 **182 项**、跳过 **1 项**（`test_gsplat_matches_torch_reference`，因本地无 CUDA / `gsplat` 跳过），耗时 `143.40s`，覆盖：

- `perturb_latent` 在 `latent_noise_max: 0.0` 或 `latent_noise_prob: 0.0` 下原样返回且不消耗 RNG；在 `latent_noise_max: 0.15`、`latent_noise_prob: 0.75` 下按样本独立以 75% 概率采样 $\sigma \sim \text{Uniform}(0, 0.15)$ 并在 FP32 中按分离体素 RMS 注入高斯噪声后经 `normalize_latent` 重归一化回单位 RMS，其余 25% 保持严格干净恒等映射与单位梯度；验证全零体素保持精确为零且反传梯度有限无 NaN（缩放因子 `1e-5 ** -0.5`）、非零体素梯度有限非零；
- `latent_noise_max` 为 `0.0` 与 `0.15`（默认 `latent_noise_prob: 0.75`）两种配置下的分视图反传与联合反传梯度/更新逐张量等价、解码图及时释放、干净 `views` 的 `consistency_loss` 计算及无副作用 `grad_norms` 梯度范数探测；
- 验证期 `_evaluate` 在 `0.0` 与 `0.15` 下输出严格相等的确定性指标、`compat_defaults`（`latent_noise_max: 0.0`、`latent_noise_prob: 1.0` 且双方均为 `0` 时放行 `latent_noise_prob`）对缺失相关键早期 v14 检查点的续训兼容保护与修改拒绝、双进程 CPU/Gloo DDP EMA 精确续训、以及 `latent_noise_max` / `latent_noise_prob` 在 `[0, 1]` 外的配置校验拒绝。

文件索引（`tools/check_index.py`，203 个文件）与 `git diff --check` 通过。本机无 CUDA GPU，目标 GPU 环境下真实长程训练、CUDA BF16 / `compile_decode` 吞吐及下游 `WorldModel` 100–300 步自回归 rollout 解码稳定性对比待在目标 GPU 训练机实测。

### 训练目标 v9 对数深度与梯度平衡

使用项目环境 Python 3.12.9、PyTorch 2.15.0 的 CPU FP32 路径执行 `pytest -q tests/world3d tests/test_config_loading.py`，191 项通过，1 项 CUDA `gsplat` 对齐测试跳过，耗时 193.13 秒。覆盖 1.2 m 处 10 mm 和 50 mm 深度误差的 Smooth L1 数值与反传方向、空深度掩码、非法阈值、首步及最终权重、v9 精确续训、阈值或损失权重变化拒绝续训，以及用训练目标 v8 的模型 v14 检查点做推理。

单回合 CPU 梯度校准使用 `output/3dws-encoder-decoder-cpu-final/episodes/` 中的 Godot 和 OpenGL 叠布归档，取同一回合的第 0、5、6 帧，共 6 个帧与渲染器组合。每次输入全部五路相机，渲染分辨率 `48×28`，体素网格 `16×16×8`，每体素 4 个候选 Gaussian，模型随机初始化。通过 `config/world3d-train-4h.yaml` 加载损失配置，使用与训练日志相同的探针测量首步各加权损失对 latent 的梯度 L2 范数。以下为相对 RGB 的中位比值，权重对照均使用 `β=0.01`，旧权重的值由同图梯度按权重比换算。

| 损失项 | 原权重中位比 | v9 首步权重中位比 | v9 六个样本范围 |
| --- | ---: | ---: | ---: |
| Depth | 29.29 | 1.46 | 1.12–1.79 |
| Seg | 10.15 | 1.02 | 0.71–1.72 |
| Occupancy | 4.96 | 1.40 | 0.67–3.11 |

10 mm 受控误差对照使用 Godot 归档第 0 帧的 `front_left` 和 `front_right` 相机，分辨率 `64×36`，对 601 个合格前景像素构造深度目标。同一模型前向图上，采用最终权重时，深度的加权 latent 梯度范数从旧目标（`β=1.0`、权重 `0.5`）的 `6.78e-5` 提升到 v9（`β=0.01`、权重 `0.10`）的 `1.36e-3`，约 20 倍。同期 RGB、语义和占用范数分别为 `7.03e-3`、`7.81e-3` 和 `4.54e-3`。

以上梯度结果限于单回合、随机初始化和 CPU 小网格。跨回合表现、课程后期的梯度分布、CUDA 和长程收敛待验证。

### 训练目标 v10 不透明度恢复

项目虚拟环境执行 `pytest -q -p no:cacheprovider tests/world3d tests/test_config_loading.py -k 'not gsplat_matches_torch_reference'`，CPU 路径 196 项通过，CUDA 对齐测试 1 项排除，耗时 165.61 秒。

- 合成 `8×8×8` 网格覆盖精确零和低正不透明度。占用体素获得提升不透明度的 RGB 重建梯度，并在一次 AdamW 更新后产生更高的解码不透明度。低不透明度的空体素渲染梯度为零，精确零的 L1 梯度也为零。测试同时确认深度监督能在训练渲染有覆盖时启用，以及验证的精确截断端点。
- 覆盖不透明度课程的首步、中段和目标权重、日志中活跃计数与偏置分位数、诊断开关的优化器状态等价性、v10 精确续训及 v9 EMA 推理兼容性。

CUDA `gsplat`、默认规模下的渲染开销及真实数据长程训练中的槽位存活率待验证。

### 训练目标 v11 逐类监督与前景评估

项目虚拟环境执行 `pytest -q -p no:cacheprovider tests/world3d tests/test_config_loading.py -k 'not gsplat_matches_torch_reference'`，CPU 路径 209 项通过，CUDA 对齐测试 1 项排除，耗时 156.40 秒。覆盖双进程 CPU/Gloo 回归、v11 精确续训与 v10 检查点的 v14 EMA 推理加载。

- **CPU 合成回归。** 在背景和桌面合占 95% 的两相机样本上，检查 RGB L1、SSIM 和语义 NLL 的逐类归约及 RGB、语义梯度。只预测背景和桌面的合成输出达到 95% 整图准确率，物体和左右臂 IoU 均为 `0`。用不同像素数和不同帧数的分片验证前景 PSNR、逐类 IoU，以及空前景和空并集的 JSON `null`。
- **实采归档 CPU 冒烟。** 读取 `output/3dws-encoder-decoder-cpu-final/episodes/cloth-godot.h5` 第 0 帧的 `front_left` 和 `front_right`，使用 `64×36` 渲染、`16×16×8` 网格和每体素 4 个 Gaussian。随机初始化模型的一次训练前反向得到有限的损失及 `point_input`、`decoder_input` 和 `splat_head` 非零梯度。随后验证的整图 PSNR 为 15.15 dB，物体和双臂前景 PSNR 为 10.72 dB。左右臂和物体 IoU 分别为 0.0969、0.0127 和 0.0442。

CUDA 光栅化、默认网格规模下的吞吐和真实数据长程收敛待验证。

### 梯度范数与多进程诊断

项目虚拟环境执行 `pytest -q -p no:cacheprovider tests/world3d tests/test_config_loading.py -k 'not gsplat_matches_torch_reference'`，CPU 路径 209 项通过，CUDA 对齐测试 1 项排除，耗时 145.68 秒。

- 有、无 latent 噪声的双视图合成测试均与独立 autograd 参考一致。重建项按视图均值计算 `decoder_input.weight` 和首个 latent 的梯度范数，一致性项在首个 latent 上使用完整损失权重。实际反传梯度、参数更新和解码图释放检查通过。
- 双进程 CPU/Gloo 测试确认首次采样时 rank 0 调用重建探针一次，rank 1 调用零次。启用探测并中断续训的在线权重、EMA、优化器、调度器和各 rank 随机状态与关闭诊断的连续训练逐位一致。周期诊断写入检查点，单进程测试同时核对了 `metrics.jsonl`。

目标 CUDA 多卡的 `gsplat` 路径及耗时待验证。

### v15 默认 96 通道 latent 与 GS MLP

- **CPU 回归。** 项目虚拟环境执行 `pytest -q -p no:cacheprovider tests/world3d tests/test_config_loading.py -k 'not gsplat_matches_torch_reference'`，209 项通过，CUDA 对齐测试 1 项排除，耗时 172.85 秒。覆盖 GS 两层卷积的梯度和优化器分组、不透明度初始化、v15 EMA 加载和精确续训、v14 拒绝、CPU/Gloo，以及 96 通道 v4 缓存到预测器四阶段的训练链。
- **默认规模 CPU 合成前向。** 在项目环境 PyTorch 2.15.0 的 CPU FP32 路径上，用种子 0 生成 128 个彩色点，默认配置输出 `[1,96,6,6,3]` latent 和四级占用 logits。最高分辨率不透明度形状为 `[1,48,48,24,32]`，SH 颜色与语义字段维度符合配置，全部 Gaussian 字段值有限。
- **结构计算量。** 默认自编码器有 6,898,628 个参数。最细网格上的 GS 头从 `32→928` 投影改为 `128→128→928`，每样本卷积乘加量由约 16.42 亿增至 74.74 亿。这是按网格与卷积宽度计算的理论值。

目标 CUDA 的显存峰值和实际吞吐，以及真实数据上的重建质量待验证。

### v16 可学习空体素填充

- **CPU 回归。** [本次 217 项回归](3dws-predictor.md#v16-真实帧差加权)覆盖跨帧共享填充、全空点云、填充向量梯度、打包与逐帧编码等价、v16 续训及 v15 检查点拒绝。打包与逐帧的 FP32 首层梯度绝对容差调整为 `6e-5`，FP64 梯度对照沿用原容差。
- **默认网格合成检查。** PyTorch 2.15.0 CPU，随机种子 19。仅改变角落体素内一个点的 RGB，对比两帧 `[96,6,6,3]` latent。按体素最大通道绝对差 `> 1e-6` 判定变化，距离该角落最多三格的 48 个体素发生变化，另外 60 个体素在阈值内一致。

真实叠布点云的空体素漂移和目标 CUDA 吞吐待验证。

### CUDA BF16 训练的 TF32 作用域

- **模拟 CUDA。** 修复前，两个 BF16 用例均复现训练期间 TF32 开关被关闭。修复后，五个入口用例通过，覆盖 BF16 保留两项 TF32 设置、FP32 正常退出及异常退出均恢复开关，以及 CPU 将 BF16 配置解析为 FP32。共享 `fp32_math()` 的异常恢复测试也通过。
- **CPU 回归。** 项目虚拟环境执行 `pytest -q -p no:cacheprovider tests/world3d tests/test_config_loading.py -k 'not gsplat_matches_torch_reference'`，222 项通过，其中包含五个训练入口用例。CUDA 渲染对齐测试排除 1 项。语法检查、文件索引和 `git diff --check` 通过。

CUDA 内核、吞吐及 BF16 跨修复版本续训的数值轨迹待在目标 GPU 验证。

### 训练目标 v12 渲染与相机加载优化

- **CPU 回归。** 项目虚拟环境执行 `python -B -m pytest -q -p no:cacheprovider tests/world3d tests/test_config_loading.py`，230 项通过，1 项 CUDA 对齐测试跳过，耗时 184.89 秒。覆盖 0–3 阶 SH 前向和梯度对照、退化旋转、画面边缘和全部剔除、固定体素中心及 CPU Dynamo 图捕获、相机批量传输、Windows spawn 和 CPU/Gloo 相机子集续训。gsplat 新旧投影接口使用 CPU 替身验证打包数据流。
- **实采归档 CPU 加载。** 在 Intel Core Ultra 5 125H 上读取已录制的 OpenGL 和 Godot 叠布归档各 3 帧。原始相机尺寸为 `848×480`，重采样至 `424×240`。预热后交替重复 9 轮，每轮 6 帧。全读 5 路的中位数为 `154.25 ms/帧`，范围 `129.59–174.16`。读盘前选 2 路的中位数为 `61.87 ms/帧`，范围 `54.19–69.67`。每个选中视图的图像、深度、分割和标定与全读后索引的结果逐值一致。合成归档计数确认每帧相机数组读取由 20 次降为 8 次。
- **验收范围。** 耗时覆盖归档读取、解压和重采样。CUDA 内核数值对齐、设备传输耗时、整步吞吐和显存峰值待在目标 GPU 实测。

### 按 epoch 保存与短训选优

- **CPU 回归。** 项目虚拟环境执行 `python -B -m pytest -q -p no:cacheprovider tests/world3d tests/test_config_loading.py`，233 项通过，1 项 CUDA 对齐测试跳过。合成归档覆盖提前停止后的 EMA 验证与选优、轻量最佳权重和常规权重加载、最近十份权重轮换、发布中断恢复，以及当前步和完整轮的分量汇总。双进程 CPU/Gloo 核对中断续训与连续训练的在线权重、EMA、优化器、调度器及各 rank 随机状态逐值一致。
- 默认网格与目标 GPU 上的实际权重体积、落盘耗时和训练吞吐待实测。

### 训练目标 v13 深度逐类等权与低/高 alpha 梯度稳定

- **CPU 回归与新增单元测试。** 项目虚拟环境执行 `.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/world3d tests/test_config_loading.py`（加 `--basetemp`），CPU 路径 **236 项通过**、**1 项跳过**（`test_gsplat_matches_torch_reference`，因本机无 CUDA / 未安装 `gsplat`），耗时 `216.13s`。新增 3 项单元测试覆盖：
  - `depth_loss` 在类别严重失衡（背景 60 px、桌面 35 px、左臂 2 px、右臂 2 px、物体 1 px）及部分类别被 `depth_valid` / `alpha <= 1e-4` 屏蔽时，严格按 `depth_mask` 内可见前景类数与类内像素数归一化；双高斯可微合成（`alpha = 2e-4` vs `0.8`）下 `depth_loss` 权重梯度完全一致，不再按 $1/\alpha$ 放大；单高斯常深度下 `alpha.detach()` 调制不引入压低 `alpha` 的捷径梯度；
  - `seg_loss` 在背景区 $\alpha \in \{1 - 10^{-7}, 1.0, 1 + 10^{-7}\}$ 与前景极低概率（`1e-8`、`0.0`）处均保持非零有限梯度，且 `_safe_nll` 在 $10^{-6}$ 处 $C^1$ 连续；
  - `gsplat` CPU 替身与 `_expected_depth` / `_rasterize_torch` 统一按 `alpha > 1e-6` 掩码期望深度，低 `alpha` 边缘噪点输出 `0.0` 且零梯度；同时验证 `training_objective_version == 13` 精确续训与 v12 检查点推理兼容/续训拒绝。
- **未验证项与已知限制。** 本机无 CUDA GPU 与真实 `gsplat` 运行时，CUDA `gsplat` 真实内核（`test_gsplat_matches_torch_reference`）、默认 `48×48×24` 规模真实多视角数据长程收敛及各类真实梯度范数分布待目标 GPU 环境实测。

### 自编码器训练与验证同步消除、动态编译与多进程验证预取

- **已实施优化与新增单元测试（CPU/模拟 CUDA）。**
  - `losses.py` 中深度损失与深度 MAE 改用纯稠密掩码张量算子（`torch.where` + `depth_mask.to(dtype)`），消除每微批 `depth_mask.any()` 与布尔索引；`engine.py` 将 `_step` 指标与有限性校验延后至优化器步边界与 `_evaluate` 末尾单次 `_materialize_metrics`（CUDA 训练关闭每微批 `torch.cuda.synchronize` 分段计时），并在训练/验证作用域通过 `skip_bounds_value_check()` 跳过重复 GPU 边界数值同步（外部公开入口校验保持不变）。新增单元测试验证替身 `render_gaussians` 下 `_step` 训练与评估同步计数（`any`/`item`/`tolist`/`isfinite`/布尔索引）均为 `0`，步边界单次 `.tolist()` 正常触发 `RuntimeError` / `FloatingPointError`。
  - `PointCloudAutoencoder.compile_decode(dynamic=True)` 启用动态批量编译，训练期对 `ema.model` 同步启用 `compile_decode()`；`cloud_loader(..., training=False)` 在非空验证集允许 `min(2, num_workers)` 轻量多进程预取并在结束时释放持久化 worker。新增单元测试验证 `compile_decode(dynamic=True)`、`ema.model` 同步编译、验证多进程与空验证集回退，以及全量 3DWS/配置回归。
- **未验证项与已知限制。** 本机无 NVIDIA CUDA / Triton / `gsplat` 环境（`torch 2.15.0+xpu`），真实 CUDA 流水线 `cudaStreamSynchronize` 降低幅度、Inductor 核融合与 4 小时真实多视角数据集端到端训练/验证耗时待在目标 CUDA 训练机实测。


## 2026-12-23 规范整理与 94f640e 可选性能开关 CPU 回归

- **本机验证环境**：Windows 11、Python 3.12.9、`torch 2.15.0+xpu`（无 NVIDIA CUDA GPU，未安装 `gsplat`）。
- **回归执行与结果**：
  - `tests/world3d`、`tests/test_config_loading.py`、`tests/test_episode_buffering.py` 全量回归中，既有 269 项通过、1 项 CUDA `gsplat` 对齐测试跳过；修正 4 个新增测试的传参签名笔误后，定向复跑 `tests/test_episode_buffering.py`、`tests/test_config_loading.py` 及 6 个新增 3DWS 测试，全部 **20 项通过**（另加 `test_prepare_encoding_precision_validation_and_cache_identity` 单跑通过）。
  - 剩余主项目套件（`--ignore=tests/world3d`）既有 **332 项全部通过**。
- **本轮新增覆盖范围**：
  - 配置静态校验：`validation_num_workers`、`prefetch_validation`、`packed_gaussians`、`ssim_backend`、`sparse_depthwise_backend`、`point_qk_backend`、`gaussian_feature_backend` 的合法放行与非法值拒绝；
  - `PackedGaussianGrid` 与 `decode(..., packed_gaussians=True)` 逐字段等价（含空帧与各向异性 `world_stretch`）、`_packed_opacity_bound_loss` 数值与梯度等价、`model.render` 直接接受打包结构；
  - Mock `gsplat` 校验 `render_packed_gaussian_frames` 跨帧 `radii` 清零、多分辨率分组与帧序还原、`render_gaussian_group` 空帧零梯度路径，以及 `reconstruction_terms(..., rendered_views=...)` 校验与免重复渲染；
  - `supports_triton_cuda(cpu) is False` 及四个 `*_backend` 在 CPU 上安全回退至 PyTorch 参考实现并保持数值一致，续训契约允许变更上述运行时加速与验证预取参数；
  - `prefetch_first_validation` 生命周期与 `cloud_loader` 的 `validation_num_workers` 覆盖，以及 `EpisodeWriter.attach_bundle` 在回合发布前延迟 ZIP 压缩。
- **未验证边界（待目标 CUDA 主机实测）**：
  - `sparse_cuda.py`、`point_qk_cuda.py`、`gaussian_features_cuda.py`、`ssim_cuda.py` 在 NVIDIA CUDA（SM >= 8.0）+ Triton 下的内核数值精度、吞吐与显存；
  - `packed_gaussians=True` 与 `gsplat 1.5.3` 的真实 CUDA 投影/光栅化及多卡训练表现。

## 2026-12-25 稠密深度卷积训练对照

- L4 同机交错对照（实验提交 40a005d）：批大小 2、8 次更新、16 训练帧。PyTorch 深度卷积的中位训练耗时 7.641 秒，专用 CUDA 前反向 5.720 秒；验证损失分别在 0.52705–0.52710 与 0.52692–0.52713。算子检查含 3³、7³，最大权重梯度相对 L2 约 0.0057。
- 正式训练入口复测（运行 `cafd858d-470c-4da5-bb1e-7549ae229050`，L4）：同样以批大小 2 完成 8 次更新。PyTorch 与 Triton 的中位训练耗时分别为 7.733 和 5.790 秒，含验证的墙钟耗时分别为 14.256 和 12.368 秒。两组验证损失均在 0.52692–0.52701。每次 Triton 试验记录到 176 次专用调用，PyTorch 组及验证阶段为 0 次。
- `world3d_encoder_decoder.dense_depthwise_backend` 默认为 `torch`，可在 CUDA BF16 训练中选择 `triton`。本地 Windows 验收覆盖后端配置和 CPU 回退。两轮短跑支持保留专用训练后端，更长训练和其他 GPU 的收益待测。
