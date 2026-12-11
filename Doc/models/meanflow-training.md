# Push T MeanFlow 数据、训练与恢复

[模型与训练索引](../模型与训练.md)

## 使用方式

先安装 [可选训练依赖](../usage/setup.zh-CN.md#训练依赖)。以下命令使用项目虚拟环境。

将下方 YAML 覆盖项保存为 `config/local.yaml` 后，在项目根目录运行。

```powershell
.\.venv\Scripts\python.exe -m src.cli stats --config config/local.yaml
.\.venv\Scripts\python.exe -m src.cli train --config config/local.yaml
.\.venv\Scripts\python.exe -m src.cli train --config config/local.yaml --resume output/training/run/last.pt
.\.venv\Scripts\python.exe -m src.cli validate output/training/run/last.pt
.\.venv\Scripts\python.exe -m src.cli sample output/training/run/last.pt output/datasets/episode.h5 --block 3 --actions W,W,W,W,W,W,A,A,A --output output/training/sample.npz
```

`--config`可省略，此时使用中央默认配置。相对路径均基于项目根目录；`--block`从0计数。采样明确接收前一块、当前块、预测块共9个离散动作，预测块动作由调用方规划提供。`--samples`控制随机样本数，`--seed`控制采样随机性；默认从配置读取。

推荐仅写覆盖项：

```yaml
training:
  data: output/datasets
  statistics: output/training/statistics.json
  output: output/training/run
  device: cuda
  batch_size: 1
  accumulation_steps: 8
  window_s: 2.0
  window_stride_s: 1.0
```

Linux CUDA多卡启动：

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 -m src.cli train --config config/local.yaml
```

CPU使用FP32；CUDA按配置使用BF16或FP32。训练支持 DDP，已验证Windows CPU/Gloo双进程，Linux CUDA/NCCL尚待目标机验收。本机PyTorch构建的Windows `torchrun --standalone`集合点默认请求libuv但构建未包含它；CPU分布式测试使用原生FileStore，不修改PyTorch或安装额外组件。

## 数据与离线标准化

当前模型专用于复杂环境 Push T。训练从符合 Push T 数据契约的紧凑 HDF5（`schema_version=2`、`array_archive_version=3`）读取连续源帧的重叠窗口，只解码当前窗口的已归档模态。采集回合或保留所需模态、帧配对和元数据的紧凑 `arrays.h5` 均可作为输入。每个窗口在加载时切分，沿用档案的数值编码、精度和单位。

`training.window_s=2.0`、`training.window_stride_s=1.0`：按0–2、1–3、2–4…秒切分，区间左闭右开。换算使用各源回合记录的`simulation.frame_hz`，不取当前采集配置冒充源频率；窗口和步长都必须精确对应完整三帧块。默认30 Hz下窗口为60帧/20块，步长30帧/10块。先按原有规则丢弃源回合末端标注不全的三帧块，再生成完整窗口；不跨回合，不补造尾窗，窗口本身不额外丢三帧。20秒源回合若有600个标注完整帧则产生19个窗口，最后一个为18–20秒；若末端丢块后只有597帧则产生18个窗口，最后一个为17–19秒。更改窗口或步长时使用新的训练输出目录，不能直接精确续训旧设置。

按三帧、32×32原始Patch独立分组，输出以块末端为时间边界。局部编码不跨原始Patch或时间块。保留块末端的前向光流，例如当前块1→2、2→3、3→4，下一块目标4→5、5→6、6→7。完整模态的可用时刻晚于块末帧RGB的曝光时刻；调用方按完整模态实际可用时刻提供条件。尾部不足三帧或包含无光流末帧的块丢弃；回合内部配对缺失/源帧不连续会报错。

预处理输入及模型接口：

| 名称 | 批次形状 | 内容 |
| --- | --- | --- |
| image | B,T,9,H,W | 标准化RGB3、深度1、深度有效性1、光流2、光流有效性1、可见性1 |
| table | B,T,4,H,W | 对齐并标准化的桌面力3、桌面覆盖有效性1 |
| cube | B,T,F,3,Hf,Wf | 标准化物块各面的Fn/Fu/Fv |
| semantic / instance | B,T,H,W | 原始类别ID，模型分别查嵌入表 |
| actions | B,T | 离散动作词表索引 |
| dynamic | B,K,P | 动态内容patch分类，不含CLS/寄存器 |
| block_valid | B,K | 完整块/padding有效性 |

桌面力投影针对内置固定table_top：根据记录的SurfaceSpec及桌面几何偏移恢复世界坐标，使用记录内外参投影格子中心，将N/源格的Fn/Fu/Fv以双线性权重散射到邻近4个像素。完整落入视野的格子权重和为1，保持三通道合力；画面外的力不重新归一化到画面内。投影后的桌面输入为N/目标像素，物块仍为N/局部格；两者独立统计。对齐桌面接触位置，不消除物体高度视差。

固定源/目标索引与权重保存为统计JSON旁的`*.projection.npz`，统计和所有训练进程直接复用。数据集及回合内标定/桌面不同会报错，不在热路径重新求映射。外部可动桌面场景需先明确提供世界几何，当前不会猜测它的变换。

`stats`先冻结episode训练/验证划分，再只遍历训练集完整块，在固定空间处理后计算float64流式均值和总体标准差：

- RGB先转[0,1]，分R/G/B统计；深度使用米；光流分du/dv统计，保留有效的静止零值。
- 桌面力与物块力分别按Fn/Fu/Fv统计；物块四侧共享该类统计量，包含无接触零值，不做log变换。
- 无效深度/光流不计入统计，标准化后填零且保留有效性标记。零方差通道记录constant，安全尺度为1。
- JSON保存训练/验证清单、文件SHA256、通道统计、预处理契约及身份摘要；投影表有独立校验和。改变数据、预处理或统计会拒绝精确续训。

先按episode冻结训练/验证划分，再在各自集合内切窗，重叠窗口不会泄漏到另一集合。每个完整窗口是一个训练/验证样本；兼容不同采样率时，batch仍只在时间尾部补齐。标准化继续只遍历训练源回合的完整块，每个源帧只统计一次，不按窗口重复加权；窗口参数不改变标准化契约，旧统计缺少采样率时从源文件补读，可直接复用。完整输入分支不随机遮蔽，遮蔽分支共享全部参数；不缓存学习中的骨干特征，不增加EMA教师。

训练打乱、梯度累积和学习率调度均以窗口批次计数，`batch_size`/`accumulation_steps`对应窗口数。配置乘积定义每卡目标有效批量；精度退火可以调整两者的运行值，保持该乘积与每epoch优化器步数不变。窗口/步长变更会改变每个epoch的步数，精确续训会拒绝此类配置漂移。从20秒整回合训练切换时使用新的`training.output`启动训练，原始数据和统计无需重建。

## 精度退火与预测头微调

中央默认配置：

```yaml
training:
  precision: bf16
  batch_size: 1
  accumulation_steps: 16
  epochs: 100
  precision_annealing:
    fp32_epochs: 4
    head_only_epochs: 2
    adaptive_batch: true
    memory_fraction: 0.85
```

| Epoch（从1计数） | 精度 | 训练范围 | 总损失 |
| --- | --- | --- | --- |
| 1–96 | CUDA BF16 / CPU FP32 | 全部参数 | MeanFlow + VISReg |
| 97–98 | FP32 | 全部参数 | MeanFlow + VISReg |
| 99–100 | FP32 | MeanFlow预测头 | MeanFlow |

FP32阶段关闭autocast；训练前向、JVP、反向中的FP32矩阵乘法/卷积均关闭TF32。模型参数和AdamW状态一直保持FP32，不在切换时重置权重、动量或学习率。`fp32_epochs`包含仅训练预测头的epoch，`head_only_epochs`不能超过它；短于4/2 epoch的训练按末尾区间重叠执行，例如总计3 epoch时第1个全模型FP32、最后2个仅训练预测头。两个计数均设0可关闭退火。`max_steps`仅用于提前停止，不会把未执行的末尾阶段提前。

预测头包含`decoder`、`time_condition`、`action_condition`、`decoder_registers`、`output_norm`和`output`。`tokenizer`、骨干`blocks`、`adafuse`、`cls_query`、骨干`registers`、共享的`force_face/force_row/force_col`位置参数全部冻结；编码器设为eval，并在no_grad下生成完整/遮蔽特征。遮蔽和MeanFlow噪声仍随机采样，VISReg保留为诊断数值但不进入总损失。DDP在冻结时重建reducer，仅等待可训练参数的梯度；优化器保留全部参数组，冻结参数没有梯度，也不会被AdamW动量或weight decay改变。

CUDA首次进入全模型FP32和仅训练预测头阶段时，使用训练集中最长的真实窗口，重复拼成候选微批次，执行无更新的真实前向/反向显存探测。候选BS取配置`batch_size * accumulation_steps`的约数，最多为每卡实际窗口数；二分选择预算内最大的候选，累计步数取该乘积除以BS。预算为`memory_fraction * (CUDA空闲显存 + 当前PyTorch预留显存)`，另为尚未分配的AdamW状态、优化器临时量和DDP梯度桶预留空间。所有rank对每次候选取最小可用性，因此统一采用最吃紧GPU可承受的BS。探测不更新参数/优化器状态，清空探测梯度并还原训练随机状态；只在阶段切换时执行。并发任务后来抢占显存等运行中变化不会触发逐步重调。

例如配置BS=4、累计4，每卡有效批量为16；FP32探测得到BS=2时累计变为8，冻结骨干后探测得到BS=8时累计变为2。实际结果取决于显存，默认BS=1无法再缩小；若单窗口也无法满足预算，明确报错。CPU没有CUDA显存探测，维持配置BS和累计步数；`adaptive_batch: false`也保留配置值，精度切换和冻结照常执行。

每epoch末尾不足有效批量的更新按实际窗口数归一化，末微批次不满BS时不会获得过高权重。学习率总步数始终为`ceil(每卡窗口数 / 配置有效批量) * epochs`。维持有效批量并不保证改变BS前后梯度完全相同：VISReg仍按微批次的有效CLS计算，随机遮蔽/噪声也随微批次布局变化。

检查点增加`phase_plans`和`training_phase`，保存各阶段的实际精度、BS、累计步数及冻结标记。续训复用已探测的阶段计划与批次游标，不重新探测当前阶段；尚未进入的阶段在首次进入时选择。`metrics.jsonl`增加`phase`、`precision`、`head_only`、`batch_size`、`accumulation_steps`和全局`effective_batch_size`，epoch仍从0记录。独立`validate`沿用检查点最后执行阶段的精度、BS和总损失定义。

模型权重结构仍为v3，旧检查点可继续推理/验证；缺少退火配置的历史训练快照不被自动改写。将新退火方案加入旧训练或修改其阶段参数会触发现有的精确续训配置校验，需启动新训练。数据集、标准化、投影和采样格式不变。

## 检查点与运行产物

训练采用AdamW、预热/余弦调度、梯度裁剪和累积；可配置骨干激活检查点。检查点只在优化器步边界原子保存，包括模型、优化器、调度器、所有rank随机状态、epoch/批次游标、累计裁剪步数、完整配置、数据划分、标准化和投影。相同后端/精度/world size/config/data的续训已检查逐位一致；路径、设备、停止步数和loader进程数可迁移，但不保证跨设备逐位一致。仅加载本项目可信检查点。

`metrics.jsonl`记录各损失、CLS平均std/有效秩、学习率、处理帧吞吐、CUDA峰值显存，以及以下稳定性指标：

| 指标 | 定义 |
| --- | --- |
| meanflow_raw_mse / meanflow_weight_mean | 未加权的平均E_i、平均停止梯度权重 |
| meanflow_correction_rms / meanflow_velocity_rms | `(t-r)*du/dt`及v的RMS，内容/CLS仍等权 |
| meanflow_correction_ratio | 上述两个RMS的比值，包含r=t时的零校正样本 |
| meanflow_residual_rms_p95 / p99 | 当前微批次各块对sqrt(E_i)的分位数，非逐元素分位数 |
| meanflow_unequal_fraction | 当前微批次r<t的实际比例，小样本会偏离25% |
| grad_norm / grad_clipped | 累积完成且DDP同步后的裁剪前梯度范数、是否超过clip_grad |
| grad_clip_fraction | 从本次训练起点累计裁剪步数/优化器总步数，检查点保存并续接计数 |

模型损失/诊断是优化器步最后一个微批次的rank0数值，不是整个累积窗口或所有rank的统计；验证将窗口微批次的标量按窗口数加权平均，返回`windows`及有可用窗口的源`episodes`数，因此分位数和比值不是全验证集重算值。裁剪统计对应实际优化器步。日志吞吐包含训练数据等待和阶段显存探测，不包含离线统计和模型初始化；重叠帧重复计入处理量，DDP吞吐按rank0处理帧数×world size估算，不代表唯一样本数。显存探测结束后重置CUDA峰值，后续`peak_memory_bytes`从该阶段开始累计，不包含探测候选的峰值。

`validate`使用检查点内冻结验证清单及窗口设置，`--data`可重定位数据根目录；`sample`使用检查点内标准化与投影，即使外部统计文件不存在仍可推理。`--block`仍为原始回合的全局块号，使用当前默认设置训练的检查点只编码截至该块的最近2秒，开头不足2秒时使用已有前缀，不加载未来帧。旧v3检查点继续使用其保存的窗口或整回合设置，模型权重结构版本不变。输出NPZ包含内容特征、CLS和动作/来源元数据，首版不提供像素解码器、控制策略或规划器。

## 测试与来源

`tests/meanflow/test_world_model.py`覆盖因果性、遮蔽值/梯度、全遮块、只读CLS、零V查询隔离、寄存器、AdaFuse、5个百分点边际概率、时间JVP有限差分、完整目标停梯度、BF16与采样；新增Patch间隔离、常量/棋盘格低通、镜像中心相位、分辨率受限核、动作仅AdaLN、有梯度的只读条件、目标块之间隔离及物块时间/局部位置对齐。`tests/meanflow/test_learning_pipeline.py`覆盖投影守恒、统计训练集隔离、零方差、批次补齐、统计漂移、单进程中途续训逐位一致、检查点独立采样、旧检查点明确拒绝及历史采集配置继续可读。`tests/meanflow/test_ddp_learning.py`使用CPU/Gloo FileStore覆盖JVP、空验证分片及双进程续训。

`python -m scripts.verify_world_model --blocks 3 --output output/training/verification-v3 --default-model`无损复制真实记录的显式9帧片段，分别检查默认架构和缩小模型的训练/验证/采样。它拒绝覆盖已有片段；更换输出目录可重跑。报告包含结构版本及分组件参数量。片段CPU验证不替代完整episode、Linux CUDA显存/吞吐、多卡NCCL或学习效果验收。

v3 验收记录中的真实连续短跑复用已有9帧片段及其统计，默认宽度/深度完成20步；证据为`output/training/stability-v3/report.json`，实际配置及逐步日志保存在`real-default/`。短跑仅覆盖数值稳定性与接口，不能据此推断收敛或证明比旧版更稳定。

[MeanFlow 模型结构与损失](meanflow-architecture.md) · [训练验收](../validation/meanflow.md)
