# Push T MeanFlow 模型结构与损失

[模型与训练索引](../模型与训练.md)

独立 Push T 的 MeanFlow 模型结构版本为 v3：保留Patch内轻量卷积、物块时间RoPE、动作AdaLN和只读条件K/V，时间条件改用官方MeanFlow的角频率尺度与两套独立MLP。旧v1/v2模型检查点不能续训或直接采样，需要重新训练；原始episode、离线标准化JSON和共享桌面投影表保持兼容，可直接复用。

## 模型结构

骨干12个Block，每个Block包含Full→Low→Low。Full为384维、8头×48维，FFN为384→1536→SwiGLU→768→384；Low为96维、4头×24维，FFN为96→384→SwiGLU→192→96。每层Low独立降维，在96维内执行注意力/FFN残差，再将处理增量升维回384维。骨干升维前对增量执行RMSNorm；解码Low使用RMSNorm(z_after)-RMSNorm(z_before)，避免门控后微小增量被归一化放大，保留AdaLN-Zero的零门控和小门控幅度关系。

BlockAttnRes沿深度对已完成Block的残差和当前部分残差加权，查询只决定权重，K使用RMSNorm、V保持内容值。Full的注意力/FFN和两个Low分支都从384维聚合结果读取输入；Low内部仍是普通96维残差。供AdaFuse使用的是每个完整Block最后的完整状态，不是其残差增量。

AdaFuse对12个完整状态分别RMSNorm，用可学习的`[12,384]` logits按深度softmax加权。权重逐通道独立，跨样本、时间和token共享；不做空间池化，不做融合后Norm。内容与CLS使用同一组融合权重。下游模块在入口执行自身的Pre-Norm。

骨干Pre-Norm使用RMSNorm，解码头2个Block使用标准LayerNorm版AdaLN-Zero。时间`t`与`t-r`各自经过多频cos/sin和独立MLP，再相加为384维时间条件。每个时间变量默认128个频率，形成256维编码；角频率`omega_k=exp(-log(10000)*k/128)`，相位直接为`time*omega_k`，不乘2π、不乘1000。最高角频率为1，约0.159周期/单位时间，`time_max_period`控制最低频率，不是最高周期数。两套MLP均为256→384→384、SiLU，线性权重按std=0.02初始化、偏置为0，与官方实现的时间条件定义一致。

9个动作分别嵌入32维，按顺序拼接后经288→384→384的SiLU MLP生成动作条件。时间/动作条件相加后，各层生成独立的缩放、偏移和门控。动作不进入骨干，也不作为注意力token。JVP经过完整的两路时间条件分支。最终速度线性层前使用RMSNorm，输出速度不再归一化。

全部token注意力调用PyTorch原生SDPA；显式布尔掩码中True表示可读取，`is_causal=False`。同块双向、跨块因果；查询按行分块调用SDPA，各块读取当前窗口内完整允许历史，不跨训练窗口。正常前向允许SDPA自行选择后端；MeanFlow JVP范围明确使用原生Math后端保证forward-AD兼容，不使用第三方或自定义注意力内核。

图像token采用3DRoPE，Full每个轴16维、Low每个轴8维；三轴为窗口内时间/行/列，每窗时间从0开始。物块token同样启用RoPE，但H/W坐标为0，仅T轴旋转；面ID和局部行列使用学习编码，只进入Q/K。没有学习的时间查表。默认`max_blocks=20`，对应30 Hz下2秒窗口，超过上限在Patch编码前报错；设0可取消资源保护，不是位置表容量。更改源采样率或窗口长度时需匹配这个块数上限。三角函数在FP32计算后再转为当前注意力dtype，避免BF16先量化大相位。

## CLS、寄存器和掩码

每个三帧块有一个CLS，内容初始为零；学习查询只投影进Q/K，不直接加入V或残差。CLS读取当前及全部历史的可见内容和寄存器，所有token都不能读取任何CLS。内容线性层/FFN无偏置，因此把所有V清零后CLS也为零。改变CLS查询不改变内容token输出。

默认每块4个标准可学习寄存器，参数在时间块间共享，初始标准差为1e-6。骨干寄存器可按块因果规则读写内容，不能读CLS；不参与随机遮蔽，不输出为MeanFlow预测目标，不参与VISReg。解码噪声区有4个可更新寄存器，条件区另提供同一组参数形成的4个只读K/V槽位；条件区不运行噪声状态更新。

每个episode在所有有效内容token上随机选择`floor(mask_ratio*N)`个遮蔽，默认75%，不规定各块保留比例。动态图像patch由三帧内实例图是否包含T、pusher或动态杂物判定；物块力patch标为动态。令动态占比为q、实际总遮蔽率为r、差异为g，静态边际概率为`r-q*g`，动态为`r+(1-q)*g`；默认g=0.05，即相差5个百分点。随机排列后的系统抽样同时保留这些边际概率和固定遮蔽总数；极端r时缩小不可行的差异以保持概率合法。

被遮位置保留张量槽位，但所有层不可读取其K/V，输出为停止梯度的零；它不进入条件、损失和VISReg。CLS与寄存器不参与这次抽样。某块没有可见内容时，CLS仍可读历史；整个前缀都没有真实可见内容时，该CLS输出为零并跳过遮蔽视图的全局损失。padding由block_valid独立隔离。SDPA空行仅开放独立零K/V，正常行不加入该槽位，避免NaN且不改变正常注意力权重。

## 局部输入编码

视觉、桌面力、物块力各有一个独立轻量局部编码器；物块四侧共享物块编码器。视觉在各Patch内展开语义/实例嵌入，形成25通道。每个局部编码器采用三帧2×2卷积到32维，再做固定低通下采样；默认四阶段宽度32/64/128/192、深度1/1/2/1，分辨率8×8/4×4/2×2/1×1。空间核分别5/3/1/1，核为1时省略空间算子，只执行RMSNorm和通道MLP；可配置核也会受当前分辨率约束。

所有扩展均在Patch内进行。偶数网格使用归一化四点二项式低通及半格采样相位，保持几何中心；2×2到1×1采用对称平均，不继续构造大padding卷积。滤波器是固定buffer；通道MLP使用GELU、无偏置线性及学习LayerScale。最后RMSNorm和线性层投影到384维。按`encoder_patch_batch`分块编码，启用检查点时只保存底层输入视图，Patch拷贝、类别展开和CNN激活在反向重算。

视觉与桌面力输出逐位置拼接，经RMSNorm和线性层融合为384维。默认图像64个内容token、物块4面×4个token，共80个内容token，再加4个寄存器和1个CLS。位置编码始终对应原始Patch网格，不把局部编码器内部的小网格当成骨干位置。

默认输入参数2,438,592，全模型31,374,336。时间条件参数493,056（两套各246,528），相比v2全模型31,127,808增加246,528；骨干/解码Block规模不变。相较v1输入38,046,720、全模型66,875,904，分别减少约93.59%和53.09%。这是参数数量，不是GPU吞吐或训练效果结论。

## 损失与采样

MeanFlow预测下一块的全部融合内容特征和CLS。观测条件只使用当前块可见内容及4个固定寄存器K/V；当前CLS不进入条件。动作只通过AdaLN，缺少的前一块动作使用零PAD嵌入。9个动作严格保留时间顺序，不求和或无序池化。

每层仅更新一个目标块的80个带噪内容、4个噪声寄存器和1个带噪CLS。它们作为85个Q读取同一份84槽位观测条件K/V及本块噪声K/V；条件不产生Q、不经过解码FFN，也不被噪声更新。Full直接归一化/投影条件，Low用本层384→96投影后再读取；没有条件detach，梯度仍回到骨干。CLS始终不作为K/V。

所有相邻块对折叠到批维独立处理，噪声之间的注意力只在各自目标块内部，不跨预测时间块。条件/目标采用共同空间位置和相对T=0/1：图像使用(0,y,x)/(1,y,x)，物块使用(0,0,0)/(1,0,0)以及相同的学习面/局部坐标。AdaLN中的r/t是去噪时间，不是场景T坐标。

真实目标x，噪声ε，`z=(1-t)x+tε`，`v=ε-x`；JVP沿`(v,0,1)`计算du/dt。使用原论文形式的`u_target=(v-(t-r)du/dt).detach()`，而不是只detach导数校正。x经带噪输入、条件分支及VISReg的梯度保留。内容与CLS预测误差分别求均值后等权合并，采用一步采样`x=ε-u(ε,0,1)`。

对每个相邻块对先计算`E_i=0.5*(mean(content_error^2)+mean(cls_error^2))`，再使用停止梯度的权重`w_i=(E_i+meanflow_weight_eps)^(-meanflow_weight_power)`，`L_MF=mean(stopgrad(w_i)*E_i)`。默认power=1、eps=0.001；power=0恢复普通MSE。权重逐块对计算，不在整个batch先求误差，也不把权重归一化为和1。与官方的逐图像平方和不同，这里保留内容/CLS等权均值，eps相应定义在该均值尺度；eps=0.001是原论文示例值，官方JAX配置使用0.01。加权损失在power=1时易接近1，不能单靠该数值判断收敛，需同时看未加权误差。

默认25%的块对独立采样`r<t`，其余设`r=t`；后者校正项为0，提供瞬时速度学习锚点。仍使用logit-normal(-0.4,1.0)采样，不对JVP或目标另行截断。校正项、回归目标、平方误差及权重在FP32形成；BF16只用于可配置的网络计算。旧的独立损失调用若未包含权重配置，保留普通MSE语义；旧模型检查点仍按结构版本拒绝加载。

VISReg只接收AdaFuse融合后的384维CLS，不接收局部token，也不额外做逐样本RMSNorm。它包含：

1. 同一块/历史范围的完整与遮蔽视图到两者均值的不变性MSE。
2. 原始全局表征逐通道std的scale项。
3. 中心化后除以停止梯度std，再经随机单位方向投影和高斯分位数排序匹配的shape项。
4. 批均值的center项。

完整/遮蔽视图分别计算分布项后等权合并；有效CLS不足两个时跳过该视图的分布统计。样本轴是有效窗口/块，不是空间位置。DDP各rank独立采样随机投影并计算本地全局CLS统计；梯度累积不等于扩大VISReg的统计批次。

`L=L_MF+visreg_weight*((1-visreg_mix)*L_invariance+visreg_mix*(L_scale+L_shape+L_center))`。默认外权重0.1、内部混合0.9、1024个随机投影，均在中央配置。

## 公开模型接口

`WorldModel.encode(batch, visible=None)`返回未做输出Norm的`features[B,K,P,D]`、`cls[B,K,D]`、可见性和有效性。`model(batch)`/`compute_loss`返回总损失及分量；`sample_next(features,visible,actions,generator=...)`返回`[B,P+1,D]`，最后一项是CLS；`rollout`接收`[B,horizon,9]`动作窗，在潜变量空间连续生成。

## 设计来源

损失/结构按数学定义独立实现，未引入第三方训练框架或复制论文仓库代码。参考：

- [Attention Residuals](https://github.com/MoonshotAI/Attention-Residuals)
- [LeWAM AdaFuse](https://arxiv.org/html/2609.27455v3)
- [MeanFlow](https://arxiv.org/html/2505.13447v1)
- [官方MeanFlow时间编码](https://github.com/Gsunshine/meanflow/blob/main/models/models_dit.py)
- [官方MeanFlow损失与采样](https://github.com/Gsunshine/meanflow/blob/main/meanflow.py)
- [VISReg](https://arxiv.org/html/2606.02572v1)
- [DiT AdaLN](https://github.com/facebookresearch/DiT)
- [DINOv2寄存器](https://github.com/facebookresearch/dinov2)
- [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention)

[训练、数据与标准化](meanflow-training.md) · [MeanFlow 验收](../validation/meanflow.md)
