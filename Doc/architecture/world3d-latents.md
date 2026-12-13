# 3DWS 动作对齐与 latent 缓存契约

[架构与数据契约索引](../架构与数据契约.md)

## 动作与观测时间轴

3DWS 动作条件预测器读取逐帧对齐的彩色点云和 `robot/cartesian_action`。预测 `z_{t+1}` 时，历史为 `z_{t-7}…z_t`，当前动作条件由 `a_{t-1}` 和 `a_t` 构造。多步训练每次向前滑动一帧并读取下一步的动作条件。教师强制补入真实 latent，自回归补入预测 latent。视频播放帧率与此时间轴无关。

单步模型条件为 `float32[B,2,7]`，手臂顺序为左、右。尾轴依次为相邻命令平移差除以工作区边长（3 维）、相邻命令的世界系最短旋转向量除以 π（3 维），以及当前积分区间的夹爪二值伺服目标（1 维，开为 1、闭为 0）。夹爪实测开度记录在 `robot/cartesian_state[..., 9]`，可在伺服目标保持期间继续变化。数据入口 `data.world3d.latent_windows.action_conditions(previous, current, bounds)` 从原始命令目标生成该布局。

默认配置每 5 个记录帧归档一次深度点云。预测器训练要求逐记录帧点云，可用 `world3d.point_cloud.depth_every: 1` 或 `geometry` 模式，并保持 `world3d.record_robot_arrays: true`。四小时叠布预设以 10 Hz 对齐保存点云、状态和命令，物理以 450 Hz 积分。

## 缓存格式与窗口索引

离线 HDF5 缓存 v4 每回合保存源帧号、每帧 `[2,7]` 条件、FP32 latent 和窗口索引。默认每帧 latent 为 `[64,6,6,3]`，由自编码器 Encoder 在投影后逐体素做 RMSNorm 生成，分片写入 `v4/` 目录，manifest 按含版本的内容摘要命名。

一个预测 `H` 步的训练窗口读出 `8+H` 帧 latent 和 `H` 组动作条件，从末个历史帧的命令开始。观测须连续等间隔，构造预测条件的相邻命令须有效。终止观测可作为监督目标。窗口索引保留全部有效起点，每条记录的长度字段截到 16 步。读取时按同一回合中连续有效起点的数量恢复完整长度，以支持超过 16 步的第 4 阶段。缓存身份包含源回合、Encoder 权重摘要、网格、通道、编码设备及 PyTorch 版本。manifest 按固定阈值保存窗口计数，准备命令另按本次配置报告各阶段可用窗口数。

6D 旋转与 Pre-Norm 升级后的 Encoder（v12）生成的 v4 缓存身份含 `encoding_revision: 3`。原 v4 manifest 可直接用在对应的预测器训练链。同一训练链应使用同一个 manifest。

预测器训练从 `packed-v1/<manifest 名称>/`（FP32）或 `packed-v1/<manifest 名称>-<dtype>/`（BF16/FP16）读取派生缓存。准备命令或使用已有 manifest 的第一次训练逐回合解压 v4 分片，生成连续的 `latents.npy` 和 `conditions.npy`、窗口数组 `windows.npy` 以及每回合帧和窗口偏移 `index.json`。其中 `conditions.npy` 保持 FP32，`latents.npy` 按 `latent_cache_dtype`（`auto` 在 CUDA BF16 训练时解析为 `bf16`）存储为 `float32`、`float16` 或 `uint16`（BF16 原位字节序）。派生缓存按 manifest 与精度加锁构建并原子发布。同一 manifest 与精度的训练集、验证集和四个阶段共享一份连续缓存。原 manifest 仍是检查点中的数据身份。

连续数组以只读方式映射。默认先检查目标 CUDA 设备能否同时容纳缓存和训练峰值，包括当前阶段需要的精度、微批、优化器和跨块状态；多卡 DDP 时每张卡仅按本 rank 实际消费的帧区间（训练流与常规验证流并集）预算并常驻对应分片。显存不足时检查 RAM，默认上限为实时可用物理内存的一半（同节点按 `local_size` 均分）。两层均不足时从映射按批读取；未命中分片的区间（如阶段末长程验证）自动回退到 mmap。CUDA 常驻直接在设备上组批，主机读取路径按存储精度页锁定传输当前微批，进入 FP32 验证或退火阶段时仅在微批边界转换为 FP32。训练 JSON 的 `latent_io` 提供驻留层级、本地与总字节数、精度、分片标记、缓存路径、复用状态和回退原因。损坏的派生缓存可将对应的 `packed-v1` 目录移开后重新构建。

训练与常规验证从每条至少包含一个完整阶段窗口的连续段生成有序流。默认 `stream_non_overlapping: false` 下块间的预测目标互不重叠，连续段末尾的短块仍参与监督；设为 `true` 时相邻流之间额外跳过 8 帧历史，使包含历史帧在内的完整流窗口也严格互不重叠。教师强制为每块读取真实历史，开环训练从每条流的首块读取真实历史，后续各块只读取当前动作及监督目标。训练结果中的 `train_windows` 和 `validation_windows` 统计实际分块，准备命令的 `windows_by_stage` 仍统计缓存的完整滑窗起点。

[原始回合字段](world3d-modalities.md) · [预测器结构与训练参考](../models/3dws-predictor-reference.md)
