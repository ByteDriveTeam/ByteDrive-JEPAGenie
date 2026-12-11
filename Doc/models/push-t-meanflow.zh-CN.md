# Push T MeanFlow 世界模型

[文档索引](../../README.zh-CN.md) · [English](push-t-meanflow.md)

## 训练数据

内置训练器读取符合复杂环境 Push T 数据契约的紧凑 HDF5（`schema_version=2`、`array_archive_version=3`）。采集回合和紧凑导出的 `arrays.h5` 都可作为输入，前提是保留连续源帧、前向光流配对、所选相机的 RGB、深度、光流及掩码、语义和实例分割，以及桌面和物块力图。离线统计默认扫描 `output/datasets`，也可通过 `training.data` 指向符合该契约的档案目录。NPY/PNG 导出供外部工具使用。

[采集 Push T 数据](../data/push-t.zh-CN.md)

## 结构与兼容性

当前 v3 模型使用 Full/Low 骨干、BlockAttnRes、AdaFuse、只读内容 CLS、寄存器、MeanFlow 和全局 VISReg。桌面力与物块力独立编码并做离线标准化。v3 使用 Patch 内轻量卷积、动作 AdaLN、时间 RoPE 和只读条件 K/V，去噪时间按 MeanFlow 角频率及独立双 MLP 编码，损失使用停止梯度的自适应权重并记录稳定性指标。默认输入编码约 2.44M 参数，全模型约 31.37M 参数。旧 v1/v2 检查点需重新训练，可复用符合契约的采集数据、标准化统计和投影表。

## 训练、验证与采样

先安装[可选训练依赖](../usage/setup.zh-CN.md#训练依赖)。在 `output/datasets` 准备好兼容回合后，计算统计、训练并验证检查点。最后一条示例使用连续 9 个动作采样 latent。

```powershell
.\.venv\Scripts\python.exe -m src.cli stats
.\.venv\Scripts\python.exe -m src.cli train
.\.venv\Scripts\python.exe -m src.cli validate output/training/run/last.pt
$episode = 'path/to/push-t-episode.h5'  # 改为原始回合路径
.\.venv\Scripts\python.exe -m src.cli sample output/training/run/last.pt $episode --block 3 --actions W,W,W,W,W,W,A,A,A --output output/training/sample.npz
```

默认训练窗口为 2 秒、步长 1 秒，按 0–2、1–3、2–4 秒切分。30 Hz 下每窗 60 帧，共 20 个三帧块。训练集和验证集先按源回合划分，再在加载时丢弃源回合末端标注不全的块和不足 2 秒的尾窗。更改窗口或步长时，可复用原标准化，使用新的训练输出目录启动训练。

默认 100 个 epoch 中，第 97–100 个 epoch 强制使用 FP32，第 99–100 个 epoch 仅训练 MeanFlow 预测头。进入这两个阶段时，CUDA 按最长真实窗口探测前向、反向显存，自适应调整批大小与梯度累计，保持 `批大小 × 累计步数 × GPU 数` 恒定。CPU 始终使用 FP32 和配置的批大小。冻结范围及续训约束见 [精度退火](meanflow-training.md#精度退火与预测头微调)。

[配置、续训与采样细节](meanflow-training.md#使用方式)
