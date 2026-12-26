# ByteDrive-Robotic

面向机器人控制的标定 3D 视觉特征。编码器读取左腕、右腕和顶部 RGB。训练使用融合点云监督占用，并使用同帧所有齐备的 RGB-D 和语义图监督 3DGS。

## 在子项目目录运行

使用 Python 3.12，按官方 [DINOv3-S+ 模型](https://huggingface.co/facebook/dinov3-vits16plus-pretrain-lvd1689m)准备本地 `model/dinov3-vits16plus-pretrain-lvd1689m` 权重。正式训练在 CUDA PyTorch 环境按 `requirements-cuda.txt` 准备依赖，CPU 检查使用 `requirements.txt`。主项目位于其他位置时，在配置覆盖中指定 `collector_root`。

```powershell
.\.venv\Scripts\python.exe -B -m robotic_vision check-data --data ../datasets_output/world3d-all-4h
.\.venv\Scripts\python.exe -B -m robotic_vision train --data ../datasets_output/world3d-all-4h
.\.venv\Scripts\python.exe -B -m robotic_vision train --data ../datasets_output/world3d-all-4h --resume
.\.venv\Scripts\python.exe -B -m robotic_vision validate output/training/vision/best.pt
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
```

`check-data` 和 `train` 接受 `--config` 覆盖[默认配置](config/default.yaml)。空文件或纯注释文件使用默认值。相对路径以子项目根目录为基准，可通过 `output` 或 `--output` 将检查点写入外部磁盘的可写目录。训练支持按轮数（`training.epochs`）或按步数（`training.total_steps` / `--total-steps`，优先于 `epochs`，允许 `epochs: null`）设置预算，并用 `training.max_steps` / `--max-steps` 设置提前停止上限；同时支持 `warmup_steps`、`gs_grid_schedule.{warmup_steps, full_prediction_steps}`、`loss_curriculum.ramp_steps`、`validate_every`、`checkpoint_every_epochs` 与 `checkpoint_every_steps`（归档 `step_XXXXXX.pt`）。扩训时增加 `training.epochs` 或 `training.total_steps`，再执行 `train --resume`。迁移后用 `--output` 指定复制的训练目录，用 `--data` 指定复制的归档。

`validate` 使用保存的验证划分。迁移归档后用 `--data DIR --saved-split` 恢复原验证回合，单独传入 `--data DIR` 会评估该目录下全部合格回合。可传 `--num-workers N` 覆盖验证 DataLoader 进程数。

CUDA 训练默认每微批并行 2 帧、累积 4 次，每 50 次优化更新写入 `steps.jsonl`，每 500 次更新 `last.pt`。通过 `train --resume` 从 v8 检查点保存的帧位置恢复。编码器按分辨率组执行单次 DINO 前向，以 16 px 间隔采样原图内的完整 16×16 patch。

验证默认跟随训练精度，独立验证可传 `--precision fp32` 或 `--precision bf16` 覆盖。可用 `training.dino_cache_dir` 指定特征缓存目录，独立验证可传 `--dino-cache-dir`。关闭训练的亮度和颜色增益后，训练和同精度验证可以共享缓存。

数据切分与采样完全复用主项目 3DWS 逻辑（`data.world3d.split_episode_groups`、`stride_episode_entries` 与 `src.training.episode_sampling.EpisodeFrameOrder`），默认 `training.frame_stride: 1`、`training.shuffle_mode: episode_blocks`、`training.shuffle_block_frames: 64`、`training.shuffle_buffer_blocks: 8`，并支持 `training.validation_fraction: 0`（无验证集时跳过验证且不发布 `best.pt`）。可选性能与采样开关（`model.attention_backend`、`training.packed_gaussians`、`training.prefetch_batches`、`training.validation_num_workers`、`training.prefetch_validation`、`training.shuffle_mode`、`training.shuffle_block_frames`、`training.shuffle_buffer_blocks`、`supervision.ssim_backend`、`supervision.gaussian_feature_backend`）可在续训时调整（实际帧序沿用检查点冻结的 `sampling`，修改 `frame_stride` 会拒绝续训）。

在支持 BF16、已安装 Triton 和 gsplat 的 NVIDIA GPU 上，使用 `python -m robotic_vision train --config config/robotic-train-4h.yaml`。该预设使用微批 2、梯度累积 4，编译满批体素编码器并将冻结的 DINO 权重常驻 BF16。训练保留 RGB 增强，DINO 特征缓存用于验证。计时和首次编译开销见 [L4 训练对照](../Doc/performance/world3d.md#cuda-训练预设对照)。既有检查点记录各自的 DINO 权重精度。

[English](README.md) · [模型指南](../Doc/models/robotic-vision.zh-CN.md) · [架构与数据契约](../Doc/models/robotic-vision-reference.md) · [文件索引](../Doc/Index.md)
