# ByteDrive-Robotic 标定 3D 视觉模型

[文档索引](../../README.zh-CN.md) · [English](robotic-vision.md)

`ByteDrive-Robotic/` 作为主项目内的三视角视觉子项目维护，面向机器人控制学习标定 3D 视觉特征。它通过私有 Python 命名空间复用主采集器的已完成 `world3d` 紧凑 v3 回合，同时保持独立的配置包与命令行入口。

## 输入、输出与环境要求

- **编码输入**：左腕、右腕和顶视三路原尺寸 `[B,3,H,W]` RGB 张量，以及整数像素中心内参（读取时转换为左上像素中心 `(0.5, 0.5)`）、OpenCV 世界到相机外参、轴向近远裁剪面与米制工作区边界。
- **模型输出**：经逐体素无仿射 RMSNorm（`eps=1e-5`）后的 FP32 Level 3 体素特征 `[B,256,12,12,6]`。
- **训练监督**：融合点云四级占用监督，以及同帧所有具备 `rgb`、`depth`、`depth_valid`、`seg_class` 和标定的相机 3DGS 监督（默认 `training.render_size: null`，各路使用原尺寸并按尺寸组渲染）。
- **预训练骨干**：Python 3.12 及位于 `ByteDrive-Robotic/model/dinov3-vits16plus-pretrain-lvd1689m` 的本地 [facebook/dinov3-vits16plus-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vits16plus-pretrain-lvd1689m) 权重。

## 在 `ByteDrive-Robotic/` 目录运行

CPU 检查使用 `ByteDrive-Robotic/requirements.txt`，正式 CUDA 训练与验证使用 `ByteDrive-Robotic/requirements-cuda.txt`（含 `gsplat>=1.5.3,<1.6`）。

```powershell
.\.venv\Scripts\python.exe -B -m robotic_vision check-data --data ../datasets_output/world3d-all-4h
.\.venv\Scripts\python.exe -B -m robotic_vision train --data ../datasets_output/world3d-all-4h
.\.venv\Scripts\python.exe -B -m robotic_vision train --data ../datasets_output/world3d-all-4h --resume
.\.venv\Scripts\python.exe -B -m robotic_vision validate output/training/vision/best.pt --num-workers 0
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
```

[`ByteDrive-Robotic/config/default.yaml`](../../ByteDrive-Robotic/config/default.yaml) 中的相对路径以 `ByteDrive-Robotic/` 为基准。主项目位于其他位置时，在覆盖配置中指定 `collector_root`。

## 可选性能与算子后端开关

为保证数值一致性与可移植性，以下开关默认保持保守值（`torch` 与 `false`），修改后不破坏已有检查点的精确续训契约：

- `model.attention_backend`：`torch`（默认）、`cuda`（融合聚合）或 `cuda_fused`（融合双线性采样与归约）；CPU 或不支持尺寸自动回退 `torch`。
- `training.packed_gaussians`：在 CUDA 监督路径中复用主项目 `PackedGaussianGrid` 按设备帧索引组织批量高斯。
- `training.frame_stride`（默认 `1`）、`training.shuffle_mode`（`episode_blocks` / `global`，默认 `episode_blocks`）、`training.shuffle_block_frames`（默认 `64`）、`training.shuffle_buffer_blocks`（默认 `8`）与 `training.validation_fraction`（支持 `0`，允许单身份归档无验证集训练）：完全复用主项目 3DWS 的 `split_episode_groups`、`stride_episode_entries` 与 `EpisodeFrameOrder`；续训允许调整 `shuffle_*`（实际顺序沿用检查点冻结的 `sampling`），变更 `frame_stride` 会拒绝续训。
- `training.total_steps` / `--total-steps` 与 `training.max_steps` / `--max-steps`：支持按优化器步数设置计划总预算（优先于 `epochs`，允许 `epochs: null`）与运行期提前停止上限；同时支持 `training.warmup_steps`、`supervision.gs_grid_schedule.{warmup_steps, full_prediction_steps}`、`supervision.loss_curriculum.ramp_steps`、`training.validate_every`、`training.checkpoint_every_epochs`（`0` 关闭按轮归档）与 `training.checkpoint_every_steps`（正整数归档最近 10 份 `step_XXXXXX.pt`）。
- `training.prefetch_batches`、`training.validation_num_workers` 与 `training.prefetch_validation`：分别调整训练预取批数、验证进程数及首轮验证预启动（复用主项目 `src.training.validation_prefetch.prefetch_first_validation`）。
- `supervision.ssim_backend`（`torch` / `cuda`）与 `supervision.gaussian_feature_backend`（`torch` / `triton`）：在受支持的 NVIDIA GPU 上显式启用主项目的专用 CUDA/Triton 算子。
- `validate --num-workers N`：独立验证时覆盖 DataLoader worker 数量。

[架构、检查点与数据契约](robotic-vision-reference.md) · [验收记录](../validation/robotic-vision.md) · [项目文件职责索引](../Index.md)
