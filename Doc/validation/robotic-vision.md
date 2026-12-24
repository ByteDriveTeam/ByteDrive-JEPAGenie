# ByteDrive-Robotic 视觉模型验收记录

[验收记录索引](../验收记录.md) · [技术参考](../models/robotic-vision-reference.md)

## 历史 CPU 与回归验收边界（迁移自原 `ByteDrive-Robotic/Doc/vision.md`）

- 历史自动化测试覆盖原始归档、分辨率等比缩放、图像与几何偏置、遮挡视角掩码、增强与监督隔离、ICNR、四组占用监督、小规模 CPU GS 反传、原始分辨率混批、持久 worker、验证缓存、带颜色增强时绕过缓存、短累积窗口及步级中断恢复。
- 本地曾用主采集器生成两个五视角叠布回合（共 6 帧，64×48），使用真实 DINO 权重和小网格完成 v4 一轮 CPU 训练、验证（原图、左右腕单独屏蔽与 0.7 倍亮度）、以及 v5 外部目录两轮恢复验证与双帧微批续训验证。
- 跨场景 CUDA 数值对照测试比较 RGB、深度、语义、透明度及梯度，需在安装 `gsplat>=1.5.3,<1.6` 的 CUDA 环境运行。

## 2026-12-23 规范整理与 `94f640e` 性能开关定向验证

- **环境限制说明**：
  - 本机为 Windows 11、`torch 2.15.0+xpu`（根 `.venv`）与 `torch 2.16.0` CPU（`ByteDrive-Robotic/.venv`），无 NVIDIA CUDA GPU 且未安装 `gsplat`；
  - 按本次任务“不改动依赖版本与虚拟环境”的要求，`ByteDrive-Robotic/.venv` 缺少 `h5py`，根 `.venv` 缺少 `safetensors`/`transformers`，因此**未在本机跑通完整的 `ByteDrive-Robotic/tests/test_vision.py`**（已在文档中标注为受环境限制未执行，需在同时具备 `ByteDrive-Robotic/requirements.txt` 的环境中复跑）。
- **已实际执行的验证**：
  - `compileall` 字节码语法检查覆盖 `ByteDrive-Robotic/config`、`ByteDrive-Robotic/robotic_vision` 与 `ByteDrive-Robotic/tests`（含新增的 4 个单元测试方法），全部通过；
  - `tools/check_index.py` 校验 `ByteDrive-Robotic/` 全部 23 个受控文件与根 `Doc/Index.md` 精确一一对应；
  - 使用 `ByteDrive-Robotic/.venv`（不依赖 `h5py` 的路径）定向核对 `config.validate_config`（`attention_backend`、`prefetch_batches`、`validation_num_workers`、`prefetch_validation`、`packed_gaussians`、`ssim_backend`、`gaussian_feature_backend`）、`CalibratedAttention` 在 CPU 下配置 `cuda` / `cuda_fused` 回退 `torch`、`DinoCache.encode_missing` 按需调用 `prepare` 及缓存命中跳过，以及 `robotic_vision.training.validate` 的非法 `num_workers` 拒绝，实测输出 `ROBOTIC SMOKE OK`（退出码 0）。
- **未验证项（待目标环境实测）**：
  - 完整 `ByteDrive-Robotic` `unittest discover -s tests` 归档与训练链路回归；
  - `attention_cuda.py`、`attention_sampling_cuda.py`、`packed_gaussians`、`ssim_backend="cuda"`、`gaussian_feature_backend="triton"` 与 `gsplat 1.5.3` 在 NVIDIA CUDA（SM >= 8.0）上的数值等价、吞吐与峰值显存。

## 2026-12-25 稠密深度卷积训练对照

- L4 同机交错对照（实验提交 40a005d）：热 DINO 缓存、16 次更新，每轮 123 训练帧及 41 验证帧。PyTorch 深度卷积的中位训练耗时 19.818 秒，专用 CUDA 前反向 18.127 秒；整轮耗时分别约 26.018 和 24.216 秒。验证损失在 0.37265–0.37381，峰值显存中位值相差约 1.6 MiB。
- 正式训练入口复测（运行 `e2649d63-2f39-42e5-93ef-fa1f12688295`，L4）：保持热 DINO 缓存与相同帧数，PyTorch 与 Triton 的中位训练耗时分别为 10.859 和 10.987 秒，整轮耗时分别为 15.638 和 15.706 秒。两次 Triton 试验分别记录到 1178 次专用调用，验证损失均在 0.37283–0.37379。正式入口未复现提速，保留 PyTorch 深度卷积路径。

## 2026-12-25 共享 3DGS 分段投影

- 四场景合成用例（运行 `e676c2c8-2298-4fc5-9cbd-399ee91ad463`）：共 65536 个高斯和 16 个相机，前向由 16.343 降至 6.678 毫秒，前反向合计由 35.034 升至 40.111 毫秒，CUDA stream 同步次数由 17 降至 7。前向与逐场景参考一致，跨场景梯度为 0，最大梯度相对 L2 约 1.81e-7。
- Robotic 模型实际输出复测（运行 `e2649d63-2f39-42e5-93ef-fa1f12688295`，L4）：两个仿真验证帧共生成 74248 个高斯。相对现有批量渲染，分段投影的中位纯渲染耗时由 4.785 降至 3.832 毫秒，从 RGB 到渲染的整段耗时由 44.702 降至 43.775 毫秒，渲染输出最大相对 L2 约 3.89e-7。分段原型留在实验分支，正式训练和推理沿用现有渲染路径。
