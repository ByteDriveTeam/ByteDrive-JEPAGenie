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

## 2026-12-26 接入 3DWS `adamw_param_groups` 与移除旧 LR 兼容

- **变更范围**：
  - `ByteDrive-Robotic/robotic_vision/training.py`：`TRAINING_OBJECTIVE_VERSION` 由 `2` 升级为 `3`（`VERSION = 8` 不变）；接入主项目 `src.training.optimizer.adamw_param_groups`，分离 `decay` 与 `no_decay` 两组参数；移除旧版 `legacy_lr` 与缺省 `schedule_total_steps` 兼容分支；在恢复分支加载优化器前校验参数组数量一致。保持 `warmup_cosine`、`min_lr_ratio: 0.05`、扩训及所有自定义 CUDA/Triton 算子不变。
  - `ByteDrive-Robotic/tests/test_vision.py`：补充隔离导入断言、新增 `test_volume_adamw_param_groups_exempt_norms_biases_and_query`、在 `test_epoch_checkpoint_resume` 中补充 `training_objective_version == 2` 及单参数组检查点拒绝测试、将 `test_extend_completed_legacy_training_at_lr_floor` 更新为 `test_extend_completed_training_at_lr_floor` 以验证两组学习率在扩训下限同步推进。
- **已实际执行的验证**：
  - `ByteDrive-Robotic/.venv` 执行 `python -B -m compileall -q ByteDrive-Robotic/config ByteDrive-Robotic/robotic_vision ByteDrive-Robotic/tests`：退出码 0（`COMPILEALL OK`）。
  - 根 `.venv` 执行 `python -B tools/check_index.py`：退出码 0（`Index OK: 245 files`）。
  - `git diff --check`：退出码 0（无空白或格式错误）。
  - 根 `.venv`（仅在内存桩补齐缺失的 `safetensors.torch` 顶层导入，`torch`/`h5py`/`yaml`/`numpy` 与主项目 `src.training.*`、`data.world3d` 均为真实模块）运行定向验证脚本 `verify_adamw_groups.py`：退出码 0，通过全部检查：
    - 隔离命名空间成功加载 `src.training.optimizer.adamw_param_groups` 与 `src.training.schedule.warmup_cosine` 且未污染宿主模块或 `sys.path`；
    - 小规模 `VolumeModel` 参数完整且互不相交地分为 2 组（`decay=85`、`no_decay=128`），按模块类型逐参数核对无误；零梯度 `AdamW` 单步（`weight_decay=0.5`）后 `query`、`attention[0].offsets.bias`、`splats[-1].bias` 逐位不变且 `values.weight` 严格衰减；`warmup_cosine(..., 10, 0.2, min_lr_ratio=0.05)` 步进 13 步验证预热、余弦与超期扩训下限两组学习率完全一致；
    - Mock 数据入口实跑 `_train()`：新建 1 轮训练写出 `training_objective_version == 3`、`version == 8`、`schedule_total_steps == 1` 且两组 `param_groups` 均为下限 `floor`；拒绝 `training_objective_version == 2`（报错含“训练目标版本不匹配”）；拒绝 `training_objective_version == 3` 但 `param_groups` 仅 1 组的检查点（报错含“优化器参数组与当前训练代码不兼容”）；将目标轮数延长至 `3` 续训时两组学习率均以 `floor` 推进且 `schedule_total_steps` 保持 `1`、`scheduler.last_epoch == 3`。
- **未验证项（环境限制，待目标环境复跑）**：
  - 本机两个虚拟环境依赖分离（`ByteDrive-Robotic/.venv` 缺少 `h5py`，根 `.venv` 缺少 `safetensors`/`transformers`），**未执行完整的 `ByteDrive-Robotic` `unittest discover -s tests` 归档与训练链路回归**；需在完整安装 `ByteDrive-Robotic/requirements.txt` 的环境中复跑。
  - 本机无 NVIDIA CUDA GPU 且未安装 `gsplat`，**未在 CUDA/Triton 真机上实跑训练与自定义算子端到端回归**；代码审阅确认所有自定义算子均无状态且不含 `nn.Parameter`。
