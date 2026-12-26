# ByteDrive-Robotic calibrated 3D visual model

[Documentation index](../../README.md) · [简体中文](robotic-vision.zh-CN.md)

The `ByteDrive-Robotic/` subproject lives inside this repository and trains calibrated 3D visual features for robot control. It reuses completed `world3d` compact v3 archives from the parent collector via a private Python import namespace while keeping its own configuration and CLI entry point.

## Inputs, outputs, and requirements

- **Encoding inputs**: left wrist, right wrist, and overhead RGB as three `[B,3,H,W]` tensors at archive resolution, with integer-pixel-center intrinsics converted to `(0.5, 0.5)` pixel centers, OpenCV world-to-camera extrinsics, axial near/far planes, and metric workspace bounds.
- **Model output**: FP32 Level 3 volume features `[B,256,12,12,6]` after per-voxel affine-free RMSNorm (`eps=1e-5`).
- **Training supervision**: occupancy from the fused point cloud and multi-view 3DGS supervision from every synchronized view providing `rgb`, `depth`, `depth_valid`, `seg_class`, and calibration (default `training.render_size: null` keeps views at their native resolutions).
- **Pretrained backbone**: Python 3.12 with local `ByteDrive-Robotic/model/dinov3-vits16plus-pretrain-lvd1689m` weights from [facebook/dinov3-vits16plus-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vits16plus-pretrain-lvd1689m).

## Run from `ByteDrive-Robotic/`

Install the CPU dependencies from `ByteDrive-Robotic/requirements.txt` or the CUDA training dependencies (including `gsplat>=1.5.3,<1.6`) from `ByteDrive-Robotic/requirements-cuda.txt`.

```powershell
.\.venv\Scripts\python.exe -B -m robotic_vision check-data --data ../datasets_output/world3d-all-4h
.\.venv\Scripts\python.exe -B -m robotic_vision train --data ../datasets_output/world3d-all-4h
.\.venv\Scripts\python.exe -B -m robotic_vision train --data ../datasets_output/world3d-all-4h --resume
.\.venv\Scripts\python.exe -B -m robotic_vision validate output/training/vision/best.pt --num-workers 0
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
```

Relative paths in [`ByteDrive-Robotic/config/default.yaml`](../../ByteDrive-Robotic/config/default.yaml) resolve against `ByteDrive-Robotic/`. Override `collector_root` if the main repository sits elsewhere.

## Optional performance and backend switches

Defaults remain conservative (`torch` and `false`) for numerical parity and portability. These runtime options can be changed without breaking resume compatibility:

- `model.attention_backend`: `torch` (default), `cuda` (fused value aggregation), or `cuda_fused` (fused bilinear sampling and reduction); automatically falls back to `torch` on CPU or unsupported shapes.
- `training.packed_gaussians`: organize batched CUDA 3DGS with device frame indices through the parent `PackedGaussianGrid` path.
- `training.frame_stride` (default `1`), `training.shuffle_mode` (`episode_blocks` / `global`, default `episode_blocks`), `training.shuffle_block_frames` (default `64`), `training.shuffle_buffer_blocks` (default `8`), and `training.validation_fraction` (supports `0` and single-identity archives with an empty validation split): directly reuse the parent repository's `split_episode_groups`, `stride_episode_entries`, and `EpisodeFrameOrder`. Adjusting `shuffle_*` is allowed across resume (actual ordering stays pinned to the checkpoint's saved `sampling`), while changing `frame_stride` is rejected on resume.
- `training.total_steps` / `--total-steps` and `training.max_steps` / `--max-steps`: configure step-based training budgets (taking precedence over `epochs` and allowing `epochs: null`) and runtime early-stop caps, alongside `training.warmup_steps`, `supervision.gs_grid_schedule.{warmup_steps, full_prediction_steps}`, `supervision.loss_curriculum.ramp_steps`, `training.validate_every`, `training.checkpoint_every_epochs` (`0` disables epoch archives), and `training.checkpoint_every_steps` (keeps the ten latest `step_XXXXXX.pt` archives).
- `training.prefetch_batches`, `training.validation_num_workers`, and `training.prefetch_validation`: tune DataLoader prefetch depth, validation worker count, and first-validation prestart (reusing `src.training.validation_prefetch.prefetch_first_validation`).
- `supervision.ssim_backend` (`torch` / `cuda`) and `supervision.gaussian_feature_backend` (`torch` / `triton`): opt into the parent repository's CUDA/Triton operators on supported NVIDIA GPUs.
- `validate --num-workers N`: override validation DataLoader workers for standalone evaluation.

[Architecture, checkpoints, and data contract (Chinese)](robotic-vision-reference.md) · [Verification records (Chinese)](../validation/robotic-vision.md) · [Project file index (Chinese)](../Index.md)
