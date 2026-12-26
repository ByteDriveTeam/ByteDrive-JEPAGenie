# ByteDrive-Robotic

Calibrated 3D visual features for robot control. The encoder consumes the left wrist, right wrist, and overhead RGB images. Training supervises occupancy from the fused point cloud and Gaussian splats from all synchronized RGB-D and semantic views.

## Run from the subproject checkout

Use Python 3.12 and local `model/dinov3-vits16plus-pretrain-lvd1689m` weights from the official [DINOv3-S+ model](https://huggingface.co/facebook/dinov3-vits16plus-pretrain-lvd1689m). Prepare the CUDA PyTorch environment with `requirements-cuda.txt` for training or use `requirements.txt` for the CPU checks. Set `collector_root` in a YAML override when the ByteDrive-JEPAGenie checkout is outside the configured location.

```powershell
.\.venv\Scripts\python.exe -B -m robotic_vision check-data --data ../datasets_output/world3d-all-4h
.\.venv\Scripts\python.exe -B -m robotic_vision train --data ../datasets_output/world3d-all-4h
.\.venv\Scripts\python.exe -B -m robotic_vision train --data ../datasets_output/world3d-all-4h --resume
.\.venv\Scripts\python.exe -B -m robotic_vision validate output/training/vision/best.pt
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
```

Pass `--config` to `check-data` or `train` to override [defaults](config/default.yaml). An empty or comment-only override uses the defaults. Relative paths resolve against this checkout. Set `output` or pass `--output` to save checkpoints to any writable directory, including a separate drive. Budgets support epoch mode (`training.epochs`) and step mode (`training.total_steps` / `--total-steps`, taking precedence over `epochs` and allowing `epochs: null`) with an optional `training.max_steps` / `--max-steps` early-stop cap, alongside `warmup_steps`, `gs_grid_schedule.{warmup_steps, full_prediction_steps}`, `loss_curriculum.ramp_steps`, `validate_every`, `checkpoint_every_epochs`, and `checkpoint_every_steps` (archiving `step_XXXXXX.pt`). To extend a run, increase `training.epochs` or `training.total_steps` and run `train --resume`. After moving a run, point `--output` at the copied training directory and `--data` at the copied archives.

`validate` uses the saved split. Use `--data DIR --saved-split` to locate that split after moving the archives, or use `--data DIR` to evaluate every eligible episode in DIR. Pass `--num-workers N` to override validation DataLoader workers.

CUDA training defaults to 2 frames per microbatch and 4 accumulation steps. It writes `steps.jsonl` every 50 updates and updates `last.pt` every 500 updates. Run `train --resume` with a v8 checkpoint to continue at the saved frame position. The encoder runs a single DINO pass per resolution group to sample real 16×16 image patches at 16 px intervals.

Validation follows the training precision. Pass `--precision fp32` or `--precision bf16` for standalone validation. Set `training.dino_cache_dir` during training, or pass `--dino-cache-dir` for standalone validation. Training and validation at the same precision share cached features when brightness and color gain are both disabled for training.

Episode splitting, frame striding, and shuffling reuse the parent 3DWS implementation (`data.world3d.split_episode_groups`, `stride_episode_entries`, and `src.training.episode_sampling.EpisodeFrameOrder`), defaulting to `training.frame_stride: 1`, `training.shuffle_mode: episode_blocks`, `training.shuffle_block_frames: 64`, and `training.shuffle_buffer_blocks: 8`, and allowing `training.validation_fraction: 0` (skips validation and does not publish `best.pt`). Optional performance and sampling switches (`model.attention_backend`, `training.packed_gaussians`, `training.prefetch_batches`, `training.validation_num_workers`, `training.prefetch_validation`, `training.shuffle_mode`, `training.shuffle_block_frames`, `training.shuffle_buffer_blocks`, `supervision.ssim_backend`, `supervision.gaussian_feature_backend`) can be adjusted without breaking resume compatibility (actual ordering stays pinned to the checkpoint's saved `sampling`, while changing `frame_stride` is rejected on resume).

For training on a BF16-capable NVIDIA GPU with Triton and gsplat, use `python -m robotic_vision train --config config/robotic-train-4h.yaml`. It uses microbatches of two with four accumulation steps, compiles the volume encoder for full batches, and keeps the frozen DINO weights in BF16. The DINO cache is used for validation because training retains RGB augmentation. See the [L4 training comparison](../Doc/performance/world3d.md#cuda-训练预设对照) for timings and first-use compilation costs. Existing checkpoints record their own DINO weight precision.

[中文](README.zh-CN.md) · [Model guide](../Doc/models/robotic-vision.md) · [Architecture and data contract (Chinese)](../Doc/models/robotic-vision-reference.md) · [File index (Chinese)](../Doc/Index.md)
