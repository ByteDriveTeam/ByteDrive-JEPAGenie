# 3DWS action-conditioned predictor

[Documentation index](../../README.md) · [简体中文](3dws-predictor.zh-CN.md)

## Inputs and prediction

The predictor reads eight consecutive latent frames and one `[B,2,7]` action condition built from adjacent bimanual commands. Each arm contributes six normalized pose increments and the binary gripper target for the current integration interval. It predicts the next latent on the frozen encoder's grid. Preparing training data requires continuous, evenly spaced point-cloud frames and valid actions on the same source timeline. Set `world3d.point_cloud.depth_every: 1` with depth-derived clouds, or use `geometry` and retain `robot/` arrays.

The predictor defaults to 384 features and 12 attention heads of 32 channels each. Attention applies per-head FP32-accumulated RMSNorm (QK-Norm) to Q and K before rotation; ten heads apply joint time and XYZ RoPE with per-axis bases `[32.0, 16.0, 16.0, 4.0]`, and two match content directly. Every frame reads all voxels in its own and earlier frames, using dynamically compiled `flex_attention` block-sparse causal masks on Triton-capable CUDA devices. Override `dim`, `heads`, `ffn_mult`, `film_hidden`, `no_rope_heads`, and `rope_base` under `world3d_world_model` through `--config`.

The predictor encodes pose increments at Fourier frequencies π, 4π, and 16π. Even-numbered layers use two levels of temporal memory initialized from their first inputs, with log-uniform multi-timescale gate bias initialization (1.5–8 frames for low level, 8–64 steps for high level). The first history frame bypasses memory modulation, the first window of a stream bypasses high-level modulation, and both levels apply symmetric parallel additive FiLM directly to frames 2–8 and the query. The prediction head applies per-voxel RMSNorm to the projected latent, with 96 channels when using the default v17 autoencoder. `forward_step` returns the prediction and memory for the next step. Pass `None` at the start of a stream. `forward_windows` processes multiple known-history windows.

[Frame timing and action alignment (Chinese)](../architecture/world3d-latents.md#动作与观测时间轴)

## Cache and four-stage training

Train from stage 1 with a v4 latent manifest at `encoding_revision: 6`. Generate it with `prepare-3dws-world-model`, the raw archive directory, and a v17 autoencoder checkpoint. Offline encoding defaults to `encoding_precision: fp32` and optionally accepts `bf16` on CUDA (storing FP32 shards while tagging the cache manifest identity separately). Stages 1 and 2 use teacher forcing; stage 2 injects per-frame independently scaled AR(1) temporally correlated noise and renormalizes back onto the unit-RMS latent manifold. Stages 3 and 4 carry memory, their latest eight predictions, and the last ground-truth latent between blocks.

All four stages weight voxel half-MSE by the channel RMS change between consecutive ground-truth latents. The weighted mean divides by the sum of voxel weights for each target frame. `dynamic_voxel_alpha` defaults to `4.0`. Set it to `0.0` to give all voxels equal weight. The reported prediction and copy-last errors use the same weights.

Preparation builds a contiguous cache beside the manifest. Training builds the same cache on first use of an existing v4 manifest. With `latent_cache_dtype: auto`, CUDA BF16 training packs and caches latents in FP16 (half the size of FP32), while FP32 validation and stage-4 `fp32_epochs` tail fine-tuning read exact FP32 ground truth from the `v4/` shards. `world3d_world_model.latent_residency: auto` checks the CUDA training budget first, then host memory, and uses a read-only mapping when the arrays exceed either budget. Use `host` to start with RAM or `mmap` to read from the mapping directly. Training reports the selected tier, payload size, and `fp32_source` in `latent_io`. [Cache contract](../architecture/world3d-latents.md)

Run `train-3dws-world-model --stage 1` with the manifest path returned by preparation. In all four stages, training streams start four frames apart, with initial histories such as 1–8, 5–12, and 9–16. The streams predict frame by frame, so targets can recur in adjacent streams. Each optimizer update processes one block per active stream, with 8 steps in stages 1–3 and 16 by default in stage 4. The default four-block stream covers up to 32 or 64 prediction steps, respectively. Backpropagation truncates every 8 prediction steps by default, with activation checkpointing enabled. Each completed epoch in stages 3 and 4 reports held-out errors and sample counts at steps 16, 32, and 64. [`world3d_world_model`](../../config/default.yaml)

Each stage restarts LR warmup and cosine decay. The default peak rates are `3e-4`, `3e-4`, `1.5e-4`, and `7.5e-5`. Budgets support epoch mode (`epochs`) and step mode (`total_steps` / `--total-steps`, taking precedence over `epochs` and allowing `epochs: null`), along with `warmup_steps`, `noise_ramp_steps`, and per-stage `fp32_steps` (replacing `fp32_epochs` with exact mid-epoch switching). `last.pt` stores the complete state for `--resume latest`. The ten most recent `epoch_XXXXXX.pt` / `step_XXXXXX.pt` files and `best.pt` store weights and metadata for inference or stage transfer. The default cadence is one save per epoch (`checkpoint_every_epochs: 1`; set `0` to disable), and `checkpoint_every_steps` optionally saves `last.pt` and `step_XXXXXX.pt` by optimizer step. Stage 2 runs 16 open-loop steps on up to 32 fixed held-out windows at each epoch end, at `total_steps`, at a `--max-steps` stop, and on periodic `validate_every` checks. It selects `best.pt` by the lowest `validation_open_loop.loss` and logs clean teacher-forced loss under `validation`. When no full window is available, regular checkpoints are still saved. Stages 1, 3, and 4 select by the lowest `validation.loss`, including periodic validation when enabled and validation at a `--max-steps` stop. Stages 3 and 4 report 16-, 32-, and 64-step open-loop metrics after each completed epoch (in epoch mode) and on reaching `total_steps`.

`min_lr_ratio: 0.05` sets the cosine endpoint to 5% of each stage's peak (`3.75e-6` in stage 4). During the tail specified by `fp32_epochs` or `fp32_steps`, `fp32_ema_decay: 0.99` caps EMA decay so the validation weights track recent updates more closely. Stage 4 uses the final four epochs by default and the final 2,000 optimizer steps in the 4-hour preset. [Schedule and resume compatibility](3dws-predictor-reference.md#四阶段训练检查点与续训)

Checkpoints expose the EMA weights used for validation. Use `--resume latest` to restore the online model, optimizer, RNG, and streams for the current stage. Use `--init-from` to start the next stage with the previous stage's saved inference weights and the same manifest and architecture. Stage transfer and exact resume require v16 checkpoints. Exact resume checks the training stream stride, `dynamic_voxel_alpha` and, in stage 2, the selection metric. Checkpoints from the previous training schedule can be used for inference or stage transfer at the compatible version. The inference loader also accepts v15 predictors for their matching v15 autoencoder latents.

The example uses episodes from the four-hour cloth preset. Set `$data` to your original episode directory when using another collection.

```powershell
$data = 'datasets_output/world3d-cloth-4h'
$encoder = 'path/to/encoder/best.pt'  # Replace with the autoencoder checkpoint path
$manifest = (.\.venv\Scripts\python.exe -B -m src.cli prepare-3dws-world-model --data $data --encoder-checkpoint $encoder | ConvertFrom-Json).manifest
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-world-model --stage 1 --manifest $manifest --output output/training/3dws/stage1
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-world-model --stage 2 --manifest $manifest --init-from output/training/3dws/stage1/last.pt --output output/training/3dws/stage2
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-world-model --stage 3 --manifest $manifest --init-from output/training/3dws/stage2/best.pt --output output/training/3dws/stage3
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-world-model --stage 4 --manifest $manifest --init-from output/training/3dws/stage3/last.pt --output output/training/3dws/stage4
```

On a CUDA/NCCL host, run stage 1 with two ranks using `python -m torch.distributed.run --standalone --nproc-per-node=2 -m src.cli train-3dws-world-model --stage 1 --manifest $manifest --device cuda`. Batch size and accumulation are per rank.

Full distributed groups can start reducing ready gradients during the last TBPTT backward pass. Incomplete groups reduce after local backpropagation. Both paths weight gradients by the actual global prediction-target count. When compilation is enabled, distributed training compiles the Transformer one block at a time so earlier-ready gradients can reach the reducer during backpropagation.

[Training details and memory interface (Chinese)](3dws-predictor-reference.md) · [Train the autoencoder](3dws-autoencoder.md) · [CPU validation record (Chinese)](../validation/3dws-predictor.md#阶段-2-开环选优)
