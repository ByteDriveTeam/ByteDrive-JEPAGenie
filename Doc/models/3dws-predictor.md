# 3DWS action-conditioned predictor

[Documentation index](../../README.md) · [简体中文](3dws-predictor.zh-CN.md)

## Inputs and prediction

The predictor reads eight consecutive latent frames and one `[B,2,7]` action condition built from adjacent bimanual commands. Each arm contributes six normalized pose increments and the binary gripper target for the current integration interval. It predicts the next latent on the frozen encoder's grid. Preparing training data requires continuous, evenly spaced point-cloud frames and valid actions on the same source timeline. Set `world3d.point_cloud.depth_every: 1` with depth-derived clouds, or use `geometry` and retain `robot/` arrays.

The v10 predictor encodes pose increments at Fourier frequencies π, 4π, and 16π. Even-numbered layers use two levels of temporal memory, with LayerNorm before each gate and separate normalization of each memory FiLM input. The prediction head applies per-voxel RMSNorm to the projected latent, with 64 channels by default. `forward_step` returns both the prediction and memory for the next step. Pass `None` at the beginning of an independent trajectory. `forward_windows` processes multiple known-history windows.

[Frame timing and action alignment (Chinese)](../architecture/world3d-latents.md#动作与观测时间轴)

## Cache and four-stage training

Train the v10 predictor from stage 1 with an existing v4 latent manifest, or generate one with `prepare-3dws-world-model`, the raw archive directory, and a v9 autoencoder checkpoint. Stages 1 and 2 use teacher forcing, with input noise added in stage 2. Stages 3 and 4 run autoregressively. Use the same manifest across stages, `--init-from` for the previous stage, and `--resume latest` within a stage.

Run `train-3dws-world-model --stage 1` with the manifest path returned by preparation. The default rollout is 8 steps in stages 1–3, and 16 in stage 4. Set `world3d_world_model.stage4_rollout_steps` to change the last stage. [`world3d_world_model`](../../config/default.yaml)

The example uses episodes from the four-hour cloth preset. Set `$data` to your original episode directory when using another collection.

```powershell
$data = 'datasets_output/world3d-cloth-4h'
$encoder = 'path/to/encoder-v9.pt'  # Replace with the autoencoder checkpoint path
$manifest = (.\.venv\Scripts\python.exe -B -m src.cli prepare-3dws-world-model --data $data --encoder-checkpoint $encoder | ConvertFrom-Json).manifest
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-world-model --stage 1 --manifest $manifest --output output/training/3dws/stage1
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-world-model --stage 2 --manifest $manifest --init-from output/training/3dws/stage1/last.pt --output output/training/3dws/stage2
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-world-model --stage 3 --manifest $manifest --init-from output/training/3dws/stage2/last.pt --output output/training/3dws/stage3
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-world-model --stage 4 --manifest $manifest --init-from output/training/3dws/stage3/last.pt --output output/training/3dws/stage4
```

[Training details and memory interface (Chinese)](3dws-predictor-reference.md) · [Train the autoencoder](3dws-autoencoder.md) · [CPU validation record (Chinese)](../validation/3dws-predictor.md#v10-fourier-动作编码)
