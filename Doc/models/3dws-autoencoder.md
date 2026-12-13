# 3DWS point-cloud autoencoder

[Documentation index](../../README.md) · [简体中文](3dws-autoencoder.zh-CN.md)

The 3DWS autoencoder trains on completed original `world3d` episodes. Each sample pairs `point_cloud/xyz` in world meters with `point_cloud/color` (uint8 RGB) and uses the episode's saved workspace bounds.

**Voxel occupancy.** A single cloth-folding point cloud voxelized on a 48 × 48 × 24 grid, with projections along all three axes.

![Voxel occupancy and orthographic projections of a cloth-folding scene](../media/3dws-cloth-voxel-occupancy.png)

## Model input and output

`PointCloudAutoencoder.encode(xyz, rgb, bounds)` serializes variable-length packed point clouds into sample-isolated 32-point patches along two alternating 3D Morton space-filling curves, appends a 10D eigendecomposition-free local geometry descriptor from dual-order Gaussian-weighted moments, and processes per-point features through four serialized local attention blocks (`16→16→32→32` channels, QK-Norm, 3D continuous RoPE, and multiscale isotropic Gaussian distance decay). Non-empty voxels apply mean and max pooling followed by independent 32-channel RMSNorms and a `64→32` linear projection into a `32→64→96→128` sparse backbone and three Pre-Norm residual fusion convolutions on the coarsest grid. RMSNorm follows the latent projection at each voxel, giving the default shape `[B,64,6,6,3]`. `decode(latent, bounds)` takes a `[B,2,3]` tensor of workspace bounds, upsamples via 3D-ICNR-initialized convolutions and pixel shuffle, applies per-voxel `LayerNorm` after each refinement stage, and predicts occupancy at four scales. At the highest resolution it emits textured Gaussians (25 channels per Gaussian) with centers and local standard deviations in meters and continuous 6D orientations (first two columns of the Gram-Schmidt orthonormal local axes matrix) in the world coordinate frame.

The encoder isolates samples via per-sample patch offsets and batch-indexed voxel keys. Serialization quantization, local geometry moments, 3D RoPE, and Gaussian distance decay are all scaled by each sample's shortest metric voxel edge so that geometry is isotropic in world space and invariant to uniform workspace scaling, eliminating 16-NN neighborhood search and edge activation checkpointing.

Occupancy targets follow point presence in each voxel. At the finest scale, an anchor contributes Gaussians to reconstruction whenever its `3×3×3` neighborhood contains a target point. Anchors with an entirely point-free neighborhood receive only the Gaussian background loss, with near-zero opacity and white texture.

## Training and checkpoints

The coordinate loss finds local nearest neighbors in both directions. Multiple points can select the same Gaussian, and multiple Gaussians can select the same point. Each direction applies Smooth L1 in units of the shortest voxel edge, and the center-spacing loss discourages Gaussians at the same anchor from clustering. Color and continuity reuse the coordinate distances to select up to `color_top_k` Gaussians per point, with a default of 16. Training objective v6 keeps uniform view masking unchanged while balancing gradient magnitudes via class-balanced Focal + Soft Dice occupancy, recalibrated `loss_weights` with a cosine `loss_curriculum`, periodic gradient-norm logging (`grad_norm_log_every`), and loss-only foreground/dynamic weighting (`z > table_height_m + height_margin_m` and newly occupied finest-grid voxels relative to the previous sampled frame).

Train from original point-cloud archives with `train-3dws-encoder-decoder`. A v13 checkpoint stores the EMA weights used for validation and separate online weights for exact resume. Each complete epoch saves a checkpoint and the five most recent are retained. Mid-epoch saves use `last.pt`. `best.pt` tracks the lowest validation loss evaluated at the final target `loss_weights`. Use `--resume latest` to continue the current run. Inference and v4 latent cache generation (`encoding_revision: 4`) require v13, and exact resume requires training objective v6.

CUDA defaults to BF16 autocast with FP32 geometry, 6D rotation orthonormalization, and losses. CPU uses FP32. The LR warms up over 5% of planned optimizer updates and then follows cosine decay. Set the per-rank `accumulation_steps` in the YAML to increase the effective batch. Training shuffles episode blocks of 64 frames and mixes frames across each group of eight blocks. Four persistent workers per rank prefetch two batches each. Set `num_workers: 0` for synchronous loading and `shuffle_mode: global` for a global permutation in a new run. [Training dependencies](../usage/setup.md#training-dependencies) · [Default settings](../../config/default.yaml)

```powershell
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-encoder-decoder --data output/3dworldsimulator --output output/training/3dws-encoder-decoder --device cpu
```

On a CUDA/NCCL host, launch two ranks from the project environment with `python -m torch.distributed.run --standalone --nproc-per-node=2 -m src.cli train-3dws-encoder-decoder --device cuda`. Both ranks use the same dataset and output path.

[Architecture, losses, and resumption (Chinese)](3dws-autoencoder-reference.md) · [Collect point clouds](../data/world3d.md) · [Train the predictor](3dws-predictor.md)
