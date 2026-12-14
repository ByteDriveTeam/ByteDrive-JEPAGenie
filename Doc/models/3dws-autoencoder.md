# 3DWS point-cloud autoencoder

[Documentation index](../../README.md) · [简体中文](3dws-autoencoder.zh-CN.md)

The 3DWS autoencoder trains on completed original `world3d` episodes. Each sample pairs `point_cloud/xyz` in world meters and `point_cloud/color` (uint8 RGB) for encoding with aligned multi-view `rgb`, `depth`, `depth_valid`, `seg_class`, and camera calibration for 3DGS supervision ([the 4-hour collection preset](../../config/world3d-cloth-4h.yaml) records all five cameras at `every: 5`), using the episode's saved workspace bounds.

**Voxel occupancy.** A single cloth-folding point cloud voxelized on a 48 × 48 × 24 grid, with projections along all three axes.

![Voxel occupancy and orthographic projections of a cloth-folding scene](../media/3dws-cloth-voxel-occupancy.png)

## Model input and output

`PointCloudAutoencoder.encode(xyz, rgb, bounds)` serializes variable-length packed point clouds into sample-isolated 32-point patches along two alternating 3D Morton space-filling curves, appends a 10D eigendecomposition-free local geometry descriptor from dual-order Gaussian-weighted moments, and processes per-point features through four serialized local attention blocks (`16→16→32→32` channels, QK-Norm, 3D continuous RoPE, and multiscale isotropic Gaussian distance decay). Non-empty voxels apply mean and max pooling followed by independent 32-channel RMSNorms and a `64→32` linear projection into a `32→64→96→128` sparse backbone and three Pre-Norm residual fusion convolutions on the coarsest grid. RMSNorm follows the latent projection at each voxel, giving the default shape `[B,64,6,6,3]`. `decode(latent, bounds)` takes a `[B,2,3]` tensor of workspace bounds, upsamples via 3D-ICNR-initialized convolutions and pixel shuffle, applies per-voxel `LayerNorm` after each refinement stage, and predicts occupancy at four scales. At the highest resolution it emits 3D Gaussians (default 32 per voxel, 29 channels per Gaussian): world-space metric centers, independent three-axis scales (`0.05e–0.75e`), continuous 6D orientations, shifted/scaled/clamped `[0,1]` opacities (`opacity_margin: 0.05`, `opacity_init: 0.05`), degree-1 SH color coefficients (`sh_degree: 1`), and 4 foreground semantic probabilities (`table`, `left_arm`, `right_arm`, `object`).

The encoder isolates samples via per-sample patch offsets and batch-indexed voxel keys. Serialization quantization, local geometry moments, 3D RoPE, and Gaussian distance decay are all scaled by each sample's shortest metric voxel edge so that geometry is isotropic in world space and invariant to uniform workspace scaling, eliminating 16-NN neighborhood search and edge activation checkpointing.

Both training and inference render active Gaussians filtered strictly by `opacity > 0` via `gsplat.rasterization(..., render_mode="RGB+ED")` on CUDA or an equivalent pure-PyTorch differentiable EWA reference rasterizer on CPU.

## Training and checkpoints

Training objective v10 supervises geometry, appearance, and semantics through differentiable multi-view 3DGS rendering: `L1 + (1 - SSIM)` RGB loss (with training-time random solid backgrounds over `seg == 0` pixels), masked foreground log-depth Smooth L1 loss, unified 5-class `[1 - alpha, P_1..P_4]` NLL semantic segmentation loss, four-scale class-balanced Focal + Soft Dice auxiliary occupancy, L1 opacity sparsity regularization, dual-view latent consistency, pre-decode latent denoising perturbation (`latent_noise_max: 0.15`, `latent_noise_prob: 0.75`, perturbing 75% of samples with Gaussian noise scaled by voxel RMS and re-normalizing via `normalize_latent` while keeping 25% strictly clean to harden the decoder against downstream predictor rollout drift), a cosine `loss_curriculum`, and periodic gradient-norm logging (`grad_norm_log_every`). With `depth_smooth_l1_beta: 0.01`, the depth loss enters its linear region at about 1% relative depth error. The first 20% of planned updates ramp the RGB, depth, semantic, occupancy, and opacity weights to `1.0`, `0.10`, `0.05`, `0.15`, and `0.01`. Opacity sparsity starts at zero. During training, opacity uses a straight-through gradient and reconstruction renders low-opacity Gaussians in point-cloud-occupied voxels at a minimum opacity of `2.5 / 255`. Validation and inference render with the clamped decoder opacity. The training log records the distribution of active Gaussians per voxel and quantiles of the opacity bias.

Train from original point-cloud and multi-view archives with `train-3dws-encoder-decoder` (default `render_size: [424, 240]`). A v14 checkpoint stores the EMA weights used for validation and separate online weights for exact resume. Each complete epoch saves a checkpoint and the five most recent are retained. Mid-epoch saves use `last.pt`. `best.pt` tracks the lowest validation loss evaluated at the final target `loss_weights`. Use `--resume latest` to continue the current run. Inference and v4 latent cache generation (`encoding_revision: 4`) require model v14, including checkpoints trained with objectives v8 and v9. Exact resume requires objective v10 and the saved training settings, including the depth threshold and loss weights.

CUDA defaults to BF16 autocast with FP32 geometry, 6D rotation orthonormalization, and losses. CPU uses FP32. The LR warms up over 5% of planned optimizer updates and then follows cosine decay. Set the per-rank `accumulation_steps` in the YAML to increase the effective batch. Training shuffles episode blocks of 64 frames and mixes frames across each group of eight blocks. Four persistent workers per rank prefetch two batches each. Set `num_workers: 0` for synchronous loading and `shuffle_mode: global` for a global permutation in a new run. [Training dependencies](../usage/setup.md#training-dependencies) · [Default settings](../../config/default.yaml)

```powershell
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-encoder-decoder --data output/3dworldsimulator --output output/training/3dws-encoder-decoder --device cpu
```

On a CUDA/NCCL host, launch two ranks from the project environment with `python -m torch.distributed.run --standalone --nproc-per-node=2 -m src.cli train-3dws-encoder-decoder --device cuda`. Both ranks use the same dataset and output path.

[Architecture, losses, and resumption (Chinese)](3dws-autoencoder-reference.md) · [Collect point clouds](../data/world3d.md) · [Train the predictor](3dws-predictor.md)
