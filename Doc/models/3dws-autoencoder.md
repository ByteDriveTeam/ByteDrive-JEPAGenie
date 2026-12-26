# 3DWS point-cloud autoencoder

[Documentation index](../../README.md) · [简体中文](3dws-autoencoder.zh-CN.md)

The 3DWS autoencoder trains on completed original `world3d` episodes. Each sample pairs `point_cloud/xyz` in world meters and `point_cloud/color` (uint8 RGB) for encoding with aligned multi-view `rgb`, `depth`, `depth_valid`, `seg_class`, and camera calibration for 3DGS supervision ([the 4-hour collection preset](../../config/world3d-cloth-4h.yaml) records all five cameras at their configured archive interval), using the episode's saved workspace bounds.

**Voxel occupancy.** A single cloth-folding point cloud voxelized on a 48 × 48 × 24 grid, with projections along all three axes.

![Voxel occupancy and orthographic projections of a cloth-folding scene](../media/3dws-cloth-voxel-occupancy.png)

## Model input and output

`PointCloudAutoencoder.encode(xyz, rgb, bounds)` serializes variable-length packed point clouds into sample-isolated 32-point patches along two alternating 3D Morton space-filling curves, appends a 10D eigendecomposition-free local geometry descriptor from dual-order Gaussian-weighted moments, and processes per-point features through four serialized local attention blocks (`16→16→32→32` channels, QK-Norm, 3D continuous RoPE, and multiscale isotropic Gaussian distance decay). Non-empty voxels apply mean and max pooling followed by independent 32-channel RMSNorms and a `64→32` linear projection into a `32→64→96→128` sparse backbone and three Pre-Norm residual fusion convolutions on the coarsest grid. RMSNorm follows the latent projection at each voxel, giving the default shape `[B,96,6,6,3]`. `decode(latent, bounds)` takes a `[B,2,3]` tensor of workspace bounds, upsamples via 3D-ICNR-initialized convolutions and pixel shuffle, refines features at widths `256→256→128→128` from coarse to fine, and applies per-voxel `LayerNorm` before predicting occupancy at each scale. At the highest resolution, the decoder gathers occupied voxels before running the two-layer Gaussian head. Each selected voxel generates eight Gaussians by default, with metric geometry, SH color, semantic probabilities, and `0.5 + 0.5 * sigmoid(logit)` opacity.

On the coarsest grid, each empty voxel uses a shared learnable 128-channel vector concatenated with its positional encoding and projected by the fill MLP. The three fusion convolutions can propagate changes from occupied voxels up to three cells away.

The encoder isolates samples via per-sample patch offsets and batch-indexed voxel keys. Serialization quantization, local geometry moments, 3D RoPE, and Gaussian distance decay are all scaled by each sample's shortest metric voxel edge so that geometry is isotropic in world space and invariant to uniform workspace scaling, eliminating 16-NN neighborhood search and edge activation checkpointing.

Training and inference submit every generated Gaussian to camera projection and evaluate SH colors for visible pairs. In v18, the renderer applies the three metric voxel edge ratios along world XYZ after the learned rotation. For a pre-stretch covariance `C` and diagonal stretch `D`, the rendered covariance is `D C Dᵀ`. CUDA uses gsplat's packed projection and rasterization. CPU uses a differentiable PyTorch EWA reference rasterizer. Both backends mask expected depth to zero when `alpha <= 1e-6` to prevent low-coverage edge spikes. The renderer reuses the decoder's orthonormal 6D rotation, and the model caches voxel centers.

## Training and checkpoints

Startup checks camera calibration and encoded array shape and dtype. Validated archive indexes are reused from `output/cache/3dws-view-index`. Archive metadata or camera filter changes trigger a rescan of the affected archive. Rank 0 builds and broadcasts the training split. Compressed payloads are checked during frame reads.

Training objective v16 includes RGB, depth, semantics, four-scale occupancy, dual-view consistency, alpha coverage, and an opacity soft-bound penalty. Coverage penalizes missing valid foreground and excess rendered background. Depth regression uses reliable hits. The logs report depth coverage and hit MAE by class. Training uses ground-truth occupancy for the first 10% of planned updates, increases the per-frame probability of predicted occupancy through 40%, and then uses predictions alone. Validation and inference always use predicted occupancy.

Train from original point-cloud and multi-view archives with `train-3dws-encoder-decoder` (default `render_size: null`, which keeps each camera at its native resolution). `last.pt` holds all state for exact resume with `--resume latest`. The ten most recent `epoch_XXXXXX.pt` files and `best.pt` store the EMA weights used for validation and supporting metadata. The default cadence is one save per epoch (`checkpoint_every_epochs: 1`). Epoch snapshots are saved independently of validation scores. `best.pt` tracks the lowest validation loss at the final target `loss_weights`, including optional periodic validation and validation at a `--max-steps` stop. Inference and v4 latent cache generation (`encoding_revision: 6`) support v17 and v18. v17 checkpoints retain their original Gaussian scaling. Exact resume requires a v18 checkpoint with objective v16 and matching settings. With `cameras_per_step > 0`, the two augmented views share a deterministic per-frame camera subset selected before archive reads. Validation and `cameras_per_step: 0` use all available cameras.

CUDA defaults to BF16 autocast with FP32 geometry, 6D rotation orthonormalization, and losses. CPU uses FP32. The LR warms up over 5% of planned optimizer updates and then follows cosine decay. Set the per-rank `accumulation_steps` in the YAML to increase the effective batch. Training shuffles episode blocks of 64 frames and mixes frames across each group of eight blocks. Four persistent workers per rank prefetch two batches each. Set `num_workers: 0` for synchronous loading, `validation_num_workers` to override validation worker count (default `null` caps at `min(2, num_workers)`), `prefetch_validation: true` to prestart the first validation iterator after the first training batch, and `shuffle_mode: global` for a global permutation in a new run. Optional runtime switches (`packed_gaussians`, `sparse_depthwise_backend`, `point_qk_backend`, `gaussian_feature_backend`, `ssim_backend`) default to conservative `false`/`torch` values, fall back to PyTorch on unsupported devices, and can be changed across resume. [Training dependencies](../usage/setup.md#training-dependencies) · [Default settings](../../config/default.yaml)

For single-GPU CUDA training on the four-hour dataset, pass `--config config/world3d-train-4h.yaml` to use microbatches of two with 16 accumulation steps, packed Gaussians, and the Triton and CUDA backends. [L4 training comparison](../performance/world3d.md#cuda-训练预设对照)

Validation uses FP32. During CUDA BF16 runs, FP32 operations in training and validation follow the process's TF32 settings. CUDA runs configured with `precision: fp32` disable TF32 for both training and validation.

```powershell
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-encoder-decoder --data output/3dworldsimulator --output output/training/3dws-encoder-decoder --device cpu
```

On a CUDA/NCCL host, launch two ranks from the project environment with `python -m torch.distributed.run --standalone --nproc-per-node=2 -m src.cli train-3dws-encoder-decoder --device cuda`. Both ranks use the same dataset and output path.

Full distributed batches can overlap decoder gradient reduction with encoder backpropagation. Partial batches use the actual global frame count. The periodic `grad_norms` log reports the reduced, pre-clip L2 norms of all gradients and of `decoder_input.weight` from the training backward pass. The logs report the mean number of selected voxels and generated Gaussians per frame.

[Architecture, losses, and resumption (Chinese)](3dws-autoencoder-reference.md) · [Collect point clouds](../data/world3d.md) · [Train the predictor](3dws-predictor.md)
