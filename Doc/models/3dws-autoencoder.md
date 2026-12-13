# 3DWS point-cloud autoencoder

[Documentation index](../../README.md) · [简体中文](3dws-autoencoder.zh-CN.md)

The 3DWS autoencoder trains on completed original `world3d` episodes. Each sample pairs `point_cloud/xyz` in world meters with `point_cloud/color` (uint8 RGB) and uses the episode's saved workspace bounds.

**Voxel occupancy.** A single cloth-folding point cloud voxelized on a 48 × 48 × 24 grid, with projections along all three axes.

![Voxel occupancy and orthographic projections of a cloth-folding scene](../media/3dws-cloth-voxel-occupancy.png)

## Model input and output

`PointCloudAutoencoder.encode(xyz, rgb, bounds)` pools point features by mean and max within each occupied voxel. It uses a `32→64→96→128` sparse backbone and three convolutions on the coarsest grid. RMSNorm follows the latent projection at each voxel, giving the default shape `[B,64,6,6,3]`. `decode(latent, bounds)` takes a `[B,2,3]` tensor of workspace bounds and predicts occupancy at four scales. At the highest resolution it emits textured Gaussians with centers and local standard deviations in meters and rotations in the world coordinate frame.

The encoder packs the point clouds in each view into a batch with sample-isolated voxel keys. It searches for up to 16 neighbors within a `7×7×7` voxel window, starting with `3×3×3` and expanding only where the outer cells can affect the result. During training, each point-convolution block recomputes edge activations in chunks during backpropagation.

Occupancy targets follow point presence in each voxel. At the finest scale, an anchor contributes Gaussians to reconstruction whenever its `3×3×3` neighborhood contains a target point. Anchors with an entirely point-free neighborhood receive only the Gaussian background loss, with near-zero opacity and white texture.

## Training and checkpoints

The coordinate loss finds local nearest neighbors in both directions. Multiple points can select the same Gaussian, and multiple Gaussians can select the same point. Each direction applies Smooth L1 in units of the shortest voxel edge. The center-spacing loss discourages Gaussians at the same anchor from clustering. Color and continuity reuse the coordinate distances to select up to `color_top_k` Gaussians per point, with a default of 16. Both terms use the selected Gaussians for projection and weighting.

Inference accepts autoencoder v9 checkpoints. Resuming training requires objective v5 and matching training settings. Train v9 from the original point-cloud archives with `train-3dws-encoder-decoder`, then generate a v4 latent cache from the trained encoder and train the predictor from stage 1. Newly generated v4 caches include the encoder implementation revision in their identity. Existing v4 manifests remain usable with their original predictor training runs. See the [training dependencies](../usage/setup.md#training-dependencies) and [default settings](../../config/default.yaml).

Training shuffles episode blocks of 64 frames and mixes frames across each group of eight blocks. Four persistent workers prefetch two batches each and retain up to 16 archive handles per worker. CUDA uses pinned host batches and asynchronous transfer. Set `world3d_encoder_decoder.num_workers` to `0` for synchronous loading, or set `shuffle_mode` to `global` for a global permutation in a new run. Resume restores the saved sampling strategy and the number of samples consumed by completed optimizer steps. Earlier objective-v5 checkpoints use the original global permutation on resume.

Training shuffles episode blocks of 64 frames and mixes frames across each group of eight blocks. Four persistent workers prefetch two batches each and retain up to 16 archive handles per worker. CUDA uses pinned host batches and asynchronous transfer. Set `world3d_encoder_decoder.num_workers` to `0` for synchronous loading, or set `shuffle_mode` to `global` for a global permutation in a new run. Resume restores the saved sampling strategy and the number of samples consumed by completed optimizer steps. Earlier objective-v5 checkpoints use the original global permutation on resume.

```powershell
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-encoder-decoder --data output/3dworldsimulator --output output/training/3dws-encoder-decoder --device cpu
```

[Architecture, losses, and resumption (Chinese)](3dws-autoencoder-reference.md) · [Collect point clouds](../data/world3d.md) · [Train the predictor](3dws-predictor.md)
