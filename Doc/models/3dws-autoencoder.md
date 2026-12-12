# 3DWS point-cloud autoencoder

[Documentation index](../../README.md) · [简体中文](3dws-autoencoder.zh-CN.md)

The 3DWS autoencoder trains on completed original `world3d` episodes. Each sample pairs `point_cloud/xyz` in world meters with `point_cloud/color` (uint8 RGB) and uses the episode's saved workspace bounds.

**Voxel occupancy.** A single cloth-folding point cloud voxelized on a 48 × 48 × 24 grid, with projections along all three axes.

![Voxel occupancy and orthographic projections of a cloth-folding scene](../media/3dws-cloth-voxel-occupancy.png)

## Model input and output

`PointCloudAutoencoder.encode(xyz, rgb, bounds)` maps variable-length clouds into per-voxel unit-normalized latent vectors, with default shape `[B,32,6,6,3]`. `decode(latent, bounds)` takes a `[B,2,3]` tensor of workspace bounds and predicts occupancy at four scales. At the highest resolution it emits textured Gaussians with centers and local standard deviations in meters and rotations in the world coordinate frame.

Occupancy targets follow point presence in each voxel. At the finest scale, an anchor contributes Gaussians to reconstruction whenever its `3×3×3` neighborhood contains a target point. Anchors with an entirely point-free neighborhood receive only the Gaussian background loss, with near-zero opacity and white texture.

## Training and checkpoints

The coordinate loss applies Smooth L1 to each matched residual in units of the shortest voxel edge. Inference requires an autoencoder v8 checkpoint. Resuming training also requires the same training objective as the checkpoint. Train v8 from the original point-cloud archives with `train-3dws-encoder-decoder`, then regenerate the matching latent cache and train the predictor from stage 1. See the [training dependencies](../usage/setup.md#training-dependencies) and [default settings](../../config/default.yaml).

```powershell
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-encoder-decoder --data output/3dworldsimulator --output output/training/3dws-encoder-decoder --device cpu
```

[Architecture, losses, and resumption (Chinese)](3dws-autoencoder-reference.md) · [Collect point clouds](../data/world3d.md) · [Train the predictor](3dws-predictor.md)
