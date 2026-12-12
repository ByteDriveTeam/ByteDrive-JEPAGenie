# 3DWS point-cloud autoencoder

[Documentation index](../../README.md) · [简体中文](3dws-autoencoder.zh-CN.md)

The 3DWS autoencoder trains on completed original `world3d` episodes. Each sample pairs `point_cloud/xyz` in world meters with `point_cloud/color` (uint8 RGB) and uses the episode's saved workspace bounds.

**Voxel occupancy.** A single cloth-folding point cloud voxelized on a 48 × 48 × 24 grid, with projections along all three axes.

![Voxel occupancy and orthographic projections of a cloth-folding scene](../media/3dws-cloth-voxel-occupancy.png)

## Model input and output

`PointCloudAutoencoder.encode(xyz, rgb, bounds)` maps variable-length clouds into per-voxel unit-normalized latent vectors, with default shape `[B,32,6,6,3]`. `decode(latent)` predicts occupancy at four scales and emits textured Gaussians on the highest-resolution grid.

Occupancy targets follow point presence in each voxel. At the finest scale, an anchor contributes Gaussians to reconstruction whenever its `3×3×3` neighborhood contains a target point. Anchors with an entirely point-free neighborhood receive only the Gaussian background loss, with near-zero opacity and white texture.

## Training and checkpoints

With the [training dependencies](../usage/setup.md#training-dependencies) installed, run `train-3dws-encoder-decoder`. Default settings are under [`world3d_encoder_decoder`](../../config/default.yaml). Inference and resumption require an autoencoder v7 checkpoint. After changing encoder weights, regenerate the matching latent cache and train the predictor from stage 1.

```powershell
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-encoder-decoder --data output/3dworldsimulator --output output/training/3dws-encoder-decoder --device cpu
```

[Architecture, losses, and resumption (Chinese)](3dws-autoencoder-reference.md) · [Collect point clouds](../data/world3d.md) · [Train the predictor](3dws-predictor.md)
