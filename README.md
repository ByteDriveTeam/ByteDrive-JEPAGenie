# ByteDrive JEPAGenie

[简体中文](README.zh-CN.md)

## Index

### Project

- [Project overview, demo, and license](Doc/overview.md)

### Data

- [3DWS bimanual collection](Doc/data/world3d.md)
- [Cluttered Push T collection](Doc/data/push-t.md)
- [HDF5 archives and numerical encoding](Doc/data/archives.md)

### Models

- [Push T MeanFlow world model](Doc/models/push-t-meanflow.md)
- [3DWS point-cloud autoencoder](Doc/models/3dws-autoencoder.md)
- [3DWS action-conditioned predictor](Doc/models/3dws-predictor.md)
- [ByteDrive-Robotic calibrated 3D visual model](Doc/models/robotic-vision.md)

### Usage

- [Setup and verification](Doc/usage/setup.md)
- [Inspect and reconstruct episodes](Doc/usage/reconstruction.md)
- [Export arrays and videos](Doc/usage/export.md)
- [3DWS rendering backends](Doc/usage/rendering.md)
- [External Python integration](Doc/usage/python-integration.md)

### Developer references

- [Development standards (Chinese)](Doc/开发规范.md)
- [Project file index (Chinese)](Doc/Index.md)
- [Architecture and data contract (Chinese)](Doc/架构与数据契约.md)
- [Model architecture and training reference (Chinese)](Doc/模型与训练.md)
- [Rendering pipeline reference (Chinese)](Doc/渲染管线.md)
- [Verification records (Chinese)](Doc/验收记录.md)
- [Reconstruction and export benchmarks (Chinese)](Doc/重建与导出性能.md)

## Acknowledgments

This project's 3DWS world model builds on [3D World Simulator](https://jwang771.github.io/3dworldsimulator/), introduced in [*Hybrid Particle-Voxel Dynamics for Multimodal 3D World Simulation*](https://arxiv.org/abs/2611.04492).
