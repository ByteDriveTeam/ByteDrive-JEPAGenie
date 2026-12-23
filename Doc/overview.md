# Project overview, demo, and license

[Documentation index](../README.md) · [简体中文](overview.zh-CN.md)

ByteDrive JEPAGenie uses MuJoCo to collect and reconstruct robot interaction data. The standalone cluttered Push T pipeline provides multimodal data plus training, validation, and sampling for its MeanFlow world model. The 3DWS pipeline supports six ALOHA 2 bimanual tasks and provides a colored point-cloud autoencoder and an action-conditioned predictor. The `ByteDrive-Robotic/` subproject lives in the same repository and trains calibrated three-view 3D visual features on `world3d` archives.

[Push T data](data/push-t.md) · [3DWS data](data/world3d.md) · [MeanFlow model](models/push-t-meanflow.md) · [3DWS autoencoder](models/3dws-autoencoder.md) · [3DWS predictor](models/3dws-predictor.md) · [ByteDrive-Robotic vision](models/robotic-vision.md)

## 3DWS demo

[![3D World Simulation demo cover showing an ALOHA 2 workbench as a point cloud](media/3dws-promo-cover.jpg)](media/3dws-promo.mp4?raw=true)

[Watch or download the demo (1080p MP4)](media/3dws-promo.mp4?raw=true)

The video shows the six bimanual tasks, multimodal sensing, and the Godot, MuJoCo OpenGL, and Blender EEVEE rendering backends. The model diagrams reflect the design at the time of production. [Current model architecture and interfaces](模型与训练.md)

## License

The project is licensed under Apache License 2.0. [License](../LICENSE)
