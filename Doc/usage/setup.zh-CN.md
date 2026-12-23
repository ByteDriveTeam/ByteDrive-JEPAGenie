# 环境准备与验证

[文档索引](../../README.zh-CN.md) · [English](setup.md)

## 运行依赖

在项目根目录打开 PowerShell。锁定环境使用 Python 3.12 与 MuJoCo 4.2.0。已有项目虚拟环境时，直接使用其中的解释器。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

本指南中的数据、配置和输出使用项目相对路径，也支持绝对路径。单次运行的配置可通过 `--config` 传入 YAML 覆盖项。

[锁定依赖](../../requirements-lock.txt) · [默认配置](../../config/default.yaml) · [ALOHA 2 资产与采集](../data/world3d.zh-CN.md) · [渲染后端](rendering.zh-CN.md)

## CUDA 物理采集

在项目虚拟环境安装可选依赖。锁定的 Warp wheel 要求 NVIDIA Turing 或更新架构及 R580 系列或更新驱动。 [Warp 安装文档](https://nvidia.github.io/warp/stable/user_guide/installation.html)

```powershell
python -m pip install -r requirements-cuda.txt
python -m src.cli collect --physics-backend cuda --batch-size 8 --episodes 8 --duration 0.5 --metadata-only --output output/pusht-cuda-smoke
python -m src.cli collect-3d --physics-backend cuda --batch-size 8 --config config/world3d-cuda-smoke.yaml
```

`--batch-size` 限制单卡所有任务合计的并行回合数，`--cuda-device` 选择显卡。兼容刚体场景组成原生批次，布料和绳索保留各回合模型并使用独立 CUDA 流。CUDA 采集使用单进程和既有相机后端，双臂回合在每批结束后按配额顺序发布。若 MJWarp 报缓冲溢出，在配置中调整 `simulation.cuda.nconmax`、`nccdmax` 或 `njmax`。

比较同种子、模态和时长下的 CPU、CUDA 批大小 1 和 8。每次使用独立输出目录，记录采集总耗时，并核对物理步数和实际批大小。首次运行包含 Warp 编译开销。

## 训练依赖

在所选的项目虚拟环境中安装可选训练依赖，按训练机选择合适的 PyTorch 构建。

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[train]"
```

[Push T 训练](../models/push-t-meanflow.zh-CN.md) · [3DWS 自编码器训练](../models/3dws-autoencoder.zh-CN.md) · [3DWS 预测器训练](../models/3dws-predictor.zh-CN.md) · [ByteDrive-Robotic 视觉模型](../models/robotic-vision.zh-CN.md)

## 验证

缺少测试依赖时，在同一虚拟环境安装[开发依赖](../../requirements-dev.txt)。运行模型测试还需训练依赖。

```powershell
.\.venv\Scripts\python.exe -B -m compileall -q config src data vis scripts tests tools ByteDrive-Robotic/config ByteDrive-Robotic/robotic_vision ByteDrive-Robotic/tests
.\.venv\Scripts\python.exe -B -m pytest -q
.\.venv\Scripts\python.exe -m scripts.benchmark --count 20 --output output/benchmark.json
.\.venv\Scripts\python.exe tools/check_index.py
git diff --check
```

`ByteDrive-Robotic/` 子项目在自身目录使用独立环境与 `unittest` 入口（`python -m unittest discover -s tests`）。[ByteDrive-Robotic 运行说明](../models/robotic-vision.zh-CN.md)

按功能查看验收证据、已知限制和样例路径，见 [验收记录](../验收记录.md)。文件职责索引见 [Doc/Index.md](../Index.md)。
