# 环境准备与验证

[文档索引](../../README.zh-CN.md) · [English](setup.md)

## 运行依赖

在项目根目录打开 PowerShell。锁定环境使用 Python 3.12 与 MuJoCo 4.0.0。已有项目虚拟环境时，直接使用其中的解释器。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

本指南中的数据、配置和输出使用项目相对路径，也支持绝对路径。单次运行的配置可通过 `--config` 传入 YAML 覆盖项。

[锁定依赖](../../requirements-lock.txt) · [默认配置](../../config/default.yaml) · [ALOHA 2 资产与采集](../data/world3d.zh-CN.md) · [渲染后端](rendering.zh-CN.md)

## 训练依赖

在所选的项目虚拟环境中安装可选训练依赖，按训练机选择合适的 PyTorch 构建。

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[train]"
```

[Push T 训练](../models/push-t-meanflow.zh-CN.md) · [3DWS 自编码器训练](../models/3dws-autoencoder.zh-CN.md) · [3DWS 预测器训练](../models/3dws-predictor.zh-CN.md)

## 验证

缺少测试依赖时，在同一虚拟环境安装[开发依赖](../../requirements-dev.txt)。运行模型测试还需训练依赖。

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.benchmark --count 20 --output output/benchmark.json
.\.venv\Scripts\python.exe tools/check_index.py
git diff --check
```

按功能查看验收证据、已知限制和样例路径，见 [验收记录](../验收记录.md)。文件职责索引见 [Doc/Index.md](../Index.md)。
