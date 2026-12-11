# Setup and verification

[Documentation index](../../README.md) · [简体中文](setup.zh-CN.md)

## Runtime dependencies

Run the following from the repository root in PowerShell. The pinned environment uses Python 3.12 and MuJoCo 4.0.0. If the project virtual environment already exists, use its interpreter.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

Commands in these guides use repository-relative data, configuration, and output paths. Absolute paths are also supported. Set run-specific defaults with a YAML override passed to `--config`.

[Pinned dependencies](../../requirements-lock.txt) · [Default configuration](../../config/default.yaml) · [ALOHA 2 assets and collection](../data/world3d.md) · [Rendering backends](rendering.md)

## Training dependencies

Install the optional training dependencies in the selected project virtual environment. Choose the PyTorch build appropriate for the training host.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[train]"
```

[Push T training](../models/push-t-meanflow.md) · [3DWS autoencoder training](../models/3dws-autoencoder.md) · [3DWS predictor training](../models/3dws-predictor.md)

## Verification

Install the [development dependencies](../../requirements-dev.txt) in the same virtual environment if they are missing. Use the training dependencies as well for model tests.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.benchmark --count 20 --output output/benchmark.json
.\.venv\Scripts\python.exe tools/check_index.py
git diff --check
```

The verification index links to recorded checks, known limitations, and sample paths. The file index describes the project's source and documentation files. [Verification notes (Chinese)](../验收记录.md) · [Project file index (Chinese)](../Index.md)
