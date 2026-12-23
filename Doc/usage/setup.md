# Setup and verification

[Documentation index](../../README.md) · [简体中文](setup.zh-CN.md)

## Runtime dependencies

Run the following from the repository root in PowerShell. The pinned environment uses Python 3.12 and MuJoCo 4.2.0. If the project virtual environment already exists, use its interpreter.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

Commands in these guides use repository-relative data, configuration, and output paths. Absolute paths are also supported. Set run-specific defaults with a YAML override passed to `--config`.

[Pinned dependencies](../../requirements-lock.txt) · [Default configuration](../../config/default.yaml) · [ALOHA 2 assets and collection](../data/world3d.md) · [Rendering backends](rendering.md)

## CUDA physics collection

Install the optional dependencies in the project's environment. The pinned Warp wheel requires an NVIDIA Turing or newer GPU and an R580-series or newer driver. [Warp installation](https://nvidia.github.io/warp/stable/user_guide/installation.html)

```powershell
python -m pip install -r requirements-cuda.txt
python -m src.cli collect --physics-backend cuda --batch-size 8 --episodes 8 --duration 0.5 --metadata-only --output output/pusht-cuda-smoke
python -m src.cli collect-3d --physics-backend cuda --batch-size 8 --config config/world3d-cuda-smoke.yaml
```

The batch size limits concurrent episodes across all tasks on the device selected by `--cuda-device`. Compatible rigid scenes share a native batch. Cloth and rope retain their per-episode models on independent CUDA streams. Use one collection process and the existing camera backend. Dual-arm episodes are published in quota order after each batch. If MJWarp reports buffer overflow, tune `simulation.cuda.nconmax`, `nccdmax`, or `njmax` in the run configuration.

Compare the same seeds, recording options and duration with `--physics-backend cpu`, CUDA batch 1, and CUDA batch 8. Record elapsed collection time and compare it alongside physics step counts and batch sizes. Use different output directories when comparing runs. The first CUDA run includes Warp compilation.

## Training dependencies

Install the optional training dependencies in the selected project virtual environment. Choose the PyTorch build appropriate for the training host.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[train]"
```

[Push T training](../models/push-t-meanflow.md) · [3DWS autoencoder training](../models/3dws-autoencoder.md) · [3DWS predictor training](../models/3dws-predictor.md) · [ByteDrive-Robotic vision](../models/robotic-vision.md)

## Verification

Install the [development dependencies](../../requirements-dev.txt) in the same virtual environment if they are missing. Use the training dependencies as well for model tests.

```powershell
.\.venv\Scripts\python.exe -B -m compileall -q config src data vis scripts tests tools ByteDrive-Robotic/config ByteDrive-Robotic/robotic_vision ByteDrive-Robotic/tests
.\.venv\Scripts\python.exe -B -m pytest -q
.\.venv\Scripts\python.exe -m scripts.benchmark --count 20 --output output/benchmark.json
.\.venv\Scripts\python.exe tools/check_index.py
git diff --check
```

The `ByteDrive-Robotic/` subproject uses its own environment and test runner (`python -m unittest discover -s tests` inside `ByteDrive-Robotic/`). [ByteDrive-Robotic setup and options](../models/robotic-vision.md)

The verification index links to recorded checks, known limitations, and sample paths. The file index describes the project's source and documentation files. [Verification notes (Chinese)](../验收记录.md) · [Project file index (Chinese)](../Index.md)
