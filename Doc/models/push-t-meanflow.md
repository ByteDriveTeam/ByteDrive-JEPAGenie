# Push T MeanFlow world model

[Documentation index](../../README.md) · [简体中文](push-t-meanflow.zh-CN.md)

## Training data

The trainer reads compact HDF5 archives that follow the cluttered Push T contract (`schema_version=2`, `array_archive_version=3`). It accepts collected episodes and compact `arrays.h5` exports with contiguous source frames, forward optical-flow pairs, and each selected camera's RGB, depth, flow and masks, semantic and instance segmentation, and force maps for the tabletop and rigid block. Offline statistics scan `output/datasets` by default. Set `training.data` to point to another directory with matching archives. NPY and PNG exports are available for external tools.

[Collect Push T data](../data/push-t.md)

## Architecture and compatibility

The v3 model uses a Full/Low backbone, BlockAttnRes, AdaFuse, read-only content CLS tokens, registers, MeanFlow, and global VISReg. Tabletop and block forces are encoded and standardized separately using offline statistics. V3 uses lightweight within-patch convolutions, action-conditioned AdaLN, temporal RoPE, and read-only conditioning K/V. It embeds denoising time with MeanFlow angular frequencies and two separate MLPs. The loss uses stop-gradient adaptive weights and reports stability metrics. The default input encoder has about 2.44M parameters, and the full model has about 31.37M. V1 and v2 checkpoints require retraining. Compatible recordings, normalization statistics, and projection tables can be reused.

## Training, validation, and sampling

Install the [optional training dependencies](../usage/setup.md#training-dependencies). Once `output/datasets` contains compatible episodes, compute statistics, train, and validate the resulting checkpoint. The final example samples a latent from an episode given nine consecutive actions.

```powershell
.\.venv\Scripts\python.exe -m src.cli stats
.\.venv\Scripts\python.exe -m src.cli train
.\.venv\Scripts\python.exe -m src.cli validate output/training/run/last.pt
$episode = 'path/to/push-t-episode.h5'  # Replace with the source episode path
.\.venv\Scripts\python.exe -m src.cli sample output/training/run/last.pt $episode --block 3 --actions W,W,W,W,W,W,A,A,A --output output/training/sample.npz
```

The default training window is 2 seconds with a 1-second stride, yielding windows at 0–2, 1–3, and 2–4 seconds. At 30 Hz, each window has 60 frames in 20 three-frame blocks. The trainer splits training and validation by source episode first. The loader drops incompletely labeled blocks at the end of the source episode and trailing windows shorter than 2 seconds. If you change the window or stride, start training in a new output directory and reuse the existing normalization statistics.

In the default 100-epoch run, epochs 97–100 use FP32, and epochs 99–100 train only the MeanFlow prediction head. At both phase transitions, CUDA probes forward and backward memory on the longest real window. It adjusts batch size and gradient accumulation to keep `batch size × accumulation steps × GPU count` constant. The CPU always uses FP32 and the configured batch size. [Precision annealing, frozen parameters, and resumption (Chinese)](meanflow-training.md#精度退火与预测头微调)

[Configuration, resumption, and sampling reference (Chinese)](meanflow-training.md#使用方式)
