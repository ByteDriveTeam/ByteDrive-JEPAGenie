"""使用真实记录的显式短片段验证模型/训练，不将片段验证作为完整episode吞吐证据。

模块: scripts/meanflow/verify_world_model.py
依赖: torch, numpy, config, data, src.model, src.training, 标准库
读取配置: model, training；测试片段长度和输出路径由CLI显式指定
对外接口: main
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import time
import numpy as np
import torch
import yaml
from config import load_config, project_path
from data import (ArrayArchiveReader, ArrayArchiveWriter, prepare_statistics, load_statistics,
                  EpisodeDataset, collate_episodes)
from src.model import WorldModel, MODEL_VERSION
from src.training import train, validate_checkpoint, sample_episode


def main(argv=None):
    """先无损复制少量真实源帧，再单独记录默认架构与缩小模型的CPU证据。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--blocks", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--default-model", action="store_true", help="额外执行默认384维/12块的前向反向")
    args = parser.parse_args(argv)
    if args.blocks < 2:
        parser.error("至少两个块")
    cfg = load_config(args.config)
    output = project_path(args.output)
    sources = sorted(project_path(cfg["training"]["data"]).glob("*.h5"))[:3]
    if not sources:
        raise FileNotFoundError("没有可用于验证的真实episode")
    output.mkdir(parents=True, exist_ok=True)
    provenance = []
    for source in sources:
        destination = output / "data" / source.name
        with ArrayArchiveReader(source) as reader:
            count = args.blocks * cfg["model"]["tubelet_size"]
            if count > len(reader.indices):
                raise ValueError("源episode不足指定帧数")
            attributes = dict(reader.file.attrs)
            bundle = reader.file["assets/bundle"][:].tobytes() if "assets/bundle" in reader.file else None
            with ArrayArchiveWriter(destination, reader.settings, reader.description,
                                    attributes=attributes, asset_bundle=bundle) as writer:
                for index in reader.indices[:count]:
                    writer.write_encoded(index, reader, reader.array_names(index), reader.metadata(index))
        provenance.append({"source": str(source), "excerpt": str(destination), "frames": count})
    cfg["training"].update(data=str(output / "data"), statistics=str(output / "statistics.json"),
                           output=str(output / "run"), device="cpu", epochs=1, max_steps=1)
    # 显式片段验收使用同长度窗口；不将不足默认窗口的片段当作默认训练数据。
    with ArrayArchiveReader(sources[0]) as reader:
        frame_hz = json.loads(reader.file.attrs["config"])["simulation"]["frame_hz"]
    cfg["training"]["window_s"] = args.blocks * cfg["model"]["tubelet_size"] / frame_hz
    statistics = prepare_statistics(cfg)
    _, projection = load_statistics(cfg)
    dataset = EpisodeDataset(cfg, statistics, projection, "train")
    batch = collate_episodes([dataset[0]])
    report = {"evidence": "real-recording excerpt; CPU only", "provenance": provenance, "model_version": MODEL_VERSION,
              "statistics_identity": statistics["identity"], "torch": torch.__version__}
    if args.default_model:
        torch.manual_seed(cfg["training"]["seed"])
        model = WorldModel(cfg)
        started = time.perf_counter()
        losses = model(batch)
        losses["loss"].backward()
        model.eval()
        with torch.no_grad():
            encoded = model.encode(batch)
            windows = model.action_windows(batch["actions"])
            generated = model.sample_next(encoded["features"][:, -2], encoded["visible"][:, -2], windows[:, -1])
        report["default_architecture"] = {
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "input_parameters": sum(parameter.numel() for parameter in model.tokenizer.parameters()),
            "components": {name: sum(parameter.numel() for parameter in module.parameters())
                           for name, module in model.named_children()},
            "losses": {name: float(value.detach()) for name, value in losses.items()},
            "elapsed_s": time.perf_counter() - started, "generated_shape": list(generated.shape),
            "finite_sample": bool(torch.isfinite(generated).all())}
        del model, losses, encoded, generated
    # 缩小宽度/深度只用于训练/检查点联通，不改变实际源分辨率和预处理。
    small = deepcopy(cfg)
    small["model"].update(dim=24, heads=2, low_dim=12, low_heads=2, blocks=2, decoder_blocks=1)
    small["training"].update(visreg_slices=32)
    report["training"] = train(small)
    checkpoint = report["training"]["checkpoint"]
    report["validation"] = validate_checkpoint(checkpoint, "cpu")
    report["sampling"] = sample_episode(checkpoint, output / "data" / sources[0].name, 0,
                                        ["W"] * 9, output / "sample.npz", "cpu")
    # 供torchrun明确调用的验证配置；与常规训练输出隔离。
    ddp = deepcopy(small)
    ddp["training"].update(output=str(output / "ddp_run"), accumulation_steps=1, validate_every=1)
    (output / "ddp.yaml").write_text(yaml.safe_dump(ddp, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
