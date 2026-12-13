"""训练 3DWS 点云自编码器，分视图释放解码图并支持精确续训。

模块: src/training/world3d/encoder_decoder/engine.py
依赖: torch, config, data.world3d, src.model.world3d.encoder_decoder, .cloud_batches
读取配置: world3d_encoder_decoder
对外接口: train, load_model
"""

import json
from pathlib import Path
from time import perf_counter

import torch

from config import project_path
from data.world3d import CloudFrames, split_episodes
from src.model.world3d.encoder_decoder import PointCloudAutoencoder
from src.model.world3d.encoder_decoder.losses import (PointTargets, augmented_view, consistency_loss,
                                                      reconstruction_terms)

from .cloud_batches import SAMPLING_KEYS, CloudOrder, cloud_loader


VERSION = 9
TRAINING_OBJECTIVE_VERSION = 5


def select_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError(f"3DWS 训练与推理入口需要 CPU 或 CUDA 设备: {name}")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"设备当前不可用: {name}")
    return device


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("kind") != "world3d_encoder_decoder":
        raise ValueError(f"不支持的 3DWS 检查点: {path}")
    version = state.get("version")
    if version != VERSION:
        raise ValueError(f"3DWS 检查点版本 {version} 不兼容，"
                         f"当前版本为 v{VERSION}，请用原点云归档重新训练: {path}")
    return state


def load_model(path, device="auto"):
    """从独立检查点恢复推理模型。"""
    state = _load(project_path(path))
    model = PointCloudAutoencoder(state["settings"])
    model.load_state_dict(state["model"])
    return model.to(select_device(device)).eval()


def _batch(batch, device, sizes):
    xyz, rgb, bounds, lengths = batch
    xyz, rgb, bounds = (value.to(device=device, non_blocking=value.is_pinned()) for value in (xyz, rgb, bounds))
    return [PointTargets(points, colors, sizes, workspace) for points, colors, workspace in
            zip(xyz.split(lengths), rgb.split(lengths), bounds, strict=True)]


def _elapsed(device, start, name, profile):
    if profile is not None:
        sync(device)
        profile[name] = profile.get(name, 0.0) + perf_counter() - start


def _step(model, targets, settings, optimizer, profile=None):
    training = optimizer is not None
    device = targets[0].xyz.device
    if training:
        optimizer.zero_grad(set_to_none=True)
    start = perf_counter()
    inputs = [(target.normalized_xyz, target.input_rgb) for target in targets]
    first = model.encode_normalized(*zip(*(augmented_view(*data, settings) if training else data
                                          for data in inputs)), profile=profile)
    second = (model.encode_normalized(*zip(*(augmented_view(*data, settings) for data in inputs)), profile=profile)
              if training else first)
    _elapsed(device, start, "encode", profile)
    weights = settings["loss_weights"]
    reports = {}
    views = (first, second) if training else (first,)
    latent_grads = []
    bounds = torch.stack([target.bounds for target in targets])
    for latent in views:
        start = perf_counter()
        decoder_latent = latent.detach().requires_grad_(True) if training else latent
        outputs = model.decode(decoder_latent, bounds)
        _elapsed(device, start, "decode", profile)
        start = perf_counter()
        terms, metrics = reconstruction_terms(outputs, targets, settings, profile=profile)
        loss = sum(weights[name] * value for name, value in terms.items())
        _elapsed(device, start, "supervision", profile)
        if profile is not None and "matching_events" in profile:
            events = profile.pop("matching_events")
            milliseconds = sum(begin.elapsed_time(end) for begin, end in events)
            profile["matching"] = profile.get("matching", 0.0) + milliseconds / 1000
        if not torch.isfinite(loss):
            raise RuntimeError("3DWS 重建损失出现非有限值")
        start = perf_counter()
        if training:
            (loss / len(views)).backward()
            latent_grads.append(decoder_latent.grad)
        _elapsed(device, start, "backward", profile)
        summary = {**terms, **metrics, "total": loss}
        numbers = torch.stack([value.detach() for value in summary.values()]).tolist()
        for name, value in zip(summary, numbers):
            reports[name] = reports.get(name, 0.0) + value / len(views)
        del decoder_latent, outputs, terms, metrics, loss, summary
    if training:
        start = perf_counter()
        consistency = consistency_loss(first, second, targets)
        # 重建梯度与一致性梯度一起穿过两份 Encoder 图。
        torch.autograd.backward((*views, weights["consistency"] * consistency), (*latent_grads, None))
        _elapsed(device, start, "backward", profile)
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings["clip_grad"], error_if_nonfinite=True)
        optimizer.step()
        reports["consistency"] = consistency.item()
        reports["total"] += weights["consistency"] * reports["consistency"]
    return reports


def _accumulate(totals, report, count):
    for name, value in report.items():
        totals[name] = totals.get(name, 0.0) + value * count


@torch.no_grad()
def _evaluate(model, loader, settings, device):
    if not len(loader.dataset):
        return None
    model.eval()
    totals = {}
    for batch in loader:
        targets = _batch(batch, device, model.sizes)
        _accumulate(totals, _step(model, targets, settings, None), len(targets))
    return {name: value / len(loader.dataset) for name, value in totals.items()}


def _atomic_checkpoint(path, model, optimizer, settings, manifest, progress, device, sampling):
    state = {"version": VERSION, "kind": "world3d_encoder_decoder",
             "training_objective_version": TRAINING_OBJECTIVE_VERSION,
             "model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "settings": settings, "manifest": manifest, "progress": progress, "sampling": sampling,
             "cpu_rng": torch.get_rng_state(), "device": str(device),
             "device_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def _write_metrics(output, progress):
    path = output / "metrics.jsonl"
    temporary = path.with_suffix(".tmp")
    rows = list(progress["history"])
    if progress["cursor"]:
        rows.append({"epoch": progress["epoch"] + 1, "step": progress["step"], "partial": True,
                     "train": {name: value / progress["cursor"] for name, value in progress["totals"].items()}})
    temporary.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8")
    temporary.replace(path)


def _latest(output):
    epochs = sorted(output.glob("epoch_[0-9]*.pt"))
    rolling = output / "last.pt"
    paths = epochs[-1:] + ([rolling] if rolling.is_file() else [])
    if not paths:
        raise FileNotFoundError(f"未找到可恢复检查点: {output}")
    return max(((_load(path)["progress"]["step"], path.name.startswith("epoch_"), path) for path in paths))[2]


def train(settings, resume=None):
    """保存五个完整 epoch 和一个滚动恢复点，恢复到下一个未消费批次。"""
    output = project_path(settings["output"])
    device = select_device(settings["device"])
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    manifest = split_episodes(settings["data"], settings["validation_fraction"], settings["seed"])
    sampling = {key: settings[key] for key in SAMPLING_KEYS}
    saved = None
    if resume is not None:
        path = _latest(output) if resume == "latest" else project_path(resume)
        saved = _load(path)
        if saved.get("training_objective_version") != TRAINING_OBJECTIVE_VERSION:
            raise ValueError("检查点训练目标与当前版本不兼容，请使用原训练代码续训")
        saved_channels = saved["settings"]["latent_channels"]
        if settings["latent_channels"] != saved_channels:
            raise ValueError(f"续训需设置 latent_channels: {saved_channels}，与检查点保持一致")
        adjustable = {"output", "max_steps", "epochs", "checkpoint_every", "num_workers", "prefetch_batches",
                      "open_files_per_worker", *SAMPLING_KEYS}
        if any(settings[key] != saved["settings"][key] for key in settings if key not in adjustable):
            raise ValueError("续训配置与检查点不兼容")
        if saved["manifest"] != manifest or str(device) != saved["device"]:
            raise ValueError("续训要求相同的数据回合清单、采样帧和设备")
        sampling = saved.get("sampling", {"shuffle_mode": "global"})
        if output == path.parent and path != _latest(output):
            raise ValueError("从较早的检查点恢复，请使用新的输出目录")
        if output != path.parent:
            limit = settings["max_steps"]
            if (saved["progress"]["epoch"] >= settings["epochs"]
                    or (limit and saved["progress"]["step"] >= limit)):
                raise ValueError("恢复到新目录时，请将训练上限设在检查点进度之后")
            output.mkdir(parents=True, exist_ok=False)
    else:
        output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(settings["seed"])
    model = PointCloudAutoencoder(settings).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    progress = {"epoch": 0, "cursor": 0, "step": 0, "totals": {}, "history": [], "elapsed": 0.0}
    if saved is not None:
        progress = saved["progress"]
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["cpu_rng"])
        if saved["device_rng"] is not None:
            torch.cuda.set_rng_state(saved["device_rng"], device)
        del saved
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    checkpoint_path = output / "last.pt"
    report = None
    profile = {}
    limit = settings["max_steps"]
    with (CloudFrames(manifest["train"], open_files=settings["open_files_per_worker"]) as training,
          CloudFrames(manifest["validation"]) as validation):
        order = CloudOrder(training.ends, sampling)
        train_batches = cloud_loader(training, settings, device, order)
        val_batches = cloud_loader(validation, settings, device)
        try:
            while progress["epoch"] < settings["epochs"] and (not limit or progress["step"] < limit):
                model.train()
                order.reset(settings["seed"] + progress["epoch"], progress["cursor"])
                clock = perf_counter()
                for batch in train_batches:
                    profile["data_wait"] = profile.get("data_wait", 0.0) + perf_counter() - clock
                    targets = _batch(batch, device, model.sizes)
                    report = _step(model, targets, settings, optimizer, profile)
                    _accumulate(progress["totals"], report, len(targets))
                    progress["cursor"] += len(targets)
                    progress["step"] += 1
                    progress["elapsed"] += perf_counter() - clock
                    finished = progress["cursor"] == len(training)
                    stopped = progress["step"] == limit
                    if finished:
                        val = _evaluate(model, val_batches, settings, device)
                        progress["epoch"] += 1
                        progress["history"].append({"epoch": progress["epoch"], "step": progress["step"],
                                                    "train": {k: v / len(training) for k, v in progress["totals"].items()},
                                                    "validation": val, "train_seconds": progress["elapsed"]})
                        progress.update(cursor=0, totals={}, elapsed=0.0)
                        checkpoint_path = output / f"epoch_{progress['epoch']:06d}.pt"
                        _atomic_checkpoint(checkpoint_path, model, optimizer, settings, manifest, progress, device, sampling)
                        for expired in sorted(output.glob("epoch_[0-9]*.pt"))[:-5]:
                            expired.unlink()
                        (output / "last.pt").unlink(missing_ok=True)
                        _write_metrics(output, progress)
                    elif stopped or progress["step"] % settings["checkpoint_every"] == 0:
                        checkpoint_path = output / "last.pt"
                        _atomic_checkpoint(checkpoint_path, model, optimizer, settings, manifest, progress, device, sampling)
                        _write_metrics(output, progress)
                    if stopped:
                        break
                    clock = perf_counter()
        finally:
            del train_batches
        if progress["cursor"]:
            partial_validation = _evaluate(model, val_batches, settings, device)
        else:
            partial_validation = progress["history"][-1]["validation"] if progress["history"] else None
    if not checkpoint_path.exists():
        checkpoint_path = _latest(output)
    _write_metrics(output, progress)
    result = {"checkpoint": str(checkpoint_path), "step": progress["step"], "epoch": progress["epoch"],
              "device": str(device), "train": report, "validation": partial_validation, "seconds": profile,
              "sampling": sampling}
    if device.type == "cuda":
        result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return result
