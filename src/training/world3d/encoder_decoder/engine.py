"""训练 3DWS 点云自编码器，分视图释放解码图并支持精确续训。

模块: src/training/world3d/encoder_decoder/engine.py
依赖: torch, config, data.world3d, src.model.world3d.encoder_decoder, src.training, .cloud_batches
读取配置: world3d_encoder_decoder
对外接口: train, load_model
"""

from contextlib import ExitStack
import json
from itertools import islice
from math import ceil
from time import perf_counter

import torch

from config import project_path
from data.world3d import CloudFrames, split_episodes
from src.model.world3d.encoder_decoder import PointCloudAutoencoder
from src.model.world3d.encoder_decoder.losses import (PointTargets, augmented_view, consistency_loss,
                                                      reconstruction_terms)
from src.training.checkpoints import (EMA, output_lock, recover_best, restore_rng, rng_state, save_checkpoint,
                                      seed_torch, update_best)
from src.training.checks import require_cuda_bf16
from src.training.compile import resolve_compile
from src.training.distributed import LocalBackward, distributed_run, synchronize_gradients
from src.training.precision import fp32_math
from src.training.schedule import warmup_cosine

from .cloud_batches import SAMPLING_KEYS, CloudOrder, cloud_loader


VERSION = 12
INFERENCE_VERSIONS = (VERSION,)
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
    if version not in INFERENCE_VERSIONS:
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


def _step(model, targets, settings, profile=None, *, sample_weight=None, precision="fp32", forward=None):
    training = sample_weight is not None
    device = targets[0].xyz.device
    if forward is None:
        def forward(method, *args, **kwargs):
            return getattr(model, method)(*args, **kwargs)

    start = perf_counter()
    inputs = [(target.normalized_xyz, target.input_rgb) for target in targets]
    bounds = torch.stack([target.bounds for target in targets])
    views = []
    for _ in range(2 if training else 1):
        clouds = [augmented_view(*data, settings) for data in inputs] if training else inputs
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            views.append(forward("encode_normalized", *zip(*clouds), bounds, profile=profile))
    _elapsed(device, start, "encode", profile)
    weights = settings["loss_weights"]
    reports = {}
    latent_grads = []
    for latent in views:
        start = perf_counter()
        decoder_latent = latent.detach().requires_grad_(True) if training else latent
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            outputs = forward("decode", decoder_latent, bounds)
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
            (loss * (sample_weight / len(views))).backward()
            latent_grads.append(decoder_latent.grad)
        _elapsed(device, start, "backward", profile)
        summary = {**terms, **metrics, "total": loss}
        numbers = torch.stack([value.detach() for value in summary.values()]).tolist()
        for name, value in zip(summary, numbers):
            reports[name] = reports.get(name, 0.0) + value / len(views)
        del decoder_latent, outputs, terms, metrics, loss, summary
    if training:
        start = perf_counter()
        consistency = consistency_loss(*views, targets)
        if not torch.isfinite(consistency):
            raise FloatingPointError("3DWS 一致性损失出现非有限值")
        # 重建梯度与一致性梯度一起穿过两份 Encoder 图。
        torch.autograd.backward((*views, (sample_weight * weights["consistency"]) * consistency),
                                (*latent_grads, None))
        _elapsed(device, start, "backward", profile)
        reports["consistency"] = consistency.item()
        reports["total"] += weights["consistency"] * reports["consistency"]
    return reports


def _accumulate(totals, report, count):
    for name, value in report.items():
        totals[name] = totals.get(name, 0.0) + value * count


@torch.no_grad()
def _evaluate(model, loader, settings, run):
    if not len(loader.dataset):
        return None
    model.eval()
    totals = {}
    with run.check_local():
        for batch in loader:
            targets = _batch(batch, run.device, model.sizes)
            _accumulate(totals, _step(model, targets, settings), len(targets))
    return _global_metrics(totals, len(loader.dataset), run)


def _global_metrics(totals, count, run):
    def average(parts):
        combined = {}
        for part in parts:
            _accumulate(combined, part, 1)
        return {name: value / count for name, value in combined.items()}

    return run.primary(average, run.gather(totals))


def _checkpoint(path, model, ema, optimizer, scheduler, settings, manifest, progress, sampling, run):
    local = {**rng_state(run.device), "totals": progress["totals"]}
    ranks = run.gather(local)

    def publish():
        state = {"version": VERSION, "kind": "world3d_encoder_decoder",
                 "training_objective_version": TRAINING_OBJECTIVE_VERSION,
                 "model": ema.model.state_dict(), "online_model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "settings": settings, "manifest": manifest, "progress": progress, "sampling": sampling,
                 "device": run.device.type, "world_size": run.size, "ranks": ranks}
        save_checkpoint(path, state)
        _write_metrics(path.parent, progress, ranks)

    run.primary(publish)


def _write_metrics(output, progress, ranks):
    path = output / "metrics.jsonl"
    temporary = path.with_suffix(".tmp")
    rows = list(progress["history"])
    if progress["cursor"] and (not rows or rows[-1].get("step") != progress["step"]):
        totals = {}
        for local in ranks:
            _accumulate(totals, local["totals"], 1)
        rows.append({"epoch": progress["epoch"] + 1, "step": progress["step"], "partial": True,
                     "learning_rate": progress["learning_rate"], "precision": progress["precision"],
                     "train": {name: value / progress["cursor"] for name, value in totals.items()},
                     "validation": progress["partial_validation"]})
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
    with distributed_run(settings["device"], select_device) as run, fp32_math(run.device), ExitStack() as lock:
        return _train(settings, resume, run, lock)


def _train(settings, resume, run, lock):
    output = project_path(settings["output"])
    device = run.device
    with run.check_local():
        require_cuda_bf16(device, settings["precision"])
    precision = settings["precision"] if device.type == "cuda" else "fp32"
    path = (output / "last.pt" if resume == "latest" else project_path(resume)) if resume else None
    same_output = bool(path is not None and path.parent == output)
    if same_output:
        run.primary(lock.enter_context, output_lock(output))
    manifest = split_episodes(settings["data"], settings["validation_fraction"], settings["seed"],
                              frame_stride=settings["frame_stride"])
    sampling = {key: settings[key] for key in SAMPLING_KEYS}
    saved = None
    if resume:
        if resume == "latest":
            path = run.primary(_latest, output)
        with run.check_local():
            saved = _load(path)
        if saved.get("training_objective_version") != TRAINING_OBJECTIVE_VERSION:
            raise ValueError("检查点训练目标与当前版本不兼容，请使用原训练代码续训")
        if saved["version"] != VERSION:
            raise ValueError(f"精确续训需要 v{VERSION} 检查点: {path}")
        saved_channels = saved["settings"]["latent_channels"]
        if settings["latent_channels"] != saved_channels:
            raise ValueError(f"续训需设置 latent_channels: {saved_channels}，与检查点保持一致")
        adjustable = {"output", "device", "max_steps", "checkpoint_every", "validate_every", "compile",
                      "num_workers", "prefetch_batches", "open_files_per_worker", *SAMPLING_KEYS}
        compat_defaults = {"frame_stride": 1}
        if any(settings[key] != saved["settings"].get(key, compat_defaults.get(key))
               for key in settings if key not in adjustable):
            raise ValueError("续训配置与检查点不兼容，需保持原训练日程")
        if saved["manifest"] != manifest or device.type != saved["device"] or run.size != saved["world_size"]:
            raise ValueError("续训要求相同的数据回合清单、采样帧、设备类型和 world size")
        sampling = saved.get("sampling", {"shuffle_mode": "global"})
        if same_output and resume != "latest" and path != run.primary(_latest, output):
            raise ValueError("从较早的检查点恢复，请使用新的输出目录")
        if not same_output:
            limit = settings["max_steps"]
            if (saved["progress"]["epoch"] >= settings["epochs"]
                    or (limit and saved["progress"]["step"] >= limit)):
                raise ValueError("恢复到新目录时，请将训练上限设在检查点进度之后")
    seed_torch(settings["seed"] + run.rank, device)
    model = PointCloudAutoencoder(settings).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    progress = {"epoch": 0, "cursor": 0, "step": 0, "totals": {}, "history": [], "elapsed": 0.0,
                "partial_validation": None}
    checkpoint_path = path if same_output else output / "last.pt"
    profile = {}
    limit = settings["max_steps"]
    batch_size = settings["batch_size"]
    accumulation = settings["accumulation_steps"]
    effective = batch_size * accumulation * run.size
    with (CloudFrames(manifest["train"], open_files=settings["open_files_per_worker"]) as training,
          CloudFrames(manifest["validation"]) as validation):
        if not len(training):
            raise ValueError("3DWS 自编码器训练划分没有有效点云帧")
        scheduler = warmup_cosine(optimizer, ceil(len(training) / effective) * settings["epochs"],
                                  settings["warmup_fraction"])
        if saved is not None:
            progress = saved["progress"]
            local = saved["ranks"][run.rank]
            progress["totals"] = local["totals"]
            model.load_state_dict(saved["online_model"])
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            if same_output:
                run.primary(recover_best, path, progress)
                if not progress["cursor"]:
                    run.primary(_rotate, output)
            else:
                progress.pop("best_step", None)
                progress.pop("best_score", None)
        forward = LocalBackward(model, run)
        compile_enabled = resolve_compile(settings["compile"], device)
        if compile_enabled:
            model.compile_decode()
        ema = EMA(model, settings["ema_decay"], saved["model"] if saved is not None else None)
        if saved is not None:
            restore_rng(local, device)
            del saved
        if not same_output:
            run.primary(output.mkdir, parents=True)
            run.primary(lock.enter_context, output_lock(output))
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        order = CloudOrder(training.ends, sampling, run.rank, run.size)
        train_batches = cloud_loader(training, settings, device, order)
        val_batches = cloud_loader(validation, settings, device, range(run.rank, len(validation), run.size),
                                   training=False)
        stream = None
        try:
            while progress["epoch"] < settings["epochs"] and (not limit or progress["step"] < limit):
                model.train()
                order.reset(settings["seed"] + progress["epoch"], progress["cursor"])
                stream = iter(train_batches)
                while progress["cursor"] < len(training):
                    clock = perf_counter()
                    data_clock = clock
                    group_count = min(effective, len(training) - progress["cursor"])
                    local_count = len(range(run.rank, group_count, run.size))
                    optimizer.zero_grad(set_to_none=True)
                    with run.check_local(), forward.no_sync():
                        for batch in islice(stream, ceil(local_count / batch_size)):
                            profile["data_wait"] = profile.get("data_wait", 0.0) + perf_counter() - data_clock
                            targets = _batch(batch, device, model.sizes)
                            report = _step(model, targets, settings, profile, sample_weight=len(targets) / group_count,
                                           precision=precision, forward=forward)
                            _accumulate(progress["totals"], report, len(targets))
                            data_clock = perf_counter()
                    synchronize_gradients(model, run)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), settings["clip_grad"], error_if_nonfinite=True)
                    learning_rate = optimizer.param_groups[0]["lr"]
                    optimizer.step()
                    ema.update(model)
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    progress.update(learning_rate=learning_rate, precision=precision)
                    progress["cursor"] += group_count
                    progress["step"] += 1
                    progress["elapsed"] += perf_counter() - clock
                    finished = progress["cursor"] == len(training)
                    stopped = bool(limit and progress["step"] >= limit)
                    validate_every = settings["validate_every"]
                    periodic_val = bool(not finished and validate_every and progress["step"] % validate_every == 0)
                    progress["partial_validation"] = None
                    if finished:
                        val = _evaluate(ema.model, val_batches, settings, run)
                        model.train()
                        report = _global_metrics(progress["totals"], len(training), run)
                        update_best(progress, val["total"] if val is not None else None)
                        progress["epoch"] += 1
                        progress["history"].append({"epoch": progress["epoch"], "step": progress["step"],
                                                    "learning_rate": learning_rate, "precision": precision, "train": report,
                                                    "validation": val, "train_seconds": progress["elapsed"]})
                        progress.update(cursor=0, totals={}, elapsed=0.0)
                        checkpoint_path = output / f"epoch_{progress['epoch']:06d}.pt"
                        _checkpoint(checkpoint_path, model, ema, optimizer, scheduler, settings, manifest,
                                    progress, sampling, run)
                        run.primary(_rotate, output)
                    elif periodic_val:
                        val = _evaluate(ema.model, val_batches, settings, run)
                        model.train()
                        report = _global_metrics(progress["totals"], progress["cursor"], run)
                        update_best(progress, val["total"] if val is not None else None)
                        progress["partial_validation"] = val
                        progress["history"].append({"epoch": progress["epoch"] + 1, "step": progress["step"],
                                                    "partial": True, "learning_rate": learning_rate,
                                                    "precision": precision, "train": report, "validation": val})
                        checkpoint_path = output / "last.pt"
                        _checkpoint(checkpoint_path, model, ema, optimizer, scheduler, settings, manifest,
                                    progress, sampling, run)
                    elif stopped or progress["step"] % settings["checkpoint_every"] == 0:
                        if stopped:
                            progress["partial_validation"] = _evaluate(ema.model, val_batches, settings, run)
                            model.train()
                        checkpoint_path = output / "last.pt"
                        _checkpoint(checkpoint_path, model, ema, optimizer, scheduler, settings, manifest,
                                    progress, sampling, run)
                    if finished or stopped:
                        break
        finally:
            del stream, train_batches
    if progress["cursor"]:
        report = _global_metrics(progress["totals"], progress["cursor"], run)
        val = progress["partial_validation"]
    else:
        row = progress["history"][-1]
        report, val = row["train"], row["validation"]
    ranks = run.gather({"totals": progress["totals"]})
    run.primary(_write_metrics, output, progress, ranks)
    result = {"checkpoint": str(checkpoint_path), "step": progress["step"], "epoch": progress["epoch"],
              "best_checkpoint": str(output / "best.pt") if "best_step" in progress else None,
              "device": str(device), "world_size": run.size, "train": report, "validation": val,
              "seconds": profile, "sampling": sampling, "compiled": compile_enabled}
    if device.type == "cuda":
        result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return result


def _rotate(output):
    for expired in sorted(output.glob("epoch_[0-9]*.pt"))[:-5]:
        expired.unlink()
    (output / "last.pt").unlink(missing_ok=True)
