"""运行视觉重建训练、验证、EMA、验证预取及步级续训。

模块: robotic_vision/training.py
依赖: torch, ByteDrive-JEPAGenie（含 src.training.optimizer, src.training.validation_prefetch）
读取配置: training, supervision, data, output, collector_root, dino_weights
对外接口: train, validate, reconstruction
"""

from contextlib import ExitStack
from hashlib import file_digest
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from .archives import ARCHIVE_INDEX, discover, rebind_entries, split_entries
from .batches import ArchiveLoader, collate_frames
from .checks import require_cuda
from .collector import bind_collector
from .config.schema import GS_SH_DEGREE, normalize_supervision
from .feature_cache import DinoCache, dino_feature_dtype
from .model import VisionModel, group_views
from .rendering import cuda_reconstruction_terms, require_batched_renderer


KIND = "robotic_vision"
VERSION = 8
TRAINING_OBJECTIVE_VERSION = 3
METRICS_VERSION = 3
OCCUPANCY_HEAD_NAMES = ("decoder_level3", "decoder_level2", "decoder_level1", "encoder_aux_level1")
OCCUPANCY_RATES = ("precision", "recall", "iou")
RECONSTRUCTION_TERMS = ("rgb", "depth", "coverage", "seg", "occupancy")


def _rgb_augmentation(batch, views, device, options):
    brightness = torch.rand((batch, 1, 1, 1, 1), device=device)
    brightness = 1 + (2 * brightness - 1) * options["brightness"]
    color_gain = torch.rand((batch, views, 3, 1, 1), device=device)
    color_gain = 1 + (2 * color_gain - 1) * options["color_gain"]
    active = torch.ones((batch, views), dtype=torch.bool, device=device)
    wrist = torch.randint(2, (batch, 1), device=device)
    keep = torch.rand((batch, 1), device=device) >= options["wrist_dropout"]
    active.scatter_(1, wrist, keep)
    return brightness, color_gain, active


def _device_rgb(raw_rgb, device):
    return raw_rgb.to(device, non_blocking=True).movedim(-1, 2).float().div_(255)


def _encode_dino(dino, raw_rgb, sizes, device, precision, augmentation, *, training, cache):
    if training and (augmentation["brightness"] or augmentation["color_gain"]):
        cache = None
    active = None
    if training:
        brightness, color_gain, active = _rgb_augmentation(len(raw_rgb[0]), len(raw_rgb), device, augmentation)
    features = []
    for indices, images in group_views(raw_rgb, sizes):
        if cache is None:
            rgb = _device_rgb(images, device)
            if training:
                rgb = (rgb * brightness * color_gain[:, indices]).clamp_(0, 1)
            tokens = dino(rgb).to(dino_feature_dtype(precision))
        else:
            tokens = cache.encode_missing(
                dino, images, device, precision,
                lambda missing: _device_rgb(images if len(missing) == len(images) else images[missing], device),
            )
        features.append((indices, tokens))
    return tuple(features), active


def reconstruction(model, volume, sample, settings, device, *, backend, training=False, predicted=1.0):
    """用同帧三视角编码，并通过 3DWS 损失监督四组 Occ 与全部渲染视角。"""
    group, = collate_frames([sample])
    terms, metrics, counts = _reconstruction_group(model, volume, group, settings, device, backend=backend,
                                                   training=training, predicted=predicted)
    metrics.update(_occupancy_rates(counts))
    return terms, metrics


def _compute_precision(settings, device):
    return settings["training"]["precision"] if device.type == "cuda" else "fp32"


def _reconstruction_group(model, volume, group, settings, device, *, backend, training, predicted, cache=None):
    losses = volume.collector.load("src.model.world3d.encoder_decoder.losses")
    clouds, bounds, views, encoder = group
    raw_rgb = encoder["rgb"]
    sizes = tuple(image.shape[1:3] for image in raw_rgb)
    bounds = bounds.to(device, non_blocking=True)
    targets = []
    for (xyz, colors), workspace, frames in zip(clouds, bounds, views, strict=True):
        views_by_size = []
        for group in (frames,) if isinstance(frames, dict) else frames:
            group = {key: value.to(device, non_blocking=True) for key, value in group.items()}
            group["rgb"] = group["rgb"].float().div_(255)
            views_by_size.append(group)
        frames = views_by_size[0] if len(views_by_size) == 1 else tuple(views_by_size)
        target = losses.RenderTargets(xyz.to(device, non_blocking=True), colors.to(device, non_blocking=True),
                                      volume.sizes, workspace, views=frames)
        target.occupied.append(target.occupied[-1])
        targets.append(target)

    batch = len(targets)
    use_truth = None
    selected = None
    if training and predicted < 1:
        selected = torch.stack([target.occupied[-1] for target in targets])
        if predicted > 0:
            use_truth = (torch.rand(batch, device="cpu") >= predicted).to(device, non_blocking=True)
    augmentation = settings["training"]["augmentation"]
    precision = _compute_precision(settings, device)
    calibration = [encoder[key].to(device, non_blocking=True) for key in ("K", "viewmat", "near_far")]
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
        tokens, active_views = _encode_dino(model.dino, raw_rgb, sizes, device, precision, augmentation,
                                           training=training, cache=cache)
        gaussian_options = ({"packed_gaussians": True}
                            if backend == "gsplat" and device.type == "cuda"
                            and settings["training"].get("packed_gaussians", False) else {})
        if settings["model"].get("compile_encoder") and batch < settings["training"]["batch_size"]:
            # 尾批和较小的分辨率组走 eager，保留所有样本。
            gaussian_options["allow_compile"] = False
        output = volume(tokens, *calibration, bounds, sizes, selected,
                        active_views=active_views, use_truth=use_truth, **gaussian_options)

    supervision = {**settings["supervision"], "sh_degree": GS_SH_DEGREE}
    if backend == "gsplat":
        terms, metrics = cuda_reconstruction_terms(volume.collector, losses, output, targets, supervision,
                                                   training=training)
    else:
        terms, metrics = losses.reconstruction_terms(output, targets, supervision, training=training, backend=backend)
    for index in range(len(OCCUPANCY_HEAD_NAMES)):
        for statistic in OCCUPANCY_RATES:
            del metrics[f"occupancy_{index}_{statistic}"]
    return terms, metrics, _occupancy_counts(output.occupancy, targets)


def _occupancy_counts(occupancy, targets):
    counts = []
    for index, logits in enumerate(occupancy):
        prediction = logits.detach() > 0
        truth = torch.stack([target.occupied[index] for target in targets])
        tp = (prediction & truth).sum()
        counts.append(torch.stack((tp, prediction.sum() - tp, truth.sum() - tp)))
    return torch.stack(counts)


def _occupancy_rates(counts):
    tp, fp, fn = counts.unbind(1)
    values = (tp / (tp + fp).clamp_min(1), tp / (tp + fn).clamp_min(1), tp / (tp + fp + fn).clamp_min(1))
    return {f"occupancy_{head}_{name}": column[index] for name, column in zip(OCCUPANCY_RATES, values, strict=True)
            for index, head in enumerate(OCCUPANCY_HEAD_NAMES)}


class _MetricSums:
    """在设备上累加逐帧加权的指标，在发布边界转为普通数值。"""

    def __init__(self, device, saved=None):
        saved = saved or {}
        sums = saved.get("sums", {})
        self.keys = tuple(sums)
        self.values = torch.tensor(list(sums.values()), device=device, dtype=torch.float64) if sums else None
        self.frames = saved.get("cursor", 0)
        self.occupancy = (torch.tensor(saved["occupancy_counts"], device=device, dtype=torch.int64) if self.frames
                          else torch.zeros((len(OCCUPANCY_HEAD_NAMES), 3), device=device, dtype=torch.int64))

    def add(self, report, frames, occupancy_counts):
        if self.values is None:
            self.keys = tuple(report)
        if report.keys() != set(self.keys):
            raise ValueError("累计指标字段与已保存字段不一致")
        values = torch.stack([report[key].detach().double() for key in self.keys])
        if self.values is None:
            self.values = values * frames
        else:
            self.values.add_(values, alpha=frames)
        self.frames += frames
        self.occupancy.add_(occupancy_counts)

    def snapshot(self):
        return {"sums": dict(zip(self.keys, self.values.tolist(), strict=True)), "cursor": self.frames,
                "occupancy_counts": self.occupancy.tolist()}


def _summarize(sums, frames, seconds, losses, weights, *, occupancy_counts=None):
    report = losses.summarize_render_metrics({name: value / frames for name, value in sums.items()})
    if occupancy_counts is not None:
        rates = _occupancy_rates(torch.tensor(occupancy_counts, dtype=torch.float64, device="cpu"))
        report.update({name: rate.item() for name, rate in rates.items()})
    report["reconstruction_total"] = sum(weights[name] * report[name] for name in RECONSTRUCTION_TERMS)
    report.update(frames=frames, seconds=seconds)
    if any(value is not None and not math.isfinite(value) for value in report.values()):
        raise RuntimeError("训练或验证产生了非有限指标")
    return report


def _epoch(model, volume, loader, settings, device, *, progress, total_steps, epoch=0,
           optimizer=None, scheduler=None, ema=None, on_step=None, cache=None,
           target_steps=None, epoch_state=None):
    losses = volume.collector.load("src.model.world3d.encoder_decoder.losses")
    training = optimizer is not None
    options = settings["supervision"]
    train_options = settings["training"]
    base_weights = options["loss_weights"]
    partial = progress.get("in_epoch", {}) if training else {}
    totals = _MetricSums(device, partial)
    cursor = totals.frames
    loader.reset(epoch, cursor)
    total_frames = len(loader.dataset)
    interval = _MetricSums(device)
    step_sums = _MetricSums(device)
    interval_start = start = perf_counter()
    step_start = start
    accumulation = train_options.get("accumulation_steps", 1)
    step_mode = train_options.get("total_steps") is not None
    microbatches = 0
    volume.train(training)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    peak_allocated_mib = partial.get("peak_allocated_mib", 0.)
    peak_reserved_mib = partial.get("peak_reserved_mib", 0.)
    backend = "gsplat" if cuda else "torch"
    precision = _compute_precision(settings, device)
    weights, predicted = base_weights, 1.0
    last_step_report = None

    def _capture_peaks():
        nonlocal peak_allocated_mib, peak_reserved_mib
        if cuda:
            peak_allocated_mib = max(peak_allocated_mib, torch.cuda.max_memory_allocated(device) / 2**20)
            peak_reserved_mib = max(peak_reserved_mib, torch.cuda.max_memory_reserved(device) / 2**20)

    def _snapshot(current_totals):
        _capture_peaks()
        snapshot = {**current_totals.snapshot(), "seconds": partial.get("seconds", 0.) + perf_counter() - start}
        if cuda:
            snapshot["peak_allocated_mib"] = peak_allocated_mib
            snapshot["peak_reserved_mib"] = peak_reserved_mib
        return snapshot

    with torch.set_grad_enabled(training):
        batches = loader if cursor < total_frames else ()
        for batch in batches:
            if training and not microbatches:
                weights = losses.scheduled_loss_weights(options, progress["step"], total_steps)
                predicted = losses.predicted_grid_probability(options["gs_grid_schedule"],
                                                              progress["step"], total_steps)
                update_frames = min(loader.batch_size * accumulation, total_frames - cursor)
                step_sums = _MetricSums(device)
                step_start = perf_counter()
                optimizer.zero_grad(set_to_none=True)
            for group in batch:
                frames = len(group[0])
                terms, metrics, occupancy_counts = _reconstruction_group(
                    model, volume, group, settings, device, backend=backend,
                    training=training, predicted=predicted, cache=cache)
                loss = sum(weights[name] * value for name, value in terms.items())
                if training:
                    (loss * (frames / update_frames)).backward()
                report = {**terms, **metrics, "total": loss}
                totals.add(report, frames, occupancy_counts)
                if training:
                    step_sums.add(report, frames, occupancy_counts)
                if training and train_options.get("log_every", 0):
                    interval.add(report, frames, occupancy_counts)
                cursor = totals.frames
            microbatches += 1
            if not training or (microbatches < accumulation and cursor < total_frames):
                continue
            norm = torch.nn.utils.clip_grad_norm_(volume.parameters(), train_options["clip_grad"], error_if_nonfinite=True)
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            ema.update(volume)
            progress["step"] += 1
            microbatches = 0

            step = progress["step"]
            epoch_done = cursor == total_frames
            stopped = bool(target_steps is not None and step >= target_steps)
            outer_handles_val = bool(stopped or (not step_mode and epoch_done))
            log_every = train_options.get("log_every", 0)
            save_every = train_options.get("checkpoint_every", 0)
            ckpt_steps = train_options.get("checkpoint_every_steps", 0)
            validate_every = train_options.get("validate_every", 0)
            log = bool(log_every and (step == 1 or epoch_done or stopped or step % log_every == 0))
            periodic_val = bool(not outer_handles_val and validate_every and step % validate_every == 0)
            periodic_archive_step = bool(not outer_handles_val and ckpt_steps and step % ckpt_steps == 0)
            rolling_save = bool((not step_mode and epoch_done)
                                or (not outer_handles_val and save_every and step % save_every == 0))

            step_summary = None
            if periodic_val or (stopped and not epoch_done):
                step_values = step_sums.snapshot()
                step_summary = _summarize(step_values["sums"], step_sums.frames, perf_counter() - step_start,
                                          losses, base_weights, occupancy_counts=step_values["occupancy_counts"])
                step_summary["precision"] = precision
                step_summary["learning_rate"] = lr
                step_summary["grad_norm"] = norm.item()
                last_step_report = step_summary

            if on_step is not None and (log or rolling_save or periodic_archive_step or periodic_val):
                row = None
                if log:
                    values = interval.snapshot()
                    now = perf_counter()
                    report = _summarize(values["sums"], interval.frames, now - interval_start, losses, base_weights,
                                        occupancy_counts=values["occupancy_counts"])
                    row = {"metrics_version": METRICS_VERSION, "epoch": epoch, "step": step, "epoch_frames": cursor,
                           "precision": precision, "learning_rate": lr, "grad_norm": norm.item(), **report}
                    interval, interval_start = _MetricSums(device), now
                if rolling_save or periodic_archive_step or (stopped and not epoch_done):
                    progress["in_epoch"] = _snapshot(totals)
                if periodic_val:
                    _capture_peaks()
                on_step(row, rolling_save,
                        archive_step=step if periodic_archive_step else None,
                        eval_step_report=step_summary if periodic_val else None)
                if periodic_val:
                    volume.train(True)
                    if cuda:
                        torch.cuda.synchronize(device)
                        torch.cuda.reset_peak_memory_stats(device)
            elif stopped and not epoch_done:
                progress["in_epoch"] = _snapshot(totals)

            if stopped:
                break

    if epoch_state is not None:
        epoch_state["epoch_done"] = cursor == total_frames
        epoch_state["step_report"] = last_step_report
    summary = (progress.get("in_epoch") if training else None) or {}
    if summary.get("cursor") != cursor:
        summary = _snapshot(totals)
    report = _summarize(summary["sums"], cursor, summary["seconds"], losses, base_weights,
                        occupancy_counts=summary["occupancy_counts"])
    report["precision"] = precision
    report.update({name: value for name, value in summary.items() if name.startswith("peak_")})
    return report


def _epoch_snapshot(totals, start, partial, device):
    snapshot = {**totals.snapshot(), "seconds": partial.get("seconds", 0.) + perf_counter() - start}
    if device.type == "cuda":
        snapshot["peak_allocated_mib"] = max(partial.get("peak_allocated_mib", 0.),
                                             torch.cuda.max_memory_allocated(device) / 2**20)
        snapshot["peak_reserved_mib"] = max(partial.get("peak_reserved_mib", 0.),
                                            torch.cuda.max_memory_reserved(device) / 2**20)
    return snapshot


def _fingerprint(settings):
    root = Path(settings["dino_weights"])
    files = [root / "config.json", *sorted(root.glob("*.safetensors"))]
    if len(files) < 2:
        raise FileNotFoundError(f"本地 DINO 目录缺少 safetensors 权重: {root}")
    fingerprints = {}
    for file in files:
        with file.open("rb") as stream:
            fingerprints[file.name] = file_digest(stream, "sha256").hexdigest()
    if settings.get("model", {}).get("dino_weight_dtype") == "bf16":
        fingerprints["weight_dtype"] = "bf16"
    return fingerprints


def _load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("kind") != KIND or state.get("version") != VERSION:
        raise ValueError(f"ByteDrive-Robotic 视觉模型需要 v{VERSION} 检查点，请使用新采集数据训练")
    settings = state["settings"]
    settings["supervision"] = normalize_supervision(settings["supervision"])
    return state


def _resume_settings(settings):
    runtime_paths = {"data", "output", "collector_root", "dino_weights"}
    runtime_options = {"epochs", "total_steps", "max_steps", "validate_every",
                       "num_workers", "validation_num_workers", "prefetch_validation", "open_files_per_worker",
                       "log_every", "checkpoint_every", "checkpoint_every_epochs", "checkpoint_every_steps",
                       "packed_gaussians", "dino_cache_dir", "prefetch_batches",
                       "shuffle_mode", "shuffle_block_frames", "shuffle_buffer_blocks"}
    contract = {key: value for key, value in settings.items() if key not in runtime_paths}
    contract["model"] = {key: value for key, value in settings["model"].items()
                         if key not in ("attention_backend", "compile_encoder")}
    contract["model"].setdefault("dino_weight_dtype", "fp32")
    contract["training"] = {key: value for key, value in settings["training"].items() if key not in runtime_options}
    contract["training"].setdefault("accumulation_steps", 1)
    contract["training"].setdefault("frame_stride", 1)
    contract["training"].setdefault("warmup_steps", None)
    if contract["training"]["warmup_steps"] is not None:
        contract["training"].pop("warmup_fraction", None)
    supervision = settings["supervision"]
    supervision = {key: value for key, value in supervision.items()
                   if key not in ("ssim_backend", "gaussian_feature_backend", "gaussian_covariance_backend")}
    schedule = {"warmup_steps": None, "full_prediction_steps": None, **supervision["gs_grid_schedule"]}
    if schedule["warmup_steps"] is not None:
        schedule.pop("warmup_fraction", None)
    if schedule["full_prediction_steps"] is not None:
        schedule.pop("full_prediction_fraction", None)
    curriculum = {"ramp_steps": None, **supervision["loss_curriculum"]}
    if curriculum["ramp_steps"] is not None:
        curriculum.pop("ramp_fraction", None)
    scales = {**dict.fromkeys(supervision["loss_weights"], 1.0), **curriculum["start_scales"]}
    contract["supervision"] = {**supervision, "gs_grid_schedule": schedule,
                               "loss_curriculum": {**curriculum, "start_scales": scales}}
    return contract


def _recover_weights(output, state, checkpoints):
    progress = state["progress"]
    path = output / "best.pt"
    published = {}
    if path.is_file():
        # Windows 要求在原子替换前关闭已发布检查点的文件句柄。
        with path.open("rb") as stream:
            published = torch.load(stream, map_location="cpu", weights_only=True)["progress"]
    score, published_score = progress.get("best_score"), published.get("best_score")
    keep_best = published_score is not None and (score is None or published_score <= score)
    repair_best = not keep_best and progress.get("best_step") == progress["step"]
    epoch = state.get("archive_epoch")
    step = state.get("archive_step")
    missing_epoch = epoch is not None and not (output / f"epoch_{epoch:06d}.pt").is_file()
    missing_step = step is not None and not (output / f"step_{step:06d}.pt").is_file()
    if missing_epoch or missing_step:
        checkpoints.save_training_checkpoint(output, state, archive_epoch=epoch, archive_step=step, best=repair_best)
    elif repair_best:
        checkpoints.save_best(output, state)
    winner = published if keep_best else progress
    return {key: winner[key] for key in ("best_score", "best_step") if key in winner}


def _trim_step_log(path, step):
    """移除上个进程在已保存训练位置之后写入的行。"""
    if not path.is_file():
        return
    with path.open("r+b") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                return
            if not line.endswith(b"\n") or json.loads(line)["step"] > step:
                stream.truncate(offset)
                return


def train(settings, *, resume=False):
    """以 CUDA 运行正式训练，发布步级续训点和逐轮 EMA 权重。"""
    require_cuda(settings["training"]["precision"])
    require_batched_renderer()
    return _train(settings, torch.device("cuda"), resume=resume)


def _train(settings, device, *, resume):
    collector = bind_collector(settings["collector_root"])
    checkpoints = collector.load("src.training.checkpoints")
    adamw_param_groups = collector.load("src.training.optimizer").adamw_param_groups
    schedule_module = collector.load("src.training.schedule")
    warmup_cosine = schedule_module.warmup_cosine
    resolve_planned_steps = schedule_module.resolve_planned_steps
    resolve_target_steps = schedule_module.resolve_target_steps
    world3d = collector.load("data.world3d")
    episode_sampling = collector.load("src.training.episode_sampling")

    options = settings["training"]
    step_mode = options.get("total_steps") is not None
    limit = options.get("max_steps", 0)
    ckpt_epochs = options.get("checkpoint_every_epochs", 1)
    ckpt_steps = options.get("checkpoint_every_steps", 0)
    output = Path(settings["output"])
    output.mkdir(parents=True, exist_ok=True)
    with checkpoints.output_lock(output), ExitStack() as resources:
        last = output / "last.pt"
        if (not resume and (last.exists() or (output / "best.pt").exists()
                            or any(output.glob("epoch_*.pt")) or any(output.glob("step_*.pt")))):
            raise FileExistsError("训练输出已有检查点，请使用 --resume 或选择新的输出目录")
        if resume and not last.is_file():
            raise FileNotFoundError(last)
        old = _load(last) if resume else None
        progress = {"epoch": 0, "step": 0, "history": []}
        if old is not None:
            if not all(key in old for key in ("online_model", "optimizer", "scheduler", "rng", "manifest")):
                raise ValueError("续训需要完整且兼容的 last.pt 检查点")
            if old["version"] != VERSION or old.get("training_objective_version") != TRAINING_OBJECTIVE_VERSION:
                raise ValueError("检查点训练目标版本不匹配，请在新目录开始训练")
            old_options = old["settings"]["training"]
            old_step_mode = old_options.get("total_steps") is not None
            if old_step_mode != step_mode:
                raise ValueError("续训不允许在轮数预算（epochs）与步数预算（total_steps）模式间切换")
            if step_mode:
                if options["total_steps"] < old_options["total_steps"]:
                    raise ValueError(f"续训总步数只可延长，原计划为 {old_options['total_steps']} 步")
            elif options["epochs"] < old_options["epochs"]:
                raise ValueError(f"续训轮数只可延长，原计划为 {old_options['epochs']} 轮")
            old_contract = _resume_settings(old["settings"])
            if old_contract != _resume_settings(settings):
                raise ValueError("续训配置不匹配，路径、加载参数和扩训预算可调整")
            progress = old["progress"]

            def _repair_and_finish(message):
                progress.update(_recover_weights(output, old, checkpoints))
                metrics = output / "metrics.jsonl"
                expected = "".join(json.dumps(row, allow_nan=False) + "\n" for row in progress["history"])
                if not metrics.is_file() or metrics.read_text(encoding="utf-8") != expected:
                    checkpoints.write_metrics(output, progress["history"])
                _trim_step_log(output / "steps.jsonl", progress["step"])
                print(message, flush=True)
                return progress

            if not step_mode and progress["epoch"] >= options["epochs"]:
                return _repair_and_finish(f"已完成 {progress['epoch']} 轮，目标 {options['epochs']} 轮，无需续训。")
            if step_mode:
                early_target = resolve_target_steps(options["total_steps"], limit)
                if progress["step"] >= early_target:
                    return _repair_and_finish(f"已完成 {progress['step']} 步，目标 {early_target} 步，无需续训。")
            if (old["rng"]["device_rng"] is not None) != (device.type == "cuda"):
                raise ValueError("续训要求相同的设备类型以恢复随机状态")

        entries, counts = discover(settings["data"], settings["collector_root"], cache_dir=ARCHIVE_INDEX)
        if not entries:
            raise ValueError(f"没有齐备训练帧: {counts}")
        if old is None:
            splits = split_entries(entries, options["validation_fraction"], options["seed"], settings["collector_root"],
                                   frame_stride=options["frame_stride"])
            sampling = episode_sampling.sampling_strategy(options)
        else:
            saved = old["manifest"]
            strided = world3d.stride_episode_entries(entries, options["frame_stride"])
            matched = rebind_entries(saved["train"] + saved["validation"], strided)
            if len(matched) != len(strided):
                matched_paths = {entry["path"] for entry in matched}
                extra = next(entry["path"] for entry in strided if entry["path"] not in matched_paths)
                raise ValueError(f"续训数据包含原划分以外的回合: {extra}")
            train_count = len(saved["train"])
            splits = {"train": matched[:train_count], "validation": matched[train_count:]}
            sampling = old.get("sampling", {"shuffle_mode": "legacy_global"})
        effective_batch = options["batch_size"] * options.get("accumulation_steps", 1)
        updates = math.ceil(sum(len(entry["frames"]) for entry in splits["train"]) / effective_batch)
        planned_steps = resolve_planned_steps(options, updates)
        target_steps = resolve_target_steps(planned_steps, limit)
        schedule_total_steps = planned_steps if old is None else old["schedule_total_steps"]
        if old is not None and progress["step"] >= target_steps:
            progress.update(_recover_weights(output, old, checkpoints))
            metrics = output / "metrics.jsonl"
            expected = "".join(json.dumps(row, allow_nan=False) + "\n" for row in progress["history"])
            if not metrics.is_file() or metrics.read_text(encoding="utf-8") != expected:
                checkpoints.write_metrics(output, progress["history"])
            _trim_step_log(output / "steps.jsonl", progress["step"])
            print(f"已完成 {progress['step']} 步，目标 {target_steps} 步，无需续训。", flush=True)
            return progress
        encoder = _fingerprint(settings)
        if old is not None and old["encoder"] != encoder:
            raise ValueError("续训使用的 DINO 权重与检查点不匹配")

        checkpoints.seed_torch(options["seed"], device)
        model = VisionModel(settings, device=device)
        optimizer = torch.optim.AdamW(adamw_param_groups(model.volume, options["weight_decay"]),
                                      lr=options["learning_rate"])
        scheduler = warmup_cosine(optimizer, schedule_total_steps, options["warmup_fraction"],
                                  min_lr_ratio=options["min_lr_ratio"],
                                  warmup_steps=options.get("warmup_steps"))
        ema = checkpoints.EMA(model.volume, options["ema_decay"], state=old["model"] if old else None,
                              step=old["progress"]["step"] if old else 0)
        if old:
            if len(old["optimizer"]["param_groups"]) != len(optimizer.param_groups):
                raise ValueError("续训检查点的优化器参数组与当前训练代码不兼容，请在新目录开始训练")
            model.volume.load_state_dict(old["online_model"])
            optimizer.load_state_dict(old["optimizer"])
            scheduler.load_state_dict(old["scheduler"])
            checkpoints.restore_rng(old["rng"], device)
            progress.update(_recover_weights(output, old, checkpoints))
            checkpoints.write_metrics(output, progress["history"])
            del old

        train_loader = ArchiveLoader(splits["train"], settings, device, training=True, sampling=sampling)
        resources.callback(train_loader.close)
        validation_loader = ArchiveLoader(splits["validation"], settings, device, training=False)
        resources.callback(validation_loader.close)
        if options.get("prefetch_validation", False):
            prefetch = collector.load("src.training.validation_prefetch")
            train_loader, validation_loader = prefetch.prefetch_first_validation(train_loader, validation_loader)
        cache_dir = options.get("dino_cache_dir")
        cache = DinoCache(cache_dir, encoder) if cache_dir else None
        step_log = output / "steps.jsonl"
        _trim_step_log(step_log, progress["step"])

        def _build_state():
            return {"kind": KIND, "version": VERSION, "training_objective_version": TRAINING_OBJECTIVE_VERSION,
                    "settings": settings, "encoder": encoder, "manifest": splits, "sampling": sampling,
                    "schedule_total_steps": schedule_total_steps,
                    "model": ema.model.state_dict(), "online_model": model.volume.state_dict(),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "rng": checkpoints.rng_state(device), "progress": progress}

        def save_checkpoint(*, archive_epoch=None, archive_step=None, best=False):
            checkpoints.save_training_checkpoint(output, _build_state(),
                                                 archive_epoch=archive_epoch, archive_step=archive_step, best=best)

        def save_best_only():
            checkpoints.save_best(output, _build_state())

        def publish_step(row, save, *, archive_step=None, eval_step_report=None):
            if row is not None:
                line = json.dumps(row, allow_nan=False)
                with step_log.open("a", encoding="utf-8") as stream:
                    stream.write(line + "\n")
                print(line, flush=True)
            best = False
            if eval_step_report is not None:
                validation = (_epoch(model, ema.model, validation_loader, settings, device, progress=progress,
                                     total_steps=schedule_total_steps, epoch=progress["epoch"] + 1, cache=cache)
                              if len(validation_loader.dataset) else None)
                val_row = {"metrics_version": METRICS_VERSION, "epoch": progress["epoch"] + 1,
                           "step": progress["step"], "partial": True,
                           "training": eval_step_report, "validation": validation}
                progress["history"].append(val_row)
                best = checkpoints.update_best(progress, validation["total"] if validation is not None else None)
                checkpoints.write_metrics(output, progress["history"])
                print(json.dumps(val_row, allow_nan=False), flush=True)
            if save or archive_step is not None:
                save_checkpoint(archive_step=archive_step, best=best)
            elif best:
                save_best_only()

        while progress["step"] < target_steps:
            epoch = progress["epoch"] + 1
            epoch_state = {}
            training = _epoch(model, model.volume, train_loader, settings, device, progress=progress,
                              total_steps=schedule_total_steps, epoch=epoch, optimizer=optimizer,
                              scheduler=scheduler, ema=ema, on_step=publish_step, cache=cache,
                              target_steps=target_steps, epoch_state=epoch_state)
            epoch_done = epoch_state["epoch_done"]
            budget_done = progress["step"] >= planned_steps
            stopped = progress["step"] >= target_steps
            if epoch_done:
                progress.pop("in_epoch", None)
                progress["epoch"] = epoch
            if not step_mode or stopped:
                validation = (_epoch(model, ema.model, validation_loader, settings, device, progress=progress,
                                     total_steps=schedule_total_steps, epoch=epoch, cache=cache)
                              if len(validation_loader.dataset) else None)
                row_train = training if (epoch_done or epoch_state["step_report"] is None) else epoch_state["step_report"]
                row = {"metrics_version": METRICS_VERSION, "epoch": epoch, "step": progress["step"],
                       "training": row_train, "validation": validation}
                if step_mode and not budget_done:
                    row["partial"] = True
                elif not step_mode and not epoch_done:
                    row["partial"] = True
                progress["history"].append(row)
                best = checkpoints.update_best(progress, validation["total"] if validation is not None else None)
                if step_mode:
                    archive_epoch = None
                    archive_step = progress["step"] if (budget_done or (ckpt_steps and progress["step"] % ckpt_steps == 0)) else None
                else:
                    archive_epoch = (epoch if epoch_done and (
                        stopped or epoch == options["epochs"]
                        or (ckpt_epochs and epoch % ckpt_epochs == 0)
                    ) else None)
                    archive_step = progress["step"] if (ckpt_steps and progress["step"] % ckpt_steps == 0) else None
                save_checkpoint(archive_epoch=archive_epoch, archive_step=archive_step, best=best)
                checkpoints.write_metrics(output, progress["history"])
                print(json.dumps(row, allow_nan=False), flush=True)
            if stopped:
                break
    return progress


def _validation_entries(state, settings, data, saved_split, *, cache_dir=None):
    frame_stride = settings["training"].get("frame_stride", 1)
    world3d = bind_collector(settings["collector_root"]).load("data.world3d")
    if data is None:
        if saved_split:
            raise ValueError("--saved-split 需要同时指定 --data")
        saved = state["manifest"]["validation"]
        if not saved:
            raise ValueError("检查点未保存验证回合，请使用 --data <目录> 评估外部数据")
        available = []
        for entry in saved:
            path = Path(entry["path"])
            if not path.is_file():
                raise FileNotFoundError(f"验证归档已迁移或不存在: {path}。请指定 --data <新目录> --saved-split，"
                                        "或只用 --data 评估外部数据")
            found, _ = discover(path, settings["collector_root"], cache_dir=cache_dir)
            available.extend(found)
        try:
            return rebind_entries(saved, world3d.stride_episode_entries(available, frame_stride))
        except ValueError as error:
            raise ValueError(f"{error}。可使用 --data <新目录> --saved-split 查找原验证回合") from error
    entries, counts = discover(data, settings["collector_root"], cache_dir=cache_dir)
    if not entries:
        raise ValueError(f"没有齐备的验证帧: {counts}")
    if saved_split:
        saved = state["manifest"]["validation"]
        if not saved:
            raise ValueError("检查点未保存验证回合，请去掉 --saved-split 直接评估外部数据")
        return rebind_entries(saved, world3d.stride_episode_entries(entries, frame_stride))
    return entries


def validate(checkpoint, *, data=None, collector_root=None, dino_weights=None, saved_split=False, dino_cache_dir=None,
             precision=None, num_workers=None):
    """加载发布权重，验证保存的回合划分或指定的外部数据。"""
    if num_workers is not None and (type(num_workers) is not int or num_workers < 0):
        raise ValueError("验证 num_workers 应为非负整数")
    state = _load(checkpoint)
    settings = state["settings"]
    if num_workers is not None:
        settings["training"]["validation_num_workers"] = num_workers
    if precision is not None:
        if precision not in ("fp32", "bf16"):
            raise ValueError("验证 precision 应为 fp32 或 bf16")
        settings["training"]["precision"] = precision
    if collector_root is not None:
        settings["collector_root"] = str(collector_root)
    if dino_weights is not None:
        settings["dino_weights"] = str(dino_weights)
    entries = _validation_entries(state, settings, data, saved_split, cache_dir=ARCHIVE_INDEX)
    require_cuda(settings["training"]["precision"])
    require_batched_renderer()
    encoder = _fingerprint(settings)
    if state["encoder"] != encoder:
        raise ValueError("验证使用的 DINO 权重与检查点不匹配")
    device = torch.device("cuda")
    model = VisionModel(settings, device=device)
    model.volume.load_state_dict(state["model"])
    cache = DinoCache(dino_cache_dir, encoder) if dino_cache_dir is not None else None
    loader = ArchiveLoader(entries, settings, device, training=False)
    try:
        report = _epoch(model, model.volume, loader, settings, device, progress=state["progress"], total_steps=1,
                        cache=cache)
    finally:
        loader.close()
    return {"metrics_version": METRICS_VERSION, **report}
