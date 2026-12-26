"""训练 3DWS 点云自编码器并提供 rank 0 诊断、多视角评估和精确续训。

模块: src/training/world3d/encoder_decoder/engine.py
依赖: torch, config, data.world3d, src.model.world3d.encoder_decoder, src.training, .cloud_batches
读取配置: world3d_encoder_decoder
对外接口: train, load_model
"""

from contextlib import ExitStack, nullcontext
from itertools import islice
from math import ceil, isfinite
from time import perf_counter

import torch

from config import project_path
from data.world3d import ViewCloudFrames, split_view_episodes
from src.model.world3d.encoder_decoder import PointCloudAutoencoder
from src.model.world3d.encoder_decoder.checks import skip_bounds_value_check, supports_triton_cuda
from src.model.world3d.encoder_decoder.losses import (RenderTargets, augmented_view, consistency_loss,
                                                      perturb_latent, predicted_grid_probability,
                                                      reconstruction_terms, scheduled_loss_weights,
                                                      summarize_render_metrics)
from src.training.checkpoints import (EMA, output_lock, recover_weights, restore_rng, rng_state, save_best,
                                      save_training_checkpoint, seed_torch, update_best, write_metrics)
from src.training.checks import require_cuda_bf16
from src.training.compile import resolve_compile
from src.training.distributed import LocalBackward, distributed_run
from src.training.episode_sampling import SAMPLING_KEYS, sampling_strategy
from src.training.optimizer import adamw_param_groups
from src.training.precision import fp32_math
from src.training.schedule import resolve_planned_steps, resolve_target_steps, warmup_cosine
from src.training.validation_prefetch import prefetch_first_validation

from .cloud_batches import CloudOrder, cloud_loader


VERSION = 18
INFERENCE_VERSIONS = (17, VERSION)
TRAINING_OBJECTIVE_VERSION = 16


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
    model = PointCloudAutoencoder(state["settings"], anisotropic_voxel_scale=state["version"] >= 18)
    model.load_state_dict(state["model"])
    return model.to(select_device(device)).eval()


def _batch(batch, device, sizes):
    """按分辨率传输拼接后的相机张量，再按帧拆分监督视图。"""
    if len(batch) == 5:
        xyz, rgb, bounds, lengths, packed_views = batch
    else:
        xyz, rgb, bounds, lengths = batch
        packed_views = ()
    xyz, rgb, bounds = (
        value.to(device=device, non_blocking=value.is_pinned())
        for value in (xyz, rgb, bounds)
    )
    by_frame = [{} for _ in lengths]
    for items, counts, fields in packed_views:
        views = {key: value.to(device=device, non_blocking=value.is_pinned()) for key, value in fields.items()}
        views["rgb"] = views["rgb"].float().div_(255.0)
        split_fields = [value.split(counts) for value in views.values()]
        for (item, number), values in zip(items, zip(*split_fields, strict=True), strict=True):
            by_frame[item][number] = dict(zip(views, values, strict=True))
    views_list = [tuple(groups[index] for index in sorted(groups)) or None for groups in by_frame]
    views_list = [groups[0] if groups is not None and len(groups) == 1 else groups for groups in views_list]
    return [RenderTargets(points, colors, sizes, workspace, views=views)
            for points, colors, workspace, views in zip(
                xyz.split(lengths), rgb.split(lengths), bounds, views_list, strict=True)]


def _gradient_groups(model):
    # 第二视图结束后解码器梯度已定型，可在编码器反传前提交归约。
    decoder = (model.decoder_input, model.up, model.refine, model.decoder_norm, model.occupancy,
               model.splat_hidden, model.splat_head)
    decoder_parameters = {p for module in decoder for p in module.parameters()}
    parameters = tuple(reversed(tuple(model.parameters())))
    return (tuple(p for p in parameters if p in decoder_parameters),
            tuple(p for p in parameters if p not in decoder_parameters))


def _elapsed(device, start, name, profile):
    if profile is not None:
        sync(device)
        profile[name] = profile.get(name, 0.0) + perf_counter() - start


def _predicted_grid_probability(settings, step, total_steps):
    return predicted_grid_probability(settings["gs_grid_schedule"], step, total_steps)


def _step(model, targets, settings, profile=None, *, sample_weight=None, precision="fp32", forward=None,
          loss_weights=None, overlap=False, predicted_grid_probability=0.0):
    training = sample_weight is not None
    device = targets[0].xyz.device
    if forward is None:
        def forward(method, *args, **kwargs):
            return getattr(model, method)(*args, **kwargs)

    start = perf_counter()
    inputs = [(target.normalized_xyz, target.input_rgb) for target in targets]
    bounds = torch.stack([target.bounds for target in targets])
    grid_kwargs = {}
    if device.type == "cuda" and settings.get("packed_gaussians", False):
        grid_kwargs["packed_gaussians"] = True
    if training and predicted_grid_probability < 1.0:
        grid_kwargs["gt_occupancy"] = torch.stack([target.occupied[-1] for target in targets])
        if predicted_grid_probability > 0.0:
            # 两份增强使用相同的逐帧网格来源。
            grid_kwargs["use_predicted"] = torch.rand(len(targets), device=device) < predicted_grid_probability
    views = []
    for _ in range(2 if training else 1):
        clouds = [augmented_view(*data, settings) for data in inputs] if training else inputs
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            views.append(forward("encode_normalized", *zip(*clouds), bounds, profile=profile))
    _elapsed(device, start, "encode", profile)
    weights = settings["loss_weights"] if loss_weights is None else loss_weights
    reports = {}
    latent_grads = []
    view_count = len(views)
    for view_index, latent in enumerate(views):
        start = perf_counter()
        base_latent = latent.detach().requires_grad_(True) if training else latent
        decoder_latent = perturb_latent(base_latent, settings) if training else base_latent
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            outputs = forward("decode", decoder_latent, bounds, **grid_kwargs)
        _elapsed(device, start, "decode", profile)
        start = perf_counter()
        terms, metrics = reconstruction_terms(outputs, targets, settings, profile=profile, training=training)
        loss = sum(weights[name] * value for name, value in terms.items())
        _elapsed(device, start, "supervision", profile)
        start = perf_counter()
        if training:
            with forward.last_backward(0) if overlap and view_index == view_count - 1 else nullcontext():
                (loss * (sample_weight / view_count)).backward()
            latent_grads.append(base_latent.grad)
        _elapsed(device, start, "backward", profile)
        summary = {**terms, **metrics, "total": loss}
        for name, value in summary.items():
            detached = value.detach().double() / view_count
            reports[name] = detached if name not in reports else reports[name] + detached
        del base_latent, decoder_latent, outputs, terms, metrics, loss, summary
    if training:
        start = perf_counter()
        consistency = consistency_loss(*views, targets)
        # 重建梯度与一致性梯度一起穿过两份 Encoder 图。
        with forward.last_backward(1) if overlap else nullcontext():
            torch.autograd.backward((*views, (sample_weight * weights["consistency"]) * consistency),
                                    (*latent_grads, None))
        _elapsed(device, start, "backward", profile)
        consistency_value = consistency.detach().double()
        reports["consistency"] = consistency_value
        reports["total"] = reports["total"] + weights["consistency"] * consistency_value
    return reports


def _accumulate(totals, report, count):
    for name, value in report.items():
        scaled = value * count
        totals[name] = scaled if name not in totals else totals[name] + scaled


def _materialize_metrics(totals, *, error_message="3DWS 重建损失出现非有限值"):
    """在步边界或评估末尾一次性将设备端标量统计同步回 CPU 并校验有限性。"""
    if not totals:
        return {}
    keys = tuple(totals)
    values = list(totals.values())
    if isinstance(values[0], torch.Tensor):
        numbers = torch.stack([value.detach().double() for value in values]).tolist()
    else:
        numbers = [float(value) for value in values]
    result = dict(zip(keys, numbers, strict=True))
    if not all(isfinite(value) for value in numbers):
        if "consistency" in result and not isfinite(result["consistency"]):
            raise FloatingPointError("3DWS 一致性损失出现非有限值")
        raise RuntimeError(error_message)
    return result


@torch.no_grad()
def _evaluate(model, loader, settings, run):
    if not len(loader.dataset):
        return None
    model.eval()
    totals = {}
    with run.check_local(), skip_bounds_value_check():
        for batch in loader:
            targets = _batch(batch, run.device, model.sizes)
            _accumulate(totals, _step(model, targets, settings), len(targets))
        totals = _materialize_metrics(totals, error_message="3DWS 验证损失出现非有限值")
    return _global_metrics(totals, len(loader.dataset), run)


def _summarize_metrics(parts, count):
    combined = {}
    for part in parts:
        _accumulate(combined, part, 1)
    return summarize_render_metrics({name: value / count for name, value in combined.items()})


def _global_metrics(totals, count, run):
    return run.primary(_summarize_metrics, run.gather(totals), count)


def _checkpoint(output, state, model, optimizer, scheduler, manifest, sampling, run, *,
                archive_epoch=None, archive_step=None, best=False):
    local = {**rng_state(run.device), "totals": state["progress"]["totals"]}
    ranks = run.gather(local)

    def publish():
        state.update(online_model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     manifest=manifest, sampling=sampling, device=run.device.type, world_size=run.size, ranks=ranks)
        save_training_checkpoint(output, state, archive_epoch=archive_epoch, archive_step=archive_step, best=best)

    run.primary(publish)


def _latest(output):
    rolling = output / "last.pt"
    rolling_step = -1
    if rolling.is_file():
        state = torch.load(rolling, weights_only=True, map_location="cpu", mmap=True)
        if "archive_epoch" in state:
            return rolling
        rolling_step = state["progress"]["step"]
    for path in sorted(output.glob("epoch_[0-9]*.pt"), reverse=True):
        state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        if "online_model" in state:
            return path if state["progress"]["step"] >= rolling_step else rolling
    if rolling_step >= 0:
        return rolling
    raise FileNotFoundError(f"未找到可恢复检查点: {output}")


def train(settings, resume=None):
    """保存最近十份 epoch 权重及滚动恢复点，恢复到下一个未消费批次。"""
    # 未经过配置加载的旧调用沿用原来的余弦终点。
    if "min_lr_ratio" not in settings:
        settings = {**settings, "min_lr_ratio": 0.0}
    with distributed_run(settings["device"], select_device) as run:
        precision = settings["precision"] if run.device.type == "cuda" else "fp32"
        compute = fp32_math(run.device) if precision == "fp32" else nullcontext()
        with compute, ExitStack() as lock:
            return _train(settings, resume, run, lock, precision=precision)


def _train(settings, resume, run, lock, *, precision):
    output = project_path(settings["output"])
    device = run.device
    with run.check_local():
        require_cuda_bf16(device, precision)
    path = (output / "last.pt" if resume == "latest" else project_path(resume)) if resume else None
    same_output = bool(path is not None and path.parent == output)
    if same_output:
        run.primary(lock.enter_context, output_lock(output))
    manifest = run.primary(split_view_episodes, settings["data"], settings["validation_fraction"], settings["seed"],
                           frame_stride=settings["frame_stride"], cameras=settings["render_cameras"],
                           cache_dir=project_path("output/cache/3dws-view-index"))
    sampling = sampling_strategy(settings)
    saved = None
    if resume:
        if resume == "latest":
            path = run.primary(_latest, output)
        with run.check_local():
            saved = _load(path)
        if "online_model" not in saved:
            raise ValueError(f"精确续训需要完整训练检查点，请使用 --resume latest 或 last.pt: {path}")
        if saved.get("training_objective_version") != TRAINING_OBJECTIVE_VERSION:
            raise ValueError("检查点训练目标与当前版本不兼容，请使用原训练代码续训")
        if saved["version"] != VERSION:
            raise ValueError(f"精确续训需要 v{VERSION} 检查点: {path}")
        saved_channels = saved["settings"]["latent_channels"]
        if settings["latent_channels"] != saved_channels:
            raise ValueError(f"续训需设置 latent_channels: {saved_channels}，与检查点保持一致")
        adjustable = {"output", "device", "max_steps", "checkpoint_every_epochs", "checkpoint_every_steps",
                      "validate_every", "compile",
                      "packed_gaussians", "ssim_backend", "sparse_depthwise_backend", "dense_depthwise_backend", "point_qk_backend",
                      "gaussian_feature_backend", "gaussian_covariance_backend",
                      "num_workers", "validation_num_workers", "prefetch_validation", "prefetch_batches",
                      "open_files_per_worker",
                      "grad_norm_log_every",
                      *SAMPLING_KEYS}
        compat_defaults = {"frame_stride": 1, "latent_noise_max": 0.0, "latent_noise_prob": 1.0,
                           "total_steps": None, "warmup_steps": None, "checkpoint_every_steps": 0,
                           "min_lr_ratio": 0.0}
        saved_settings = saved["settings"]
        saved_noise_max = saved_settings.get("latent_noise_max", 0.0)

        def _compatible(key):
            if key == "latent_noise_prob" and settings["latent_noise_max"] == 0 and saved_noise_max == 0:
                return True
            if key == "epochs":
                cur_total, old_total = settings.get("total_steps"), saved_settings.get("total_steps")
                if cur_total is not None and old_total is not None and cur_total == old_total:
                    return True
            if key == "warmup_fraction":
                cur_warm, old_warm = settings.get("warmup_steps"), saved_settings.get("warmup_steps")
                if cur_warm is not None and old_warm is not None and cur_warm == old_warm:
                    return True
            if key == "gs_grid_schedule":
                cur = {"warmup_steps": None, "full_prediction_steps": None, **settings[key]}
                old = {"warmup_steps": None, "full_prediction_steps": None, **saved_settings.get(key, {})}
                if cur["warmup_steps"] is not None and cur["warmup_steps"] == old["warmup_steps"]:
                    cur.pop("warmup_fraction", None)
                    old.pop("warmup_fraction", None)
                if cur["full_prediction_steps"] is not None and cur["full_prediction_steps"] == old["full_prediction_steps"]:
                    cur.pop("full_prediction_fraction", None)
                    old.pop("full_prediction_fraction", None)
                return cur == old
            if key == "loss_curriculum":
                cur = {"ramp_steps": None, **settings[key]}
                old = {"ramp_steps": None, **saved_settings.get(key, {})}
                if cur["ramp_steps"] is not None and cur["ramp_steps"] == old["ramp_steps"]:
                    cur.pop("ramp_fraction", None)
                    old.pop("ramp_fraction", None)
                return cur == old
            return settings[key] == saved_settings.get(key, compat_defaults.get(key))

        if any(not _compatible(key) for key in settings if key not in adjustable):
            raise ValueError("续训配置与检查点不兼容，需保持原训练日程")
        if saved["manifest"] != manifest or device.type != saved["device"] or run.size != saved["world_size"]:
            raise ValueError("续训要求相同的数据回合清单、采样帧、设备类型和 world size")
        sampling = saved.get("sampling", {"shuffle_mode": "global"})
        if same_output and resume != "latest" and path != run.primary(_latest, output):
            raise ValueError("从较早的检查点恢复，请使用新的输出目录")
    seed_torch(settings["seed"] + run.rank, device)
    model = PointCloudAutoencoder(settings).to(device)
    optimizer = torch.optim.AdamW(adamw_param_groups(model, settings["weight_decay"]),
                                  lr=settings["learning_rate"])
    progress = {"epoch": 0, "cursor": 0, "step": 0, "totals": {}, "history": [], "elapsed": 0.0,
                "partial_validation": None, "loss_weights": None, "grad_norms": None}
    checkpoint_path = path if same_output else output / "last.pt"
    profile = {}
    limit = settings["max_steps"]
    step_budget = settings.get("total_steps")
    step_mode = step_budget is not None
    batch_size = settings["batch_size"]
    accumulation = settings["accumulation_steps"]
    effective = batch_size * accumulation * run.size
    with (ViewCloudFrames(manifest["train"], open_files=settings["open_files_per_worker"],
                          render_size=settings["render_size"]) as training,
          ViewCloudFrames(manifest["validation"], open_files=min(4, settings["open_files_per_worker"]),
                          render_size=settings["render_size"]) as validation):
        if not len(training):
            raise ValueError("3DWS 自编码器训练划分没有有效点云帧")
        total_steps = resolve_planned_steps(settings, ceil(len(training) / effective))
        target_steps = resolve_target_steps(total_steps, limit)
        if saved is not None and not same_output and saved["progress"]["step"] >= target_steps:
            raise ValueError("恢复到新目录时，请将训练上限设在检查点进度之后")
        scheduler = warmup_cosine(optimizer, total_steps, settings["warmup_fraction"],
                                  min_lr_ratio=settings["min_lr_ratio"],
                                  warmup_steps=settings.get("warmup_steps"))
        if saved is not None:
            progress = saved["progress"]
            local = saved["ranks"][run.rank]
            progress["totals"] = local["totals"]
            model.load_state_dict(saved["online_model"])
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            if same_output:
                progress.update(run.primary(recover_weights, output, saved))
            else:
                progress.pop("best_step", None)
                progress.pop("best_score", None)
        forward = LocalBackward(model, run, parameter_groups=_gradient_groups(model))
        lock.callback(forward.close)
        ema = EMA(model, settings["ema_decay"], saved["model"] if saved is not None else None,
                  step=progress["step"])
        dense_triton = (settings.get("dense_depthwise_backend") == "triton"
                        and precision == "bf16" and supports_triton_cuda(device))
        # 专用反向的形状由 Triton 自行特化，避免把动态解码编译叠在外层。
        compile_enabled = not dense_triton and resolve_compile(settings["compile"], device)
        if compile_enabled:
            model.compile_decode()
            if ema.model is not model:
                ema.model.compile_decode()
        if saved is not None:
            restore_rng(local, device)
            del saved
        if not same_output:
            run.primary(output.mkdir, parents=True)
            run.primary(lock.enter_context, output_lock(output))
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        order = CloudOrder(training.ends, sampling, run.rank, run.size,
                           cameras_per_step=settings["cameras_per_step"])
        train_batches = cloud_loader(training, settings, device, order)
        val_batches = cloud_loader(validation, settings, device, range(run.rank, len(validation), run.size),
                                   training=False)
        if settings.get("prefetch_validation", False):
            train_batches, val_batches = prefetch_first_validation(train_batches, val_batches)
        step_profile = None if device.type == "cuda" else profile
        stream = None
        start_step = progress["step"]
        ckpt_steps = settings.get("checkpoint_every_steps", 0)
        ckpt_epochs = settings["checkpoint_every_epochs"]
        validate_every = settings["validate_every"]
        try:
            while progress["step"] < target_steps:
                model.train()
                order.reset(settings["seed"] + progress["epoch"], progress["cursor"])
                stream = iter(train_batches)
                while progress["cursor"] < len(training) and progress["step"] < target_steps:
                    clock = perf_counter()
                    data_clock = clock
                    group_count = min(effective, len(training) - progress["cursor"])
                    local_count = len(range(run.rank, group_count, run.size))
                    step_weights = scheduled_loss_weights(settings, progress["step"], total_steps)
                    predicted_grid_probability = _predicted_grid_probability(settings, progress["step"], total_steps)
                    grad_log_every = settings["grad_norm_log_every"]
                    log_diagnostics = bool(
                        run.rank == 0 and grad_log_every
                        and (progress["step"] == 0 or (progress["step"] + 1) % grad_log_every == 0)
                    )
                    step_totals = {}
                    microbatches = ceil(local_count / batch_size)
                    optimizer.zero_grad(set_to_none=True)
                    with forward.gradient_step(), skip_bounds_value_check():
                        for micro_index, batch in enumerate(islice(stream, microbatches)):
                            profile["data_wait"] = profile.get("data_wait", 0.0) + perf_counter() - data_clock
                            targets = _batch(batch, device, model.sizes)
                            report = _step(
                                model, targets, settings, step_profile,
                                sample_weight=len(targets) / group_count, precision=precision, forward=forward,
                                loss_weights=step_weights,
                                overlap=run.size > 1 and group_count == effective and micro_index + 1 == microbatches,
                                predicted_grid_probability=predicted_grid_probability,
                            )
                            _accumulate(step_totals, report, len(targets))
                            data_clock = perf_counter()
                        step_totals = _materialize_metrics(step_totals)
                    _accumulate(progress["totals"], step_totals, 1)
                    decoder_grad = model.decoder_input.weight.grad
                    decoder_norm = decoder_grad.norm() if log_diagnostics and decoder_grad is not None else None
                    total_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), settings["clip_grad"], error_if_nonfinite=True
                    )
                    if log_diagnostics:
                        norms = (total_norm.tolist(), None) if decoder_norm is None else torch.stack(
                            (total_norm, decoder_norm)
                        ).tolist()
                        progress["grad_norms"] = {"step": progress["step"] + 1,
                                                  "total_pre_clip": norms[0], "decoder_input_pre_clip": norms[1]}
                    learning_rate = optimizer.param_groups[0]["lr"]
                    optimizer.step()
                    ema.update(model)
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    progress.update(learning_rate=learning_rate, precision=precision, loss_weights=step_weights)
                    progress["cursor"] += group_count
                    progress["step"] += 1
                    progress["elapsed"] += perf_counter() - clock
                    epoch_finished = progress["cursor"] == len(training)
                    budget_done = progress["step"] >= total_steps
                    stopped = progress["step"] >= target_steps
                    should_validate = bool(
                        stopped or (not step_mode and epoch_finished)
                        or (validate_every and progress["step"] % validate_every == 0)
                    )
                    periodic_step_ckpt = bool(ckpt_steps and progress["step"] % ckpt_steps == 0)
                    best = False
                    if should_validate:
                        val = _evaluate(ema.model, val_batches, settings, run)
                        model.train()
                        totals, count = (progress["totals"], len(training)) if epoch_finished else (step_totals, group_count)
                        row = {"epoch": progress["epoch"] + 1, "step": progress["step"],
                               "learning_rate": learning_rate, "precision": precision, "loss_weights": step_weights,
                               "grad_norms": progress["grad_norms"],
                               "predicted_grid_probability": predicted_grid_probability,
                               "train": _global_metrics(totals, count, run), "validation": val}
                        if epoch_finished:
                            row["train_seconds"] = progress["elapsed"]
                            progress.update(epoch=row["epoch"], cursor=0, totals={}, elapsed=0.0)
                        if budget_done or (not step_mode and epoch_finished):
                            progress["partial_validation"] = None
                        else:
                            row["partial"] = True
                            progress["partial_validation"] = val
                        progress["history"].append(row)
                        best = update_best(progress, val["total"] if val is not None else None)
                    elif epoch_finished:
                        progress.update(epoch=progress["epoch"] + 1, cursor=0, totals={}, elapsed=0.0)
                    if step_mode:
                        archive_epoch = None
                        archive_step = progress["step"] if (budget_done or periodic_step_ckpt) else None
                    else:
                        epoch = progress["epoch"]
                        archive_epoch = (epoch if epoch_finished and (
                            stopped or epoch == settings["epochs"]
                            or (ckpt_epochs and epoch % ckpt_epochs == 0)
                        ) else None)
                        archive_step = progress["step"] if periodic_step_ckpt else None
                    save_full = bool(stopped or archive_epoch is not None or archive_step is not None)
                    if save_full or (should_validate and best):
                        state = {"version": VERSION, "kind": "world3d_encoder_decoder", "progress": progress,
                                 "training_objective_version": TRAINING_OBJECTIVE_VERSION,
                                 "settings": settings, "model": ema.model.state_dict()}
                        if save_full:
                            _checkpoint(output, state, model, optimizer, scheduler, manifest, sampling, run,
                                        archive_epoch=archive_epoch, archive_step=archive_step, best=best)
                            checkpoint_path = output / "last.pt"
                        else:
                            run.primary(save_best, output, state)
                    if should_validate:
                        run.primary(write_metrics, output, progress["history"])
                    if epoch_finished or stopped:
                        break
        finally:
            del stream, train_batches, val_batches
    history = progress["history"]
    row = history[-1] if history and history[-1]["step"] == progress["step"] else {}
    if row and progress["step"] == start_step:
        run.primary(write_metrics, output, history)
    report, val = row.get("train"), row.get("validation", progress["partial_validation"])
    result = {"checkpoint": str(checkpoint_path), "step": progress["step"], "epoch": progress["epoch"],
              "best_checkpoint": str(output / "best.pt") if (output / "best.pt").is_file() else None,
              "device": str(device), "world_size": run.size, "train": report, "validation": val,
              "loss_weights": progress.get("loss_weights"), "grad_norms": progress.get("grad_norms"),
              "predicted_grid_probability": row.get("predicted_grid_probability"),
              "seconds": profile, "sampling": sampling, "compiled": compile_enabled}
    if device.type == "cuda":
        result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return result
