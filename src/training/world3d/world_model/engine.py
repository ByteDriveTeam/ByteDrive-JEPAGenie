"""准备冻结 Encoder 缓存并流式训练、验证和恢复 3DWS 预测器。

模块: src/training/world3d/world_model/engine.py
依赖: numpy, torch, config, data.world3d, src.model.world3d, src.training, .latent_residency
读取配置: world3d_world_model
对外接口: prepare, train, load_model
"""

from contextlib import ExitStack
from functools import partial
import hashlib
from itertools import islice

import numpy as np
import torch

from config import project_path
from config.checks.world3d_world_model import HISTORY_FRAMES, STAGE_COUNT, TEACHER_FORCING_STAGES, rollout_steps
from data.world3d.latent_pack import PackedLatents, ensure_pack
from data.world3d.latent_windows import LatentWindows, cache_episode, load_manifest, publish_manifest
from data.world3d.point_clouds import cloud_episodes, split_episode_groups
from src.model.world3d.encoder_decoder import PointCloudAutoencoder
from src.model.world3d.encoder_decoder.checks import skip_bounds_value_check, validate_cloud
from src.model.world3d.encoder_decoder.model import normalize_xyz
from src.model.world3d.world_model import WorldModel
from src.training.checkpoints import (EMA, output_lock as _lock_output, recover_weights, restore_rng, rng_state,
                                      save_best, save_training_checkpoint, seed_torch, update_best, write_metrics)
from src.training.checks import require_cuda_bf16
from src.training.compile import compile_callable, resolve_compile
from src.training.distributed import DistributedRun, LocalBackward, distributed_run
from src.training.optimizer import adamw_param_groups
from src.training.schedule import warmup_cosine
from src.training.world3d.encoder_decoder import load_model as load_encoder, select_device

from .latent_residency import place_latents, resolve_latent_cache_dtype
from .rollout import epoch_precision, in_fp32_tail, noisy_history, stage_microbatch
from .stream import StreamSchedule, stream_group


VERSION = 16
INFERENCE_VERSIONS = (15, VERSION)
KIND = "world3d_world_model"
MODEL_SETTINGS = ("layers", "rope_base", "dim", "heads", "ffn_mult", "film_hidden", "no_rope_heads")
TRAINING_START_STRIDE = 4
STAGE2_VALIDATION_STEPS = 16
STAGE2_VALIDATION_WINDOWS = 32
LONG_VALIDATION_STEPS = (16, 32, 64)
LONG_VALIDATION_EPISODES = 8


def _encode_cloud_batch(encoder, clouds, device):
    """在主机端校验归档点云张量，并在 CUDA 上打包为三项字段执行异步传输。"""
    xyz, rgb, bounds = zip(*(tuple(torch.from_numpy(value) for value in cloud) for cloud in clouds), strict=True)
    if device.type != "cuda":
        return encoder.encode(xyz, rgb, bounds)

    for points, colors, box in zip(xyz, rgb, bounds, strict=True):
        validate_cloud(points, colors, box)
    lengths = [len(points) for points in xyz]
    points = torch.cat(xyz).to(device, non_blocking=True).split(lengths)
    colors = torch.cat(rgb).to(device, non_blocking=True).split(lengths)
    boxes = torch.stack(bounds).to(device, non_blocking=True).float()
    normalized = [normalize_xyz(cloud.float(), box) for cloud, box in zip(points, boxes, strict=True)]
    with skip_bounds_value_check():
        return encoder.encode_normalized(normalized, colors, boxes)


@torch.no_grad()
def prepare(settings):
    """逐回合编码原始点云，返回可在四个阶段共享的 manifest。"""
    if not settings["encoder_checkpoint"].strip():
        raise ValueError("离线编码需要 --encoder-checkpoint")
    horizons = rollout_steps(settings)
    checkpoint = project_path(settings["encoder_checkpoint"])
    device = select_device(settings["device"])
    precision = settings.get("encoding_precision", "fp32")
    if precision == "bf16":
        if device.type != "cuda":
            raise ValueError("离线 BF16 编码需要 CUDA 设备")
        with torch.cuda.device(device):
            require_cuda_bf16(device, precision)
    elif precision != "fp32":
        raise ValueError("encoding_precision 需要 fp32 或 bf16")
    sources = cloud_episodes(settings["data"])
    before = checkpoint.stat()
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    encoder = load_encoder(checkpoint, device).requires_grad_(False)
    after = checkpoint.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"编码器加载期间检查点发生变化: {checkpoint}")
    identity = {"sha256": digest, "grid_size": list(encoder.sizes[-1]),
                "latent_channels": encoder.settings["latent_channels"],
                "device": str(device), "torch": str(torch.__version__),
                "encoding_revision": encoder.encoding_revision}
    if precision == "bf16":
        identity["encoding_precision"] = precision

    def encode(clouds):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            latents = _encode_cloud_batch(encoder, clouds, device)
        return latents.float().cpu().numpy()

    root = project_path(settings["cache"])
    entries, skipped = [], []
    window_counts = np.zeros(STAGE_COUNT, dtype=np.int64)
    hits = 0
    for source in sources:
        entry, lengths, reused = cache_episode(root, source, identity, settings["encoding_batch_size"], encode)
        if entry is None:
            skipped.append(source["path"])
        else:
            entries.append(entry)
            window_counts += [np.count_nonzero(lengths >= horizon) for horizon in horizons]
            hits += reused
    if not entries:
        raise ValueError("未找到连续对齐的点云与有效双臂命令窗口。"
                         "一步训练需要连续 9 帧彩色点云和第 7、8 帧的有效双臂命令。")
    manifest = publish_manifest(root, identity, entries)
    _, manifest_data = load_manifest(manifest)
    cache_dtype = resolve_latent_cache_dtype(settings, device)
    directory, packed_reused = ensure_pack(manifest, manifest_data, dtype=cache_dtype)
    with PackedLatents(directory, manifest, manifest_data, dtype=cache_dtype) as packed:
        packed_bytes = packed.nbytes
    return {"manifest": str(manifest), "episodes": len(entries), "reused": hits, "skipped": skipped,
            "windows_by_stage": window_counts.tolist(), "packed_cache": str(directory),
            "packed_reused": packed_reused, "packed_bytes": packed_bytes, "packed_dtype": cache_dtype}


def _load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("kind") != KIND:
        raise ValueError(f"不支持的 3DWS 预测器检查点: {path}")
    if state.get("version") not in INFERENCE_VERSIONS:
        raise ValueError(f"3DWS 预测器检查点版本 {state.get('version')} 不兼容，"
                         f"当前版本为 v{VERSION}，请使用匹配的 latent 缓存从第 1 阶段训练: {path}")
    return state


def _model(settings, encoder, *, activation_checkpointing=False):
    return WorldModel(settings, encoder["latent_channels"], encoder["grid_size"],
                      activation_checkpointing=activation_checkpointing)


def load_model(path, device="auto", *, compile_online=False):
    """恢复预测器及其 Encoder 摘要，按需编译 CUDA 上的在线单步推理。"""
    state = _load(project_path(path))
    model = _model(state["settings"], state["encoder"])
    model.load_state_dict(state["model"])
    model.encoder_sha256 = state["encoder"]["sha256"]
    device = select_device(device)
    model.to(device).eval()
    if compile_online and resolve_compile("auto", device) and model.prepare_flex_attention():
        model.forward_step = compile_callable(model.forward_step, dynamic=False)
    return model


def _report(totals, counts):
    totals = np.asarray(totals)
    samples = sum(counts)
    return {"loss": float(totals[0].sum() / samples),
            "per_step": [float(value / count) if count else None for value, count in zip(totals[0], counts)],
            "copy_last": float(totals[1].sum() / samples),
            "copy_last_per_step": [float(value / count) if count else None for value, count in zip(totals[1], counts)],
            "per_step_counts": list(counts)}


def _accumulate(reports, totals, counts):
    for chunks, losses in reports:
        steps = losses.shape[1]
        totals[:, :steps] += losses
        counts[:steps] += len(chunks)


def _local_group(group, run):
    return {lane: chunk for lane, chunk in group.items() if lane % run.size == run.rank}


def _global_totals(totals, counts, run):
    packed = torch.cat((totals, torch.as_tensor(counts, device=run.device).unsqueeze(0)))
    *values, counts = run.sum(packed).cpu().tolist()
    return values, [int(count) for count in counts]


def _evaluate(model, validation, batch_size, device, precision, stage, settings, run=None, *, forward=None):
    run = run or DistributedRun(device)
    schedule = StreamSchedule(validation.runs, validation.horizon, settings["batch_size"] * run.size,
                              settings["stream_chunks"], non_overlapping=settings["stream_non_overlapping"])
    return _evaluate_schedule(model, validation, schedule, batch_size, device, precision, settings, run,
                              teacher_forcing=stage <= TEACHER_FORCING_STAGES, forward=forward)


def _stage2_validation_schedule(validation, settings, run):
    # 按有效起点的全局序号抽样，样本独立于 epoch、训练随机状态及 rank 数。
    steps = STAGE2_VALIDATION_STEPS
    counts = [max(0, length - steps + 1) for _, _, length in validation.runs]
    offsets = np.cumsum([0, *counts], dtype=np.int64)
    total = int(offsets[-1])
    windows = []
    if total:
        rng = np.random.default_rng(settings["seed"])
        selected = np.sort(rng.choice(total, min(total, STAGE2_VALIDATION_WINDOWS), replace=False))
        for index, segment in zip(selected, np.searchsorted(offsets[1:], selected, side="right"), strict=True):
            episode, start, _ = validation.runs[segment]
            windows.append((episode, start + int(index - offsets[segment]), steps))
    return StreamSchedule(windows, steps, settings["batch_size"] * run.size)


def _evaluate_schedule(model, validation, schedule, batch_size, device, precision, settings, run, *,
                       teacher_forcing, forward=None):
    if not schedule.rounds:
        return None
    model.eval()
    totals = torch.zeros(2, schedule.horizon, device=device, dtype=torch.float64)
    counts = np.zeros(schedule.horizon, dtype=np.int64)
    active = {}
    with run.check_local():
        for group in schedule.groups(settings["seed"]):
            reports, active = stream_group(model, validation, _local_group(group, run), active, batch_size,
                                           device, precision, settings["tbptt_steps"],
                                           dynamic_voxel_alpha=settings["dynamic_voxel_alpha"],
                                           teacher_forcing=teacher_forcing, forward=forward)
            _accumulate(reports, totals, counts)
    values, counts = _global_totals(totals, counts, run)
    if not np.isfinite(values).all():
        raise FloatingPointError("3DWS 验证损失出现非有限值")
    return _report(values, counts)


def _evaluate_long(model, validation, batch_size, device, precision, settings, run=None, *, forward=None):
    model.eval()
    # 每个留出回合最多取一个连续段，优先选能覆盖更多报告步数的回合。
    runs = {}
    for episode, start, length in sorted(validation.runs, key=lambda run: -run[2]):
        if length < LONG_VALIDATION_STEPS[0] or len(runs) == LONG_VALIDATION_EPISODES:
            break
        runs.setdefault(episode, (episode, start, min(length, LONG_VALIDATION_STEPS[-1])))
    run = run or DistributedRun(device)
    schedule = StreamSchedule(runs.values(), validation.horizon, batch_size * run.size)
    totals = torch.zeros(2, len(LONG_VALIDATION_STEPS), device=device, dtype=torch.float64)
    counts = [0] * len(LONG_VALIDATION_STEPS)
    active = {}
    with run.check_local():
        for group in schedule.groups(settings["seed"]):
            reports, active = stream_group(model, validation, _local_group(group, run), active, batch_size,
                                           device, precision, settings["tbptt_steps"],
                                           dynamic_voxel_alpha=settings["dynamic_voxel_alpha"],
                                           teacher_forcing=False, group_by_age=True, forward=forward)
            for chunks, losses in reports:
                age = chunks[0].age
                for index, step in enumerate(LONG_VALIDATION_STEPS):
                    if age < step <= age + losses.shape[1]:
                        totals[:, index] += losses[:, step - age - 1]
                        counts[index] += len(chunks)
    (prediction, baseline), counts = _global_totals(totals, counts, run)
    if not np.isfinite((prediction, baseline)).all():
        raise FloatingPointError("3DWS 长程验证损失出现非有限值")
    return {str(step): {"count": count, "loss": value / count if count else None,
                        "copy_last": reference / count if count else None}
            for step, count, value, reference in zip(LONG_VALIDATION_STEPS, counts, prediction, baseline, strict=True)}


def _move_streams(active, device):
    return {lane: (tuple(value.to(device) for value in memory),
                   None if history is None else history.to(device),
                   None if baseline is None else baseline.to(device),
                   None if previous_target is None else previous_target.to(device))
            for lane, (memory, history, baseline, previous_target) in active.items()}


def _save(output, state, model, optimizer, scheduler, active, run, *, archive_epoch, best):
    ranks = run.gather({**rng_state(run.device), "streams": _move_streams(active, "cpu")})

    def publish():
        state.update(online_model=model.state_dict(), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), ranks=ranks)
        save_training_checkpoint(output, state, archive_epoch=archive_epoch, best=best)

    run.primary(publish)


def _resume_contract(settings, stage, horizon, path, manifest, splits, run):
    # 精度和噪声复用原阶段的轮数及有效批量。
    runtime = ("seed", "epochs", "batch_size", "accumulation_steps", "learning_rate", "weight_decay",
               "clip_grad", "precision", "fp32_epochs", "memory_fraction",
               "noise_max", "noise_ramp_fraction", "noise_ar_rho", "dynamic_voxel_alpha", "tbptt_steps",
               "stream_chunks", "stream_non_overlapping",
               "latent_cache_dtype", "activation_checkpointing", "warmup_fraction", "ema_decay",
               "stage_learning_rate_scales")
    # 只有生效的学习率下限和尾部 EMA 上限参与续训校验。
    if settings["min_lr_ratio"]:
        runtime += ("min_lr_ratio",)
    if settings["fp32_epochs"][stage - 1] and settings["fp32_ema_decay"] < settings["ema_decay"]:
        runtime += ("fp32_ema_decay",)
    contract = {"settings": {key: settings[key] for key in (*MODEL_SETTINGS, *runtime)}, "stage": stage, "horizon": horizon,
                "training_start_stride": TRAINING_START_STRIDE,
                "encoder": manifest["encoder"], "manifest": path.stem, "device": run.device.type, "world_size": run.size,
                "split": {name: [entry["shard"] for entry in episodes] for name, episodes in splits.items()}}
    if stage == 2:
        contract["best_metric"] = "validation_open_loop.loss"
    return contract


def _restore(checkpoint, resume, contract, model, optimizer, scheduler, run):
    epoch_totals = np.zeros((2, contract["horizon"])).tolist()
    progress = {"epoch": 0, "cursor": 0, "step": 0, "totals": epoch_totals, "history": [],
                "counts": [0] * contract["horizon"], "run": {}, "partial_validation": None}
    if checkpoint is None:
        return progress, {}, None
    state = _load(checkpoint)
    if state["version"] != VERSION:
        operation = "精确续训" if resume is not None else "阶段迁移"
        raise ValueError(f"{operation}需要 v{VERSION} 检查点: {checkpoint}")
    if resume is not None:
        if "online_model" not in state:
            raise ValueError(f"精确续训需要完整训练检查点，请使用 --resume latest 或 last.pt: {checkpoint}")
        if state.get("training_start_stride") != contract["training_start_stride"]:
            raise ValueError(f"续训检查点的训练流起点步长与当前调度不兼容: {checkpoint}")
        if any(state.get(key) != value for key, value in contract.items()):
            raise ValueError("续训要求同一阶段、步数、设备类型、模型、训练日程、选优规则、world size、缓存及划分")
        if len(state["optimizer"]["param_groups"]) != len(optimizer.param_groups):
            raise ValueError("续训检查点的优化器参数组与当前训练代码不兼容，请使用原训练代码续训或重新开始阶段")
        model.load_state_dict(state["online_model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        local = state["ranks"][run.rank]
        return state["progress"], _move_streams(local["streams"], run.device), state
    if (state["stage"] != contract["stage"] - 1
            or any(state["settings"][key] != contract["settings"][key] for key in MODEL_SETTINGS)
            or any(state[key] != contract[key] for key in ("encoder", "manifest", "split"))):
        raise ValueError("阶段迁移要求上一阶段的同架构检查点及相同缓存和划分")
    model.load_state_dict(state["model"])
    return progress, {}, None


def _gradient_groups(model):
    # 输出头的梯度先就绪，单独归约可覆盖后续主干反传。
    head = (*model.head.parameters(), *model.norm.parameters())
    head_parameters = set(head)
    backbone = tuple(p for p in reversed(tuple(model.parameters())) if p not in head_parameters)
    return head, backbone


def _train_epoch(model, forward, ema, optimizer, scheduler, training, schedule, settings, stage, progress, active, run):
    device = run.device
    effective = settings["batch_size"] * settings["accumulation_steps"]
    epoch = progress["epoch"]
    precision = epoch_precision(settings, stage, epoch, device)
    if (precision == "fp32" and training.packed is not None and training.packed.latent_dtype != "fp32"
            and training.packed.resident is not None):
        training.packed.release_resident()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    ema_cap = settings["fp32_ema_decay"] if in_fp32_tail(settings, stage, epoch) else 1.0
    microbatch = stage_microbatch(settings, precision, device)
    teacher_forcing = stage <= TEACHER_FORCING_STAGES
    planned_steps = schedule.rounds * settings["epochs"]
    model.train()
    with run.check_local():
        require_cuda_bf16(device, precision)
    progress["run"] = {"stage": stage, "horizon": training.horizon, "precision": precision, "batch_size": microbatch,
                       "accumulation_steps": effective // microbatch, "effective_batch_size": effective * run.size}
    groups = schedule.groups(settings["seed"] + epoch)
    for group in islice(groups, progress["cursor"], None):
        optimizer.zero_grad(set_to_none=True)
        augment = (partial(noisy_history, step=progress["step"], total=planned_steps, settings=settings)
                   if stage == 2 else None)
        full = (run.size > 1 and len(group) == effective * run.size
                and all(chunk.steps == training.horizon for chunk in group.values()))
        with forward.gradient_step():
            reports, active = stream_group(model, training, _local_group(group, run), active, microbatch,
                                           device, precision, settings["tbptt_steps"], teacher_forcing=teacher_forcing,
                                           dynamic_voxel_alpha=settings["dynamic_voxel_alpha"],
                                           training=True, augment=augment, forward=forward,
                                           group_targets=sum(chunk.steps for chunk in group.values()),
                                           last_backward=forward.last_backward if full else None)
        totals = torch.zeros(2, training.horizon, device=device, dtype=torch.float64)
        counts = np.zeros(training.horizon, dtype=np.int64)
        _accumulate(reports, totals, counts)
        totals, counts = _global_totals(totals, counts, run)
        if not np.isfinite(totals).all():
            raise FloatingPointError("3DWS 训练损失出现非有限值")
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings["clip_grad"], error_if_nonfinite=True)
        progress["run"]["learning_rate"] = optimizer.param_groups[0]["lr"]
        optimizer.step()
        ema.update(model, max_decay=ema_cap)
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        progress["totals"] = (np.asarray(progress["totals"]) + totals).tolist()
        progress["counts"] = [total + count for total, count in zip(progress["counts"], counts, strict=True)]
        progress["cursor"] += 1
        progress["step"] += 1
        yield microbatch, active, totals, counts


def train(settings, stage, resume=None, init_from=None):
    """每次训练一个阶段，跨阶段只继承模型，同阶段恢复优化器及游标。"""
    if (type(stage) is not int or not 1 <= stage <= STAGE_COUNT
            or (resume and init_from) or (stage == 1 and init_from)
            or (stage > 1 and not (resume or init_from))):
        raise ValueError("需要阶段 1–4。阶段 2–4 使用 --init-from 或 --resume")
    if not settings["manifest"].strip():
        raise ValueError("训练需要 --manifest")
    with distributed_run(settings["device"], select_device) as run:
        return _train(settings, stage, resume, init_from, run)


def _train(settings, stage, resume, init_from, run):
    path, manifest = load_manifest(settings["manifest"])
    encoder = manifest["encoder"]
    revision = PointCloudAutoencoder.encoding_revision
    if encoder.get("encoding_revision") != revision:
        raise ValueError(f"训练需要 encoding_revision: {revision} 的 latent manifest，"
                         f"请用当前编码器运行 prepare-3dws-world-model: {path}")
    splits = split_episode_groups(manifest["episodes"], settings["validation_fraction"], settings["seed"])
    output = project_path(settings["output"])
    device = run.device
    horizon = rollout_steps(settings)[stage - 1]
    contract = _resume_contract(settings, stage, horizon, path, manifest, splits, run)
    shape = (encoder["latent_channels"], *encoder["grid_size"])
    seed_torch(settings["seed"] + run.rank, device)
    model = _model(settings, encoder, activation_checkpointing=settings["activation_checkpointing"]).to(device)
    peak_rate = settings["learning_rate"] * settings["stage_learning_rate_scales"][stage - 1]
    optimizer = torch.optim.AdamW(adamw_param_groups(model, settings["weight_decay"]),
                                  lr=peak_rate)
    checkpoint = output / "last.pt" if resume == "latest" else None
    if checkpoint is None and (resume or init_from):
        checkpoint = project_path(resume or init_from)
    same_output = bool(resume and checkpoint == output / "last.pt")
    effective = settings["batch_size"] * settings["accumulation_steps"] * run.size
    limit = settings["max_steps"]
    cache_dtype = resolve_latent_cache_dtype(settings, device)
    cache_directory, cache_reused = run.primary(ensure_pack, path, manifest, dtype=cache_dtype)
    with (PackedLatents(cache_directory, path, manifest, dtype=cache_dtype) as packed,
          LatentWindows(path.parent, splits["train"], stage, shape, settings=settings, packed=packed) as training,
          LatentWindows(path.parent, splits["validation"], stage, shape, settings=settings, packed=packed) as validation,
          ExitStack() as lock):
        non_overlapping = settings["stream_non_overlapping"]
        schedule = StreamSchedule(training.runs, horizon, effective, settings["stream_chunks"],
                                  start_stride=TRAINING_START_STRIDE)
        validation_schedule = StreamSchedule(validation.runs, horizon, effective, settings["stream_chunks"],
                                             non_overlapping=non_overlapping)
        open_loop_schedule = _stage2_validation_schedule(validation, settings, run) if stage == 2 else None
        if not schedule.rounds:
            raise ValueError(f"阶段 {stage} 的训练划分没有完整的 {horizon} 步窗口")
        if same_output:
            run.primary(lock.enter_context, _lock_output(output))
        scheduler = warmup_cosine(optimizer, schedule.rounds * settings["epochs"], settings["warmup_fraction"],
                                  min_lr_ratio=settings["min_lr_ratio"])
        with run.check_local():
            progress, active, saved = _restore(checkpoint, resume, contract, model, optimizer, scheduler, run)
        forward = LocalBackward(model, run, parameter_groups=_gradient_groups(model))
        lock.callback(forward.close)
        ema = EMA(model, settings["ema_decay"], saved["model"] if saved is not None else None,
                  step=progress["step"])
        if saved is not None:
            restore_rng(saved["ranks"][run.rank], device)
            if same_output:
                progress.update(run.primary(recover_weights, output, saved))
            else:
                progress.pop("best_step", None)
                progress.pop("best_score", None)
            del saved
        residency = {**settings, "latent_ram_fraction": settings["latent_ram_fraction"] / run.local_size}
        lanes = max(len(schedule.lanes[run.rank::run.size]), len(validation_schedule.lanes[run.rank::run.size]), 1)
        intervals = None
        if run.size > 1:
            intervals = training.rank_intervals(schedule, run.rank, run.size)
            if cache_dtype == "fp32":
                eval_schedule = StreamSchedule(validation.runs, horizon, settings["batch_size"] * run.size,
                                               settings["stream_chunks"], non_overlapping=non_overlapping)
                intervals += validation.rank_intervals(eval_schedule, run.rank, run.size)
                if open_loop_schedule is not None:
                    intervals += validation.rank_intervals(open_loop_schedule, run.rank, run.size)
        with run.check_local():
            compile_enabled = resolve_compile(settings["compile"], device)
            flex_enabled = model.prepare_flex_attention(device) if compile_enabled else False
            if flex_enabled and ema.model is not model:
                ema.model.prepare_flex_attention(device)
            needs_packed_train = (cache_dtype == "fp32"
                                  or epoch_precision(settings, stage, progress["epoch"], device) != "fp32")
            if needs_packed_train:
                latent_io = place_latents(packed, model, optimizer, lambda: training[0], residency, stage, device,
                                          progress, lanes, intervals=intervals, compiled=compile_enabled)
            else:
                latent_io = {"residency": "mmap", "bytes": 0, "total_bytes": packed.nbytes,
                             "dtype": packed.latent_dtype, "sharded": intervals is not None, "fallback": []}
        latent_io.update(path=str(cache_directory), reused=cache_reused,
                         fp32_source="packed" if cache_dtype == "fp32" else "shards")
        eval_forward = None
        if compile_enabled:
            if run.size > 1:
                model.compile_training_blocks(compile_callable)
            else:
                forward.bind({"forward_windows": compile_callable(model.forward_windows, dynamic=True),
                              "forward_step": compile_callable(model.forward_step, dynamic=True)})
            eval_methods = {"forward_windows": compile_callable(ema.model.forward_windows, dynamic=True),
                            "forward_step": compile_callable(ema.model.forward_step, dynamic=True)}

            def eval_forward(method, *args, **kwargs):
                return eval_methods[method](*args, **kwargs)
        if not same_output:
            run.primary(output.mkdir, parents=True)
            run.primary(lock.enter_context, _lock_output(output))
        validate_every = settings["validate_every"]
        start_step = progress["step"]
        while progress["epoch"] < settings["epochs"] and (not limit or progress["step"] < limit):
            for microbatch, active, step_totals, step_counts in _train_epoch(
                    model, forward, ema, optimizer, scheduler, training, schedule, settings, stage, progress, active, run):
                finished = progress["cursor"] == schedule.rounds
                stopped = bool(limit and progress["step"] >= limit)
                periodic_val = bool(not finished and validate_every and progress["step"] % validate_every == 0)
                if finished or stopped or periodic_val:
                    validation_batch = min(microbatch, settings["batch_size"])
                    report = _evaluate(ema.model, validation, validation_batch, device, "fp32", stage, settings, run,
                                       forward=eval_forward)
                    totals, counts = (progress["totals"], progress["counts"]) if finished else (step_totals, step_counts)
                    row = {"epoch": progress["epoch"] + 1, "step": progress["step"], **progress["run"],
                           "validation": report, "train": _report(totals, counts)}
                    selection = report
                    if open_loop_schedule is not None:
                        selection = None
                        if finished or stopped:
                            selection = _evaluate_schedule(ema.model, validation, open_loop_schedule, validation_batch,
                                                           device, "fp32", settings, run, teacher_forcing=False,
                                                           forward=eval_forward)
                            row["validation_open_loop"] = selection
                    if finished and stage > TEACHER_FORCING_STAGES:
                        row["long_validation"] = _evaluate_long(ema.model, validation, validation_batch, device,
                                                                "fp32", settings, run, forward=eval_forward)
                    model.train()
                    archive_epoch = None
                    if finished:
                        epoch = row["epoch"]
                        progress.update(epoch=epoch, cursor=0, totals=np.zeros((2, training.horizon)).tolist(),
                                        counts=[0] * training.horizon, partial_validation=None)
                        active = {}
                        if stopped or epoch == settings["epochs"] or epoch % settings["checkpoint_every_epochs"] == 0:
                            archive_epoch = epoch
                    else:
                        row["partial"] = True
                        progress["partial_validation"] = report
                    progress["history"].append(row)
                    best = update_best(progress, selection["loss"] if selection is not None else None)
                    if best or stopped or archive_epoch is not None:
                        state = {**contract, "kind": KIND, "version": VERSION, "model": ema.model.state_dict(),
                                 "progress": progress}
                        if stopped or archive_epoch is not None:
                            _save(output, state, model, optimizer, scheduler, active, run,
                                  archive_epoch=archive_epoch, best=best)
                        else:
                            run.primary(save_best, output, state)
                    run.primary(write_metrics, output, progress["history"])
                if finished or stopped:
                    break
        if progress["step"] == start_step:
            if not run.primary((output / "last.pt").is_file):
                state = {**contract, "kind": KIND, "version": VERSION, "model": ema.model.state_dict(),
                         "progress": progress}
                _save(output, state, model, optimizer, scheduler, active, run, archive_epoch=None, best=False)
            history = progress["history"]
            if history and history[-1]["step"] == progress["step"]:
                run.primary(write_metrics, output, history)
    history = progress["history"]
    row = history[-1] if history and history[-1]["step"] == progress["step"] else {}
    return {"checkpoint": str(output / "last.pt"), "stage": stage, "horizon": horizon, "step": progress["step"],
            "best_checkpoint": str(output / "best.pt") if (output / "best.pt").is_file() else None,
            "epoch": progress["epoch"], "device": str(device), "world_size": run.size, "train_windows": schedule.windows,
            "validation_windows": validation_schedule.windows, "train": row.get("train"),
            "validation": row.get("validation", progress["partial_validation"]),
            "validation_open_loop": row.get("validation_open_loop"),
            "long_validation": row.get("long_validation"), "latent_io": latent_io,
            "compiled": compile_enabled, "flex_attention": flex_enabled}
