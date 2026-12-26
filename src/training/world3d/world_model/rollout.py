"""实现教师强制与自回归、帧差加权损失、分段反传及显存探测。

模块: src/training/world3d/world_model/rollout.py
依赖: torch, config, src.model.world3d.encoder_decoder, src.training.precision
读取配置: world3d_world_model（经参数传入）
对外接口: noisy_history, rollout, in_fp32_tail, epoch_precision, fp32_tail_steps, in_fp32_tail_step,
         step_precision, stage_microbatch, can_cache_cuda
"""

from contextlib import contextmanager, nullcontext
from functools import partial
from math import ceil, sqrt

import torch

from config.checks.world3d_world_model import HISTORY_FRAMES, TEACHER_FORCING_STAGES
from src.model.world3d.encoder_decoder import normalize_latent
from src.training.precision import fp32_math


COMPILE_MEMORY_FRACTION = 0.05
COMPILE_RESERVE_MAX_BYTES = 1024**3


def noisy_history(history, step, total, settings):
    """逐帧独立采样 Diffusion Forcing 噪声强度，叠加 AR(1) 帧间漂移并重做流形 RMS 归一化。"""
    maximum = settings["noise_max"]
    if maximum == 0:
        return history
    ramp_steps = settings.get("noise_ramp_steps")
    if ramp_steps is None:
        if step == 0:
            return history
        ramp = max(2, ceil(total * settings["noise_ramp_fraction"]))
        ceiling = maximum * step / (ramp - 1) if step < ramp else maximum
    elif ramp_steps == 0:
        ceiling = maximum
    elif step == 0:
        return history
    elif ramp_steps == 1:
        ceiling = maximum
    else:
        ceiling = maximum * step / (ramp_steps - 1) if step < ramp_steps else maximum
    batch, frames = history.shape[:2]
    sigma = torch.rand((batch, frames, 1, 1, 1, 1), device=history.device, dtype=torch.float32) * ceiling
    noise = torch.randn(history.shape, device=history.device, dtype=torch.float32)
    rho = float(settings["noise_ar_rho"])
    if rho > 0.0 and frames > 1:
        innovation = sqrt(1.0 - rho * rho)
        correlated = [noise[:, 0]]
        for index in range(1, frames):
            correlated.append(rho * correlated[-1] + innovation * noise[:, index])
        noise = torch.stack(correlated, dim=1)
    base = history.float()
    voxel_rms = torch.linalg.vector_norm(base.detach(), dim=2, keepdim=True) / sqrt(history.shape[2])
    noisy = base + noise * (sigma * voxel_rms)
    return normalize_latent(noisy.movedim(2, -1)).movedim(-1, 2).to(history.dtype)


@torch.no_grad()
def _dynamic_weights(previous_target, target, alpha):
    change = (target.float() - previous_target.float()).square().mean(dim=1).sqrt()
    # 同比例缩放权重，防止很大的系数溢出 FP32。
    scale = max(1.0, alpha)
    return change * (alpha / scale) + max(1.0 / scale, torch.finfo(change.dtype).tiny)


def _distance(prediction, target, weights):
    error = (prediction.float() - target.float()).square()
    if weights is None:
        return error.flatten(1).mean(dim=1) * 0.5
    voxel_error = error.mean(dim=1)
    spatial_axes = (1, 2, 3)
    return (voxel_error * weights).sum(dim=spatial_axes) / weights.sum(dim=spatial_axes) * 0.5


def rollout(model, history, targets, actions, precision, group_targets=None, *, tbptt_steps, dynamic_voxel_alpha,
            teacher_forcing=False, augment=None, memory=None, baseline=None, previous_target=None, forward=None,
            last_backward=None):
    """按块预测并返回逐步加权损失和、末步高级状态及历史。"""
    if actions.shape[:2] != targets.shape[:2] or not targets.shape[1]:
        raise ValueError("动作序列的批大小和步数须与预测目标一致")
    if group_targets is None:
        grad = torch.no_grad()
    else:
        grad = nullcontext()
    device = history.device
    horizon = targets.shape[1]
    last_observation = history[:, -1].detach() if baseline is None else baseline
    if previous_target is None:
        previous_target = history[:, -1].detach()
    frames = torch.cat((history, targets), dim=1) if teacher_forcing else None
    method = "forward_windows" if teacher_forcing else "forward_step"
    predict = getattr(model, method) if forward is None else partial(forward, method)
    prediction_totals, baseline_totals = [], []
    compute = fp32_math(device) if precision == "fp32" else nullcontext()
    with grad, compute:
        for start in range(0, horizon, tbptt_steps):
            stop = min(start + tbptt_steps, horizon)
            if teacher_forcing:
                windows = [frames[:, index:index + HISTORY_FRAMES] for index in range(start, stop)]
                inputs = torch.stack(windows if augment is None else [augment(window) for window in windows], dim=1)
                if precision == "bf16" and inputs.dtype == torch.float16:
                    inputs = inputs.to(torch.bfloat16)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
                    predictions, memory = predict(inputs, actions[:, start:stop], memory)
                predictions = predictions.unbind(1)
            else:
                predictions = []
                for index in range(start, stop):
                    if precision == "fp32" and history.dtype != torch.float32:
                        step_history = history.float()
                    elif precision == "bf16" and history.dtype == torch.float16:
                        step_history = history.to(torch.bfloat16)
                    else:
                        step_history = history
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
                        prediction, memory = predict(step_history, actions[:, index], memory)
                    predictions.append(prediction)
                    history = torch.cat((history[:, 1:], prediction.unsqueeze(1)), dim=1)
            losses = []
            for index, prediction in enumerate(predictions, start):
                target = targets[:, index]
                weights = (_dynamic_weights(previous_target, target, dynamic_voxel_alpha)
                           if dynamic_voxel_alpha else None)
                loss = _distance(prediction, target, weights).sum()
                losses.append(loss)
                prediction_totals.append(loss.detach())
                observed = previous_target if teacher_forcing else last_observation
                baseline_totals.append(_distance(observed, target, weights).sum())
                previous_target = target
            if group_targets is not None:
                with last_backward() if last_backward is not None and stop == horizon else nullcontext():
                    (sum(losses) / group_targets).backward()
                memory = tuple(state.detach() for state in memory)
                if not teacher_forcing:
                    history = history.detach()
    totals = torch.stack((torch.stack(prediction_totals), torch.stack(baseline_totals)))
    return totals, memory, history


def in_fp32_tail(settings, stage, epoch):
    """判断当前轮是否落在所选阶段配置的 FP32 退火区间。"""
    tail = settings["fp32_epochs"][stage - 1]
    return epoch >= settings["epochs"] - tail


def epoch_precision(settings, stage, epoch, device):
    """在所选手动阶段的末尾切换 FP32。"""
    if device.type == "cpu" or in_fp32_tail(settings, stage, epoch):
        return "fp32"
    return settings["precision"]


def fp32_tail_steps(settings, stage, steps_per_epoch=None):
    """返回阶段末尾的 FP32 退火步数；fp32_steps 非空时优先于 fp32_epochs。"""
    if settings.get("fp32_steps") is not None:
        return settings["fp32_steps"][stage - 1]
    if steps_per_epoch is not None:
        return settings["fp32_epochs"][stage - 1] * steps_per_epoch
    return None


def in_fp32_tail_step(settings, stage, step, total_steps, *, steps_per_epoch=None):
    """判断当前优化步（0 起始）是否落在所选阶段的 FP32 退火区间。"""
    tail = fp32_tail_steps(settings, stage, steps_per_epoch)
    return bool(tail and step >= total_steps - tail)


def step_precision(settings, stage, step, total_steps, device, *, steps_per_epoch=None):
    """按优化步决定当前阶段训练精度。"""
    if device.type == "cpu" or in_fp32_tail_step(settings, stage, step, total_steps,
                                                 steps_per_epoch=steps_per_epoch):
        return "fp32"
    return settings["precision"]


def stage_microbatch(settings, precision, device):
    """CUDA 从 BF16 切入 FP32 尾部时改用常规微批一半（至少为 1 且整除单卡有效批量）。"""
    if device.type == "cuda" and precision == "fp32" and settings["precision"] != "fp32":
        batch_size = settings["batch_size"]
        effective = batch_size * settings["accumulation_steps"]
        target = max(1, batch_size // 2)
        return max(size for size in range(1, target + 1) if effective % size == 0)
    return settings["batch_size"]


@contextmanager
def _memory_probe(model, optimizer, sample, settings, stage, device, active_lanes, augment=None):
    cpu_rng = torch.get_rng_state()
    device_rng = torch.cuda.get_rng_state(device)
    parameters = list(model.parameters())
    reserve = sum(p.numel() * p.element_size() * (1 + 2 * (not optimizer.state.get(p))) for p in parameters)
    layers = sum(block.memory is not None for block in model.blocks)
    teacher_forcing = stage <= TEACHER_FORCING_STAGES
    # 其他流的状态在微批前向期间仍驻留，另计入预算。
    state_elements = layers * model.query.numel()
    if not teacher_forcing:
        state_elements += (HISTORY_FRAMES + 2) * sample[0][0].size
    reserve += active_lanes * state_elements * model.query.element_size()

    def probe(size, precision, budget):
        frames = actions = memory = totals = None
        try:
            torch.cuda.reset_peak_memory_stats(device)
            frames, actions = (torch.as_tensor(values, device=device).unsqueeze(0).repeat(
                size, *([1] * values.ndim)) for values in sample)
            memory = tuple(model.query.new_zeros((size, *model.query.shape)) for _ in range(layers))
            totals, _, _ = rollout(model, frames[:, :HISTORY_FRAMES], frames[:, HISTORY_FRAMES:],
                                   actions, precision, size * actions.shape[1], tbptt_steps=settings["tbptt_steps"],
                                   dynamic_voxel_alpha=settings["dynamic_voxel_alpha"],
                                   teacher_forcing=teacher_forcing, augment=augment, memory=memory)
            if not torch.isfinite(totals).all():
                raise FloatingPointError("3DWS 显存探测损失出现非有限值")
            torch.cuda.synchronize(device)
            return torch.cuda.max_memory_allocated(device) + reserve <= budget
        except torch.cuda.OutOfMemoryError:
            return False
        finally:
            frames = actions = memory = totals = None
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()

    try:
        yield probe
    finally:
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(device_rng, device)
        torch.cuda.reset_peak_memory_stats(device)


def can_cache_cuda(model, optimizer, sample, settings, stage, device, progress, lanes, cache_bytes, compiled=False,
                   *, cache_dtype="fp32", total_steps=None, steps_per_epoch=None):
    """校验剩余训练精度均能容纳缓存、编译余量和反传峰值。"""
    use_steps = (total_steps is not None or settings.get("total_steps") is not None
                 or settings.get("fp32_steps") is not None)
    planned = None
    if use_steps:
        planned = total_steps if total_steps is not None else settings.get("total_steps")
        if planned is None and steps_per_epoch is not None:
            planned = steps_per_epoch * settings["epochs"]
    if planned is not None:
        current_step = progress.get("step", 0)
        first_precision = step_precision(settings, stage, current_step, planned, device,
                                         steps_per_epoch=steps_per_epoch)
        last_precision = step_precision(settings, stage, max(current_step, planned - 1), planned, device,
                                        steps_per_epoch=steps_per_epoch)
    else:
        first_precision = epoch_precision(settings, stage, progress["epoch"], device)
        last_precision = epoch_precision(settings, stage, settings["epochs"] - 1, device)
    if cache_dtype != "fp32" and first_precision == "fp32":
        return False
    try:
        free, _ = torch.cuda.mem_get_info(device)
    except RuntimeError:
        return False
    available = free + torch.cuda.memory_reserved(device)
    compile_reserve = min(COMPILE_RESERVE_MAX_BYTES, available * COMPILE_MEMORY_FRACTION) if compiled else 0
    budget = available * settings["memory_fraction"] - cache_bytes - compile_reserve
    if cache_bytes > free or budget <= torch.cuda.memory_allocated(device):
        return False
    precisions = (first_precision,) if cache_dtype != "fp32" else dict.fromkeys((first_precision, last_precision))
    if "bf16" in precisions and not torch.cuda.is_bf16_supported():
        return False
    augment = partial(noisy_history, step=2, total=2, settings=settings) if stage == 2 else None
    # 验证运行时，训练流状态仍可驻留。
    with _memory_probe(model, optimizer, sample(), settings, stage, device, 2 * lanes, augment) as probe:
        return all(probe(min(lanes, stage_microbatch(settings, precision, device)), precision, budget)
                   for precision in precisions)
