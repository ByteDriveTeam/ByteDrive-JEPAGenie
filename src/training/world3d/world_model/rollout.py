"""实现教师强制与自回归、两步截断反传及 FP32 显存探测。

模块: src/training/world3d/world_model/rollout.py
依赖: torch, config, src.model.world3d.encoder_decoder, src.training.precision
读取配置: world3d_world_model（经参数传入）
对外接口: noisy_history, rollout, epoch_precision, calibrate_batch
"""

from contextlib import nullcontext
from math import ceil, sqrt

import torch

from config.checks.world3d_world_model import HISTORY_FRAMES, TEACHER_FORCING_STAGES
from src.model.world3d.encoder_decoder import unit_vectors
from src.training.precision import fp32_math, select_batch


def noisy_history(history, step, total, settings):
    """首段共享线性幅度，其后每个窗口独立均匀采样。"""
    ramp = max(2, ceil(total * settings["noise_ramp_fraction"]))
    maximum = settings["noise_max"]
    if step == 0 or maximum == 0:
        return history
    if step < ramp:
        sigma = maximum * step / (ramp - 1)
    else:
        sigma = torch.rand((len(history), 1, 1, 1, 1, 1), device=history.device) * maximum
    noise = torch.randn_like(history) * (sigma / sqrt(history.shape[2]))
    return unit_vectors((history + noise).movedim(2, -1)).movedim(-1, 2)


def _distance(prediction, target):
    return 1 - (prediction * target).sum(dim=1).flatten(1).mean(dim=1)


def rollout(model, history, targets, actions, precision, group_samples=None, *, teacher_forcing=False, augment=None):
    """逐步使用当前动作，每两步释放计算图，返回预测和持久性基线的逐步损失和。"""
    if actions.shape[:2] != targets.shape[:2] or not targets.shape[1]:
        raise ValueError("动作序列的批大小和步数须与预测目标一致")
    if group_samples is None:
        grad = torch.no_grad()
    else:
        grad = nullcontext()
    device = history.device
    horizon = targets.shape[1]
    last_observation = history[:, -1].detach()
    frames = torch.cat((history, targets), dim=1) if teacher_forcing else None
    memory = None
    prediction_totals, baseline_totals = [], []
    compute = fp32_math(device) if precision == "fp32" else nullcontext()
    with grad, compute:
        for start in range(0, horizon, 2):
            stop = min(start + 2, horizon)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
                if teacher_forcing:
                    windows = [frames[:, index:index + HISTORY_FRAMES] for index in range(start, stop)]
                    inputs = torch.stack(windows if augment is None else [augment(window) for window in windows], dim=1)
                    predictions, memory = model.forward_windows(inputs, actions[:, start:stop], memory)
                    predictions = predictions.unbind(1)
                else:
                    predictions = []
                    for index in range(start, stop):
                        prediction, memory = model.forward_step(history, actions[:, index], memory)
                        predictions.append(prediction)
                        history = torch.cat((history[:, 1:], prediction.unsqueeze(1)), dim=1)
            losses = []
            for index, prediction in enumerate(predictions, start):
                target = targets[:, index]
                loss = _distance(prediction, target).sum()
                losses.append(loss)
                prediction_totals.append(loss.detach())
                observed = frames[:, index + HISTORY_FRAMES - 1] if teacher_forcing else last_observation
                baseline_totals.append(_distance(observed, target).sum())
            if group_samples is not None:
                (sum(losses) / (horizon * group_samples)).backward()
                memory = tuple(state.detach() for state in memory)
                if not teacher_forcing:
                    history = history.detach()
    return torch.stack((torch.stack(prediction_totals), torch.stack(baseline_totals)))


def epoch_precision(settings, stage, epoch, device):
    """在所选手动阶段的末尾切换 FP32。"""
    tail = settings["fp32_epochs"][stage - 1]
    if device.type == "cpu" or epoch >= settings["epochs"] - tail:
        return "fp32"
    return settings["precision"]


def calibrate_batch(model, optimizer, sample, settings, stage, device, maximum, augment=None):
    """用当前阶段的两步反传链探测 FP32 显存，恢复 RNG 并释放梯度。"""
    effective = settings["batch_size"] * settings["accumulation_steps"]
    cpu_rng = torch.get_rng_state()
    device_rng = torch.cuda.get_rng_state(device)
    free, _ = torch.cuda.mem_get_info(device)
    budget = (free + torch.cuda.memory_reserved(device)) * settings["memory_fraction"]
    parameters = list(model.parameters())
    reserve = sum(p.numel() * p.element_size() * (1 + 2 * (not optimizer.state.get(p))) for p in parameters)

    def fits(size):
        try:
            torch.cuda.reset_peak_memory_stats(device)
            frames, actions = (torch.as_tensor(values, device=device).unsqueeze(0).repeat(
                size, *([1] * values.ndim)) for values in sample)
            totals = rollout(model, frames[:, :HISTORY_FRAMES], frames[:, HISTORY_FRAMES:],
                             actions, "fp32", size, teacher_forcing=stage <= TEACHER_FORCING_STAGES,
                             augment=augment)
            if not torch.isfinite(totals).all():
                raise FloatingPointError("3DWS 显存探测损失出现非有限值")
            torch.cuda.synchronize(device)
            return torch.cuda.max_memory_allocated(device) + reserve <= budget
        except torch.cuda.OutOfMemoryError:
            return False

    def probe(size):
        try:
            return fits(size)
        finally:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()

    try:
        return select_batch(effective, min(effective, maximum), probe)
    finally:
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(device_rng, device)
        torch.cuda.reset_peak_memory_stats(device)
