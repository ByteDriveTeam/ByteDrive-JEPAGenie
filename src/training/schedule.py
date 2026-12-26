"""按优化器步创建共享的预热与余弦退火调度，并解析训练总步数预算。

模块: src/training/schedule.py
依赖: torch
读取配置: —（调用方提供计划步数、预热比例/步数及余弦下限）
对外接口: warmup_cosine, resolve_planned_steps, resolve_target_steps
"""

from math import cos, pi

from torch.optim.lr_scheduler import LambdaLR


def resolve_planned_steps(settings, steps_per_epoch):
    """返回计划总优化步数；total_steps 非空时优先于 epochs。"""
    total_steps = settings.get("total_steps")
    if total_steps is not None:
        return int(total_steps)
    return int(steps_per_epoch) * int(settings["epochs"])


def resolve_target_steps(planned_steps, max_steps=0):
    """结合运行期提前停止上限返回本次训练的目标优化步数。"""
    return min(planned_steps, max_steps) if max_steps else planned_steps


def warmup_cosine(optimizer, total_steps, warmup_fraction, *, min_lr_ratio=0.0, warmup_steps=None):
    """按计划步数线性预热，再余弦衰减到各参数组峰值的指定比例。"""
    warmup = int(total_steps * warmup_fraction) if warmup_steps is None else int(warmup_steps)

    def multiplier(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, max(0.0, (step - warmup) / max(1, total_steps - warmup)))
        cosine = 0.5 * (1 + cos(pi * progress))
        return min_lr_ratio + (1 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, multiplier)
