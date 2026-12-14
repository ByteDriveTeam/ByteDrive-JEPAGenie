"""按优化器步创建共享的预热与余弦退火调度。

模块: src/training/schedule.py
依赖: torch
读取配置: —（调用方提供计划步数、预热比例及余弦下限）
对外接口: warmup_cosine
"""

from math import cos, pi

from torch.optim.lr_scheduler import LambdaLR


def warmup_cosine(optimizer, total_steps, warmup_fraction, *, min_lr_ratio=0.0):
    """按计划步数线性预热，再余弦衰减到各参数组峰值的指定比例。"""
    warmup = int(total_steps * warmup_fraction)

    def multiplier(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, max(0.0, (step - warmup) / max(1, total_steps - warmup)))
        cosine = 0.5 * (1 + cos(pi * progress))
        return min_lr_ratio + (1 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, multiplier)
