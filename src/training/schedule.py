"""按优化器步创建共享的预热与余弦退火调度。

模块: src/training/schedule.py
依赖: torch
读取配置: —（调用方提供计划步数与预热比例）
对外接口: warmup_cosine
"""

from math import cos, pi

from torch.optim.lr_scheduler import LambdaLR


def warmup_cosine(optimizer, total_steps, warmup_fraction):
    """复用 MeanFlow 的学习率曲线，训练步数上限不参与计算。"""
    warmup = int(total_steps * warmup_fraction)

    def multiplier(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, max(0.0, (step - warmup) / max(1, total_steps - warmup)))
        return 0.5 * (1 + cos(pi * progress))

    return LambdaLR(optimizer, multiplier)
