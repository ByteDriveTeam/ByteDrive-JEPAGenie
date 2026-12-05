"""共享显存批量选择和 CUDA FP32 算术作用域。

模块: src/training/precision.py
依赖: torch
读取配置: —
对外接口: select_batch, fp32_math
"""

from contextlib import contextmanager

import torch


@contextmanager
def fp32_math(device):
    """在 CUDA FP32 前向和反向内关闭 TF32。"""
    if device.type != "cuda":
        yield
        return
    matmul = torch.backends.cuda.matmul.allow_tf32
    convolution = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.backends.cudnn.allow_tf32 = convolution


def select_batch(effective, maximum, fits):
    """搜索有效批量的约数，使 BS 与累计步数的乘积精确保持。"""
    candidates = [n for n in range(1, maximum + 1) if effective % n == 0]
    low, high, selected = 0, len(candidates) - 1, None
    while low <= high:
        middle = (low + high) // 2
        candidate = candidates[middle]
        if fits(candidate):
            selected, low = candidate, middle + 1
        else:
            high = middle - 1
    if selected is None:
        raise RuntimeError("FP32 training cannot fit batch_size=1 within the CUDA memory budget; "
                           "reduce the model/window or increase the CUDA memory budget")
    return selected
