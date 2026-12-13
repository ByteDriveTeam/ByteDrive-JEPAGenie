"""校验 3DWS 共用的预热比例、EMA 衰减和训练精度。"""

import math


def validate_training(settings, prefix):
    for key in ("warmup_fraction", "ema_decay"):
        value = settings[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value < 1:
            raise ValueError(f"{prefix}.{key}: 需要 [0, 1) 内的有限数值")
    if settings["precision"] not in ("bf16", "fp32"):
        raise ValueError(f"{prefix}.precision: 需要 bf16 或 fp32")
