"""校验 3DWS 共用的预热比例、EMA、训练精度及检查点和验证间隔。"""

import math


def validate_training(settings, prefix):
    for key in ("warmup_fraction", "ema_decay"):
        value = settings[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value < 1:
            raise ValueError(f"{prefix}.{key}: 需要 [0, 1) 内的有限数值")
    if settings["precision"] not in ("bf16", "fp32"):
        raise ValueError(f"{prefix}.precision: 需要 bf16 或 fp32")
    compile_mode = settings["compile"]
    if type(compile_mode) is not bool and compile_mode != "auto":
        raise ValueError(f"{prefix}.compile: 需要 auto、true 或 false")
    checkpoint_every = settings["checkpoint_every_epochs"]
    if type(checkpoint_every) is not int or checkpoint_every < 1:
        raise ValueError(f"{prefix}.checkpoint_every_epochs: 必须为正整数")
    validate_every = settings["validate_every"]
    if type(validate_every) is not int or validate_every < 0:
        raise ValueError(f"{prefix}.validate_every: 必须为不小于 0 的整数")
