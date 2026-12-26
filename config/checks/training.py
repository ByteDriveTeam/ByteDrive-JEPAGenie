"""校验 3DWS 共用的训练预算、预热、EMA、训练精度及检查点和验证间隔。"""

import math


def validate_training(settings, prefix):
    epochs = settings.get("epochs")
    if epochs is not None and (type(epochs) is not int or epochs < 1):
        raise ValueError(f"{prefix}.epochs: 必须为 null 或正整数")
    total_steps = settings.get("total_steps")
    if total_steps is not None and (type(total_steps) is not int or total_steps < 1):
        raise ValueError(f"{prefix}.total_steps: 必须为 null 或正整数")
    if epochs is None and total_steps is None:
        raise ValueError(f"{prefix}: epochs 和 total_steps 不能同时为 null")
    for key in ("warmup_fraction", "ema_decay"):
        value = settings[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value < 1:
            raise ValueError(f"{prefix}.{key}: 需要 [0, 1) 内的有限数值")
    warmup_steps = settings.get("warmup_steps")
    if warmup_steps is not None and (type(warmup_steps) is not int or warmup_steps < 0):
        raise ValueError(f"{prefix}.warmup_steps: 必须为 null 或非负整数")
    if total_steps is not None and warmup_steps is not None and warmup_steps >= total_steps:
        raise ValueError(f"{prefix}.warmup_steps: 必须小于 total_steps")
    if settings["precision"] not in ("bf16", "fp32"):
        raise ValueError(f"{prefix}.precision: 需要 bf16 或 fp32")
    compile_mode = settings["compile"]
    if type(compile_mode) is not bool and compile_mode != "auto":
        raise ValueError(f"{prefix}.compile: 需要 auto、true 或 false")
    checkpoint_every = settings["checkpoint_every_epochs"]
    if type(checkpoint_every) is not int or checkpoint_every < 0:
        raise ValueError(f"{prefix}.checkpoint_every_epochs: 必须为不小于 0 的整数")
    checkpoint_every_steps = settings.get("checkpoint_every_steps", 0)
    if type(checkpoint_every_steps) is not int or checkpoint_every_steps < 0:
        raise ValueError(f"{prefix}.checkpoint_every_steps: 必须为不小于 0 的整数")
    validate_every = settings["validate_every"]
    if type(validate_every) is not int or validate_every < 0:
        raise ValueError(f"{prefix}.validate_every: 必须为不小于 0 的整数")
