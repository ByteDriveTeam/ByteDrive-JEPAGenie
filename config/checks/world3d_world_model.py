"""定义并校验 3DWS 世界模型的时间窗口与训练设置。"""

import math
import re

from .training import validate_training


HISTORY_FRAMES = 8
ACTION_CONDITION_DIM = 7
TEACHER_FORCING_STAGES = 2
FIXED_ROLLOUT_STEPS = (8, 8, 8)
STAGE_COUNT = len(FIXED_ROLLOUT_STEPS) + 1


def rollout_steps(settings):
    final = settings["stage4_rollout_steps"]
    if type(final) is not int or final < 1:
        raise ValueError("world3d_world_model.stage4_rollout_steps: 必须为正整数")
    return (*FIXED_ROLLOUT_STEPS, final)


def validate_world_model(settings):
    prefix = "world3d_world_model"
    validate_training(settings, prefix)
    rollout_steps(settings)
    for key in ("min_lr_ratio", "fp32_ema_decay"):
        value = settings[key]
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"{prefix}.{key}: 需要 [0, 1] 内的有限数值")
    for key in ("dim", "heads", "film_hidden", "no_rope_heads", "layers", "encoding_batch_size", "batch_size",
                "accumulation_steps", "max_steps", "seed", "tbptt_steps", "stream_chunks"):
        minimum = 0 if key in ("no_rope_heads", "max_steps", "seed") else 1
        if type(settings[key]) is not int or settings[key] < minimum:
            raise ValueError(f"{prefix}.{key}: 必须为不小于 {minimum} 的整数")
    if settings["dim"] % settings["heads"] or settings["dim"] // settings["heads"] < 8:
        raise ValueError(f"{prefix}.dim: 必须能被 heads 整除，且每头至少 8 维")
    if settings["no_rope_heads"] >= settings["heads"]:
        raise ValueError(f"{prefix}.no_rope_heads: 必须小于 heads")
    multiplier = settings["ffn_mult"]
    if (type(multiplier) not in (int, float) or not math.isfinite(multiplier)
            or not math.isfinite(settings["dim"] * multiplier) or settings["dim"] * multiplier < 1):
        raise ValueError(f"{prefix}.ffn_mult: 必须为有限正数，且 dim * ffn_mult 至少为 1")
    if type(settings["activation_checkpointing"]) is not bool:
        raise ValueError(f"{prefix}.activation_checkpointing: 必须为布尔值")
    for key in ("learning_rate", "weight_decay", "clip_grad",
                "validation_fraction", "noise_max", "noise_ramp_fraction", "noise_ar_rho",
                "memory_fraction", "latent_ram_fraction", "dynamic_voxel_alpha"):
        value = settings[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{prefix}.{key}: 必须为有限非负数")
    if min(settings["learning_rate"], settings["clip_grad"]) <= 0:
        raise ValueError(f"{prefix}: 学习率和梯度裁剪必须为正")
    if settings["validation_fraction"] >= 1:
        raise ValueError(f"{prefix}: 验证比例须小于 1")
    bases = settings["rope_base"]
    if (not isinstance(bases, list) or len(bases) != 4
            or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 1 for x in bases)):
        raise ValueError(f"{prefix}.rope_base: 需要四个大于 1 的有限数，分别对应 T、X、Y、Z")
    if settings["noise_max"] > 0.25 or not 0 < settings["noise_ramp_fraction"] < 1:
        raise ValueError(f"{prefix}: 噪声上限须在 [0,0.25]，升幅比例须在 (0,1)")
    noise_ramp_steps = settings.get("noise_ramp_steps")
    if noise_ramp_steps is not None and (type(noise_ramp_steps) is not int or noise_ramp_steps < 0):
        raise ValueError(f"{prefix}.noise_ramp_steps: 必须为 null 或非负整数")
    if settings["noise_ar_rho"] >= 1:
        raise ValueError(f"{prefix}.noise_ar_rho: 须在 [0, 1) 内")
    if not 0 < settings["memory_fraction"] < 1:
        raise ValueError(f"{prefix}.memory_fraction: 显存预算比例须在 (0,1)")
    if not 0 < settings["latent_ram_fraction"] < 1 or settings["latent_residency"] not in ("auto", "host", "mmap"):
        raise ValueError(f"{prefix}: latent_ram_fraction 须在 (0,1)，latent_residency 需要 auto、host 或 mmap")
    if settings["latent_cache_dtype"] not in ("auto", "fp32", "bf16", "fp16"):
        raise ValueError(f"{prefix}.latent_cache_dtype: 需要 auto、fp32、bf16 或 fp16")
    if settings.get("encoding_precision", "fp32") not in ("fp32", "bf16"):
        raise ValueError(f"{prefix}.encoding_precision: 需要 fp32 或 bf16")
    if type(settings["stream_non_overlapping"]) is not bool:
        raise ValueError(f"{prefix}.stream_non_overlapping: 必须为布尔值")
    tails = settings["fp32_epochs"]
    if (not isinstance(tails, list) or len(tails) != STAGE_COUNT
            or any(type(tail) is not int or tail < 0 for tail in tails)):
        raise ValueError(f"{prefix}.fp32_epochs: 需要四个非负整数")
    tail_steps = settings.get("fp32_steps")
    if tail_steps is not None and (
        not isinstance(tail_steps, list) or len(tail_steps) != STAGE_COUNT
        or any(type(tail) is not int or tail < 0 for tail in tail_steps)
    ):
        raise ValueError(f"{prefix}.fp32_steps: 需要 null 或四个非负整数")
    for key in ("data", "cache", "output", "device", "manifest", "encoder_checkpoint"):
        if not isinstance(settings[key], str) or (key not in ("manifest", "encoder_checkpoint")
                                                  and not settings[key].strip()):
            raise ValueError(f"{prefix}.{key}: 路径和设备须为字符串")
    if re.fullmatch(r"auto|cpu|cuda(?::\d+)?", settings["device"]) is None:
        raise ValueError(f"{prefix}.device: 需要 auto、cpu 或 cuda")
    scales = settings["stage_learning_rate_scales"]
    if (not isinstance(scales, list) or len(scales) != STAGE_COUNT
            or any(type(x) not in (int, float) or not math.isfinite(x)
                   or x <= 0 or not 0 < settings["learning_rate"] * x < math.inf for x in scales)):
        raise ValueError(f"{prefix}.stage_learning_rate_scales: 需要四个产生有限正学习率的倍率")
