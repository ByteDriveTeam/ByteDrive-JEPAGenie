"""校验 3DWS 点云自编码器配置的有限值、网格和训练参数。"""

import math
import re

from .training import validate_training


LOSS_WEIGHT_KEYS = frozenset(
    {"occupancy", "coordinates", "color", "uniformity", "continuity", "background", "consistency"}
)


def _finite_number(value, path):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{path}: 必须为有限数值")
    return value


def validate_encoder_decoder(settings):
    prefix = "world3d_encoder_decoder"
    validate_training(settings, prefix)
    grid = settings["grid_size"]
    if not isinstance(grid, list) or len(grid) != 3 or any(type(n) is not int or n < 8 or n % 8 for n in grid):
        raise ValueError(f"{prefix}.grid_size: 三个轴须为 8 的正整数倍")
    for key in ("latent_channels", "position_bands", "gaussians_per_voxel", "epochs", "batch_size",
                "accumulation_steps", "checkpoint_every",
                "color_top_k", "color_chunk", "seed", "max_steps", "num_workers", "prefetch_batches",
                "open_files_per_worker", "frame_stride", "shuffle_block_frames", "shuffle_buffer_blocks",
                "grad_norm_log_every"):
        minimum = 0 if key in ("seed", "max_steps", "num_workers", "grad_norm_log_every") else (
            2 if key == "gaussians_per_voxel" else 1
        )
        if type(settings[key]) is not int or settings[key] < minimum:
            raise ValueError(f"{prefix}.{key}: 必须为不小于 {minimum} 的整数")
    if settings["shuffle_mode"] not in ("episode_blocks", "global"):
        raise ValueError(f"{prefix}.shuffle_mode: 需要 episode_blocks 或 global")
    for key in ("validation_fraction", "mask_fraction", "background_opacity", "noise_std", "minimum_mass",
                "occupancy_focal_gamma", "occupancy_dice_weight",
                "learning_rate", "weight_decay", "clip_grad"):
        value = _finite_number(settings[key], f"{prefix}.{key}")
        if value < 0:
            raise ValueError(f"{prefix}.{key}: 必须为有限非负数")
    if not 0 <= settings["validation_fraction"] < 1 or not 0 <= settings["mask_fraction"] < 1:
        raise ValueError(f"{prefix}: 验证比例和遮蔽比例必须小于 1")
    if settings["background_opacity"] >= 1 or min(settings["learning_rate"], settings["clip_grad"]) <= 0:
        raise ValueError(f"{prefix}: 背景不透明度须小于 1，学习率和梯度裁剪须为正")
    for key in ("data", "output", "device"):
        if not isinstance(settings[key], str) or not settings[key]:
            raise ValueError(f"{prefix}.{key}: 必须为非空字符串")
    if re.fullmatch(r"auto|cpu|cuda(?::\d+)?", settings["device"]) is None:
        raise ValueError(f"{prefix}.device: 需要 auto、cpu 或 cuda")
    loss_weights = settings["loss_weights"]
    if not isinstance(loss_weights, dict) or set(loss_weights) != LOSS_WEIGHT_KEYS:
        raise ValueError(f"{prefix}.loss_weights: 必须完整包含 {sorted(LOSS_WEIGHT_KEYS)}")
    for key, value in loss_weights.items():
        if _finite_number(value, f"{prefix}.loss_weights.{key}") < 0:
            raise ValueError(f"{prefix}.loss_weights.{key}: 必须为有限非负数")
    curriculum = settings["loss_curriculum"]
    if not isinstance(curriculum, dict) or set(curriculum) != {"ramp_fraction", "start_scales"}:
        raise ValueError(f"{prefix}.loss_curriculum: 必须包含 ramp_fraction 与 start_scales")
    ramp = _finite_number(curriculum["ramp_fraction"], f"{prefix}.loss_curriculum.ramp_fraction")
    if not 0 <= ramp <= 1:
        raise ValueError(f"{prefix}.loss_curriculum.ramp_fraction: 必须在 [0, 1] 内")
    scales = curriculum["start_scales"]
    if not isinstance(scales, dict) or not set(scales).issubset(LOSS_WEIGHT_KEYS):
        raise ValueError(f"{prefix}.loss_curriculum.start_scales: 键必须为 loss_weights 子集")
    for key, value in scales.items():
        if _finite_number(value, f"{prefix}.loss_curriculum.start_scales.{key}") < 0:
            raise ValueError(f"{prefix}.loss_curriculum.start_scales.{key}: 必须为有限非负数")
    fg = settings["foreground"]
    fg_keys = {"table_height_m", "height_margin_m", "foreground_weight", "dynamic_weight"}
    if not isinstance(fg, dict) or set(fg) != fg_keys:
        raise ValueError(f"{prefix}.foreground: 必须包含 {sorted(fg_keys)}")
    _finite_number(fg["table_height_m"], f"{prefix}.foreground.table_height_m")
    if _finite_number(fg["height_margin_m"], f"{prefix}.foreground.height_margin_m") < 0:
        raise ValueError(f"{prefix}.foreground.height_margin_m: 必须为有限非负数")
    for key in ("foreground_weight", "dynamic_weight"):
        if _finite_number(fg[key], f"{prefix}.foreground.{key}") < 1:
            raise ValueError(f"{prefix}.foreground.{key}: 必须不小于 1.0")
