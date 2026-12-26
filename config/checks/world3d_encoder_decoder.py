"""校验 3DWS 点云自编码器配置的有限值、网格、3DGS 渲染与训练参数。"""

import math
import re

from .training import validate_training


LOSS_WEIGHT_KEYS = frozenset({"rgb", "depth", "coverage", "seg", "occupancy", "opacity_bounds", "consistency"})


def _finite_number(value, path):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{path}: 必须为有限数值")
    return value


def validate_encoder_decoder(settings):
    prefix = "world3d_encoder_decoder"
    validate_training(settings, prefix)
    if not 0 <= _finite_number(settings["min_lr_ratio"], f"{prefix}.min_lr_ratio") <= 1:
        raise ValueError(f"{prefix}.min_lr_ratio: 需要 [0, 1] 内的有限数值")
    grid = settings["grid_size"]
    if not isinstance(grid, list) or len(grid) != 3 or any(type(n) is not int or n < 8 or n % 8 for n in grid):
        raise ValueError(f"{prefix}.grid_size: 三个轴须为 8 的正整数倍")
    for key in ("latent_channels", "position_bands", "gaussians_per_voxel", "sh_degree", "semantic_classes",
                "batch_size", "accumulation_steps", "cameras_per_step",
                "seed", "max_steps", "num_workers", "prefetch_batches", "open_files_per_worker",
                "frame_stride", "shuffle_block_frames", "shuffle_buffer_blocks", "grad_norm_log_every"):
        minimum = 0 if key in ("sh_degree", "cameras_per_step", "seed", "max_steps", "num_workers",
                               "grad_norm_log_every") else (2 if key == "gaussians_per_voxel" else 1)
        if type(settings[key]) is not int or settings[key] < minimum:
            raise ValueError(f"{prefix}.{key}: 必须为不小于 {minimum} 的整数")
    validation_workers = settings.get("validation_num_workers")
    if validation_workers is not None and (type(validation_workers) is not int or validation_workers < 0):
        raise ValueError(f"{prefix}.validation_num_workers: 必须为 null 或非负整数")
    if settings["sh_degree"] > 3:
        raise ValueError(f"{prefix}.sh_degree: 必须在 0..3 之间")
    if settings["shuffle_mode"] not in ("episode_blocks", "global"):
        raise ValueError(f"{prefix}.shuffle_mode: 需要 episode_blocks 或 global")
    for key in ("validation_fraction", "mask_fraction", "noise_std", "latent_noise_max", "latent_noise_prob",
                "opacity_init", "ssim_weight", "depth_near_m", "depth_far_m",
                "occupancy_focal_gamma", "occupancy_dice_weight", "learning_rate", "weight_decay", "clip_grad"):
        value = _finite_number(settings[key], f"{prefix}.{key}")
        if value < 0:
            raise ValueError(f"{prefix}.{key}: 必须为有限非负数")
    if not 0 <= settings["validation_fraction"] < 1 or not 0 <= settings["mask_fraction"] < 1:
        raise ValueError(f"{prefix}: 验证比例和遮蔽比例必须小于 1")
    if settings["latent_noise_max"] > 1:
        raise ValueError(f"{prefix}.latent_noise_max: 必须在 [0, 1] 内")
    if settings["latent_noise_prob"] > 1:
        raise ValueError(f"{prefix}.latent_noise_prob: 必须在 [0, 1] 内")
    bounds = settings["opacity_bounds"]
    if (not isinstance(bounds, list) or len(bounds) != 2
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in bounds)
            or not 0.5 < bounds[0] < bounds[1] < 1):
        raise ValueError(f"{prefix}.opacity_bounds: 需要 (0.5, 1) 内的递增软边界")
    if not bounds[0] <= settings["opacity_init"] <= bounds[1]:
        raise ValueError(f"{prefix}.opacity_init: 必须位于 opacity_bounds 内")
    schedule = settings["gs_grid_schedule"]
    required_schedule = {"warmup_fraction", "full_prediction_fraction"}
    allowed_schedule = required_schedule | {"warmup_steps", "full_prediction_steps"}
    if not isinstance(schedule, dict) or not required_schedule.issubset(schedule) or set(schedule) - allowed_schedule:
        raise ValueError(f"{prefix}.gs_grid_schedule: 需要 warmup_fraction 与 full_prediction_fraction，"
                         "可选 warmup_steps 与 full_prediction_steps")
    warmup = _finite_number(schedule["warmup_fraction"], f"{prefix}.gs_grid_schedule.warmup_fraction")
    full = _finite_number(schedule["full_prediction_fraction"], f"{prefix}.gs_grid_schedule.full_prediction_fraction")
    if not 0 <= warmup < full <= 1:
        raise ValueError(f"{prefix}.gs_grid_schedule: 要求 0 <= warmup_fraction < full_prediction_fraction <= 1")
    warmup_steps = schedule.get("warmup_steps")
    if warmup_steps is not None and (type(warmup_steps) is not int or warmup_steps < 0):
        raise ValueError(f"{prefix}.gs_grid_schedule.warmup_steps: 必须为 null 或非负整数")
    full_steps = schedule.get("full_prediction_steps")
    if full_steps is not None and (type(full_steps) is not int or full_steps < 1):
        raise ValueError(f"{prefix}.gs_grid_schedule.full_prediction_steps: 必须为 null 或正整数")
    if warmup_steps is not None and full_steps is not None and warmup_steps >= full_steps:
        raise ValueError(f"{prefix}.gs_grid_schedule: 要求 warmup_steps < full_prediction_steps")
    total_steps = settings.get("total_steps")
    if total_steps is not None:
        start_step = float(total_steps) * warmup if warmup_steps is None else float(warmup_steps)
        end_step = float(total_steps) * full if full_steps is None else float(full_steps)
        if not start_step < end_step:
            raise ValueError(f"{prefix}.gs_grid_schedule: 解析后的起始步必须早于全预测步")
    if settings["ssim_weight"] > 1:
        raise ValueError(f"{prefix}.ssim_weight: 必须在 [0, 1] 内")
    if settings.get("ssim_backend", "torch") not in ("torch", "cuda"):
        raise ValueError(f"{prefix}.ssim_backend: 需要 torch 或 cuda")
    for key in ("sparse_depthwise_backend", "dense_depthwise_backend", "point_qk_backend",
                "gaussian_feature_backend", "gaussian_covariance_backend"):
        if settings.get(key, "torch") not in ("torch", "triton"):
            raise ValueError(f"{prefix}.{key}: 需要 torch 或 triton")
    if not 0 < settings["depth_near_m"] < settings["depth_far_m"]:
        raise ValueError(f"{prefix}: 要求 0 < depth_near_m < depth_far_m")
    if _finite_number(settings["depth_smooth_l1_beta"], f"{prefix}.depth_smooth_l1_beta") <= 0:
        raise ValueError(f"{prefix}.depth_smooth_l1_beta: 必须为有限正数")
    for key in ("random_background", "packed_gaussians", "prefetch_validation"):
        if type(settings[key]) is not bool:
            raise ValueError(f"{prefix}.{key}: 必须为布尔值")
    render_size = settings["render_size"]
    if render_size is not None and (
        not isinstance(render_size, list) or len(render_size) != 2
        or any(type(dim) is not int or dim < 1 for dim in render_size)
    ):
        raise ValueError(f"{prefix}.render_size: 必须为 null 或两个正整数 [宽, 高]")
    render_cameras = settings["render_cameras"]
    if (not isinstance(render_cameras, list)
            or any(not isinstance(name, str) or not name for name in render_cameras)
            or len(set(render_cameras)) != len(render_cameras)):
        raise ValueError(f"{prefix}.render_cameras: 必须为无重复的非空相机名称列表")
    if min(settings["learning_rate"], settings["clip_grad"]) <= 0:
        raise ValueError(f"{prefix}: 学习率和梯度裁剪须为正")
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
    required_curriculum = {"ramp_fraction", "start_scales"}
    allowed_curriculum = required_curriculum | {"ramp_steps"}
    if not isinstance(curriculum, dict) or not required_curriculum.issubset(curriculum) or set(curriculum) - allowed_curriculum:
        raise ValueError(f"{prefix}.loss_curriculum: 必须包含 ramp_fraction 与 start_scales，可选 ramp_steps")
    ramp = _finite_number(curriculum["ramp_fraction"], f"{prefix}.loss_curriculum.ramp_fraction")
    if not 0 <= ramp <= 1:
        raise ValueError(f"{prefix}.loss_curriculum.ramp_fraction: 必须在 [0, 1] 内")
    ramp_steps = curriculum.get("ramp_steps")
    if ramp_steps is not None and (type(ramp_steps) is not int or ramp_steps < 0):
        raise ValueError(f"{prefix}.loss_curriculum.ramp_steps: 必须为 null 或非负整数")
    scales = curriculum["start_scales"]
    if not isinstance(scales, dict) or not set(scales).issubset(LOSS_WEIGHT_KEYS):
        raise ValueError(f"{prefix}.loss_curriculum.start_scales: 键必须为 loss_weights 子集")
    for key, value in scales.items():
        if _finite_number(value, f"{prefix}.loss_curriculum.start_scales.{key}") < 0:
            raise ValueError(f"{prefix}.loss_curriculum.start_scales.{key}: 必须为有限非负数")
