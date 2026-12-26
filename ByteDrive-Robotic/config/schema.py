"""检查子项目配置字段的类型、范围及静态约束。

模块: config/schema.py
依赖: 标准库
读取配置: —
对外接口: validate_config, normalize_supervision, GS_OCTANTS, GS_SH_DEGREE, GS_SEMANTIC_CLASSES
"""

from itertools import product
import math

PATHS = ("collector_root", "data", "output", "dino_weights")
GS_OCTANTS = tuple(product((-1, 1), repeat=3))
GS_SH_DEGREE = 1
GS_SEMANTIC_CLASSES = 4


def _number(value, field, low, high=math.inf, *, integer=False):
    types = (int,) if integer else (int, float)
    if type(value) not in types or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{field} 必须在 [{low}, {high}] 内")


def normalize_supervision(settings):
    """接受旧配置中与架构一致的 GS 字段，并从配置中移除它们。"""
    settings = settings.copy()
    for key, fixed in (("gaussians_per_voxel", len(GS_OCTANTS)), ("sh_degree", GS_SH_DEGREE),
                       ("semantic_classes", GS_SEMANTIC_CLASSES)):
        if key in settings:
            value = settings.pop(key)
            if type(value) is not int or value != fixed:
                raise ValueError(f"supervision.{key} 由模型架构固定为 {fixed}")
    return settings


def validate_config(settings):
    """验证已合并配置，路径解析由加载入口统一处理。"""
    for name in PATHS:
        path = settings[name]
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f"{name} 必须是非空路径")
    model, train, sup = (settings[name] for name in ("model", "training", "supervision"))
    for field in ("level1_size", "channels"):
        vals = model[field]
        if not isinstance(vals, list) or len(vals) != 3:
            raise ValueError(f"model.{field} 必须提供三个整数")
        for value in vals:
            _number(value, f"model.{field}", 1, integer=True)
    if any(size % 4 for size in model["level1_size"]) or model["channels"][1] % 4:
        raise ValueError("Level 1 三轴尺寸和 Level 2 通道数必须分别被 4 整除")
    fractions = model["offset_fractions"]
    if not isinstance(fractions, list) or len(fractions) != 3:
        raise ValueError("model.offset_fractions 需要左腕、右腕、顶视三个数值")
    for value in fractions:
        _number(value, "model.offset_fractions", 0, 1)
    if model.get("attention_backend", "torch") not in ("torch", "cuda", "cuda_fused"):
        raise ValueError("model.attention_backend 需要 torch、cuda 或 cuda_fused")
    if type(model.get("compile_encoder", False)) is not bool:
        raise ValueError("model.compile_encoder 需要布尔值")
    if model.get("dino_weight_dtype", "fp32") not in ("fp32", "bf16"):
        raise ValueError("model.dino_weight_dtype 需要 fp32 或 bf16")
    for key, minimum in (("seed", 0), ("epochs", 1), ("batch_size", 1), ("num_workers", 0), ("open_files_per_worker", 1)):
        _number(train[key], f"training.{key}", minimum, integer=True)
    validation_workers = train.get("validation_num_workers")
    if validation_workers is not None:
        _number(validation_workers, "training.validation_num_workers", 0, integer=True)
    _number(train.get("prefetch_batches", 2), "training.prefetch_batches", 1, integer=True)
    for key, minimum in (("accumulation_steps", 1), ("log_every", 0), ("checkpoint_every", 0)):
        _number(train[key], f"training.{key}", minimum, integer=True)
    cache_dir = train["dino_cache_dir"]
    if cache_dir is not None and (not isinstance(cache_dir, str) or not cache_dir.strip()):
        raise ValueError("training.dino_cache_dir 必须是非空路径或 null")
    for key in ("validation_fraction", "warmup_fraction", "ema_decay"):
        _number(train[key], f"training.{key}", 0, math.nextafter(1.0, 0.0))
    _number(train["min_lr_ratio"], "training.min_lr_ratio", math.nextafter(0.0, 1.0), 1.0)
    if train["precision"] not in ("fp32", "bf16"):
        raise ValueError("training.precision 应为 fp32 或 bf16")
    for key in ("frame_stride", "shuffle_block_frames", "shuffle_buffer_blocks"):
        _number(train[key], f"training.{key}", 1, integer=True)
    if train["shuffle_mode"] not in ("episode_blocks", "global"):
        raise ValueError("training.shuffle_mode 需要 episode_blocks 或 global")
    for key in ("packed_gaussians", "prefetch_validation"):
        if type(train[key]) is not bool:
            raise ValueError(f"training.{key} 需要布尔值")
    render_size = train["render_size"]
    if render_size is not None:
        if not isinstance(render_size, list) or len(render_size) != 2:
            raise ValueError("training.render_size 必须是 [宽, 高] 或 null")
        for value in render_size:
            _number(value, "training.render_size", 1, integer=True)
    for key in ("learning_rate", "clip_grad"):
        _number(train[key], f"training.{key}", math.nextafter(0.0, 1.0))
    _number(train["weight_decay"], "training.weight_decay", 0)
    for key, value in train["augmentation"].items():
        _number(value, f"training.augmentation.{key}", 0, 1)
    if not isinstance(sup["opacity_bounds"], list) or len(sup["opacity_bounds"]) != 2:
        raise ValueError("opacity_bounds 必须提供上下界")
    for key, values in (("opacity_init", [sup["opacity_init"]]), ("opacity_bounds", sup["opacity_bounds"])):
        for value in values:
            _number(value, key, math.nextafter(0.5, 1.0), math.nextafter(1.0, 0.0))
    if not sup["opacity_bounds"][0] < sup["opacity_init"] < sup["opacity_bounds"][1]:
        raise ValueError("opacity_init 必须位于 opacity_bounds 内部")
    for key in ("depth_near_m", "depth_far_m", "depth_smooth_l1_beta"):
        _number(sup[key], key, math.nextafter(0.0, 1.0))
    if sup["depth_near_m"] >= sup["depth_far_m"] or type(sup["random_background"]) is not bool:
        raise ValueError("请检查渲染裁剪范围及 random_background")
    _number(sup["ssim_weight"], "ssim_weight", 0, 1)
    if sup.get("ssim_backend", "torch") not in ("torch", "cuda"):
        raise ValueError("supervision.ssim_backend 需要 torch 或 cuda")
    if sup.get("gaussian_feature_backend", "torch") not in ("torch", "triton"):
        raise ValueError("supervision.gaussian_feature_backend 需要 torch 或 triton")
    if sup.get("gaussian_covariance_backend", "torch") not in ("torch", "triton"):
        raise ValueError("supervision.gaussian_covariance_backend 需要 torch 或 triton")
    for key in ("occupancy_focal_gamma", "occupancy_dice_weight"):
        _number(sup[key], key, 0)
    schedule = sup["gs_grid_schedule"]
    for key, value in schedule.items():
        _number(value, key, 0, 1)
    if schedule["warmup_fraction"] >= schedule["full_prediction_fraction"]:
        raise ValueError("GS 真值阶段必须早于全预测阶段")
    for key, value in sup["loss_weights"].items():
        _number(value, key, 0)
    curriculum = sup["loss_curriculum"]
    _number(curriculum["ramp_fraction"], "ramp_fraction", 0, 1)
    for key, value in curriculum["start_scales"].items():
        _number(value, f"supervision.loss_curriculum.start_scales.{key}", 0)
