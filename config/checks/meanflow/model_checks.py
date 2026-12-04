"""校验模型维度、三帧分块、训练概率和运行参数，不执行张量热路径检查。"""

import math


def validate_learning_config(cfg):
    """历史采集配置允许没有model/training；新配置必须同时包含两者。"""
    if "model" not in cfg and "training" not in cfg:
        return
    model, training = cfg["model"], cfg["training"]
    for name in ("dim", "heads", "low_dim", "low_heads", "blocks", "decoder_blocks",
                 "patch_size", "tubelet_size", "semantic_classes", "encoder_patch_batch", "action_dim",
                 "instances", "label_dim", "query_chunk", "time_frequencies"):
        if type(model[name]) is not int or model[name] <= 0:
            raise ValueError(f"model.{name}: 必须为正整数")
    for width, heads in (("dim", "heads"), ("low_dim", "low_heads")):
        if model[width] % model[heads] or model[width] // model[heads] % 6:
            raise ValueError(f"model.{width}/{heads}: 每头维度必须为6的倍数以支持3DRoPE")
    if model["tubelet_size"] != 3:
        raise ValueError("model.tubelet_size: 9动作条件要求每块3帧")
    for name in ("image_size", "force_size"):
        if len(model[name]) != 2 or any(type(v) is not int or v <= 0 or
                                      v % model["patch_size"] for v in model[name]):
            raise ValueError(f"model.{name}: 两个尺寸均须为patch_size的正整数倍")
    if type(model["registers"]) is not int or model["registers"] < 0:
        raise ValueError("model.registers: 必须为非负整数")
    if type(model["max_blocks"]) is not int or model["max_blocks"] < 0:
        raise ValueError("model.max_blocks: 必须为非负整数，0表示不设置软件上限")
    if model["patch_size"] < 4 or model["patch_size"] & (model["patch_size"] - 1):
        raise ValueError("model.patch_size: 局部对齐下采样要求不小于4的2次幂")
    if not model["encoder_dims"] or any(type(v) is not int or v <= 0 for v in model["encoder_dims"]):
        raise ValueError("model.encoder_dims: 必须为非空正整数列表")
    for name in ("encoder_depths", "encoder_kernels"):
        if len(model[name]) != len(model["encoder_dims"]) or any(type(v) is not int or v <= 0 for v in model[name]):
            raise ValueError(f"model.{name}: 必须与encoder_dims等长且为正整数")
    if any(v % 2 == 0 for v in model["encoder_kernels"]):
        raise ValueError("model.encoder_kernels: 空间卷积核须为奇数以保持网格中心")
    if not math.isfinite(model["encoder_layer_scale"]) or model["encoder_layer_scale"] <= 0:
        raise ValueError("model.encoder_layer_scale: 必须为有限正数")
    for name in ("norm_eps", "rope_base", "time_max_period", "time_mlp_init_std"):
        if not math.isfinite(model[name]) or model[name] <= 0:
            raise ValueError(f"model.{name}: 必须为有限正数")
    if model["time_max_period"] < 1:
        raise ValueError("model.time_max_period: 必须不小于1，保持时间角频率不超过1")
    if not model["force_faces"] or len(set(model["force_faces"])) != len(model["force_faces"]):
        raise ValueError("model.force_faces: 必须为非空且唯一的面名称")
    if len(model["action_vocabulary"]) != len(set(model["action_vocabulary"])) or not model["action_vocabulary"]:
        raise ValueError("model.action_vocabulary: 动作必须非空且唯一")
    if type(model["checkpoint_blocks"]) is not bool:
        raise ValueError("model.checkpoint_blocks: 必须为bool")
    for name in ("batch_size", "accumulation_steps", "epochs", "visreg_slices",
                 "checkpoint_every", "validate_every", "log_every", "sample_count"):
        if type(training[name]) is not int or training[name] <= 0:
            raise ValueError(f"training.{name}: 必须为正整数")
    for name in ("workers", "max_steps"):
        if type(training[name]) is not int or training[name] < 0:
            raise ValueError(f"training.{name}: 必须为非负整数")
    for name in ("validation_fraction", "warmup_fraction", "mask_ratio", "dynamic_mask_gap",
                 "visreg_mix", "unequal_time_probability"):
        if not math.isfinite(training[name]) or not 0 <= training[name] <= 1:
            raise ValueError(f"training.{name}: 必须在0..1")
    if training["validation_fraction"] >= 1 or training["warmup_fraction"] >= 1:
        raise ValueError("训练集和非预热阶段不能为空")
    for name in ("learning_rate", "clip_grad", "visreg_eps", "time_std", "meanflow_weight_eps",
                 "window_s", "window_stride_s"):
        if not math.isfinite(training[name]) or training[name] <= 0:
            raise ValueError(f"training.{name}: 必须为有限正数")
    for name in ("weight_decay", "visreg_weight", "meanflow_weight_power"):
        if not math.isfinite(training[name]) or training[name] < 0:
            raise ValueError(f"training.{name}: 必须为有限非负数")
    if not math.isfinite(training["time_mean"]):
        raise ValueError("training.time_mean: 必须有限")
    if training["precision"] not in ("fp32", "bf16"):
        raise ValueError("training.precision: 必须为fp32/bf16")
    if "precision_annealing" in training:
        annealing = training["precision_annealing"]
        for name in ("fp32_epochs", "head_only_epochs"):
            if type(annealing[name]) is not int or annealing[name] < 0:
                raise ValueError(f"training.precision_annealing.{name}: must be a nonnegative integer")
        if annealing["head_only_epochs"] > annealing["fp32_epochs"]:
            raise ValueError("training.precision_annealing.head_only_epochs must not exceed fp32_epochs")
        if type(annealing["adaptive_batch"]) is not bool:
            raise ValueError("training.precision_annealing.adaptive_batch: must be bool")
        fraction = annealing["memory_fraction"]
        if isinstance(fraction, bool) or not math.isfinite(fraction) or not 0 < fraction < 1:
            raise ValueError("training.precision_annealing.memory_fraction: must be in (0, 1)")
    if type(training["seed"]) is not int or training["seed"] < 0:
        raise ValueError("training.seed: 必须为非负整数")
    for name in ("data", "statistics", "output", "device"):
        if not isinstance(training[name], str) or not training[name]:
            raise ValueError(f"training.{name}: 必须为非空字符串")
