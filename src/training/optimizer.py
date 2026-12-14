"""构建区分权重衰减与免衰减参数组的 AdamW 优化器配置。

模块: src/training/optimizer.py
依赖: torch
读取配置: —（衰减系数由调用方传入）
对外接口: adamw_param_groups
"""

from torch import nn

_NO_DECAY_MODULES = (
    nn.LayerNorm,
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.GroupNorm,
    nn.Embedding,
)


def adamw_param_groups(model, weight_decay, *, no_decay_names=("query",)):
    """按标准规则拆分 decay（2D+ 线性/卷积/稀疏核权重）与 no_decay（偏置、Norm、query 等）。"""
    exempt = set()
    for module_name, module in model.named_modules():
        if isinstance(module, _NO_DECAY_MODULES):
            prefix = f"{module_name}." if module_name else ""
            for param_name, _ in module.named_parameters(recurse=False):
                exempt.add(f"{prefix}{param_name}")
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if param.ndim < 2 or leaf == "bias" or leaf in no_decay_names or name in exempt:
            no_decay.append(param)
        else:
            decay.append(param)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups
