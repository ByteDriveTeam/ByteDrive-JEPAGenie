"""管理 torch.compile 可用性检测与按需编译封装。

模块: src/training/compile.py
依赖: importlib, torch
读取配置: —（compile 配置项由调用方传入）
对外接口: resolve_compile, compile_callable
"""

import importlib.util

import torch


def resolve_compile(setting, device):
    """解析编译开关：auto 仅在具备 Triton 的 CUDA 设备上启用。"""
    if setting is False:
        return False
    has_compile = hasattr(torch, "compile")
    if setting == "auto":
        return bool(device.type == "cuda" and has_compile and importlib.util.find_spec("triton") is not None)
    if setting is True:
        if not has_compile:
            raise RuntimeError("当前 PyTorch 不支持 torch.compile")
        return True
    raise ValueError(f"无效的 compile 配置: {setting}")


def compile_callable(fn, *, dynamic=None):
    """编译给定可调用对象，保持模型实例权重键名不变。"""
    if dynamic is None:
        return torch.compile(fn)
    return torch.compile(fn, dynamic=dynamic)
