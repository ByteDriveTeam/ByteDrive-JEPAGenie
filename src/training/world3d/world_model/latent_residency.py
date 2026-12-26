"""按训练显存和可用物理内存决定连续 latent 缓存驻留位置。

模块: src/training/world3d/world_model/latent_residency.py
依赖: torch, .rollout
读取配置: world3d_world_model（经参数传入）
对外接口: place_latents, resolve_latent_cache_dtype
"""

import os
from pathlib import Path
import sys

import torch

from .rollout import can_cache_cuda


def _available_ram():
    try:
        if os.name == "nt":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                            ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
                            ("other", ctypes.c_uint64 * 5)]

            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.available
        elif sys.platform.startswith("linux"):
            info = Path("/proc/meminfo").read_text(encoding="ascii").splitlines()
            available = int(next(line.split()[1] for line in info if line.startswith("MemAvailable:"))) * 1024
            root = Path("/sys/fs/cgroup")
            for entry in Path("/proc/self/cgroup").read_text(encoding="ascii").splitlines():
                if entry.startswith("0::/"):
                    group = root / entry[4:]
                    for directory in (group, *group.parents):
                        limit = directory / "memory.max"
                        if limit.is_file() and (value := limit.read_text(encoding="ascii").strip()) != "max":
                            used = int((directory / "memory.current").read_text(encoding="ascii"))
                            available = min(available, max(0, int(value) - used))
                        if directory == root:
                            break
            return available
    except (OSError, ValueError, StopIteration):
        return None
    return None


def resolve_latent_cache_dtype(settings, device):
    """解析派生缓存与显存/内存驻留精度；auto 在 CUDA BF16 训练时使用 fp16。"""
    configured = settings["latent_cache_dtype"]
    if configured == "auto":
        return "fp16" if device.type == "cuda" and settings["precision"] == "bf16" else "fp32"
    return configured


def place_latents(packed, model, optimizer, sample, settings, stage, device, progress, lanes, *,
                  intervals=None, compiled=False, total_steps=None, steps_per_epoch=None):
    """选择驻留层级，支持按分片区间预算和降级，CUDA/RAM 不足时保留 mmap。"""
    policy = settings["latent_residency"]
    target_bytes = packed.nbytes if intervals is None else packed.resident_nbytes(intervals)
    result = {"residency": "mmap", "bytes": target_bytes, "total_bytes": packed.nbytes,
              "dtype": getattr(packed, "latent_dtype", "fp32"), "sharded": intervals is not None, "fallback": []}
    if policy == "auto" and device.type == "cuda":
        try:
            probe_kwargs = {"cache_dtype": result["dtype"]} if result["dtype"] != "fp32" else {}
            if total_steps is not None:
                probe_kwargs.update(total_steps=total_steps, steps_per_epoch=steps_per_epoch)
            if can_cache_cuda(model, optimizer, sample, settings, stage, device, progress, lanes,
                              target_bytes, compiled, **probe_kwargs):
                if intervals is None:
                    packed.load_cuda(device)
                else:
                    packed.load_cuda(device, intervals=intervals)
                return {**result, "residency": "cuda"}
            result["fallback"].append("CUDA 预算需预留模型训练峰值")
        except (torch.cuda.OutOfMemoryError, MemoryError):
            result["fallback"].append("CUDA 常驻分配失败")
    if policy != "mmap":
        available = _available_ram()
        if available is None:
            result["fallback"].append("无法获取可用物理内存")
        elif target_bytes > available * settings["latent_ram_fraction"]:
            result["fallback"].append("可用物理内存不足")
        else:
            try:
                if intervals is None:
                    packed.load_ram()
                else:
                    packed.load_ram(intervals=intervals)
                return {**result, "residency": "ram"}
            except MemoryError:
                result["fallback"].append("RAM 常驻分配失败")
    return result
