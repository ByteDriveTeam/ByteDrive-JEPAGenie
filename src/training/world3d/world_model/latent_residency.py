"""按训练显存和可用物理内存决定连续 latent 缓存驻留位置。

模块: src/training/world3d/world_model/latent_residency.py
依赖: torch, .rollout
读取配置: world3d_world_model（经参数传入）
对外接口: place_latents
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


def place_latents(packed, model, optimizer, sample, settings, stage, device, progress, lanes):
    """选择驻留层级，CUDA 和 RAM 内存不足时保留可用的 mmap。"""
    policy = settings["latent_residency"]
    result = {"residency": "mmap", "bytes": packed.nbytes, "fallback": []}
    if policy == "auto" and device.type == "cuda":
        try:
            if can_cache_cuda(model, optimizer, sample, settings, stage, device, progress, lanes, packed.nbytes):
                packed.load_cuda(device)
                return {**result, "residency": "cuda"}
            result["fallback"].append("CUDA 预算需预留模型训练峰值")
        except (torch.cuda.OutOfMemoryError, MemoryError):
            result["fallback"].append("CUDA 常驻分配失败")
    if policy != "mmap":
        available = _available_ram()
        if available is None:
            result["fallback"].append("无法获取可用物理内存")
        elif packed.nbytes > available * settings["latent_ram_fraction"]:
            result["fallback"].append("可用物理内存不足")
        else:
            try:
                packed.load_ram()
                return {**result, "residency": "ram"}
            except MemoryError:
                result["fallback"].append("RAM 常驻分配失败")
    return result
