"""检查设备能力、动作布局与可恢复的快照数据。"""

import torch


def resolve_device(name):
    """按显式设备规则解析为带索引的 torch.device。"""
    if name in ('auto', 'gpu'):
        for backend in ('xpu', 'cuda'):
            if getattr(torch, backend).is_available():
                return torch.device(backend, 0)
        if name == 'gpu':
            raise RuntimeError('请求 GPU，但当前 PyTorch 无可用 XPU 或 CUDA 设备')
        return torch.device('cpu')
    device = torch.device(name)
    if device.type != 'cpu':
        capability = getattr(torch, device.type)
        index = 0 if device.index is None else device.index
        if not capability.is_available() or index >= capability.device_count():
            raise RuntimeError(f'当前 PyTorch 无可用设备 {device}')
        return torch.device(device.type, index)
    return device


def check_tensor(value, name, reference, *, same_device=False, finite=False):
    """校验张量形状和 dtype；导入快照时同时校验有限性。"""
    if not isinstance(value, torch.Tensor) or value.shape != reference.shape or value.dtype != reference.dtype:
        raise ValueError(f'{name} 需要形状 {tuple(reference.shape)}、类型 {reference.dtype} 的张量')
    if same_device and value.device != reference.device:
        raise ValueError(f'{name} 需要位于 {reference.device}，实际为 {value.device}')
    if finite and value.is_floating_point() and not torch.isfinite(value).all().item():
        raise ValueError(f'{name} 包含非有限数据')


def reset_indices(indices, batch_size, device):
    """解析独立环境索引，拒绝负数、越界及重复。"""
    if indices is None:
        return torch.arange(batch_size, device=device)
    values = torch.as_tensor(indices, device='cpu')
    if values.ndim != 1 or (values.numel() and values.dtype not in (torch.int32, torch.int64)):
        raise ValueError('环境索引需要一维整数数组')
    values = values.to(dtype=torch.long)
    if (values < 0).any() or (values >= batch_size).any() or values.unique().numel() != values.numel():
        raise ValueError('环境索引越界或重复')
    return values.to(device)
