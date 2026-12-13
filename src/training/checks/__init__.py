"""校验共享训练运行条件，包括 CUDA BF16 能力。"""

import torch


def require_cuda_bf16(device, precision):
    """配置启用 BF16 时校验当前 CUDA 设备。"""
    if device.type == "cuda" and precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("目标 CUDA 设备不支持 BF16，请配置 precision: fp32")
