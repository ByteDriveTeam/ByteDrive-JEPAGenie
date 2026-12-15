"""校验输入点云及 Decoder latent 的形状和数值契约。"""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

_TRUSTED_BOUNDS = ContextVar("world3d_trusted_bounds", default=False)


@contextmanager
def skip_bounds_value_check():
    """在输入已于 CPU 端校验的训练/验证作用域内跳过重复 GPU bounds 数值同步校验。"""
    token = _TRUSTED_BOUNDS.set(True)
    try:
        yield
    finally:
        _TRUSTED_BOUNDS.reset(token)


def validate_cloud(xyz, rgb, bounds):
    """公开入口接收米制浮点坐标、逐点 uint8 RGB 和有效工作区。"""
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not xyz.is_floating_point()
            or rgb.shape != xyz.shape or rgb.dtype != torch.uint8 or bounds.shape != (2, 3)):
        raise ValueError("点云需要 XYZ[N,3] 浮点、RGB[N,3] uint8 和工作区[2,3]")
    if not (torch.isfinite(bounds).all() & (bounds[1] > bounds[0]).all() & torch.isfinite(xyz).all()):
        raise ValueError("点云必须有限且工作区各轴上界必须大于下界")


def validate_latent(latent, channels, size):
    if latent.ndim != 5 or latent.shape[1:] != (channels, *size) or not latent.is_floating_point():
        raise ValueError(f"latent 需要浮点 [B,{channels},{size[0]},{size[1]},{size[2]}]")


def validate_bounds(bounds, batch_size, name="工作区"):
    """校验每个样本对应一组有效的米制工作区边界 [B,2,3]。"""
    if bounds.shape != (batch_size, 2, 3) or not bounds.is_floating_point():
        raise ValueError(f"{name}需要浮点 [{batch_size},2,3]")
    if not _TRUSTED_BOUNDS.get():
        if not (torch.isfinite(bounds).all() & (bounds[:, 1] > bounds[:, 0]).all()):
            raise ValueError(f"{name}边界必须有限，且各轴上界必须大于下界")


def validate_decode_bounds(bounds, batch_size):
    """Decoder 为每个样本接收一组有效的米制工作区边界。"""
    validate_bounds(bounds, batch_size, "Decoder 工作区")
