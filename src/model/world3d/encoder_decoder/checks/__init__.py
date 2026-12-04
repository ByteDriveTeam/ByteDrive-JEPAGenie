"""校验输入点云及 Decoder latent 的形状和数值契约。"""

import torch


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
