"""导出 3DWS 点云自编码器、3DGS 渲染器及稀疏解码结果。

模块: src/model/world3d/encoder_decoder/__init__.py
依赖: .model, .renderer
读取配置: —
对外接口: DecoderOutput, GaussianGrid, PackedGaussianGrid, PointCloudAutoencoder, RenderedViews, camera_matrices, eval_sh_colors, gaussian_channels, matrix_to_quaternion, normalize_latent, orthonormalize_6d, render_gaussian_group, render_gaussians, render_packed_gaussian_frames, rotation_matrix, unit_vectors
"""

from .model import (DecoderOutput, GaussianGrid, PackedGaussianGrid, PointCloudAutoencoder, gaussian_channels,
                    normalize_latent, orthonormalize_6d, rotation_matrix, unit_vectors)
from .renderer import (RenderedViews, camera_matrices, eval_sh_colors, matrix_to_quaternion, render_gaussian_group,
                       render_gaussians, render_packed_gaussian_frames)

__all__ = [
    "DecoderOutput",
    "GaussianGrid",
    "PackedGaussianGrid",
    "PointCloudAutoencoder",
    "RenderedViews",
    "camera_matrices",
    "eval_sh_colors",
    "gaussian_channels",
    "matrix_to_quaternion",
    "normalize_latent",
    "orthonormalize_6d",
    "render_gaussian_group",
    "render_gaussians",
    "render_packed_gaussian_frames",
    "rotation_matrix",
    "unit_vectors",
]
