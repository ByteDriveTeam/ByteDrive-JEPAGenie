"""用共享的稀疏规则表打包编码彩色点云，并解码带纹理的 3D Gaussian。

模块: src/model/world3d/encoder_decoder/model.py
依赖: torch, .sparse, .checks
读取配置: world3d_encoder_decoder
对外接口: PointCloudAutoencoder, GaussianGrid, DecoderOutput, RMSNorm, FuseBlock, normalize_xyz, normalize_latent, unit_vectors, orthonormalize_6d, rotation_matrix, icnr_init_3d
"""

from dataclasses import dataclass
import math
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from .checks import validate_bounds, validate_cloud, validate_decode_bounds, validate_latent
from .sparse import (PointBlock, SparseBlock, SparseDownsample, flat_index, grid_coordinates, max_by_index,
                     mean_by_index, point_neighborhood, voxel_coordinates)


GAUSSIAN_CHANNELS = 25


def normalize_xyz(xyz, bounds):
    """用回合工作区逐轴将米制世界坐标映射到 [-1,1]。"""
    return ((xyz - bounds[0]) * 2 / (bounds[1] - bounds[0]) - 1).clamp(-1, 1)


def normalize_latent(values):
    """沿末轴以 FP32 执行无仿射 RMSNorm。"""
    return F.rms_norm(values.float(), (values.shape[-1],), eps=1e-5)


def unit_vectors(values):
    """沿末轴归一化，近零向量采用第一根单位基向量。"""
    norm = torch.linalg.vector_norm(values, dim=-1, keepdim=True)
    basis = torch.zeros_like(values)
    basis[..., 0] = 1
    return torch.where(norm > 1e-8, values / norm.clamp_min(1e-8), basis)


def _orthonormal_pair(vectors):
    """将两个 3D 向量 [...,6] 经 Gram-Schmidt 正交化为单位正交基 (b1, b2)。"""
    a1, a2 = vectors.split(3, dim=-1)
    b1 = unit_vectors(a1)
    u2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    norm2 = torch.linalg.vector_norm(u2, dim=-1, keepdim=True)
    # 退化共线时选与 b1 不平行的坐标轴投影，保证正交且零输入映射到单位阵。
    ref = torch.zeros_like(b1)
    use_y = b1[..., 1].abs() < 0.9
    ref[..., 1] = use_y.to(b1.dtype)
    ref[..., 2] = (~use_y).to(b1.dtype)
    fallback = ref - (b1 * ref).sum(dim=-1, keepdim=True) * b1
    fallback = fallback / torch.linalg.vector_norm(fallback, dim=-1, keepdim=True)
    threshold = 1e-6 * torch.linalg.vector_norm(a2, dim=-1, keepdim=True).clamp_min(1.0)
    b2 = torch.where(norm2 > threshold, u2 / norm2.clamp_min(1e-8), fallback)
    # 二次重正交化消除近共线输入在 FP32 减法下的精度损失。
    b2 = b2 - (b1 * b2).sum(dim=-1, keepdim=True) * b1
    b2 = b2 / torch.linalg.vector_norm(b2, dim=-1, keepdim=True).clamp_min(1e-8)
    return b1, b2


def orthonormalize_6d(vectors):
    """将原始 6D 向量 [...,6] 正交化为旋转矩阵前两列展开 [b1, b2]。"""
    return torch.cat(_orthonormal_pair(vectors), dim=-1)


def rotation_matrix(rotation):
    """将 6D 朝向 [...,6] 经 Gram-Schmidt 正交化为局部轴为列的旋转矩阵 [...,3,3]。"""
    b1, b2 = _orthonormal_pair(rotation)
    return torch.stack((b1, b2, torch.cross(b1, b2, dim=-1)), dim=-1)


def icnr_init_3d(conv, scale=2):
    """按 3D 像素洗牌的子体素通道布局执行 ICNR 初始化，消除初始棋盘伪影。"""
    factor = scale ** 3
    out_channels, in_channels, *kernel_size = conv.weight.shape
    if out_channels % factor:
        raise ValueError(f"3D ICNR 需要输出通道数为 {factor} 的整数倍，实际为 {out_channels}")
    subkernel = conv.weight.new_empty(out_channels // factor, in_channels, *kernel_size)
    nn.init.kaiming_normal_(subkernel, mode="fan_in", nonlinearity="relu")
    with torch.no_grad():
        conv.weight.copy_(subkernel.repeat_interleave(factor, dim=0))
        if conv.bias is not None:
            nn.init.zeros_(conv.bias)


def voxel_centers(size, reference):
    coordinates = grid_coordinates(torch.arange(math.prod(size), device=reference.device), size)
    return (coordinates + 0.5) * (2 / reference.new_tensor(size)) - 1


def shortest_voxel_edge(span, size):
    """用最短米制体素边长作为任意旋转方向共用的尺度基准。"""
    return (span / span.new_tensor(size)).amin(dim=-1)


def voxel_scales(bounds, size):
    """返回各轴米制体素边长相对最短体素边长的比例 [...,3]。"""
    dtype = torch.promote_types(torch.float32, bounds.dtype)
    bounds = bounds.to(dtype=dtype)
    edges = (bounds[..., 1, :] - bounds[..., 0, :]) / bounds.new_tensor(size)
    return edges / edges.amin(dim=-1, keepdim=True)


def pixel_shuffle_3d(values, channels):
    batch, _, x, y, z = values.shape
    return (values.reshape(batch, channels, 2, 2, 2, x, y, z)
            .permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(batch, channels, x*2, y*2, z*2))


def _record(device, start, name, profile):
    if profile is not None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        profile[name] = profile.get(name, 0.0) + perf_counter() - start


@dataclass
class GaussianGrid:
    """字段按 [B,X,Y,Z,K,...] 排列，中心和局部标准差以米计，旋转为世界系正交化 6D 朝向 [...,6]。"""

    center: torch.Tensor
    scale: torch.Tensor
    rotation: torch.Tensor
    opacity: torch.Tensor
    texture: torch.Tensor


@dataclass
class DecoderOutput:
    """占用 logits 从最粗到最细排列，形状为 [B,X,Y,Z]。"""

    occupancy: tuple
    gaussians: GaussianGrid


class RMSNorm(nn.Module):
    """沿末轴以 FP32 累加执行带可学习缩放的 RMSNorm。"""

    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.eps = eps

    def forward(self, values):
        return F.rms_norm(values.float(), (values.shape[-1],), self.weight.float(), eps=self.eps).to(values.dtype)


class FuseBlock(nn.Module):
    """在最粗网格上以 Pre-Norm 残差 3×3×3 卷积融合体素特征。"""

    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.conv = nn.Conv3d(channels, channels, 3, padding=1)

    def forward(self, features):
        normalized = self.norm(features.movedim(1, -1)).movedim(-1, 1)
        return features + self.conv(F.gelu(normalized))


class DenseBlock(nn.Module):
    """在完整网格上依次执行深度卷积和逐体素通道混合。"""

    def __init__(self, channels, expansion, kernel_size):
        super().__init__()
        self.depthwise = nn.Conv3d(channels, channels, kernel_size, padding=kernel_size // 2,
                                   groups=channels)
        self.mix = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, channels * expansion),
                                 nn.GELU(), nn.Linear(channels * expansion, channels))

    def forward(self, features):
        spatial = self.depthwise(features).movedim(1, -1)
        return features + self.mix(spatial).movedim(-1, 1)


class PointCloudAutoencoder(nn.Module):
    """仅用 RGB 点云学习逐体素 RMS 归一化的稠密 latent。"""

    # 离线缓存按推理编码实现区分分片。
    encoding_revision = 3

    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.sizes = [tuple(v // 2**i for v in settings["grid_size"]) for i in range(4)]
        self.register_buffer("frequencies", torch.pi * 2**torch.arange(settings["position_bands"]),
                             persistent=False)
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]), persistent=False)
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]), persistent=False)
        position_dim = settings["position_bands"] * 6
        self.point_input = nn.Linear(9 + position_dim, 8)
        self.point_blocks = nn.ModuleList(PointBlock(channels) for channels in (8, 8, 16, 16))
        self.point_expand = nn.Linear(8, 16)
        self.pool_mean_norm = RMSNorm(16)
        self.pool_max_norm = RMSNorm(16)
        encoder_channels = (32, 64, 96, 128)
        self.sparse = nn.ModuleList(
            nn.ModuleList(SparseBlock(channels, expansion, kernel) for _ in range(depth))
            for channels, expansion, kernel, depth in zip(encoder_channels, (2, 2, 4, 4), (7, 7, 3, 3), (1, 1, 4, 1))
        )
        self.down = nn.ModuleList(SparseDownsample(a, b) for a, b in zip(encoder_channels, encoder_channels[1:]))
        coarsest = encoder_channels[-1]
        self.fill = nn.Sequential(nn.Linear(coarsest + position_dim, coarsest), nn.GELU(),
                                  nn.Linear(coarsest, coarsest))
        self.fuse = nn.ModuleList(FuseBlock(coarsest) for _ in range(3))
        latent_channels = settings["latent_channels"]
        self.latent = nn.Conv3d(coarsest, latent_channels, 1)
        channels = (256, 128, 64, 32)
        self.decoder_input = nn.Conv3d(latent_channels, channels[0], 1)
        self.up = nn.ModuleList(nn.Conv3d(a, 8 * b, 1) for a, b in zip(channels, channels[1:]))
        for conv in self.up:
            icnr_init_3d(conv)
        self.refine = nn.ModuleList(
            nn.Sequential(*(DenseBlock(c, expansion, kernel) for _ in range(depth)))
            for c, expansion, kernel, depth in zip(channels, (4, 4, 2, 2), (3, 3, 7, 7), (2, 4, 3, 2))
        )
        self.decoder_norm = nn.ModuleList(nn.LayerNorm(c) for c in channels)
        self.occupancy = nn.ModuleList(nn.Conv3d(c, 1, 1) for c in channels)
        self.splat_head = nn.Conv3d(channels[-1], settings["gaussians_per_voxel"] * GAUSSIAN_CHANNELS, 1)
        self._decode_impl = self._decode_tensors

    def _position(self, xyz):
        phase = xyz[..., None] * self.frequencies
        return torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(-2)

    def _encode_packed(self, xyz, rgb, bounds, lengths, profile):
        start = perf_counter()
        batch_size = len(lengths)
        size = self.sizes[0]
        coordinates = voxel_coordinates(xyz, size)
        batch = torch.arange(batch_size, device=xyz.device).repeat_interleave(
            coordinates.new_tensor(lengths), output_size=len(xyz))
        keys, inverse = (batch * math.prod(size) + flat_index(coordinates, size)).unique(
            sorted=True, return_inverse=True)
        if len(xyz):
            coord_dtype = torch.promote_types(torch.float32, xyz.dtype)
            voxel_pos = (xyz.to(coord_dtype) + 1) * (xyz.new_tensor(size, dtype=coord_dtype) / 2)
            local = (2 * (voxel_pos - coordinates) - 1).to(xyz.dtype)
            scales = voxel_scales(bounds, size).to(device=xyz.device, dtype=coord_dtype)
            positions = voxel_pos * scales[batch]
            rgb = (rgb.float() / 255 - self.rgb_mean) / self.rgb_std
            features = self.point_input(torch.cat((rgb, xyz, local, self._position(xyz)), dim=-1))
            neighbors = point_neighborhood(positions, keys, inverse, size, batch_size, scales,
                                           validate_scale=False)
            for index, block in enumerate(self.point_blocks, start=1):
                features = block(features, positions, neighbors)
                if index == 2:
                    features = self.point_expand(features)
            _record(xyz.device, start, "point_convolution", profile)
            start = perf_counter()
            mean = self.pool_mean_norm(mean_by_index(features, inverse, len(keys)))
            maximum = self.pool_max_norm(max_by_index(features, inverse, len(keys)))
            features = torch.cat((mean, maximum), dim=-1)
            for level, blocks in enumerate(self.sparse):
                if level:
                    features, keys = self.down[level - 1](features, keys, self.sizes[level - 1])
                rulebook = blocks[0].build_rulebook(keys, self.sizes[level], batch_size)
                for block in blocks:
                    features = block(features, rulebook=rulebook)
            _record(xyz.device, start, "sparse_backbone", profile)
        else:
            features = xyz.new_empty((0, self.latent.in_channels))
        size = self.sizes[-1]
        count = math.prod(size)
        gap = mean_by_index(features, keys // count, batch_size)
        empty = torch.ones(batch_size * count, device=xyz.device, dtype=torch.bool)
        empty[keys] = False
        empty_keys = torch.where(empty)[0]
        positions = self._position(voxel_centers(size, xyz)[empty_keys % count])
        fill = self.fill(torch.cat((gap[empty_keys // count], positions), dim=-1))
        dense = features.new_zeros((batch_size * count, features.shape[1])).index_copy(0, keys, features)
        dense = dense.index_copy(0, empty_keys, fill.to(dense.dtype))
        return dense.view(batch_size, *size, features.shape[1]).movedim(-1, 1)

    def encode_normalized(self, xyz, rgb, bounds, profile=None):
        """训练入口接收已归一化的变长点云视图及对应工作区 [B,2,3]。"""
        clouds = tuple(zip(xyz, rgb, strict=True))
        validate_bounds(bounds, len(clouds), "Encoder 工作区")
        points, colors = zip(*clouds)
        dense = self._encode_packed(torch.cat(points), torch.cat(colors), bounds,
                                    [len(cloud) for cloud in points], profile)
        for block in self.fuse:
            dense = block(dense)
        values = self.latent(dense)
        return normalize_latent(values.movedim(1, -1)).movedim(-1, 1)

    def encode(self, xyz, rgb, bounds):
        """接受三个等长批序列，输出 [B,latent_channels,X/8,Y/8,Z/8]。"""
        normalized, boxes = [], []
        for points, colors, box in zip(xyz, rgb, bounds, strict=True):
            validate_cloud(points, colors, box)
            box = box.float()
            normalized.append(normalize_xyz(points.float(), box))
            boxes.append(box)
        return self.encode_normalized(normalized, rgb, torch.stack(boxes))

    def compile_decode(self):
        """编译静态形状解码内核，不修改模块权重键名或外部接口。"""
        from src.training.compile import compile_callable

        self._decode_impl = compile_callable(self._decode_tensors)

    def _decode_tensors(self, latent, bounds):
        features = F.gelu(self.decoder_input(latent))
        occupancy = []
        for level, (refine, norm, head) in enumerate(zip(self.refine, self.decoder_norm, self.occupancy)):
            if level:
                features = F.gelu(pixel_shuffle_3d(self.up[level - 1](features), head.in_channels))
            features = refine(features)
            features = norm(features.movedim(1, -1)).movedim(-1, 1)
            occupancy.append(head(features)[:, 0].to(head.weight.dtype))
        size = self.sizes[0]
        with torch.autocast(features.device.type, enabled=False):
            features = features.to(self.splat_head.weight.dtype)
            raw = self.splat_head(features).movedim(1, -1).unflatten(-1, (-1, GAUSSIAN_CHANNELS))
        dtype = torch.promote_types(torch.float32, torch.promote_types(raw.dtype, bounds.dtype))
        bounds = bounds.to(device=raw.device, dtype=dtype)
        geometry = raw[..., :12].to(dtype)
        anchor = voxel_centers(size, geometry).reshape(*size, 1, 3)
        offset = geometry[..., :3].tanh()
        # 避免饱和的 tanh 因体素边界取整落入两格之外。
        radius = 3 / anchor.new_tensor(size) - 4 * torch.finfo(anchor.dtype).eps
        # 边界两侧分别取可达距离，零偏移仍位于预测体素中心。
        left = (anchor + 1).minimum(radius)
        right = (1 - anchor).minimum(radius)
        fractions = (anchor + offset * torch.where(offset < 0, left, right) + 1) * 0.5
        lower, upper = bounds.unbind(dim=1)
        center = torch.lerp(lower[:, None, None, None, None], upper[:, None, None, None, None], fractions)
        edge = shortest_voxel_edge(upper - lower, size).reshape(-1, 1, 1, 1, 1, 1)
        minimum = 0.05 * edge
        tangent = minimum + 0.70 * edge * geometry[..., 3:5].sigmoid()
        thickness = minimum + (tangent.amin(-1, keepdim=True) - minimum) * geometry[..., 5:6].sigmoid()
        scale = torch.cat((tangent, thickness), dim=-1)
        rotation = orthonormalize_6d(geometry[..., 6:12])
        opacity = raw[..., 12].sigmoid()
        texture = raw[..., 13:].sigmoid().unflatten(-1, (2, 2, 3))
        return tuple(occupancy), center, scale, rotation, opacity, texture

    def decode(self, latent, bounds):
        """给定米制工作区 [B,2,3]，解码米制 Gaussian 及四级占用 logits。"""
        validate_latent(latent, self.decoder_input.in_channels, self.sizes[-1])
        validate_decode_bounds(bounds, latent.shape[0])
        occupancy, center, scale, rotation, opacity, texture = self._decode_impl(latent, bounds)
        return DecoderOutput(occupancy, GaussianGrid(center, scale, rotation, opacity, texture))
