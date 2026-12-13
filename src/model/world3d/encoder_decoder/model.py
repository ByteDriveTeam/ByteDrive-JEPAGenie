"""用共享的稀疏规则表打包编码彩色点云，并解码带纹理的 3D Gaussian。

模块: src/model/world3d/encoder_decoder/model.py
依赖: torch, .sparse, .checks
读取配置: world3d_encoder_decoder
对外接口: PointCloudAutoencoder, GaussianGrid, DecoderOutput, normalize_xyz, normalize_latent, unit_vectors, rotation_matrix
"""

from dataclasses import dataclass
import math
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from .checks import validate_bounds, validate_cloud, validate_decode_bounds, validate_latent
from .sparse import (PointBlock, SparseBlock, SparseDownsample, flat_index, grid_coordinates, mean_by_index,
                     point_neighborhood, pool_points, voxel_coordinates)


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


def rotation_matrix(quaternion):
    """单位 wxyz 四元数映射到局部轴为列的旋转矩阵。"""
    w, x, y, z = quaternion.unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), dim=-1).unflatten(-1, (3, 3))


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
    """字段按 [B,X,Y,Z,K,...] 排列，中心和局部标准差以米计，旋转为世界系 wxyz。"""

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
    encoding_revision = 2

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
        encoder_channels = (32, 64, 96, 128)
        self.sparse = nn.ModuleList(
            nn.ModuleList(SparseBlock(channels, expansion, kernel) for _ in range(depth))
            for channels, expansion, kernel, depth in zip(encoder_channels, (2, 2, 4, 4), (7, 7, 3, 3), (1, 1, 4, 1))
        )
        self.down = nn.ModuleList(SparseDownsample(a, b) for a, b in zip(encoder_channels, encoder_channels[1:]))
        coarsest = encoder_channels[-1]
        self.fill = nn.Sequential(nn.Linear(coarsest + position_dim, coarsest), nn.GELU(),
                                  nn.Linear(coarsest, coarsest))
        self.fuse = nn.ModuleList(nn.Conv3d(coarsest, coarsest, 3, padding=1) for _ in range(3))
        latent_channels = settings["latent_channels"]
        self.latent = nn.Conv3d(coarsest, latent_channels, 1)
        channels = (256, 128, 64, 32)
        self.decoder_input = nn.Conv3d(latent_channels, channels[0], 1)
        self.up = nn.ModuleList(nn.Conv3d(a, 8*b, 1) for a, b in zip(channels, channels[1:]))
        self.refine = nn.ModuleList(
            nn.Sequential(*(DenseBlock(c, expansion, kernel) for _ in range(depth)))
            for c, expansion, kernel, depth in zip(channels, (4, 4, 2, 2), (3, 3, 7, 7), (2, 4, 3, 2))
        )
        self.occupancy = nn.ModuleList(nn.Conv3d(c, 1, 1) for c in channels)
        self.splat_head = nn.Conv3d(channels[-1], settings["gaussians_per_voxel"] * 23, 1)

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
            features = pool_points(features, inverse, len(keys))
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
        for conv in self.fuse:
            dense = dense + F.gelu(conv(dense))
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

    def decode(self, latent, bounds):
        """给定米制工作区 [B,2,3]，解码米制 Gaussian 及四级占用 logits。"""
        validate_latent(latent, self.decoder_input.in_channels, self.sizes[-1])
        validate_decode_bounds(bounds, latent.shape[0])
        features = F.gelu(self.decoder_input(latent))
        occupancy = []
        for level, (refine, head) in enumerate(zip(self.refine, self.occupancy)):
            if level:
                features = F.gelu(pixel_shuffle_3d(self.up[level - 1](features), head.in_channels))
            features = refine(features)
            occupancy.append(head(features)[:, 0].to(head.weight.dtype))
        size = self.sizes[0]
        with torch.autocast(features.device.type, enabled=False):
            features = features.to(self.splat_head.weight.dtype)
            raw = self.splat_head(features).movedim(1, -1).unflatten(-1, (-1, 23))
        dtype = torch.promote_types(torch.float32, torch.promote_types(raw.dtype, bounds.dtype))
        bounds = bounds.to(device=raw.device, dtype=dtype)
        geometry = raw[..., :10].to(dtype)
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
        rotation = unit_vectors(geometry[..., 6:10])
        opacity = raw[..., 10].sigmoid()
        texture = raw[..., 11:].sigmoid().unflatten(-1, (2, 2, 3))
        return DecoderOutput(tuple(occupancy), GaussianGrid(center, scale, rotation, opacity, texture))
