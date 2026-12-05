"""在非空点和体素上做局部卷积及稀疏降采样。

模块: src/model/world3d/encoder_decoder/sparse.py
依赖: torch
读取配置: —
对外接口: voxel_coordinates, point_neighborhood, PointBlock, SparseBlock, SparseDownsample
"""

from itertools import product
import math

import torch
from torch import nn
from torch.nn import functional as F


def voxel_coordinates(xyz, size):
    """相同的坐标映射供 Encoder 和监督使用，右边界属于最后一格。"""
    shape = xyz.new_tensor(size)
    return ((xyz + 1) * shape / 2).floor().long().clamp_min(0).minimum(shape.long() - 1)


def flat_index(coords, size):
    return (coords[..., 0] * size[1] + coords[..., 1]) * size[2] + coords[..., 2]


def grid_coordinates(keys, size):
    return torch.stack((keys // (size[1] * size[2]), keys // size[2] % size[1],
                        keys % size[2]), dim=-1)


def mean_by_index(features, index, count):
    population = torch.bincount(index, minlength=count).to(features.dtype)
    sums = features.new_zeros((count, features.shape[-1])).index_add(0, index, features)
    return sums / population[:, None].clamp_min(1)


def point_neighborhood(local, inverse, count):
    """按同体素点数分组，复用最近邻索引并限制成对距离的临时内存。"""
    order = inverse.argsort(stable=True)
    population = torch.bincount(inverse, minlength=count)
    starts = population.cumsum(0) - population
    source, target = [], []
    for number in population.unique().tolist():
        groups = starts[population == number]
        for part in groups.split(max(1, 262144 // (number * number))):
            indices = order[part[:, None] + torch.arange(number, device=local.device)]
            sites = local[indices]
            squared = sites.square().sum(-1)
            chunk = max(1, 262144 // (number * len(part)))
            for start in range(0, number, chunk):
                query = sites[:, start:start + chunk]
                query_ids = indices[:, start:start + chunk]
                distances = (squared[:, start:start + chunk, None] + squared[:, None]
                             - 2 * (query @ sites.transpose(1, 2)))
                # 重合点和距离平局也必须保留查询点自身。
                distances.scatter_(2, torch.arange(start, start + query.shape[1], device=local.device)
                                   .expand(len(part), -1).unsqueeze(-1), -1)
                nearest = distances.topk(min(16, number), dim=-1, largest=False).indices
                source.append(indices.gather(1, nearest.flatten(1)).flatten())
                target.append(query_ids[..., None].expand_as(nearest).flatten())
    return torch.cat(source), torch.cat(target)


class PointBlock(nn.Module):
    """用体素内相对坐标产生逐通道卷积权重，再做逐点通道混合。"""

    def __init__(self, channels):
        super().__init__()
        hidden = 2 * channels
        projection = nn.Linear(hidden, channels)
        # 初始空间权重为零，首层仍提供可训练的坐标基底。
        nn.init.zeros_(projection.weight)
        nn.init.zeros_(projection.bias)
        self.kernel = nn.Sequential(nn.Linear(3, hidden), nn.GELU(), projection, nn.Tanh())
        self.mix = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, hidden), nn.GELU(),
                                 nn.Linear(hidden, channels))

    def forward(self, features, source, target, delta):
        aggregate = mean_by_index(features[source] * self.kernel(delta), target, len(features))
        return features + self.mix(aggregate)


class SparseBlock(nn.Module):
    """在固定有效坐标上实现等价于零填充的深度卷积。"""

    def __init__(self, channels, expansion, kernel_size):
        super().__init__()
        radius = kernel_size // 2
        self.register_buffer("offsets", torch.tensor(tuple(product(range(-radius, radius + 1), repeat=3))),
                             persistent=False)
        self.kernel = nn.Parameter(torch.empty(len(self.offsets), channels))
        bound = 1 / math.sqrt(len(self.offsets))
        nn.init.uniform_(self.kernel, -bound, bound)
        self.mix = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, channels * expansion),
                                 nn.GELU(), nn.Linear(channels * expansion, channels))

    def forward(self, features, keys, size):
        lookup = keys.new_full((math.prod(size),), -1)
        lookup[keys] = torch.arange(len(keys), device=keys.device)
        coords = grid_coordinates(keys, size)
        shape = keys.new_tensor(size)
        parts = []
        for positions in coords.split(512):
            neighbors = positions[:, None, :] + self.offsets
            inside = ((neighbors >= 0) & (neighbors < shape)).all(-1)
            indices = lookup[flat_index(neighbors.clamp_min(0).minimum(shape - 1), size)]
            row, offset = torch.where(inside & (indices >= 0))
            contributions = features[indices[row, offset]] * self.kernel[offset]
            parts.append(features.new_zeros((len(positions), features.shape[-1])).index_add(
                0, row, contributions))
        return features + self.mix(torch.cat(parts))


class SparseDownsample(nn.Module):
    """用核与步长均为 2 的稀疏卷积生成非空父体素。"""

    def __init__(self, input_channels, output_channels):
        super().__init__()
        self.projections = nn.Parameter(torch.empty(8, output_channels, input_channels))
        nn.init.uniform_(self.projections, -1 / math.sqrt(8 * input_channels),
                         1 / math.sqrt(8 * input_channels))
        self.norm = nn.LayerNorm(output_channels)

    def forward(self, features, keys, size):
        coordinates = grid_coordinates(keys, size)
        parents, inverse = flat_index(coordinates // 2, tuple(axis // 2 for axis in size)).unique(
            sorted=True, return_inverse=True)
        offsets = flat_index(coordinates % 2, (2, 2, 2))
        pooled = features.new_zeros((len(parents), self.projections.shape[1]))
        for number, weights in enumerate(self.projections):
            selected = offsets == number
            pooled = pooled.index_add(0, inverse[selected], F.linear(features[selected], weights))
        return self.norm(pooled), parents
