"""在非空点和体素上做局部卷积及稀疏降采样。

模块: src/model/world3d/encoder_decoder/sparse.py
依赖: torch
读取配置: —
对外接口: voxel_coordinates, point_neighborhood, pool_points, PointBlock, SparseBlock, SparseDownsample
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


def pool_points(features, inverse, count):
    """按非空体素计算逐通道均值和最大值，并沿通道拼接。"""
    mean = mean_by_index(features, inverse, count)
    maximum = torch.full_like(mean, -torch.inf).scatter_reduce(
        0, inverse[:, None].expand_as(features), features, reduce="amax", include_self=False)
    return torch.cat((mean, maximum), dim=-1)


_POINT_NEIGHBORS = 16
_POINT_PAIR_BUDGET = 262144
_POINT_VOXEL_OFFSETS = tuple(product(range(-3, 4), repeat=3))


def _neighbor_voxels(coords, offsets, lookup, size, shape):
    neighbors = coords[:, None] + offsets
    inside = ((neighbors >= 0) & (neighbors < shape)).all(-1)
    keys = flat_index(neighbors.clamp_min(0).minimum(shape - 1), size)
    return lookup[keys].masked_fill(~inside, -1)


def _nearby_points(positions, order, queries, neighbors, population, starts, width):
    counts = population[neighbors]
    ends = counts.cumsum(-1)
    candidate_chunk = min(width, _POINT_PAIR_BUDGET // len(queries))
    query_chunk = _POINT_PAIR_BUDGET // (len(queries) * candidate_chunk)
    for query in queries.split(query_chunk, dim=1):
        sites = positions[query]
        best_distances, best_ids = None, None
        for start in range(0, width, candidate_chunk):
            ranks = torch.arange(start, min(start + candidate_chunk, width), device=positions.device)
            ranks = ranks.expand(len(query), -1).contiguous()
            columns = torch.searchsorted(ends, ranks, right=True).clamp_max(neighbors.shape[1] - 1)
            valid = ranks < ends[:, -1:]
            # 在体素的排序点列表中定位候选点，末尾补齐位置只用于对齐批次。
            indices = ranks - ends.gather(1, columns) + counts.gather(1, columns)
            indices += starts[neighbors.gather(1, columns)]
            candidates = order[indices.masked_fill(~valid, 0)]
            distances = (sites[:, :, None] - positions[candidates][:, None]).square_().sum(-1)
            distances.masked_fill_(query[:, :, None] == candidates[:, None], -1)
            distances.masked_fill_(~valid[:, None], torch.inf)
            ids = candidates[:, None].expand_as(distances)
            if best_distances is not None:
                distances = torch.cat((best_distances, distances), dim=-1)
                ids = torch.cat((best_ids, ids), dim=-1)
            best_distances, nearest = distances.topk(min(_POINT_NEIGHBORS, distances.shape[-1]),
                                                     dim=-1, largest=False, sorted=False)
            best_ids = ids.gather(-1, nearest)
        targets = query[..., None].expand_as(best_ids)
        if width == _POINT_NEIGHBORS:
            valid = best_distances.isfinite()
            yield best_ids[valid], targets[valid]
        else:
            yield best_ids.flatten(), targets.reshape(-1)


@torch.no_grad()
def point_neighborhood(positions, keys, inverse, size):
    """在每点所属体素的 ±3 格内，按体素单位距离找最近的至多 16 点。"""
    if not len(positions):
        return inverse, inverse
    order = inverse.argsort(stable=True)
    # 空体素和越界位置都指向最后一项，其点数为零。
    population = torch.bincount(inverse, minlength=len(keys) + 1)
    starts = population.cumsum(0) - population
    coords = grid_coordinates(keys, size)
    shape = keys.new_tensor(size)
    lookup = keys.new_full((math.prod(size),), -1)
    lookup[keys] = torch.arange(len(keys), device=keys.device)
    offsets = keys.new_tensor(_POINT_VOXEL_OFFSETS)
    candidate_counts = torch.cat([
        population[_neighbor_voxels(part, offsets, lookup, size, shape)].sum(-1)
        for part in coords.split(256)
    ])
    widths = [2**n for n in range(4, max(4, (len(positions) - 1).bit_length()) + 1)]
    buckets = torch.bucketize(candidate_counts, keys.new_tensor(widths))
    shapes, groups, counts = torch.stack((population[:-1], buckets), dim=-1).unique(
        dim=0, return_inverse=True, return_counts=True)
    specs = torch.cat((shapes, counts[:, None]), dim=-1).tolist()
    members = groups.argsort().split([count for _, _, count in specs])
    source, target = [], []
    for (number, bucket, _), rows in zip(specs, members, strict=True):
        width = widths[bucket]
        part_size = min(256, max(1, _POINT_PAIR_BUDGET // (number * width)))
        for part in rows.split(part_size):
            neighbors = _neighbor_voxels(coords[part], offsets, lookup, size, shape)
            queries = order[starts[part, None] + torch.arange(number, device=keys.device)]
            for sources, targets in _nearby_points(positions, order, queries, neighbors, population, starts, width):
                source.append(sources)
                target.append(targets)
    return torch.cat(source), torch.cat(target)


class PointBlock(nn.Module):
    """用体素单位的相对坐标产生逐通道权重，再做逐点通道混合。"""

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
