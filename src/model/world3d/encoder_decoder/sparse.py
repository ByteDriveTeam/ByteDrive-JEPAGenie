"""在打包批次内搜索点邻域，并通过可复用规则表卷积固定稀疏体素。

模块: src/model/world3d/encoder_decoder/sparse.py
依赖: torch
读取配置: —
对外接口: voxel_coordinates, point_neighborhood, max_by_index, pool_points, PointBlock, SparseBlock, SparseDownsample
"""

from dataclasses import dataclass
from itertools import product
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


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


def max_by_index(features, index, count):
    """按体素索引计算逐通道最大值。"""
    return torch.full((count, features.shape[-1]), -torch.inf, device=features.device, dtype=features.dtype).scatter_reduce(
        0, index[:, None].expand_as(features), features, reduce="amax", include_self=False)


def pool_points(features, inverse, count):
    """按非空体素计算逐通道均值和最大值，并沿通道拼接。"""
    mean = mean_by_index(features, inverse, count)
    maximum = max_by_index(features, inverse, count)
    return torch.cat((mean, maximum), dim=-1)


_POINT_NEIGHBORS = 16
_POINT_PAIR_BUDGET = 2_097_152
_POINT_EDGE_BUDGET = 262144
_VOXEL_LOOKUP_BUDGET = 2_097_152
_SPARSE_DENSE_BUDGET = 67_108_864
_SPARSE_PAIR_BUDGET = 1_048_576
_POINT_VOXEL_SHELLS = tuple(
    tuple(offset for offset in product(range(-radius, radius + 1), repeat=3)
          if radius == 1 or max(map(abs, offset)) == radius)
    for radius in (1, 2, 3)
)


def _neighbor_voxels(coords, batches, offsets, lookup, size, shape):
    neighbors = coords[:, None] + offsets
    inside = ((neighbors >= 0) & (neighbors < shape)).all(-1)
    keys = flat_index(neighbors.clamp_min(0).minimum(shape - 1), size)
    return lookup[batches[:, None], keys].masked_fill(~inside, -1)


def _point_distances(positions, queries, candidates, valid):
    distances = (positions[queries, None] - positions[candidates]).square_().sum(-1)
    distances.masked_fill_(queries[:, None] == candidates, -1)
    return distances.masked_fill_(~valid, torch.inf)


def _coalesce_buckets(nonzero, pair_budget):
    # 在 CPU 上合并相邻非空小桶，减少小核发射次数并控制补齐膨胀。
    merged = []
    for idx, number, width in nonzero:
        if merged:
            prev_idxs, prev_n, prev_w = merged[-1]
            new_n = prev_n + number
            new_w = max(prev_w, width)
            old_cost = prev_n * prev_w + number * width
            new_cost = new_n * new_w
            if new_cost <= pair_budget and (new_cost <= old_cost * 1.25
                                            or min(prev_n * prev_w, number * width) < pair_budget // 8):
                merged[-1] = (prev_idxs + [idx], new_n, new_w)
                continue
        merged.append(([idx], number, width))
    return merged


def _candidate_groups(indices, counts, point_count, *, voxel_weights=None, point_voxels=None):
    # 点数相近的查询一起算，减少距离矩阵的补齐与核发射开销。
    if len(indices) <= 256:
        width = int(counts.max().item())
        if width > 0:
            yield indices, width
        return
    widths = [0, 16]
    while widths[-1] < point_count:
        widths.append(widths[-1] * 2)
    counts_contig = counts.contiguous()
    boundaries = counts.new_tensor(widths)
    if voxel_weights is not None:
        voxel_buckets = torch.bucketize(counts_contig, boundaries)
        sizes = counts.new_zeros(len(widths)).scatter_add_(0, voxel_buckets, voxel_weights)
        maxima = counts.new_zeros(len(widths)).scatter_reduce_(0, voxel_buckets, counts_contig, reduce="amax")
    else:
        buckets = torch.bucketize(counts_contig, boundaries)
        sizes = torch.bincount(buckets, minlength=len(widths))
        maxima = counts.new_zeros(len(widths)).scatter_reduce_(0, buckets, counts_contig, reduce="amax")
    specs = torch.stack((sizes, maxima), dim=-1).tolist()
    nonzero = [(idx, number, width) for idx, (number, width) in enumerate(specs) if number and width]
    if not nonzero:
        return
    if len(nonzero) == 1 and nonzero[0][1] == len(indices):
        yield indices, nonzero[0][2]
        return
    if voxel_weights is not None:
        buckets = voxel_buckets[point_voxels]
    groups = buckets.argsort().split([number for number, _ in specs])
    for idxs, _, width in _coalesce_buckets(nonzero, _POINT_PAIR_BUDGET):
        rows = groups[idxs[0]] if len(idxs) == 1 else torch.cat([groups[i] for i in idxs])
        yield indices[rows], width


def _merge_shell(positions, queries, width, neighbors, nb_counts, nb_ends, starts, order,
                 best_distances, best_ids):
    distances, ids = best_distances[queries], best_ids[queries]
    base = starts[neighbors] + nb_counts - nb_ends
    candidate_chunk = min(width, _POINT_PAIR_BUDGET)
    total = nb_ends[:, -1:]
    last_col = neighbors.shape[1] - 1
    for start in range(0, width, candidate_chunk):
        ranks = torch.arange(start, min(start + candidate_chunk, width), device=positions.device)
        ranks = ranks.expand(len(queries), -1).contiguous()
        columns = torch.searchsorted(nb_ends, ranks, right=True).clamp_max(last_col)
        valid = ranks < total
        # 在按体素排序的点列表中定位候选点。
        indices = ranks + base.gather(1, columns)
        candidates = order[indices.masked_fill_(~valid, 0)]
        values = _point_distances(positions, queries, candidates, valid)
        distances, nearest = torch.cat((distances, values), dim=-1).topk(
            _POINT_NEIGHBORS, dim=-1, largest=False, sorted=False)
        ids = torch.cat((ids, candidates), dim=-1).gather(-1, nearest)
    best_distances[queries] = distances
    best_ids[queries] = ids


def _outside_distance(positions, coords, shape, radius, voxel_scale=None):
    # 搜索立方体外的最近位置在仍有网格余量的一侧面上。
    lower, upper = coords - radius, coords + radius + 1
    lower_bound, upper_bound = lower, upper
    if voxel_scale is not None:
        lower_bound = lower * voxel_scale
        upper_bound = upper * voxel_scale
    left = (positions - lower_bound).clamp_min(0).masked_fill(lower <= 0, torch.inf)
    right = (upper_bound - positions).clamp_min(0).masked_fill(upper >= shape, torch.inf)
    return left.minimum(right).amin(-1).square()


def _normalize_voxel_scale(voxel_scale, batch_size, positions, *, validate=True):
    if voxel_scale is None:
        return None
    scale = torch.as_tensor(voxel_scale, device=positions.device, dtype=positions.dtype)
    if scale.shape == (3,):
        scale = scale.expand(batch_size, 3)
    elif scale.shape != (batch_size, 3):
        raise ValueError(f"voxel_scale 需要形状 (3,) 或 ({batch_size}, 3)，实际为 {tuple(scale.shape)}")
    if validate and not (torch.isfinite(scale).all() & (scale > 0).all()):
        raise ValueError("voxel_scale 必须有限且为正")
    return scale


@torch.no_grad()
def point_neighborhood(positions, keys, inverse, size, batch_size=1, voxel_scale=None, *, validate_scale=True):
    """在同一样本的 ±3 格内找最近的至多 16 点，返回 [N,16] 索引，空槽为 -1。"""
    scale = _normalize_voxel_scale(voxel_scale, batch_size, positions, validate=validate_scale)
    best_ids = inverse.new_full((len(positions), _POINT_NEIGHBORS), -1)
    if not len(positions):
        return best_ids
    best_distances = positions.new_full(best_ids.shape, torch.inf)
    order = inverse.argsort(stable=True)
    # 空体素和越界位置都指向最后一项，其点数为零。
    population = torch.bincount(inverse, minlength=len(keys) + 1)
    starts = population.cumsum(0) - population
    volume = math.prod(size)
    coords = grid_coordinates(keys % volume, size)
    batches = keys // volume
    shape = keys.new_tensor(size)
    lookup = keys.new_full((batch_size * volume,), -1)
    lookup[keys] = torch.arange(len(keys), device=keys.device)
    lookup = lookup.view(batch_size, volume)
    queries = torch.arange(len(positions), device=keys.device)
    for radius, shell in enumerate(_POINT_VOXEL_SHELLS, start=1):
        if not len(queries):
            break
        offsets = keys.new_tensor(shell)
        voxel_chunk = max(1, _VOXEL_LOOKUP_BUDGET // len(shell))
        if radius == 1:
            if len(keys) * len(shell) <= _VOXEL_LOOKUP_BUDGET:
                nb_all = _neighbor_voxels(coords, batches, offsets, lookup, size, shape)
                nb_counts_all = population[nb_all]
                nb_ends_all = nb_counts_all.cumsum(-1)
                voxel_totals = nb_ends_all[:, -1].contiguous()
                precomputed = True
            else:
                voxel_totals = torch.cat([
                    population[_neighbor_voxels(coords[part], batches[part], offsets, lookup, size, shape)].sum(-1)
                    for part in torch.arange(len(keys), device=keys.device).split(voxel_chunk)
                ])
                precomputed = False
            for group, width in _candidate_groups(
                    queries, voxel_totals, len(positions),
                    voxel_weights=population[:len(keys)], point_voxels=inverse):
                query_chunk = max(1, _POINT_PAIR_BUDGET // width)
                if not precomputed:
                    query_chunk = min(voxel_chunk, query_chunk)
                for part in group.split(query_chunk):
                    pv = inverse[part]
                    if precomputed:
                        nb, nbc, nbe = nb_all[pv], nb_counts_all[pv], nb_ends_all[pv]
                    else:
                        nb = _neighbor_voxels(coords[pv], batches[pv], offsets, lookup, size, shape)
                        nbc = population[nb]
                        nbe = nbc.cumsum(-1)
                    _merge_shell(positions, part, width, nb, nbc, nbe, starts, order,
                                 best_distances, best_ids)
        else:
            qv = inverse[queries]
            if len(queries) * len(shell) <= _VOXEL_LOOKUP_BUDGET:
                nb_all = _neighbor_voxels(coords[qv], batches[qv], offsets, lookup, size, shape)
                nb_counts_all = population[nb_all]
                nb_ends_all = nb_counts_all.cumsum(-1)
                counts = nb_ends_all[:, -1].contiguous()
                precomputed = True
            else:
                counts = torch.cat([
                    population[_neighbor_voxels(coords[part], batches[part], offsets, lookup, size, shape)].sum(-1)
                    for part in qv.split(voxel_chunk)
                ])
                precomputed = False
            local_ids = torch.arange(len(queries), device=keys.device)
            for group_local, width in _candidate_groups(local_ids, counts, len(positions)):
                query_chunk = max(1, _POINT_PAIR_BUDGET // width)
                if not precomputed:
                    query_chunk = min(voxel_chunk, query_chunk)
                for part_local in group_local.split(query_chunk):
                    part = queries[part_local]
                    if precomputed:
                        nb, nbc, nbe = nb_all[part_local], nb_counts_all[part_local], nb_ends_all[part_local]
                    else:
                        pv = qv[part_local]
                        nb = _neighbor_voxels(coords[pv], batches[pv], offsets, lookup, size, shape)
                        nbc = population[nb]
                        nbe = nbc.cumsum(-1)
                    _merge_shell(positions, part, width, nb, nbc, nbe, starts, order,
                                 best_distances, best_ids)
        if radius < len(_POINT_VOXEL_SHELLS):
            query_voxels = inverse[queries]
            query_scale = None if scale is None else scale[batches[query_voxels]]
            limit = _outside_distance(positions[queries], coords[query_voxels], shape, radius, query_scale)
            queries = queries[best_distances[queries].amax(-1) >= limit]
    return best_ids.masked_fill_(~best_distances.isfinite(), -1)


class PointBlock(nn.Module):
    """用最短体素边长单位的各向同性相对坐标产生逐通道权重，再做逐点通道混合。"""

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

    def _aggregate(self, features, positions, neighbors, start):
        valid = neighbors >= 0
        target = torch.arange(start, start + len(neighbors), device=neighbors.device)[:, None]
        source = torch.where(valid, neighbors, target)
        delta = positions[source] - positions[target]
        weighted = features[source] * self.kernel(delta)
        return weighted.masked_fill_(~valid[..., None], 0).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)

    def forward(self, features, positions, neighbors):
        chunk = _POINT_EDGE_BUDGET // _POINT_NEIGHBORS
        recompute = self.training and torch.is_grad_enabled()
        parts = []
        for start in range(0, len(features), chunk):
            args = (features, positions, neighbors[start:start + chunk], start)
            if recompute:
                part = checkpoint(self._aggregate, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                part = self._aggregate(*args)
            parts.append(part)
        aggregate = torch.cat(parts)
        return features + self.mix(aggregate)


@dataclass(frozen=True)
class _DenseRulebook:
    keys: torch.Tensor
    size: tuple
    batch_size: int
    batches: torch.Tensor
    voxels: torch.Tensor


@dataclass(frozen=True)
class _SparseRulebook:
    chunk_size: int
    chunks: tuple


class SparseBlock(nn.Module):
    """在固定有效坐标上实现等价于零填充的深度卷积。"""

    def __init__(self, channels, expansion, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        radius = kernel_size // 2
        self.register_buffer("offsets", torch.tensor(tuple(product(range(-radius, radius + 1), repeat=3))),
                             persistent=False)
        self.kernel = nn.Parameter(torch.empty(len(self.offsets), channels))
        bound = 1 / math.sqrt(len(self.offsets))
        nn.init.uniform_(self.kernel, -bound, bound)
        self.mix = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, channels * expansion),
                                 nn.GELU(), nn.Linear(channels * expansion, channels))

    @torch.no_grad()
    def build_rulebook(self, keys, size, batch_size=1):
        """常规网格直接返回零同步稠密描述符；超大网格退回分块稀疏规则表。"""
        volume = math.prod(size)
        if batch_size * volume * self.kernel.shape[1] <= _SPARSE_DENSE_BUDGET:
            return _DenseRulebook(keys, tuple(size), batch_size, keys // volume, keys % volume)
        lookup = keys.new_full((batch_size * volume,), -1)
        lookup[keys] = torch.arange(len(keys), device=keys.device)
        lookup = lookup.view(batch_size, volume)
        coords = grid_coordinates(keys % volume, size)
        batches = keys // volume
        shape = keys.new_tensor(size)
        chunk_size = max(1, _SPARSE_PAIR_BUDGET // len(self.offsets))
        chunks = []
        for positions, ids in zip(coords.split(chunk_size), batches.split(chunk_size), strict=True):
            indices = _neighbor_voxels(positions, ids, self.offsets, lookup, size, shape)
            row, offset = torch.where(indices >= 0)
            chunks.append((indices[row, offset], row, offset))
        return _SparseRulebook(chunk_size, tuple(chunks))

    def _dense_depthwise(self, features, rulebook):
        channels = features.shape[1]
        volume = math.prod(rulebook.size)
        dense = features.new_zeros((rulebook.batch_size * volume, channels)).index_copy(
            0, rulebook.keys, features)
        dense = dense.view(rulebook.batch_size, *rulebook.size, channels).movedim(-1, 1)
        weight = self.kernel.T.reshape(channels, 1, self.kernel_size, self.kernel_size, self.kernel_size)
        spatial = F.conv3d(dense, weight, padding=self.kernel_size // 2, groups=channels)
        channels_last = spatial.movedim(1, -1)
        if channels_last.is_contiguous():
            return channels_last.view(-1, channels)[rulebook.keys]
        return spatial.flatten(2)[rulebook.batches, :, rulebook.voxels]

    def forward(self, features, keys=None, size=None, batch_size=1, *, rulebook=None):
        if not len(features):
            return features + self.mix(features)
        if rulebook is None:
            rulebook = self.build_rulebook(keys, size, batch_size)
        if isinstance(rulebook, _DenseRulebook):
            spatial = self._dense_depthwise(features, rulebook)
        else:
            parts = []
            for chunk, (source, destination, offset) in zip(features.split(rulebook.chunk_size), rulebook.chunks,
                                                            strict=True):
                contributions = features[source] * self.kernel[offset]
                parts.append(contributions.new_zeros(chunk.shape).index_add(0, destination, contributions))
            spatial = torch.cat(parts)
        return features + self.mix(spatial)


class SparseDownsample(nn.Module):
    """用核与步长均为 2 的稀疏卷积生成非空父体素。"""

    def __init__(self, input_channels, output_channels):
        super().__init__()
        self.projections = nn.Parameter(torch.empty(8, output_channels, input_channels))
        nn.init.uniform_(self.projections, -1 / math.sqrt(8 * input_channels),
                         1 / math.sqrt(8 * input_channels))
        self.norm = nn.LayerNorm(output_channels)

    def forward(self, features, keys, size):
        volume = math.prod(size)
        coordinates = grid_coordinates(keys % volume, size)
        parent_size = tuple(axis // 2 for axis in size)
        parent_keys = keys // volume * math.prod(parent_size) + flat_index(coordinates // 2, parent_size)
        parents, inverse = parent_keys.unique(sorted=True, return_inverse=True)
        offsets = flat_index(coordinates % 2, (2, 2, 2))
        slots = features.new_zeros((len(parents) * 8, features.shape[1])).index_copy(
            0, inverse * 8 + offsets, features).view(len(parents), 8 * features.shape[1])
        weight = self.projections.permute(1, 0, 2).reshape(self.projections.shape[1], -1)
        pooled = F.linear(slots, weight)
        return self.norm(pooled), parents
