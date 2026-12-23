"""将打包批次点云按 3D 空间填充曲线序列化并执行局部注意力与稀疏体素卷积。

模块: src/model/world3d/encoder_decoder/sparse.py
依赖: torch, .checks, .point_qk_cuda（可选 Triton CUDA 后端）, .sparse_cuda（可选 Triton CUDA 后端）
读取配置: —
对外接口: RMSNorm, POINT_PATCH_SIZE, LOCAL_GEOM_DIM, SerializedOrder, SerializedPoints, voxel_coordinates, flat_index, grid_coordinates, mean_by_index, max_by_index, pool_points, morton_code_3d, serialize_points, local_geometry_features, SerializedPointBlock, SparseBlock, SparseDownsample
"""

from dataclasses import dataclass
from itertools import product
import math

import torch
from torch import nn
from torch.nn import functional as F

from .checks import supports_triton_cuda


def voxel_coordinates(xyz, size):
    """相同的坐标映射供 Encoder 和监督使用，右边界属于最后一格。"""
    coord_dtype = torch.promote_types(torch.float32, xyz.dtype)
    shape = xyz.new_tensor(size, dtype=coord_dtype)
    return ((xyz.to(coord_dtype) + 1) * (shape / 2)).floor().long().clamp_min(0).minimum(shape.long() - 1)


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


POINT_PATCH_SIZE = 32
LOCAL_GEOM_DIM = 10
_MORTON_SUB_RESOLUTION = 4.0
_MORTON_MAX_COORD = 65500
_MORTON_SHIFT = 21
_LOCAL_GEOM_EPS = 1e-4
_SPARSE_DENSE_BUDGET = 67_108_864
_SPARSE_PAIR_BUDGET = 1_048_576


class RMSNorm(nn.Module):
    """沿末轴以 FP32 累加执行带可学习缩放的 RMSNorm。"""

    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.eps = eps

    def forward(self, values):
        return F.rms_norm(values.float(), (values.shape[-1],), self.weight.float(), eps=self.eps).to(values.dtype)


@dataclass(frozen=True)
class SerializedOrder:
    """单一空间填充曲线序列下的块内聚集、还原索引及各向同性几何。"""

    gather: torch.Tensor
    scatter: torch.Tensor
    positions: torch.Tensor
    sq_distances: torch.Tensor


@dataclass(frozen=True)
class SerializedPoints:
    """打包点云在双序空间填充曲线下的分块表示。"""

    orders: tuple
    valid_mask: torch.Tensor
    patch_size: int
    num_patches: int


def _part1by2(values):
    values = values & 0xFFFF
    values = (values | (values << 16)) & 0x00000000FF0000FF
    values = (values | (values << 8)) & 0x000000F00F00F00F
    values = (values | (values << 4)) & 0x00000C30C30C30C3
    values = (values | (values << 2)) & 0x0000249249249249
    return values


def morton_code_3d(coords):
    """将非负整数 3D 坐标 [...,3] 交错编码为 48 位 int64 莫顿码。"""
    x, y, z = coords.to(torch.int64).unbind(-1)
    return _part1by2(x) | (_part1by2(y) << 1) | (_part1by2(z) << 2)


def serialize_points(positions, batch, lengths, patch_size=POINT_PATCH_SIZE):
    """按双序 3D 莫顿曲线将变长批次点云逐样本独立补齐并分块。"""
    if patch_size < 1:
        raise ValueError(f"patch_size 必须为正整数，实际为 {patch_size}")
    device = positions.device
    coord_dtype = torch.promote_types(torch.float32, positions.dtype)
    if not len(positions):
        empty_idx = batch.new_empty(0, dtype=torch.long)
        empty_pos = positions.new_empty((0, patch_size, 3), dtype=coord_dtype)
        empty_dist = positions.new_empty((0, patch_size, patch_size), dtype=coord_dtype)
        empty_order = SerializedOrder(empty_idx, empty_idx, empty_pos, empty_dist)
        return SerializedPoints((empty_order, empty_order),
                                torch.empty((0, patch_size), device=device, dtype=torch.bool),
                                patch_size, 0)
    patches_per_sample = [(n + patch_size - 1) // patch_size for n in lengths]
    num_patches = sum(patches_per_sample)
    point_starts = [0]
    slot_starts = [0]
    for n, mp in zip(lengths, patches_per_sample, strict=True):
        point_starts.append(point_starts[-1] + n)
        slot_starts.append(slot_starts[-1] + mp * patch_size)
    slot_shift = batch.new_tensor([s - p for s, p in zip(slot_starts[:-1], point_starts[:-1], strict=True)],
                                  dtype=torch.long)
    slot_for_rank = torch.arange(len(positions), device=device, dtype=torch.long) + slot_shift[batch]
    total_slots = num_patches * patch_size
    valid_flat = torch.zeros(total_slots, device=device, dtype=torch.bool)
    valid_flat[slot_for_rank] = True
    valid_mask = valid_flat.view(num_patches, patch_size)
    with torch.autocast(device.type, enabled=False):
        pos = positions.to(coord_dtype)
        with torch.no_grad():
            quant = (pos * _MORTON_SUB_RESOLUTION).floor().long().clamp(0, _MORTON_MAX_COORD)
            qx, qy, qz = quant.unbind(-1)
            batch_prefix = batch.to(torch.int64) << 48
            codes = (
                batch_prefix | morton_code_3d(torch.stack((qx, qy, qz), dim=-1)),
                batch_prefix | morton_code_3d(torch.stack((qy + _MORTON_SHIFT, qz + _MORTON_SHIFT, qx + _MORTON_SHIFT),
                                                          dim=-1)),
            )
        orders = []
        for code in codes:
            with torch.no_grad():
                order = code.argsort(stable=True)
                gather = torch.zeros(total_slots, device=device, dtype=torch.long)
                gather[slot_for_rank] = order
                scatter = torch.empty(len(positions), device=device, dtype=torch.long)
                scatter[order] = slot_for_rank
            pos_patch = pos[gather].view(num_patches, patch_size, 3)
            # 补齐槽复制块首有效点坐标，保证广播距离有限且恒不越界。
            pos_patch = torch.where(valid_mask[..., None], pos_patch, pos_patch[:, :1])
            sq_dist = (pos_patch[:, :, None] - pos_patch[:, None, :]).square().sum(-1)
            orders.append(SerializedOrder(gather, scatter, pos_patch, sq_dist))
    return SerializedPoints(tuple(orders), valid_mask, patch_size, num_patches)


def _outer6(vectors):
    vx, vy, vz = vectors.unbind(-1)
    return torch.stack((vx * vx, vy * vy, vz * vz, vx * vy, vx * vz, vy * vz), dim=-1)


def local_geometry_features(serialized, sigma=1.0):
    """基于双序块内高斯加权一/二阶矩提取 10 维无特征分解局部几何描述。"""
    if not serialized.num_patches:
        return serialized.orders[0].positions.new_empty((0, LOCAL_GEOM_DIM))
    device = serialized.valid_mask.device
    with torch.autocast(device.type, enabled=False):
        inv_two_var = 1.0 / (2.0 * sigma * sigma)
        valid = serialized.valid_mask[:, None, :]
        flat_slots = serialized.num_patches * serialized.patch_size
        offsets, covs, sums = [], [], []
        for order in serialized.orders:
            raw_w = (-inv_two_var * order.sq_distances).exp() * valid
            weight_sum = raw_w.sum(dim=-1, keepdim=True).clamp_min(1.0)
            weights = raw_w / weight_sum
            p_rel = order.positions - order.positions.mean(dim=1, keepdim=True)
            moments = torch.bmm(weights, torch.cat((p_rel, _outer6(p_rel)), dim=-1))
            mu_rel, second_moment = moments.split((3, 6), dim=-1)
            offset_k = (p_rel - mu_rel).reshape(flat_slots, 3)[order.scatter]
            cov6_k = (second_moment - _outer6(mu_rel)).reshape(flat_slots, 6)[order.scatter]
            sum_k = weight_sum.reshape(flat_slots, 1)[order.scatter]
            offsets.append(offset_k)
            covs.append(cov6_k)
            sums.append(sum_k)
        total = (sums[0] + sums[1]).clamp_min(1.0)
        w0 = sums[0] / total
        w1 = 1.0 - w0
        offset = w0 * offsets[0] + w1 * offsets[1]
        cov6 = w0 * (covs[0] + _outer6(offset - offsets[0])) + w1 * (covs[1] + _outer6(offset - offsets[1]))
        trace = (cov6[..., 0] + cov6[..., 1] + cov6[..., 2]).clamp_min(0.0)
        norm_cov6 = cov6 / (trace[..., None] + _LOCAL_GEOM_EPS)
        log_scale = torch.log1p(trace)[..., None]
        return torch.cat((offset, norm_cov6, log_scale), dim=-1)


class SerializedPointBlock(nn.Module):
    """在序列化局部窗口内执行 QK-Norm、3D 连续 RoPE 与多尺度高斯衰减注意力。"""

    def __init__(self, channels, heads, *, qk_backend="torch"):
        super().__init__()
        if channels % heads or channels // heads < 6:
            raise ValueError(f"SerializedPointBlock 要求 channels 可被 heads 整除且每头至少 6 维: {channels}, {heads}")
        self.channels = channels
        self.heads = heads
        self.head_dim = channels // heads
        self.qk_backend = qk_backend
        self.attn_norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * channels, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = RMSNorm(self.head_dim, eps=1e-6)
        self.proj = nn.Linear(channels, channels)
        self.ffn_norm = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(nn.Linear(channels, 2 * channels), nn.GELU(),
                                 nn.Linear(2 * channels, channels))
        if heads == 2:
            rope_freq = torch.tensor((math.pi, math.pi / 3), dtype=torch.float32)
            sigma = torch.tensor((0.75, 2.0), dtype=torch.float32)
        elif heads == 4:
            rope_freq = torch.tensor((2 * math.pi, math.pi, math.pi / 2, math.pi / 4), dtype=torch.float32)
            sigma = torch.tensor((0.5, 1.0, 2.0, 4.0), dtype=torch.float32)
        else:
            exponents = torch.arange(heads, dtype=torch.float32)
            rope_freq = 2 * math.pi / (2.0 ** exponents)
            sigma = 0.5 * (2.0 ** exponents)
        self.register_buffer("rope_freq", rope_freq.view(1, heads, 1, 1), persistent=False)
        self.register_buffer("decay_slopes", (1.0 / (2.0 * sigma * sigma)).view(1, heads, 1, 1),
                             persistent=False)

    def _apply_rope_3d(self, values, positions):
        with torch.autocast(values.device.type, enabled=False):
            phase = positions[:, None, :, :].float() * self.rope_freq
            cosine = phase.cos().to(values.dtype)
            sine = phase.sin().to(values.dtype)
        real, imag = values[..., :6].unflatten(-1, (3, 2)).unbind(-1)
        rotated = torch.stack((real * cosine - imag * sine, real * sine + imag * cosine), dim=-1).flatten(-2)
        return torch.cat((rotated, values[..., 6:]), dim=-1) if self.head_dim > 6 else rotated

    def _normalize_rotate_qk(self, q, k, positions):
        if (self.qk_backend == "triton" and self.head_dim == 8 and q.dtype in (torch.float32, torch.float16, torch.bfloat16)
                and not positions.requires_grad and not self.rope_freq.requires_grad and self.q_norm.eps == self.k_norm.eps
                and supports_triton_cuda(q.device)):
            from .point_qk_cuda import normalize_rotate_qk

            return normalize_rotate_qk(
                q, k, self.q_norm.weight, self.k_norm.weight, positions, self.rope_freq, self.q_norm.eps,
            )
        q = self._apply_rope_3d(self.q_norm(q).transpose(1, 2), positions)
        k = self._apply_rope_3d(self.k_norm(k).transpose(1, 2), positions)
        return q, k

    def forward(self, features, serialized, order_index=0):
        if not len(features):
            return features
        order = serialized.orders[order_index]
        num_patches, patch_size = serialized.num_patches, serialized.patch_size
        valid = serialized.valid_mask
        # 清零补齐槽，避免 gather 索引 0 把补齐槽梯度回传给 features[0]。
        x = features[order.gather].view(num_patches, patch_size, self.channels) * valid[..., None].to(features.dtype)
        q, k, v = self.qkv(self.attn_norm(x)).unflatten(-1, (3, self.heads, self.head_dim)).unbind(2)
        q, k = self._normalize_rotate_qk(q, k, order.positions)
        v = v.transpose(1, 2)
        with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
            bias = (-self.decay_slopes * order.sq_distances[:, None].float()).masked_fill(
                ~valid[:, None, None, :], -torch.inf)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        x = x + self.proj(attn.transpose(1, 2).reshape(num_patches, patch_size, self.channels))
        x = x + self.ffn(self.ffn_norm(x))
        return x.reshape(num_patches * patch_size, self.channels)[order.scatter]


def _neighbor_voxels(coords, batches, offsets, lookup, size, shape):
    neighbors = coords[:, None] + offsets
    inside = ((neighbors >= 0) & (neighbors < shape)).all(-1)
    keys = flat_index(neighbors.clamp_min(0).minimum(shape - 1), size)
    return lookup[batches[:, None], keys].masked_fill(~inside, -1)


@dataclass(frozen=True)
class _DenseRulebook:
    keys: torch.Tensor
    size: tuple
    batch_size: int
    batches: torch.Tensor
    voxels: torch.Tensor


@dataclass(frozen=True)
class _ActiveVoxelRulebook(_DenseRulebook):
    active_keys: torch.Tensor
    lookup: torch.Tensor


def _active_rulebook(rulebook):
    keys = rulebook.keys
    lookup = torch.full((rulebook.batch_size * math.prod(rulebook.size),), -1, device=keys.device, dtype=torch.int32)
    lookup[keys] = torch.arange(len(keys), device=keys.device, dtype=torch.int32)
    return _ActiveVoxelRulebook(rulebook.keys, rulebook.size, rulebook.batch_size, rulebook.batches,
                                rulebook.voxels, keys.to(torch.int32), lookup)


@dataclass(frozen=True)
class _SparseRulebook:
    chunk_size: int
    chunks: tuple


class SparseBlock(nn.Module):
    """在固定有效坐标上实现等价于零填充的深度卷积。"""

    def __init__(self, channels, expansion, kernel_size, *, backend="torch"):
        super().__init__()
        self.kernel_size = kernel_size
        self.backend = backend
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
        """为同一级体素构造可复用的卷积索引。"""
        volume = math.prod(size)
        if batch_size * volume * self.kernel.shape[1] <= _SPARSE_DENSE_BUDGET:
            dense = _DenseRulebook(keys, tuple(size), batch_size, keys // volume, keys % volume)
            if (self.backend == "triton" and len(keys) and self.kernel_size in (3, 7)
                    and self.kernel.dtype in (torch.float32, torch.float16, torch.bfloat16)
                    and supports_triton_cuda(keys.device)):
                return _active_rulebook(dense)
            return dense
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
        if (isinstance(rulebook, _ActiveVoxelRulebook)
                and features.dtype in (torch.float32, torch.float16, torch.bfloat16)):
            from .sparse_cuda import active_depthwise

            spatial = active_depthwise(features, self.kernel, rulebook, self.kernel_size)
        elif isinstance(rulebook, _DenseRulebook):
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
