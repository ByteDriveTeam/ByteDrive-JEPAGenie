"""按逐帧相机标定从三个 DINO 特征面执行可变形采样。

模块: robotic_vision/attention.py
依赖: torch, .attention_cuda（可选 Triton CUDA 后端）, .attention_sampling_cuda（可选 Triton CUDA 后端）
读取配置: model.channels, model.offset_fractions, model.attention_backend
对外接口: DINO_FEATURE_STRIDE, project_centers, CalibratedAttention, FP32LayerNorm
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

DINO_FEATURE_STRIDE = 16


def project_centers(grid, K, view, near_far, bounds):
    """返回原图像素坐标、相机深度有效掩码和每个相机到体素的几何编码。"""
    with torch.autocast(grid.device.type, enabled=False):
        lower, upper = bounds.float().unbind(dim=1)
        xyz = torch.lerp(lower[:, None], upper[:, None], grid.float())
        transform = view.float()
        rotation, translation = transform[..., :3, :3], transform[..., :3, 3]
        camera = torch.einsum("bvij,bnj->bvni", rotation, xyz) + translation.unsqueeze(-2)
        pixels = torch.einsum("bvij,bvnj->bvni", K.float(), camera)
        depth = camera[..., 2]
        near, far = near_far.float().unsqueeze(-2).unbind(-1)
        valid = (depth >= near) & (depth <= far) & (depth > 0)
        divisor = torch.where(valid, pixels[..., 2], 1.0)
        origin = -(rotation.transpose(-1, -2) @ translation.unsqueeze(-1)).squeeze(-1)
        workspace_center = ((lower + upper) * 0.5).unsqueeze(1)
        diameter = (upper - lower).norm(dim=-1, keepdim=True).unsqueeze(1).clamp_min(1e-6)
        pose = torch.cat(((origin - workspace_center) / diameter, rotation[..., 0, :], rotation[..., 2, :]), dim=-1)
        ray = F.normalize(xyz.unsqueeze(1) - origin.unsqueeze(-2), dim=-1, eps=1e-6)
        near, far = near.clamp_min(1e-6), far.clamp_min(1e-6)
        depth_span = (far / near).log().clamp_min(1e-6)
        log_depth = ((depth.clamp_min(near) / near).log() / depth_span).clamp_max(1)
        geometry = torch.cat((pose.unsqueeze(-2).expand(-1, -1, xyz.shape[1], -1), ray,
                              log_depth.unsqueeze(-1)), dim=-1)
        return pixels[..., :2] / divisor.unsqueeze(-1), valid, geometry


class FP32LayerNorm(nn.LayerNorm):
    """以 FP32 计算归一化和仿射变换，返回输入 dtype。"""

    def forward(self, values):
        with torch.autocast(values.device.type, enabled=False):
            weight = None if self.weight is None else self.weight.float()
            bias = None if self.bias is None else self.bias.float()
            normalized = F.layer_norm(values.float(), self.normalized_shape, weight, bias, self.eps)
        return normalized.to(values.dtype)


def _sample_values(field, grid, batch, views, heads, count, points):
    sampled = F.grid_sample(field.float(), grid.reshape(batch * views * heads, count, points, 2),
                            align_corners=False)
    return sampled.view(batch, views, heads, field.shape[1], count, points)


def _attention_weights(keys, bias_query, weights, valid, bias_dim):
    bias = (keys * bias_query.float().unsqueeze(-1)).sum(dim=3) / math.sqrt(bias_dim)
    mask = valid.permute(0, 2, 3, 1, 4)
    weights = weights.float().permute(0, 3, 1, 2, 4) + bias.permute(0, 2, 3, 1, 4)
    weights = weights.masked_fill(~mask, -torch.inf).masked_fill(~mask.any((-1, -2), keepdim=True), 0)
    return weights.flatten(-2).softmax(-1).reshape_as(mask).masked_fill(~mask, 0)


def _aggregate_values(sampled, weights):
    weights = weights.permute(0, 3, 1, 2, 4).unsqueeze(3)
    return (sampled * weights).sum((1, 5)).flatten(1, 2).transpose(1, 2)


class CalibratedAttention(nn.Module):
    """四头、每相机四点的带像素边界掩码的注意力。"""

    heads = 4
    cameras = 3
    points = 4
    def __init__(self, channels, offset_fractions, *, backend="torch"):
        super().__init__()
        slots = self.cameras * self.heads * self.points
        self.query_norm = FP32LayerNorm(channels)
        self.offsets = nn.Linear(channels, slots * 2)
        self.scores = nn.Linear(channels, slots)
        self.output = nn.Linear(channels, channels, bias=False)
        self._offset_fractions = tuple(float(value) for value in offset_fractions)
        self._init_offset_fractions(torch.device("cpu"))
        self.backend = backend
        self.bias_dim = min(8, channels // self.heads)
        self.bias_query = nn.Linear(channels, self.heads * self.bias_dim)
        self.bias_geometry = nn.Linear(13, self.heads * self.bias_dim)
        self.bias_key = nn.Conv2d(channels // self.heads, self.bias_dim, 1, bias=False)
        nn.init.zeros_(self.offsets.weight)
        nn.init.zeros_(self.scores.weight)
        nn.init.zeros_(self.scores.bias)
        with torch.no_grad():
            pattern = self.offsets.bias.new_tensor([[-1, 0], [1, 0], [0, -1], [0, 1]])
            self.offsets.bias.copy_((pattern * math.atanh(0.25)).flatten().repeat(self.cameras * self.heads))

    def _init_offset_fractions(self, device):
        self.register_buffer("offset_fractions",
                             torch.tensor(self._offset_fractions, device=device, dtype=torch.float32),
                             persistent=False)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self._init_offset_fractions(self.offset_fractions.device)
        return self

    def forward(self, query, features, pixels, in_depth, geometry, image_sizes, active_views=None):
        batch, views, count = pixels.shape[:3]
        channels = query.shape[-1]
        heads, points = self.heads, self.points
        dim = channels // heads
        if isinstance(features, torch.Tensor):
            features = ((tuple(range(views)), features),)
        normalized = self.query_norm(query)
        offsets = self.offsets(normalized).view(batch, count, views, heads, points, 2)
        weights = self.scores(normalized).view(batch, count, views, heads, points)
        geometry_bias = self.bias_geometry(geometry.to(self.bias_geometry.weight.dtype))
        bias_query = self.bias_query(normalized).unsqueeze(1) + geometry_bias
        bias_query = bias_query.unflatten(-1, (heads, self.bias_dim)).permute(0, 1, 3, 4, 2)
        backend = self.backend if query.is_cuda and 0 < dim <= 128 and batch and count else "torch"
        with torch.autocast(query.device.type, enabled=False):
            sizes = pixels.new_tensor(image_sizes)
            height, width = sizes.unbind(-1)
            radius = self.offset_fractions.to(device=pixels.device, dtype=pixels.dtype) * sizes.amin(-1)
            radius = radius.view(1, views, 1, 1, 1, 1)
            offsets = offsets.float().permute(0, 2, 3, 1, 4, 5).tanh() * radius
            xy = pixels[:, :, None, :, None] + offsets
            x, y = xy.unbind(-1)
            valid = (in_depth[:, :, None, :, None] & (x >= 0) & (y >= 0)
                     & (x < width.view(1, views, 1, 1, 1)) & (y < height.view(1, views, 1, 1, 1)))
            if active_views is not None:
                valid = valid & active_views[:, :, None, None, None]
        sampled_groups = []
        keys_by_view = [None] * views
        for indices, group in features:
            patch_h, patch_w = group.shape[-2:]
            field = group.reshape(batch * len(indices) * heads, dim, patch_h, patch_w)
            key_field = self.bias_key(field)
            with torch.autocast(query.device.type, enabled=False):
                extent = xy.new_tensor([patch_w, patch_h])
                # 首个真实 16×16 patch 中心在 8 px（间隔 16 px），边缘带复用最近中心而不混入零值。
                centers = torch.minimum((xy[:, indices] / DINO_FEATURE_STRIDE - 0.5).clamp_min(0), extent - 1)
                grid = (2 * (centers + 0.5) / extent - 1).masked_fill(~valid[:, indices].unsqueeze(-1), -2)
                sample_args = (grid, batch, len(indices), heads, count, points)
                if backend == "cuda_fused":
                    keys = _sample_values(key_field, *sample_args)
                    values = field
                else:
                    sampled = _sample_values(torch.cat((field, key_field), dim=1), *sample_args)
                    values, keys = sampled.split((dim, self.bias_dim), dim=3)
            for index, key in zip(indices, keys.unbind(1), strict=True):
                keys_by_view[index] = key
            sampled_groups.append((indices, grid, values))

        with torch.autocast(query.device.type, enabled=False):
            weights = _attention_weights(torch.stack(keys_by_view, dim=1), bias_query, weights, valid, self.bias_dim)
            if backend == "cuda_fused":
                from .attention_sampling_cuda import sample_weighted_values

                result = sum(sample_weighted_values(values, grid, weights[..., indices, :].contiguous())
                             for indices, grid, values in sampled_groups)
            else:
                aggregate = _aggregate_values
                if backend == "cuda":
                    from .attention_cuda import aggregate_values

                    aggregate = aggregate_values
                result = sum(aggregate(values, weights[..., indices, :].contiguous())
                             for indices, _, values in sampled_groups)
        return query + self.output(result.to(query.dtype))
