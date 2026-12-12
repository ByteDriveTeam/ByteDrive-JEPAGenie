"""以干净点云监督占用、局部 Gaussian 几何与纹理。

模块: src/model/world3d/encoder_decoder/losses.py
依赖: numpy, torch, scipy（仅训练匹配）
读取配置: world3d_encoder_decoder
对外接口: PointTargets, reconstruction_terms, consistency_loss, augmented_view
"""

from itertools import product
import math
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .model import normalize_xyz, rotation_matrix, shortest_voxel_edge
from .sparse import flat_index, grid_coordinates, voxel_coordinates


class PointTargets:
    """从干净点云生成逐体素占用和有点邻域的 Gaussian 监督。"""

    def __init__(self, xyz, rgb, sizes, bounds):
        self.xyz = xyz.clamp(min=bounds[0], max=bounds[1])
        self.bounds, self.input_rgb = bounds, rgb
        self.normalized_xyz = normalize_xyz(self.xyz, bounds)
        self.rgb = rgb.float() / 255
        size = sizes[0]
        span = bounds[1] - bounds[0]
        self.edge = shortest_voxel_edge(span, size)
        coords = voxel_coordinates(self.normalized_xyz, size)
        point_keys, self.inverse = flat_index(coords, size).unique(sorted=True, return_inverse=True)
        self.occupied = []
        for level, shape in reversed(list(enumerate(sizes))):
            keys = flat_index(coords // 2**level, shape)
            label = torch.zeros(math.prod(shape), dtype=torch.bool, device=xyz.device)
            label[keys] = True
            self.occupied.append(label.reshape(shape))
        offsets = coords.new_tensor(tuple(product((-1, 0, 1), repeat=3)))
        candidates = grid_coordinates(point_keys, size)[:, None] + offsets
        shape = coords.new_tensor(size)
        inside = ((candidates >= 0) & (candidates < shape)).all(-1)
        point_cells, directions = inside.nonzero(as_tuple=True)
        candidate_keys = flat_index(candidates[point_cells, directions], size)
        self.gaussian_keys, gaussian_cells = candidate_keys.unique(sorted=True, return_inverse=True)
        self.gaussian_neighbors = coords.new_full(inside.shape, -1)
        self.gaussian_neighbors[point_cells, directions] = gaussian_cells
        point_neighbors = coords.new_full((len(self.gaussian_keys), len(offsets)), -1)
        # 偏移按字典序枚举，逆向偏移对应倒序索引。
        point_neighbors[gaussian_cells, len(offsets) - 1 - directions] = point_cells
        background = torch.ones(math.prod(size), dtype=torch.bool, device=xyz.device)
        background[self.gaussian_keys] = False
        self.background = background.reshape(size)

        # 匹配索引共用同一份目标，避免每个增强视图重复传输。
        self.cpu_xyz = self.xyz.detach().cpu().numpy()
        self.cpu_point_neighbors = point_neighbors.cpu().numpy()
        self.cpu_gaussian_neighbors = self.gaussian_neighbors.cpu().numpy()
        inverse = self.inverse.cpu().numpy()
        point_order = np.argsort(inverse, kind="stable")
        self.groups = np.split(point_order, np.cumsum(np.bincount(inverse))[:-1]) if len(xyz) else []


def complete_assignment(cost):
    """每轮对剩余源做线性分配，目标不足时在下一轮复用。"""
    if cost.shape[1] == 1:
        return np.argsort(cost[:, 0], kind="stable"), np.zeros(len(cost), dtype=np.intp)

    from scipy.optimize import linear_sum_assignment

    pending = np.arange(len(cost))
    sources, targets = [], []
    while len(pending):
        rows, cols = linear_sum_assignment(cost[pending])
        sources.append(pending[rows])
        targets.append(cols)
        remaining = np.ones(len(pending), dtype=bool)
        remaining[rows] = False
        pending = pending[remaining]
    return np.concatenate(sources), np.concatenate(targets)


def coordinate_loss(centers, target):
    """在有点的 3³ 邻域内做米制双向匹配，并用体素单位计算坐标损失。"""
    cpu = centers.detach().cpu().numpy()
    slots = centers.shape[1]
    flat = centers.flatten(0, 1)
    slot_ids = np.arange(slots)
    gaussian_sources, point_destinations, point_sources, gaussian_destinations = [], [], [], []
    for voxel, neighbors in enumerate(target.cpu_point_neighbors):
        neighbors = neighbors[neighbors >= 0]
        points = np.concatenate([target.groups[i] for i in neighbors])
        cost = np.square(cpu[voxel, :, None] - target.cpu_xyz[points][None]).sum(-1)
        source, dest = complete_assignment(cost)
        gaussian_sources.append(voxel * slots + source)
        point_destinations.append(points[dest])

    for source_points, neighbors in zip(target.groups, target.cpu_gaussian_neighbors, strict=True):
        neighbors = neighbors[neighbors >= 0]
        splats = (neighbors[:, None] * slots + slot_ids).ravel()
        cost = np.square(target.cpu_xyz[source_points, None] - cpu[neighbors].reshape(-1, 3)[None]).sum(-1)
        source, dest = complete_assignment(cost)
        point_sources.append(source_points[source])
        gaussian_destinations.append(splats[dest])

    def gather(values, indices):
        return values[torch.as_tensor(np.concatenate(indices), device=values.device)]

    # 沿用中心间距监督的最短体素边长，各轴上相同的米制误差得到相同权重。
    to_points = (gather(flat, gaussian_sources) - gather(target.xyz, point_destinations)) / target.edge
    to_gaussians = (gather(flat, gaussian_destinations) - gather(target.xyz, point_sources)) / target.edge
    return 0.5 * (F.smooth_l1_loss(to_points, torch.zeros_like(to_points))
                  + F.smooth_l1_loss(to_gaussians, torch.zeros_like(to_gaussians)))


def texture_sample(texture, uv):
    """在 UV=[0,1]² 对每个 Gaussian 的四个 RGB 纹素做双线性采样。"""
    u, v = uv.unbind(-1)
    return torch.lerp(torch.lerp(texture[..., 0, 0, :], texture[..., 0, 1, :], v[..., None]),
                      torch.lerp(texture[..., 1, 0, :], texture[..., 1, 1, :], v[..., None]),
                      u[..., None])


def point_color(centers, scale, axes, opacity, texture, xyz, expected, neighborhood, minimum_mass):
    indices = neighborhood.clamp_min(0)
    offset = xyz[:, None, None, :] - centers[indices]
    relative = torch.einsum("pnki,pnkij->pnkj", offset, axes[indices]) / scale[indices]
    log_mass = opacity[indices].clamp_min(1e-8).log() - 0.5 * relative.square().sum(-1)
    log_mass = log_mass.masked_fill(neighborhood[..., None] < 0, -torch.inf).flatten(1)
    uv = (0.5 + 0.25 * relative[..., :2]).clamp(0, 1)
    color = texture_sample(texture[indices], uv).flatten(1, 2)
    predicted = (log_mass.softmax(dim=1)[..., None] * color).sum(1)
    continuity = (minimum_mass - log_mass.logsumexp(1).exp()).relu().square().sum()
    return (predicted - expected).abs().mean(-1).sum(), continuity


def reconstruction_terms(decoded, targets, settings, profile=None):
    """按样本及各监督层平均，使背景或长点云不会支配批次。"""
    fields = decoded.gaussians
    metrics = {}
    names = ("occupancy", "coordinates", "color", "uniformity", "continuity", "background")
    totals = dict.fromkeys(names, 0)
    for item, target in enumerate(targets):
        occupancies = []
        for level, (prediction, label) in enumerate(zip(decoded.occupancy, target.occupied)):
            scores = prediction[item]
            per_cell = F.binary_cross_entropy_with_logits(scores, label.to(scores.dtype), reduction="none")
            positives = label.sum()
            negatives = label.numel() - positives
            positive_loss = (per_cell * label).sum() / positives.clamp_min(1)
            negative_loss = (per_cell * ~label).sum() / negatives.clamp_min(1)
            occupancies.append((positive_loss + negative_loss) / ((positives > 0).int() + (negatives > 0).int()))
            chosen = scores > 0
            correct = (chosen & label).sum()
            for name, value in (("precision", correct / chosen.sum().clamp_min(1)),
                                ("recall", correct / positives.clamp_min(1)),
                                ("iou", correct / (chosen | label).sum().clamp_min(1))):
                key = f"occupancy_{level}_{name}"
                metrics[key] = metrics.get(key, 0) + value.detach()
        totals["occupancy"] += torch.stack(occupancies).mean()
        background = target.background
        opacity_error = (fields.opacity[item] - settings["background_opacity"]).square().mean(-1)
        texture_error = (fields.texture[item] - 1).square().mean((-1, -2, -3, -4))
        totals["background"] += ((opacity_error + texture_error) * background).sum() / background.sum().clamp_min(1)
        zero = fields.center[item, 0, 0, 0, 0, 0] * 0
        if not len(target.xyz):
            for key in ("coordinates", "color", "uniformity", "continuity"):
                totals[key] += zero
            continue
        active = tuple(value[item].flatten(0, 2)[target.gaussian_keys] for value in
                       (fields.center, fields.scale, fields.rotation, fields.opacity, fields.texture))
        center, scale, quaternion, opacity, texture = active
        start = perf_counter()
        totals["coordinates"] += coordinate_loss(center, target)
        if profile is not None:
            profile["matching"] = profile.get("matching", 0.0) + perf_counter() - start
        delta = center[:, :, None] - center[:, None, :]
        distance = ((delta / target.edge).square().sum(-1) + 1e-12).sqrt()
        diagonal = torch.eye(distance.shape[-1], device=distance.device, dtype=torch.bool)
        nearest = distance.masked_fill(diagonal, torch.inf).amin(-1)
        totals["uniformity"] += ((0.125 - nearest).relu().square() + (nearest - 0.375).relu().square()).mean()
        axes = rotation_matrix(quaternion)
        colors, coverage = zero, zero
        for start in range(0, len(target.xyz), settings["color_chunk"]):
            end = start + settings["color_chunk"]
            arguments = (center, scale, axes, opacity, texture, target.xyz[start:end], target.rgb[start:end],
                         target.gaussian_neighbors[target.inverse[start:end]], settings["minimum_mass"])
            if torch.is_grad_enabled():
                color, continuity = checkpoint(point_color, *arguments, use_reentrant=False)
            else:
                color, continuity = point_color(*arguments)
            colors = colors + color
            coverage = coverage + continuity
        totals["color"] += colors / len(target.xyz)
        totals["continuity"] += coverage / len(target.xyz)
    return ({name: value / len(targets) for name, value in totals.items()},
            {name: value / len(targets) for name, value in metrics.items()})


def consistency_loss(first, second, targets):
    """分别平均占用和空 latent 位置的半均方误差。"""
    difference = (first.float() - second.float()).square().mean(dim=1) * 0.5
    mask = torch.stack([target.occupied[0] for target in targets])
    count = mask.flatten(1).sum(1)
    empty = mask[0].numel() - count
    present = (difference * mask).flatten(1).sum(1) / count.clamp_min(1)
    absent = (difference * ~mask).flatten(1).sum(1) / empty.clamp_min(1)
    return ((present + absent) / ((count > 0).int() + (empty > 0).int())).mean()


def augmented_view(points, rgb, settings):
    if not len(points):
        return points, rgb
    count = max(1, len(points) - round(len(points) * settings["mask_fraction"]))
    ids = torch.randperm(len(points), device=points.device)[:count]
    selected = points[ids]
    noise = torch.randn_like(selected) * settings["noise_std"]
    return (selected + noise).clamp(-1, 1), rgb[ids]
