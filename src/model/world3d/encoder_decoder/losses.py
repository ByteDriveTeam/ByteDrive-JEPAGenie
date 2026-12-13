"""以干净点云监督占用、局部 Gaussian 几何与近邻纹理。

模块: src/model/world3d/encoder_decoder/losses.py
依赖: torch, .model, .sparse
读取配置: world3d_encoder_decoder
对外接口: PointTargets, reconstruction_terms, consistency_loss, augmented_view
"""

from itertools import product
import math
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .model import normalize_xyz, rotation_matrix, shortest_voxel_edge
from .sparse import flat_index, grid_coordinates, voxel_coordinates


_COORDINATE_PAIR_BUDGET = 1_048_576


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
        background = torch.ones(math.prod(size), dtype=torch.bool, device=xyz.device)
        background[self.gaussian_keys] = False
        self.background = background.reshape(size)


@torch.no_grad()
def _coordinate_matches(centers, target, color_top_k=None):
    """共享分块距离，求双向最近邻并为颜色和连续性选出前 K 个候选。"""
    slots = centers.shape[1]
    flat = centers.float().flatten(0, 1)
    points = target.xyz.float()
    num_points = len(points)
    width = target.gaussian_neighbors.shape[1]
    middle = width // 2
    candidate_count = width * slots
    chunk_size = max(1, _COORDINATE_PAIR_BUDGET // candidate_count)
    slot_ids = torch.arange(slots, device=flat.device)
    nearest_gaussians = target.inverse.new_empty(num_points)
    nearest_points = target.inverse.new_full((len(flat),), num_points)
    best_distances = flat.new_full((len(flat),), torch.inf)
    retained = None
    if color_top_k is not None:
        retained = target.inverse.new_empty((num_points, min(color_top_k, candidate_count)))

    for start in range(0, num_points, chunk_size):
        end = min(start + chunk_size, num_points)
        neighbors = target.gaussian_neighbors[target.inverse[start:end]]
        valid = neighbors >= 0
        # 用中心锚体素提供越界位置的安全索引，再将对应距离屏蔽。
        anchors = torch.where(valid, neighbors, neighbors[:, middle:middle + 1])
        candidates = anchors[..., None] * slots + slot_ids
        distances = (points[start:end, None, None] - flat[candidates]).square_().sum(-1)
        distances = distances.masked_fill_(~valid[..., None], torch.inf).flatten(1)
        candidates = candidates.flatten(1)
        nearest_gaussians[start:end] = candidates.gather(1, distances.argmin(1, keepdim=True)).squeeze(1)

        if retained is not None:
            if retained.shape[1] < candidate_count:
                columns = distances.topk(retained.shape[1], dim=1, largest=False, sorted=False).indices
                retained[start:end] = candidates.gather(1, columns).masked_fill(~valid.gather(1, columns // slots), -1)
            else:
                retained[start:end] = candidates.masked_fill(~valid.repeat_interleave(slots, dim=1), -1)

        indices = candidates.flatten()
        distances = distances.flatten()
        updated_distances = best_distances.scatter_reduce(0, indices, distances, reduce="amin")
        # 保留等距的旧候选，归约时按原始点索引选择并列项。
        nearest_points.masked_fill_(updated_distances < best_distances, num_points)
        is_nearest = distances.isfinite() & (distances == updated_distances[indices])
        point_ids = torch.arange(start, end, device=flat.device)[:, None]
        point_ids = torch.where(is_nearest.view_as(candidates), point_ids, num_points)
        nearest_points.scatter_reduce_(0, indices, point_ids.flatten(), reduce="amin")
        best_distances = updated_distances

    # 非有限中心可能没有匹配。使用范围内的索引，让上层损失检查报告非有限值。
    return nearest_gaussians, nearest_points.clamp_max_(num_points - 1), retained


def coordinate_loss(centers, target, *, matches=None):
    """按局部双向最近邻计算最短体素边长单位下的坐标损失。"""
    if not len(target.xyz):
        return centers.float().sum() * 0
    if matches is None:
        matches = _coordinate_matches(centers, target)
    nearest_gaussians, nearest_points, _ = matches
    flat = centers.float().flatten(0, 1)
    points = target.xyz.float()
    to_points = (flat - points[nearest_points]) / target.edge
    to_gaussians = (flat[nearest_gaussians] - points) / target.edge
    return 0.5 * (F.smooth_l1_loss(to_points, torch.zeros_like(to_points))
                  + F.smooth_l1_loss(to_gaussians, torch.zeros_like(to_gaussians)))


def texture_sample(texture, uv):
    """在 UV=[0,1]² 对每个 Gaussian 的四个 RGB 纹素做双线性采样。"""
    u, v = uv.unbind(-1)
    return torch.lerp(torch.lerp(texture[..., 0, 0, :], texture[..., 0, 1, :], v[..., None]),
                      torch.lerp(texture[..., 1, 0, :], texture[..., 1, 1, :], v[..., None]),
                      u[..., None])


def point_color(centers, scale, axes, opacity, texture, xyz, expected, candidates, minimum_mass):
    """用展平的 Gaussian 字段及每点候选索引计算颜色和连续性。"""
    indices = candidates.clamp_min(0)
    offset = xyz[:, None, :] - centers[indices]
    relative = torch.einsum("pki,pkij->pkj", offset, axes[indices]) / scale[indices]
    log_mass = opacity[indices].clamp_min(1e-8).log() - 0.5 * relative.square().sum(-1)
    log_mass = log_mass.masked_fill(candidates < 0, -torch.inf)
    uv = (0.5 + 0.25 * relative[..., :2]).clamp(0, 1)
    color = texture_sample(texture[indices], uv)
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
        cuda_profile = profile is not None and center.is_cuda
        if cuda_profile:
            stream = torch.cuda.current_stream(center.device)
            matching_start = torch.cuda.Event(enable_timing=True)
            matching_end = torch.cuda.Event(enable_timing=True)
            matching_start.record(stream)
        elif profile is not None:
            start = perf_counter()
        matches = _coordinate_matches(center, target, settings["color_top_k"])
        totals["coordinates"] += coordinate_loss(center, target, matches=matches)
        candidates = matches[2]
        if cuda_profile:
            matching_end.record(stream)
            profile.setdefault("matching_events", []).append((matching_start, matching_end))
        elif profile is not None:
            profile["matching"] = profile.get("matching", 0.0) + perf_counter() - start
        delta = center[:, :, None] - center[:, None, :]
        distance = ((delta / target.edge).square().sum(-1) + 1e-12).sqrt()
        diagonal = torch.eye(distance.shape[-1], device=distance.device, dtype=torch.bool)
        nearest = distance.masked_fill(diagonal, torch.inf).amin(-1)
        totals["uniformity"] += ((0.125 - nearest).relu().square() + (nearest - 0.375).relu().square()).mean()
        axes = rotation_matrix(quaternion)
        fields_flat = tuple(value.flatten(0, 1) for value in (center, scale, axes, opacity, texture))
        colors, coverage = zero, zero
        for start in range(0, len(target.xyz), settings["color_chunk"]):
            end = start + settings["color_chunk"]
            arguments = (*fields_flat, target.xyz[start:end], target.rgb[start:end],
                         candidates[start:end], settings["minimum_mass"])
            if torch.is_grad_enabled():
                color, continuity = checkpoint(point_color, *arguments, use_reentrant=False, preserve_rng_state=False)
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
