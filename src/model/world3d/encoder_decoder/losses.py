"""以干净点云监督占用、局部 Gaussian 几何与近邻纹理，并平衡前景及分项损失梯度。

模块: src/model/world3d/encoder_decoder/losses.py
依赖: torch, .model, .sparse
读取配置: world3d_encoder_decoder
对外接口: PointTargets, compute_point_weights, scheduled_loss_weights, reconstruction_terms, consistency_loss, augmented_view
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


def compute_point_weights(xyz, bounds, size, settings, prev_xyz=None):
    """按高度前景与相邻帧最高分辨率体素变化计算逐点损失权重。"""
    device = xyz.device
    if not len(xyz):
        return (torch.ones(0, dtype=torch.float32, device=device),
                torch.zeros(0, dtype=torch.bool, device=device),
                torch.zeros(0, dtype=torch.bool, device=device))
    fg = settings["foreground"]
    bounds_f = bounds.to(device=device, dtype=torch.float32)
    xyz_f = xyz.float().clamp(min=bounds_f[0], max=bounds_f[1])
    foreground_mask = xyz_f[:, 2] > (fg["table_height_m"] + fg["height_margin_m"])
    dynamic_mask = torch.zeros(len(xyz_f), dtype=torch.bool, device=device)
    if fg["dynamic_weight"] > 1.0 and prev_xyz is not None and len(prev_xyz) > 0:
        prev_f = prev_xyz.float().clamp(min=bounds_f[0], max=bounds_f[1])
        prev_keys = flat_index(voxel_coordinates(normalize_xyz(prev_f, bounds_f), size), size)
        curr_keys = flat_index(voxel_coordinates(normalize_xyz(xyz_f, bounds_f), size), size)
        prev_occ = torch.zeros(math.prod(size), dtype=torch.bool, device=device)
        prev_occ[prev_keys] = True
        dynamic_mask = ~prev_occ[curr_keys]
    weights = torch.ones(len(xyz_f), dtype=torch.float32, device=device)
    if fg["foreground_weight"] > 1.0:
        weights = torch.where(foreground_mask, weights * fg["foreground_weight"], weights)
    if fg["dynamic_weight"] > 1.0:
        weights = torch.where(dynamic_mask, weights * fg["dynamic_weight"], weights)
    return weights, foreground_mask, dynamic_mask


def scheduled_loss_weights(settings, step, total_steps):
    """按计划优化步从起始倍率余弦过渡到最终目标权重。"""
    base = settings["loss_weights"]
    curriculum = settings["loss_curriculum"]
    ramp_fraction = curriculum["ramp_fraction"]
    if ramp_fraction <= 0 or total_steps <= 0:
        return {key: float(value) for key, value in base.items()}
    ramp_steps = max(1, int(total_steps * ramp_fraction))
    progress = min(1.0, max(0.0, step / ramp_steps))
    alpha = 0.5 * (1.0 - math.cos(math.pi * progress))
    starts = curriculum["start_scales"]
    return {
        key: float(value) * (starts.get(key, 1.0) + (1.0 - starts.get(key, 1.0)) * alpha)
        for key, value in base.items()
    }


class PointTargets:
    """从干净点云生成逐体素占用、区域损失权重和有点邻域的 Gaussian 监督。"""

    def __init__(self, xyz, rgb, sizes, bounds, *, point_weights=None, foreground_mask=None, dynamic_mask=None):
        self.xyz = xyz.clamp(min=bounds[0], max=bounds[1])
        self.bounds, self.input_rgb = bounds, rgb
        self.normalized_xyz = normalize_xyz(self.xyz, bounds)
        self.rgb = rgb.float() / 255
        self.point_weights = (
            torch.ones(len(self.xyz), dtype=torch.float32, device=xyz.device)
            if point_weights is None
            else point_weights.to(device=xyz.device, dtype=torch.float32)
        )
        self.foreground_mask = (
            None if foreground_mask is None else foreground_mask.to(device=xyz.device, dtype=torch.bool)
        )
        self.dynamic_mask = (
            None if dynamic_mask is None else dynamic_mask.to(device=xyz.device, dtype=torch.bool)
        )
        size = sizes[0]
        span = bounds[1] - bounds[0]
        self.edge = shortest_voxel_edge(span, size)
        coords = voxel_coordinates(self.normalized_xyz, size)
        point_keys, self.inverse = flat_index(coords, size).unique(sorted=True, return_inverse=True)
        self.occupied = []
        self.voxel_weights = []
        for level, shape in reversed(list(enumerate(sizes))):
            keys = flat_index(coords // 2**level, shape)
            label = torch.zeros(math.prod(shape), dtype=torch.bool, device=xyz.device)
            label[keys] = True
            self.occupied.append(label.reshape(shape))
            vw = torch.ones(math.prod(shape), dtype=torch.float32, device=xyz.device)
            if len(keys):
                vw.scatter_reduce_(0, keys, self.point_weights, reduce="amax", include_self=False)
            self.voxel_weights.append(vw.reshape(shape))
        if self.foreground_mask is not None:
            fg_occ = torch.zeros(math.prod(size), dtype=torch.bool, device=xyz.device)
            if self.foreground_mask.any():
                fg_occ[flat_index(coords[self.foreground_mask], size)] = True
            self.foreground_occupied = fg_occ.reshape(size)
        else:
            self.foreground_occupied = None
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
    """按局部双向最近邻计算最短体素边长单位下的加权坐标损失。"""
    if not len(target.xyz):
        return centers.float().sum() * 0
    if matches is None:
        matches = _coordinate_matches(centers, target)
    nearest_gaussians, nearest_points, _ = matches
    flat = centers.float().flatten(0, 1)
    points = target.xyz.float()
    to_points = (flat - points[nearest_points]) / target.edge
    to_gaussians = (flat[nearest_gaussians] - points) / target.edge
    to_points_err = F.smooth_l1_loss(to_points, torch.zeros_like(to_points), reduction="none").mean(-1)
    to_gaussians_err = F.smooth_l1_loss(to_gaussians, torch.zeros_like(to_gaussians), reduction="none").mean(-1)
    w_points = target.point_weights
    w_gaussians = w_points[nearest_points]
    return 0.5 * (
        (to_points_err * w_gaussians).sum() / w_gaussians.sum().clamp_min(1e-12)
        + (to_gaussians_err * w_points).sum() / w_points.sum().clamp_min(1e-12)
    )


def texture_sample(texture, uv):
    """在 UV=[0,1]² 对每个 Gaussian 的四个 RGB 纹素做双线性采样。"""
    u, v = uv.unbind(-1)
    return torch.lerp(torch.lerp(texture[..., 0, 0, :], texture[..., 0, 1, :], v[..., None]),
                      torch.lerp(texture[..., 1, 0, :], texture[..., 1, 1, :], v[..., None]),
                      u[..., None])


def _point_color_errors(centers, scale, axes, opacity, texture, xyz, expected, candidates, minimum_mass):
    indices = candidates.clamp_min(0)
    offset = xyz[:, None, :] - centers[indices]
    relative = torch.einsum("pki,pkij->pkj", offset, axes[indices]) / scale[indices]
    log_mass = opacity[indices].clamp_min(1e-8).log() - 0.5 * relative.square().sum(-1)
    log_mass = log_mass.masked_fill(candidates < 0, -torch.inf)
    uv = (0.5 + 0.25 * relative[..., :2]).clamp(0, 1)
    color = texture_sample(texture[indices], uv)
    predicted = (log_mass.softmax(dim=1)[..., None] * color).sum(1)
    continuity_error = (minimum_mass - log_mass.logsumexp(1).exp()).relu().square()
    color_error = (predicted - expected).abs().mean(-1)
    return color_error, continuity_error


def point_color(centers, scale, axes, opacity, texture, xyz, expected, candidates, minimum_mass, weights=None):
    """用展平的 Gaussian 字段及每点候选索引计算加权颜色和连续性。"""
    color_error, continuity_error = _point_color_errors(
        centers, scale, axes, opacity, texture, xyz, expected, candidates, minimum_mass
    )
    if weights is not None:
        weights_f = weights.to(color_error.dtype)
        color_error = color_error * weights_f
        continuity_error = continuity_error * weights_f
    return color_error.sum(), continuity_error.sum()


def _point_color_chunk(centers, scale, axes, opacity, texture, xyz, expected, candidates, minimum_mass, weights,
                       fg_mask):
    color_error, continuity_error = _point_color_errors(
        centers, scale, axes, opacity, texture, xyz, expected, candidates, minimum_mass
    )
    weights_f = weights.to(color_error.dtype)
    fg_f = fg_mask.to(color_error.dtype)
    detached = color_error.detach()
    return (
        (color_error * weights_f).sum(),
        (continuity_error * weights_f).sum(),
        (detached * fg_f).sum(),
        (detached * (1.0 - fg_f)).sum(),
    )


def reconstruction_terms(decoded, targets, settings, profile=None):
    """按样本及各监督层平均，结合 Focal/Dice 占用及前景/动态权重抑制背景梯度主导。"""
    fields = decoded.gaussians
    gamma = settings["occupancy_focal_gamma"]
    dice_weight = settings["occupancy_dice_weight"]
    metrics = {}
    names = ("occupancy", "coordinates", "color", "uniformity", "continuity", "background")
    totals = dict.fromkeys(names, 0)
    for item, target in enumerate(targets):
        occupancies = []
        for level, (prediction, label, vw) in enumerate(zip(decoded.occupancy, target.occupied, target.voxel_weights)):
            scores = prediction[item].float()
            label_f = label.to(scores.dtype)
            per_cell = F.binary_cross_entropy_with_logits(scores, label_f, reduction="none")
            if gamma > 0:
                pt = torch.exp(-per_cell)
                per_cell = ((1.0 - pt) ** gamma) * per_cell
            positives = label.sum()
            negatives = label.numel() - positives
            pos_w = label_f * vw
            neg_w = (~label).to(scores.dtype)
            positive_loss = (per_cell * pos_w).sum() / pos_w.sum().clamp_min(1.0)
            negative_loss = (per_cell * neg_w).sum() / neg_w.sum().clamp_min(1.0)
            occ_term = (positive_loss + negative_loss) / ((positives > 0).int() + (negatives > 0).int())
            if dice_weight > 0 and positives > 0:
                probs = scores.sigmoid()
                cell_w = torch.where(label, vw, torch.ones_like(vw))
                dice = 1.0 - (2.0 * (cell_w * probs * label_f).sum() + 1.0) / (
                    (cell_w * probs).sum() + (cell_w * label_f).sum() + 1.0
                )
                occ_term = occ_term + dice_weight * dice
            occupancies.append(occ_term)
            chosen = scores > 0
            correct = (chosen & label).sum()
            for name, value in (("precision", correct / chosen.sum().clamp_min(1)),
                                ("recall", correct / positives.clamp_min(1)),
                                ("iou", correct / (chosen | label).sum().clamp_min(1))):
                key = f"occupancy_{level}_{name}"
                metrics[key] = metrics.get(key, 0) + value.detach()
            if level == len(target.occupied) - 1 and target.foreground_occupied is not None:
                fg_occ = target.foreground_occupied
                fg_recall = (
                    (chosen & fg_occ).sum() / fg_occ.sum().clamp_min(1)
                    if fg_occ.any()
                    else scores.new_zeros(())
                )
                metrics["foreground_occupancy_recall"] = metrics.get("foreground_occupancy_recall", 0) + fg_recall.detach()
        totals["occupancy"] += torch.stack(occupancies).mean()
        background = target.background
        opacity_error = (fields.opacity[item] - settings["background_opacity"]).square().mean(-1)
        texture_error = (fields.texture[item] - 1).square().mean((-1, -2, -3, -4))
        totals["background"] += ((opacity_error + texture_error) * background).sum() / background.sum().clamp_min(1)
        zero = fields.center[item, 0, 0, 0, 0, 0] * 0
        if not len(target.xyz):
            for key in ("coordinates", "color", "uniformity", "continuity"):
                totals[key] += zero
            if target.foreground_mask is not None:
                for key in ("foreground_fraction", "dynamic_fraction", "foreground_color",
                            "table_color", "foreground_coordinates", "table_coordinates"):
                    metrics[key] = metrics.get(key, 0) + zero.detach()
            continue
        active = tuple(value[item].flatten(0, 2)[target.gaussian_keys] for value in
                       (fields.center, fields.scale, fields.rotation, fields.opacity, fields.texture))
        center, scale, rotation, opacity, texture = active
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
        nearest_gaussians, nearest_points, candidates = matches
        if cuda_profile:
            matching_end.record(stream)
            profile.setdefault("matching_events", []).append((matching_start, matching_end))
        elif profile is not None:
            profile["matching"] = profile.get("matching", 0.0) + perf_counter() - start
        if target.foreground_mask is not None:
            fg_mask = target.foreground_mask
            bg_pts = ~fg_mask
            to_g_err = F.smooth_l1_loss(
                (center.float().flatten(0, 1)[nearest_gaussians] - target.xyz.float()) / target.edge,
                torch.zeros_like(target.xyz.float()),
                reduction="none",
            ).mean(-1).detach()
            metrics["foreground_fraction"] = metrics.get("foreground_fraction", 0) + fg_mask.float().mean()
            dyn_frac = target.dynamic_mask.float().mean() if target.dynamic_mask is not None else zero.detach()
            metrics["dynamic_fraction"] = metrics.get("dynamic_fraction", 0) + dyn_frac
            metrics["foreground_coordinates"] = metrics.get("foreground_coordinates", 0) + (
                (to_g_err * fg_mask).sum() / fg_mask.sum().clamp_min(1)
            )
            metrics["table_coordinates"] = metrics.get("table_coordinates", 0) + (
                (to_g_err * bg_pts).sum() / bg_pts.sum().clamp_min(1)
            )
        delta = center[:, :, None] - center[:, None, :]
        distance = ((delta / target.edge).square().sum(-1) + 1e-12).sqrt()
        diagonal = torch.eye(distance.shape[-1], device=distance.device, dtype=torch.bool)
        nearest = distance.masked_fill(diagonal, torch.inf).amin(-1)
        uni_per_anchor = ((0.125 - nearest).relu().square() + (nearest - 0.375).relu().square()).mean(-1)
        anchor_w = target.point_weights[nearest_points.view(len(center), -1)].amax(-1)
        totals["uniformity"] += (uni_per_anchor * anchor_w).sum() / anchor_w.sum().clamp_min(1e-12)
        axes = rotation_matrix(rotation)
        fields_flat = tuple(value.flatten(0, 1) for value in (center, scale, axes, opacity, texture))
        colors, coverage = zero, zero
        fg_colors, table_colors = zero.detach(), zero.detach()
        for start in range(0, len(target.xyz), settings["color_chunk"]):
            end = start + settings["color_chunk"]
            if target.foreground_mask is not None:
                arguments = (*fields_flat, target.xyz[start:end], target.rgb[start:end],
                             candidates[start:end], settings["minimum_mass"],
                             target.point_weights[start:end], target.foreground_mask[start:end])
                if torch.is_grad_enabled():
                    color, continuity, fg_c, tbl_c = checkpoint(
                        _point_color_chunk, *arguments, use_reentrant=False, preserve_rng_state=False
                    )
                else:
                    color, continuity, fg_c, tbl_c = _point_color_chunk(*arguments)
                fg_colors = fg_colors + fg_c
                table_colors = table_colors + tbl_c
            else:
                arguments = (*fields_flat, target.xyz[start:end], target.rgb[start:end],
                             candidates[start:end], settings["minimum_mass"],
                             target.point_weights[start:end])
                if torch.is_grad_enabled():
                    color, continuity = checkpoint(
                        point_color, *arguments, use_reentrant=False, preserve_rng_state=False
                    )
                else:
                    color, continuity = point_color(*arguments)
            colors = colors + color
            coverage = coverage + continuity
        weight_sum = target.point_weights.sum().clamp_min(1e-12)
        totals["color"] += colors / weight_sum
        totals["continuity"] += coverage / weight_sum
        if target.foreground_mask is not None:
            metrics["foreground_color"] = metrics.get("foreground_color", 0) + (
                fg_colors / target.foreground_mask.sum().clamp_min(1)
            )
            metrics["table_color"] = metrics.get("table_color", 0) + (
                table_colors / (~target.foreground_mask).sum().clamp_min(1)
            )
    return ({name: value / len(targets) for name, value in totals.items()},
            {name: value / len(targets) for name, value in metrics.items()})


def consistency_loss(first, second, targets):
    """分别平均加权占用和空 latent 位置的半均方误差。"""
    difference = (first.float() - second.float()).square().mean(dim=1) * 0.5
    mask = torch.stack([target.occupied[0] for target in targets])
    voxel_w = torch.stack([target.voxel_weights[0] for target in targets]).to(difference.dtype)
    count = mask.flatten(1).sum(1)
    empty = mask[0].numel() - count
    present_w = mask.to(difference.dtype) * voxel_w
    present = (difference * present_w).flatten(1).sum(1) / present_w.flatten(1).sum(1).clamp_min(1.0)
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
