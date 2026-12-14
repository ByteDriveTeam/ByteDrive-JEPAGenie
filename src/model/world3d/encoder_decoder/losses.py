"""以干净点云监督占用、局部 Gaussian 几何与近邻纹理，并平衡前景及分项损失梯度。

模块: src/model/world3d/encoder_decoder/losses.py
依赖: torch, .model, .sparse
读取配置: world3d_encoder_decoder
对外接口: PointTargets, compute_point_weights, scheduled_loss_weights, reconstruction_terms, consistency_loss, augmented_view
"""

from dataclasses import dataclass
from itertools import product
import math
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .model import normalize_xyz, rotation_matrix, shortest_voxel_edge
from .sparse import flat_index, grid_coordinates, voxel_coordinates


_COORDINATE_PAIR_BUDGET = 4_194_304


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


@dataclass(frozen=True)
class _PackedTargets:
    """将批次内非空样本打包为隔离的连续索引，供跨样本向量化监督。"""

    batch_size: int
    active_batch_size: int
    anchor_keys: torch.Tensor
    anchor_batch: torch.Tensor | None
    xyz: torch.Tensor
    rgb: torch.Tensor
    inverse: torch.Tensor
    gaussian_neighbors: torch.Tensor
    anchor_edge: torch.Tensor
    point_edge: torch.Tensor
    point_weights: torch.Tensor
    norm_point_weight: torch.Tensor
    fg_metric_weight: torch.Tensor | None
    table_metric_weight: torch.Tensor | None
    foreground_fraction: torch.Tensor | None
    dynamic_fraction: torch.Tensor | None


def _pack_targets(targets, volume, dtype, has_foreground):
    batch_size = len(targets)
    anchor_keys_parts, xyz_parts, rgb_parts, inverse_parts, neighbor_parts = [], [], [], [], []
    pw_parts, norm_pw_parts, fg_w_parts, tbl_w_parts = [], [], [], []
    fg_fracs, dyn_fracs = [], []
    edges, anchor_counts, point_counts = [], [], []
    voxel_offset = 0
    anchor_offset = 0
    for item, target in enumerate(targets):
        num_points = len(target.xyz)
        if not num_points:
            continue
        num_anchors = len(target.gaussian_keys)
        anchor_keys_parts.append(target.gaussian_keys if item == 0 else target.gaussian_keys + item * volume)
        xyz_parts.append(target.xyz)
        rgb_parts.append(target.rgb)
        inverse_parts.append(target.inverse if voxel_offset == 0 else target.inverse + voxel_offset)
        neighbors = target.gaussian_neighbors
        neighbor_parts.append(neighbors if anchor_offset == 0
                              else torch.where(neighbors >= 0, neighbors + anchor_offset, -1))
        pw = target.point_weights
        pw_parts.append(pw)
        norm_pw_parts.append(pw / (batch_size * pw.sum().clamp_min(1e-12)))
        if has_foreground:
            if target.foreground_mask is not None:
                fg = target.foreground_mask
                bg = ~fg
                fg_w_parts.append(fg.float() / (batch_size * fg.sum().clamp_min(1)))
                tbl_w_parts.append(bg.float() / (batch_size * bg.sum().clamp_min(1)))
                fg_fracs.append(fg.float().mean())
                dyn_fracs.append(target.dynamic_mask.float().mean() if target.dynamic_mask is not None
                                 else pw.new_zeros(()))
            else:
                zero_pts = pw.new_zeros(num_points)
                fg_w_parts.append(zero_pts)
                tbl_w_parts.append(zero_pts)
                fg_fracs.append(pw.new_zeros(()))
                dyn_fracs.append(pw.new_zeros(()))
        edges.append(target.edge)
        anchor_counts.append(num_anchors)
        point_counts.append(num_points)
        voxel_offset += len(neighbors)
        anchor_offset += num_anchors
    if not xyz_parts:
        return None
    device = xyz_parts[0].device
    active_batch_size = len(xyz_parts)
    if active_batch_size == 1:
        edge = edges[0].to(device=device, dtype=dtype)
        num_points = point_counts[0]
        return _PackedTargets(
            batch_size=batch_size,
            active_batch_size=1,
            anchor_keys=anchor_keys_parts[0],
            anchor_batch=None,
            xyz=xyz_parts[0],
            rgb=rgb_parts[0],
            inverse=inverse_parts[0],
            gaussian_neighbors=neighbor_parts[0],
            anchor_edge=edge.expand(anchor_offset),
            point_edge=edge.expand(num_points),
            point_weights=pw_parts[0],
            norm_point_weight=norm_pw_parts[0],
            fg_metric_weight=fg_w_parts[0] if has_foreground else None,
            table_metric_weight=tbl_w_parts[0] if has_foreground else None,
            foreground_fraction=fg_fracs[0] / batch_size if has_foreground else None,
            dynamic_fraction=dyn_fracs[0] / batch_size if has_foreground else None,
        )
    total_points = sum(point_counts)
    anchor_counts_t = torch.tensor(anchor_counts, device=device, dtype=torch.long)
    point_counts_t = torch.tensor(point_counts, device=device, dtype=torch.long)
    edges_t = torch.stack(edges).to(device=device, dtype=dtype)
    anchor_batch = torch.arange(active_batch_size, device=device).repeat_interleave(
        anchor_counts_t, output_size=anchor_offset
    )
    return _PackedTargets(
        batch_size=batch_size,
        active_batch_size=active_batch_size,
        anchor_keys=torch.cat(anchor_keys_parts),
        anchor_batch=anchor_batch,
        xyz=torch.cat(xyz_parts),
        rgb=torch.cat(rgb_parts),
        inverse=torch.cat(inverse_parts),
        gaussian_neighbors=torch.cat(neighbor_parts),
        anchor_edge=edges_t.repeat_interleave(anchor_counts_t, output_size=anchor_offset),
        point_edge=edges_t.repeat_interleave(point_counts_t, output_size=total_points),
        point_weights=torch.cat(pw_parts),
        norm_point_weight=torch.cat(norm_pw_parts),
        fg_metric_weight=torch.cat(fg_w_parts) if has_foreground else None,
        table_metric_weight=torch.cat(tbl_w_parts) if has_foreground else None,
        foreground_fraction=torch.stack(fg_fracs).sum() / batch_size if has_foreground else None,
        dynamic_fraction=torch.stack(dyn_fracs).sum() / batch_size if has_foreground else None,
    )


def _packed_coordinate_loss(centers, target, matches):
    nearest_gaussians, nearest_points, _ = matches
    slots = centers.shape[1]
    flat = centers.float().flatten(0, 1)
    points = target.xyz.float()
    to_points = (flat - points[nearest_points]).view(len(centers), slots, 3) / target.anchor_edge.to(flat.dtype)[:, None, None]
    to_gaussians = (flat[nearest_gaussians] - points) / target.point_edge.to(flat.dtype)[:, None]
    zero = to_points.new_zeros(())
    to_points_err = F.smooth_l1_loss(to_points, zero.expand_as(to_points), reduction="none").mean(-1)
    to_gaussians_err = F.smooth_l1_loss(to_gaussians, zero.expand_as(to_gaussians), reduction="none").mean(-1)
    w_gaussians = target.point_weights[nearest_points].view(len(centers), slots).to(to_points_err.dtype)
    if target.active_batch_size == 1:
        loss_to_points = (to_points_err * w_gaussians).sum() / (w_gaussians.sum().clamp_min(1e-12) * target.batch_size)
    else:
        num = to_points_err.new_zeros(target.active_batch_size).index_add(
            0, target.anchor_batch, (to_points_err * w_gaussians).sum(-1)
        )
        den = w_gaussians.new_zeros(target.active_batch_size).index_add(
            0, target.anchor_batch, w_gaussians.sum(-1)
        )
        loss_to_points = (num / den.clamp_min(1e-12)).sum() / target.batch_size
    loss_to_gaussians = (to_gaussians_err * target.norm_point_weight.to(to_gaussians_err.dtype)).sum()
    return 0.5 * (loss_to_points + loss_to_gaussians), to_gaussians_err


def coordinate_loss(centers, target, *, matches=None):
    """按局部双向最近邻计算最短体素边长单位下的加权坐标损失。"""
    if not len(target.xyz):
        return centers.float().sum() * 0
    if matches is None:
        matches = _coordinate_matches(centers, target)
    if isinstance(target, _PackedTargets):
        return _packed_coordinate_loss(centers, target, matches)[0]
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
                       fg_weights, table_weights):
    color_error, continuity_error = _point_color_errors(
        centers, scale, axes, opacity, texture, xyz, expected, candidates, minimum_mass
    )
    weights_f = weights.to(color_error.dtype)
    detached = color_error.detach()
    return (
        (color_error * weights_f).sum(),
        (continuity_error * weights_f).sum(),
        (detached * fg_weights.to(detached.dtype)).sum(),
        (detached * table_weights.to(detached.dtype)).sum(),
    )


def reconstruction_terms(decoded, targets, settings, profile=None):
    """跨 batch 向量化计算占用、背景、局部 Gaussian 几何与近邻纹理监督。"""
    fields = decoded.gaussians
    gamma = settings["occupancy_focal_gamma"]
    dice_weight = settings["occupancy_dice_weight"]
    metrics = {}
    occupancies = []
    num_levels = len(decoded.occupancy)
    has_fg_occupied = any(target.foreground_occupied is not None for target in targets)
    for level, prediction in enumerate(decoded.occupancy):
        scores = prediction.float().flatten(1)
        labels = torch.stack([target.occupied[level] for target in targets]).flatten(1)
        vw = torch.stack([target.voxel_weights[level] for target in targets]).flatten(1).to(scores.dtype)
        label_f = labels.to(scores.dtype)
        per_cell = F.binary_cross_entropy_with_logits(scores, label_f, reduction="none")
        if gamma > 0:
            pt = torch.exp(-per_cell)
            per_cell = ((1.0 - pt) ** gamma) * per_cell
        positives = labels.sum(1)
        negatives = labels.shape[1] - positives
        pos_w = label_f * vw
        neg_w = (~labels).to(scores.dtype)
        positive_loss = (per_cell * pos_w).sum(1) / pos_w.sum(1).clamp_min(1.0)
        negative_loss = (per_cell * neg_w).sum(1) / neg_w.sum(1).clamp_min(1.0)
        occ_term = (positive_loss + negative_loss) / ((positives > 0).int() + (negatives > 0).int())
        if dice_weight > 0:
            probs = scores.sigmoid()
            cell_w = torch.where(labels, vw, torch.ones_like(vw))
            dice = 1.0 - (2.0 * (cell_w * probs * label_f).sum(1) + 1.0) / (
                (cell_w * probs).sum(1) + (cell_w * label_f).sum(1) + 1.0
            )
            occ_term = occ_term + torch.where(positives > 0, dice_weight * dice, scores.new_zeros(()))
        occupancies.append(occ_term.mean())
        chosen = scores.detach() > 0
        correct = (chosen & labels).sum(1)
        for name, value in (("precision", (correct / chosen.sum(1).clamp_min(1)).mean()),
                            ("recall", (correct / positives.clamp_min(1)).mean()),
                            ("iou", (correct / (chosen | labels).sum(1).clamp_min(1)).mean())):
            metrics[f"occupancy_{level}_{name}"] = value
        if level == num_levels - 1 and has_fg_occupied:
            fg_occ = torch.stack([
                target.foreground_occupied if target.foreground_occupied is not None
                else torch.zeros_like(target.occupied[level])
                for target in targets
            ]).flatten(1)
            metrics["foreground_occupancy_recall"] = ((chosen & fg_occ).sum(1) / fg_occ.sum(1).clamp_min(1)).mean()

    background = torch.stack([target.background for target in targets]).flatten(1)
    opacity_error = (fields.opacity - settings["background_opacity"]).square().mean(-1).flatten(1)
    texture_error = (fields.texture - 1).square().mean((-1, -2, -3, -4)).flatten(1)
    totals = {
        "occupancy": torch.stack(occupancies).mean(),
        "background": (((opacity_error + texture_error) * background).sum(1)
                       / background.sum(1).clamp_min(1)).mean(),
    }

    has_foreground = any(target.foreground_mask is not None for target in targets)
    volume = math.prod(fields.center.shape[1:4])
    packed = _pack_targets(targets, volume, fields.center.dtype, has_foreground)
    if packed is None:
        zero = fields.center[0, 0, 0, 0, 0, 0] * 0
        for key in ("coordinates", "color", "uniformity", "continuity"):
            totals[key] = zero
        if has_foreground:
            for key in ("foreground_fraction", "dynamic_fraction", "foreground_color",
                        "table_color", "foreground_coordinates", "table_coordinates"):
                metrics[key] = zero.detach()
        return totals, metrics

    center, scale, rotation, opacity, texture = (
        value.flatten(0, 3)[packed.anchor_keys]
        for value in (fields.center, fields.scale, fields.rotation, fields.opacity, fields.texture)
    )
    cuda_profile = profile is not None and center.is_cuda
    if cuda_profile:
        stream = torch.cuda.current_stream(center.device)
        matching_start = torch.cuda.Event(enable_timing=True)
        matching_end = torch.cuda.Event(enable_timing=True)
        matching_start.record(stream)
    elif profile is not None:
        start = perf_counter()
    matches = _coordinate_matches(center, packed, settings["color_top_k"])
    totals["coordinates"], to_g_err = _packed_coordinate_loss(center, packed, matches)
    _, nearest_points, candidates = matches
    if cuda_profile:
        matching_end.record(stream)
        profile.setdefault("matching_events", []).append((matching_start, matching_end))
    elif profile is not None:
        profile["matching"] = profile.get("matching", 0.0) + perf_counter() - start

    if has_foreground:
        to_g_detached = to_g_err.detach()
        metrics["foreground_fraction"] = packed.foreground_fraction.detach()
        metrics["dynamic_fraction"] = packed.dynamic_fraction.detach()
        metrics["foreground_coordinates"] = (to_g_detached * packed.fg_metric_weight).sum()
        metrics["table_coordinates"] = (to_g_detached * packed.table_metric_weight).sum()

    delta = center[:, :, None] - center[:, None, :]
    distance = (delta.square().sum(-1) / packed.anchor_edge[:, None, None].square() + 1e-12).sqrt()
    diagonal = torch.eye(distance.shape[-1], device=distance.device, dtype=torch.bool)
    nearest = distance.masked_fill(diagonal, torch.inf).amin(-1)
    uni_per_anchor = ((0.125 - nearest).relu().square() + (nearest - 0.375).relu().square()).mean(-1)
    anchor_w = packed.point_weights[nearest_points.view(len(center), -1)].amax(-1).to(uni_per_anchor.dtype)
    if packed.active_batch_size == 1:
        totals["uniformity"] = (uni_per_anchor * anchor_w).sum() / (anchor_w.sum().clamp_min(1e-12) * packed.batch_size)
    else:
        uni_num = uni_per_anchor.new_zeros(packed.active_batch_size).index_add(
            0, packed.anchor_batch, uni_per_anchor * anchor_w
        )
        uni_den = anchor_w.new_zeros(packed.active_batch_size).index_add(0, packed.anchor_batch, anchor_w)
        totals["uniformity"] = (uni_num / uni_den.clamp_min(1e-12)).sum() / packed.batch_size

    axes = rotation_matrix(rotation)
    fields_flat = tuple(value.flatten(0, 1) for value in (center, scale, axes, opacity, texture))
    colors, coverage = None, None
    fg_colors, table_colors = None, None
    for start in range(0, len(packed.xyz), settings["color_chunk"]):
        end = start + settings["color_chunk"]
        if has_foreground:
            arguments = (*fields_flat, packed.xyz[start:end], packed.rgb[start:end],
                         candidates[start:end], settings["minimum_mass"],
                         packed.norm_point_weight[start:end], packed.fg_metric_weight[start:end],
                         packed.table_metric_weight[start:end])
            if torch.is_grad_enabled():
                color, continuity, fg_c, tbl_c = checkpoint(
                    _point_color_chunk, *arguments, use_reentrant=False, preserve_rng_state=False
                )
            else:
                color, continuity, fg_c, tbl_c = _point_color_chunk(*arguments)
            fg_colors = fg_c if fg_colors is None else fg_colors + fg_c
            table_colors = tbl_c if table_colors is None else table_colors + tbl_c
        else:
            arguments = (*fields_flat, packed.xyz[start:end], packed.rgb[start:end],
                         candidates[start:end], settings["minimum_mass"],
                         packed.norm_point_weight[start:end])
            if torch.is_grad_enabled():
                color, continuity = checkpoint(
                    point_color, *arguments, use_reentrant=False, preserve_rng_state=False
                )
            else:
                color, continuity = point_color(*arguments)
        colors = color if colors is None else colors + color
        coverage = continuity if coverage is None else coverage + continuity

    totals["color"] = colors
    totals["continuity"] = coverage
    if has_foreground:
        metrics["foreground_color"] = fg_colors.detach()
        metrics["table_color"] = table_colors.detach()
    return totals, metrics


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
