"""计算 3DGS 逐类等权重建、辅助损失与多视角评估统计。

模块: src/model/world3d/encoder_decoder/losses.py
依赖: torch, data.world3d, .model, .renderer, .sparse, .ssim_cuda（可选 Triton CUDA 后端）
读取配置: world3d_encoder_decoder
对外接口: RenderTargets, PointTargets, scheduled_loss_weights, predicted_grid_probability, ssim_loss,
         reconstruction_terms, summarize_render_metrics, consistency_loss, augmented_view, perturb_latent
"""

import math

import torch
from torch.nn import functional as F

from data.world3d import FOREGROUND_SEMANTIC_NAMES

from .model import PackedGaussianGrid, normalize_latent, normalize_xyz
from .renderer import render_gaussian_views, render_gaussians, render_packed_gaussian_frames
from .sparse import flat_index, voxel_coordinates

_DEFAULT_RENDER_GAUSSIANS = render_gaussians


_SEMANTIC_NAMES = ("background", *FOREGROUND_SEMANTIC_NAMES)
_DEPTH_ALPHA_THRESHOLD = 1e-4
_SEG_PROB_FLOOR = 1e-6


def _class_weights(class_counts):
    """按可见类别数与各类像素数生成逐类等权归一化权重。"""
    present = (class_counts > 0).sum().clamp_min(1)
    return class_counts.clamp_min(1).float().reciprocal() / present


def _safe_nll(prob, eps=_SEG_PROB_FLOOR):
    """计算负对数似然；低于 eps 时按切线线性外推，保持 C1 连续且避免梯度截断为零。"""
    safe = prob.clamp_min(eps)
    return torch.where(prob > eps, -safe.log(), -math.log(eps) + (eps - prob) / eps)


def _opacity_bound_penalty(logits, bounds):
    lower, upper = (math.log((value - 0.5) / (1 - value)) for value in bounds)
    return (lower - logits).relu().square() + (logits - upper).relu().square()


def _opacity_bound_loss(logits, bounds):
    """在 logit 上惩罚越界，保留 sigmoid 饱和时的梯度。"""
    penalty = _opacity_bound_penalty(logits, bounds)
    return penalty.sum() / max(1, logits.numel())


def _packed_opacity_bound_loss(gaussians, bounds, batch_size):
    field = gaussians.field
    if field.opacity_logits is None:
        return field.opacity.sum() * 0.0
    frames = gaussians.frame_indices
    penalty = _opacity_bound_penalty(field.opacity_logits, bounds).sum(dim=1)
    totals = penalty.new_zeros(batch_size).index_add(0, frames, penalty)
    counts = penalty.new_zeros(batch_size).index_add(0, frames, torch.ones_like(penalty))
    return (totals / (counts * field.opacity.shape[1]).clamp_min(1)).mean()


class RenderTargets:
    """保存干净点云的四级占用标签及对齐的多视角渲染监督真值。"""

    def __init__(self, xyz, rgb, sizes, bounds, views=None):
        self.xyz = xyz.clamp(min=bounds[0], max=bounds[1])
        self.bounds, self.input_rgb = bounds, rgb
        self.normalized_xyz = normalize_xyz(self.xyz, bounds)
        self.views = views
        coords = voxel_coordinates(self.normalized_xyz, sizes[0])
        self.occupied = []
        for level, shape in reversed(list(enumerate(sizes))):
            keys = flat_index(coords // 2**level, shape)
            label = torch.zeros(math.prod(shape), dtype=torch.bool, device=xyz.device)
            label[keys] = True
            self.occupied.append(label.reshape(shape))

    @property
    def view_groups(self):
        """返回按图像大小堆叠的相机组，保留帧内相机顺序。"""
        return (self.views,) if isinstance(self.views, dict) else self.views


PointTargets = RenderTargets


def scheduled_loss_weights(settings, step, total_steps):
    """按计划优化步（优先绝对 ramp_steps，否则按比例）从起始倍率余弦过渡到最终目标权重。"""
    base = settings["loss_weights"]
    curriculum = settings["loss_curriculum"]
    ramp_steps = curriculum.get("ramp_steps")
    if ramp_steps is not None:
        if ramp_steps <= 0:
            return {key: float(value) for key, value in base.items()}
        effective_ramp = ramp_steps
    else:
        ramp_fraction = curriculum["ramp_fraction"]
        if ramp_fraction <= 0 or total_steps <= 0:
            return {key: float(value) for key, value in base.items()}
        effective_ramp = max(1, int(total_steps * ramp_fraction))
    progress = min(1.0, max(0.0, step / effective_ramp))
    alpha = 0.5 * (1.0 - math.cos(math.pi * progress))
    starts = curriculum["start_scales"]
    return {
        key: float(value) * (starts.get(key, 1.0) + (1.0 - starts.get(key, 1.0)) * alpha)
        for key, value in base.items()
    }


def predicted_grid_probability(schedule, step, total_steps):
    """按绝对步数或总步数比例计算当前步使用预测占用网格的概率。"""
    start = schedule.get("warmup_steps")
    end = schedule.get("full_prediction_steps")
    start_step = float(total_steps) * schedule["warmup_fraction"] if start is None else float(start)
    end_step = float(total_steps) * schedule["full_prediction_fraction"] if end is None else float(end)
    if end_step <= start_step:
        return 1.0 if step >= end_step else 0.0
    return min(1.0, max(0.0, (step - start_step) / (end_step - start_step)))


def _gaussian_axis(window_size, device, dtype):
    sigma = 1.5 * (window_size / 11.0) if window_size < 11 else 1.5
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) * 0.5
    kernel_1d = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    return kernel_1d / kernel_1d.sum()


def _ssim_moments(img1, img2, axis):
    channels, win = img1.shape[1], axis.numel()
    window = (axis[:, None] * axis[None, :]).expand(channels, 1, win, win).contiguous()
    return tuple(F.conv2d(moment, window, padding=win // 2, groups=channels)
                 for moment in (img1, img2, img1 * img1, img2 * img2, img1 * img2))


def ssim_loss(predicted, target, window_size=11, *, pixel_weights=None, backend="torch"):
    """计算 [N,H,W,3] 图像的 1 - SSIM，可按归一化的窗口中心权重求和。"""
    img1 = predicted.float().movedim(-1, 1)
    img2 = target.float().movedim(-1, 1)
    height, width = img1.shape[-2:]
    win = min(window_size, height, width)
    if win % 2 == 0:
        win = max(1, win - 1)
    axis = _gaussian_axis(win, img1.device, img1.dtype)
    moments = _ssim_moments
    if backend == "cuda" and img1.is_cuda and img1.shape == img2.shape and 0 < img1.numel() < 2**28 and win <= 15:
        from .ssim_cuda import gaussian_moments

        moments = gaussian_moments
    mu1, mu2, second1, second2, cross = moments(img1, img2, axis)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = (second1 - mu1_sq).clamp_min(0.0)
    sigma2_sq = (second2 - mu2_sq).clamp_min(0.0)
    sigma12 = cross - mu1_mu2
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = numerator / denominator.clamp_min(1e-12)
    if pixel_weights is not None:
        return ((1.0 - ssim_map).mean(dim=1) * pixel_weights).sum()
    return (1.0 - ssim_map).mean()


def _occupancy_loss(prediction, label, focal_gamma, dice_weight):
    scores = prediction.float().flatten(1)
    labels = label.flatten(1)
    label_f = labels.to(scores.dtype)
    per_cell = F.binary_cross_entropy_with_logits(scores, label_f, reduction="none")
    if focal_gamma > 0:
        pt = torch.exp(-per_cell)
        per_cell = ((1.0 - pt) ** focal_gamma) * per_cell
    positives = labels.sum(1)
    negatives = labels.shape[1] - positives
    pos_loss = (per_cell * label_f).sum(1) / positives.clamp_min(1)
    neg_loss = (per_cell * (~labels).to(scores.dtype)).sum(1) / negatives.clamp_min(1)
    occ_term = (pos_loss + neg_loss) / ((positives > 0).int() + (negatives > 0).int())
    if dice_weight > 0:
        probs = scores.sigmoid()
        dice = 1.0 - (2.0 * (probs * label_f).sum(1) + 1.0) / (probs.sum(1) + label_f.sum(1) + 1.0)
        occ_term = occ_term + torch.where(positives > 0, dice_weight * dice, scores.new_zeros(()))
    return occ_term.mean(), scores.detach(), labels, positives


def _pixels(groups):
    return groups[0].flatten(0, 2) if len(groups) == 1 else torch.cat([group.flatten(0, 2) for group in groups])


def _select_cameras(groups, selection):
    if len(groups) == 1:
        return ({key: value[selection] for key, value in groups[0].items()},)
    count = sum(len(group["rgb"]) for group in groups)
    indices = torch.arange(count, device=groups[0]["rgb"].device)[selection]
    selected = []
    start = 0
    for group in groups:
        end = start + len(group["rgb"])
        local = indices[(indices >= start) & (indices < end)] - start
        if len(local):
            selected.append({key: value[local] for key, value in group.items()})
        start = end
    return tuple(selected)


def reconstruction_terms(decoded, targets, settings, profile=None, *, training=False, backend="auto",
                         camera_indices=None, rendered_views=None):
    """计算多视角损失及逐帧平均统计，带下划线的统计量用于跨批次汇总。"""
    del profile
    if rendered_views is not None and len(rendered_views) != len(targets):
        raise ValueError("批量渲染结果需要与监督帧一一对应")
    gamma = settings["occupancy_focal_gamma"]
    dice_weight = settings["occupancy_dice_weight"]
    metrics = {}
    occupancies = []
    for level, prediction in enumerate(decoded.occupancy):
        occ_term, scores, labels, positives = _occupancy_loss(
            prediction, torch.stack([target.occupied[level] for target in targets]), gamma, dice_weight
        )
        occupancies.append(occ_term)
        chosen = scores > 0
        correct = (chosen & labels).sum(1)
        for name, value in (
            ("precision", (correct / chosen.sum(1).clamp_min(1)).mean()),
            ("recall", (correct / positives.clamp_min(1)).mean()),
            ("iou", (correct / (chosen | labels).sum(1).clamp_min(1)).mean()),
        ):
            metrics[f"occupancy_{level}_{name}"] = value

    batch_size = len(targets)
    near = float(settings["depth_near_m"])
    far = float(settings["depth_far_m"])
    depth_beta = float(settings["depth_smooth_l1_beta"])
    ssim_w = float(settings["ssim_weight"])
    sh_degree = int(settings["sh_degree"])
    feature_backend = settings.get("gaussian_feature_backend", "torch")
    covariance_backend = settings.get("gaussian_covariance_backend", "torch")
    gaussians = decoded.gaussians
    packed = isinstance(gaussians, PackedGaussianGrid)
    views_by_frame = [target.view_groups for target in targets]
    if any(not groups for groups in views_by_frame):
        raise ValueError("3DGS 渲染监督需要 RenderTargets.views")
    if camera_indices is not None:
        views_by_frame = [_select_cameras(groups, selection)
                          for groups, selection in zip(views_by_frame, camera_indices, strict=True)]
    if packed and rendered_views is None:
        cameras = [tuple((group["viewmat"], group["K"], *group["rgb"].shape[1:3]) for group in groups)
                   for groups in views_by_frame]
        rendered_views = render_packed_gaussian_frames(
            gaussians, cameras, sh_degree=sh_degree, near_plane=near, far_plane=far, feature_backend=feature_backend,
            covariance_backend=covariance_backend,
        )
    fields_by_frame = (None,) * batch_size if packed else gaussians

    rgb_losses, depth_losses, seg_losses, coverage_losses, opacity_losses = [], [], [], [], []
    psnrs, depth_maes, seg_accs = [], [], []
    depth_stats = []
    foreground_errors, foreground_values = [], []
    seg_intersections, seg_unions = [], []
    class_ids = torch.arange(len(_SEMANTIC_NAMES), device=decoded.occupancy[-1].device)

    for item, (groups, fields) in enumerate(zip(views_by_frame, fields_by_frame, strict=True)):
        if rendered_views is None:
            if len(groups) > 1 and render_gaussians is _DEFAULT_RENDER_GAUSSIANS:
                render_groups = render_gaussian_views(
                    fields, groups, sh_degree=sh_degree, near_plane=near, far_plane=far, backend=backend,
                    feature_backend=feature_backend, covariance_backend=covariance_backend,
                )
            else:
                render_groups = tuple(render_gaussians(
                    fields.center, fields.scale, fields.rotation,
                    fields.opacity, fields.color, fields.semantic,
                    group["viewmat"], group["K"], group["rgb"].shape[2], group["rgb"].shape[1],
                    sh_degree=sh_degree, near_plane=near, far_plane=far, backend=backend,
                    rotation_orthonormal=fields.rotation_orthonormal, all_active=True, world_stretch=fields.world_stretch,
                    feature_backend=feature_backend, covariance_backend=covariance_backend,
                ) for group in groups)
        else:
            rendered = rendered_views[item]
            render_groups = rendered if isinstance(rendered, (tuple, list)) else (rendered,)
        cam_depth, cam_valid, cam_seg = (_pixels([group[key] for group in groups])
                                        for key in ("depth", "depth_valid", "seg"))
        depth, alpha, semantic = (_pixels([getattr(group, key) for group in render_groups])
                                  for key in ("depth", "alpha", "semantic"))
        class_masks = cam_seg[:, None] == class_ids
        pixel_weights = _class_weights(class_masks.sum(dim=0))[cam_seg]
        weights_by_size = pixel_weights.split([group["seg"].numel() for group in groups])
        counts = [len(group["rgb"]) for group in groups]
        backgrounds = (torch.rand((sum(counts), 1, 1, 3), device=cam_seg.device, dtype=torch.float32).split(counts)
                       if training and settings["random_background"] else (None,) * len(groups))
        rgb_loss = 0.0
        squared_errors = []
        for group, rendered, weights, background in zip(groups, render_groups, weights_by_size, backgrounds, strict=True):
            scene_mask = (group["seg"] > 0)[..., None].float()
            scene_rgb = group["rgb"] * scene_mask
            with torch.no_grad():
                squared_errors.append((rendered.rgb - scene_rgb).square())
            pred_rgb, gt_rgb = rendered.rgb, scene_rgb
            if background is not None:
                pred_rgb = pred_rgb + (1.0 - rendered.alpha[..., None]) * background
                gt_rgb = gt_rgb + (1.0 - scene_mask) * background
            weights = weights.reshape_as(group["seg"])
            group_loss = ((pred_rgb - gt_rgb).abs().mean(dim=-1) * weights).sum()
            if ssim_w > 0:
                ssim = ssim_loss(pred_rgb, gt_rgb, pixel_weights=weights, backend=settings.get("ssim_backend", "torch"))
                group_loss = (1.0 - ssim_w) * group_loss + ssim_w * ssim
            rgb_loss = rgb_loss + group_loss
        rgb_losses.append(rgb_loss)

        foreground_depth = cam_valid & (cam_seg > 0)
        coverage_mask = foreground_depth | (cam_seg == 0)
        reference_masks = class_masks[..., 1:] & foreground_depth[..., None]
        reference_counts = reference_masks.sum(dim=0)
        coverage_counts = torch.cat(((cam_seg == 0).sum().reshape(1), reference_counts))
        coverage_weights = _class_weights(coverage_counts)[cam_seg] * coverage_mask
        coverage_error = (foreground_depth.to(alpha.dtype) - alpha).abs()
        coverage_losses.append((coverage_error * coverage_weights).sum())

        depth_mask = (
            foreground_depth & (alpha.detach() > _DEPTH_ALPHA_THRESHOLD)
            & (depth.detach() > 0.0)
        )
        hit_masks = class_masks[..., 1:] & depth_mask[..., None]
        depth_counts = hit_masks.sum(dim=0)
        depth_class_weights = F.pad(_class_weights(depth_counts), (1, 0))
        depth_mask_f = depth_mask.to(depth.dtype)
        # 乘以分离的 alpha 权重精确抵消 expected_depth = acc_depth / alpha 反传中的 1/alpha 放大；
        # 全程使用稠密掩码算子避免 CUDA depth_mask.any() 与布尔索引触发 GPU-CPU 同步。
        depth_weights = depth_class_weights[cam_seg] * alpha.detach().clamp(0.0, 1.0) * depth_mask_f
        near_fill = depth.new_full((), near)
        pred_depth_safe = torch.where(depth_mask, depth, near_fill).clamp(near, far)
        gt_depth_safe = torch.where(depth_mask, cam_depth, near_fill).clamp(near, far)
        depth_errors = F.smooth_l1_loss(
            pred_depth_safe.log(),
            gt_depth_safe.log(),
            beta=depth_beta,
            reduction="none",
        )
        depth_loss = (depth_errors * depth_weights).sum()
        depth_losses.append(depth_loss)

        # 仅限制上界，保留 alpha -> 1 时 1 - alpha <= 0 处回传到 alpha 的梯度；
        # _safe_nll 已对 <= 1e-6 使用线性外推，无需对 semantic 做 clamp_min(0.0) 以免在 0 处截断梯度。
        bg_prob = (1.0 - alpha).clamp_max(1.0)[..., None]
        probs = torch.cat((bg_prob, semantic), dim=-1)
        target_prob = probs.gather(-1, cam_seg[..., None]).squeeze(-1)
        seg_losses.append((_safe_nll(target_prob) * pixel_weights).sum())
        if training and not packed:
            logits = fields.opacity_logits
            opacity_losses.append(_opacity_bound_loss(logits, settings["opacity_bounds"])
                                  if logits is not None else fields.opacity.sum() * 0.0)

        with torch.no_grad():
            squared_error = _pixels(squared_errors)
            psnrs.append(-10.0 * squared_error.mean().clamp_min(1e-8).log10())
            # 工作前景使用真值中的双臂与物体，桌面仍属于渲染场景。
            foreground = cam_seg > 1
            foreground_errors.append((squared_error.sum(dim=-1) * foreground).sum().double())
            foreground_values.append(foreground.sum() * squared_error.shape[-1])
            depth_diff = torch.where(depth_mask, (depth - cam_depth).abs(), depth.new_zeros(()))
            depth_maes.append(depth_diff.sum() / depth_mask.sum().clamp_min(1) * 1000.0)
            depth_errors_mm = (depth_diff[..., None] * hit_masks).sum(dim=0).double() * 1000
            depth_stats.append(torch.stack((reference_counts, depth_counts, depth_errors_mm)))
            predicted_seg = probs.argmax(-1)
            seg_accs.append((predicted_seg == cam_seg).float().mean())
            predicted_masks = predicted_seg[..., None] == class_ids
            seg_intersections.append((predicted_masks & class_masks).sum(dim=0))
            seg_unions.append((predicted_masks | class_masks).sum(dim=0))

    totals = {
        "rgb": torch.stack(rgb_losses).mean(),
        "depth": torch.stack(depth_losses).mean(),
        "coverage": torch.stack(coverage_losses).mean(),
        "seg": torch.stack(seg_losses).mean(),
        "occupancy": torch.stack(occupancies).mean(),
    }
    if training:
        totals["opacity_bounds"] = (_packed_opacity_bound_loss(gaussians, settings["opacity_bounds"], batch_size)
                                    if packed else torch.stack(opacity_losses).mean())
    with torch.no_grad():
        if packed:
            voxel_count, gaussian_count = gaussians.field.opacity.shape[0], gaussians.field.opacity.numel()
        else:
            voxel_count = sum(fields.opacity.shape[0] for fields in gaussians)
            gaussian_count = sum(fields.opacity.numel() for fields in gaussians)
        metrics["generated_voxels"] = class_ids.new_tensor(voxel_count, dtype=torch.float64) / batch_size
        metrics["generated_gaussians"] = class_ids.new_tensor(gaussian_count, dtype=torch.float64) / batch_size
        metrics["rgb_psnr"] = sum(psnrs) / batch_size
        metrics["depth_mae_mm"] = sum(depth_maes) / batch_size
        metrics["seg_acc"] = sum(seg_accs) / batch_size
        depth_sums = torch.stack(depth_stats).mean(dim=0)
        depth_sums = torch.cat((depth_sums.sum(dim=1, keepdim=True), depth_sums), dim=1)
        for index, name in enumerate(("all", *FOREGROUND_SEMANTIC_NAMES)):
            metrics[f"_depth_reference_{name}"], metrics[f"_depth_hits_{name}"], metrics[f"_depth_error_mm_{name}"] = (
                depth_sums[:, index].unbind()
            )
        metrics["_foreground_squared_error"] = sum(foreground_errors) / batch_size
        metrics["_foreground_rgb_values"] = sum(foreground_values).double() / batch_size
        intersections = sum(seg_intersections).double() / batch_size
        unions = sum(seg_unions).double() / batch_size
        for name, intersection, union in zip(_SEMANTIC_NAMES, intersections, unions, strict=True):
            metrics[f"_seg_intersection_{name}"] = intersection
            metrics[f"_seg_union_{name}"] = union
    return totals, metrics


def summarize_render_metrics(report):
    """从全局累计量计算前景 PSNR、逐类 IoU 与深度覆盖和命中误差。"""
    error = report.pop("_foreground_squared_error")
    rgb_values = report.pop("_foreground_rgb_values")
    report["rgb_psnr_foreground"] = -10.0 * math.log10(max(error / rgb_values, 1e-8)) if rgb_values else None
    for name in _SEMANTIC_NAMES:
        intersection = report.pop(f"_seg_intersection_{name}")
        union = report.pop(f"_seg_union_{name}")
        report[f"seg_iou_{name}"] = intersection / union if union else None
    for name in ("all", *FOREGROUND_SEMANTIC_NAMES):
        reference = report.pop(f"_depth_reference_{name}")
        hits = report.pop(f"_depth_hits_{name}")
        error_mm = report.pop(f"_depth_error_mm_{name}")
        suffix = "" if name == "all" else f"_{name}"
        report[f"depth_coverage{suffix}"] = hits / reference if reference else None
        report[f"depth_hit_mae_mm{suffix}"] = error_mm / hits if hits else None
    return report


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


def perturb_latent(latent, settings):
    """解码前按概率向逐体素 RMS 归一化的 latent 注入轻度高斯噪声并重归一化。"""
    maximum = settings["latent_noise_max"]
    probability = settings["latent_noise_prob"]
    if not maximum or not probability:
        return latent
    shape = (latent.shape[0], 1, 1, 1, 1)
    sigma = torch.rand(shape, device=latent.device, dtype=torch.float32) * maximum
    active = None
    if probability < 1.0:
        active = torch.rand(shape, device=latent.device, dtype=torch.float32) < probability
        sigma = torch.where(active, sigma, sigma.new_zeros(()))
    values = latent.float()
    # detach 体素 RMS 尺度，避免全零体素在 vector_norm 反向求导产生 NaN。
    voxel_rms = torch.linalg.vector_norm(values.detach(), dim=1, keepdim=True) / math.sqrt(values.shape[1])
    noisy = values + torch.randn_like(values) * (sigma * voxel_rms)
    renormalized = normalize_latent(noisy.movedim(1, -1)).movedim(-1, 1)
    return torch.where(active, renormalized, values) if active is not None else renormalized
