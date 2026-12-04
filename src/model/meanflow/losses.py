"""VISReg、自适应加权MeanFlow与稳定性指标，支持冻结表征的预测头微调。

模块: src/model/meanflow/losses.py
依赖: torch, src.model.meanflow.world_model
读取配置: training（由模型传入）
对外接口: visreg_regularizer, global_visreg, meanflow_loss, world_model_loss
说明: 公式参考 arxiv:2606.02572 与 arxiv:2505.13447，未移植第三方代码。
"""

from contextlib import nullcontext
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend


def visreg_regularizer(z, slices, eps):
    """仅对[N,D]全局样本计算scale/shape/center；不接收局部token轴。"""
    if z.shape[0] < 2:
        zero = z.sum() * 0
        return {"scale": zero, "shape": zero, "center": zero}
    z = z.float()
    mean = z.mean(0)
    centered = z - mean
    std = centered.var(0, correction=0).add(eps).sqrt()
    directions = torch.randn(z.shape[1], slices, device=z.device)
    directions = directions / directions.norm(dim=0, keepdim=True).clamp_min(eps)
    projected = (centered / (std.detach() + eps)) @ directions
    quantiles = (torch.arange(z.shape[0], device=z.device, dtype=z.dtype) + .5) / z.shape[0]
    gaussian = torch.special.ndtri(quantiles)
    return {"scale": (std - 1).square().mean(),
            "shape": (projected.sort(dim=0).values - gaussian[:, None]).square().mean(),
            "center": mean.square().mean()}


def global_visreg(full, masked, cfg):
    """两视图在相同块/历史范围对齐，分布项直接作用于融合CLS。"""
    paired = full["cls_valid"] & masked["cls_valid"]
    a, b = full["cls"][paired], masked["cls"][paired]
    midpoint = (a + b) / 2
    invariance = ((a - midpoint).square().mean() + (b - midpoint).square().mean()) / 2 \
        if a.numel() else full["cls"].sum() * 0
    first = visreg_regularizer(full["cls"][full["cls_valid"]], cfg["visreg_slices"], cfg["visreg_eps"])
    second = visreg_regularizer(masked["cls"][masked["cls_valid"]], cfg["visreg_slices"], cfg["visreg_eps"])
    components = {name: (first[name] + second[name]) / 2 for name in first}
    regularization = sum(components.values())
    loss = (1 - cfg["visreg_mix"]) * invariance + cfg["visreg_mix"] * regularization
    return loss, {"invariance": invariance, **components}


def meanflow_loss(function, target, cfg, *, return_metrics=False):
    """目标/权重停梯度；每块对的内容与CLS等权，目标仍经带噪输入回传。

    return_metrics=True额外返回停止梯度的诊断指标；历史独立调用缺少权重配置时保留普通MSE。
    """
    batch = target.shape[0]
    times = (torch.randn(batch, 2, device=target.device) * cfg["time_std"]
             + cfg["time_mean"]).sigmoid()
    r, t = times.min(-1).values, times.max(-1).values
    r = torch.where(torch.rand(batch, device=target.device) < cfg["unequal_time_probability"], r, t)
    noise = torch.randn_like(target)
    z = (1 - t[:, None, None]) * target + t[:, None, None] * noise
    v = noise - target
    # 仅decoder需要JVP。使用原生Math后端，避免融合SDPA的forward-AD覆盖差异。
    with sdpa_kernel(SDPBackend.MATH):
        u, derivative = torch.func.jvp(function, (z, r, t),
                                       (v, torch.zeros_like(r), torch.ones_like(t)))
    # BF16解码时仍在FP32中形成校正项、目标和损失，避免相减先损失有效位。
    correction = (t - r)[:, None, None] * derivative.float()
    regression = (v.float() - correction).detach()
    error = (u.float() - regression.float()).square()

    def balanced_mean(squared):
        return (squared[:, :-1].mean((1, 2)) + squared[:, -1].mean(1)) / 2

    # 先得到每块对标量再加权；先求整个batch误差会让异常样本降低所有样本权重。
    per_pair = balanced_mean(error)
    if "meanflow_weight_power" in cfg:
        weights = (per_pair.detach() + cfg["meanflow_weight_eps"]).pow(-cfg["meanflow_weight_power"])
    else:
        weights = torch.ones_like(per_pair)  # 兼容历史独立损失调用的普通MSE定义。
    loss = (weights * per_pair).mean()
    if not return_metrics:
        return loss
    with torch.no_grad():
        correction_rms = balanced_mean(correction.detach().square()).mean().sqrt()
        velocity_rms = balanced_mean(v.detach().float().square()).mean().sqrt()
        residual = per_pair.detach().sqrt()
        quantiles = torch.quantile(residual, residual.new_tensor([.95, .99]))
        metrics = {"meanflow_raw_mse": per_pair.detach().mean(),
                   "meanflow_weight_mean": weights.detach().mean(),
                   "meanflow_correction_rms": correction_rms,
                   "meanflow_velocity_rms": velocity_rms,
                   "meanflow_correction_ratio": correction_rms / velocity_rms.clamp_min(torch.finfo(torch.float32).tiny),
                   "meanflow_residual_rms_p95": quantiles[0],
                   "meanflow_residual_rms_p99": quantiles[1],
                   "meanflow_unequal_fraction": (r != t).float().mean()}
    return loss, metrics


def world_model_loss(model, batch):
    from .world_model import sample_visibility
    cfg = model.config["training"]
    # 冻结表征仍随机遮蔽，但不保留编码器的反向图。
    with torch.no_grad() if model.head_only else nullcontext():
        full = model.encode(batch)
        valid_tokens = batch["block_valid"][..., None].expand_as(batch["dynamic"])
        visible = sample_visibility(valid_tokens, batch["dynamic"], cfg["mask_ratio"], cfg["dynamic_mask_gap"])
        masked = model.encode(batch, visible)
    pairs = batch["block_valid"][:, :-1] & batch["block_valid"][:, 1:]
    if not pairs.any():
        raise ValueError("训练至少需要两个相邻的完整帧块")
    target = torch.cat((full["features"][:, 1:], full["cls"][:, 1:, None]), 2)[pairs]
    condition = masked["features"][:, :-1][pairs]
    condition_visible = masked["visible"][:, :-1][pairs]
    actions = model.action_windows(batch["actions"])[pairs]
    _, positions, _ = model.content_geometry(1, target.device)
    function = lambda z, r, t: model.velocity(z, r, t, condition, condition_visible, actions, positions[0])
    prediction, diagnostics = meanflow_loss(function, target, cfg, return_metrics=True)
    reg, components = global_visreg(full, masked, cfg)
    with torch.no_grad():
        embeddings = full["cls"][full["cls_valid"]].float()
        std = embeddings.std(0, correction=0).mean()
        spectrum = torch.linalg.svdvals(embeddings - embeddings.mean(0)).square()
        probability = spectrum / spectrum.sum().clamp_min(cfg["visreg_eps"])
        effective_rank = torch.where(spectrum.sum() > cfg["visreg_eps"],
                                    (-(probability * probability.clamp_min(cfg["visreg_eps"]).log()).sum()).exp(),
                                    spectrum.new_zeros(()))
    return {"loss": prediction if model.head_only else prediction + cfg["visreg_weight"] * reg,
            "meanflow": prediction, "visreg": reg, "cls_std": std,
            "cls_effective_rank": effective_rank, **components, **diagnostics}
