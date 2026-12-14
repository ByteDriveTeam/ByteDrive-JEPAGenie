"""将 3D Gaussian 场通过 gsplat 或等价 PyTorch 参考光栅化器渲染为多视角 RGB、期望深度与语义概率。

模块: src/model/world3d/encoder_decoder/renderer.py
依赖: torch, numpy, .model（延迟导入 rotation_matrix 避免循环）, gsplat（可选 CUDA 后端）
读取配置: —
对外接口: RenderedViews, camera_matrices, matrix_to_quaternion, eval_sh_colors, render_gaussians
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F


_ALPHA_THRESHOLD = 1.0 / 255.0
_OPACITY_RECOVERY_FLOOR = 2.5 * _ALPHA_THRESHOLD  # 给投影到像素中心时的衰减留余量
_MAX_ALPHA = 0.999
_EPS2D = 0.3

_SH_C0 = 0.28209479177387814
_SH_C1 = 0.4886025119029199
_SH_C2 = (
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
)
_SH_C3 = (
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
)


@dataclass
class RenderedViews:
    """多视角渲染输出，形状以 [C,H,W,...] 排列。"""

    rgb: torch.Tensor
    depth: torch.Tensor
    semantic: torch.Tensor
    alpha: torch.Tensor


def camera_matrices(calibration, render_size=None):
    """将归档 OpenGL 相机标定转为 OpenCV viewmat [4,4] 与 COLMAP 半像素中心内参 K [3,3]。"""
    source_w = int(calibration["width"])
    source_h = int(calibration["height"])
    if render_size is None:
        width, height = source_w, source_h
    else:
        width, height = int(render_size[0]), int(render_size[1])
    k_src = np.asarray(calibration["K"], dtype=np.float64)
    fx, fy = float(k_src[0, 0]), float(k_src[1, 1])
    cx, cy = float(k_src[0, 2]), float(k_src[1, 2])
    sx = width / source_w
    sy = height / source_h
    k_cv = np.array([
        [fx * sx, 0.0, (cx + 0.5) * sx],
        [0.0, fy * sy, (cy + 0.5) * sy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)

    r_c2w = np.asarray(calibration["camera_to_world_R"], dtype=np.float64)
    t_c2w = np.asarray(calibration["camera_to_world_t"], dtype=np.float64)
    flip = np.diag([1.0, -1.0, -1.0])
    r_w2c = flip @ r_c2w.T
    t_w2c = -(r_w2c @ t_c2w)
    viewmat = np.eye(4, dtype=np.float32)
    viewmat[:3, :3] = r_w2c.astype(np.float32)
    viewmat[:3, 3] = t_w2c.astype(np.float32)
    return viewmat, k_cv, width, height


def matrix_to_quaternion(rotmat):
    """将 SO(3) 旋转矩阵 [...,3,3] 转为单位 wxyz 四元数 [...,4]（四分支数值稳定）。"""
    rotmat = rotmat.float()
    r00, r01, r02 = rotmat[..., 0, 0], rotmat[..., 0, 1], rotmat[..., 0, 2]
    r10, r11, r12 = rotmat[..., 1, 0], rotmat[..., 1, 1], rotmat[..., 1, 2]
    r20, r21, r22 = rotmat[..., 2, 0], rotmat[..., 2, 1], rotmat[..., 2, 2]

    t0 = (1.0 + r00 + r11 + r22).clamp_min(1e-12)
    s0 = 2.0 * t0.sqrt()
    q0 = torch.stack((0.25 * s0, (r21 - r12) / s0, (r02 - r20) / s0, (r10 - r01) / s0), dim=-1)

    t1 = (1.0 + r00 - r11 - r22).clamp_min(1e-12)
    s1 = 2.0 * t1.sqrt()
    q1 = torch.stack(((r21 - r12) / s1, 0.25 * s1, (r01 + r10) / s1, (r02 + r20) / s1), dim=-1)

    t2 = (1.0 - r00 + r11 - r22).clamp_min(1e-12)
    s2 = 2.0 * t2.sqrt()
    q2 = torch.stack(((r02 - r20) / s2, (r01 + r10) / s2, 0.25 * s2, (r12 + r21) / s2), dim=-1)

    t3 = (1.0 - r00 - r11 + r22).clamp_min(1e-12)
    s3 = 2.0 * t3.sqrt()
    q3 = torch.stack(((r10 - r01) / s3, (r02 + r20) / s3, (r12 + r21) / s3, 0.25 * s3), dim=-1)

    trace = r00 + r11 + r22
    cond0 = trace > 0.0
    cond1 = (r00 > r11) & (r00 > r22)
    cond2 = r11 > r22
    quat = torch.where(
        cond0[..., None],
        q0,
        torch.where(cond1[..., None], q1, torch.where(cond2[..., None], q2, q3)),
    )
    return quat / torch.linalg.vector_norm(quat, dim=-1, keepdim=True).clamp_min(1e-12)


def eval_sh_colors(sh_coeffs, means, cam_positions, sh_degree):
    """按相机观察方向在 [0,1] 求值 0..3 阶球谐颜色，返回 [C,N,3]。"""
    sh = sh_coeffs.float()
    c0 = _SH_C0 * sh[:, 0, :]
    result = c0.unsqueeze(0).expand(len(cam_positions), -1, -1)
    if sh_degree >= 1:
        dirs = F.normalize(means[None, :, :] - cam_positions[:, None, :], dim=-1, eps=1e-8)
        x, y, z = dirs.unbind(dim=-1)
        result = result - _SH_C1 * (
            y[..., None] * sh[None, :, 1] - z[..., None] * sh[None, :, 2] + x[..., None] * sh[None, :, 3]
        )
        if sh_degree >= 2:
            xx, yy, zz = x * x, y * y, z * z
            xy, yz, xz = x * y, y * z, x * z
            result = result + (
                _SH_C2[0] * xy[..., None] * sh[None, :, 4]
                + _SH_C2[1] * yz[..., None] * sh[None, :, 5]
                + _SH_C2[2] * (2.0 * zz - xx - yy)[..., None] * sh[None, :, 6]
                + _SH_C2[3] * xz[..., None] * sh[None, :, 7]
                + _SH_C2[4] * (xx - yy)[..., None] * sh[None, :, 8]
            )
            if sh_degree >= 3:
                result = result + (
                    _SH_C3[0] * (y * (3.0 * xx - yy))[..., None] * sh[None, :, 9]
                    + _SH_C3[1] * (xy * z)[..., None] * sh[None, :, 10]
                    + _SH_C3[2] * (y * (4.0 * zz - xx - yy))[..., None] * sh[None, :, 11]
                    + _SH_C3[3] * (z * (2.0 * zz - 3.0 * xx - 3.0 * yy))[..., None] * sh[None, :, 12]
                    + _SH_C3[4] * (x * (4.0 * zz - xx - yy))[..., None] * sh[None, :, 13]
                    + _SH_C3[5] * (z * (xx - yy))[..., None] * sh[None, :, 14]
                    + _SH_C3[6] * (x * (xx - 3.0 * yy))[..., None] * sh[None, :, 15]
                )
    return torch.sigmoid(result)


def _has_gsplat():
    try:
        import gsplat  # noqa: F401
        return True
    except ImportError:
        return False


def _rasterize_gsplat(means, quats, scales, opacities, features, viewmats, Ks, width, height,
                      near_plane, far_plane):
    from gsplat import rasterization

    render_colors, render_alphas, _ = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=features,
        viewmats=viewmats,
        Ks=Ks,
        width=width,
        height=height,
        near_plane=near_plane,
        far_plane=far_plane,
        eps2d=_EPS2D,
        sh_degree=None,
        render_mode="RGB+ED",
        packed=True,
    )
    rgb = render_colors[..., :3]
    semantic = render_colors[..., 3:-1]
    depth = render_colors[..., -1]
    alpha = render_alphas[..., 0]
    return RenderedViews(rgb=rgb, depth=depth, semantic=semantic, alpha=alpha)


def _rasterize_torch(means, rotmats, scales, opacities, features, viewmats, Ks, width, height,
                     near_plane, far_plane, chunk_size=128):
    """纯 PyTorch 可微 EWA 3DGS 参考光栅化器，用于 CPU 单元测试与无 CUDA 环境对照。"""
    device = means.device
    num_cams = viewmats.shape[0]
    num_feats = features.shape[-1]

    r_w2c = viewmats[:, :3, :3]
    t_w2c = viewmats[:, :3, 3]
    t_cam = torch.einsum("cij,nj->cni", r_w2c, means) + t_w2c[:, None, :]
    z = t_cam[..., 2]
    valid_z = (z > near_plane) & (z < far_plane)
    z_safe = torch.where(valid_z, z, z.new_ones(()))

    basis = rotmats * scales[:, None, :]
    cov_w = basis @ basis.mT
    cov_c = r_w2c[:, None] @ cov_w[None, :] @ r_w2c[:, None].mT

    fx = Ks[:, 0, 0][:, None]
    fy = Ks[:, 1, 1][:, None]
    cx = Ks[:, 0, 2][:, None]
    cy = Ks[:, 1, 2][:, None]
    tx, ty = t_cam[..., 0], t_cam[..., 1]

    # 限制视锥外切向偏移，避免近裁剪面投影雅可比发散。
    lim_x = 1.3 * (0.5 * width / fx.clamp_min(1e-6))
    lim_y = 1.3 * (0.5 * height / fy.clamp_min(1e-6))
    tx_clamped = tx.clamp(min=-lim_x * z_safe, max=lim_x * z_safe)
    ty_clamped = ty.clamp(min=-lim_y * z_safe, max=lim_y * z_safe)

    inv_z = 1.0 / z_safe
    inv_z2 = inv_z * inv_z
    j00 = fx * inv_z
    j02 = -fx * tx_clamped * inv_z2
    j11 = fy * inv_z
    j12 = -fy * ty_clamped * inv_z2
    j_mat = torch.zeros((num_cams, len(means), 2, 3), device=device, dtype=means.dtype)
    j_mat[..., 0, 0] = j00
    j_mat[..., 0, 2] = j02
    j_mat[..., 1, 1] = j11
    j_mat[..., 1, 2] = j12

    cov2d = j_mat @ cov_c @ j_mat.mT
    cov00 = cov2d[..., 0, 0] + _EPS2D
    cov01 = cov2d[..., 0, 1]
    cov11 = cov2d[..., 1, 1] + _EPS2D
    det = (cov00 * cov11 - cov01 * cov01).clamp_min(1e-6)
    inv_cov00 = cov11 / det
    inv_cov01 = -cov01 / det
    inv_cov11 = cov00 / det

    px = fx * (tx * inv_z) + cx
    py = fy * (ty * inv_z) + cy
    mid = 0.5 * (cov00 + cov11)
    disc = ((0.5 * (cov00 - cov11)).square() + cov01.square()).sqrt()
    radius = 3.0 * (mid + disc).clamp_min(1e-6).sqrt()
    on_screen = (
        valid_z
        & (px + radius >= 0.0) & (px - radius <= width)
        & (py + radius >= 0.0) & (py - radius <= height)
    )

    grid_x = torch.arange(width, device=device, dtype=means.dtype) + 0.5
    grid_y = torch.arange(height, device=device, dtype=means.dtype) + 0.5
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")

    depth_sort_key = z.masked_fill(~on_screen, torch.inf)
    order = torch.argsort(depth_sort_key, dim=-1)
    max_valid = int(on_screen.sum(dim=-1).max().item())
    if max_valid == 0:
        zero = means.sum() * 0.0 + features.sum() * 0.0 + opacities.sum() * 0.0
        return RenderedViews(
            rgb=zero.expand(num_cams, height, width, 3).clone(),
            depth=zero.expand(num_cams, height, width).clone(),
            semantic=zero.expand(num_cams, height, width, num_feats - 3).clone(),
            alpha=zero.expand(num_cams, height, width).clone(),
        )
    order = order[:, :max_valid]
    cam_ids = torch.arange(num_cams, device=device)[:, None]

    t_running = torch.ones((num_cams, height, width), device=device, dtype=means.dtype)
    acc_feat = torch.zeros((num_cams, height, width, num_feats), device=device, dtype=means.dtype)
    acc_depth = torch.zeros((num_cams, height, width), device=device, dtype=means.dtype)
    acc_alpha = torch.zeros((num_cams, height, width), device=device, dtype=means.dtype)

    for start in range(0, max_valid, chunk_size):
        idx = order[:, start:start + chunk_size]
        valid_c = on_screen[cam_ids, idx]
        px_c = px[cam_ids, idx][:, None, None, :]
        py_c = py[cam_ids, idx][:, None, None, :]
        dx = xx[None, :, :, None] - px_c
        dy = yy[None, :, :, None] - py_c
        ic00 = inv_cov00[cam_ids, idx][:, None, None, :]
        ic01 = inv_cov01[cam_ids, idx][:, None, None, :]
        ic11 = inv_cov11[cam_ids, idx][:, None, None, :]
        power = -0.5 * (ic00 * dx * dx + 2.0 * ic01 * dx * dy + ic11 * dy * dy)
        alpha_g = (opacities[idx][:, None, None, :] * torch.exp(power.clamp_max(0.0))).clamp_max(_MAX_ALPHA)
        keep = valid_c[:, None, None, :] & (alpha_g >= _ALPHA_THRESHOLD)
        alpha_g = torch.where(keep, alpha_g, alpha_g.new_zeros(()))
        one_minus = 1.0 - alpha_g
        if idx.shape[1] > 1:
            prefix = torch.cumprod(one_minus[..., :-1], dim=-1)
            t_excl = torch.cat((torch.ones_like(one_minus[..., :1]), prefix), dim=-1)
        else:
            t_excl = torch.ones_like(one_minus)
        weights = t_running[..., None] * t_excl * alpha_g
        feat_c = features[cam_ids, idx]
        z_c = z[cam_ids, idx][:, None, None, :]
        acc_feat = acc_feat + torch.einsum("chwg,cgf->chwf", weights, feat_c)
        acc_depth = acc_depth + (weights * z_c).sum(dim=-1)
        acc_alpha = acc_alpha + weights.sum(dim=-1)
        t_running = t_running * one_minus.prod(dim=-1)

    expected_depth = torch.where(acc_alpha > 0.0, acc_depth / acc_alpha.clamp_min(1e-6), acc_depth * 0.0)
    return RenderedViews(
        rgb=acc_feat[..., :3],
        depth=expected_depth,
        semantic=acc_feat[..., 3:],
        alpha=acc_alpha,
    )


def render_gaussians(center, scale, rotation, opacity, color, semantic, viewmats, Ks, width, height,
                     *, sh_degree, near_plane=0.01, far_plane=3.0, backend="auto", recovery_voxels=None):
    """过滤零不透明度 Gaussian 并渲染多视角。训练可传入布尔占用网格 [X,Y,Z] 恢复重建梯度。"""
    from .model import rotation_matrix

    device_type = center.device.type
    with torch.autocast(device_type, enabled=False):
        opacity = opacity.float()
        if recovery_voxels is not None:
            if opacity.ndim != 4 or recovery_voxels.shape != opacity.shape[:-1] or recovery_voxels.dtype != torch.bool:
                raise ValueError("recovery_voxels 必须是与 opacity [X,Y,Z,K] 对齐的布尔占用网格")
            # 训练前向只提升占用体素，反向保留对原始解码不透明度的梯度。
            original = opacity.detach()
            floored = torch.where(recovery_voxels[..., None], original.clamp_min(_OPACITY_RECOVERY_FLOOR), original)
            opacity = floored + (opacity - original)
        if center.ndim > 2:
            center = center.flatten(0, -2)
            scale = scale.flatten(0, -2)
            rotation = rotation.flatten(0, -2)
            color = color.flatten(0, -3)
            semantic = semantic.flatten(0, -2)

        center = center.float()
        scale = scale.float()
        rotation = rotation.float()
        opacity = opacity.flatten()
        color = color.float()
        semantic = semantic.float()
        viewmats = viewmats.float()
        Ks = Ks.float()

        num_cams = viewmats.shape[0]
        num_sem = semantic.shape[-1]
        active = opacity > 0.0
        if not active.any():
            zero = (
                center.sum() * 0.0
                + scale.sum() * 0.0
                + rotation.sum() * 0.0
                + opacity.sum() * 0.0
                + color.sum() * 0.0
                + semantic.sum() * 0.0
            )
            return RenderedViews(
                rgb=zero.expand(num_cams, height, width, 3).clone(),
                depth=zero.expand(num_cams, height, width).clone(),
                semantic=zero.expand(num_cams, height, width, num_sem).clone(),
                alpha=zero.expand(num_cams, height, width).clone(),
            )

        means_a = center[active]
        scales_a = scale[active]
        opacities_a = opacity[active]
        rotmats_a = rotation_matrix(rotation[active])
        cam_positions = -(viewmats[:, :3, :3].mT @ viewmats[:, :3, 3:4]).squeeze(-1)
        rgb_per_cam = eval_sh_colors(color[active], means_a, cam_positions, sh_degree)
        sem_per_cam = semantic[active][None].expand(num_cams, -1, -1)
        features = torch.cat((rgb_per_cam, sem_per_cam), dim=-1)

        chosen = backend
        if chosen == "auto":
            if center.is_cuda:
                if not _has_gsplat():
                    raise ImportError("CUDA 3DGS 训练与渲染需要安装 gsplat，请在训练环境中安装 gsplat")
                chosen = "gsplat"
            else:
                chosen = "torch"
        if chosen == "gsplat":
            quats_a = matrix_to_quaternion(rotmats_a)
            return _rasterize_gsplat(
                means_a, quats_a, scales_a, opacities_a, features,
                viewmats, Ks, width, height, near_plane, far_plane,
            )
        if chosen == "torch":
            return _rasterize_torch(
                means_a, rotmats_a, scales_a, opacities_a, features,
                viewmats, Ks, width, height, near_plane, far_plane,
            )
        raise ValueError(f"不支持的 3DGS 渲染后端: {backend}")
