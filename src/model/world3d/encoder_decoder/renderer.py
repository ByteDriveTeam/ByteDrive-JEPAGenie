"""剔除视锥外 Gaussian 后计算颜色，并渲染多视角 RGB、期望深度与语义概率。

模块: src/model/world3d/encoder_decoder/renderer.py
依赖: torch, numpy, 标准库, .checks, .model, .gaussian_features_cuda 与 .gaussian_covariance_cuda（可选 Triton CUDA 后端）, gsplat（可选 CUDA 后端）
读取配置: —
对外接口: RenderedViews, camera_matrices, matrix_to_quaternion, eval_sh_colors, prepare_gsplat_field,
    render_gaussians, render_gaussian_views, render_gaussian_group, render_packed_gaussian_frames,
    world_covariance, pack_covariance
"""

from dataclasses import dataclass
from functools import cache
from inspect import signature
from math import ceil

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .checks import supports_triton_cuda


_ALPHA_THRESHOLD = 1.0 / 255.0
_MAX_ALPHA = 0.999
_EPS2D = 0.3
_TORCH_RASTER_TILE = 64
_DEPTH_ALPHA_MIN = 1e-6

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


def _sh_colors(sh, directions, sh_degree):
    result = _SH_C0 * sh[..., 0, :]
    if sh_degree >= 1:
        dirs = F.normalize(directions, dim=-1, eps=1e-8)
        x, y, z = dirs.unbind(dim=-1)
        result = result - _SH_C1 * (
            y[..., None] * sh[..., 1, :] - z[..., None] * sh[..., 2, :] + x[..., None] * sh[..., 3, :]
        )
        if sh_degree >= 2:
            xx, yy, zz = x * x, y * y, z * z
            xy, yz, xz = x * y, y * z, x * z
            result = result + (
                _SH_C2[0] * xy[..., None] * sh[..., 4, :]
                + _SH_C2[1] * yz[..., None] * sh[..., 5, :]
                + _SH_C2[2] * (2.0 * zz - xx - yy)[..., None] * sh[..., 6, :]
                + _SH_C2[3] * xz[..., None] * sh[..., 7, :]
                + _SH_C2[4] * (xx - yy)[..., None] * sh[..., 8, :]
            )
            if sh_degree >= 3:
                result = result + (
                    _SH_C3[0] * (y * (3.0 * xx - yy))[..., None] * sh[..., 9, :]
                    + _SH_C3[1] * (xy * z)[..., None] * sh[..., 10, :]
                    + _SH_C3[2] * (y * (4.0 * zz - xx - yy))[..., None] * sh[..., 11, :]
                    + _SH_C3[3] * (z * (2.0 * zz - 3.0 * xx - 3.0 * yy))[..., None] * sh[..., 12, :]
                    + _SH_C3[4] * (x * (4.0 * zz - xx - yy))[..., None] * sh[..., 13, :]
                    + _SH_C3[5] * (z * (xx - yy))[..., None] * sh[..., 14, :]
                    + _SH_C3[6] * (x * (xx - 3.0 * yy))[..., None] * sh[..., 15, :]
                )
    return torch.sigmoid(result)


def eval_sh_colors(sh_coeffs, means, cam_positions, sh_degree):
    """按相机观察方向在 [0,1] 求值 0..3 阶球谐颜色，返回 [C,N,3]。"""
    directions = means[None, :, :] - cam_positions[:, None, :] if sh_degree >= 1 else None
    return _sh_colors(sh_coeffs.float(), directions, sh_degree).expand(len(cam_positions), -1, -1)


def _visible_colors(sh, means, viewmats, camera_ids, gaussian_ids, sh_degree, source_ids):
    directions = None
    if sh_degree >= 1:
        positions = -(viewmats[:, :3, :3].mT @ viewmats[:, :3, 3:4]).squeeze(-1)
        directions = means[gaussian_ids] - positions[camera_ids]
    return _sh_colors(sh[source_ids].float(), directions, sh_degree)


def _visible_features(sh, means, viewmats, camera_ids, gaussian_ids, sh_degree, source_ids, semantic, depths, opacity,
                      *, feature_backend="torch"):
    if (feature_backend == "triton" and sh_degree == 1 and sh.shape[1:] == (4, 3) and semantic.shape[1] == 4
            and len(gaussian_ids) and means.dtype == depths.dtype == opacity.dtype == torch.float32
            and supports_triton_cuda(means.device)):
        from .gaussian_features_cuda import visible_gaussian_features

        return visible_gaussian_features(sh, means, viewmats, camera_ids, gaussian_ids, source_ids,
                                         semantic, depths, opacity)
    rgb = _visible_colors(sh, means, viewmats, camera_ids, gaussian_ids, sh_degree, source_ids)
    return torch.cat((rgb, semantic[source_ids].float(), depths[:, None]), dim=-1), opacity[gaussian_ids]


def _empty_views(shape, num_sem, *fields):
    zero = sum(field.float().sum() * 0.0 for field in fields if field is not None)
    return RenderedViews(rgb=zero.expand(*shape, 3).clone(), depth=zero.expand(shape).clone(),
                         semantic=zero.expand(*shape, num_sem).clone(), alpha=zero.expand(shape).clone())


def _expected_depth(acc_depth, alpha):
    """由累计深度与累计不透明度计算期望深度，低覆盖像素置零以防边缘极值噪点。"""
    return torch.where(alpha > _DEPTH_ALPHA_MIN, acc_depth / alpha.clamp_min(_DEPTH_ALPHA_MIN), acc_depth * 0.0)


def world_covariance(scale, rotmats, world_stretch=None):
    """先构造旋转后的高斯，再沿世界 XYZ 轴缩放它的协方差。"""
    basis = rotmats * scale[..., None, :]
    if world_stretch is not None:
        basis = basis * world_stretch[..., :, None]
    return basis @ basis.mT


def pack_covariance(covariance):
    """将对称协方差打包为 gsplat 的六个上三角元素。"""
    return covariance[..., (0, 0, 0, 1, 1, 2), (0, 1, 2, 1, 2, 2)]


def _has_gsplat():
    try:
        import gsplat  # noqa: F401
        return True
    except ImportError:
        return False


@cache
def _gsplat_packed_options(project, intersect):
    """识别 gsplat 1.4 至 1.5.x 的公开参数差异。"""
    return "opacities" in signature(project).parameters, "n_images" in signature(intersect).parameters


def _rasterize_gsplat(means, quats, scales, opacities, active, sh, semantic, viewmats, Ks, width, height,
                      near_plane, far_plane, sh_degree, *, covars=None, gaussian_frames=None, camera_frames=None,
                      feature_backend="torch"):
    from gsplat import fully_fused_projection, isect_offset_encode, isect_tiles, rasterize_to_pixels

    opacity_bounds, image_ids = _gsplat_packed_options(fully_fused_projection, isect_tiles)
    projection = fully_fused_projection(
        means, covars, quats, scales, viewmats, Ks, width, height, eps2d=_EPS2D,
        near_plane=near_plane, far_plane=far_plane, packed=True,
        **({"opacities": opacities} if opacity_bounds else {}),
    )
    # 单场景投影，较新 gsplat 在相机索引前额外返回 batch_ids。
    camera_ids, gaussian_ids, radii, means2d, depths, conics, _ = projection[-7:]
    cams = len(viewmats)
    if not gaussian_ids.numel():
        return _empty_views((cams, height, width), semantic.shape[-1],
                            means, scales, quats, opacities, sh, semantic, covars)
    if gaussian_frames is not None:
        visible = gaussian_frames[gaussian_ids] == camera_frames[camera_ids]
        radii = torch.where(visible if radii.ndim == 1 else visible[:, None], radii, 0)

    tile_size = 16
    tile_width, tile_height = ceil(width / tile_size), ceil(height / tile_size)
    camera_args = ({"n_images": cams, "image_ids": camera_ids} if image_ids
                   else {"n_cameras": cams, "camera_ids": camera_ids})
    _, intersections, flatten_ids = isect_tiles(
        means2d, radii, depths, tile_size, tile_width, tile_height, packed=True, gaussian_ids=gaussian_ids,
        **camera_args,
    )
    offsets = isect_offset_encode(intersections, cams, tile_width, tile_height)
    source_ids = gaussian_ids if active is None else active[gaussian_ids]
    features, visible_opacities = _visible_features(
        sh, means, viewmats, camera_ids, gaussian_ids, sh_degree, source_ids, semantic, depths, opacities,
        feature_backend=feature_backend,
    )
    rendered = [rasterize_to_pixels(
        means2d, conics, channels, visible_opacities, width, height, tile_size, offsets, flatten_ids, packed=True,
    ) for channels in features.split(32, dim=-1)]
    pixels, alphas = rendered[0]
    if len(rendered) > 1:
        pixels = torch.cat([images for images, _ in rendered], dim=-1)
    alpha = alphas[..., 0]
    return RenderedViews(rgb=pixels[..., :3], depth=_expected_depth(pixels[..., -1], alpha),
                         semantic=pixels[..., 3:-1], alpha=alpha)


def _rasterize_torch(means, rotmats, scales, opacities, active, sh, semantic, viewmats, Ks, width, height,
                     near_plane, far_plane, sh_degree, chunk_size=128, *, stretch=None, cov_w=None):
    """纯 PyTorch 可微 EWA 3DGS 参考光栅化器，用于 CPU 单元测试与无 CUDA 环境对照。"""
    device = means.device
    num_cams = viewmats.shape[0]
    num_feats = 3 + semantic.shape[-1]

    r_w2c = viewmats[:, :3, :3]
    t_w2c = viewmats[:, :3, 3]
    t_cam = torch.einsum("cij,nj->cni", r_w2c, means) + t_w2c[:, None, :]
    z = t_cam[..., 2]
    valid_z = (z > near_plane) & (z < far_plane)
    z_safe = torch.where(valid_z, z, z.new_ones(()))

    cov_w = world_covariance(scales, rotmats, stretch) if cov_w is None else cov_w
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
        return _empty_views((num_cams, height, width), num_feats - 3,
                            means, scales, rotmats, opacities, sh, semantic, stretch)
    order = order[:, :max_valid]
    cam_ids = torch.arange(num_cams, device=device)[:, None]
    visible_cameras, visible_columns = on_screen[cam_ids, order].nonzero(as_tuple=True)
    visible_gaussians = order[visible_cameras, visible_columns]
    source_ids = visible_gaussians if active is None else active[visible_gaussians]
    rgb = _visible_colors(sh, means, viewmats, visible_cameras, visible_gaussians, sh_degree, source_ids)
    features = F.pad(torch.cat((rgb, semantic[source_ids].float()), dim=-1), (0, 0, 1, 0))
    # 索引 0 对应透射率批处理中的填充槽。
    feature_indices = torch.zeros_like(order)
    feature_indices[visible_cameras, visible_columns] = torch.arange(1, len(features), device=device)

    def composite(camera_ids, indices, feature_ids, x, y):
        t_running = torch.ones((len(camera_ids), *x.shape), device=device, dtype=means.dtype)
        acc_feat = torch.zeros((len(camera_ids), *x.shape, num_feats), device=device, dtype=means.dtype)
        acc_depth = torch.zeros((len(camera_ids), *x.shape), device=device, dtype=means.dtype)
        acc_alpha = torch.zeros((len(camera_ids), *x.shape), device=device, dtype=means.dtype)

        for start in range(0, indices.shape[1], chunk_size):
            idx = indices[:, start:start + chunk_size]
            valid_c = on_screen[camera_ids, idx]
            px_c = px[camera_ids, idx][:, None, None, :]
            py_c = py[camera_ids, idx][:, None, None, :]
            dx = x[None, :, :, None] - px_c
            dy = y[None, :, :, None] - py_c
            ic00 = inv_cov00[camera_ids, idx][:, None, None, :]
            ic01 = inv_cov01[camera_ids, idx][:, None, None, :]
            ic11 = inv_cov11[camera_ids, idx][:, None, None, :]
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
            feat_c = features[feature_ids[:, start:start + chunk_size]]
            z_c = z[camera_ids, idx][:, None, None, :]
            acc_feat = acc_feat + torch.einsum("chwg,cgf->chwf", weights, feat_c)
            acc_depth = acc_depth + (weights * z_c).sum(dim=-1)
            acc_alpha = acc_alpha + weights.sum(dim=-1)
            t_running = t_running * one_minus.prod(dim=-1)

        if not indices.numel():
            zero = (px.sum() + py.sum() + inv_cov00.sum() + inv_cov01.sum() + inv_cov11.sum()
                    + opacities.sum() + features.sum() + z.sum()) * 0.0
            acc_feat, acc_depth, acc_alpha = acc_feat + zero, acc_depth + zero, acc_alpha + zero
        return acc_feat, acc_depth, acc_alpha

    tile = _TORCH_RASTER_TILE
    if width * height <= 4 * tile * tile:
        acc_feat, acc_depth, acc_alpha = composite(cam_ids, order, feature_indices, xx, yy)
    else:
        # 原图分块使用实际 alpha 阈值的包围盒，避免保留全图的反向缓存。
        with torch.no_grad():
            cutoff = 2 * (opacities / _ALPHA_THRESHOLD).clamp_min(1).log()
            reliable = (cov00 * cov11 - cov01.square()) >= 1e-6
            rx = torch.where(reliable, (cutoff * cov00).clamp_min(0).sqrt() + 0.5, torch.inf)
            ry = torch.where(reliable, (cutoff * cov11).clamp_min(0).sqrt() + 0.5, torch.inf)
            left, right = px - rx, px + rx
            top, bottom = py - ry, py + ry

        cameras = []
        for camera in range(num_cams):
            camera_order = order[camera]
            visible = on_screen[camera, camera_order]
            rows = []
            for y0 in range(0, height, tile):
                y1 = min(y0 + tile, height)
                in_row = visible & (top[camera, camera_order] <= y1) & (bottom[camera, camera_order] >= y0)
                blocks = []
                for x0 in range(0, width, tile):
                    x1 = min(x0 + tile, width)
                    inside = in_row & (left[camera, camera_order] <= x1) & (right[camera, camera_order] >= x0)
                    blocks.append(composite(cam_ids[camera:camera + 1], camera_order[inside][None],
                                            feature_indices[camera, inside][None],
                                            xx[y0:y1, x0:x1], yy[y0:y1, x0:x1]))
                rows.append(tuple(torch.cat(parts, dim=2) for parts in zip(*blocks, strict=True)))
            cameras.append(tuple(torch.cat(parts, dim=1) for parts in zip(*rows, strict=True)))
        acc_feat, acc_depth, acc_alpha = (torch.cat(parts, dim=0) for parts in zip(*cameras, strict=True))

    expected_depth = _expected_depth(acc_depth, acc_alpha)
    return RenderedViews(
        rgb=acc_feat[..., :3],
        depth=expected_depth,
        semantic=acc_feat[..., 3:],
        alpha=acc_alpha,
    )


def _world_covariance_packed(scale, rotation, stretch, orthonormal, backend):
    from .model import rotation_matrix

    if backend == "triton" and stretch is not None and orthonormal and supports_triton_cuda(scale.device):
        from .gaussian_covariance_cuda import packed_world_covariance

        return packed_world_covariance(scale, rotation, stretch)
    return pack_covariance(world_covariance(scale, rotation_matrix(rotation, orthonormal=orthonormal), stretch))


@dataclass
class _PreparedField:
    means: torch.Tensor
    quats: torch.Tensor | None
    scales: torch.Tensor | None
    covars: torch.Tensor | None
    opacity: torch.Tensor
    color: torch.Tensor
    semantic: torch.Tensor


def _resolve_backend(backend, device):
    if backend == "auto":
        if device.type == "cuda":
            if not _has_gsplat():
                raise ImportError("CUDA 3DGS 训练与渲染需要安装 gsplat，请在训练环境中安装 gsplat")
            return "gsplat"
        return "torch"
    if backend not in ("gsplat", "torch"):
        raise ValueError(f"不支持的 3DGS 渲染后端: {backend}")
    return backend


def prepare_gsplat_field(field, *, covariance_backend="torch"):
    """预计算与相机分辨率无关的扁平化高斯参数与 3D 协方差或四元数。"""
    from .model import rotation_matrix

    with torch.autocast(field.center.device.type, enabled=False):
        opacity = field.opacity.float().flatten()
        if not opacity.numel():
            return None
        stretch = (field.world_stretch.expand_as(field.scale).reshape(-1, 3).float()
                   if field.world_stretch is not None else None)
        center = field.center.flatten(0, -2) if field.center.ndim > 2 else field.center
        scale = field.scale.flatten(0, -2) if field.scale.ndim > 2 else field.scale
        rotation = field.rotation.flatten(0, -2) if field.rotation.ndim > 2 else field.rotation
        color = field.color.flatten(0, -3) if field.color.ndim > 3 else field.color
        semantic = field.semantic.flatten(0, -2) if field.semantic.ndim > 2 else field.semantic
        means = center.float()
        scales = scale.float()
        rotation_f = rotation.float()
        if stretch is None:
            quats = matrix_to_quaternion(rotation_matrix(rotation_f, orthonormal=field.rotation_orthonormal))
            covars = None
        else:
            covars = _world_covariance_packed(scales, rotation_f, stretch, field.rotation_orthonormal,
                                              covariance_backend)
            quats = scales = None
        return _PreparedField(means, quats, scales, covars, opacity, color, semantic)


def _render_prepared_gsplat(field, prepared, viewmats, Ks, width, height, *, sh_degree, near_plane, far_plane,
                            gaussian_frames=None, camera_frames=None, feature_backend="torch"):
    with torch.autocast(field.center.device.type, enabled=False):
        if prepared is None:
            return _empty_frame(field, {"viewmat": viewmats}, height, width)
        return _rasterize_gsplat(
            prepared.means, prepared.quats, prepared.scales, prepared.opacity, None,
            prepared.color, prepared.semantic, viewmats.float(), Ks.float(), width, height,
            near_plane, far_plane, sh_degree, covars=prepared.covars,
            gaussian_frames=gaussian_frames, camera_frames=camera_frames,
            feature_backend=feature_backend,
        )


def render_gaussian_views(field, views, *, sh_degree, near_plane=0.01, far_plane=3.0, backend="auto",
                          feature_backend="torch", covariance_backend="torch"):
    """对同一帧高斯跨多个分辨率相机组只计算一次 3D 协方差并逐组渲染。"""
    from .model import rotation_matrix

    chosen = _resolve_backend(backend, field.center.device)
    if not field.opacity.numel():
        return tuple(_empty_frame(field, group, group["rgb"].shape[1], group["rgb"].shape[2]) for group in views)
    if chosen == "gsplat":
        prepared = prepare_gsplat_field(field, covariance_backend=covariance_backend)
        return tuple(
            _render_prepared_gsplat(
                field, prepared, group["viewmat"], group["K"], group["rgb"].shape[2], group["rgb"].shape[1],
                sh_degree=sh_degree, near_plane=near_plane, far_plane=far_plane, feature_backend=feature_backend,
            )
            for group in views
        )
    with torch.autocast(field.center.device.type, enabled=False):
        opacity = field.opacity.float().flatten()
        stretch = (field.world_stretch.expand_as(field.scale).reshape(-1, 3).float()
                   if field.world_stretch is not None else None)
        center = field.center.flatten(0, -2) if field.center.ndim > 2 else field.center
        scale = field.scale.flatten(0, -2) if field.scale.ndim > 2 else field.scale
        rotation = field.rotation.flatten(0, -2) if field.rotation.ndim > 2 else field.rotation
        color = field.color.flatten(0, -3) if field.color.ndim > 3 else field.color
        semantic = field.semantic.flatten(0, -2) if field.semantic.ndim > 2 else field.semantic
        means = center.float()
        scales = scale.float()
        rotmats = rotation_matrix(rotation.float(), orthonormal=field.rotation_orthonormal)
        cov_w = world_covariance(scales, rotmats, stretch)
        return tuple(
            _rasterize_torch(
                means, rotmats, scales, opacity, None, color, semantic,
                group["viewmat"].float(), group["K"].float(), group["rgb"].shape[2], group["rgb"].shape[1],
                near_plane, far_plane, sh_degree, stretch=stretch, cov_w=cov_w,
            )
            for group in views
        )


def render_gaussians(center, scale, rotation, opacity, color, semantic, viewmats, Ks, width, height,
                     *, sh_degree, near_plane=0.01, far_plane=3.0, backend="auto", all_active=False,
                     rotation_orthonormal=False, world_stretch=None, gaussian_frames=None, camera_frames=None,
                     feature_backend="torch", covariance_backend="torch"):
    """渲染 Gaussian。解码器保证 all_active 路径只传入已选中的槽位。"""
    from .model import rotation_matrix

    device_type = center.device.type
    with torch.autocast(device_type, enabled=False):
        opacity = opacity.float()
        stretch = (world_stretch.expand_as(scale).reshape(-1, 3).float()
                   if world_stretch is not None else None)
        if center.ndim > 2:
            center = center.flatten(0, -2)
            scale = scale.flatten(0, -2)
            rotation = rotation.flatten(0, -2)
            color = color.flatten(0, -3)
            semantic = semantic.flatten(0, -2)

        opacity = opacity.flatten()
        viewmats = viewmats.float()
        Ks = Ks.float()

        active = None if all_active else (opacity > 0.0).nonzero(as_tuple=True)[0]
        if not opacity.numel() or (active is not None and not active.numel()):
            return _empty_views((len(viewmats), height, width), semantic.shape[-1],
                                center, scale, rotation, opacity, color, semantic, stretch)

        if active is not None:
            center, scale, opacity, rotation = (field[active] for field in (center, scale, opacity, rotation))
            if stretch is not None:
                stretch = stretch[active]
        means_a = center.float()
        scales_a = scale.float()
        opacities_a = opacity
        rotation_a = rotation.float()

        chosen = _resolve_backend(backend, center.device)
        if chosen == "gsplat":
            if stretch is None:
                quats_a = matrix_to_quaternion(rotation_matrix(rotation_a, orthonormal=rotation_orthonormal))
                covars = None
            else:
                covars = _world_covariance_packed(scales_a, rotation_a, stretch, rotation_orthonormal, covariance_backend)
                quats_a = scales_a = None
            return _rasterize_gsplat(
                means_a, quats_a, scales_a, opacities_a, active, color, semantic,
                viewmats, Ks, width, height, near_plane, far_plane, sh_degree, covars=covars,
                gaussian_frames=gaussian_frames, camera_frames=camera_frames,
                feature_backend=feature_backend,
            )
        if chosen == "torch":
            rotmats_a = rotation_matrix(rotation_a, orthonormal=rotation_orthonormal)
            return _rasterize_torch(
                means_a, rotmats_a, scales_a, opacities_a, active, color, semantic,
                viewmats, Ks, width, height, near_plane, far_plane, sh_degree, stretch=stretch,
            )
        raise ValueError(f"不支持的 3DGS 渲染后端: {backend}")


def _empty_frame(field, views, height, width):
    stretch = getattr(field, "world_stretch", None)
    geometry = () if stretch is None else (stretch,)
    return _empty_views((len(views["viewmat"]), height, width), field.semantic.shape[-1],
                        field.center, field.scale, field.rotation, field.opacity,
                        field.color, field.semantic, *geometry)


def render_gaussian_group(fields, views, height, width, *, sh_degree, near_plane, far_plane, feature_backend="torch",
                          covariance_backend="torch", prepared=None):
    """投影并光栅化同分辨率场景组，保留空帧零梯度路径与各自相机数量。"""
    if fields and fields[0].center.is_cuda and torch.is_grad_enabled():
        # gsplat 1.5.3 的 packed 投影反传按场景局部 ID 归并 warp 通道，
        # 逐场景独立启动可保证归约域内 ID 唯一。
        if prepared is not None:
            return [
                _render_prepared_gsplat(
                    field, ready, view["viewmat"], view["K"], width, height, sh_degree=sh_degree,
                    near_plane=near_plane, far_plane=far_plane, feature_backend=feature_backend,
                )
                for field, view, ready in zip(fields, views, prepared, strict=True)
            ]
        return [
            render_gaussians(
                field.center, field.scale, field.rotation, field.opacity, field.color, field.semantic,
                view["viewmat"], view["K"], width, height, sh_degree=sh_degree, near_plane=near_plane,
                far_plane=far_plane, backend="gsplat", all_active=True,
                rotation_orthonormal=field.rotation_orthonormal, world_stretch=field.world_stretch,
                feature_backend=feature_backend, covariance_backend=covariance_backend,
            )
            for field, view in zip(fields, views, strict=True)
        ]
    active = [index for index, field in enumerate(fields) if field.opacity.numel()]
    rendered = {}
    if active:
        active_prepared = None if prepared is None else [prepared[index] for index in active]
        results = _render_nonempty_group([fields[index] for index in active], [views[index] for index in active],
                                         height, width, sh_degree, near_plane, far_plane, feature_backend=feature_backend,
                                         covariance_backend=covariance_backend, prepared=active_prepared)
        rendered = dict(zip(active, results, strict=True))
    # 空帧直接沿用单帧渲染的零梯度路径。
    return [rendered[index] if index in rendered else _empty_frame(field, view, height, width)
            for index, (field, view) in enumerate(zip(fields, views, strict=True))]


def render_packed_gaussian_frames(gaussians, cameras, *, sh_degree, near_plane, far_plane, feature_backend="torch",
                                  covariance_backend="torch"):
    """渲染按设备索引组织的批量场景，并在 tile 相交前完成相机与场景关联。

    cameras 按源帧排列，每帧为单相机组元组或多个同尺寸相机组元组。
    gsplat 在共享数组上完成投影后，通过将跨帧配对的 radii 置零剔除无效组合。
    """
    groups = {}
    outputs = []
    single = []
    for frame, per_frame in enumerate(cameras):
        is_single = isinstance(per_frame[0], torch.Tensor)
        single.append(is_single)
        per_frame = (per_frame,) if is_single else per_frame
        outputs.append([None] * len(per_frame))
        for number, (viewmats, intrinsics, height, width) in enumerate(per_frame):
            groups.setdefault((height, width), []).append(((frame, number), viewmats, intrinsics))
    field = gaussians.field
    gaussian_frames = gaussians.frame_indices.repeat_interleave(field.opacity.shape[1])
    # 同一批高斯的 3D 协方差与相机分辨率无关，跨分辨率组只计算一次。
    prepared = prepare_gsplat_field(field, covariance_backend=covariance_backend) if groups else None
    for (height, width), scenes in groups.items():
        indices, views, intrinsics = zip(*scenes, strict=True)
        counts = tuple(len(view) for view in views)
        camera_frames = gaussian_frames.new_tensor([frame for (frame, _), count in zip(indices, counts, strict=True)
                                                    for _ in range(count)])
        rendered = _render_prepared_gsplat(
            field, prepared, torch.cat(views), torch.cat(intrinsics), width, height, sh_degree=sh_degree,
            near_plane=near_plane, far_plane=far_plane, gaussian_frames=gaussian_frames,
            camera_frames=camera_frames, feature_backend=feature_backend,
        )
        for (frame, number), rgb, depth, semantic, alpha in zip(
            indices, rendered.rgb.split(counts), rendered.depth.split(counts),
            rendered.semantic.split(counts), rendered.alpha.split(counts), strict=True,
        ):
            outputs[frame][number] = RenderedViews(rgb, depth, semantic, alpha)
    return [groups[0] if is_single else tuple(groups) for groups, is_single in zip(outputs, single, strict=True)]


def _render_nonempty_group(fields, views, height, width, sh_degree, near_plane, far_plane, *, feature_backend="torch",
                           covariance_backend="torch", prepared=None):
    from gsplat import fully_fused_projection, isect_offset_encode, isect_tiles, rasterize_to_pixels

    from .model import rotation_matrix

    with torch.autocast(fields[0].center.device.type, enabled=False):
        ready_list = prepared if prepared is not None else (None,) * len(fields)
        centers = [field.center.flatten(0, 1).float() if ready is None else ready.means
                   for field, ready in zip(fields, ready_list, strict=True)]
        lengths = [len(center) for center in centers]
        cameras = [len(view["viewmat"]) for view in views]
        means = pad_sequence(centers, batch_first=True)
        valid = torch.arange(means.shape[1], device=means.device) < means.new_tensor(lengths, dtype=torch.long)[:, None]
        stretches = [getattr(field, "world_stretch", None) for field in fields]
        if any(stretch is not None for stretch in stretches):
            covars = []
            for field, stretch, ready in zip(fields, stretches, ready_list, strict=True):
                if ready is not None and ready.covars is not None:
                    covars.append(ready.covars)
                else:
                    scale = field.scale.flatten(0, 1).float()
                    rotation = field.rotation.flatten(0, 1).float()
                    if stretch is not None:
                        stretch = stretch.expand_as(field.scale).flatten(0, 1).float()
                    covars.append(_world_covariance_packed(scale, rotation, stretch, field.rotation_orthonormal,
                                                          covariance_backend))
            covars = pad_sequence(covars, batch_first=True)
            covars = torch.where(valid[..., None], covars, means.new_tensor((1, 0, 0, 1, 0, 1)))
            quats = scales = None
        else:
            covars = None
            scales = pad_sequence([
                field.scale.flatten(0, 1).float() if ready is None else ready.scales
                for field, ready in zip(fields, ready_list, strict=True)
            ], batch_first=True, padding_value=1)
            quats = pad_sequence([
                matrix_to_quaternion(rotation_matrix(field.rotation.flatten(0, 1).float(),
                                                     orthonormal=field.rotation_orthonormal))
                if ready is None else ready.quats
                for field, ready in zip(fields, ready_list, strict=True)
            ], batch_first=True)
            quats = torch.where(valid[..., None], quats, means.new_tensor((1, 0, 0, 0)))
        opacity = pad_sequence([field.opacity.flatten().float() for field in fields], batch_first=True)
        semantic = pad_sequence([field.semantic.flatten(0, 1).float() for field in fields], batch_first=True)
        sh = pad_sequence([field.color.flatten(0, 1).float() for field in fields], batch_first=True)

        # 重复一个有效相机补齐输入维度，稍后仅返回实际相机的渲染。
        camera_count = max(cameras)
        viewmats, intrinsics = (torch.stack([
            torch.cat((view[key], view[key][:1].expand(camera_count - length, *view[key].shape[1:])))
            for view, length in zip(views, cameras, strict=True)
        ]).float() for key in ("viewmat", "K"))
        batch, slots = means.shape[:2]
        image_count = batch * camera_count
        batch_ids, camera_ids, gaussian_ids, radii, means2d, depth, conics, _ = fully_fused_projection(
            means, covars, quats, scales, viewmats, intrinsics, width, height, eps2d=_EPS2D,
            near_plane=near_plane, far_plane=far_plane, packed=True,
            opacities=opacity,
        )
        if not gaussian_ids.numel():
            return [_empty_frame(field, view, height, width)
                    for field, view in zip(fields, views, strict=True)]

        image_ids = batch_ids * camera_count + camera_ids
        sources = batch_ids * slots + gaussian_ids
        real_camera = camera_ids < image_ids.new_tensor(cameras)[batch_ids]
        active = valid[batch_ids, gaussian_ids] & real_camera
        radii = torch.where(active[:, None], radii, 0)
        tile_size = 16
        tile_width, tile_height = ceil(width / tile_size), ceil(height / tile_size)
        _, intersections, flatten_ids = isect_tiles(
            means2d, radii, depth, tile_size, tile_width, tile_height, packed=True, n_images=image_count,
            image_ids=image_ids, gaussian_ids=gaussian_ids,
        )
        offsets = isect_offset_encode(intersections, image_count, tile_width, tile_height)
        values, visible_opacity = _visible_features(
            sh.flatten(0, 1), means.flatten(0, 1), viewmats.flatten(0, 1), image_ids, sources, sh_degree, sources,
            semantic.flatten(0, 1), depth, opacity.flatten(), feature_backend=feature_backend,
        )
        pixels, alpha = rasterize_to_pixels(
            means2d, conics, values, visible_opacity, width, height, tile_size, offsets,
            flatten_ids, packed=True,
        )
        pixels = pixels.unflatten(0, (batch, camera_count))
        alpha = alpha.unflatten(0, (batch, camera_count))[..., 0]
        expected_depth = _expected_depth(pixels[..., -1], alpha)
        return [RenderedViews(rgb=pixels[item, :count, ..., :3], depth=expected_depth[item, :count],
                                       semantic=pixels[item, :count, ..., 3:-1], alpha=alpha[item, :count])
                for item, count in enumerate(cameras)]
