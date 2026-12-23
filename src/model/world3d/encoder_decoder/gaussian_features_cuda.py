"""聚集并打包一阶球谐可见 3DGS 属性的 Triton CUDA 算子。

模块: src/model/world3d/encoder_decoder/gaussian_features_cuda.py
依赖: torch, triton, .renderer, 标准库
读取配置: —
对外接口: visible_gaussian_features
说明: 面向一阶球谐与四类前景语义的可见 3DGS 属性聚集与打包 Triton CUDA 算子。
"""

from contextlib import nullcontext

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl

from .renderer import _SH_C0, _SH_C1


@triton.jit
def _rgb(Sh, Means, Centers, gid, sid, cid, valid, col, SH: tl.constexpr, MS: tl.constexpr,
         C0: tl.constexpr, C1: tl.constexpr):
    x = tl.load(Means + gid * MS[0], valid, other=0) - tl.load(Centers + cid * 3, valid, other=0)
    y = tl.load(Means + gid * MS[0] + MS[1], valid, other=0) - tl.load(Centers + cid * 3 + 1, valid, other=0)
    z = tl.load(Means + gid * MS[0] + 2 * MS[1], valid, other=0) - tl.load(Centers + cid * 3 + 2, valid, other=0)
    norm = tl.sqrt(x * x + y * y + z * z)
    inv = 1.0 / tl.maximum(norm, 1e-8)
    nx, ny, nz = x * inv, y * inv, z * inv
    index = sid[:, None] * SH[0] + col[None, :] * SH[2]
    rgb_mask = valid[:, None] & (col[None, :] < 3)
    a = tl.load(Sh + index, rgb_mask, other=0).to(tl.float32)
    b = tl.load(Sh + index + SH[1], rgb_mask, other=0).to(tl.float32)
    c = tl.load(Sh + index + 2 * SH[1], rgb_mask, other=0).to(tl.float32)
    d = tl.load(Sh + index + 3 * SH[1], rgb_mask, other=0).to(tl.float32)
    value = C0 * a - C1 * (ny[:, None] * b - nz[:, None] * c + nx[:, None] * d)
    return tl.sigmoid(value), nx, ny, nz, inv, norm, b, c, d


@triton.jit(do_not_specialize=["N"])
def _gs_forward(Sh, Means, Centers, Sem, Depth, Opacity, GIDs, SIDs, CIDs, Image, VisibleOpacity, N,
                SH: tl.constexpr, MS: tl.constexpr, SS: tl.constexpr, DS: tl.constexpr, OS: tl.constexpr,
                C0: tl.constexpr, C1: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, 8)
    valid = row < N
    gid = tl.load(GIDs + row, valid, other=0)
    sid = tl.load(SIDs + row, valid, other=0)
    cid = tl.load(CIDs + row, valid, other=0)
    rgb, _nx, _ny, _nz, _inv, _norm, _b, _c, _d = _rgb(
        Sh, Means, Centers, gid, sid, cid, valid, col, SH, MS, C0, C1,
    )
    sem_mask = (col >= 3) & (col < 7)
    semantic = tl.load(Sem + sid[:, None] * SS[0] + (col[None, :] - 3) * SS[1],
                       valid[:, None] & sem_mask[None, :], other=0).to(tl.float32)
    depth = tl.load(Depth + row * DS, valid, other=0)
    opacity = tl.load(Opacity + gid * OS, valid, other=0)
    channels = tl.where(col[None, :] < 3, rgb, tl.where(sem_mask[None, :], semantic, depth[:, None]))
    tl.store(Image + row[:, None] * 8 + col[None, :], channels, valid[:, None])
    tl.store(VisibleOpacity + row, opacity, valid)


@triton.jit(do_not_specialize=["N"])
def _gs_backward(Sh, Means, Centers, GIDs, SIDs, CIDs, FeaturesGrad, OpacityGrad,
                 DSh, DMeans, DCenters, DSem, DDepth, DOpacity, N, SH: tl.constexpr, MS: tl.constexpr,
                 C0: tl.constexpr, C1: tl.constexpr, NEED_SH: tl.constexpr, NEED_MEANS: tl.constexpr,
                 NEED_CENTERS: tl.constexpr, NEED_SEM: tl.constexpr, NEED_DEPTH: tl.constexpr,
                 NEED_OPACITY: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, 8)
    valid = row < N
    gid = tl.load(GIDs + row, valid, other=0)
    sid = tl.load(SIDs + row, valid, other=0)
    cid = tl.load(CIDs + row, valid, other=0)
    grad = tl.load(FeaturesGrad + row[:, None] * 8 + col[None, :], valid[:, None], other=0)
    if NEED_SH or NEED_MEANS or NEED_CENTERS:
        rgb, nx, ny, nz, inv, norm, b, c, d = _rgb(
            Sh, Means, Centers, gid, sid, cid, valid, col, SH, MS, C0, C1,
        )
        g = tl.where(col[None, :] < 3, grad * rgb * (1.0 - rgb), 0.0)
        if NEED_SH:
            index = sid[:, None] * 12 + col[None, :]
            rgb_mask = valid[:, None] & (col[None, :] < 3)
            tl.atomic_add(DSh + index, C0 * g, rgb_mask, sem="relaxed")
            tl.atomic_add(DSh + index + 3, -C1 * ny[:, None] * g, rgb_mask, sem="relaxed")
            tl.atomic_add(DSh + index + 6, C1 * nz[:, None] * g, rgb_mask, sem="relaxed")
            tl.atomic_add(DSh + index + 9, -C1 * nx[:, None] * g, rgb_mask, sem="relaxed")
        if NEED_MEANS or NEED_CENTERS:
            gx, gy, gz = -C1 * tl.sum(g * d, axis=1), -C1 * tl.sum(g * b, axis=1), C1 * tl.sum(g * c, axis=1)
            projection = tl.where(norm >= 1e-8, gx * nx + gy * ny + gz * nz, 0.0)
            dx, dy, dz = (gx - nx * projection) * inv, (gy - ny * projection) * inv, (gz - nz * projection) * inv
            if NEED_MEANS:
                tl.atomic_add(DMeans + gid * 3, dx, valid, sem="relaxed")
                tl.atomic_add(DMeans + gid * 3 + 1, dy, valid, sem="relaxed")
                tl.atomic_add(DMeans + gid * 3 + 2, dz, valid, sem="relaxed")
            if NEED_CENTERS:
                tl.atomic_add(DCenters + cid * 3, -dx, valid, sem="relaxed")
                tl.atomic_add(DCenters + cid * 3 + 1, -dy, valid, sem="relaxed")
                tl.atomic_add(DCenters + cid * 3 + 2, -dz, valid, sem="relaxed")
    if NEED_SEM:
        tl.atomic_add(DSem + sid[:, None] * 4 + col[None, :] - 3, grad,
                      valid[:, None] & (col[None, :] >= 3) & (col[None, :] < 7), sem="relaxed")
    if NEED_DEPTH:
        depth_grad = tl.load(FeaturesGrad + row * 8 + 7, valid, other=0)
        tl.store(DDepth + row, depth_grad, valid)
    if NEED_OPACITY:
        g_opacity = tl.load(OpacityGrad + row, valid, other=0)
        tl.atomic_add(DOpacity + gid, g_opacity, valid, sem="relaxed")


class _VisibleGaussianFeatures(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sh, means, centers, semantic, depth, opacity, gids, sids, cids):
        count = len(gids)
        values = means.new_empty((count, 8))
        visible_opacity = opacity.new_empty(count)
        with (torch.cuda.device(means.device) if means.is_cuda else nullcontext()):
            _gs_forward[(triton.cdiv(count, 32),)](
                sh, means, centers, semantic, depth, opacity, gids, sids, cids, values, visible_opacity, count,
                sh.stride(), means.stride(), semantic.stride(), depth.stride(0), opacity.stride(0), _SH_C0, _SH_C1, 32,
            )
        ctx.save_for_backward(sh, means, centers, semantic, depth, opacity, gids, sids, cids)
        return values, visible_opacity

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_values, grad_opacity):
        sh, means, centers, semantic, depth, opacity, gids, sids, cids = ctx.saved_tensors
        inputs = sh, means, centers, semantic, depth, opacity
        needed = ctx.needs_input_grad[:len(inputs)]
        buffers = tuple(torch.zeros(item.shape, device=item.device, dtype=torch.float32) if need else item
                        for item, need in zip(inputs, needed, strict=True))
        with (torch.cuda.device(means.device) if means.is_cuda else nullcontext()):
            _gs_backward[(triton.cdiv(len(gids), 32),)](
                sh, means, centers, gids, sids, cids, grad_values.contiguous(), grad_opacity.contiguous(),
                *buffers, len(gids), sh.stride(), means.stride(), _SH_C0, _SH_C1, *needed, 32,
            )
        grads = tuple(buffer.to(item.dtype) if need else None
                      for buffer, item, need in zip(buffers, inputs, needed, strict=True))
        return *grads, None, None, None


def visible_gaussian_features(sh, means, viewmats, camera_ids, gaussian_ids, source_ids, semantic, depth, opacity):
    centers = -(viewmats[:, :3, :3].mT @ viewmats[:, :3, 3:4]).squeeze(-1)
    return _VisibleGaussianFeatures.apply(
        sh, means, centers.contiguous(), semantic, depth, opacity,
        gaussian_ids.contiguous(), source_ids.contiguous(), camera_ids.contiguous(),
    )
