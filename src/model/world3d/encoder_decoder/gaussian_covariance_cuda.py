"""直接从已正交化的旋转基生成上三角高斯协方差。

模块: src/model/world3d/encoder_decoder/gaussian_covariance_cuda.py
依赖: torch, triton
读取配置: —
对外接口: packed_world_covariance
"""

from contextlib import nullcontext

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl


@triton.jit
def _rot_row(Rotation, pointer, axis, column, valid):
    first = tl.load(Rotation + pointer + axis, valid, other=0)
    second = tl.load(Rotation + pointer + axis + 3, valid, other=0)
    other, third = (axis + 1) % 3, (axis + 2) % 3
    a = tl.load(Rotation + pointer + other, valid, other=0)
    b = tl.load(Rotation + pointer + third, valid, other=0)
    c = tl.load(Rotation + pointer + other + 3, valid, other=0)
    d = tl.load(Rotation + pointer + third + 3, valid, other=0)
    return tl.where(column == 0, first, tl.where(column == 1, second, a * d - b * c))


@triton.jit
def _packed_covariance(Scale, Rotation, Stretch, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    component = tl.arange(0, 8)
    col = tl.arange(0, 4)[None, None, :]
    i = tl.where(component < 3, 0, tl.where(component < 5, 1, 2))[None, :, None]
    j = tl.where(component < 3, component, tl.where(component == 3, 1, 2))[None, :, None]
    valid = row[:, None, None] < N
    base = row[:, None, None] * 3
    scale = tl.load(Scale + base + col, valid & (col < 3), other=0)
    si = tl.load(Stretch + base + i, valid, other=0)
    sj = tl.load(Stretch + base + j, valid, other=0)
    bi = (_rot_row(Rotation, base * 2, i, col, valid) * scale) * si
    bj = (_rot_row(Rotation, base * 2, j, col, valid) * scale) * sj
    packed = tl.sum(bi * bj, axis=2)
    tl.store(Out + row[:, None] * 6 + component[None, :], packed,
             (row[:, None] < N) & (component[None, :] < 6))


@triton.jit
def _covariance_backward(Scale, Rotation, Stretch, Grad, DScale, DRotation, DStretch, N, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    axes = tl.arange(0, 4)
    i, k, j = axes[None, :, None, None], axes[None, None, :, None], axes[None, None, None, :]
    base = row[:, None, None, None] * 3
    rvalid = row[:, None, None, None] < N
    pair_min, pair_max = tl.minimum(i, k), tl.maximum(i, k)
    index = pair_max + tl.where(pair_min == 0, 0, tl.where(pair_min == 1, 2, 3))
    grad = tl.load(Grad + base * 2 + index, rvalid & (i < 3) & (k < 3), other=0)
    scale = tl.load(Scale + base + j, rvalid & (j < 3), other=0)
    stretch_k = tl.load(Stretch + base + k, rvalid & (k < 3), other=0)
    rotation_k = _rot_row(Rotation, base * 2, k, j, rvalid & (k < 3))
    basis_k = (rotation_k * scale) * stretch_k
    dbasis = tl.sum(tl.where(i == k, 2.0 * grad, grad) * basis_k, axis=2)

    i, j = axes[None, :, None], axes[None, None, :]
    base = row[:, None, None] * 3
    valid = (row[:, None, None] < N) & (i < 3)
    scale = tl.load(Scale + base + j, (row[:, None, None] < N) & (j < 3), other=0)
    stretch = tl.load(Stretch + base + i, valid, other=0)
    rotation = _rot_row(Rotation, base * 2, i, j, valid)
    ds = tl.sum(dbasis * rotation * stretch, axis=1)
    dt = tl.sum(dbasis * rotation * scale, axis=2)
    drot = dbasis * scale * stretch
    r0 = tl.sum(tl.where(j == 0, drot, 0.0), axis=2)
    r1 = tl.sum(tl.where(j == 1, drot, 0.0), axis=2)
    r2 = tl.sum(tl.where(j == 2, drot, 0.0), axis=2)
    axis = axes[None, :]
    vmask = (row[:, None] < N) & (axis < 3)
    other, third = (axis + 1) % 3, (axis + 2) % 3
    da = tl.gather(r2, tl.broadcast_to(other, (BLOCK, 4)), axis=1)
    db = tl.gather(r2, tl.broadcast_to(third, (BLOCK, 4)), axis=1)
    ptr = row[:, None] * 6
    a, b = tl.load(Rotation + ptr + other, vmask, other=0), tl.load(Rotation + ptr + third, vmask, other=0)
    c, d = tl.load(Rotation + ptr + other + 3, vmask, other=0), tl.load(Rotation + ptr + third + 3, vmask, other=0)
    tl.store(DRotation + ptr + axis, r0 + c * db - d * da, vmask)
    tl.store(DRotation + ptr + axis + 3, r1 + da * b - db * a, vmask)
    tl.store(DScale + row[:, None] * 3 + axis, ds, vmask)
    tl.store(DStretch + row[:, None] * 3 + axis, dt, vmask)


class _PackedCovariance(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scales, rotation, stretch):
        out = torch.empty_like(rotation)
        ctx.save_for_backward(scales, rotation, stretch)
        with (torch.cuda.device(scales.device) if scales.is_cuda else nullcontext()):
            _packed_covariance[(triton.cdiv(len(out), 32),)](scales, rotation, stretch, out, len(out), 32,
                                                             enable_fp_fusion=False)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        scales, rotation, stretch = ctx.saved_tensors
        ds, dr, dt = (torch.empty_like(tensor) for tensor in (scales, rotation, stretch))
        with (torch.cuda.device(scales.device) if scales.is_cuda else nullcontext()):
            _covariance_backward[(triton.cdiv(len(dr), 32),)](
                scales, rotation, stretch, grad.contiguous(), ds, dr, dt, len(dr), 32, enable_fp_fusion=False,
            )
        return ds, dr, dt


def packed_world_covariance(scales, rotation, stretch):
    """输入为 FP32 的 [N,3]、[N,6]、[N,3]，输出为 [N,6]。"""
    return _PackedCovariance.apply(scales.contiguous(), rotation.contiguous(), stretch.contiguous())
