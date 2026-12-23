"""Experimental fused CUDA filters for the five SSIM window moments."""

from contextlib import nullcontext

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl


@triton.jit
def _horizontal_moments(X, Y, Axis, Out, N: tl.constexpr, W: tl.constexpr, C: tl.constexpr,
                        R: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = (idx // C) % W
    mx = tl.full((BLOCK,), 0, tl.float32)
    my = tl.full((BLOCK,), 0, tl.float32)
    mxx = tl.full((BLOCK,), 0, tl.float32)
    myy = tl.full((BLOCK,), 0, tl.float32)
    mxy = tl.full((BLOCK,), 0, tl.float32)
    for tap in tl.static_range(-R, R + 1):
        mask = (idx < N) & (col + tap >= 0) & (col + tap < W)
        offset = idx + tap * C
        x = tl.load(X + offset, mask, other=0)
        y = tl.load(Y + offset, mask, other=0)
        w = tl.load(Axis + tap + R)
        mx = tl.fma(w, x, mx)
        my = tl.fma(w, y, my)
        mxx = tl.fma(w, x * x, mxx)
        myy = tl.fma(w, y * y, myy)
        mxy = tl.fma(w, x * y, mxy)
    tl.store(Out + idx, mx, idx < N)
    tl.store(Out + N + idx, my, idx < N)
    tl.store(Out + 2 * N + idx, mxx, idx < N)
    tl.store(Out + 3 * N + idx, myy, idx < N)
    tl.store(Out + 4 * N + idx, mxy, idx < N)


@triton.jit
def _vertical_filter(Input, Axis, Out, N: tl.constexpr, H: tl.constexpr, ROW: tl.constexpr,
                     R: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = (idx // ROW) % H
    acc = tl.full((BLOCK,), 0, tl.float32)
    for tap in tl.static_range(-R, R + 1):
        mask = (idx < N) & (row + tap >= 0) & (row + tap < H)
        value = tl.load(Input + idx + tap * ROW, mask, other=0)
        acc = tl.fma(tl.load(Axis + tap + R), value, acc)
    tl.store(Out + idx, acc, idx < N)


@triton.jit
def _horizontal_backward(Input, Axis, X, Y, DX, DY, N: tl.constexpr, W: tl.constexpr,
                         C: tl.constexpr, R: tl.constexpr, NEED_X: tl.constexpr, NEED_Y: tl.constexpr,
                         BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = (idx // C) % W
    gx = tl.full((BLOCK,), 0, tl.float32)
    gy = tl.full((BLOCK,), 0, tl.float32)
    gxx = tl.full((BLOCK,), 0, tl.float32)
    gyy = tl.full((BLOCK,), 0, tl.float32)
    gxy = tl.full((BLOCK,), 0, tl.float32)
    for tap in tl.static_range(-R, R + 1):
        mask = (idx < N) & (col + tap >= 0) & (col + tap < W)
        offset = idx + tap * C
        w = tl.load(Axis + tap + R)
        if NEED_X:
            gx = tl.fma(w, tl.load(Input + offset, mask, other=0), gx)
            gxx = tl.fma(w, tl.load(Input + 2 * N + offset, mask, other=0), gxx)
        if NEED_Y:
            gy = tl.fma(w, tl.load(Input + N + offset, mask, other=0), gy)
            gyy = tl.fma(w, tl.load(Input + 3 * N + offset, mask, other=0), gyy)
        gxy = tl.fma(w, tl.load(Input + 4 * N + offset, mask, other=0), gxy)
    x = tl.load(X + idx, idx < N, other=0)
    y = tl.load(Y + idx, idx < N, other=0)
    if NEED_X:
        tl.store(DX + idx, gx + 2 * x * gxx + y * gxy, idx < N)
    if NEED_Y:
        tl.store(DY + idx, gy + 2 * y * gyy + x * gxy, idx < N)


class _GaussianMoments(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, axis):
        _, height, width, channels = x.shape
        n = x.numel()
        radius = axis.numel() // 2
        block = 128
        horizontal = x.new_empty((5, *x.shape))
        moments = torch.empty_like(horizontal)
        with (torch.cuda.device(x.device) if x.is_cuda else nullcontext()):
            _horizontal_moments[(triton.cdiv(n, block),)](x, y, axis, horizontal, n, width, channels, radius, block)
            _vertical_filter[(triton.cdiv(5 * n, block),)](
                horizontal, axis, moments, 5 * n, height, width * channels, radius, block,
            )
        ctx.save_for_backward(x, y, axis)
        return moments

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_moments):
        x, y, axis = ctx.saved_tensors
        _, height, width, channels = x.shape
        n = x.numel()
        radius = axis.numel() // 2
        block = 128
        grad_moments = grad_moments.contiguous()
        intermediate = torch.empty_like(grad_moments)
        need_x, need_y, _ = ctx.needs_input_grad
        grad_x = torch.empty_like(x) if need_x else None
        grad_y = torch.empty_like(y) if need_y else None
        with (torch.cuda.device(x.device) if x.is_cuda else nullcontext()):
            # The odd, symmetric Gaussian with zero padding is its own transpose.
            _vertical_filter[(triton.cdiv(5 * n, block),)](
                grad_moments, axis, intermediate, 5 * n, height, width * channels, radius, block,
            )
            _horizontal_backward[(triton.cdiv(n, block),)](
                intermediate, axis, x, y, grad_x, grad_y, n, width, channels, radius, need_x, need_y, block,
            )
        return grad_x, grad_y, None


def gaussian_moments(img1, img2, axis):
    """Return (x, y, x², y², xy) filtered with the same Gaussian and zero padding."""
    x = img1.movedim(1, -1).contiguous()
    y = img2.movedim(1, -1).contiguous()
    return tuple(moment.movedim(-1, 1) for moment in _GaussianMoments.apply(x, y, axis).unbind(0))
