"""融合逐头 Q/K 归一化与部分 3D 旋转位置编码的 Triton CUDA 算子。

模块: src/model/world3d/encoder_decoder/point_qk_cuda.py
依赖: torch, triton, 标准库
读取配置: —
对外接口: normalize_rotate_qk
说明: 融合逐头 Q/K RMSNorm 与前 6 维 3D 连续 RoPE 的 Triton CUDA 算子。
"""

from contextlib import nullcontext

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl


@triton.jit
def _round(X, dtype: tl.constexpr):
    if dtype != tl.float32:
        X = X.to(dtype, fp_downcast_rounding="rtne").to(tl.float32)
    return X


@triton.jit
def _rotary(Position, Frequency, row, valid, D: tl.constexpr, P: tl.constexpr, H: tl.constexpr, dtype: tl.constexpr):
    dim = tl.arange(0, D)[None, :]
    token, head = row // H, row % H
    phase = tl.load(Position + 3 * token[:, None] + dim // 2, valid[:, None] & (dim < 6), other=0)
    frequency = tl.load(Frequency + head, valid, other=0)
    phase *= frequency[:, None]
    cosine = _round(tl.cos(phase), dtype)
    sine = _round(tl.sin(phase), dtype)
    sign = tl.where(dim % 2 == 0, -1.0, 1.0)
    output = ((token // P * H + head) * P + token % P)[:, None] * D + dim
    return cosine, sine, sign, output


@triton.jit
def _offset(row, dim, S: tl.constexpr, P: tl.constexpr, H: tl.constexpr):
    token, head = row // H, row % H
    return (token // P * S[0] + token % P * S[1] + head * S[2])[:, None] + dim * S[3]


@triton.jit(do_not_specialize=["N"])
def _qk_forward(Q, K, QW, KW, Position, Frequency, QOut, KOut, N, P: tl.constexpr, H: tl.constexpr,
                D: tl.constexpr, QS: tl.constexpr, KS: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = row < N
    dim = tl.arange(0, D)[None, :]
    partner = tl.broadcast_to(dim ^ 1, (BLOCK, D))
    dtype: tl.constexpr = Q.dtype.element_ty
    cos, sin, sign, out_index = _rotary(Position, Frequency, row, valid, D, P, H, dtype)
    for which in tl.static_range(2):
        x = Q if which == 0 else K
        weight = QW if which == 0 else KW
        out = QOut if which == 0 else KOut
        index = _offset(row, dim, QS if which == 0 else KS, P, H)
        value = tl.load(x + index, valid[:, None], other=0).to(tl.float32)
        scale = tl.load(weight + dim).to(tl.float32)
        inv = tl.rsqrt(tl.sum(value * value, axis=1) / D + EPS)
        norm = _round(value * inv[:, None] * scale, dtype)
        pair = tl.gather(norm, partner, axis=1)
        rotated = _round(norm * cos, dtype) + sign * _round(pair * sin, dtype)
        tl.store(out + out_index, _round(rotated, dtype), valid[:, None])


@triton.jit(do_not_specialize=["N"])
def _qk_backward(Q, K, QW, KW, Position, Frequency, DQ, DK, DInputQ, DInputK, Partials, N,
                 P: tl.constexpr, H: tl.constexpr, D: tl.constexpr, QS: tl.constexpr, KS: tl.constexpr,
                 EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = row < N
    dim = tl.arange(0, D)[None, :]
    partner = tl.broadcast_to(dim ^ 1, (BLOCK, D))
    dtype: tl.constexpr = Q.dtype.element_ty
    cos, sin, sign, out_index = _rotary(Position, Frequency, row, valid, D, P, H, dtype)
    for which in tl.static_range(2):
        x = Q if which == 0 else K
        weight = QW if which == 0 else KW
        grad = DQ if which == 0 else DK
        target = DInputQ if which == 0 else DInputK
        index = _offset(row, dim, QS if which == 0 else KS, P, H)
        value = tl.load(x + index, valid[:, None], other=0).to(tl.float32)
        scale = tl.load(weight + dim).to(tl.float32)
        dout = tl.load(grad + out_index, valid[:, None], other=0).to(tl.float32)
        pair = tl.gather(dout, partner, axis=1)
        dnorm = _round(_round(dout * cos, dtype) - sign * _round(pair * sin, dtype), dtype)
        inv = tl.rsqrt(tl.sum(value * value, axis=1) / D + EPS)
        normalized = value * inv[:, None]
        g = dnorm * scale
        dvalue = (g - normalized * (tl.sum(g * normalized, axis=1)[:, None] / D)) * inv[:, None]
        tl.store(target + row[:, None] * D + dim, _round(dvalue, dtype), valid[:, None])
        partial = tl.sum(dnorm * normalized, axis=0)
        tl.store(Partials + (tl.program_id(0) * 2 + which) * D + tl.arange(0, D), partial)


class _NormalizeRotateQK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, qw, kw, positions, freq, eps):
        patches, tokens, heads, dim = q.shape
        rows = patches * tokens * heads
        out_q = q.new_empty((patches, heads, tokens, dim))
        out_k = torch.empty_like(out_q)
        block = 16
        with (torch.cuda.device(q.device) if q.is_cuda else nullcontext()):
            _qk_forward[(triton.cdiv(rows, block),)](
                q, k, qw, kw, positions, freq, out_q, out_k, rows, tokens, heads, dim, q.stride(), k.stride(), eps, block,
            )
        ctx.save_for_backward(q, k, qw, kw, positions, freq)
        ctx.eps = eps
        return out_q, out_k

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q, grad_k):
        q, k, qw, kw, positions, freq = ctx.saved_tensors
        patches, tokens, heads, dim = q.shape
        rows = patches * tokens * heads
        block = 16
        blocks = triton.cdiv(rows, block)
        input_grad_q, input_grad_k = q.new_empty(q.shape), k.new_empty(k.shape)
        partials = q.new_empty((blocks, 2, dim), dtype=torch.float32)
        with (torch.cuda.device(q.device) if q.is_cuda else nullcontext()):
            _qk_backward[(blocks,)](
                q, k, qw, kw, positions, freq, grad_q.contiguous(), grad_k.contiguous(), input_grad_q, input_grad_k,
                partials, rows, tokens, heads, dim, q.stride(), k.stride(), ctx.eps, block,
            )
        qw_grad, kw_grad = partials.sum(dim=0).unbind()
        return input_grad_q, input_grad_k, qw_grad.to(qw.dtype), kw_grad.to(kw.dtype), None, None, None


def normalize_rotate_qk(q, k, qw, kw, positions, freq, eps):
    return _NormalizeRotateQK.apply(
        q, k, qw.contiguous(), kw.contiguous(), positions.float().contiguous(), freq.contiguous(), eps,
    )
