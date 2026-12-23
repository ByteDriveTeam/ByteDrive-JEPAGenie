"""融合标定注意力采样值加权聚合的 Triton CUDA 算子。

模块: robotic_vision/attention_cuda.py
依赖: torch, triton, 标准库
读取配置: —
对外接口: aggregate_values
"""

from contextlib import nullcontext

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl


@triton.jit
def _sample_offset(b, v, h, d, n, p, S: tl.constexpr):
    return b * S[0] + v * S[1] + h * S[2] + d * S[3] + n * S[4] + p * S[5]


@triton.jit
def _weighted_sum(Values, Weights, Out, B: tl.constexpr, V: tl.constexpr, H: tl.constexpr,
                  D: tl.constexpr, N: tl.constexpr, P: tl.constexpr, S: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n, d, h, b = idx % N, (idx // N) % D, (idx // (N * D)) % H, idx // (N * D * H)
    valid = b < B
    weight_base = ((b * H + h) * N + n) * V * P
    total = tl.full((BLOCK,), 0, tl.float32)
    for v in tl.static_range(V):
        for p in tl.static_range(P):
            x = tl.load(Values + _sample_offset(b, v, h, d, n, p, S), valid, other=0)
            w = tl.load(Weights + weight_base + v * P + p, valid, other=0)
            total = tl.fma(x, w, total)
    tl.store(Out + idx, total, valid)


@triton.jit
def _value_grad(OutputGrad, Weights, Grad, B: tl.constexpr, V: tl.constexpr, H: tl.constexpr,
                D: tl.constexpr, N: tl.constexpr, P: tl.constexpr, GS: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    p, n, d = idx % P, (idx // P) % N, (idx // (P * N)) % D
    h, v, b = (idx // (P * N * D)) % H, (idx // (P * N * D * H)) % V, idx // (P * N * D * H * V)
    valid = b < B
    g = tl.load(OutputGrad + b * GS[0] + h * GS[1] + d * GS[2] + n * GS[3], valid, other=0)
    w = tl.load(Weights + (((b * H + h) * N + n) * V + v) * P + p, valid, other=0)
    tl.store(Grad + idx, g * w, valid)


@triton.jit
def _weight_grad(OutputGrad, Values, Grad, B: tl.constexpr, V: tl.constexpr, H: tl.constexpr,
                 D: tl.constexpr, N: tl.constexpr, P: tl.constexpr, S: tl.constexpr, GS: tl.constexpr,
                 BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    idx = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    d = tl.arange(0, BLOCK_D)[:, None]
    p, v, n = idx % P, (idx // P) % V, (idx // (P * V)) % N
    h, b = (idx // (P * V * N)) % H, idx // (P * V * N * H)
    valid = (b[None, :] < B) & (d < D)
    g = tl.load(OutputGrad + b[None, :] * GS[0] + h[None, :] * GS[1] + d * GS[2] + n[None, :] * GS[3],
                valid, other=0)
    x = tl.load(Values + _sample_offset(b[None, :], v[None, :], h[None, :], d, n[None, :], p[None, :], S),
                valid, other=0)
    tl.store(Grad + idx, tl.sum(g * x, axis=0), b < B)


class _Aggregation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sampled, weights):
        batch, views, heads, channels, count, points = sampled.shape
        out = sampled.new_empty((batch, heads, channels, count))
        with (torch.cuda.device(sampled.device) if sampled.is_cuda else nullcontext()):
            _weighted_sum[(triton.cdiv(out.numel(), 128),)](
                sampled, weights, out, batch, views, heads, channels, count, points, sampled.stride(), 128,
            )
        ctx.save_for_backward(sampled, weights)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, out_grad):
        sampled, weights = ctx.saved_tensors
        batch, views, heads, channels, count, points = sampled.shape
        sizes = (batch, views, heads, channels, count, points)
        out_strides = out_grad.stride()
        grad_sampled = grad_weights = None
        with (torch.cuda.device(sampled.device) if sampled.is_cuda else nullcontext()):
            if ctx.needs_input_grad[0]:
                grad_sampled = sampled.new_empty(sampled.shape)
                _value_grad[(triton.cdiv(sampled.numel(), 128),)](
                    out_grad, weights, grad_sampled, *sizes, out_strides, 128,
                )
            if ctx.needs_input_grad[1]:
                grad_weights = torch.empty_like(weights)
                _weight_grad[(triton.cdiv(weights.numel(), 32),)](
                    out_grad, sampled, grad_weights, *sizes, sampled.stride(), out_strides,
                    32, triton.next_power_of_2(channels),
                )
        return grad_sampled, grad_weights


def aggregate_values(sampled, weights):
    return _Aggregation.apply(sampled, weights.contiguous()).flatten(1, 2).transpose(1, 2)
