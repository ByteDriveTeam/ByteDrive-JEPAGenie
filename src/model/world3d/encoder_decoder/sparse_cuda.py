"""在活跃体素上直接执行深度卷积的 Triton CUDA 算子。

模块: src/model/world3d/encoder_decoder/sparse_cuda.py
依赖: torch, triton, 标准库
读取配置: —
对外接口: active_depthwise, dense_depthwise
说明: 活跃体素查表，稠密体素直接计算地址；共享反传归约。
"""

from contextlib import nullcontext

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl

@triton.jit
def _neighbors(Keys, Lookup, rows, taps, ROWS, X: tl.constexpr, Y: tl.constexpr,
               Z: tl.constexpr, K: tl.constexpr, DENSE: tl.constexpr):
    key = rows[:, None] if DENSE else tl.load(Keys + rows, rows < ROWS, other=0)[:, None]
    tap = taps[None, :]
    dx = tap // (K * K) - K // 2
    dy = (tap // K) % K - K // 2
    dz = tap % K - K // 2
    x = (key // (Y * Z)) % X + dx
    y = (key // Z) % Y + dy
    z = key % Z + dz
    neighbor_key = key + dx * Y * Z + dy * Z + dz
    valid = (rows[:, None] < ROWS) & (tap < K * K * K)
    inside = (x >= 0) & (x < X) & (y >= 0) & (y < Y) & (z >= 0) & (z < Z)
    if DENSE:
        neighbors = tl.where(valid & inside, neighbor_key, -1)
    else:
        neighbors = tl.load(Lookup + neighbor_key, valid & inside, other=-1)
    return neighbors


@triton.jit(do_not_specialize=["ROWS"])
def _depthwise(Features, Weight, Keys, Lookup, Bias, Output, ROWS, C: tl.constexpr,
               X: tl.constexpr, Y: tl.constexpr, Z: tl.constexpr, K: tl.constexpr, REVERSE: tl.constexpr,
               DENSE: tl.constexpr, HAS_BIAS: tl.constexpr,
               BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_C: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    channels = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    acc = tl.full((BLOCK_N, BLOCK_K, BLOCK_C), 0, tl.float32)
    for chunk in range(tl.cdiv(K * K * K, BLOCK_K)):
        taps = chunk * BLOCK_K + tl.arange(0, BLOCK_K)
        neighbors = _neighbors(Keys, Lookup, rows, taps, ROWS, X, Y, Z, K, DENSE)
        weight_taps = K * K * K - 1 - taps if REVERSE else taps
        weight = tl.load(Weight + weight_taps[:, None] * C + channels[None, :],
                         (taps[:, None] < K * K * K) & (channels[None, :] < C), other=0).to(tl.float32)
        values = tl.load(Features + neighbors[:, :, None] * C + channels[None, None, :],
                         (neighbors[:, :, None] >= 0) & (channels[None, None, :] < C), other=0).to(tl.float32)
        acc = tl.fma(values, weight[None, :, :], acc)
    result = tl.sum(acc, axis=1)
    if HAS_BIAS:
        result += tl.load(Bias + channels, channels < C, other=0).to(tl.float32)[None, :]
    if Output.dtype.element_ty != tl.float32:
        result = result.to(Output.dtype.element_ty, fp_downcast_rounding="rtne")
    tl.store(Output + rows[:, None] * C + channels[None, :], result,
             (rows[:, None] < ROWS) & (channels[None, :] < C))


@triton.jit(do_not_specialize=["ROWS"])
def _weight_partials(Features, OutputGrad, Keys, Lookup, Partials, ROWS, C: tl.constexpr,
                     X: tl.constexpr, Y: tl.constexpr, Z: tl.constexpr, K: tl.constexpr,
                     DENSE: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    tap = tl.program_id(1)
    channels = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
    neighbors = _neighbors(Keys, Lookup, rows, tap + tl.arange(0, 1), ROWS, X, Y, Z, K, DENSE)
    valid = (neighbors >= 0) & (channels[None, :] < C)
    values = tl.load(Features + neighbors * C + channels[None, :], valid, other=0).to(tl.float32)
    grad = tl.load(OutputGrad + rows[:, None] * C + channels[None, :], valid, other=0).to(tl.float32)
    partial = tl.sum(grad * values, axis=0)
    tl.store(Partials + (tl.program_id(0) * K * K * K + tap) * C + channels, partial, channels < C)


def _launch_depthwise(features, weight, keys, lookup, size, kernel_size, *, reverse, bias=None):
    rows, channels = features.shape
    out = torch.empty_like(features)
    block_n, block_k, block_c = 4, 16 if kernel_size == 7 else 32, 32
    _depthwise[(triton.cdiv(rows, block_n), triton.cdiv(channels, block_c))](
        features, weight, keys, lookup, bias, out, rows, channels, *size, kernel_size, reverse,
        keys is None, bias is not None, block_n, block_k, block_c,
    )
    return out


class _ActiveDepthwise(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, weight, keys, lookup, size, kernel_size, bias):
        ctx.sizes = size, kernel_size
        ctx.save_for_backward(features, weight, keys, lookup)
        with (torch.cuda.device(features.device) if features.is_cuda else nullcontext()):
            return _launch_depthwise(features, weight, keys, lookup, size, kernel_size, reverse=False, bias=bias)

    @staticmethod
    @once_differentiable
    def backward(ctx, out_grad):
        features, weight, keys, lookup = ctx.saved_tensors
        size, kernel_size = ctx.sizes
        out_grad = out_grad.contiguous()
        grad_features = grad_weight = None
        with (torch.cuda.device(features.device) if features.is_cuda else nullcontext()):
            if ctx.needs_input_grad[0]:
                # 从相反空间偏移读取输出梯度，避免反传中的原子散射写。
                grad_features = _launch_depthwise(out_grad, weight, keys, lookup, size, kernel_size, reverse=True)
            if ctx.needs_input_grad[1]:
                rows, channels = features.shape
                block_n, block_c = 128, 32
                chunks = triton.cdiv(rows, block_n)
                partials = features.new_empty((chunks, kernel_size**3, channels), dtype=torch.float32)
                _weight_partials[(chunks, kernel_size**3, triton.cdiv(channels, block_c))](
                    features, out_grad, keys, lookup, partials, rows, channels, *size, kernel_size,
                    keys is None, block_n, block_c,
                )
                grad_weight = partials.sum(dim=0).to(weight.dtype)
        grad_bias = out_grad.sum(dim=0, dtype=torch.float32).to(out_grad.dtype) if ctx.needs_input_grad[6] else None
        return grad_features, grad_weight, None, None, None, None, grad_bias


def active_depthwise(features, weight, rulebook, kernel_size):
    dtype = torch.get_autocast_dtype(features.device.type) if torch.is_autocast_enabled(features.device.type) else features.dtype
    return _ActiveDepthwise.apply(features.to(dtype).contiguous(), weight.to(dtype).contiguous(),
                                  rulebook.active_keys, rulebook.lookup, rulebook.size, kernel_size, None)


def dense_depthwise(features, conv):
    """按稠密 3D 网格执行原深度卷积，保留输入、权重与偏置梯度。"""
    dtype = torch.get_autocast_dtype(features.device.type) if torch.is_autocast_enabled(features.device.type) else features.dtype
    channel_last = features.movedim(1, -1).to(dtype).contiguous()
    channels = features.shape[1]
    weights = conv.weight.reshape(channels, -1).T.to(dtype).contiguous()
    bias = None if conv.bias is None else conv.bias.to(dtype)
    out = _ActiveDepthwise.apply(channel_last.view(-1, channels), weights, None, None,
                                 features.shape[2:], conv.kernel_size[0], bias)
    return out.view(channel_last.shape).movedim(-1, 1)
