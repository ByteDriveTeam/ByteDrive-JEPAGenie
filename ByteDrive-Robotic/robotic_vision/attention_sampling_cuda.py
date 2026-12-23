"""融合双线性采样与注意力加权归约的 Triton CUDA 算子。

模块: robotic_vision/attention_sampling_cuda.py
依赖: torch, triton, 标准库
读取配置: —
对外接口: sample_weighted_values
"""

from contextlib import nullcontext

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl


@triton.jit
def _read_corner(Field, group, x, y, channel, valid, HEIGHT: tl.constexpr, WIDTH: tl.constexpr, D: tl.constexpr):
    offset = ((group * HEIGHT + y) * WIDTH + x) * D + channel
    inside = valid & (x >= 0) & (x < WIDTH) & (y >= 0) & (y < HEIGHT)
    return tl.load(Field + offset, inside, other=0), offset, inside


@triton.jit
def _corners(Field, Grid, group, sample, channel, row_valid, HEIGHT: tl.constexpr, WIDTH: tl.constexpr, D: tl.constexpr):
    # 对应 PyTorch 归一化网格、align_corners=False 与零填充语义。
    x = (tl.load(Grid + 2 * sample, row_valid, other=-2.0) + 1.0) * (WIDTH * 0.5) - 0.5
    y = (tl.load(Grid + 2 * sample + 1, row_valid, other=-2.0) + 1.0) * (HEIGHT * 0.5) - 0.5
    x0, y0 = tl.floor(x), tl.floor(y)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    ix, iy = x0.to(tl.int32)[:, None], y0.to(tl.int32)[:, None]
    valid = row_valid[:, None] & (channel < D)
    a, ia, ma = _read_corner(Field, group[:, None], ix, iy, channel, valid, HEIGHT, WIDTH, D)
    b, ib, mb = _read_corner(Field, group[:, None], ix + 1, iy, channel, valid, HEIGHT, WIDTH, D)
    c, ic, mc = _read_corner(Field, group[:, None], ix, iy + 1, channel, valid, HEIGHT, WIDTH, D)
    d, id_, md = _read_corner(Field, group[:, None], ix + 1, iy + 1, channel, valid, HEIGHT, WIDTH, D)
    return a, b, c, d, ia, ib, ic, id_, ma, mb, mc, md, fx, fy


@triton.jit
def _coefficients(fx, fy):
    return (1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy


@triton.jit
def _forward(Field, Grid, Weight, Output, B: tl.constexpr, V: tl.constexpr, H: tl.constexpr,
             N: tl.constexpr, P: tl.constexpr, HEIGHT: tl.constexpr, WIDTH: tl.constexpr,
             D: tl.constexpr, ROWS: tl.constexpr, CHANNELS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    channel = tl.arange(0, CHANNELS)[None, :]
    n, h, b = row % N, (row // N) % H, row // (N * H)
    valid = row < B * H * N
    total = tl.full((ROWS, CHANNELS), 0, tl.float32)
    for camera in tl.static_range(V):
        group = (b * V + camera) * H + h
        for point in tl.static_range(P):
            sample = (group * N + n) * P + point
            weight = tl.load(Weight + (row * V + camera) * P + point, valid, other=0)
            a, b0, c, d, _ia, _ib, _ic, _id, _ma, _mb, _mc, _md, fx, fy = _corners(
                Field, Grid, group, sample, channel, valid, HEIGHT, WIDTH, D,
            )
            wa, wb, wc, wd = _coefficients(fx, fy)
            value = a * wa + b0 * wb + c * wc + d * wd
            total += value * weight[:, None]
    tl.store(Output + row[:, None] * D + channel, total, valid[:, None] & (channel < D))


@triton.jit
def _backward(Field, Grid, Weight, OutputGrad, FieldGrad, GridGrad, WeightGrad, B: tl.constexpr,
              V: tl.constexpr, H: tl.constexpr, N: tl.constexpr, P: tl.constexpr, HEIGHT: tl.constexpr,
              WIDTH: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, CHANNELS: tl.constexpr,
              NEED_FIELD: tl.constexpr, NEED_GRID: tl.constexpr, NEED_WEIGHT: tl.constexpr):
    sample = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    channel = tl.arange(0, CHANNELS)[None, :]
    group = sample // (N * P)
    n, p, h, camera, batch = (sample // P) % N, sample % P, group % H, (group // H) % V, group // (V * H)
    row = (batch * H + h) * N + n
    valid = batch < B
    weight_index = (row * V + camera) * P + p
    grad = tl.load(OutputGrad + row[:, None] * D + channel, valid[:, None] & (channel < D), other=0)
    a, b, c, d, ia, ib, ic, id_, ma, mb, mc, md, fx, fy = _corners(
        Field, Grid, group, sample, channel, valid, HEIGHT, WIDTH, D,
    )
    weight = tl.load(Weight + weight_index, valid, other=0)
    weighted_grad = grad * weight[:, None]
    wa, wb, wc, wd = _coefficients(fx, fy)
    if NEED_FIELD:
        nonzero = weight[:, None] != 0
        tl.atomic_add(FieldGrad + ia, weighted_grad * wa, ma & nonzero, sem="relaxed")
        tl.atomic_add(FieldGrad + ib, weighted_grad * wb, mb & nonzero, sem="relaxed")
        tl.atomic_add(FieldGrad + ic, weighted_grad * wc, mc & nonzero, sem="relaxed")
        tl.atomic_add(FieldGrad + id_, weighted_grad * wd, md & nonzero, sem="relaxed")
    if NEED_GRID:
        dx = (b - a) * (1.0 - fy) + (d - c) * fy
        dy = (c - a) * (1.0 - fx) + (d - b) * fx
        tl.store(GridGrad + 2 * sample, tl.sum(weighted_grad * dx, axis=1) * (WIDTH * 0.5), valid)
        tl.store(GridGrad + 2 * sample + 1, tl.sum(weighted_grad * dy, axis=1) * (HEIGHT * 0.5), valid)
    if NEED_WEIGHT:
        value = a * wa + b * wb + c * wc + d * wd
        tl.store(WeightGrad + weight_index, tl.sum(grad * value, axis=1), valid)


class _BilinearReduction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, field, grid, weights):
        batch, views, heads, count, points = grid.shape[:-1]
        height, width, dim = field.shape[1:]
        sizes = batch, views, heads, count, points, height, width, dim
        ctx.sizes = sizes
        ctx.save_for_backward(field, grid, weights)
        out = field.new_empty((batch, heads, count, dim))
        with (torch.cuda.device(field.device) if field.is_cuda else nullcontext()):
            _forward[(triton.cdiv(batch * heads * count, 8),)](
                field, grid, weights, out, *sizes, 8, triton.next_power_of_2(dim), enable_fp_fusion=False,
            )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, out_grad):
        field, grid, weights = ctx.saved_tensors
        need_field, need_grid, need_weight = ctx.needs_input_grad
        field_grad = torch.zeros_like(field) if need_field else None
        grid_grad = torch.empty_like(grid) if need_grid else None
        weight_grad = torch.empty_like(weights) if need_weight else None
        with (torch.cuda.device(field.device) if field.is_cuda else nullcontext()):
            _backward[(triton.cdiv(weights.numel(), 8),)](
                field, grid, weights, out_grad.contiguous(),
                field_grad if need_field else field, grid_grad if need_grid else grid, weight_grad if need_weight else weights,
                *ctx.sizes, 8, triton.next_power_of_2(field.shape[-1]), need_field, need_grid, need_weight,
                enable_fp_fusion=False,
            )
        return field_grad, grid_grad, weight_grad


def sample_weighted_values(field, grid, weights):
    # 交错通道排布，使同一像素相邻通道的读写与散射尽量合并。
    field = field.permute(0, 2, 3, 1).contiguous().float()
    out = _BilinearReduction.apply(field, grid.contiguous(), weights.contiguous())
    return out.transpose(1, 2).flatten(2)
