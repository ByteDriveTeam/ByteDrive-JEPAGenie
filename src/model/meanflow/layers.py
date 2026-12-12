"""实现原生SDPA、内容隔离、低维残差、BlockAttnRes及AdaFuse。

模块: src/model/meanflow/layers.py
依赖: torch
读取配置: model（由调用方传入）
对外接口: RMSNorm, Layout, ReadContext, TransformerBlock, AdaFuse, FeedForward, isolate
"""

from dataclasses import dataclass, replace
import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    """保留零输入为零，使用float32累加以支持BF16和JVP。"""
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        accumulated = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        normalized = accumulated * torch.rsqrt(accumulated.square().mean(-1, keepdim=True) + self.eps)
        return normalized.to(x.dtype) * self.weight.to(x.dtype)


@dataclass
class Layout:
    """静态位置与逐样本可见性；CLS永远不作为K/V。"""
    time: torch.Tensor
    coordinates: torch.Tensor
    rope: torch.Tensor
    cls: torch.Tensor
    active: torch.Tensor
    key_valid: torch.Tensor
    position: torch.Tensor


@dataclass
class ReadContext:
    """只读条件，不接收噪声状态更新，但保留到观测骨干的梯度。"""
    features: torch.Tensor
    layout: Layout


def isolate(x, active):
    """保持规整形状，同时切断停用位置的数值与梯度输出通路。"""
    return torch.where(active[..., None], x, torch.zeros_like(x).detach())


class Attention(nn.Module):
    def __init__(self, dim, heads, cfg):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.chunk = cfg["query_chunk"]
        self.base = cfg["rope_base"]
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def rotate(self, x, layout):
        # 每个轴占head_dim/3，且每个轴内部成对旋转。
        width = self.head_dim // 3
        frequency = self.base ** (-torch.arange(0, width, 2, device=x.device).float() / width)
        angles = layout.coordinates.float()[..., None] * frequency
        angles = angles.flatten(-2)[None, None]
        pairs = x.reshape(*x.shape[:-1], 3, width // 2, 2).flatten(-3, -2)
        a, b = pairs.unbind(-1)
        cosine, sine = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        rotated = torch.stack((a * cosine - b * sine, a * sine + b * cosine), -1).flatten(-2)
        return torch.where(layout.rope[None, None, :, None], rotated, x)

    def forward(self, x, layout, position, context=None):
        batch, length, dim = x.shape
        q, k, v = self.qkv(x).reshape(batch, length, 3, self.heads, self.head_dim).unbind(2)
        # 位置/查询向量只投影进Q/K；V仅来自内容。
        pq, pk, _ = F.linear(position, self.qkv.weight).chunk(3, -1)
        q = self.rotate((q + pq.reshape(length, self.heads, -1)).transpose(1, 2), layout)
        k = self.rotate((k + pk.reshape(length, self.heads, -1)).transpose(1, 2), layout)
        v = v.transpose(1, 2)
        key_time, key_valid, key_cls = layout.time, layout.key_valid, layout.cls
        if context is not None:
            size = context.features.shape[1]
            ck, cv = F.linear(context.features, self.qkv.weight[dim:]).reshape(
                batch, size, 2, self.heads, self.head_dim).unbind(2)
            cp = F.linear(context.layout.position, self.qkv.weight[dim:2 * dim])
            ck = self.rotate((ck + cp.reshape(size, self.heads, -1)).transpose(1, 2), context.layout)
            k, v = torch.cat((ck, k), 2), torch.cat((cv.transpose(1, 2), v), 2)
            key_time = torch.cat((context.layout.time, key_time))
            key_valid = torch.cat((context.layout.key_valid, key_valid), 1)
            key_cls = torch.cat((context.layout.cls, key_cls))
        # 仅为空行开放独立的零K/V，避免全-inf softmax；正常行不加入它。
        k = torch.cat((k, torch.zeros_like(k[:, :, :1])), 2)
        v = torch.cat((v, torch.zeros_like(v[:, :, :1])), 2)
        outputs = []
        for start in range(0, length, self.chunk):
            stop = min(start + self.chunk, length)
            allowed = (key_time[None, :] <= layout.time[start:stop, None])[None]
            allowed = allowed & key_valid[:, None, :] & ~key_cls[None, None, :]
            allowed = allowed & layout.active[:, start:stop, None]
            allowed = torch.cat((allowed, ~allowed.any(-1, keepdim=True)), -1)
            outputs.append(F.scaled_dot_product_attention(
                q[:, :, start:stop], k, v, attn_mask=allowed[:, None],
                dropout_p=0.0, is_causal=False))
        result = torch.cat(outputs, 2).transpose(1, 2).reshape(batch, length, dim)
        return isolate(self.out(result), layout.active)


class FeedForward(nn.Module):
    """逐位置的 SwiGLU 前馈层，可投影到指定输出通道。"""

    def __init__(self, dim, output_dim=None, *, hidden_dim=None):
        super().__init__()
        hidden_dim = 2 * dim if hidden_dim is None else hidden_dim
        self.up = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, dim if output_dim is None else output_dim, bias=False)

    def forward(self, x):
        gate, value = self.up(x).chunk(2, -1)
        return self.down(F.silu(gate) * value)


class PreNorm(nn.Module):
    """骨干RMSNorm；解码头为标准LayerNorm版AdaLN-Zero。"""
    def __init__(self, dim, cfg, adaptive):
        super().__init__()
        self.norm = (nn.LayerNorm(dim, eps=cfg["norm_eps"], elementwise_affine=False)
                     if adaptive else RMSNorm(dim, cfg["norm_eps"]))
        self.modulation = nn.Linear(cfg["dim"], 3 * dim) if adaptive else None
        if adaptive:
            nn.init.zeros_(self.modulation.weight)
            nn.init.zeros_(self.modulation.bias)

    def forward(self, x, condition):
        x = self.norm(x)
        if self.modulation is None:
            return x, 1.0
        shift, scale, gate = self.modulation(F.silu(condition)).chunk(3, -1)
        return x * (1 + scale[:, None]) + shift[:, None], gate[:, None]


class DepthRead(nn.Module):
    """每个位置独立沿深度聚合，学习查询只影响权重。"""
    def __init__(self, cfg):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(cfg["dim"]))
        self.norm = RMSNorm(cfg["dim"], cfg["norm_eps"])

    def forward(self, completed, partial):
        values = torch.stack(completed + ([] if partial is None else [partial]))
        scores = (self.norm(values) * self.query).sum(-1)
        if scores.dtype in (torch.float16, torch.bfloat16):
            scores = scores.float()
        return (scores.softmax(0).to(values.dtype)[..., None] * values).sum(0)


class LowLayer(nn.Module):
    def __init__(self, cfg, adaptive):
        super().__init__()
        self.adaptive = adaptive
        dim, low = cfg["dim"], cfg["low_dim"]
        self.entry = RMSNorm(dim, cfg["norm_eps"])
        self.down = nn.Linear(dim, low, bias=False)
        self.attn_norm = PreNorm(low, cfg, adaptive)
        self.ffn_norm = PreNorm(low, cfg, adaptive)
        self.attn = Attention(low, cfg["low_heads"], cfg)
        self.ffn = FeedForward(low)
        self.exit = RMSNorm(low, cfg["norm_eps"])
        self.up = nn.Linear(low, dim, bias=False)

    def forward(self, x, layout, condition, context=None):
        z = self.down(self.entry(x))
        initial = z
        position = F.linear(layout.position, self.down.weight)
        readonly = None
        if context is not None:
            projected = self.down(self.entry(context.features))
            readonly = ReadContext(
                self.attn_norm.norm(projected),
                replace(context.layout, position=F.linear(context.layout.position, self.down.weight)))
        normalized, gate = self.attn_norm(z, condition)
        z = isolate(z + gate * self.attn(normalized, layout, position, readonly), layout.active)
        normalized, gate = self.ffn_norm(z, condition)
        z = isolate(z + gate * self.ffn(normalized), layout.active)
        # AdaLN门控后直接Norm增量会放大小门控；状态归一化后作差保留零门控及局部幅度。
        delta = self.exit(z) - self.exit(initial) if self.adaptive else self.exit(z - initial)
        return isolate(self.up(delta), layout.active)


class TransformerBlock(nn.Module):
    def __init__(self, cfg, adaptive=False):
        super().__init__()
        self.reads = nn.ModuleList([DepthRead(cfg) for _ in range(4)])
        self.attn_norm = PreNorm(cfg["dim"], cfg, adaptive)
        self.ffn_norm = PreNorm(cfg["dim"], cfg, adaptive)
        self.attn = Attention(cfg["dim"], cfg["heads"], cfg)
        self.ffn = FeedForward(cfg["dim"])
        self.low = nn.ModuleList([LowLayer(cfg, adaptive) for _ in range(2)])

    def forward(self, completed, layout, condition=None, context=None):
        partial = None
        h = self.reads[0](completed, partial)
        x, gate = self.attn_norm(h, condition)
        readonly = ReadContext(self.attn_norm.norm(context.features), context.layout) if context is not None else None
        partial = isolate(gate * self.attn(x, layout, layout.position, readonly), layout.active)
        h = self.reads[1](completed, partial)
        x, gate = self.ffn_norm(h, condition)
        partial = isolate(partial + gate * self.ffn(x), layout.active)
        for read, low in zip(self.reads[2:], self.low):
            h = read(completed, partial)
            delta = low(h, layout, condition, context)
            partial = isolate(partial + delta, layout.active)
        # 完整Block状态用于AdaFuse，partial仅供BlockAttnRes存储。
        return partial, isolate(h + delta, layout.active)


class AdaFuse(nn.Module):
    """逐Block先RMSNorm，按通道沿深度softmax；无输出Norm。"""
    def __init__(self, cfg):
        super().__init__()
        self.norms = nn.ModuleList([RMSNorm(cfg["dim"], cfg["norm_eps"])
                                   for _ in range(cfg["blocks"])])
        self.logits = nn.Parameter(torch.zeros(cfg["blocks"], cfg["dim"]))

    def forward(self, features):
        weights = self.logits.softmax(0)
        return sum(norm(feature) * weight.to(feature.dtype) for norm, feature, weight
                   in zip(self.norms, features, weights))
