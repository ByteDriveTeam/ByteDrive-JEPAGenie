"""并行处理时间与空间特征的双臂动作条件预测器。

模块: src/model/world3d/world_model/model.py
依赖: torch, config, src.model.meanflow.layers, src.model.world3d.encoder_decoder
读取配置: world3d_world_model（经构造接口传入）
对外接口: WorldModel
"""

import torch
from torch import nn
from torch.nn import functional as F

from config.checks.world3d_world_model import HISTORY_FRAMES
from src.model.meanflow.layers import FeedForward
from src.model.world3d.encoder_decoder import unit_vectors

from .checks import validate_inputs


DIM = 256
HEADS = 8
HEAD_DIM = DIM // HEADS


def _phase(coordinates, pairs_per_axis, base):
    frequency = base ** (-torch.arange(pairs_per_axis).float() / pairs_per_axis)
    return (coordinates.float()[..., None] * frequency).flatten(-2)


def _rotate(values, cosine, sine):
    width = cosine.shape[-1] * 2
    real, imag = values[..., :width].unflatten(-1, (-1, 2)).unbind(-1)
    rotated = torch.stack((real * cosine - imag * sine, real * sine + imag * cosine), -1).flatten(-2)
    return torch.cat((rotated, values[..., width:]), -1) if width < HEAD_DIM else rotated


def _fourier(values, bands):
    phase = values.float()[..., None] * bands
    return torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(-2)


class AxisAttention(nn.Module):
    """沿倒数第二轴执行注意力，所有前导轴作为独立序列。"""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(DIM, 3 * DIM, bias=False)
        self.output = nn.Linear(DIM, DIM, bias=False)

    def forward(self, x, rotary, *, causal):
        groups = x.shape[:-2]
        length = x.shape[-2]
        q, k, v = self.qkv(x).reshape(-1, length, 3, HEADS, HEAD_DIM).unbind(2)
        cosine, sine = (value.to(q.dtype) for value in rotary)
        q = _rotate(q.transpose(1, 2), cosine, sine)
        k = _rotate(k.transpose(1, 2), cosine, sine)
        result = F.scaled_dot_product_attention(q, k, v.transpose(1, 2), is_causal=causal)
        return self.output(result.transpose(1, 2).reshape(*groups, length, DIM))


class Block(nn.Module):
    """从同一层输入计算两路注意力与逐通道混合权重。"""

    def __init__(self, inject_action):
        super().__init__()
        self.attention_norm = nn.LayerNorm(DIM)
        self.temporal, self.spatial = AxisAttention(), AxisAttention()
        self.gate = nn.Linear(DIM, DIM)
        self.ffn_norm = nn.LayerNorm(DIM)
        self.ffn = FeedForward(DIM)
        self.film = nn.Linear(2 * (6 * 4 + 1), 2 * DIM) if inject_action else None
        if self.film is not None:
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

    def modulate(self, x, condition):
        if self.film is None:
            return x
        scale, shift = self.film(condition).unsqueeze(2).chunk(2, -1)
        return (1 + scale) * x + shift

    def forward(self, x, condition, space_rotary, time_rotary):
        features = self.modulate(self.attention_norm(x), condition)
        temporal = self.temporal(features.transpose(1, 2), time_rotary, causal=True).transpose(1, 2)
        spatial = self.spatial(features, space_rotary, causal=False)
        weight = self.gate(x).sigmoid()
        mixed = x + temporal * weight + spatial * (1 - weight)
        return mixed + self.ffn(self.ffn_norm(mixed))


class WorldModel(nn.Module):
    """用八帧观测和九个双臂动作条件预测下一帧的逐体素单位向量。"""

    def __init__(self, settings, latent_channels, grid_size):
        super().__init__()
        self.latent_channels = latent_channels
        self.grid_size = tuple(grid_size)
        self.heatmap_sigma = settings["heatmap_sigma"]
        self.input = nn.Linear(latent_channels, DIM)
        self.heatmap = nn.Sequential(nn.Linear(2 * 4, DIM), nn.SiLU(), nn.Linear(DIM, DIM))
        self.blocks = nn.ModuleList(Block(index % 2 == 0) for index in range(settings["layers"]))
        self.norm = nn.LayerNorm(DIM)
        self.head = FeedForward(DIM, latent_channels)
        xyz = torch.cartesian_prod(*(torch.arange(side) for side in self.grid_size))
        self.register_buffer("coordinates", xyz, persistent=False)
        self.register_buffer("cell_scale", torch.tensor(self.grid_size) / 2, persistent=False)
        self.register_buffer("bands", torch.pi * torch.tensor([1., 2.]), persistent=False)
        for axis, coordinates, pairs in (("space", xyz, HEAD_DIM // 6),
                                         ("time", torch.arange(HISTORY_FRAMES + 1)[:, None], HEAD_DIM // 2)):
            phase = _phase(coordinates, pairs, settings["rope_base"])
            self.register_buffer(f"{axis}_cos", phase.cos(), persistent=False)
            self.register_buffer(f"{axis}_sin", phase.sin(), persistent=False)

    def _heatmaps(self, positions):
        centers = (positions.float().clamp(-1, 1) + 1) * self.cell_scale - 0.5
        offset = self.coordinates[None, None, :, None, :] - centers[:, :, None, :, :]
        return (-offset.square().sum(-1) / (2 * self.heatmap_sigma ** 2)).exp()

    def _features(self, history, actions):
        heatmaps = _fourier(self._heatmaps(actions[..., :3]), self.bands)
        action_grid = self.heatmap(heatmaps)
        historical = self.input(history.flatten(3).transpose(2, 3))
        x = torch.cat((historical + action_grid[:, :-1], action_grid[:, -1:]), dim=1)
        offset = _fourier(actions[..., 3:9], self.bands)
        condition = torch.cat((offset, actions[..., 9:10].float()), -1).flatten(-2)
        for block in self.blocks:
            x = block(x, condition, (self.space_cos, self.space_sin), (self.time_cos, self.time_sin))
        return x

    def forward(self, history, actions):
        """历史为 [B,8,C,X,Y,Z]，动作条件为 [B,9,2,10]。"""
        validate_inputs(history, actions, self.latent_channels, self.grid_size)
        query = self._features(history, actions)[:, -1]
        latents = unit_vectors(self.head(self.norm(query)).float())
        return latents.transpose(1, 2).reshape(history.shape[0], self.latent_channels, *self.grid_size)
