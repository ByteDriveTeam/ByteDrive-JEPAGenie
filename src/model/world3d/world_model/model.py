"""并行处理时空特征并继承逐体素记忆的双臂动作条件预测器。

模块: src/model/world3d/world_model/model.py
依赖: torch, config, src.model.meanflow.layers, src.model.world3d.encoder_decoder
读取配置: world3d_world_model（经构造接口传入）
对外接口: WorldModel
"""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from config.checks.world3d_world_model import ACTION_CONDITION_DIM, HISTORY_FRAMES
from src.model.meanflow.layers import FeedForward
from src.model.world3d.encoder_decoder import normalize_latent

from .checks import validate_inputs


DIM = 256
HEADS = 8
HEAD_DIM = DIM // HEADS
POSE_FOURIER_MULTIPLIERS = (1.0, 4.0, 16.0)
CONDITION_FEATURE_DIM = 2 * ((ACTION_CONDITION_DIM - 1) * len(POSE_FOURIER_MULTIPLIERS) * 2 + 2)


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


def _memory_scan(logits, values, initial=None):
    if initial is None:
        first = values[:, :1].float()
        if values.shape[1] == 1:
            return first
        tail = _memory_scan(logits[:, 1:], values[:, 1:], first[:, 0])
        return torch.cat((first, tail), dim=1)
    write = logits.float().sigmoid()
    forget = 1 - write
    added = write * values.float()
    offset = 1
    while offset < values.shape[1]:
        later = forget[:, offset:]
        # 后缀仿射变换作用于前缀状态，时间顺序由组合方向决定。
        added = torch.cat((added[:, :offset], later * added[:, :-offset] + added[:, offset:]), dim=1)
        forget = torch.cat((forget[:, :offset], later * forget[:, :-offset]), dim=1)
        offset *= 2
    return added + forget * initial[:, None]


class MemoryFiLM(nn.Module):
    """分别归一化两路条件，生成原始目标的缩放和平移。"""

    def __init__(self):
        super().__init__()
        self.source_norm = nn.LayerNorm(DIM)
        self.target_norm = nn.LayerNorm(DIM)
        self.source_projection = nn.Linear(DIM, DIM, bias=False)
        self.target_projection = nn.Linear(DIM, DIM)
        self.output = nn.Linear(DIM, 2 * DIM)
        # 两个投影分别对应拼接线性层的两半权重，沿用原来的初始化尺度。
        bound = (2 * DIM) ** -0.5
        for parameter in (self.source_projection.weight, self.target_projection.weight, self.target_projection.bias):
            nn.init.uniform_(parameter, -bound, bound)
        nn.init.normal_(self.output.weight, std=0.001)
        nn.init.zeros_(self.output.bias)

    def forward(self, source, target, *, repeat_last=False):
        source_features = self.source_projection(self.source_norm(source.to(target.dtype)))
        if repeat_last:
            source_features = torch.cat((source_features, source_features[:, -1:]), dim=1)
        features = source_features + self.target_projection(self.target_norm(target))
        scale, shift = self.output(F.silu(features)).chunk(2, -1)
        return (1 + scale) * target + shift


class TemporalMemory(nn.Module):
    """扫描窗口内的历史，再跨预测步扫描各窗口的末态。"""

    def __init__(self):
        super().__init__()
        self.low_gate_norm = nn.LayerNorm(DIM)
        self.low_gate = nn.Linear(DIM, DIM)
        self.high_gate_norm = nn.LayerNorm(DIM)
        self.high_gate = nn.Linear(DIM, DIM)
        self.high_film = MemoryFiLM()
        self.token_film = MemoryFiLM()

    def forward(self, tokens, batch_steps, initial):
        history = tokens[:, :-1]
        low = _memory_scan(self.low_gate(self.low_gate_norm(history)), history).unflatten(0, batch_steps)
        summaries = low[:, :, -1]
        high = _memory_scan(self.high_gate(self.high_gate_norm(summaries.to(tokens.dtype))), summaries, initial)
        # 首帧建立低级状态并绕过调制，末帧状态同时供查询读取。
        low = low[:, :, 1:].to(tokens.dtype)
        if initial is None:
            if batch_steps[1] > 1:
                read = self.high_film(high[:, :-1, None], low[:, 1:])
                low = torch.cat((low[:, :1], read), dim=1)
        else:
            previous = torch.cat((initial[:, None], high[:, :-1]), dim=1)
            low = self.high_film(previous[:, :, None], low)
        read = self.token_film(low.flatten(0, 1), tokens[:, 1:], repeat_last=True)
        return torch.cat((tokens[:, :1], read), dim=1), high[:, -1]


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
    """逐通道融合两路注意力，偶数层在 FFN 前调制记忆。"""

    def __init__(self, inject_action):
        super().__init__()
        self.attention_norm = nn.LayerNorm(DIM)
        self.temporal, self.spatial = AxisAttention(), AxisAttention()
        self.gate = nn.Linear(DIM, DIM)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.ffn_norm = nn.LayerNorm(DIM)
        self.ffn = FeedForward(DIM)
        self.memory = None if inject_action else TemporalMemory()
        self.film = (nn.Sequential(nn.Linear(CONDITION_FEATURE_DIM, 64), nn.SiLU(), nn.Linear(64, 2 * DIM))
                     if inject_action else None)
        if self.film is not None:
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)

    def modulate(self, x, condition):
        if self.film is None:
            return x
        scale, shift = self.film(condition)[:, None, None, :].chunk(2, -1)
        return (1 + scale) * x + shift

    def forward(self, x, condition, space_rotary, time_rotary, batch_steps, memory):
        features = self.modulate(self.attention_norm(x), condition)
        temporal = self.temporal(features.transpose(1, 2), time_rotary, causal=True).transpose(1, 2)
        spatial = self.spatial(features, space_rotary, causal=False)
        weight = self.gate(x).sigmoid()
        mixed = x + temporal * weight + spatial * (1 - weight)
        if self.memory is not None:
            mixed, memory = self.memory(mixed, batch_steps, memory)
        return mixed + self.ffn(self.ffn_norm(mixed)), memory


class WorldModel(nn.Module):
    """用八帧观测和当前双臂动作条件预测逐体素 RMS 归一化的下一帧 latent。"""

    def __init__(self, settings, latent_channels, grid_size, *, activation_checkpointing=False):
        super().__init__()
        self.latent_channels = latent_channels
        self.grid_size = tuple(grid_size)
        self.activation_checkpointing = activation_checkpointing
        self.input = nn.Linear(latent_channels, DIM)
        self.blocks = nn.ModuleList(Block(index % 2 == 0) for index in range(settings["layers"]))
        self.norm = nn.LayerNorm(DIM)
        self.head = FeedForward(DIM, latent_channels)
        xyz = torch.cartesian_prod(*(torch.arange(side) for side in self.grid_size))
        self.query = nn.Parameter(torch.empty(len(xyz), DIM))
        nn.init.normal_(self.query, std=0.02)
        bands = torch.pi * torch.tensor(POSE_FOURIER_MULTIPLIERS, dtype=torch.float32)
        self.register_buffer("bands", bands, persistent=False)
        for axis, coordinates, pairs in (("space", xyz, HEAD_DIM // 6),
                                         ("time", torch.arange(HISTORY_FRAMES + 1)[:, None], HEAD_DIM // 2)):
            phase = _phase(coordinates, pairs, settings["rope_base"])
            self.register_buffer(f"{axis}_cos", phase.cos(), persistent=False)
            self.register_buffer(f"{axis}_sin", phase.sin(), persistent=False)

    def _features(self, history, actions, batch_steps, memory):
        historical = self.input(history.flatten(3).transpose(2, 3))
        query = self.query.to(historical.dtype).expand(historical.shape[0], 1, -1, -1)
        x = torch.cat((historical, query), dim=1)
        offset = _fourier(actions[..., :-1], self.bands)
        gripper_target = actions[..., -1].float()
        gripper_one_hot = torch.stack((1 - gripper_target, gripper_target), dim=-1)
        condition = torch.cat((offset, gripper_one_hot), dim=-1).flatten(-2)
        states, next_states = iter(memory), []
        recompute = self.activation_checkpointing and self.training and torch.is_grad_enabled()
        space_rotary, time_rotary = (self.space_cos, self.space_sin), (self.time_cos, self.time_sin)
        for block in self.blocks:
            state = next(states) if block.memory is not None else None
            args = (x, condition, space_rotary, time_rotary, batch_steps, state)
            if recompute:
                x, state = checkpoint(block, *args, use_reentrant=False)
            else:
                x, state = block(*args)
            if block.memory is not None:
                next_states.append(state)
        return x, tuple(next_states)

    def _predict(self, history, actions, batch_steps, memory):
        layers = len(self.blocks) // 2
        state_shape = (batch_steps[0], self.query.shape[0], DIM)
        if memory is None:
            memory = (None,) * layers
        elif (not isinstance(memory, tuple) or len(memory) != layers
              or any(not isinstance(state, torch.Tensor) or state.shape != state_shape
                     or state.dtype != torch.float32 or state.device != history.device for state in memory)):
            raise ValueError(f"memory 需要 {layers} 个与 history 同设备的 FP32 状态，形状为 {state_shape}")
        features, next_memory = self._features(history, actions, batch_steps, memory)
        query = features[:, -1]
        latents = normalize_latent(self.head(self.norm(query)))
        predictions = latents.transpose(1, 2).reshape(*batch_steps, self.latent_channels, *self.grid_size)
        return predictions, next_memory

    def forward_windows(self, history, actions, memory=None):
        """并行预测同一序列中已知历史的多个窗口，返回逐步预测与末步状态。"""
        if history.ndim != 7 or actions.ndim != 4 or history.shape[:2] != actions.shape[:2] or not history.shape[1]:
            raise ValueError("history 和 actions 需要相同的批大小和非空预测步轴")
        flat_history, flat_actions = history.flatten(0, 1), actions.flatten(0, 1)
        validate_inputs(flat_history, flat_actions, self.latent_channels, self.grid_size)
        return self._predict(flat_history, flat_actions, history.shape[:2], memory)

    def forward_step(self, history, actions, memory=None):
        """预测下一帧并返回各偶数层可传给下一预测步的 FP32 状态。"""
        validate_inputs(history, actions, self.latent_channels, self.grid_size)
        predictions, next_memory = self._predict(history, actions, (history.shape[0], 1), memory)
        return predictions[:, 0], next_memory

    def forward(self, history, actions):
        """用八帧历史和 [B,2,7] 的平移差、旋转差与夹爪二值目标预测下一帧。"""
        prediction, _ = self.forward_step(history, actions)
        return prediction
