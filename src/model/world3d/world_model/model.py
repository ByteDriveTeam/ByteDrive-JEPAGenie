"""并行处理时空特征并继承逐体素记忆的双臂动作条件预测器。

模块: src/model/world3d/world_model/model.py
依赖: torch, config, src.model.meanflow.layers, src.model.world3d.encoder_decoder
读取配置: world3d_world_model（经构造接口传入）
对外接口: WorldModel
"""

from functools import lru_cache
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

try:
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention
except ImportError:
    BlockMask = create_block_mask = flex_attention = None

from config.checks.world3d_world_model import ACTION_CONDITION_DIM, HISTORY_FRAMES
from src.model.meanflow.layers import FeedForward, RMSNorm
from src.model.world3d.encoder_decoder import normalize_latent

from .checks import validate_inputs


POSE_FOURIER_MULTIPLIERS = (1.0, 4.0, 16.0)
CONDITION_FEATURE_DIM = 2 * ((ACTION_CONDITION_DIM - 1) * len(POSE_FOURIER_MULTIPLIERS) * 2 + 2)
MEMORY_FILM_OUTPUT_SCALE = 0.1
LOW_MEMORY_TIMESCALE = (1.5, float(HISTORY_FRAMES))
HIGH_MEMORY_TIMESCALE = (float(HISTORY_FRAMES), 300.0)
QK_NORM_EPS = 1e-6


def _phase(coordinates, pairs_per_axis, bases):
    exponents = -torch.arange(pairs_per_axis, dtype=torch.float32) / pairs_per_axis
    frequencies = torch.as_tensor(bases, dtype=torch.float32)[:, None] ** exponents[None, :]
    return (coordinates.float()[..., None] * frequencies).flatten(-2)


@lru_cache(maxsize=1)
def _compiled_flex_attention():
    return torch.compile(flex_attention, dynamic=True)


def _rotate(values, cosine, sine):
    width = cosine.shape[-1] * 2
    real, imag = values[..., :width].unflatten(-1, (-1, 2)).unbind(-1)
    rotated = torch.stack((real * cosine - imag * sine, real * sine + imag * cosine), -1).flatten(-2)
    return torch.cat((rotated, values[..., width:]), -1) if width < values.shape[-1] else rotated


def _fourier(values, bands):
    phase = values.float()[..., None] * bands
    return torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(-2)


def _memory_scan(logits, values, initial=None, *, max_steps=None):
    values_f = values.float()
    write = logits.float().sigmoid()
    steps = values_f.shape[1]
    idx = torch.arange(steps, device=values_f.device)
    view_shape = (1, -1) + (1,) * (values_f.ndim - 2)
    if initial is None:
        is_first = (idx == 0).view(view_shape)
        write = torch.where(is_first, torch.ones_like(write), write)
    forget = 1.0 - write
    added = write * values_f
    if torch.compiler.is_compiling() and max_steps is not None and max_steps > 1 and steps <= max_steps:
        # 固定轮数无分支并行扫描，避免 while offset < S 与负索引切片触发 SymInt 重编译。
        rounds = (max_steps - 1).bit_length()
        for shift in range(rounds):
            offset = 1 << shift
            prev_idx = (idx - offset).clamp_min(0)
            valid = (idx >= offset).view(view_shape)
            added = torch.where(valid, forget * added.index_select(1, prev_idx) + added, added)
            forget = torch.where(valid, forget * forget.index_select(1, prev_idx), forget)
    else:
        offset = 1
        while offset < steps:
            later = forget[:, offset:]
            # 后缀仿射变换作用于前缀状态，时间顺序由组合方向决定。
            added = torch.cat((added[:, :offset], later * added[:, :-offset] + added[:, offset:]), dim=1)
            forget = torch.cat((forget[:, :offset], later * forget[:, :-offset]), dim=1)
            offset *= 2
    return added if initial is None else added + forget * initial[:, None]


def _memory_gate_bias(dim, timescale):
    """按对数均匀时间尺度生成门控初始偏置，使初始保留因子为 exp(-1 / tau)。"""
    minimum, maximum = timescale
    if dim == 1:
        tau = torch.tensor([(minimum * maximum) ** 0.5], dtype=torch.float64)
    else:
        tau = torch.linspace(math.log(minimum), math.log(maximum), dim, dtype=torch.float64).exp()
    return torch.log(torch.expm1(1.0 / tau)).float()


class MemoryFiLM(nn.Module):
    """分别归一化两路条件，生成原始目标的缩放和平移。"""

    def __init__(self, dim):
        super().__init__()
        self.source_norm = nn.LayerNorm(dim)
        self.target_norm = nn.LayerNorm(dim)
        self.source_projection = nn.Linear(dim, dim, bias=False)
        self.target_projection = nn.Linear(dim, dim)
        self.output = nn.Linear(dim, 2 * dim)
        # 两个投影分别对应拼接线性层的两半权重，沿用原来的初始化尺度。
        bound = (2 * dim) ** -0.5
        for parameter in (self.source_projection.weight, self.target_projection.weight, self.target_projection.bias):
            nn.init.uniform_(parameter, -bound, bound)
        nn.init.normal_(self.output.weight, std=MEMORY_FILM_OUTPUT_SCALE * dim ** -0.5)
        nn.init.zeros_(self.output.bias)

    def forward(self, source, target, *, repeat_last=False):
        source_features = self.source_projection(self.source_norm(source.to(target.dtype)))
        if repeat_last:
            source_features = torch.cat((source_features, source_features[:, -1:]), dim=1)
        features = source_features + self.target_projection(self.target_norm(target))
        return self.output(F.silu(features)).chunk(2, -1)


class TemporalMemory(nn.Module):
    """扫描窗口内的历史，再跨预测步扫描各窗口的末态。"""

    def __init__(self, dim, *, high_max_steps=HISTORY_FRAMES):
        super().__init__()
        self._high_max_steps = int(high_max_steps)
        self.low_gate_norm = nn.LayerNorm(dim)
        self.low_gate = nn.Linear(dim, dim)
        self.high_gate_norm = nn.LayerNorm(dim)
        self.high_gate = nn.Linear(dim, dim)
        self.high_film = MemoryFiLM(dim)
        self.token_film = MemoryFiLM(dim)
        with torch.no_grad():
            self.low_gate.bias.copy_(_memory_gate_bias(dim, LOW_MEMORY_TIMESCALE))
            self.high_gate.bias.copy_(_memory_gate_bias(dim, HIGH_MEMORY_TIMESCALE))

    def forward(self, tokens, batch_steps, initial):
        history = tokens[:, :-1]
        low = _memory_scan(
            self.low_gate(self.low_gate_norm(history)), history, max_steps=HISTORY_FRAMES
        ).unflatten(0, batch_steps)
        summaries = low[:, :, -1]
        high = _memory_scan(
            self.high_gate(self.high_gate_norm(summaries.to(tokens.dtype))),
            summaries,
            initial,
            max_steps=self._high_max_steps,
        )
        # 首帧建立低级状态并绕过调制；低级与高级记忆并联生成缩放和平移，直接作用于后续历史与查询。
        low = low[:, :, 1:].to(tokens.dtype)
        targets = tokens[:, 1:]
        scale, shift = self.token_film(low.flatten(0, 1), targets, repeat_last=True)
        if initial is None:
            if batch_steps[1] > 1:
                high_scale, high_shift = self.high_film(high[:, :-1, None], targets.unflatten(0, batch_steps)[:, 1:])
                scale = scale.unflatten(0, batch_steps)
                shift = shift.unflatten(0, batch_steps)
                scale = torch.cat((scale[:, :1], scale[:, 1:] + high_scale), dim=1).flatten(0, 1)
                shift = torch.cat((shift[:, :1], shift[:, 1:] + high_shift), dim=1).flatten(0, 1)
        else:
            previous = torch.cat((initial[:, None], high[:, :-1]), dim=1)
            high_scale, high_shift = self.high_film(previous[:, :, None], targets.unflatten(0, batch_steps))
            scale = scale + high_scale.flatten(0, 1)
            shift = shift + high_shift.flatten(0, 1)
        read = (1 + scale) * targets + shift
        return torch.cat((tokens[:, :1], read), dim=1), high[:, -1]


class SpaceTimeAttention(nn.Module):
    """让每帧读取本帧与过去各帧的全部体素。"""

    def __init__(self, dim, heads, no_rope_heads):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.rope_heads = heads - no_rope_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim, QK_NORM_EPS)
        self.k_norm = RMSNorm(self.head_dim, QK_NORM_EPS)
        self.output = nn.Linear(dim, dim, bias=False)

    def forward(self, x, rotary, mask):
        tokens = x.flatten(1, 2)
        q, k, v = self.qkv(tokens).unflatten(-1, (3, self.heads, self.head_dim)).unbind(2)
        # QK-Norm 位于 RoPE 之前，避免通道缩放破坏旋转相对位置不变性。
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        cosine, sine = (value.to(q.dtype) for value in rotary)
        query = _rotate(q[:, :self.rope_heads], cosine, sine)
        key = _rotate(k[:, :self.rope_heads], cosine, sine)
        if self.rope_heads < self.heads:
            query = torch.cat((query, q[:, self.rope_heads:]), dim=1)
            key = torch.cat((key, k[:, self.rope_heads:]), dim=1)
        if BlockMask is not None and isinstance(mask, BlockMask):
            # 外层已编译时直接融合，CUDA 急切路径（如显存探测）走独立动态编译避免退化为未融合实现。
            runner = (flex_attention if (torch.compiler.is_compiling() or not query.is_cuda)
                      else _compiled_flex_attention())
            result = runner(query, key, v, block_mask=mask)
        else:
            result = F.scaled_dot_product_attention(query, key, v, attn_mask=mask)
        return self.output(result.transpose(1, 2).reshape_as(x))


class Block(nn.Module):
    """执行全时空注意力，偶数层在 FFN 前调制记忆。"""

    def __init__(self, settings, ffn_hidden, inject_action, *, high_max_steps=HISTORY_FRAMES):
        super().__init__()
        dim = settings["dim"]
        film_hidden = settings["film_hidden"]
        self.attention_norm = nn.LayerNorm(dim)
        self.attention = SpaceTimeAttention(dim, settings["heads"], settings["no_rope_heads"])
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, hidden_dim=ffn_hidden)
        self.memory = None if inject_action else TemporalMemory(dim, high_max_steps=high_max_steps)
        self.film = (nn.Sequential(nn.Linear(CONDITION_FEATURE_DIM, film_hidden), nn.SiLU(),
                                   nn.Linear(film_hidden, 2 * dim))
                     if inject_action else None)
        if self.film is not None:
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)

    def modulate(self, x, condition):
        if self.film is None:
            return x
        scale, shift = self.film(condition)[:, None, None, :].chunk(2, -1)
        return (1 + scale) * x + shift

    def forward(self, x, condition, rotary, mask, batch_steps, memory):
        features = self.modulate(self.attention_norm(x), condition)
        x = x + self.attention(features, rotary, mask)
        if self.memory is not None:
            x, memory = self.memory(x, batch_steps, memory)
        return x + self.ffn(self.ffn_norm(x)), memory


def _run_block(block, recompute, *args):
    if recompute:
        return checkpoint(block, *args, use_reentrant=False)
    return block(*args)


class WorldModel(nn.Module):
    """用八帧观测和当前双臂动作条件预测逐体素 RMS 归一化的下一帧 latent。"""

    def __init__(self, settings, latent_channels, grid_size, *, activation_checkpointing=False):
        super().__init__()
        self.latent_channels = latent_channels
        self.grid_size = tuple(grid_size)
        self.activation_checkpointing = activation_checkpointing
        self.dim = settings["dim"]
        ffn_hidden = int(self.dim * settings["ffn_mult"])
        self.input = nn.Linear(latent_channels, self.dim)
        high_max_steps = max(HISTORY_FRAMES, int(settings.get("tbptt_steps", HISTORY_FRAMES)))
        self.blocks = nn.ModuleList(
            Block(settings, ffn_hidden, index % 2 == 0, high_max_steps=high_max_steps)
            for index in range(settings["layers"])
        )
        self.norm = nn.LayerNorm(self.dim)
        self.head = FeedForward(self.dim, latent_channels, hidden_dim=ffn_hidden)
        time = torch.arange(HISTORY_FRAMES + 1)
        coordinates = torch.cartesian_prod(time, *(torch.arange(side) for side in self.grid_size))
        voxel_count = len(coordinates) // len(time)
        self.voxel_count = voxel_count
        self.sequence_length = len(coordinates)
        self._block_mask = None
        self._block_mask_device = None
        self._compiled_training_block = None
        self.query = nn.Parameter(torch.empty(voxel_count, self.dim))
        nn.init.normal_(self.query, std=0.02)
        bands = torch.pi * torch.tensor(POSE_FOURIER_MULTIPLIERS, dtype=torch.float32)
        self.register_buffer("bands", bands, persistent=False)
        pairs_per_axis = (self.dim // settings["heads"]) // 8
        phase = _phase(coordinates, pairs_per_axis, settings["rope_base"])
        self.register_buffer("rotary_cos", phase.cos(), persistent=False)
        self.register_buffer("rotary_sin", phase.sin(), persistent=False)
        frames = coordinates[:, 0]
        # 帧内双向可见，历史与两级记忆只依赖当前及过去的帧。
        self.register_buffer("attention_mask", frames[:, None] >= frames[None, :], persistent=False)

    def prepare_flex_attention(self, device=None):
        """在 CUDA 且头维为 [16, 256] 范围内的 2 的幂次时预构建块稀疏帧级因果掩码。"""
        device = self.attention_mask.device if device is None else torch.device(device)
        head_dim = self.blocks[0].attention.head_dim
        if (flex_attention is None or create_block_mask is None or device.type != "cuda"
                or head_dim < 16 or head_dim > 256 or (head_dim & (head_dim - 1)) != 0):
            self._block_mask = self._block_mask_device = None
            return False
        voxels = self.voxel_count

        def frame_causal(_b, _h, q_idx, kv_idx):
            return (q_idx // voxels) >= (kv_idx // voxels)

        self._block_mask = create_block_mask(
            frame_causal, B=None, H=None, Q_LEN=self.sequence_length,
            KV_LEN=self.sequence_length, device=device, _compile=False,
        )
        self._block_mask_device = device
        return True

    def compile_training_blocks(self, compile_callable):
        """按块编译多卡训练，使输出头及后部块的梯度能在其余块反传时归约。"""
        self._compiled_training_block = compile_callable(_run_block, dynamic=True)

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
        rotary = self.rotary_cos, self.rotary_sin
        mask = (self._block_mask if self._block_mask is not None and self._block_mask_device == x.device
                else self.attention_mask)
        run_block = (self._compiled_training_block if self.training and self._compiled_training_block is not None
                     else _run_block)
        for block in self.blocks:
            state = next(states) if block.memory is not None else None
            x, state = run_block(block, recompute, x, condition, rotary, mask, batch_steps, state)
            if block.memory is not None:
                next_states.append(state)
        return x, tuple(next_states)

    def _predict(self, history, actions, batch_steps, memory):
        layers = len(self.blocks) // 2
        state_shape = (batch_steps[0], self.query.shape[0], self.dim)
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
