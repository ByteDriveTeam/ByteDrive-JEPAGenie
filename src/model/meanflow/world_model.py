"""三分支输入、只读内容CLS、寄存器及条件MeanFlow世界模型。

模块: src/model/meanflow/world_model.py
依赖: torch, src.model.meanflow.layers, src.model.meanflow.patch_encoder, src.model.meanflow.losses
读取配置: model, training（由调用方传入）
对外接口: WorldModel.encode, compute_loss, set_head_only, sample_next, rollout
"""

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .layers import RMSNorm, Layout, ReadContext, TransformerBlock, AdaFuse, isolate
from .patch_encoder import PatchEncoder

MODEL_VERSION = 3


def sample_visibility(valid, dynamic, ratio, gap):
    """随机排列后的系统抽样：固定基数，并保留指定的边际入选概率。"""
    visible = valid.clone()
    for row in range(valid.shape[0]):
        indices = valid[row].flatten().nonzero().flatten()
        count = indices.numel()
        masked = int(count * ratio)
        if not masked:
            continue
        if masked == count:
            visible[row] = False
            continue
        order = indices[torch.randperm(count, device=indices.device)]
        flags = dynamic[row].flatten()[order].double()
        fraction = flags.mean()
        rate = masked / count
        feasible_gap = torch.minimum(flags.new_tensor(gap), torch.minimum(
            rate / fraction.clamp_min(1e-7),
            (1 - rate) / (1 - fraction).clamp_min(1e-7)))
        probability = rate + feasible_gap * (flags - fraction)
        edges = probability.double().cumsum(0)
        points = torch.arange(masked, device=indices.device, dtype=torch.float64)
        points = points + torch.rand((), device=indices.device)
        selected = torch.searchsorted(edges, points).clamp_max(count - 1)
        visible[row].view(-1)[order[selected]] = False
    return visible


class Tokenizer(nn.Module):
    """视觉、桌面力、物块力独立编码；桌面力随后与视觉逐位置融合。"""
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg["dim"]
        self.semantic = nn.Embedding(cfg["semantic_classes"], cfg["label_dim"])
        self.instance = nn.Embedding(cfg["instances"], cfg["label_dim"])
        # RGB3+depth1+valid1+flow2+valid1+visible1，再加两种类别嵌入。
        self.visual = PatchEncoder(9 + 2 * cfg["label_dim"], cfg)
        self.table = PatchEncoder(4, cfg)
        self.cube = PatchEncoder(3, cfg)
        self.fuse_norm = RMSNorm(2 * d, cfg["norm_eps"])
        self.fuse = nn.Linear(2 * d, d, bias=False)

    def image_patches(self, x):
        b, frames, channels, h, w = x.shape
        p, t = self.cfg["patch_size"], self.cfg["tubelet_size"]
        return x.reshape(b, frames // t, t, channels, h // p, p, w // p, p).permute(0, 1, 4, 6, 3, 2, 5, 7)

    def encode_patches(self, encoder, values, *labels):
        leading = values.shape[:-4]
        outputs = []
        for start in range(0, math.prod(leading), self.cfg["encoder_patch_batch"]):
            flat = torch.arange(start, min(start + self.cfg["encoder_patch_batch"], math.prod(leading)),
                                device=values.device)
            indices = torch.unravel_index(flat, leading)

            def run(*sources, coordinates=indices, module=encoder):
                tiles = sources[0][coordinates]
                if len(sources) > 1:
                    semantic = self.semantic(sources[1][coordinates].squeeze(1)).permute(0, 4, 1, 2, 3)
                    instance = self.instance(sources[2][coordinates].squeeze(1)).permute(0, 4, 1, 2, 3)
                    tiles = torch.cat((tiles, semantic, instance), 1)
                return module(tiles)

            # 只保存底层输入视图，类别展开、Patch拷贝和CNN中间激活在反向时重算。
            if self.training and self.cfg["checkpoint_blocks"] and torch.is_grad_enabled():
                output = checkpoint(run, values, *labels, use_reentrant=False)
            else:
                output = run(values, *labels)
            outputs.append(output)
        return torch.cat(outputs).reshape(*leading, self.cfg["dim"])

    def forward(self, batch):
        visual = self.encode_patches(
            self.visual, self.image_patches(batch["image"]),
            self.image_patches(batch["semantic"].unsqueeze(2)),
            self.image_patches(batch["instance"].unsqueeze(2))).flatten(2, 3)
        table = self.encode_patches(self.table, self.image_patches(batch["table"])).flatten(2, 3)
        image = self.fuse(self.fuse_norm(torch.cat((visual, table), -1)))
        b, frames, faces, channels, h, w = batch["cube"].shape
        p, t = self.cfg["patch_size"], self.cfg["tubelet_size"]
        view = batch["cube"].reshape(b, frames // t, t, faces, channels, h // p, p, w // p, p)
        view = view.permute(0, 1, 3, 5, 7, 4, 2, 6, 8)
        cube = self.encode_patches(self.cube, view).flatten(2, 4)
        return torch.cat((image, cube), 2)


class TimeCondition(nn.Module):
    """官方MeanFlow时间尺度：原始t/间隔各自cos-sin编码、独立MLP后相加。"""
    def __init__(self, cfg):
        super().__init__()
        bins = cfg["time_frequencies"]
        angular = torch.exp(torch.arange(bins, dtype=torch.float32) * (-math.log(cfg["time_max_period"]) / bins))
        self.register_buffer("frequencies", angular)
        self.mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * bins, cfg["dim"]), nn.SiLU(), nn.Linear(cfg["dim"], cfg["dim"]))
            for _ in range(2)])
        for branch in self.mlps:
            for layer in (branch[0], branch[2]):
                nn.init.normal_(layer.weight, std=cfg["time_mlp_init_std"])
                nn.init.zeros_(layer.bias)

    def embedding(self, time):
        # BF16仍先形成FP32相位；float64差分测试保留double精度。
        time = time.float() if time.dtype in (torch.float16, torch.bfloat16) else time
        phase = time[:, None] * self.frequencies
        return torch.cat((phase.cos(), phase.sin()), -1)

    def forward(self, r, t):
        return self.mlps[0](self.embedding(t)) + self.mlps[1](self.embedding(t - r))


class ActionCondition(nn.Module):
    """有序九动作窗口，经MLP形成AdaLN条件，不进入注意力序列。"""
    def __init__(self, cfg):
        super().__init__()
        self.embedding = nn.Embedding(len(cfg["action_vocabulary"]) + 1, cfg["action_dim"],
                                      padding_idx=len(cfg["action_vocabulary"]))
        self.mlp = nn.Sequential(nn.Linear(9 * cfg["action_dim"], cfg["dim"]), nn.SiLU(),
                                 nn.Linear(cfg["dim"], cfg["dim"]))

    def forward(self, actions):
        return self.mlp(self.embedding(actions).flatten(-2))


class WorldModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        c = cfg["model"]
        self.cfg = c
        self.head_only = False
        self.tokenizer = Tokenizer(c)
        self.blocks = nn.ModuleList([TransformerBlock(c) for _ in range(c["blocks"])])
        self.adafuse = AdaFuse(c)
        self.decoder = nn.ModuleList([TransformerBlock(c, adaptive=True)
                                      for _ in range(c["decoder_blocks"])])
        self.time_condition = TimeCondition(c)
        self.action_condition = ActionCondition(c)
        self.cls_query = nn.Parameter(torch.randn(c["dim"]) * .02)
        self.registers = nn.Parameter(torch.randn(c["registers"], c["dim"]) * 1e-6)
        self.decoder_registers = nn.Parameter(torch.randn(c["registers"], c["dim"]) * 1e-6)
        self.force_face = nn.Embedding(len(c["force_faces"]), c["dim"])
        self.force_row = nn.Embedding(c["force_size"][0] // c["patch_size"], c["dim"])
        self.force_col = nn.Embedding(c["force_size"][1] // c["patch_size"], c["dim"])
        self.output_norm = RMSNorm(c["dim"], c["norm_eps"])
        self.output = nn.Linear(c["dim"], c["dim"], bias=False)

    def set_head_only(self, enabled):
        """冻结表征及解码器共享的几何参数，仅保留MeanFlow预测头可训练。"""
        self.head_only = enabled
        self.requires_grad_(not enabled)
        if enabled:
            for module in (self.decoder, self.time_condition, self.action_condition,
                           self.output_norm, self.output):
                module.requires_grad_(True)
            self.decoder_registers.requires_grad_(True)
        self.train(self.training)

    def train(self, mode=True):
        """切换整体模式时保持冻结编码器为eval。"""
        super().train(mode)
        if self.head_only:
            for module in (self.tokenizer, self.blocks, self.adafuse,
                           self.force_face, self.force_row, self.force_col):
                module.eval()
        return self

    @property
    def content_tokens(self):
        c = self.cfg
        return (c["image_size"][0] // c["patch_size"] * (c["image_size"][1] // c["patch_size"])
                + len(c["force_faces"]) * (c["force_size"][0] // c["patch_size"])
                * (c["force_size"][1] // c["patch_size"]))

    def content_geometry(self, blocks, device):
        c, p = self.cfg, self.cfg["patch_size"]
        iy, ix = torch.meshgrid(torch.arange(c["image_size"][0] // p, device=device),
                                torch.arange(c["image_size"][1] // p, device=device), indexing="ij")
        face, fy, fx = torch.meshgrid(torch.arange(len(c["force_faces"]), device=device),
                                     torch.arange(c["force_size"][0] // p, device=device),
                                     torch.arange(c["force_size"][1] // p, device=device), indexing="ij")
        zeros = torch.zeros(iy.numel(), c["dim"], device=device)
        spatial = torch.cat((torch.stack((iy.flatten(), ix.flatten()), -1),
                             torch.zeros(face.numel(), 2, device=device, dtype=torch.long)), 0)
        force = self.force_face(face.flatten()) + self.force_row(fy.flatten()) + self.force_col(fx.flatten())
        positions = torch.cat((zeros, force), 0)[None].expand(blocks, -1, -1)
        # 图像旋转T/H/W，物块H/W坐标为0，仅T轴旋转。
        rope = torch.ones(self.content_tokens, device=device, dtype=torch.bool)
        return spatial, positions, rope

    def _backbone_layout(self, visible, block_valid):
        b, k, p = visible.shape
        c, r, device = self.cfg, self.cfg["registers"], visible.device
        spatial, content_position, content_rope = self.content_geometry(k, device)
        real_history = visible.any(-1).long().cumsum(1) > 0
        active = torch.cat((visible, block_valid[..., None].expand(b, k, r),
                            (block_valid & real_history)[..., None]), -1)
        cls = torch.zeros(p + r + 1, dtype=torch.bool, device=device)
        cls[-1] = True
        position = torch.cat((content_position, content_position.new_zeros(k, r, c["dim"]),
                              self.cls_query[None, None].expand(k, 1, -1)), 1)
        coordinates = torch.cat((torch.arange(k, device=device)[:, None, None].expand(k, p + r + 1, 1),
                                 torch.cat((spatial, spatial.new_zeros(r + 1, 2)), 0)[None].expand(k, -1, -1)), -1)
        return Layout(
            torch.arange(k, device=device).repeat_interleave(p + r + 1),
            coordinates.flatten(0, 1),
            torch.cat((content_rope, torch.zeros(r, dtype=torch.bool, device=device),
                       torch.ones(1, dtype=torch.bool, device=device))).repeat(k),
            cls.repeat(k), active.flatten(1, 2), active.flatten(1, 2), position.flatten(0, 1))

    def encode(self, batch, visible=None):
        """返回未做输出Norm的融合内容/CLS及有效性；寄存器不作为预测目标。"""
        if self.cfg["max_blocks"] and batch["image"].shape[1] // self.cfg["tubelet_size"] > self.cfg["max_blocks"]:
            raise ValueError("输入窗口超过model.max_blocks，禁止静默截断")
        content = self.tokenizer(batch)
        b, k, p, d = content.shape
        valid = batch["block_valid"]
        visible = valid[..., None].expand(b, k, p) if visible is None else visible & valid[..., None]
        layout = self._backbone_layout(visible, valid)
        x = torch.cat((content, self.registers[None, None].expand(b, k, -1, -1),
                       content.new_zeros(b, k, 1, d)), 2).flatten(1, 2)
        completed, features = [isolate(x, layout.active)], []
        for block in self.blocks:
            if self.training and self.cfg["checkpoint_blocks"] and torch.is_grad_enabled():
                # 绑定当前block，防止反向重计算捕获到循环的最后一个block。
                partial, state = checkpoint(
                    lambda *states, module=block: module(list(states), layout),
                    *completed, use_reentrant=False)
            else:
                partial, state = block(completed, layout)
            completed.append(partial)
            features.append(state)
        fused = self.adafuse(features).reshape(b, k, p + self.cfg["registers"] + 1, d)
        return {"features": fused[:, :, :p], "cls": fused[:, :, -1],
                "visible": visible, "valid": valid,
                "cls_valid": valid & (visible.any(-1).long().cumsum(1) > 0)}

    def action_windows(self, actions):
        b, frames = actions.shape
        k, t = frames // self.cfg["tubelet_size"], self.cfg["tubelet_size"]
        ids = actions.reshape(b, k, t)
        pad = torch.full_like(ids[:, :1], len(self.cfg["action_vocabulary"]))
        previous = torch.cat((pad, ids[:, :-1]), 1)
        return torch.cat((previous[:, :-1], ids[:, :-1], ids[:, 1:]), -1)

    def decoder_layouts(self, visible, spatial_position=None):
        """条件T=0、目标T=1，共享空间/面坐标；布局中不包含动作token。"""
        n, p = visible.shape
        regs, d, device = self.cfg["registers"], self.cfg["dim"], visible.device
        spatial, positions, rope = self.content_geometry(1, device)
        position = positions[0] if spatial_position is None else spatial_position
        context_active = torch.cat((visible, torch.ones(n, regs, device=device, dtype=torch.bool)), 1)
        context_time = torch.zeros(p + regs, device=device, dtype=torch.long)
        context = Layout(
            context_time, torch.cat((context_time[:, None], torch.cat((spatial, spatial.new_zeros(regs, 2)))), -1),
            torch.cat((rope, torch.zeros(regs, device=device, dtype=torch.bool))),
            torch.zeros(p + regs, device=device, dtype=torch.bool),
            context_active, context_active, torch.cat((position, position.new_zeros(regs, d))))
        target_time = torch.ones(p + regs + 1, device=device, dtype=torch.long)
        target_active = torch.ones(n, p + regs + 1, device=device, dtype=torch.bool)
        target = Layout(
            target_time, torch.cat((target_time[:, None], torch.cat((spatial, spatial.new_zeros(regs + 1, 2)))), -1),
            torch.cat((rope, torch.zeros(regs, device=device, dtype=torch.bool),
                       torch.ones(1, device=device, dtype=torch.bool))),
            torch.arange(p + regs + 1, device=device) == p + regs,
            target_active, target_active,
            torch.cat((position, position.new_zeros(regs, d), self.cls_query[None])))
        return context, target

    def velocity(self, z, r, t, condition, visible, actions, spatial_position=None):
        """只更新一个目标帧块的噪声状态；条件始终作为可微、只读K/V。"""
        n, outputs, d = z.shape
        p, regs = outputs - 1, self.cfg["registers"]
        context_layout, layout = self.decoder_layouts(visible, spatial_position)
        context_features = torch.cat((condition, self.decoder_registers[None].expand(n, -1, -1)), 1)
        context = ReadContext(isolate(context_features, context_layout.active), context_layout)
        x = torch.cat((z[:, :p], self.decoder_registers[None].expand(n, -1, -1), z[:, -1:]), 1)
        completed = [x]
        modulation = self.time_condition(r, t) + self.action_condition(actions)
        for block in self.decoder:
            partial, x = block(completed, layout, modulation, context)
            completed.append(partial)
        out = torch.cat((x[:, :p], x[:, -1:]), 1)
        return self.output(self.output_norm(out))

    def compute_loss(self, batch):
        """完整/遮蔽分支共享参数；损失仅使用有效块对和全局CLS。"""
        from .losses import world_model_loss
        return world_model_loss(self, batch)

    def forward(self, batch):
        """DDP通过标准Module调用参与前向/反向生命周期。"""
        return self.compute_loss(batch)

    @torch.no_grad()
    def sample_next(self, features, visible, actions, *, generator=None):
        """给定当前块内容和9个计划动作，执行一次MeanFlow采样。"""
        b, p, d = features.shape
        _, positions, _ = self.content_geometry(1, features.device)
        noise = torch.randn(b, p + 1, d, device=features.device, dtype=features.dtype,
                            generator=generator)
        r, t = noise.new_zeros(b), noise.new_ones(b)
        return noise - self.velocity(noise, r, t, features, visible, actions, positions[0])

    @torch.no_grad()
    def rollout(self, features, visible, action_windows, *, generator=None):
        """action_windows为[B,horizon,9]；返回内容及CLS，不重新编码预测潜变量。"""
        outputs = []
        for actions in action_windows.unbind(1):
            sample = self.sample_next(features, visible, actions, generator=generator)
            outputs.append(sample)
            features = sample[:, :-1]
            visible = torch.ones_like(visible)
        return torch.stack(outputs, 1)
