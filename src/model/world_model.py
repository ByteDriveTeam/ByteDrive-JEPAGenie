"""三分支输入、只读内容CLS、寄存器及条件MeanFlow世界模型。

模块: src/model/world_model.py
依赖: torch, src.model.layers, src.model.losses
读取配置: model, training（由调用方传入）
对外接口: WorldModel.encode, compute_loss, sample_next, rollout
"""

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .layers import RMSNorm, Layout, TransformerBlock, AdaFuse, isolate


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
        d, p, t = cfg["dim"], cfg["patch_size"], cfg["tubelet_size"]
        self.semantic = nn.Embedding(cfg["semantic_classes"], cfg["label_dim"])
        self.instance = nn.Embedding(cfg["instances"], cfg["label_dim"])
        # RGB3+depth1+valid1+flow2+valid1+visible1，再加两种类别嵌入。
        self.visual = nn.Conv3d(9 + 2 * cfg["label_dim"], d, (t, p, p), (t, p, p), bias=False)
        self.table = nn.Conv3d(4, d, (t, p, p), (t, p, p), bias=False)
        self.cube = nn.Conv3d(3, d, (t, p, p), (t, p, p), bias=False)
        self.fuse_norm = RMSNorm(2 * d, cfg["norm_eps"])
        self.fuse = nn.Linear(2 * d, d, bias=False)

    def forward(self, batch):
        semantic = self.semantic(batch["semantic"]).permute(0, 1, 4, 2, 3)
        instance = self.instance(batch["instance"]).permute(0, 1, 4, 2, 3)
        visual = torch.cat((batch["image"], semantic, instance), 2).transpose(1, 2)
        visual = self.visual(visual).permute(0, 2, 3, 4, 1).flatten(2, 3)
        table = self.table(batch["table"].transpose(1, 2)).permute(0, 2, 3, 4, 1).flatten(2, 3)
        image = self.fuse(self.fuse_norm(torch.cat((visual, table), -1)))
        b, t, faces, channels, h, w = batch["cube"].shape
        cube = batch["cube"].permute(0, 2, 3, 1, 4, 5).reshape(b * faces, channels, t, h, w)
        cube = self.cube(cube)
        _, d, k, ph, pw = cube.shape
        cube = cube.reshape(b, faces, d, k, ph, pw).permute(0, 3, 1, 4, 5, 2).flatten(2, 4)
        return torch.cat((image, cube), 2)


class TimeCondition(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.register_buffer("frequencies", torch.logspace(
            0, math.log10(cfg["time_max_frequency"]), cfg["time_frequencies"]))
        self.mlp = nn.Sequential(nn.Linear(4 * cfg["time_frequencies"], cfg["dim"]),
                                 nn.SiLU(), nn.Linear(cfg["dim"], cfg["dim"]))

    def forward(self, r, t):
        times = torch.stack((t, t - r), -1)
        phase = times[..., None] * self.frequencies * (2 * math.pi)
        return self.mlp(torch.cat((phase.sin(), phase.cos()), -1).flatten(-2))


class WorldModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        c = cfg["model"]
        self.cfg = c
        self.tokenizer = Tokenizer(c)
        self.blocks = nn.ModuleList([TransformerBlock(c) for _ in range(c["blocks"])])
        self.adafuse = AdaFuse(c)
        self.decoder = nn.ModuleList([TransformerBlock(c, adaptive=True)
                                      for _ in range(c["decoder_blocks"])])
        self.time_condition = TimeCondition(c)
        self.action = nn.Embedding(len(c["action_vocabulary"]) + 1, c["dim"])
        self.action_position = nn.Parameter(torch.randn(9, c["dim"]) * .02)
        self.cls_query = nn.Parameter(torch.randn(c["dim"]) * .02)
        self.registers = nn.Parameter(torch.randn(c["registers"], c["dim"]) * 1e-6)
        self.decoder_registers = nn.Parameter(torch.randn(c["registers"], c["dim"]) * 1e-6)
        self.force_time = nn.Embedding(c["max_blocks"], c["dim"])
        self.force_face = nn.Embedding(len(c["force_faces"]), c["dim"])
        self.force_row = nn.Embedding(c["force_size"][0] // c["patch_size"], c["dim"])
        self.force_col = nn.Embedding(c["force_size"][1] // c["patch_size"], c["dim"])
        self.output_norm = RMSNorm(c["dim"], c["norm_eps"])
        self.output = nn.Linear(c["dim"], c["dim"], bias=False)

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
        spatial = torch.stack((torch.cat((iy.flatten(), fy.flatten())),
                               torch.cat((ix.flatten(), fx.flatten()))), -1)
        positions = []
        for t in range(blocks):
            force = (self.force_time.weight[t] + self.force_face(face.flatten())
                     + self.force_row(fy.flatten()) + self.force_col(fx.flatten()))
            positions.append(torch.cat((zeros, force), 0))
        rope = torch.arange(self.content_tokens, device=device) < iy.numel()
        return spatial, torch.stack(positions), rope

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
        content = self.tokenizer(batch)
        b, k, p, d = content.shape
        if k > self.cfg["max_blocks"]:
            raise ValueError("episode超过model.max_blocks，禁止静默截断")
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

    def velocity(self, z, r, t, condition, visible, actions, spatial_position):
        """每个独立块对使用同一个DecoderOnly网络；CLS只作为Q。"""
        n, outputs, d = z.shape
        p, regs = outputs - 1, self.cfg["registers"]
        prefix = torch.cat((condition, self.action(actions),
                            self.decoder_registers[None].expand(n, -1, -1)), 1)
        # 当前条件CLS不作为K/V输入。目标CLS的初始内容是其高斯带噪状态。
        future = torch.cat((z[:, :p], self.decoder_registers[None].expand(n, -1, -1), z[:, -1:]), 1)
        x = torch.cat((prefix, future), 1)
        a, length, device = prefix.shape[1], x.shape[1], x.device
        time = torch.cat((torch.zeros(a, device=device, dtype=torch.long),
                          torch.ones(future.shape[1], device=device, dtype=torch.long)))
        cls = torch.arange(length, device=device) == length - 1
        active = torch.cat((visible, actions != len(self.cfg["action_vocabulary"]),
                            torch.ones(n, regs + future.shape[1],
                                       dtype=torch.bool, device=device)), 1)
        position = torch.cat((spatial_position, self.action_position,
                              x.new_zeros(regs, d), spatial_position,
                              x.new_zeros(regs, d), self.cls_query[None]), 0)
        spatial, _, rope = self.content_geometry(1, device)
        xy = torch.cat((spatial, spatial.new_zeros(9 + regs, 2), spatial,
                        spatial.new_zeros(regs + 1, 2)))
        rotation = torch.cat((rope, torch.zeros(9 + regs, dtype=torch.bool, device=device),
                              rope, torch.zeros(regs, dtype=torch.bool, device=device),
                              torch.ones(1, dtype=torch.bool, device=device)))
        layout = Layout(time, torch.cat((time[:, None], xy), -1), rotation, cls,
                        active, active, position)
        x = isolate(x, active)
        completed = [x]
        modulation = self.time_condition(r, t)
        for block in self.decoder:
            partial, x = block(completed, layout, modulation)
            completed.append(partial)
        out = torch.cat((x[:, a:a + p], x[:, -1:]), 1)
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
