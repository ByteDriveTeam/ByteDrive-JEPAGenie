"""为变长点云及对齐的多视角相机帧生成可续训批次并并行预取。

模块: src/training/world3d/encoder_decoder/cloud_batches.py
依赖: numpy, torch, src.model.world3d.encoder_decoder.checks
读取配置: world3d_encoder_decoder（经参数传入）
对外接口: SAMPLING_KEYS, CloudOrder, cloud_loader
"""

from itertools import pairwise

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from src.model.world3d.encoder_decoder.checks import validate_cloud


SAMPLING_KEYS = ("shuffle_mode", "shuffle_block_frames", "shuffle_buffer_blocks")


class CloudOrder(Sampler):
    """在主进程冻结当轮顺序，按已完成的样本游标迭代。"""

    def __init__(self, ends, strategy, rank=0, world_size=1):
        self.ends = ends
        self.strategy = strategy
        self.rank = rank
        self.world_size = world_size
        self.indices = np.empty(0, dtype=np.int64)

    def reset(self, seed, cursor):
        rng = np.random.default_rng(seed)
        if self.strategy["shuffle_mode"] == "global":
            order = rng.permutation(self.ends[-1])
        else:
            block = self.strategy["shuffle_block_frames"]
            buffer = self.strategy["shuffle_buffer_blocks"]
            ranges = [(start, min(start + block, end)) for begin, end in pairwise((0, *self.ends))
                      for start in range(begin, end, block)]
            blocks = rng.permutation(len(ranges))
            groups = []
            for position in range(0, len(blocks), buffer):
                indices = np.concatenate([np.arange(*ranges[index]) for index in blocks[position:position + buffer]])
                rng.shuffle(indices)
                groups.append(indices)
            order = np.concatenate(groups)
        self.indices = order[cursor + self.rank::self.world_size]

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        return (int(index) for index in self.indices)


def _collate(clouds):
    has_views = bool(clouds) and len(clouds[0]) == 4 and isinstance(clouds[0][3], dict)
    has_previous = bool(clouds) and len(clouds[0]) == 4 and not has_views
    xyz, rgb, bounds, lengths = [], [], [], []
    prev_xyz, prev_lengths = [], []
    views_list = []
    for cloud in clouds:
        if has_views:
            points, colors, workspace = (torch.from_numpy(values) for values in cloud[:3])
            views = {key: torch.from_numpy(val) for key, val in cloud[3].items()}
            views_list.append(views)
        elif has_previous:
            points, colors, workspace, prev_points = (torch.from_numpy(values) for values in cloud)
        else:
            points, colors, workspace = (torch.from_numpy(values) for values in cloud)
            prev_points = None
        validate_cloud(points, colors, workspace)
        xyz.append(points.float())
        rgb.append(colors)
        bounds.append(workspace)
        lengths.append(len(points))
        if has_previous:
            prev = prev_points.float()
            if prev.ndim != 2 or prev.shape[1] != 3 or not torch.isfinite(prev).all():
                raise ValueError("前帧点云 XYZ 须为有限 [M,3] 张量")
            prev_xyz.append(prev)
            prev_lengths.append(len(prev))
    if has_views:
        return torch.cat(xyz), torch.cat(rgb), torch.stack(bounds), lengths, views_list
    if has_previous:
        return torch.cat(xyz), torch.cat(rgb), torch.stack(bounds), lengths, torch.cat(prev_xyz), prev_lengths
    return torch.cat(xyz), torch.cat(rgb), torch.stack(bounds), lengths


def cloud_loader(dataset, settings, device, sampler=None, *, training=True):
    """返回支持 Windows spawn、页锁定和独立随机流的点云/多视角加载器。"""
    workers = settings["num_workers"] if sampler is not None and training else 0
    options = {"multiprocessing_context": "spawn", "prefetch_factor": settings["prefetch_batches"],
               "persistent_workers": True} if workers else {}
    generator = torch.Generator().manual_seed(settings["seed"])
    return DataLoader(dataset, batch_size=settings["batch_size"], sampler=sampler, num_workers=workers,
                      pin_memory=device.type == "cuda", collate_fn=_collate, generator=generator, **options)
