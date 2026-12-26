"""提供 3DWS 与 Robotic 共用的回合分块混洗、全局置换与可续训帧采样器。

模块: src/training/episode_sampling.py
依赖: numpy, torch, 标准库
读取配置: —（调用方传入采样策略字段）
对外接口: SAMPLING_KEYS, sampling_strategy, episode_ends, episode_frame_order, EpisodeFrameOrder
"""

from itertools import accumulate, pairwise

import numpy as np
from torch.utils.data import Sampler


SAMPLING_KEYS = ("shuffle_mode", "shuffle_block_frames", "shuffle_buffer_blocks")


def sampling_strategy(settings):
    """提取可冻结写入检查点的三项采样策略配置。"""
    return {key: settings[key] for key in SAMPLING_KEYS}


def episode_ends(episodes):
    """计算各回合在展平帧序列中的累计结束位置。"""
    return list(accumulate(len(entry["frames"]) for entry in episodes))


def episode_frame_order(ends, strategy, seed):
    """按回合连续块缓冲混洗或全局置换生成单轮确定性帧顺序。"""
    if not ends or ends[-1] == 0:
        return np.empty(0, dtype=np.int64)
    rng = np.random.default_rng(seed)
    mode = strategy["shuffle_mode"]
    if mode == "global":
        return rng.permutation(ends[-1])
    if mode != "episode_blocks":
        raise ValueError(f"不支持的 shuffle_mode: {mode!r}")
    block = strategy["shuffle_block_frames"]
    buffer = strategy["shuffle_buffer_blocks"]
    ranges = [(start, min(start + block, end)) for begin, end in pairwise((0, *ends))
              for start in range(begin, end, block)]
    blocks = rng.permutation(len(ranges))
    groups = []
    for position in range(0, len(blocks), buffer):
        indices = np.concatenate([np.arange(*ranges[index]) for index in blocks[position:position + buffer]])
        rng.shuffle(indices)
        groups.append(indices)
    return np.concatenate(groups)


class EpisodeFrameOrder(Sampler):
    """在主进程冻结当轮帧顺序，按已提交样本游标和 rank 分片迭代。"""

    def __init__(self, ends, strategy, rank=0, world_size=1, *, training=True):
        self.ends = list(ends)
        self.size = self.ends[-1] if self.ends else 0
        self.strategy = strategy
        self.rank = rank
        self.world_size = world_size
        self.training = training
        self.epoch_seed = 0
        # 验证预启动会在首轮 reset 前迭代加载器，须在构造时就准备好顺序索引。
        self.indices = (np.empty(0, dtype=np.int64) if training
                        else np.arange(self.size, dtype=np.int64)[self.rank::self.world_size])

    def reset(self, seed, cursor=0):
        """按当前轮种子和已完成全局游标重建待迭代帧索引。"""
        if not 0 <= cursor <= self.size:
            raise ValueError(f"续训帧游标 {cursor} 超出数据集范围 {self.size}")
        self.epoch_seed = seed
        order = (episode_frame_order(self.ends, self.strategy, seed) if self.training
                 else np.arange(self.size, dtype=np.int64))
        self.indices = order[cursor + self.rank::self.world_size]

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        return (int(index) for index in self.indices)
