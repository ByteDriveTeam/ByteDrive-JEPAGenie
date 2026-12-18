"""安排同轨迹连续训练块，并在微批间传递高级状态和相邻帧监督所需的真实 latent。

模块: src/training/world3d/world_model/stream.py
依赖: numpy, torch, config, data.world3d
读取配置: —（流长度、批量与反传跨度由调用方传入）
对外接口: StreamSchedule, stream_group
"""

from collections import defaultdict
from heapq import heapify, heappop, heappush
from itertools import zip_longest
from math import ceil
from typing import NamedTuple

import numpy as np
import torch

from config.checks.world3d_world_model import HISTORY_FRAMES

from .rollout import rollout


class Chunk(NamedTuple):
    """同一连续段内一次更新所用的目标区间。"""

    episode: int
    start: int
    steps: int
    age: int
    continues: bool


class StreamSchedule:
    """平衡各批位置的块数，按种子重排每个位置内的独立流。"""

    def __init__(self, runs, horizon, lanes, chunks_per_stream=None, *, non_overlapping=False, start_stride=None):
        self.horizon = horizon
        segments = []
        for episode, start, length in runs:
            limit = length if chunks_per_stream is None else horizon * chunks_per_stream
            step = limit + HISTORY_FRAMES if (non_overlapping and chunks_per_stream is not None) else limit
            if start_stride is not None:
                step = start_stride
            for age in range(0, length, step):
                segments.append((episode, start + age, min(limit, length - age)))
        self.lanes = [[] for _ in range(min(lanes, len(segments)))]
        loads = [(0, lane) for lane in range(len(self.lanes))]
        heapify(loads)
        for segment in sorted(segments, key=lambda item: -item[2]):
            load, lane = heappop(loads)
            self.lanes[lane].append(segment)
            heappush(loads, (load + ceil(segment[2] / horizon), lane))
        self.rounds = max((load for load, _ in loads), default=0)
        self.windows = sum(load for load, _ in loads)

    def _chunks(self, segments, order):
        for index in order:
            episode, start, length = segments[index]
            for age in range(0, length, self.horizon):
                steps = min(self.horizon, length - age)
                yield Chunk(episode, start + age, steps, age, age + steps < length)

    def groups(self, seed):
        """每轮每个位置最多产出一个块，流内按预测目标顺序前进。"""
        rng = np.random.default_rng(seed)
        lanes = [self._chunks(segments, rng.permutation(len(segments))) for segments in self.lanes]
        for chunks in zip_longest(*lanes):
            yield {lane: chunk for lane, chunk in enumerate(chunks) if chunk is not None}


def stream_group(model, dataset, group, active, microbatch, device, precision, tbptt_steps, *,
                 teacher_forcing, dynamic_voxel_alpha, training=False, augment=None, group_by_age=False,
                 group_targets=None, forward=None, last_backward=None):
    """运行一轮流，按步长和状态是否就绪组合微批。"""
    buckets = defaultdict(list)
    for lane, chunk in group.items():
        buckets[chunk.steps, chunk.age if group_by_age else bool(chunk.age)].append(lane)
    if training and group_targets is None:
        group_targets = sum(chunk.steps for chunk in group.values())
    next_active, reports = {}, []
    for bucket_index, lanes in enumerate(buckets.values()):
        for offset in range(0, len(lanes), microbatch):
            batch = lanes[offset:offset + microbatch]
            chunks = [group[lane] for lane in batch]
            warm = bool(chunks[0].age)
            read_history = teacher_forcing or not warm
            if getattr(dataset, "packed", None) is not None:
                exact_fp32 = precision == "fp32"
                target_dtype = torch.float32 if exact_fp32 else None
                frames, actions = dataset.read_batch(chunks, device, include_history=read_history,
                                                     latent_dtype=target_dtype, exact_fp32=exact_fp32)
            else:
                loaded = [dataset.read_chunk(chunk.episode, chunk.start, chunk.steps, include_history=read_history)
                          for chunk in chunks]
                frames, actions = (torch.from_numpy(np.stack(values)).to(device) for values in zip(*loaded, strict=True))
            states = [active[lane] for lane in batch] if warm else []
            memory = tuple(torch.stack(values) for values in zip(*(state[0] for state in states))) if warm else None
            if read_history:
                history, targets = frames[:, :HISTORY_FRAMES], frames[:, HISTORY_FRAMES:]
            else:
                history, targets = torch.stack([state[1] for state in states]), frames
            baseline = previous_target = None
            if not teacher_forcing:
                baseline = torch.stack([state[2] for state in states]) if warm else history[:, -1]
                if warm:
                    previous_target = torch.stack([state[3] for state in states])
            last_batch = bucket_index + 1 == len(buckets) and offset + microbatch >= len(lanes)
            totals, memory, history = rollout(model, history, targets, actions, precision, group_targets,
                                              teacher_forcing=teacher_forcing, augment=augment,
                                              tbptt_steps=tbptt_steps, dynamic_voxel_alpha=dynamic_voxel_alpha,
                                              memory=memory, baseline=baseline, previous_target=previous_target,
                                              forward=forward, last_backward=last_backward if last_batch else None)
            reports.append((chunks, totals))
            for index, (lane, chunk) in enumerate(zip(batch, chunks, strict=True)):
                if chunk.continues:
                    # 独立存储各位置，避免一个切片让整批状态继续驻留。
                    next_active[lane] = (tuple(value[index].clone() for value in memory),
                                         None if teacher_forcing else history[index].clone(),
                                         None if baseline is None else baseline[index].clone(),
                                         None if teacher_forcing else targets[index, -1].clone())
    return reports, next_active
