"""为归档训练复用主项目采样器，组织可续训的顺序和原始分辨率微批。

模块: robotic_vision/batches.py
依赖: torch, archives, collector (src.training.episode_sampling)
读取配置: collector_root, training
对外接口: ArchiveLoader, collate_frames
"""

from multiprocessing.util import Finalize

import torch
from torch.utils.data import DataLoader, Sampler, get_worker_info

from .archives import ArchiveDataset
from .collector import bind_collector


def collate_frames(samples):
    """按编码分辨率堆叠图像和标定，保留每帧的变长监督数据。"""
    groups = {}
    for xyz, colors, bounds, views, encoder in samples:
        sizes = tuple(image.shape[:2] for image in encoder["rgb"])
        groups.setdefault(sizes, []).append((xyz, colors, bounds, views, encoder))
    batches = []
    for group in groups.values():
        xyz, colors, bounds, views, encoders = zip(*group, strict=True)
        clouds = tuple((torch.as_tensor(points), torch.as_tensor(rgb)) for points, rgb in zip(xyz, colors, strict=True))
        cameras = []
        for frame in views:
            groups = (frame,) if isinstance(frame, dict) else frame
            converted = tuple({key: torch.as_tensor(value) for key, value in view.items()} for view in groups)
            cameras.append(converted[0] if len(converted) == 1 else converted)
        encoder = {key: torch.stack([torch.as_tensor(frame[key]) for frame in encoders])
                   for key in ("K", "viewmat", "near_far")}
        encoder["rgb"] = tuple(torch.stack([torch.as_tensor(image) for image in camera])
                               for camera in zip(*(frame["rgb"] for frame in encoders), strict=True))
        batches.append((clouds, torch.stack([torch.as_tensor(workspace) for workspace in bounds]), tuple(cameras), encoder))
    return batches


class _LegacyFrameOrder(Sampler):
    """仅用于恢复不含 sampling 字段的历史 v8 检查点。"""

    def __init__(self, size, seed):
        self.size, self.seed = size, seed
        self.indices = range(size)

    def reset(self, epoch, cursor):
        if not 0 <= cursor <= self.size:
            raise ValueError(f"续训帧游标 {cursor} 超出数据集范围 {self.size}")
        generator = torch.Generator().manual_seed(self.seed + epoch)
        # 保留旧 DataLoader 在 RandomSampler 前消耗一次 worker seed 的排列。
        torch.empty((), dtype=torch.int64).random_(generator=generator)
        self.indices = torch.randperm(self.size, generator=generator)[cursor:].tolist()

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


def _close_worker_archives(_worker_id):
    dataset = get_worker_info().dataset
    Finalize(None, dataset.close, exitpriority=10)


class ArchiveLoader(DataLoader):
    """复用跨轮 worker，并在训练、验证或异常退出时释放归档。"""

    def __init__(self, entries, settings, device, *, training, sampling=None):
        options = settings["training"]
        episode_sampling = bind_collector(settings["collector_root"]).load("src.training.episode_sampling")
        dataset = ArchiveDataset(entries, settings["collector_root"], open_files=options["open_files_per_worker"],
                                 render_size=options.get("render_size"))
        validation_workers = None if training else options.get("validation_num_workers")
        workers = min(options["num_workers"] if validation_workers is None else validation_workers, len(dataset))
        self.seed = options["seed"]
        self.training = training
        strategy = episode_sampling.sampling_strategy(options) if sampling is None else sampling
        self._legacy_order = training and strategy.get("shuffle_mode") == "legacy_global"
        if self._legacy_order:
            sampler = _LegacyFrameOrder(len(dataset), self.seed)
        else:
            sampler = episode_sampling.EpisodeFrameOrder(
                episode_sampling.episode_ends(entries), strategy, training=training,
            )
        generator = torch.Generator().manual_seed(self.seed)
        worker_options = {"multiprocessing_context": "spawn", "persistent_workers": True,
                          "worker_init_fn": _close_worker_archives} if workers else {}
        if workers and training:
            worker_options["prefetch_factor"] = options.get("prefetch_batches", 2)
        super().__init__(dataset, batch_size=options["batch_size"], sampler=sampler, generator=generator,
                         num_workers=workers, pin_memory=device.type == "cuda",
                         collate_fn=collate_frames, **worker_options)

    def reset(self, epoch, cursor=0):
        """在创建或重置迭代器前设置本轮顺序；共享路径与 3DWS 对齐为 0 起始种子偏移。"""
        if self._legacy_order:
            self.sampler.reset(epoch, cursor)
        elif self.training:
            if epoch < 1:
                raise ValueError(f"训练轮次 epoch 必须为正整数，收到 {epoch}")
            self.sampler.reset(self.seed + epoch - 1, cursor)
        else:
            self.sampler.reset(self.seed, cursor)

    def close(self):
        """先结束持久迭代器，再关闭主进程的读取句柄。"""
        try:
            if self._iterator is not None:
                # DataLoader 没有公开的持久 worker 关闭方法。
                self._iterator._shutdown_workers()
                self._iterator = None
        finally:
            self.dataset.close()
