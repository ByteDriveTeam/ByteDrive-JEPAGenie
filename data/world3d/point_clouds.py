"""只读取原始 3DWS 回合的彩色点云采样帧。

模块: data/world3d/point_clouds.py
依赖: h5py, numpy, config, data.ArrayArchiveReader
读取配置: —
对外接口: CloudFrames, cloud_episodes, split_episode_groups, split_episodes
"""

from contextlib import AbstractContextManager
from itertools import accumulate
from bisect import bisect_right
from collections import OrderedDict

import h5py
import numpy as np

from config import project_path
from data import ArrayArchiveReader


XYZ = "point_cloud/xyz"
RGB = "point_cloud/color"


def cloud_episodes(path):
    """查找包含彩色点云的原始回合及其源文件标识。"""
    root = project_path(path)
    paths = [root] if root.is_file() else sorted(root.rglob("*.h5"))
    episodes = []
    for source in paths:
        if source.name.endswith(".partial.h5"):
            continue
        with h5py.File(source, "r") as handle:
            attrs = handle.attrs
            if (attrs.get("pipeline") != "world3d" or attrs.get("array_archive_version") != 3
                    or not attrs.get("bundle_id") or not attrs.get("completed", False)):
                continue
            identity = [str(attrs.get("task", "")), str(attrs.get("seed", attrs["bundle_id"]))]
        with ArrayArchiveReader(source) as reader:
            frames = []
            for index in reader.indices:
                names = f"frames/{index:08d}/arrays/"
                xyz, rgb = names + XYZ in reader.file, names + RGB in reader.file
                if xyz != rgb:
                    raise ValueError(f"{source} 帧 {index} 的 XYZ 与 RGB 未成对归档")
                if xyz:
                    frames.append(index)
            if frames:
                stat = source.stat()
                episodes.append({"path": str(source), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                                 "identity": identity,
                                 "bounds": reader.description["task"]["workspace"], "frames": frames})
    if not episodes:
        raise FileNotFoundError(f"没有完整的 3DWS 点云回合: {root}")
    return episodes


def split_episode_groups(episodes, validation_fraction, seed):
    """确定性划分原始回合，同任务同种子的版本留在同一侧。"""
    identities = sorted({tuple(entry["identity"]) for entry in episodes})
    count = min(len(identities)-1, max(1, round(len(identities)*validation_fraction))) if validation_fraction else 0
    selected = np.random.default_rng(seed).permutation(len(identities))[:count]
    validation = {identities[i] for i in selected}
    # 同任务同种子的多个渲染版本须留在同一个划分。
    return {"train": [entry for entry in episodes if tuple(entry["identity"]) not in validation],
            "validation": [entry for entry in episodes if tuple(entry["identity"]) in validation]}


def split_episodes(path, validation_fraction, seed, *, frame_stride=1):
    """在展开帧号前冻结原始回合划分，可选固定步长抽帧。"""
    splits = split_episode_groups(cloud_episodes(path), validation_fraction, seed)
    if frame_stride <= 1:
        return splits
    return {
        name: [{**entry, "frames": entry["frames"][::frame_stride]} for entry in entries]
        for name, entries in splits.items()
    }


class CloudFrames(AbstractContextManager):
    """按冻结索引读取；每个进程独立打开并管理归档，可选同时返回相邻前帧坐标。"""

    def __init__(self, episodes, *, open_files=1, include_previous=False):
        self.episodes = episodes
        self.ends = list(accumulate(len(entry["frames"]) for entry in episodes))
        self.open_files = open_files
        self.include_previous = bool(include_previous)
        self._archives = OrderedDict()

    def __getstate__(self):
        return {**self.__dict__, "_archives": OrderedDict()}

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        number = bisect_right(self.ends, index)
        entry = self.episodes[number]
        local = index - (self.ends[number - 1] if number else 0)
        frame = entry["frames"][local]
        if number not in self._archives:
            if len(self._archives) == self.open_files:
                self._archives.popitem(last=False)[1].close()
            self._archives[number] = ArrayArchiveReader(entry["path"])
        self._archives.move_to_end(number)
        archive = self._archives[number]
        xyz = archive.array(frame, XYZ)
        rgb = archive.array(frame, RGB)
        bounds = np.array(entry["bounds"], np.float32)
        if not self.include_previous:
            return xyz, rgb, bounds
        prev_xyz = (archive.array(entry["frames"][local - 1], XYZ) if local > 0
                    else np.empty((0, 3), np.float32))
        return xyz, rgb, bounds, prev_xyz

    def close(self):
        while self._archives:
            self._archives.popitem()[1].close()

    def __exit__(self, *_exc):
        self.close()
