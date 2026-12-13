"""将不可变的 v4 分片打包为按 manifest 共享的连续数组。

模块: data/world3d/latent_pack.py
依赖: numpy, h5py, torch（组批时）, .latent_windows
读取配置: —
对外接口: ensure_pack, PackedLatents
"""

from contextlib import AbstractContextManager, contextmanager
import errno
import json
from math import prod
import os
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory
from time import sleep

import h5py
import numpy as np

from config.checks.world3d_world_model import ACTION_CONDITION_DIM

from .latent_windows import read_shard_index, validate_window_index


PACK_VERSION = 1
_COPY_BYTES = 16 * 1024 * 1024
_ACTION_SHAPE = (2, ACTION_CONDITION_DIM)
_F32 = np.dtype(np.float32)


@contextmanager
def _lock(path):
    # 进程异常退出时由操作系统释放锁。等待构建者时无需持有 HDF5 句柄。
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    sleep(0.1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        yield


def _array_header(stream, shape):
    np.lib.format.write_array_header_2_0(stream, {"descr": _F32.str, "fortran_order": False, "shape": shape})


def _mapped_array(path):
    try:
        return np.load(path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError(f"无法映射 latent 连续缓存数组: {path}") from exc


def _write_pack(directory, manifest_path, manifest, shape):
    entries = []
    windows = []
    frame_offset = window_offset = 0
    for episode in manifest["episodes"]:
        path = manifest_path.parent / episode["file"]
        with h5py.File(path, "r") as handle:
            count, rows = read_shard_index(handle, episode, shape)
        validate_window_index(rows, count, episode, path)
        entries.append([episode["shard"], frame_offset, count, window_offset, len(rows)])
        windows.append(rows)
        frame_offset += count
        window_offset += len(rows)
    payload = _F32.itemsize * frame_offset * (prod(shape) + prod(_ACTION_SHAPE))
    info = {"version": PACK_VERSION, "manifest": manifest_path.stem, "episodes": entries}
    index = json.dumps(info).encode("utf-8")
    required = payload + window_offset * 16 + len(index) + 4096
    available = disk_usage(directory).free
    if available < required:
        raise OSError(errno.ENOSPC, f"latent 连续缓存需要 {required} 字节，当前可用 {available} 字节", directory)
    rows_per_copy = max(1, _COPY_BYTES // (_F32.itemsize * (prod(shape) + prod(_ACTION_SHAPE))))
    with (directory / "latents.npy").open("wb") as latents, (directory / "conditions.npy").open("wb") as conditions:
        _array_header(latents, (frame_offset, *shape))
        _array_header(conditions, (frame_offset, *_ACTION_SHAPE))
        for episode, (_, _, count, _, _) in zip(manifest["episodes"], entries, strict=True):
            with h5py.File(manifest_path.parent / episode["file"], "r") as handle:
                source_latents, source_conditions = handle["latents"], handle["conditions"]
                for offset in range(0, count, rows_per_copy):
                    rows = slice(offset, min(count, offset + rows_per_copy))
                    source_latents[rows].tofile(latents)
                    source_conditions[rows].tofile(conditions)
    np.save(directory / "windows.npy", np.concatenate(windows).astype(np.int64, copy=False), allow_pickle=False)
    (directory / "index.json").write_bytes(index)


def ensure_pack(manifest_path, manifest):
    """按身份并发复用或原子构建缓存，返回目录、是否复用。"""
    encoder = manifest["encoder"]
    shape = (encoder["latent_channels"], *encoder["grid_size"])
    directory = manifest_path.parent / f"packed-v{PACK_VERSION}" / manifest_path.stem
    if directory.is_dir():
        return directory, True
    directory.parent.mkdir(parents=True, exist_ok=True)
    with _lock(directory.with_suffix(".lock")):
        if directory.is_dir():
            return directory, True
        with TemporaryDirectory(prefix=".packing-", dir=directory.parent) as temporary:
            staged = Path(temporary) / "pack"
            staged.mkdir()
            _write_pack(staged, manifest_path, manifest, shape)
            staged.rename(directory)
    return directory, False


class PackedLatents(AbstractContextManager):
    """共享 mmap 存储，并可将数据载入 CPU 或训练设备。"""

    def __init__(self, directory, manifest_path, manifest):
        info = json.loads((directory / "index.json").read_text(encoding="utf-8"))
        self.latents = _mapped_array(directory / "latents.npy")
        self.conditions = _mapped_array(directory / "conditions.npy")
        self.windows = _mapped_array(directory / "windows.npy")
        encoder = manifest["encoder"]
        shape = (encoder["latent_channels"], *encoder["grid_size"])
        entries = info["episodes"]
        if (info["version"] != PACK_VERSION or info["manifest"] != manifest_path.stem
                or [entry[0] for entry in entries] != [item["shard"] for item in manifest["episodes"]]
                or self.latents.shape != (len(self.latents), *shape) or self.latents.dtype != _F32
                or self.conditions.shape != (len(self.latents), *_ACTION_SHAPE) or self.conditions.dtype != _F32
                or self.windows.shape != (len(self.windows), 2) or self.windows.dtype != np.int64
                or not all(array.flags.c_contiguous for array in (self.latents, self.conditions, self.windows))):
            raise ValueError(f"latent 连续缓存与 manifest 不符: {directory}")
        self._episodes = {}
        frame_offset = window_offset = 0
        for shard, start, count, first_window, window_count in entries:
            if start != frame_offset or first_window != window_offset or min(count, window_count) < 1:
                raise ValueError(f"latent 连续缓存偏移无效: {directory}")
            self._episodes[shard] = (start, count, first_window, window_count)
            frame_offset += count
            window_offset += window_count
        if (frame_offset, window_offset) != (len(self.latents), len(self.windows)):
            raise ValueError(f"latent 连续缓存索引长度无效: {directory}")
        self.resident = None

    def __exit__(self, *_exc):
        self.resident = self.latents = self.conditions = self.windows = None

    @property
    def nbytes(self):
        return self.latents.nbytes + self.conditions.nbytes

    def episode(self, shard):
        """返回回合的全局偏移、帧数与回合内窗口索引。"""
        offset, count, first, windows = self._episodes[shard]
        return offset, count, self.windows[first:first + windows]

    def load_ram(self):
        """在 RAM 创建共享只读数据副本。"""
        self.resident = (self.latents.copy(), self.conditions.copy())

    def load_cuda(self, device):
        """一次性上传缓存，限制宿主机暂存大小。"""
        import torch

        def upload(array):
            target = torch.empty(array.shape, dtype=torch.float32, device=device)
            rows = max(1, _COPY_BYTES // array[0].nbytes)
            for start in range(0, len(array), rows):
                chunk = array[start:start + rows].copy()
                target[start:start + len(chunk)].copy_(torch.from_numpy(chunk))
            return target

        self.resident = (upload(self.latents), upload(self.conditions))

    def batch(self, frames, actions, device):
        """从映射或驻留数组按指定顺序构建训练微批。"""
        import torch

        source = self.resident if self.resident is not None else (self.latents, self.conditions)

        def gather(values, indices):
            if isinstance(values, torch.Tensor):
                return torch.stack([values[index] for index in indices])
            if device.type == "cpu":
                return torch.from_numpy(np.stack([values[index] for index in indices]))
            length = indices[0].stop - indices[0].start
            batch = torch.empty((len(indices), length, *values.shape[1:]), dtype=torch.float32, pin_memory=True)
            for target, index in zip(batch.numpy(), indices, strict=True):
                np.copyto(target, values[index])
            return batch.to(device, non_blocking=True)

        return tuple(gather(values, indices) for values, indices in zip(source, (frames, actions), strict=True))
