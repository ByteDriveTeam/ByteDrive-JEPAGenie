"""将不可变的 v4 分片打包为按 manifest 共享的连续数组。

模块: data/world3d/latent_pack.py
依赖: numpy, h5py, torch（半精度转换与组批时）, .latent_windows
读取配置: —
对外接口: ensure_pack, PackedLatents, merge_intervals, LATENT_CACHE_DTYPES
"""

from bisect import bisect_right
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
LATENT_CACHE_DTYPES = ("fp32", "bf16", "fp16")
_STORAGE_DTYPES = {
    "fp32": np.dtype(np.float32),
    "fp16": np.dtype(np.float16),
    # NumPy 原生无 bfloat16，按原始 2 字节 uint16 位模式无损存盘。
    "bf16": np.dtype(np.uint16),
}


def _validate_cache_dtype(dtype):
    if dtype not in LATENT_CACHE_DTYPES:
        raise ValueError(f"不支持的 latent 缓存精度: {dtype}，需要 {LATENT_CACHE_DTYPES}")
    return dtype


def _pack_directory(manifest_path, dtype):
    suffix = "" if dtype == "fp32" else f"-{dtype}"
    return manifest_path.parent / f"packed-v{PACK_VERSION}" / f"{manifest_path.stem}{suffix}"


def _torch_storage_dtype(dtype):
    import torch

    return {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype]


def _encode_latents(values, dtype):
    if dtype == "fp32":
        return np.asarray(values, dtype=np.float32)
    if dtype == "fp16":
        with np.errstate(over="ignore"):
            encoded = np.asarray(values, dtype=np.float16)
        if not np.isfinite(encoded).all():
            raise ValueError("FP16 latent 缓存转换产生非有限值，请改用 latent_cache_dtype: fp32 或 bf16")
        return encoded
    import torch

    tensor = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32)).to(torch.bfloat16)
    return tensor.view(torch.uint16).numpy()


def _decode_latents_numpy(values, dtype):
    if dtype == "fp32":
        return values.copy()
    if dtype == "fp16":
        return values.astype(np.float32)
    return (values.astype(np.uint32) << 16).view(np.float32)


def _numpy_to_torch_view(values, dtype):
    import torch

    tensor = torch.from_numpy(values)
    return tensor.view(torch.bfloat16) if dtype == "bf16" else tensor


def merge_intervals(intervals):
    """合并重叠或相邻的 [start, stop) 帧区间，返回紧凑段表和总帧数。"""
    normalized = sorted((int(start), int(stop)) for start, stop in intervals if int(stop) > int(start))
    if not normalized:
        return (), (), (), 0
    merged = [normalized[0]]
    for start, stop in normalized[1:]:
        prev_start, prev_stop = merged[-1]
        if start <= prev_stop:
            merged[-1] = (prev_start, max(prev_stop, stop))
        else:
            merged.append((start, stop))
    starts, ends, offsets = [], [], []
    cursor = 0
    for start, stop in merged:
        starts.append(start)
        ends.append(stop)
        offsets.append(cursor)
        cursor += stop - start
    return tuple(starts), tuple(ends), tuple(offsets), cursor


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


def _array_header(stream, shape, dtype=_F32):
    np.lib.format.write_array_header_2_0(stream, {"descr": dtype.str, "fortran_order": False, "shape": shape})


def _mapped_array(path):
    try:
        return np.load(path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError(f"无法映射 latent 连续缓存数组: {path}") from exc


def _write_pack(directory, manifest_path, manifest, shape, dtype):
    storage_dtype = _STORAGE_DTYPES[dtype]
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
    frame_bytes = storage_dtype.itemsize * prod(shape) + _F32.itemsize * prod(_ACTION_SHAPE)
    payload = frame_offset * frame_bytes
    info = {"version": PACK_VERSION, "manifest": manifest_path.stem, "dtype": dtype, "episodes": entries}
    index = json.dumps(info).encode("utf-8")
    required = payload + window_offset * 16 + len(index) + 4096
    available = disk_usage(directory).free
    if available < required:
        raise OSError(errno.ENOSPC, f"latent 连续缓存需要 {required} 字节，当前可用 {available} 字节", directory)
    rows_per_copy = max(1, _COPY_BYTES // frame_bytes)
    with (directory / "latents.npy").open("wb") as latents, (directory / "conditions.npy").open("wb") as conditions:
        _array_header(latents, (frame_offset, *shape), storage_dtype)
        _array_header(conditions, (frame_offset, *_ACTION_SHAPE), _F32)
        for episode, (_, _, count, _, _) in zip(manifest["episodes"], entries, strict=True):
            with h5py.File(manifest_path.parent / episode["file"], "r") as handle:
                source_latents, source_conditions = handle["latents"], handle["conditions"]
                for offset in range(0, count, rows_per_copy):
                    rows = slice(offset, min(count, offset + rows_per_copy))
                    _encode_latents(source_latents[rows], dtype).tofile(latents)
                    source_conditions[rows].tofile(conditions)
    np.save(directory / "windows.npy", np.concatenate(windows).astype(np.int64, copy=False), allow_pickle=False)
    (directory / "index.json").write_bytes(index)


def ensure_pack(manifest_path, manifest, *, dtype="fp32"):
    """按身份与精度并发复用或原子构建缓存，返回目录、是否复用。"""
    dtype = _validate_cache_dtype(dtype)
    encoder = manifest["encoder"]
    shape = (encoder["latent_channels"], *encoder["grid_size"])
    directory = _pack_directory(manifest_path, dtype)
    if directory.is_dir():
        return directory, True
    directory.parent.mkdir(parents=True, exist_ok=True)
    with _lock(directory.with_suffix(".lock")):
        if directory.is_dir():
            return directory, True
        with TemporaryDirectory(prefix=".packing-", dir=directory.parent) as temporary:
            staged = Path(temporary) / "pack"
            staged.mkdir()
            _write_pack(staged, manifest_path, manifest, shape, dtype)
            staged.rename(directory)
    return directory, False


class PackedLatents(AbstractContextManager):
    """共享 mmap 存储，支持半精度及按区间分片载入 CPU 或训练设备。"""

    def __init__(self, directory, manifest_path, manifest, *, dtype=None):
        info = json.loads((directory / "index.json").read_text(encoding="utf-8"))
        stored_dtype = _validate_cache_dtype(info.get("dtype", "fp32"))
        if dtype is not None and _validate_cache_dtype(dtype) != stored_dtype:
            raise ValueError(f"latent 连续缓存精度不匹配: 需要 {dtype}，实际为 {stored_dtype}")
        expected_dtype = _STORAGE_DTYPES[stored_dtype]
        self.latents = _mapped_array(directory / "latents.npy")
        self.conditions = _mapped_array(directory / "conditions.npy")
        self.windows = _mapped_array(directory / "windows.npy")
        encoder = manifest["encoder"]
        shape = (encoder["latent_channels"], *encoder["grid_size"])
        entries = info["episodes"]
        if (info["version"] != PACK_VERSION or info["manifest"] != manifest_path.stem
                or [entry[0] for entry in entries] != [item["shard"] for item in manifest["episodes"]]
                or self.latents.shape != (len(self.latents), *shape) or self.latents.dtype != expected_dtype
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
        self.latent_dtype = stored_dtype
        self.resident = None
        self._resident_map = None

    def release_resident(self):
        """释放已驻留的 CUDA 或 RAM 副本，保留只读 mmap 与元数据。"""
        self.resident = None
        self._resident_map = None

    def __exit__(self, *_exc):
        self.release_resident()
        self.latents = self.conditions = self.windows = None

    @property
    def nbytes(self):
        return self.latents.nbytes + self.conditions.nbytes

    def resident_nbytes(self, intervals=None):
        """返回全量或指定分片区间载入后的字节数。"""
        if intervals is None:
            return self.nbytes
        _, _, _, total = merge_intervals(intervals)
        per_frame = (self.latents.itemsize * prod(self.latents.shape[1:])
                     + self.conditions.itemsize * prod(self.conditions.shape[1:]))
        return total * per_frame

    def episode(self, shard):
        """返回回合的全局偏移、帧数与回合内窗口索引。"""
        offset, count, first, windows = self._episodes[shard]
        return offset, count, self.windows[first:first + windows]

    def read_latents_numpy(self, frames):
        """按存储精度读取切片并透明解码为 float32 NumPy 数组。"""
        return _decode_latents_numpy(self.latents[frames], self.latent_dtype)

    def load_ram(self, intervals=None):
        """在 RAM 创建共享只读数据副本，支持按合并区间分片驻留。"""
        if intervals is None:
            self.resident = (self.latents.copy(), self.conditions.copy())
            self._resident_map = None
            return
        starts, ends, offsets, total = merge_intervals(intervals)
        latents = np.empty((total, *self.latents.shape[1:]), dtype=self.latents.dtype)
        conditions = np.empty((total, *self.conditions.shape[1:]), dtype=self.conditions.dtype)
        for start, end, offset in zip(starts, ends, offsets, strict=True):
            span = end - start
            latents[offset:offset + span] = self.latents[start:end]
            conditions[offset:offset + span] = self.conditions[start:end]
        self.resident = (latents, conditions)
        self._resident_map = (starts, ends, offsets)

    def load_cuda(self, device, intervals=None):
        """一次性上传全量或分片缓存，限制宿主机暂存大小。"""
        import torch

        latent_dtype = _torch_storage_dtype(self.latent_dtype)

        def upload_full(array, target_dtype, stored_dtype):
            target = torch.empty(array.shape, dtype=target_dtype, device=device)
            if not len(array):
                return target
            frame_bytes = array.itemsize * prod(array.shape[1:])
            rows = max(1, _COPY_BYTES // frame_bytes)
            for start in range(0, len(array), rows):
                chunk = array[start:start + rows].copy()
                target[start:start + len(chunk)].copy_(_numpy_to_torch_view(chunk, stored_dtype))
            return target

        def upload_sharded(array, target_dtype, stored_dtype, starts, ends, offsets, total):
            target = torch.empty((total, *array.shape[1:]), dtype=target_dtype, device=device)
            if not total:
                return target
            frame_bytes = array.itemsize * prod(array.shape[1:])
            rows = max(1, _COPY_BYTES // frame_bytes)
            for start, end, offset in zip(starts, ends, offsets, strict=True):
                for cursor in range(start, end, rows):
                    stop = min(end, cursor + rows)
                    chunk = array[cursor:stop].copy()
                    pos = offset + (cursor - start)
                    target[pos:pos + len(chunk)].copy_(_numpy_to_torch_view(chunk, stored_dtype))
            return target

        if intervals is None:
            self.resident = (upload_full(self.latents, latent_dtype, self.latent_dtype),
                             upload_full(self.conditions, torch.float32, "fp32"))
            self._resident_map = None
            return
        starts, ends, offsets, total = merge_intervals(intervals)
        self.resident = (
            upload_sharded(self.latents, latent_dtype, self.latent_dtype, starts, ends, offsets, total),
            upload_sharded(self.conditions, torch.float32, "fp32", starts, ends, offsets, total),
        )
        self._resident_map = (starts, ends, offsets)

    def _map_resident_slices(self, indices):
        if self._resident_map is None:
            return indices
        starts, ends, offsets = self._resident_map
        if not starts:
            return None
        mapped = []
        for index in indices:
            pos = bisect_right(starts, index.start) - 1
            if pos < 0 or index.stop > ends[pos]:
                return None
            shift = offsets[pos] - starts[pos]
            mapped.append(slice(index.start + shift, index.stop + shift))
        return mapped

    def batch(self, frames, actions, device, *, latent_dtype=None):
        """从映射或驻留数组按指定顺序构建训练微批，未命中分片自动回退 mmap。"""
        import torch

        def gather(resident_values, mmap_values, indices, stored_dtype, out_dtype=None):
            mapped = self._map_resident_slices(indices) if resident_values is not None else None
            if mapped is not None:
                if isinstance(resident_values, torch.Tensor):
                    tensor = torch.stack([resident_values[index] for index in mapped])
                    return tensor.to(out_dtype) if out_dtype is not None and tensor.dtype != out_dtype else tensor
                values, active_indices = resident_values, mapped
            else:
                values, active_indices = mmap_values, indices

            if device.type == "cpu":
                stacked = np.stack([values[index] for index in active_indices])
                tensor = _numpy_to_torch_view(stacked, stored_dtype)
                return tensor.to(out_dtype) if out_dtype is not None and tensor.dtype != out_dtype else tensor

            length = active_indices[0].stop - active_indices[0].start
            torch_dtype = _torch_storage_dtype(stored_dtype)
            batch = torch.empty((len(active_indices), length, *values.shape[1:]),
                                dtype=torch_dtype, pin_memory=True)
            host_view = batch.view(torch.uint16).numpy() if stored_dtype == "bf16" else batch.numpy()
            for target, index in zip(host_view, active_indices, strict=True):
                np.copyto(target, values[index])
            tensor = batch.to(device, non_blocking=True)
            return tensor.to(out_dtype) if out_dtype is not None and tensor.dtype != out_dtype else tensor

        res_latents, res_conditions = self.resident if self.resident is not None else (None, None)
        return (
            gather(res_latents, self.latents, frames, self.latent_dtype, latent_dtype),
            gather(res_conditions, self.conditions, actions, "fp32"),
        )
