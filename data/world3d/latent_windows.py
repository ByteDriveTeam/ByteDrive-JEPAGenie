"""将逐帧命令对齐到连续的 3DWS latent 窗口并管理离线缓存。

模块: data/world3d/latent_windows.py
依赖: h5py, numpy, scipy, torch（按分片页锁定组批时）, config, data.ArrayArchiveReader
读取配置: 归档帧率与 world3d_world_model.encoding_batch_size（经参数传入）
对外接口: action_conditions, cache_episode, publish_manifest, load_manifest, read_shard_index,
          validate_window_index, LatentWindows
"""

from bisect import bisect_right
from collections import OrderedDict
from contextlib import AbstractContextManager
import hashlib
from itertools import accumulate
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from config import load_config, project_path
from config.checks.world3d_world_model import ACTION_CONDITION_DIM, HISTORY_FRAMES, STAGE_COUNT, rollout_steps
from data import ArrayArchiveReader

from .point_clouds import RGB, XYZ


CACHE_VERSION = 4
WINDOW_COUNTS_AT = (1, 1, 8, 16)
CARTESIAN_ACTION = "robot/cartesian_action"


def action_conditions(previous, current, bounds):
    """由成对的 [...,2,10] 双臂命令提取位姿差和当前积分区间的夹爪二值目标。"""
    bounds = np.asarray(bounds, dtype=np.float64)
    if (bounds.shape != (2, 3) or not np.isfinite(bounds).all()
            or np.any(bounds[1] <= bounds[0])):
        raise ValueError("3DWS 工作区需要有限且严格递增的 [2,3] 边界")
    previous, current = (np.asarray(values, dtype=np.float64) for values in (previous, current))
    if previous.shape != current.shape or current.shape[-2:] != (2, 10):
        raise ValueError("双臂命令需要同形的 [...,2,10] 数组")

    def orientation(commands):
        x, y = np.split(commands[..., 3:9], 2, axis=-1)
        z = np.cross(x, y)
        if (not np.isfinite(commands).all() or np.any(np.linalg.norm(z, axis=-1) < 0.5)
                or np.any((commands[..., 9] != 0) & (commands[..., 9] != 1))):
            raise ValueError("3DWS 命令包含非有限值、退化旋转或非二值夹爪命令")
        return Rotation.from_matrix(np.stack((x, y, z), axis=-1).reshape(-1, 3, 3))

    span = bounds[1] - bounds[0]
    translation = (current[..., :3] - previous[..., :3]) / span
    rotation = (orientation(current) * orientation(previous).inv()).as_rotvec()
    rotation = rotation.reshape(*current.shape[:-1], 3) / np.pi
    return np.concatenate((translation, rotation, current[..., 9:]), axis=-1).astype(np.float32)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def _run_lengths(valid, links):
    lengths = np.zeros(len(valid) + 1, dtype=np.int64)
    for row in range(len(valid) - 1, -1, -1):
        if valid[row]:
            lengths[row] = 1 + (lengths[row + 1] if links[row] else 0)
    return lengths[:-1]


def _timeline(reader, entry):
    indices = np.asarray(reader.indices, dtype=np.int64)
    point_rows = np.isin(indices, entry["frames"])
    commands = np.zeros((len(indices), 2, 10), dtype=np.float32)
    action_rows = np.zeros_like(point_rows)
    times = np.empty(len(indices), dtype=np.float64)
    for row, index in enumerate(indices):
        metadata = reader.metadata(index)
        times[row] = metadata["time"]
        if metadata.get("event", {}).get("action_valid") is True and not metadata.get("terminal", False):
            command = reader.array(index, CARTESIAN_ACTION, missing_ok=True)
            if command is not None:
                if command.shape != (2, 10):
                    raise ValueError(f"{entry['path']} 帧 {index}: 动作需要 [2,10]")
                commands[row] = command
                action_rows[row] = True
    if len(indices) <= HISTORY_FRAMES:
        return None
    interval = np.diff(times)
    consecutive = np.diff(indices) == 1
    config = json.loads(reader.file.attrs.get("config", "{}"))
    rate = config.get("simulation", {}).get("frame_hz")
    if rate is None:
        measured = interval[consecutive]
        if not len(measured):
            return None
        rate = 1 / np.median(measured) if np.all(measured > 0) else np.nan
    if not np.isfinite(times).all() or not np.isfinite(rate) or rate <= 0:
        raise ValueError(f"{entry['path']}: 帧时间或帧率无效")
    links = np.append(consecutive & np.isclose(interval, 1 / rate, rtol=1e-5, atol=1e-7), False)
    pairs = np.flatnonzero(links[:-1] & action_rows[:-1] & action_rows[1:])
    valid_conditions = np.zeros_like(action_rows)
    valid_conditions[pairs + 1] = True
    # 末个历史帧的命令用于预测紧随其后的第一帧。
    last_history = HISTORY_FRAMES - 1
    observed = _run_lengths(point_rows, links)[:-last_history]
    conditioned = _run_lengths(valid_conditions, links)[last_history:]
    horizon = np.minimum(observed - HISTORY_FRAMES, conditioned)
    starts = np.flatnonzero(horizon > 0)
    if not len(starts):
        return None
    horizon = np.minimum(horizon[starts], WINDOW_COUNTS_AT[-1])
    windows = np.column_stack((starts, horizon))
    conditions = np.zeros((len(indices), 2, ACTION_CONDITION_DIM), dtype=np.float32)
    conditions[pairs + 1] = action_conditions(commands[pairs], commands[pairs + 1], entry["bounds"])
    coverage = np.zeros(len(indices) + 1, dtype=np.int64)
    np.add.at(coverage, starts, 1)
    np.add.at(coverage, starts + HISTORY_FRAMES + horizon, -1)
    return indices, conditions, windows, np.flatnonzero(coverage.cumsum()[:-1])


def _window_lengths(rows, count, path):
    if rows.ndim != 2 or rows.shape[1] != 2 or rows.dtype.kind not in "iu" or not len(rows):
        raise ValueError(f"latent 缓存窗口索引无效: {path}")
    starts = rows[:, 0].astype(np.int64)
    if starts[0] < 0 or starts[-1] >= count or np.any(starts[1:] <= starts[:-1]):
        raise ValueError(f"latent 缓存窗口起点无效: {path}")
    # 保留每个有效起点，连续起点的数量给出裁剪前的完整预测长度。
    positions = np.arange(len(starts))
    breaks = np.append(np.diff(starts) != 1, True)
    ends = np.minimum.accumulate(np.where(breaks, positions, len(starts))[::-1])[::-1]
    lengths = ends - positions + 1
    if (np.any(lengths > count - HISTORY_FRAMES - starts)
            or not np.array_equal(rows[:, 1], np.minimum(lengths, WINDOW_COUNTS_AT[-1]))):
        raise ValueError(f"latent 缓存窗口长度无效: {path}")
    return lengths


def _shard_entry(file, root, identity, specification):
    with h5py.File(file, "r") as handle:
        if handle.attrs.get("identity") != identity:
            raise ValueError(f"latent 缓存身份不匹配: {file}")
        lengths = _window_lengths(handle["windows"][:], len(handle["frame_index"]), file)
    entry = {"file": file.relative_to(root).as_posix(), "identity": specification["group"],
             "shard": identity, "windows": [int((lengths >= n).sum()) for n in WINDOW_COUNTS_AT]}
    return entry, lengths


def cache_episode(root, entry, encoder, batch_size, encode):
    """按回合原子发布只读缓存，返回 manifest 条目、完整窗口长度及缓存命中状态。"""
    with ArrayArchiveReader(entry["path"]) as reader:
        specification = {"encoder": encoder, "group": entry["identity"],
                         "source": {key: entry[key] for key in ("path", "size", "mtime_ns", "bounds")},
                         "bundle": str(reader.file.attrs["bundle_id"]), "version": CACHE_VERSION}
        identity = _digest(specification)
        parent = root / f"v{CACHE_VERSION}" / encoder["sha256"]
        directory = parent / identity
        file = directory / "latent.h5"
        if file.is_file():
            return (*_shard_entry(file, root, identity, specification), True)
        timeline = _timeline(reader, entry)
        if timeline is None:
            return None, None, False
        indices, conditions, windows, rows = timeline
        parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".encoding-", dir=parent) as temporary:
            staged = Path(temporary) / "episode"
            staged.mkdir()
            with h5py.File(staged / file.name, "w") as handle:
                handle.attrs["identity"] = identity
                handle.attrs["specification"] = json.dumps(specification, sort_keys=True)
                handle.create_dataset("frame_index", data=indices)
                handle.create_dataset("conditions", data=conditions)
                handle.create_dataset("windows", data=windows)
                shape = (encoder["latent_channels"], *encoder["grid_size"])
                latents = handle.create_dataset("latents", (len(indices), *shape), dtype="f4",
                                                chunks=(1, *shape), compression="lzf")
                bounds = np.asarray(entry["bounds"], dtype=np.float32)
                for start in range(0, len(rows), batch_size):
                    batch = rows[start:start + batch_size]
                    clouds = [(reader.array(indices[row], XYZ), reader.array(indices[row], RGB), bounds)
                              for row in batch]
                    values = encode(clouds)
                    if values.shape != (len(batch), *shape) or not np.isfinite(values).all():
                        raise ValueError(f"{entry['path']}: Encoder latent 的形状或数值无效")
                    latents[batch] = values
            stat = Path(entry["path"]).stat()
            if (stat.st_size, stat.st_mtime_ns) != (entry["size"], entry["mtime_ns"]):
                raise RuntimeError(f"离线编码期间源回合发生变化: {entry['path']}")
            try:
                staged.rename(directory)
            except OSError:
                if not file.is_file():
                    raise
                return (*_shard_entry(file, root, identity, specification), True)
    return (*_shard_entry(file, root, identity, specification), False)


def publish_manifest(root, encoder, episodes):
    """发布可并行复用的版本化缓存清单。"""
    manifest = {"version": CACHE_VERSION, "encoder": encoder, "episodes": episodes}
    identity = _digest(manifest)
    path = root / f"manifest-{identity}.json"
    if not path.is_file():
        with TemporaryDirectory(prefix=".manifest-", dir=root) as temporary:
            staged = Path(temporary) / path.name
            staged.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
            try:
                staged.replace(path)
            except OSError:
                if not path.is_file():
                    raise
    return path


def load_manifest(path):
    """读取经过内容摘要校验的缓存清单。"""
    path = project_path(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("version") != CACHE_VERSION:
        raise ValueError(f"latent manifest 需要 v{CACHE_VERSION}，请重新运行 prepare-3dws-world-model: {path}")
    if path.stem != f"manifest-{_digest(manifest)}":
        raise ValueError(f"latent manifest 的身份无效: {path}")
    return path, manifest


class LatentWindows(AbstractContextManager):
    """按阶段生成窗口和连续段索引，并读取对应的 latent 和动作。"""

    def __init__(self, root, episodes, stage, shape, *, settings=None, packed=None, open_files=32):
        if type(stage) is not int or not 1 <= stage <= STAGE_COUNT:
            raise ValueError("需要阶段 1–4")
        if settings is None:
            settings = load_config()["world3d_world_model"]
        horizon = rollout_steps(settings)[stage - 1]
        self.horizon = horizon
        self.episodes = []
        self.runs = []
        self._shape = tuple(shape)
        self._shards = []
        self._open_files = max(1, int(open_files))
        self._archives = OrderedDict()
        self._verified_shards = set()
        self.packed = packed
        for episode in episodes:
            path = root / episode["file"]
            if packed is None:
                with h5py.File(path, "r") as handle:
                    count, rows = read_shard_index(handle, episode, shape)
                source = path
            else:
                offset, count, rows = packed.episode(episode["shard"])
                source = (offset, offset + count)
            lengths = validate_window_index(rows, count, episode, path)
            starts = rows[lengths >= horizon, 0].astype(np.int64)
            if len(starts):
                for position in np.flatnonzero(np.r_[True, np.diff(rows[:, 0]) != 1]):
                    if lengths[position] >= horizon:
                        self.runs.append((len(self.episodes), int(rows[position, 0]), int(lengths[position])))
                if packed is None:
                    self._verified_shards.add(len(self.episodes))
                self._shards.append((path, episode["shard"], count))
                self.episodes.append((source, starts))
        self.ends = list(accumulate(len(starts) for _, starts in self.episodes))

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        number = bisect_right(self.ends, index)
        _, starts = self.episodes[number]
        start = starts[index - (self.ends[number - 1] if number else 0)]
        return self.read_chunk(number, start, self.horizon)

    def _open_shard(self, number):
        if number in self._archives:
            self._archives.move_to_end(number)
            return self._archives[number]
        path, shard_id, count = self._shards[number]
        handle = h5py.File(path, "r")
        try:
            if number not in self._verified_shards:
                if (handle.attrs.get("identity") != shard_id
                        or handle["latents"].shape != (count, *self._shape)
                        or handle["latents"].dtype != np.float32
                        or handle["conditions"].shape != (count, 2, ACTION_CONDITION_DIM)
                        or handle["conditions"].dtype != np.float32):
                    raise ValueError(f"latent 缓存形状、类型或身份无效: {path}")
                self._verified_shards.add(number)
        except Exception:
            handle.close()
            raise
        if len(self._archives) >= self._open_files:
            self._archives.popitem(last=False)[1].close()
        self._archives[number] = handle
        return handle

    def read_chunk(self, number, start, steps, *, include_history=True, exact_fp32=False):
        """按回合和有效段内位置读取目标、动作及所需的真实历史。"""
        first_target = start + HISTORY_FRAMES
        stop = first_target + steps
        first_frame = start if include_history else first_target
        if self.packed is not None and not (exact_fp32 and self.packed.latent_dtype != "fp32"):
            frames, actions = self._packed_slices(number, start, steps, include_history)
            return self.packed.read_latents_numpy(frames), self.packed.conditions[actions].copy()
        handle = self._open_shard(number)
        actions = handle["conditions"][first_target - 1:stop - 1]
        return handle["latents"][first_frame:stop], actions

    def _packed_slices(self, number, start, steps, include_history):
        offset, end = self.episodes[number][0]
        target = offset + start + HISTORY_FRAMES
        begin = offset + start if include_history else target
        return slice(begin, min(end, target + steps)), slice(target - 1, min(end, target + steps - 1))

    def _read_shard_batch(self, chunks, device, *, include_history, latent_dtype):
        import torch

        samples = [self.read_chunk(chunk.episode, chunk.start, chunk.steps,
                                   include_history=include_history, exact_fp32=True)
                   for chunk in chunks]
        if device.type == "cpu":
            latents = torch.from_numpy(np.stack([sample[0] for sample in samples]))
            actions = torch.from_numpy(np.stack([sample[1] for sample in samples]))
        else:
            frame_shape = samples[0][0].shape
            action_shape = samples[0][1].shape
            latents_host = torch.empty((len(samples), *frame_shape), dtype=torch.float32, pin_memory=True)
            actions_host = torch.empty((len(samples), *action_shape), dtype=torch.float32, pin_memory=True)
            for idx, (frame_arr, action_arr) in enumerate(samples):
                np.copyto(latents_host[idx].numpy(), frame_arr)
                np.copyto(actions_host[idx].numpy(), action_arr)
            latents = latents_host.to(device, non_blocking=True)
            actions = actions_host.to(device, non_blocking=True)
        if latent_dtype is not None and latents.dtype != latent_dtype:
            latents = latents.to(latent_dtype)
        return latents, actions

    def read_batch(self, chunks, device, *, include_history, latent_dtype=None, exact_fp32=False):
        """从共享缓存直接在目标层级组批，精确 FP32 模式下对半精度缓存回退读取 v4 分片。"""
        if self.packed is not None and not (exact_fp32 and self.packed.latent_dtype != "fp32"):
            slices = [self._packed_slices(chunk.episode, chunk.start, chunk.steps, include_history) for chunk in chunks]
            frames, actions = zip(*slices, strict=True)
            return self.packed.batch(frames, actions, device, latent_dtype=latent_dtype)
        return self._read_shard_batch(chunks, device, include_history=include_history, latent_dtype=latent_dtype)

    def rank_intervals(self, schedule, rank, world_size):
        """提取指定 rank 在调度中实际读取的全局帧区间，供 DDP 分片驻留。"""
        intervals = []
        for lane in schedule.lanes[rank::world_size]:
            for episode, start, length in lane:
                offset, end = self.episodes[episode][0]
                intervals.append((offset + start, min(end, offset + start + HISTORY_FRAMES + length)))
        return intervals

    def __exit__(self, *_exc):
        while self._archives:
            self._archives.popitem()[1].close()


def read_shard_index(handle, episode, shape):
    """验证 v4 分片身份与数组布局，返回帧数和窗口索引。"""
    count = len(handle["frame_index"])
    if (handle.attrs.get("identity") != episode["shard"]
            or handle["latents"].shape != (count, *shape) or handle["latents"].dtype != np.float32
            or handle["conditions"].shape != (count, 2, ACTION_CONDITION_DIM)
            or handle["conditions"].dtype != np.float32):
        raise ValueError(f"latent 缓存形状、类型或身份无效: {handle.filename}")
    return count, handle["windows"][:]


def validate_window_index(rows, count, episode, path):
    """检查分片或连续缓存索引是否匹配清单中的窗口计数。"""
    lengths = _window_lengths(rows, count, path)
    if [int((lengths >= n).sum()) for n in WINDOW_COUNTS_AT] != episode["windows"]:
        raise ValueError(f"latent 缓存窗口数与 manifest 不符: {path}")
    return lengths
