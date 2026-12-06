"""将逐帧命令对齐到连续的 3DWS latent 窗口并管理离线缓存。

模块: data/world3d/latent_windows.py
依赖: h5py, numpy, scipy, config, data.ArrayArchiveReader
读取配置: 归档帧率与 world3d_world_model.encoding_batch_size（经参数传入）
对外接口: action_conditions, cache_episode, publish_manifest, load_manifest, LatentWindows
"""

from bisect import bisect_right
from contextlib import AbstractContextManager
import hashlib
from itertools import accumulate
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from config import project_path
from config.checks.world3d_world_model import ACTION_CONDITION_DIM, HISTORY_FRAMES, ROLLOUT_STEPS
from data import ArrayArchiveReader

from .point_clouds import RGB, XYZ


CACHE_VERSION = 3
CARTESIAN_ACTION = "robot/cartesian_action"


def action_conditions(previous, current, bounds):
    """由成对的 [...,2,10] 双臂命令计算 [...,2,7] 的位姿差和夹爪条件。"""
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
    horizon = np.minimum(horizon[starts], max(ROLLOUT_STEPS))
    windows = np.column_stack((starts, horizon))
    conditions = np.zeros((len(indices), 2, ACTION_CONDITION_DIM), dtype=np.float32)
    conditions[pairs + 1] = action_conditions(commands[pairs], commands[pairs + 1], entry["bounds"])
    coverage = np.zeros(len(indices) + 1, dtype=np.int64)
    np.add.at(coverage, starts, 1)
    np.add.at(coverage, starts + HISTORY_FRAMES + horizon, -1)
    return indices, conditions, windows, np.flatnonzero(coverage.cumsum()[:-1])


def _shard_entry(file, root, identity, specification):
    with h5py.File(file, "r") as handle:
        if handle.attrs.get("identity") != identity:
            raise ValueError(f"latent 缓存身份不匹配: {file}")
        windows = handle["windows"][:]
    return {"file": file.relative_to(root).as_posix(), "identity": specification["group"],
            "shard": identity, "windows": [int((windows[:, 1] >= n).sum()) for n in ROLLOUT_STEPS]}


def cache_episode(root, entry, encoder, batch_size, encode):
    """按回合原子发布只读缓存，返回可用于 manifest 的索引。"""
    with ArrayArchiveReader(entry["path"]) as reader:
        specification = {"encoder": encoder, "group": entry["identity"],
                         "source": {key: entry[key] for key in ("path", "size", "mtime_ns", "bounds")},
                         "bundle": str(reader.file.attrs["bundle_id"]), "version": CACHE_VERSION}
        identity = _digest(specification)
        parent = root / f"v{CACHE_VERSION}" / encoder["sha256"]
        directory = parent / identity
        file = directory / "latent.h5"
        if file.is_file():
            return _shard_entry(file, root, identity, specification), True
        timeline = _timeline(reader, entry)
        if timeline is None:
            return None, False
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
                return _shard_entry(file, root, identity, specification), True
    return _shard_entry(file, root, identity, specification), False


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
    """按阶段读窗口，只保留一个打开的回合文件。"""

    def __init__(self, root, episodes, stage, shape):
        self.horizon = ROLLOUT_STEPS[stage - 1]
        self.episodes = []
        self.archive = None
        self.current = None
        for episode in episodes:
            if not episode["windows"][stage - 1]:
                continue
            path = root / episode["file"]
            with h5py.File(path, "r") as handle:
                rows = handle["windows"][:]
                count = len(handle["frame_index"])
                if (handle.attrs.get("identity") != episode["shard"]
                        or handle["latents"].shape != (count, *shape)
                        or handle["latents"].dtype != np.float32
                        or handle["conditions"].shape != (count, 2, ACTION_CONDITION_DIM)
                        or rows.ndim != 2 or rows.shape[1] != 2 or rows.dtype.kind not in "iu"
                        or np.any(rows[:, 0] < 0) or np.any(rows[:, 1] < 1)
                        or np.any(rows[:, 1] > max(ROLLOUT_STEPS))
                        or np.any(rows[:, 0] + HISTORY_FRAMES + rows[:, 1] > count)):
                    raise ValueError(f"latent 缓存形状或窗口索引无效: {path}")
                starts = rows[rows[:, 1] >= self.horizon, 0]
                if len(starts) != episode["windows"][stage - 1]:
                    raise ValueError(f"latent 缓存窗口数与 manifest 不符: {path}")
                self.episodes.append((path, starts))
        self.ends = list(accumulate(len(starts) for _, starts in self.episodes))

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        number = bisect_right(self.ends, index)
        path, starts = self.episodes[number]
        start = starts[index - (self.ends[number - 1] if number else 0)]
        if self.current != number:
            self.__exit__()
            self.archive = h5py.File(path, "r")
            self.current = number
        stop = start + HISTORY_FRAMES + self.horizon
        actions = self.archive["conditions"][start + HISTORY_FRAMES - 1:stop - 1]
        return self.archive["latents"][start:stop], actions

    def __exit__(self, *_exc):
        if self.archive is not None:
            self.archive.close()
            self.archive = None
            self.current = None
