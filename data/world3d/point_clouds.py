"""读取原始 3DWS 回合的点云与多视角训练帧。

模块: data/world3d/point_clouds.py
依赖: h5py, numpy, Pillow, config, data.ArrayArchiveReader
读取配置: —
对外接口: FOREGROUND_SEMANTIC_NAMES, CloudFrames, ViewCloudFrames, cloud_episodes, view_episodes, semantic_class_lookup, split_episode_groups, split_episodes, split_view_episodes
"""

from contextlib import AbstractContextManager
from itertools import accumulate
from bisect import bisect_right
from collections import OrderedDict

import h5py
import numpy as np
from PIL import Image

from config import project_path
from data import ArrayArchiveReader


XYZ = "point_cloud/xyz"
RGB = "point_cloud/color"
FOREGROUND_SEMANTIC_NAMES = ("table", "left_arm", "right_arm", "object")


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


def semantic_class_lookup(entities):
    """将归档实体 class_id 映射为统一 4 类前景索引（1=table, 2=left_arm, 3=right_arm, 4=object）。"""
    max_cid = max((int(info["class_id"]) for info in (entities or {}).values()), default=0)
    lookup = np.zeros(max_cid + 1, dtype=np.int64)
    for name, info in (entities or {}).items():
        cid = int(info["class_id"])
        if cid <= 0:
            continue
        cname = info.get("class_name", name)
        role = info.get("role", "")
        if role == "table" or cname == "table" or name == "task_table":
            lookup[cid] = 1
        elif name.startswith("left/") or cname.startswith("left/"):
            lookup[cid] = 2
        elif name.startswith("right/") or cname.startswith("right/"):
            lookup[cid] = 3
        else:
            lookup[cid] = 4
    return lookup


def _remap_semantic(raw, lookup):
    raw_i = np.asarray(raw, dtype=np.int64)
    clipped = np.clip(raw_i, 0, len(lookup) - 1)
    mapped = lookup[clipped]
    return np.where(raw_i <= 0, 0, np.where(raw_i < len(lookup), mapped, 4))


def _frame_cameras(arrays_group, calibration, requested):
    candidates = requested if requested else sorted(calibration)
    selected = []
    for name in candidates:
        if name not in calibration:
            if requested:
                return None
            continue
        if all(f"{name}/{suffix}" in arrays_group for suffix in ("rgb", "depth", "depth_valid", "seg_class")):
            selected.append(name)
        elif requested:
            return None
    return selected if selected else None


def view_episodes(path, cameras=()):
    """查找同时包含对齐彩色点云与多视角 RGB/Depth/Seg/标定的完整 3DWS 回合。"""
    root = project_path(path)
    paths = [root] if root.is_file() else sorted(root.rglob("*.h5"))
    requested = list(cameras)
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
            frame_cameras = []
            for index in reader.indices:
                arrays_path = f"frames/{index:08d}/arrays"
                if arrays_path not in reader.file:
                    continue
                arrays_group = reader.file[arrays_path]
                has_xyz = XYZ in arrays_group
                has_rgb = RGB in arrays_group
                if has_xyz != has_rgb:
                    raise ValueError(f"{source} 帧 {index} 的 XYZ 与 RGB 未成对归档")
                if not has_xyz:
                    continue
                calibration = reader.metadata(index).get("calibration", {})
                cams = _frame_cameras(arrays_group, calibration, requested)
                if cams:
                    frames.append(index)
                    frame_cameras.append(cams)
            if frames:
                stat = source.stat()
                episodes.append({
                    "path": str(source),
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "identity": identity,
                    "bounds": reader.description["task"]["workspace"],
                    "frames": frames,
                    "frame_cameras": frame_cameras,
                })
    if not episodes:
        raise FileNotFoundError(f"没有同时包含点云与对齐相机视图的完整 3DWS 回合: {root}")
    return episodes


def split_view_episodes(path, validation_fraction, seed, *, frame_stride=1, cameras=()):
    """在展开帧号前冻结原始回合划分，可选固定步长抽帧（用于 3DGS 多视角渲染训练）。"""
    splits = split_episode_groups(view_episodes(path, cameras=cameras), validation_fraction, seed)
    if frame_stride <= 1:
        return splits
    return {
        name: [
            {**entry,
             "frames": entry["frames"][::frame_stride],
             "frame_cameras": entry["frame_cameras"][::frame_stride]}
            for entry in entries
        ]
        for name, entries in splits.items()
    }


class ViewCloudFrames(AbstractContextManager):
    """按冻结索引读取点云和对齐相机帧。整数索引读取全部相机，三元组 (索引, epoch 种子, 上限) 可抽样。"""

    def __init__(self, episodes, *, open_files=1, render_size=None):
        self.episodes = episodes
        self.ends = list(accumulate(len(entry["frames"]) for entry in episodes))
        self.open_files = open_files
        self.render_size = tuple(render_size) if render_size is not None else None
        self._archives = OrderedDict()
        self._lookups = {}
        self._nearest_grid = {}

    def __getstate__(self):
        return {**self.__dict__, "_archives": OrderedDict(), "_lookups": {}, "_nearest_grid": {}}

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def _indices(self, src_h, src_w, dst_h, dst_w):
        key = (src_h, src_w, dst_h, dst_w)
        if key not in self._nearest_grid:
            rows = np.clip(((np.arange(dst_h) + 0.5) * (src_h / dst_h)).astype(np.intp), 0, src_h - 1)
            cols = np.clip(((np.arange(dst_w) + 0.5) * (src_w / dst_w)).astype(np.intp), 0, src_w - 1)
            self._nearest_grid[key] = (rows[:, None], cols[None, :])
        return self._nearest_grid[key]

    def __getitem__(self, index):
        from src.model.world3d.encoder_decoder.renderer import camera_matrices

        epoch_seed, camera_limit = 0, 0
        if isinstance(index, tuple):
            index, epoch_seed, camera_limit = index
        if not 0 <= index < len(self):
            raise IndexError(index)
        number = bisect_right(self.ends, index)
        entry = self.episodes[number]
        local = index - (self.ends[number - 1] if number else 0)
        frame = entry["frames"][local]
        cameras = entry["frame_cameras"][local]
        if number not in self._archives:
            if len(self._archives) == self.open_files:
                oldest = self._archives.popitem(last=False)
                self._lookups.pop(oldest[0], None)
                oldest[1].close()
            reader = ArrayArchiveReader(entry["path"])
            self._archives[number] = reader
            self._lookups[number] = semantic_class_lookup(reader.description.get("entities", {}))
        self._archives.move_to_end(number)
        archive = self._archives[number]
        lookup = self._lookups[number]

        xyz = archive.array(frame, XYZ)
        rgb = archive.array(frame, RGB)
        bounds = np.array(entry["bounds"], np.float32)
        calibration = archive.metadata(frame)["calibration"]
        if self.render_size is None:
            sizes = {(int(calibration[name]["width"]), int(calibration[name]["height"])) for name in cameras}
            if len(sizes) > 1:
                raise ValueError(
                    f"{entry['path']} 帧 {frame} 各相机分辨率不一致，请在配置中设置 render_size"
                )
        if 0 < camera_limit < len(cameras):
            rng = np.random.default_rng([epoch_seed, index])
            cameras = [cameras[i] for i in rng.choice(len(cameras), size=camera_limit, replace=False)]

        view_rgbs, view_depths, view_valids, view_segs = [], [], [], []
        viewmats, ks, near_fars = [], [], []
        for name in cameras:
            cam_cal = calibration[name]
            viewmat, k_mat, dst_w, dst_h = camera_matrices(cam_cal, render_size=self.render_size)
            cam_rgb = archive.array(frame, f"{name}/rgb")
            cam_depth = archive.array(frame, f"{name}/depth").astype(np.float32, copy=False)
            cam_valid = np.asarray(archive.array(frame, f"{name}/depth_valid"), dtype=bool)
            cam_seg = _remap_semantic(archive.array(frame, f"{name}/seg_class"), lookup)
            src_h, src_w = cam_depth.shape
            if (src_w, src_h) != (dst_w, dst_h):
                cam_rgb = np.asarray(
                    Image.fromarray(cam_rgb).resize((dst_w, dst_h), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )
                rows, cols = self._indices(src_h, src_w, dst_h, dst_w)
                cam_depth = cam_depth[rows, cols]
                cam_valid = cam_valid[rows, cols]
                cam_seg = cam_seg[rows, cols]
            cam_valid = cam_valid & np.isfinite(cam_depth) & (cam_depth > 0.0)
            cam_depth = np.where(cam_valid, cam_depth, np.float32(0.0))
            cam_seg = np.where(cam_valid, cam_seg, np.int64(0))
            view_rgbs.append(cam_rgb)
            view_depths.append(cam_depth)
            view_valids.append(cam_valid)
            view_segs.append(cam_seg)
            viewmats.append(viewmat)
            ks.append(k_mat)
            near_fars.append((float(cam_cal["near"]), float(cam_cal["far"])))

        views = {
            "rgb": np.stack(view_rgbs),
            "depth": np.stack(view_depths),
            "depth_valid": np.stack(view_valids),
            "seg": np.stack(view_segs),
            "viewmat": np.stack(viewmats),
            "K": np.stack(ks),
            "near_far": np.asarray(near_fars, dtype=np.float32),
        }
        return xyz, rgb, bounds, views

    def close(self):
        while self._archives:
            self._archives.popitem()[1].close()
        self._lookups.clear()

    def __exit__(self, *_exc):
        self.close()
