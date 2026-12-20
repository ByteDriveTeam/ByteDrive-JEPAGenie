"""检查完整 3DWS 多视角回合并复用通过校验的本地索引。

模块: data/world3d/view_index.py
依赖: h5py, numpy, data.array_codec
读取配置: —（调用方传入目录和相机要求）
对外接口: scan_view_episodes, CLOUD_FIELDS
"""

from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import h5py
import numpy as np

from ..array_codec import inspect_packet_header


CLOUD_FIELDS = ("point_cloud/xyz", "point_cloud/color")
VIEW_FIELDS = ("rgb", "depth", "depth_valid", "seg_class")
INDEX_VERSION = 1


class _ArchiveError(ValueError):
    """包含归档位置的结构或数据契约错误。"""


@contextmanager
def _archive_context(location):
    try:
        yield
    except _ArchiveError:
        raise
    except (OSError, KeyError, ValueError, TypeError, AttributeError, RuntimeError, OverflowError) as error:
        raise _ArchiveError(f"{location}: {error}") from error


def _frame_number(key):
    try:
        frame = int(key)
    except ValueError as error:
        raise ValueError(f"帧键 {key!r} 不是有效整数") from error
    if key != f"{frame:08d}":
        raise ValueError(f"帧键 {key!r} 不符合采集器格式，应为 {frame:08d}")
    return frame


def _mapping(value):
    data = json.loads(value)
    if not isinstance(data, dict):
        raise ValueError("JSON 应为对象")
    return data


def _validate_calibration(calibration):
    k = np.asarray(calibration["K"])
    rotation = np.asarray(calibration["camera_to_world_R"])
    translation = np.asarray(calibration["camera_to_world_t"])
    near, far = calibration["near"], calibration["far"]
    if (k.shape != (3, 3) or rotation.shape != (3, 3) or translation.shape != (3,)
            or not all(np.isfinite(value).all() for value in (k, rotation, translation, [near, far]))
            or not np.allclose(k[2], [0, 0, 1]) or np.any(k.diagonal()[:2] <= 0)
            or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-4)
            or not 0 < near < far):
        raise ValueError("相机标定含无效的内参、位姿或裁剪范围")


def _array_signature(arrays, field, location, kinds, shape=None):
    with _archive_context(f"{location} {field}"):
        packet = arrays[field]
        if not isinstance(packet, h5py.Dataset) or packet.ndim != 1 or packet.dtype != np.uint8:
            raise ValueError("应为一维 uint8 数值编码包")
        header = inspect_packet_header(packet)
        actual = tuple(header["shape"])
        dtype = np.dtype(header["dtype"])
        if (not dtype.isnative or dtype.kind not in kinds or dtype.itemsize > 8
                or dtype.kind == "f" and dtype.itemsize not in (2, 4, 8)
                or field.rsplit("/", 1)[-1] in ("rgb", "color") and dtype != np.uint8):
            raise ValueError(f"dtype {dtype} 不符合 {field} 契约")
        if any(type(dim) is not int or dim < 0 for dim in actual):
            raise ValueError(f"无效数组形状 {actual}")
        if shape is not None and actual != shape:
            raise ValueError(f"数组形状 {actual} 与预期 {shape} 不一致")
        return actual


def _camera_frames(arrays, calibration, requested, include_extra, missing):
    absent = [f"{name}/calibration" for name in requested if name not in calibration]
    if absent:
        missing.update(absent)
        return ()
    if requested and not include_extra:
        return requested
    return [name for name in sorted(calibration)
            if name in requested or all(f"{name}/{field}" in arrays for field in VIEW_FIELDS)]


def _scan_archive(source, signature, requested, include_extra, same_size, strict_cloud_pair):
    counts, missing = Counter(), Counter()
    with _archive_context(source), h5py.File(source, "r") as file:
        attrs = file.attrs
        if (attrs.get("pipeline") != "world3d" or attrs.get("array_archive_version") != 3
                or not attrs.get("bundle_id") or not attrs.get("completed", False)):
            return {"entry": None, "counts": {}, "missing": {}}
        counts["archives"] = 1
        with _archive_context(f"{source} settings"):
            _mapping(attrs["settings"])
        with _archive_context(f"{source} description"):
            bounds = _mapping(file["description"].asstr()[()])["task"]["workspace"]
            box = np.asarray(bounds, dtype=np.float64)
            if box.shape != (2, 3) or not np.isfinite(box).all() or (box[0] >= box[1]).any():
                raise ValueError("工作区需提供合法的 XYZ 上下界")
        frame_groups = file["frames"]
        if not isinstance(frame_groups, h5py.Group):
            raise ValueError("frames 应为 HDF5 组")
        frames, frame_cameras, previous = [], [], {}
        required_views = tuple(f"{name}/{field}" for name in requested for field in VIEW_FIELDS)
        for key in sorted(frame_groups):
            frame = _frame_number(key)
            location = f"{source} 帧 {frame}"
            counts["frames"] += 1
            with _archive_context(location):
                group = frame_groups[key]
                arrays = group.get("arrays", {})
                if not isinstance(arrays, (h5py.Group, dict)):
                    raise ValueError("arrays 应为 HDF5 组")
                absent = [field for field in CLOUD_FIELDS if field not in arrays]
                if absent:
                    if strict_cloud_pair and len(absent) == 1:
                        raise ValueError(f"XYZ 与 RGB 未成对归档，缺少 {absent[0]}")
                    missing.update(absent)
                    continue
                missing_views = [field for field in required_views if field not in arrays]
                if missing_views:
                    missing.update(missing_views)
                    continue
                with _archive_context(f"{location} metadata"):
                    calibration = _mapping(group["metadata"].asstr()[()]).get("calibration", {})
                    if not isinstance(calibration, dict):
                        raise ValueError("calibration 应为对象")
                cameras = _camera_frames(arrays, calibration, requested, include_extra, missing)
                if not cameras:
                    continue
                xyz, colors = CLOUD_FIELDS
                shape = _array_signature(arrays, xyz, location, "f")
                if len(shape) != 2 or shape[1] != 3:
                    raise ValueError(f"{xyz} 形状应为 [N,3]，实际为 {shape}")
                _array_signature(arrays, colors, location, "u", shape)
                sizes = set()
                for name in cameras:
                    cal = calibration[name]
                    with _archive_context(f"{location} {name}/calibration"):
                        height, width = cal["height"], cal["width"]
                        if type(height) is not int or type(width) is not int or min(height, width) < 1:
                            raise ValueError("相机标定尺寸须为正整数")
                        if cal != previous.get(name):
                            _validate_calibration(cal)
                            previous[name] = cal
                    sizes.add((height, width))
                    for field, kinds in zip(VIEW_FIELDS, ("u", "f", "b", "iu"), strict=True):
                        expected = (height, width, 3) if field == "rgb" else (height, width)
                        _array_signature(arrays, f"{name}/{field}", location, kinds, expected)
                if same_size and len(sizes) != 1:
                    raise ValueError("同帧参与监督的相机须使用相同的原始分辨率")
                frames.append(frame)
                frame_cameras.append(list(cameras))
        bundle = str(attrs["bundle_id"])
        identity = [str(attrs.get("task", "")), str(attrs.get("seed", bundle))]
    entry = ({"path": str(source), "size": signature[0], "mtime_ns": signature[1],
              "identity": identity, "bundle_id": bundle, "bounds": bounds,
              "frames": frames, "frame_cameras": frame_cameras} if frames else None)
    counts.update(eligible_frames=len(frames))
    return {"entry": entry, "counts": dict(counts), "missing": dict(missing)}


def _stat_signature(source):
    with _archive_context(source):
        stat = source.stat()
    return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_dev, stat.st_ino]


def _read_index(path, source, signature):
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
        entry = stored["entry"]
        if (stored["version"] == INDEX_VERSION and stored["signature"] == signature
                and (entry is None or entry["path"] == str(source))
                and isinstance(stored["counts"], dict) and isinstance(stored["missing"], dict)):
            return stored
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _write_index(path, signature, result):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".view-index-", dir=path.parent) as temporary:
            staged = Path(temporary) / path.name
            staged.write_text(json.dumps({**result, "version": INDEX_VERSION, "signature": signature},
                                         ensure_ascii=False, allow_nan=False), encoding="utf-8")
            staged.replace(path)
    except OSError as error:
        warnings.warn(f"无法保存多视角归档索引 {path}: {error}", RuntimeWarning, stacklevel=2)


def scan_view_episodes(path, cameras=(), *, include_extra=False, same_size=False, strict_cloud_pair=True,
                       cache_dir=None, refresh=False):
    """单次打开归档校验各帧，按文件和相机筛选规则复用本地索引。"""
    root = Path(path).resolve()
    if not root.exists():
        raise FileNotFoundError(f"数据路径不存在: {root}")
    paths = [root] if root.is_file() else sorted(root.rglob("*.h5"))
    entries, missing = [], Counter()
    counts = Counter(files=0, archives=0, frames=0, eligible_frames=0)
    policy = (tuple(cameras), include_extra, same_size, strict_cloud_pair)
    for source in paths:
        if source.name.endswith(".partial.h5"):
            continue
        counts["files"] += 1
        source = source.resolve()
        signature = _stat_signature(source)
        index = None
        if cache_dir is not None:
            key = sha256(repr((str(source), policy)).encode("utf-8")).hexdigest()
            index = Path(cache_dir) / f"{key}.json"
        result = _read_index(index, source, signature) if index is not None and not refresh else None
        if result is None:
            result = _scan_archive(source, signature, *policy)
            if _stat_signature(source) != signature:
                raise _ArchiveError(f"{source}: 归档在索引扫描期间发生变化")
            if index is not None:
                _write_index(index, signature, result)
        if result["entry"] is not None:
            entries.append(result["entry"])
        counts.update(result["counts"])
        missing.update(result["missing"])
    return entries, {**counts, "episodes": len(entries), "missing_fields": dict(missing.most_common())}
