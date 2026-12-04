"""episode划分、离线统计和重叠时间窗口加载，保持现有紧凑档案契约。

模块: data/meanflow/learning.py
依赖: numpy, torch（仅取训练样本时）, data.array_archive, data.meanflow.learning_preprocessing
读取配置: model, training
对外接口: prepare_statistics, load_statistics, EpisodeDataset, collate_episodes, window_frames
"""

import hashlib
import json
import math
from pathlib import Path
import numpy as np
from config import project_path
from ..array_archive import ArrayArchiveReader
from .learning_preprocessing import TableProjection, FramePreprocessor, ChannelMoments, preprocessing_contract


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def complete_indices(reader, tubelet):
    """不跨源帧缺口分块；剔除缺少末端前向光流标注的三帧块。"""
    if reader.file.attrs["array_archive_version"] != 3:
        raise ValueError("训练输入要求统一v3紧凑episode，请先通过现有重建/导出入口补齐")
    indices = reader.indices
    if any(second != first + 1 for first, second in zip(indices, indices[1:])):
        raise ValueError("训练需要连续源帧的完整episode")
    usable = []
    for start in range(0, len(indices) - tubelet + 1, tubelet):
        block = indices[start:start + tubelet]
        if all((reader.metadata(i).get("flow_pair") or {}).get("to_index") == i + 1 for i in block):
            usable.extend(block)
        else:
            if start + tubelet < len(indices):
                raise ValueError("回合内部光流配对缺失，不能静默跨越")
            break
    if len(usable) < 2 * tubelet:
        raise ValueError("episode至少需要两个标注完整的三帧块")
    return usable


def window_frames(cfg, frame_hz):
    """按源记录频率换算窗口，禁止取整改变秒数或跨三帧块边界。"""
    counts = []
    tubelet = cfg["model"]["tubelet_size"]
    for name in ("window_s", "window_stride_s"):
        exact = cfg["training"][name] * frame_hz
        count = round(exact)
        if not math.isclose(exact, count, rel_tol=0, abs_tol=1e-7) or count <= 0 or count % tubelet:
            raise ValueError(f"training.{name}: 在源采样率{frame_hz} Hz下必须对应完整三帧块")
        counts.append(count)
    if counts[0] < 2 * tubelet:
        raise ValueError("训练窗口至少需要两个完整三帧块")
    maximum = cfg["model"]["max_blocks"]
    if maximum and counts[0] // tubelet > maximum:
        raise ValueError("训练窗口超过model.max_blocks，请按源采样率调整资源上限")
    return counts


def prepare_statistics(cfg):
    """先冻结episode划分，再只统计训练集；同时保存共享投影表。"""
    root = project_path(cfg["training"]["data"])
    paths = sorted(path for path in root.rglob("*.h5") if not path.name.endswith(".partial.h5"))
    if not paths:
        raise FileNotFoundError(f"没有episode: {root}")
    rng = np.random.default_rng(cfg["training"]["seed"])
    order = rng.permutation(len(paths))
    fraction = cfg["training"]["validation_fraction"]
    validation_count = min(len(paths) - 1, max(1, round(len(paths) * fraction))) if fraction else 0
    validation = set(order[:validation_count].tolist())
    records, projection = [], None
    moments = {name: ChannelMoments(channels) for name, channels in
               (("rgb", 3), ("depth", 1), ("flow", 2), ("table_force", 3), ("cube_force", 3))}
    for number, path in enumerate(paths):
        with ArrayArchiveReader(path) as reader:
            if projection is None:
                projection = TableProjection(TableProjection.describe(reader, cfg["model"]))
            projection.check(reader, cfg["model"])
            indices = complete_indices(reader, cfg["model"]["tubelet_size"])
            processor = FramePreprocessor(cfg["model"], projection)
            split = "validation" if number in validation else "train"
            if split == "train":
                for index in indices:
                    values, masks, _, _, _, _ = processor.raw(reader, index)
                    for name, moment in moments.items():
                        moment.update(values[name], masks.get(name))
            records.append({"path": path.relative_to(root).as_posix(), "sha256": file_digest(path),
                            "size": path.stat().st_size, "frames": len(indices), "split": split,
                            "frame_hz": json.loads(reader.file.attrs["config"])["simulation"]["frame_hz"]})
    output = project_path(cfg["training"]["statistics"])
    output.parent.mkdir(parents=True, exist_ok=True)
    projection_path = output.with_name(output.stem + ".projection.npz")
    projection.save(projection_path)
    contract = preprocessing_contract(cfg["model"])
    result = {"version": 1, "episodes": records, "preprocessing": contract,
              "projection": projection.signature, "projection_file": projection_path.name,
              "projection_sha256": file_digest(projection_path),
              "statistics": {name: moment.result() for name, moment in moments.items()}}
    result["identity"] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(output)
    return result


def load_statistics(cfg, verify_files=True):
    path = project_path(cfg["training"]["statistics"])
    result = json.loads(path.read_text(encoding="utf-8"))
    identity = {name: value for name, value in result.items() if name != "identity"}
    if hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() != result["identity"]:
        raise ValueError("标准化统计文件内容已改变，身份校验失败")
    if result["version"] != 1 or result["preprocessing"] != preprocessing_contract(cfg["model"]):
        raise ValueError("标准化预处理契约与当前配置不一致")
    projection_path = path.with_name(result["projection_file"])
    if file_digest(projection_path) != result["projection_sha256"]:
        raise ValueError("预计算投影表内容已改变")
    projection = TableProjection.load(projection_path)
    if projection.signature != result["projection"]:
        raise ValueError("投影表标定与统计文件不一致")
    if verify_files:
        root = project_path(cfg["training"]["data"])
        for record in result["episodes"]:
            source = root / record["path"]
            if source.stat().st_size != record["size"] or file_digest(source) != record["sha256"]:
                raise ValueError(f"数据集文件已改变，需要重新离线统计: {source}")
    return result, projection


class EpisodeDataset:
    """按回合划分后生成重叠窗口；只解码当前窗口，不共享文件句柄。"""
    def __init__(self, cfg, statistics, projection, split):
        self.cfg, self.statistics, self.projection = cfg, statistics, projection
        self.episode_records = [r for r in statistics["episodes"] if r["split"] == split]
        self.root = project_path(cfg["training"]["data"])
        self.records = []
        for record in self.episode_records:
            # 旧检查点保留整回合验证语义；旧统计可从原文件补充采样率。
            if "window_s" not in cfg["training"]:
                self.records.append({**record, "start": 0, "stop": record["frames"]})
                continue
            frame_hz = record.get("frame_hz")
            if frame_hz is None:
                with ArrayArchiveReader(self.root / record["path"]) as reader:
                    frame_hz = json.loads(reader.file.attrs["config"])["simulation"]["frame_hz"]
            length, stride = window_frames(cfg, frame_hz)
            for start in range(0, record["frames"] - length + 1, stride):
                self.records.append({**record, "start": start, "stop": start + length})

    def __len__(self):
        return len(self.records)

    def read(self, path, start=0, stop=None):
        c = self.cfg["model"]
        with ArrayArchiveReader(path) as reader:
            self.projection.check(reader, c)
            indices = complete_indices(reader, c["tubelet_size"])
            stop = len(indices) if stop is None else stop
            if start < 0 or stop > len(indices) or start >= stop:
                raise IndexError("窗口超出episode完整标注帧范围")
            if start % c["tubelet_size"] or stop % c["tubelet_size"]:
                raise ValueError("窗口边界必须对齐完整三帧块")
            indices = indices[start:stop]
            if c["max_blocks"] and len(indices) // c["tubelet_size"] > c["max_blocks"]:
                raise ValueError("输入窗口超过model.max_blocks")
            processor = FramePreprocessor(c, self.projection, self.statistics["statistics"])
            frames = [processor.frame(reader, index) for index in indices]
            entities = reader.description["entities"]
            recorded = json.loads(reader.file.attrs["config"])
            clutter_dynamic = recorded["scene"].get("clutter", {}).get("dynamic", False)
            dynamic_ids = [value["id"] for name, value in entities.items()
                           if name in ("t", "pusher") or (value.get("role") == "clutter" and clutter_dynamic)]
        result = {name: np.stack([frame[name] for frame in frames])
                  for name in ("image", "table", "cube", "semantic", "instance")}
        result["actions"] = np.asarray([c["action_vocabulary"].index(frame["action"]) for frame in frames], np.int64)
        if result["semantic"].max() >= c["semantic_classes"] or result["instance"].max() >= c["instances"]:
            raise ValueError("分割ID超过配置词表，请显式扩大模型词表")
        t, p = c["tubelet_size"], c["patch_size"]
        k, h, w = len(frames) // t, *c["image_size"]
        dynamic = np.isin(result["instance"], dynamic_ids)
        dynamic = dynamic.reshape(k, t, h // p, p, w // p, p).any(axis=(1, 3, 5)).reshape(k, -1)
        force_tokens = len(c["force_faces"]) * (c["force_size"][0] // p) * (c["force_size"][1] // p)
        result["dynamic"] = np.concatenate((dynamic, np.ones((k, force_tokens), bool)), -1)
        result["block_valid"] = np.ones(k, bool)
        return result

    def __getitem__(self, index):
        import torch
        record = self.records[index]
        result = self.read(self.root / record["path"], record["start"], record["stop"])
        return {name: torch.from_numpy(value) for name, value in result.items()}


def collate_episodes(samples):
    """只在时间轴补零；block_valid隔离补齐块，保留规整的[B,T,...]。"""
    import torch
    result = {}
    for name in samples[0]:
        longest = max(sample[name].shape[0] for sample in samples)
        first = samples[0][name]
        output = first.new_zeros(len(samples), longest, *first.shape[1:])
        for row, sample in enumerate(samples):
            output[row, :sample[name].shape[0]] = sample[name]
        result[name] = output
    return result
