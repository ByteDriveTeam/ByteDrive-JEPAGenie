"""索引主项目原始回合并读取同帧的编码与渲染数据。

模块: robotic_vision/archives.py
依赖: PyTorch, ByteDrive-JEPAGenie
读取配置: collector_root, data, training.render_size
对外接口: INPUT_CAMERAS, discover, split_entries, rebind_entries, ArchiveDataset
"""

from collections import defaultdict

from torch.utils.data import Dataset

from .collector import bind_collector
from .config import project_path


INPUT_CAMERAS = ("wrist_left", "wrist_right", "overhead")
REQUIRED_CAMERAS = (*INPUT_CAMERAS, "front_left", "front_right")
ARCHIVE_INDEX = project_path("output/cache/archive-index")


def discover(path, collector_root, *, cache_dir=None, refresh=False):
    """返回合格回合索引和不合格模态统计。"""
    index = bind_collector(collector_root).load("data.world3d.view_index")
    entries, counts = index.scan_view_episodes(path, REQUIRED_CAMERAS, include_extra=True,
                                               strict_cloud_pair=False, cache_dir=cache_dir, refresh=refresh)
    for entry in entries:
        del entry["mtime_ns"]
        pairs = sorted(zip(entry["frames"], entry["frame_cameras"], strict=True))
        frames, cameras = zip(*pairs, strict=True)
        entry["frames"], entry["frame_cameras"] = list(frames), list(cameras)
    return entries, counts


def split_entries(entries, fraction, seed, collector_root, *, frame_stride=1):
    """复用主项目按源回合身份划分数据并可选固定步长抽帧，允许验证划分留空。"""
    world3d = bind_collector(collector_root).load("data.world3d")
    splits = world3d.split_episode_groups(entries, fraction, seed, frame_stride=frame_stride)
    if not splits["train"] or not any(entry["frames"] for entry in splits["train"]):
        raise ValueError("训练划分没有有效归档帧")
    return splits


def _entry_key(entry):
    return tuple(entry["identity"]), entry["size"]


def rebind_entries(saved, available):
    """按文件大小和回合元数据恢复原回合顺序。"""
    # shortcut: 元数据无法识别同大小内容改动，需要逐字节校验时再引入归档摘要。
    candidates = defaultdict(list)
    for entry in available:
        candidates[_entry_key(entry)].append(entry)
    result = []
    used = set()
    for entry in saved:
        fields = ("bounds",)
        if "bundle_id" in entry:
            fields += ("bundle_id",)
        cameras_by_frame = dict(zip(entry["frames"], entry["frame_cameras"], strict=True))
        matches = [candidate for candidate in candidates.get(_entry_key(entry), ())
                   if all(candidate[key] == entry[key] for key in fields)
                   and len(candidate["frames"]) == len(entry["frames"]) == len(cameras_by_frame)
                   and dict(zip(candidate["frames"], candidate["frame_cameras"], strict=True)) == cameras_by_frame]
        if not matches:
            raise ValueError(f"找不到匹配的已保存回合，或文件大小与元数据已变化: {entry['path']}")
        if len(matches) != 1 or matches[0]["path"] in used:
            raise ValueError(f"已保存回合存在重复匹配: {entry['path']}")
        # 旧检查点的采样位置以保存的帧顺序为准。
        result.append({**matches[0], "frames": entry["frames"], "frame_cameras": entry["frame_cameras"]})
        used.add(matches[0]["path"])
    return result


class ArchiveDataset(Dataset):
    """返回同一源帧的 3DWS 渲染监督和原尺寸编码视角。"""

    def __init__(self, entries, collector_root, *, open_files, render_size):
        self.entries = entries
        self.frame_count = sum(len(entry["frames"]) for entry in entries)
        self.collector_root = collector_root
        self.open_files = open_files
        self.render_size = render_size
        self.reader = None

    def __len__(self):
        return self.frame_count

    def __getstate__(self):
        return {**self.__dict__, "reader": None}

    def __getitem__(self, index):
        if self.reader is None:
            collector = bind_collector(self.collector_root)
            reader = collector.load("data.world3d").ViewCloudFrames
            self.reader = reader(self.entries, render_size=self.render_size, open_files=self.open_files)
        return self.reader.read(index, native_rgb_cameras=INPUT_CAMERAS)

    def close(self):
        """关闭当前进程的归档句柄。"""
        if self.reader is not None:
            self.reader.close()
            self.reader = None
