"""固定桌面投影、连续量标准化和训练模态预处理，不创建仿真/渲染资源。

模块: data/meanflow/learning_preprocessing.py
依赖: numpy, 标准库
读取配置: model（由调用方传入），回合内记录标定和桌面几何
对外接口: TableProjection, ChannelMoments, FramePreprocessor, preprocessing_contract
"""

import hashlib
import json
import numpy as np


def preprocessing_contract(cfg):
    """仅记录影响输入语义和统计量的配置，允许改变骨干深度/宽度。"""
    return {name: cfg[name] for name in (
        "camera", "image_size", "force_size", "force_faces", "patch_size", "tubelet_size",
        "action_vocabulary", "semantic_classes", "instances")}


class ChannelMoments:
    """float64 Chan合并统计；零方差通道显式使用安全尺度1。"""
    def __init__(self, channels):
        self.count = 0
        self.mean = np.zeros(channels, np.float64)
        self.m2 = np.zeros(channels, np.float64)

    def update(self, values, valid=None):
        values = np.asarray(values).reshape(-1, self.mean.size)
        if valid is not None:
            values = values[np.asarray(valid).reshape(-1)]
        if not len(values):
            return
        if not np.isfinite(values).all():
            raise ValueError("有效连续输入包含非有限值")
        values = values.astype(np.float64)
        count = len(values)
        mean = values.mean(0)
        m2 = ((values - mean) ** 2).sum(0)
        delta = mean - self.mean
        total = self.count + count
        self.m2 += m2 + delta ** 2 * self.count * count / total
        self.mean += delta * count / total
        self.count = total

    def result(self):
        if not self.count:
            raise ValueError("标准化通道没有有效训练样本")
        std = np.sqrt(self.m2 / self.count)
        constant = std == 0
        return {"count": self.count, "mean": self.mean.tolist(), "std": std.tolist(),
                "scale": np.where(constant, 1.0, std).tolist(), "constant": constant.tolist()}


class TableProjection:
    """将N/源格的力双线性散射为N/目标像素；固定索引和权重可跨整个数据集复用。"""
    @staticmethod
    def describe(reader, cfg):
        camera = cfg["camera"]
        metadata = reader.metadata(reader.indices[0])
        recorded = json.loads(reader.file.attrs["config"])
        surface = next(s for s in reader.description["surfaces"] if s["modality"] == "table_force")
        if surface["geom"] != "table_top" or recorded["scene"].get("provider", "builtin") != "builtin":
            raise ValueError("桌面投影当前支持内置固定table_top，外部场景须显式提供其世界几何")
        return {"camera": metadata["calibration"][camera], "surface": surface,
                "table_thickness": recorded["scene"]["table_thickness"],
                "image_size": cfg["image_size"]}

    def __init__(self, specification):
        self.specification = specification
        surface = specification["surface"]
        self.source_shape = tuple(surface["resolution"])
        self.shape = tuple(specification["image_size"])
        h, w = self.source_shape
        u = ((np.arange(w) + .5) / w - .5) * surface["size"][0]
        v = (.5 - (np.arange(h) + .5) / h) * surface["size"][1]
        uu, vv = np.meshgrid(u, v)
        # 内置table_top几何中心在-thickness/2，传感面center在几何局部坐标。
        center = np.asarray(surface["center"], float) + [0, 0, -specification["table_thickness"] / 2]
        world = (center + uu[..., None] * surface["u"] + vv[..., None] * surface["v"]).reshape(-1, 3)
        calibration = specification["camera"]
        camera = (world - calibration["camera_to_world_t"]) @ np.asarray(calibration["camera_to_world_R"])
        camera *= [1, -1, -1]  # OpenGL -> OpenCV
        K = np.asarray(calibration["K"])
        x = camera[:, 0] / camera[:, 2] * K[0, 0] + K[0, 2]
        y = camera[:, 1] / camera[:, 2] * K[1, 1] + K[1, 2]
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        sources, targets, weights = [], [], []
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            xx, yy = x0 + dx, y0 + dy
            weight = (1 - np.abs(x - xx)) * (1 - np.abs(y - yy))
            good = ((camera[:, 2] > 0) & (xx >= 0) & (xx < self.shape[1])
                    & (yy >= 0) & (yy < self.shape[0]) & (weight > 0))
            sources.append(np.flatnonzero(good))
            targets.append((yy[good] * self.shape[1] + xx[good]))
            weights.append(weight[good])
        self.source = np.concatenate(sources)
        self.target = np.concatenate(targets)
        self.weight = np.concatenate(weights).astype(np.float32)
        self.valid = np.bincount(self.target, weights=self.weight,
                                 minlength=np.prod(self.shape)).reshape(self.shape) > 0

    def check(self, reader, cfg):
        if self.specification != self.describe(reader, cfg):
            raise ValueError("数据集相机/桌面标定与预计算投影不同，请分开统计和训练")

    def apply(self, force):
        if force.shape != (*self.source_shape, 3):
            raise ValueError("桌面力图尺寸与投影表不一致")
        values = force.reshape(-1, 3)[self.source] * self.weight[:, None]
        return np.stack([np.bincount(self.target, weights=values[:, channel],
                                    minlength=np.prod(self.shape)) for channel in range(3)], -1
                        ).reshape(*self.shape, 3).astype(np.float32)

    @property
    def signature(self):
        return hashlib.sha256(json.dumps(self.specification, sort_keys=True).encode()).hexdigest()

    def save(self, path):
        np.savez_compressed(path, specification=json.dumps(self.specification),
                            source=self.source, target=self.target, weight=self.weight, valid=self.valid)

    @classmethod
    def load(cls, path):
        result = cls.__new__(cls)
        with np.load(path, allow_pickle=False) as data:
            result.specification = json.loads(str(data["specification"]))
            result.source, result.target = data["source"], data["target"]
            result.weight, result.valid = data["weight"], data["valid"]
        result.source_shape = tuple(result.specification["surface"]["resolution"])
        result.shape = tuple(result.specification["image_size"])
        return result


class FramePreprocessor:
    """统计与训练共用相同的固定空间处理，不读取未来目标或控制器事件。"""
    def __init__(self, cfg, projection, statistics=None):
        self.cfg, self.projection, self.statistics = cfg, projection, statistics

    def raw(self, reader, index):
        c = self.cfg
        metadata = reader.metadata(index)
        if metadata["calibration"][c["camera"]] != self.projection.specification["camera"]:
            raise ValueError("回合内相机标定发生变化，禁止复用固定投影")
        get = lambda name: reader.array(index, c["camera"] + "/" + name)
        rgb = get("rgb").astype(np.float32) / 255.0
        depth = get("depth")[..., None]
        depth_valid = get("depth_valid") & np.isfinite(depth[..., 0])
        flow = get("flow")
        flow_valid = get("flow_valid") & np.isfinite(flow).all(-1)
        flow_visible = get("flow_visible") & flow_valid
        table = self.projection.apply(reader.array(index, "force/table"))
        cube = np.stack([reader.array(index, "force/" + name) for name in c["force_faces"]])
        if rgb.shape[:2] != tuple(c["image_size"]) or cube.shape[1:3] != tuple(c["force_size"]):
            raise ValueError("训练尺寸与记录不符；不会隐式resize或改变力图单位")
        continuous = {"rgb": rgb, "depth": depth, "flow": flow,
                      "table_force": table, "cube_force": cube}
        masks = {"depth": depth_valid, "flow": flow_valid, "table_force": self.projection.valid}
        for name, values in continuous.items():
            valid = masks.get(name)
            if not np.isfinite(values if valid is None else values[valid]).all():
                raise ValueError(f"{name}: 有效输入存在NaN/Inf")
        return continuous, masks, get("seg_class"), get("seg_instance"), flow_visible, metadata

    def frame(self, reader, index):
        values, masks, semantic, instance, flow_visible, metadata = self.raw(reader, index)
        normalized = {}
        for name, value in values.items():
            stats = self.statistics[name]
            result = (value - np.asarray(stats["mean"], np.float32)) / np.asarray(stats["scale"], np.float32)
            if name in masks:
                result = np.where(masks[name][..., None], result, 0)
            normalized[name] = result.astype(np.float32)
        image = np.concatenate((normalized["rgb"], normalized["depth"], masks["depth"][..., None],
                                normalized["flow"], masks["flow"][..., None], flow_visible[..., None]), -1)
        table = np.concatenate((normalized["table_force"], self.projection.valid[..., None]), -1)
        return {"image": image.transpose(2, 0, 1), "table": table.transpose(2, 0, 1),
                "cube": normalized["cube_force"].transpose(0, 3, 1, 2),
                "semantic": semantic.astype(np.int64), "instance": instance.astype(np.int64),
                "action": metadata["action"]}
