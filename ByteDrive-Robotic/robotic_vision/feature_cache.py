"""按输入及权重内容复用冻结 DINO 的原精度特征。

模块: robotic_vision/feature_cache.py
依赖: torch, safetensors
读取配置: training.dino_cache_dir
对外接口: DinoCache, dino_feature_dtype
"""

from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from safetensors.torch import load_file, save_file
import torch


def dino_feature_dtype(precision):
    """返回体素输入及缓存共用的 DINO 特征 dtype。"""
    return torch.bfloat16 if precision == "bf16" else torch.float32


class DinoCache:
    """逐帧原子发布特征，并对同一微批的缺失帧一次运行 DINO。"""

    def __init__(self, directory, fingerprint):
        self.directory = Path(directory)
        self.encoder = json.dumps({
            "format": 2,
            "weights": fingerprint,
            "torch": torch.__version__,
            "transformers": version("transformers"),
        }, sort_keys=True).encode()

    def _paths(self, raw_images, precision, device):
        # An image tensor reports an explicit CUDA index, unlike the default training device.
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        prefix = self.encoder + repr((tuple(raw_images.shape[1:]), str(raw_images.dtype), precision, str(device))).encode()
        for frame in raw_images:
            digest = sha256(prefix)
            digest.update(memoryview(frame.contiguous().numpy()))
            key = digest.hexdigest()
            yield self.directory / key[:2] / f"{key}.safetensors"

    def _write(self, path, feature):
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            save_file({"patches": feature.contiguous()}, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def encode(self, model, raw_images, images, precision):
        """读取命中特征，并将缺失帧作为一个批次编码。"""
        return self.encode_missing(
            model, raw_images, images.device, precision,
            lambda missing: images if len(missing) == len(images) else images[missing],
        )

    def encode_missing(self, model, raw_images, device, precision, prepare):
        """仅在特征缺失时调用 prepare 生成所需的 RGB 输入。"""
        paths = list(self._paths(raw_images, precision, device))
        features, missing = [], []
        for index, path in enumerate(paths):
            if path.is_file():
                features.append(load_file(path)["patches"])
            else:
                features.append(None)
                missing.append(index)

        generated = None
        if missing:
            # Match the contiguous layout of loaded features so the volume model uses the same kernels.
            generated = model(prepare(missing)).to(dino_feature_dtype(precision)).contiguous()
            for index, feature in zip(missing, generated.detach().cpu(), strict=True):
                self._write(paths[index], feature)
        if len(missing) == len(paths):
            return generated
        hits = torch.stack([feature for feature in features if feature is not None])
        if device.type == "cuda":
            hits = hits.pin_memory()
        hits = hits.to(device, non_blocking=True)
        if not missing:
            return hits
        tokens = list(hits.unbind(0))
        for index, feature in zip(missing, generated.unbind(0), strict=True):
            tokens.insert(index, feature)
        return torch.stack(tokens)
