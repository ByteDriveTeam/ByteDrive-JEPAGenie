"""从标定的三视角 RGB 编码体素特征、预测 Occ 并稀疏生成 3DGS。

模块: robotic_vision/model.py
依赖: torch, transformers, ByteDrive-JEPAGenie
读取配置: model, supervision, collector_root, dino_weights
对外接口: FrozenDino, VolumeModel, VisionModel, group_views, pack_features
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .attention import DINO_FEATURE_STRIDE, CalibratedAttention, FP32LayerNorm, project_centers
from .checks import require_cuda_bf16, validate_inputs
from .collector import bind_collector
from .config.schema import GS_OCTANTS, GS_SEMANTIC_CLASSES, GS_SH_DEGREE


_ENCODER_DECODER = "src.model.world3d.encoder_decoder"
_DINO_PATCH_SIZE = 16


def group_views(images, image_sizes):
    """把同尺寸原图按视角堆叠，供冻结 DINO 批量前向。"""
    groups = {}
    for index, size in enumerate(image_sizes):
        groups.setdefault(size, []).append(index)
    for indices in groups.values():
        yield indices, torch.stack([images[index] for index in indices], dim=1)


def pack_features(groups, count):
    """恢复视角顺序并在特征图右下侧补齐，保留原图坐标原点。"""
    views = [None] * count
    for indices, tokens in groups:
        for index, token in zip(indices, tokens.unbind(1), strict=True):
            views[index] = token
    height = max(view.shape[-2] for view in views)
    width = max(view.shape[-1] for view in views)
    return torch.stack([F.pad(view, (0, width - view.shape[-1], 0, height - view.shape[-2]))
                        for view in views], dim=1)


class FrozenDino(nn.Module):
    """从本地 DINOv3 ViT-S/16+ 提取二维 patch 特征。"""

    def __init__(self, path):
        super().__init__()
        from transformers import DINOv3ViTModel

        self.backbone = DINOv3ViTModel.from_pretrained(path, local_files_only=True).requires_grad_(False)
        config = self.backbone.config
        if (config.patch_size, config.hidden_size, config.num_register_tokens, config.use_gated_mlp) != (
                _DINO_PATCH_SIZE, 384, 4, True):
            raise ValueError("需要本地 DINOv3 ViT-S/16+ 权重")
        self._init_image_stats(next(self.backbone.parameters()).device)
        self.eval()

    def _init_image_stats(self, device):
        mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32)
        std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32)
        self.register_buffer("mean", mean.view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", std.view(1, 3, 1, 1), persistent=False)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self._init_image_stats(self.mean.device)
        return self

    def train(self, mode=True):
        """使冻结 backbone 始终使用评估行为。"""
        return super().train(False)

    @torch.no_grad()
    def forward(self, rgb):
        """交织四组错位的 16 像素 patch，特征中心以 8 像素间隔排列。"""
        batch, views, _, height, width = rgb.shape
        images = (rgb.float().flatten(0, 1) - self.mean) / self.std
        patch_size = _DINO_PATCH_SIZE
        images = F.pad(images, (0, (-width) % patch_size, 0, (-height) % patch_size))
        height, width = images.shape[-2:]
        stride = DINO_FEATURE_STRIDE
        pad = (patch_size - stride) // 2
        images = F.pad(images, (pad, pad, pad, pad))
        weight_dtype = next(self.backbone.parameters()).dtype
        phases = []
        for dy in (0, stride):
            for dx in (0, stride):
                crop = images[..., dy:dy + height, dx:dx + width].contiguous().to(weight_dtype)
                phases.append(self.backbone(pixel_values=crop).last_hidden_state[:, 5:])
        patch_h, patch_w = height // patch_size, width // patch_size
        tokens = torch.stack(phases, dim=1).reshape(batch, views, 2, 2, patch_h, patch_w, 384)
        return tokens.permute(0, 1, 6, 4, 2, 5, 3).reshape(batch, views, 384, patch_h * 2, patch_w * 2)


class VolumeModel(nn.Module):
    """三轮 Level 2 查询、Level 3 bottleneck 以及两级解码器。"""

    def __init__(self, model, supervision, collector_root):
        super().__init__()
        self.collector = bind_collector(collector_root)
        self.compile_encoder = model.get("compile_encoder", False)
        self._compiled_encode = None
        geometry = self.collector.load(_ENCODER_DECODER + ".model")
        DenseBlock = geometry.DenseBlock

        c1, c2, c3 = model["channels"]
        self.sizes = tuple(tuple(side // scale for side in model["level1_size"]) for scale in (1, 2, 4))
        self.values = nn.Conv2d(384, c2, 1)
        self.query = nn.Parameter(torch.empty(math.prod(self.sizes[1]), c2))
        nn.init.normal_(self.query, std=0.02)
        self.attention = nn.ModuleList(
            CalibratedAttention(c2, model["offset_fractions"], backend=model.get("attention_backend", "torch"))
            for _ in range(3)
        )
        self.refine_queries = nn.ModuleList(nn.Sequential(*(DenseBlock(c2, 4, 3) for _ in range(3)))
                                           for _ in range(3))
        self.down = nn.Conv3d(c2, c3, kernel_size=2, stride=2)
        self.level3 = nn.Sequential(*(DenseBlock(c3, 4, 3) for _ in range(6)))
        self.aux_occ = nn.Conv3d(c2, 8, 1)

        self.up = nn.ModuleList((nn.Conv3d(c3, 8 * c2, 1), nn.Conv3d(c2, 8 * c1, 1)))
        for conv in self.up:
            geometry.icnr_init_3d(conv)
        self.refine = nn.ModuleList(nn.Sequential(*(DenseBlock(c, 4, 3) for _ in range(2))) for c in (c2, c1))
        self.decoder_norm = nn.ModuleList(FP32LayerNorm(c) for c in (c2, c1))
        self.occupancy = nn.ModuleList(nn.Conv3d(c, 1, 1) for c in (c3, c2, c1))
        self.splat_count = len(GS_OCTANTS)
        self.sh_count = (GS_SH_DEGREE + 1) ** 2
        self.splat_channels = geometry.gaussian_channels(GS_SH_DEGREE, GS_SEMANTIC_CLASSES)
        self.splats = nn.Sequential(nn.Linear(c1, c1), nn.GELU(),
                                    nn.Linear(c1, self.splat_count * self.splat_channels))
        with torch.no_grad():
            bias = self.splats[-1].bias.reshape(self.splat_count, self.splat_channels)
            weight = self.splats[-1].weight.reshape(self.splat_count, self.splat_channels, c1)
            bias.zero_()
            bias[:, :3] = bias.new_tensor(GS_OCTANTS) * math.atanh(1 / 6)
            probability = 2 * supervision["opacity_init"] - 1
            bias[:, 12] = math.log(probability / (1 - probability))
            weight[:, :3].zero_()
            weight[:, 12].zero_()
        self._init_centers()

    def _init_centers(self):
        voxel_centers = self.collector.load(_ENCODER_DECODER + ".model").voxel_centers

        reference = self.query.new_empty((), dtype=torch.float32)
        for level, size in enumerate(self.sizes[:2], start=1):
            self.register_buffer(f"centers{level}", (voxel_centers(size, reference) + 1) / 2, persistent=False)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        # 从网格重建可找回 .half() 已截断的位数，转回浮点类型无法找回。
        self._init_centers()
        return self

    def encode(self, tokens, K, view, near_far, bounds, image_sizes, *, active_views=None):
        """返回用于辅助 Occ 的 Level 2 特征和用于解码与控制的 Level 3 特征。"""
        if self.compile_encoder and tokens.is_cuda:
            if self._compiled_encode is None:
                compiler = self.collector.load("src.training.compile")
                if compiler.resolve_compile("auto", tokens.device):
                    self._compiled_encode = compiler.compile_callable(self._encode, dynamic=False)
            if self._compiled_encode is not None:
                return self._compiled_encode(tokens, K, view, near_far, bounds, image_sizes, active_views=active_views)
        return self._encode(tokens, K, view, near_far, bounds, image_sizes, active_views=active_views)

    def _encode(self, tokens, K, view, near_far, bounds, image_sizes, *, active_views):
        normalize_latent = self.collector.load(_ENCODER_DECODER).normalize_latent

        batch, views = tokens.shape[:2]
        if not torch.is_autocast_enabled(tokens.device.type):
            tokens = tokens.to(self.values.weight.dtype)
        values = self.values(tokens.flatten(0, 1)).unflatten(0, (batch, views))
        pixels, in_depth, geometry = project_centers(self.centers2, K, view, near_far, bounds)
        query = self.query.to(values.dtype).unsqueeze(0).expand(batch, -1, -1)
        for attention, refine in zip(self.attention, self.refine_queries, strict=True):
            query = attention(query, values, pixels, in_depth, geometry, image_sizes, active_views)
            level2 = refine(query.transpose(1, 2).unflatten(-1, self.sizes[1]).contiguous())
            query = level2.flatten(2).transpose(1, 2)
        level3 = self.level3(self.down(level2))
        with torch.autocast(level3.device.type, enabled=False):
            level3 = normalize_latent(level3.movedim(1, -1)).movedim(-1, 1)
        return level2, level3

    def _gaussians(self, features, bounds, selected, *, packed=False):
        geometry = self.collector.load(_ENCODER_DECODER + ".model")

        with torch.autocast(features.device.type, enabled=False):
            selected = selected.flatten(1)
            frame, voxel = selected.nonzero(as_tuple=True)
            values = features.flatten(2).transpose(1, 2)[frame, voxel].to(self.splats[0].weight.dtype)
            raw = self.splats(values).float().reshape(len(voxel), self.splat_count, self.splat_channels)
            lower, upper = bounds.float()[frame, :, None, :].unbind(dim=1)
            anchors = self.centers1[voxel, None]
            offset = raw[..., :3].tanh()
            reach = 1.5 / raw.new_tensor(self.sizes[0])
            offset = offset * torch.where(offset < 0, anchors.minimum(reach), (1 - anchors).minimum(reach))
            center = torch.lerp(lower, upper, anchors + offset)
            edge = geometry.shortest_voxel_edge(upper - lower, self.sizes[0])[..., None]
            scale = edge * (0.05 + 0.70 * raw[..., 3:6].sigmoid())
            rotation = geometry.orthonormalize_6d(raw[..., 6:12])
            opacity_logits = raw[..., 12]
            opacity = 0.5 + 0.5 * opacity_logits.sigmoid()
            semantic_start = 13 + self.sh_count * 3
            color = raw[..., 13:semantic_start].unflatten(-1, (self.sh_count, 3))
            semantic = raw[..., semantic_start:].softmax(-1)
            stretch = geometry.voxel_scales(bounds.float(), self.sizes[0])[frame, None]
            fields = (center, scale, rotation, opacity, color, semantic)
            if not hasattr(geometry, "PackedGaussianGrid"):
                if packed:
                    raise RuntimeError("packed_gaussians 需要更新 collector_root 中的主项目")
                counts = [len(voxel)] if len(bounds) == 1 else selected.sum(1).tolist()
                return tuple(geometry.GaussianGrid(*values, rotation_orthonormal=True, opacity_logits=logits,
                                                   world_stretch=metric)
                             for values, logits, metric in zip(
                                 zip(*(value.split(counts) for value in fields), strict=True),
                                 opacity_logits.split(counts), stretch.split(counts), strict=True,
                             ))
            field = geometry.GaussianGrid(*fields, rotation_orthonormal=True, opacity_logits=opacity_logits,
                                          world_stretch=stretch)
            gaussians = geometry.PackedGaussianGrid(field, frame)
            return gaussians if packed else gaussians.split(len(bounds))

    def decode(self, level3, bounds, selected=None, *, use_truth=None, packed_gaussians=False):
        """从 Level 3 特征解码三组 Occ logits 和稀疏 GS。"""
        geometry = self.collector.load(_ENCODER_DECODER + ".model")

        features = [level3.to(self.up[0].weight.dtype)]
        for up, refine, norm in zip(self.up, self.refine, self.decoder_norm, strict=True):
            volume = refine(F.gelu(geometry.pixel_shuffle_3d(up(features[-1]), up.out_channels // 8)))
            features.append(norm(volume.movedim(1, -1)).movedim(-1, 1))
        logits = tuple(head(volume).squeeze(1) for head, volume in zip(self.occupancy, features, strict=True))
        active = logits[-1].detach() > 0 if selected is None else selected
        if use_truth is not None:
            active = torch.where(use_truth[:, None, None, None], selected, logits[-1].detach() > 0)
        return geometry.DecoderOutput(logits, self._gaussians(features[-1], bounds, active, packed=packed_gaussians))

    def forward(self, tokens, K, view, near_far, bounds, image_sizes, selected=None, *, active_views=None, use_truth=None,
                packed_gaussians=False):
        """执行完整体积编码、Occ 和 GS 解码。"""
        geometry = self.collector.load(_ENCODER_DECODER + ".model")

        level2, level3 = self.encode(tokens, K, view, near_far, bounds, image_sizes, active_views=active_views)
        options = {} if use_truth is None else {"use_truth": use_truth}
        if packed_gaussians:
            options["packed_gaussians"] = True
        decoded = self.decode(level3, bounds, selected, **options)
        aux = geometry.pixel_shuffle_3d(self.aux_occ(level2), 1).squeeze(1)
        return geometry.DecoderOutput((*decoded.occupancy, aux), decoded.gaussians)


class VisionModel(nn.Module):
    """组合冻结图像 backbone 和可训练体素模型。"""

    def __init__(self, settings, *, device=None):
        super().__init__()
        self.volume = VolumeModel(settings["model"], settings["supervision"], settings["collector_root"])
        self.dino = FrozenDino(settings["dino_weights"])
        if device is not None:
            device = torch.device(device)
            if device.type == "cuda" and settings["model"].get("dino_weight_dtype") == "bf16":
                require_cuda_bf16(device)
                self.dino.backbone.to(dtype=torch.bfloat16)
            self.to(device)

    def encode(self, rgb, K, world_to_camera, near_far, bounds):
        """返回控制模型的 Level 3 特征，RGB 范围为 [0,1]。"""
        tokens, sizes = self._features(rgb, K, world_to_camera, near_far, bounds)
        return self.volume.encode(tokens, K, world_to_camera, near_far, bounds, sizes)[1]

    def forward(self, rgb, K, world_to_camera, near_far, bounds):
        """返回全部 Occ 及基于预测 Occupancy 的稀疏 GS。"""
        tokens, sizes = self._features(rgb, K, world_to_camera, near_far, bounds)
        return self.volume(tokens, K, world_to_camera, near_far, bounds, sizes)

    def _features(self, rgb, K, world_to_camera, near_far, bounds):
        validate_inputs(rgb, K, world_to_camera, near_far, bounds)
        sizes = tuple(image.shape[-2:] for image in rgb)
        return pack_features(((indices, self.dino(images)) for indices, images in group_views(rgb, sizes)),
                             len(rgb)), sizes
