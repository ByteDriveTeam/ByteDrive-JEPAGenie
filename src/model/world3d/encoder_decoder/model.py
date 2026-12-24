"""用共享的稀疏规则表打包编码彩色点云，并解码多视角 3D Gaussian（SH 颜色与语义）。

模块: src/model/world3d/encoder_decoder/model.py
依赖: torch, .sparse, .checks, .renderer, .sparse_cuda（可选 Triton CUDA 训练后端）
读取配置: world3d_encoder_decoder
对外接口: PointCloudAutoencoder, GaussianGrid, PackedGaussianGrid, DecoderOutput, RMSNorm, FuseBlock, DenseBlock, gaussian_channels, normalize_xyz, normalize_latent, unit_vectors, orthonormalize_6d, rotation_matrix, icnr_init_3d
"""

from dataclasses import dataclass
import math
from itertools import product
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from .checks import (supports_triton_cuda, validate_bounds, validate_cloud, validate_decode_bounds, validate_latent,
                     validate_occupancy_selection)
from .sparse import (LOCAL_GEOM_DIM, RMSNorm, SerializedPointBlock, SparseBlock, SparseDownsample, flat_index,
                     grid_coordinates, local_geometry_features, max_by_index, mean_by_index, serialize_points,
                     voxel_coordinates)


def gaussian_channels(sh_degree, semantic_classes):
    """返回单个 3D Gaussian 的原始预测通道数：位置(3)+尺度(3)+6D旋转(6)+不透明度(1)+SH+语义。"""
    return 13 + 3 * (sh_degree + 1) ** 2 + semantic_classes


def normalize_xyz(xyz, bounds):
    """用回合工作区逐轴将米制世界坐标映射到 [-1,1]。"""
    return ((xyz - bounds[0]) * 2 / (bounds[1] - bounds[0]) - 1).clamp(-1, 1)


def normalize_latent(values):
    """沿末轴以 FP32 执行无仿射 RMSNorm。"""
    return F.rms_norm(values.float(), (values.shape[-1],), eps=1e-5)


def unit_vectors(values):
    """沿末轴归一化，近零向量采用第一根单位基向量。"""
    norm = torch.linalg.vector_norm(values, dim=-1, keepdim=True)
    basis = torch.zeros_like(values)
    basis[..., 0] = 1
    return torch.where(norm > 1e-8, values / norm.clamp_min(1e-8), basis)


def _orthonormal_pair(vectors):
    """将两个 3D 向量 [...,6] 经 Gram-Schmidt 正交化为单位正交基 (b1, b2)。"""
    a1, a2 = vectors.split(3, dim=-1)
    b1 = unit_vectors(a1)
    u2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    norm2 = torch.linalg.vector_norm(u2, dim=-1, keepdim=True)
    # 退化共线时选与 b1 不平行的坐标轴投影，保证正交且零输入映射到单位阵。
    ref = torch.zeros_like(b1)
    use_y = b1[..., 1].abs() < 0.9
    ref[..., 1] = use_y.to(b1.dtype)
    ref[..., 2] = (~use_y).to(b1.dtype)
    fallback = ref - (b1 * ref).sum(dim=-1, keepdim=True) * b1
    fallback = fallback / torch.linalg.vector_norm(fallback, dim=-1, keepdim=True)
    threshold = 1e-6 * torch.linalg.vector_norm(a2, dim=-1, keepdim=True).clamp_min(1.0)
    b2 = torch.where(norm2 > threshold, u2 / norm2.clamp_min(1e-8), fallback)
    # 二次重正交化消除近共线输入在 FP32 减法下的精度损失。
    b2 = b2 - (b1 * b2).sum(dim=-1, keepdim=True) * b1
    b2 = b2 / torch.linalg.vector_norm(b2, dim=-1, keepdim=True).clamp_min(1e-8)
    return b1, b2


def orthonormalize_6d(vectors):
    """将原始 6D 向量 [...,6] 正交化为旋转矩阵前两列展开 [b1, b2]。"""
    return torch.cat(_orthonormal_pair(vectors), dim=-1)


def rotation_matrix(rotation, *, orthonormal=False):
    """将 6D 朝向 [...,6] 转为局部轴为列的旋转矩阵 [...,3,3]。"""
    b1, b2 = rotation.split(3, dim=-1) if orthonormal else _orthonormal_pair(rotation)
    return torch.stack((b1, b2, torch.cross(b1, b2, dim=-1)), dim=-1)


def icnr_init_3d(conv, scale=2):
    """按 3D 像素洗牌的子体素通道布局执行 ICNR 初始化，消除初始棋盘伪影。"""
    factor = scale ** 3
    out_channels, in_channels, *kernel_size = conv.weight.shape
    if out_channels % factor:
        raise ValueError(f"3D ICNR 需要输出通道数为 {factor} 的整数倍，实际为 {out_channels}")
    subkernel = conv.weight.new_empty(out_channels // factor, in_channels, *kernel_size)
    nn.init.kaiming_normal_(subkernel, mode="fan_in", nonlinearity="relu")
    with torch.no_grad():
        conv.weight.copy_(subkernel.repeat_interleave(factor, dim=0))
        if conv.bias is not None:
            nn.init.zeros_(conv.bias)


def voxel_centers(size, reference):
    """按展平体素索引顺序生成归一化中心。"""
    coord_dtype = torch.promote_types(torch.float32, reference.dtype)
    coordinates = grid_coordinates(torch.arange(math.prod(size), device=reference.device), size)
    return (coordinates.to(coord_dtype) + 0.5) * (2 / reference.new_tensor(size, dtype=coord_dtype)) - 1


def shortest_voxel_edge(span, size):
    """用最短米制体素边长作为任意旋转方向共用的尺度基准。"""
    return (span / span.new_tensor(size)).amin(dim=-1)


def voxel_scales(bounds, size):
    """返回各轴米制体素边长相对最短体素边长的比例 [...,3]。"""
    dtype = torch.promote_types(torch.float32, bounds.dtype)
    bounds = bounds.to(dtype=dtype)
    edges = (bounds[..., 1, :] - bounds[..., 0, :]) / bounds.new_tensor(size)
    return edges / edges.amin(dim=-1, keepdim=True)


def pixel_shuffle_3d(values, channels):
    batch, _, x, y, z = values.shape
    return (values.reshape(batch, channels, 2, 2, 2, x, y, z)
            .permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(batch, channels, x*2, y*2, z*2))


def _record(device, start, name, profile):
    if profile is not None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        profile[name] = profile.get(name, 0.0) + perf_counter() - start


@dataclass
class GaussianGrid:
    """单帧字段按 [选中体素数,K,...] 排列，中心与缩放前的标准差以米计。

    world_stretch 按世界 XYZ 缩放旋转后的高斯，可在每个体素内广播到全部槽位。
    """

    center: torch.Tensor
    scale: torch.Tensor
    rotation: torch.Tensor
    opacity: torch.Tensor
    color: torch.Tensor
    semantic: torch.Tensor
    rotation_orthonormal: bool = False
    opacity_logits: torch.Tensor | None = None
    world_stretch: torch.Tensor | None = None


@dataclass
class PackedGaussianGrid:
    """批量 3DGS 及驻留在同一设备的有序逐体素帧索引。"""

    field: GaussianGrid
    frame_indices: torch.Tensor

    def split(self, frame_count):
        """为单帧渲染或外部调用恢复逐帧张量。"""
        if frame_count == 1:
            return (self.field,)
        frames = self.frame_indices
        counts = torch.searchsorted(frames, torch.arange(frame_count + 1, device=frames.device)).diff().tolist()
        field = self.field
        values = (field.center, field.scale, field.rotation, field.opacity, field.color, field.semantic)
        logits = (None,) * frame_count if field.opacity_logits is None else field.opacity_logits.split(counts)
        stretch = (None,) * frame_count if field.world_stretch is None else field.world_stretch.split(counts)
        return tuple(GaussianGrid(*items, rotation_orthonormal=field.rotation_orthonormal,
                                  opacity_logits=opacity, world_stretch=world_stretch)
                     for items, opacity, world_stretch in zip(
                         zip(*(value.split(counts) for value in values), strict=True), logits, stretch, strict=True,
                     ))


@dataclass
class DecoderOutput:
    """占用 logits 从最粗到最细排列，形状为 [B,X,Y,Z]。"""

    occupancy: tuple
    gaussians: tuple[GaussianGrid, ...] | PackedGaussianGrid


class FuseBlock(nn.Module):
    """在最粗网格上以 Pre-Norm 残差 3×3×3 卷积融合体素特征。"""

    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.conv = nn.Conv3d(channels, channels, 3, padding=1)

    def forward(self, features):
        normalized = self.norm(features.movedim(1, -1)).movedim(-1, 1)
        return features + self.conv(F.gelu(normalized))


class DenseBlock(nn.Module):
    """在完整网格上依次执行深度卷积和逐体素通道混合。"""

    def __init__(self, channels, expansion, kernel_size, *, depthwise_backend="torch"):
        super().__init__()
        self.depthwise_backend = depthwise_backend
        self.depthwise = nn.Conv3d(channels, channels, kernel_size, padding=kernel_size // 2,
                                   groups=channels)
        self.mix = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, channels * expansion),
                                 nn.GELU(), nn.Linear(channels * expansion, channels))

    def forward(self, features):
        if (self.depthwise_backend == "triton" and self.training and torch.is_grad_enabled()
                and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
                and supports_triton_cuda(features.device)):
            from .sparse_cuda import dense_depthwise

            spatial = dense_depthwise(features, self.depthwise)
        else:
            spatial = self.depthwise(features)
        return features + self.mix(spatial.movedim(1, -1)).movedim(-1, 1)


class PointCloudAutoencoder(nn.Module):
    """仅用 RGB 点云学习逐体素 RMS 归一化的稠密 latent。"""

    # 离线缓存按推理编码实现区分分片。
    encoding_revision = 6

    def __init__(self, settings, *, anisotropic_voxel_scale=True):
        super().__init__()
        self.anisotropic_voxel_scale = anisotropic_voxel_scale
        self.settings = settings
        self.sizes = [tuple(v // 2**i for v in settings["grid_size"]) for i in range(4)]
        self.register_buffer("frequencies", torch.pi * 2**torch.arange(settings["position_bands"]),
                             persistent=False)
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]), persistent=False)
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]), persistent=False)
        self._init_voxel_centers()
        position_dim = settings["position_bands"] * 6
        self.point_input = nn.Linear(9 + position_dim + LOCAL_GEOM_DIM, 16)
        qk_backend = settings.get("point_qk_backend", "torch")
        self.point_blocks = nn.ModuleList(
            SerializedPointBlock(channels, heads, qk_backend=qk_backend)
            for channels, heads in ((16, 2), (16, 2), (32, 4), (32, 4))
        )
        self.point_expand = nn.Linear(16, 32)
        self.pool_mean_norm = RMSNorm(32)
        self.pool_max_norm = RMSNorm(32)
        self.pool_proj = nn.Linear(64, 32)
        encoder_channels = (32, 64, 96, 128)
        sparse_backend = settings.get("sparse_depthwise_backend", "torch")
        self.sparse = nn.ModuleList(
            nn.ModuleList(SparseBlock(channels, expansion, kernel, backend=sparse_backend) for _ in range(depth))
            for channels, expansion, kernel, depth in zip(encoder_channels, (2, 2, 4, 4), (7, 7, 3, 3), (1, 1, 4, 1))
        )
        self.down = nn.ModuleList(SparseDownsample(a, b) for a, b in zip(encoder_channels, encoder_channels[1:]))
        coarsest = encoder_channels[-1]
        self.empty_feature = nn.Parameter(torch.zeros(coarsest))
        self.fill = nn.Sequential(nn.Linear(coarsest + position_dim, coarsest), nn.GELU(),
                                  nn.Linear(coarsest, coarsest))
        self.fuse = nn.ModuleList(FuseBlock(coarsest) for _ in range(3))
        latent_channels = settings["latent_channels"]
        self.latent = nn.Conv3d(coarsest, latent_channels, 1)
        channels = (256, 256, 128, 128)
        self.decoder_input = nn.Conv3d(latent_channels, channels[0], 1)
        self.up = nn.ModuleList(nn.Conv3d(a, 8 * b, 1) for a, b in zip(channels, channels[1:]))
        for conv in self.up:
            icnr_init_3d(conv)
        dense_backend = settings.get("dense_depthwise_backend", "torch")
        self.refine = nn.ModuleList(
            nn.Sequential(*(DenseBlock(c, expansion, kernel, depthwise_backend=dense_backend)
                            for _ in range(depth)))
            for c, expansion, kernel, depth in zip(channels, (4, 4, 2, 2), (3, 3, 7, 7), (2, 4, 3, 2))
        )
        self.decoder_norm = nn.ModuleList(nn.LayerNorm(c) for c in channels)
        self.occupancy = nn.ModuleList(nn.Conv3d(c, 1, 1) for c in channels)
        self.sh_degree = settings["sh_degree"]
        self.semantic_classes = settings["semantic_classes"]
        self.gaussians_per_voxel = settings["gaussians_per_voxel"]
        self.gaussian_channels = gaussian_channels(self.sh_degree, self.semantic_classes)
        self.splat_hidden = nn.Linear(channels[-1], channels[-1])
        self.splat_head = nn.Linear(channels[-1], self.gaussians_per_voxel * self.gaussian_channels)
        opacity_prob = 2 * settings["opacity_init"] - 1
        opacity_bias = math.log(opacity_prob / (1.0 - opacity_prob))
        with torch.no_grad():
            bias = self.splat_head.bias.view(self.gaussians_per_voxel, self.gaussian_channels)
            weight = self.splat_head.weight.view(self.gaussians_per_voxel, self.gaussian_channels, -1)
            bias.zero_()
            bias[:, 12].fill_(opacity_bias)
            weight[:, 12].zero_()
            if self.gaussians_per_voxel == 8:
                # 在体素的八个八分区初始化，减少冷启动时的投影重叠。
                bias[:, :3] = bias.new_tensor(list(product((-1, 1), repeat=3))) * math.atanh(1 / 6)
                weight[:, :3].zero_()
        self._decode_impl = self._decode_tensors

    def _init_voxel_centers(self):
        for suffix, dtype in (("fp32", torch.float32), ("fp64", torch.float64)):
            reference = self.frequencies.new_empty((), dtype=dtype)
            self.register_buffer(f"encoder_centers_{suffix}", voxel_centers(self.sizes[-1], reference),
                                 persistent=False)
            self.register_buffer(f"decoder_centers_{suffix}", voxel_centers(self.sizes[0], reference),
                                 persistent=False)

    def _apply(self, fn, recurse=True):
        device = self.encoder_centers_fp32.device
        super()._apply(fn, recurse=recurse)
        # 随模型迁移时保留目标设备上的原始坐标精度，包括显式 dtype 转换。
        if (self.encoder_centers_fp32.device != device or self.encoder_centers_fp32.dtype != torch.float32
                or self.encoder_centers_fp64.dtype != torch.float64):
            self._init_voxel_centers()
        return self

    def _position(self, xyz):
        phase = xyz[..., None] * self.frequencies
        return torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(-2)

    def _encode_packed(self, xyz, rgb, bounds, lengths, profile):
        start = perf_counter()
        batch_size = len(lengths)
        size = self.sizes[0]
        coordinates = voxel_coordinates(xyz, size)
        batch = torch.arange(batch_size, device=xyz.device).repeat_interleave(
            coordinates.new_tensor(lengths), output_size=len(xyz))
        keys, inverse = (batch * math.prod(size) + flat_index(coordinates, size)).unique(
            sorted=True, return_inverse=True)
        if len(xyz):
            coord_dtype = torch.promote_types(torch.float32, xyz.dtype)
            voxel_pos = (xyz.to(coord_dtype) + 1) * (xyz.new_tensor(size, dtype=coord_dtype) / 2)
            local = (2 * (voxel_pos - coordinates) - 1).to(xyz.dtype)
            scales = voxel_scales(bounds, size).to(device=xyz.device, dtype=coord_dtype)
            positions = voxel_pos * scales[batch]
            serialized = serialize_points(positions, batch, lengths)
            local_geom = local_geometry_features(serialized).to(xyz.dtype)
            rgb = (rgb.float() / 255 - self.rgb_mean) / self.rgb_std
            features = self.point_input(torch.cat((rgb, xyz, local, self._position(xyz), local_geom), dim=-1))
            for index, block in enumerate(self.point_blocks):
                features = block(features, serialized, index % len(serialized.orders))
                if index == 1:
                    features = self.point_expand(features)
            _record(xyz.device, start, "point_frontend", profile)
            start = perf_counter()
            mean = self.pool_mean_norm(mean_by_index(features, inverse, len(keys)))
            maximum = self.pool_max_norm(max_by_index(features, inverse, len(keys)))
            features = self.pool_proj(torch.cat((mean, maximum), dim=-1))
            for level, blocks in enumerate(self.sparse):
                if level:
                    features, keys = self.down[level - 1](features, keys, self.sizes[level - 1])
                rulebook = blocks[0].build_rulebook(keys, self.sizes[level], batch_size)
                for block in blocks:
                    features = block(features, rulebook=rulebook)
            _record(xyz.device, start, "sparse_backbone", profile)
        else:
            features = xyz.new_empty((0, self.latent.in_channels))
        size = self.sizes[-1]
        count = math.prod(size)
        centers = self.encoder_centers_fp64 if xyz.dtype == torch.float64 else self.encoder_centers_fp32
        positions = self._position(centers)
        fill = self.fill(torch.cat((self.empty_feature.expand(count, -1), positions), dim=-1))
        dense = fill.to(features.dtype).repeat(batch_size, 1).index_copy_(0, keys, features)
        return dense.view(batch_size, *size, features.shape[1]).movedim(-1, 1)

    def encode_normalized(self, xyz, rgb, bounds, profile=None):
        """训练入口接收已归一化的变长点云视图及对应工作区 [B,2,3]。"""
        clouds = tuple(zip(xyz, rgb, strict=True))
        validate_bounds(bounds, len(clouds), "Encoder 工作区")
        points, colors = zip(*clouds)
        dense = self._encode_packed(torch.cat(points), torch.cat(colors), bounds,
                                    [len(cloud) for cloud in points], profile)
        for block in self.fuse:
            dense = block(dense)
        values = self.latent(dense)
        return normalize_latent(values.movedim(1, -1)).movedim(-1, 1)

    def encode(self, xyz, rgb, bounds):
        """接受三个等长批序列，输出 [B,latent_channels,X/8,Y/8,Z/8]。"""
        normalized, boxes = [], []
        for points, colors, box in zip(xyz, rgb, bounds, strict=True):
            validate_cloud(points, colors, box)
            box = box.float()
            normalized.append(normalize_xyz(points.float(), box))
            boxes.append(box)
        return self.encode_normalized(normalized, rgb, torch.stack(boxes))

    def compile_decode(self, *, dynamic=True):
        """编译动态批量解码内核，不修改模块权重键名或外部接口。"""
        from src.training.compile import compile_callable

        self._decode_impl = compile_callable(self._decode_tensors, dynamic=dynamic)

    def _decode_tensors(self, latent):
        features = F.gelu(self.decoder_input(latent))
        occupancy = []
        for level, (refine, norm, head) in enumerate(zip(self.refine, self.decoder_norm, self.occupancy)):
            if level:
                features = F.gelu(pixel_shuffle_3d(self.up[level - 1](features), head.in_channels))
            features = refine(features)
            features = norm(features.movedim(1, -1)).movedim(-1, 1)
            occupancy.append(head(features)[:, 0].to(head.weight.dtype))
        return tuple(occupancy), features

    def _decode_gaussians(self, features, bounds, selected, *, packed=False):
        size = self.sizes[0]
        voxel_count = math.prod(size)
        keys = selected.flatten().nonzero(as_tuple=True)[0]
        batch_ids, voxel_ids = keys // voxel_count, keys % voxel_count
        with torch.autocast(features.device.type, enabled=False):
            features = features.flatten(2).transpose(1, 2)[batch_ids, voxel_ids]
            features = features.to(self.splat_head.weight.dtype)
            hidden = F.gelu(self.splat_hidden(features))
            raw = self.splat_head(hidden).unflatten(-1, (self.gaussians_per_voxel, self.gaussian_channels))
        dtype = torch.promote_types(torch.float32, torch.promote_types(raw.dtype, bounds.dtype))
        bounds = bounds.to(device=raw.device, dtype=dtype)
        geometry = raw[..., :12].to(dtype)
        centers = self.decoder_centers_fp64 if dtype == torch.float64 else self.decoder_centers_fp32
        anchor = centers[voxel_ids, None]
        offset = geometry[..., :3].tanh()
        # 避免饱和的 tanh 因体素边界取整落入两格之外。
        radius = 3 / anchor.new_tensor(size) - 4 * torch.finfo(anchor.dtype).eps
        # 边界两侧分别取可达距离，零偏移仍位于预测体素中心。
        left = (anchor + 1).minimum(radius)
        right = (1 - anchor).minimum(radius)
        fractions = (anchor + offset * torch.where(offset < 0, left, right) + 1) * 0.5
        lower, upper = bounds.unbind(dim=1)
        center = torch.lerp(lower[batch_ids, None], upper[batch_ids, None], fractions)
        edge = shortest_voxel_edge(upper - lower, size)[batch_ids, None, None]
        scale = 0.05 * edge + 0.70 * edge * geometry[..., 3:6].sigmoid()
        rotation = orthonormalize_6d(geometry[..., 6:12])
        opacity_logits = raw[..., 12].float()
        opacity = 0.5 + 0.5 * opacity_logits.sigmoid()
        sh_count = (self.sh_degree + 1) ** 2
        sh_dim = 3 * sh_count
        color = raw[..., 13:13 + sh_dim].to(dtype).unflatten(-1, (sh_count, 3))
        semantic = F.softmax(raw[..., 13 + sh_dim:].to(dtype), dim=-1)
        stretch = voxel_scales(bounds, size)[batch_ids, None] if self.anisotropic_voxel_scale else None
        field = GaussianGrid(center, scale, rotation, opacity, color, semantic, rotation_orthonormal=True,
                             opacity_logits=opacity_logits, world_stretch=stretch)
        gaussians = PackedGaussianGrid(field, batch_ids)
        return gaussians if packed else gaussians.split(len(bounds))

    def decode(self, latent, bounds, *, gt_occupancy=None, use_predicted=None, packed_gaussians=False):
        """解码四级占用及变长 3DGS 字段，训练时可按帧选择提供的真值网格。"""
        validate_latent(latent, self.decoder_input.in_channels, self.sizes[-1])
        validate_decode_bounds(bounds, latent.shape[0])
        validate_occupancy_selection(latent, self.sizes[0], gt_occupancy, use_predicted)
        occupancy, features = self._decode_impl(latent)
        selected = occupancy[-1].detach() > 0
        if gt_occupancy is not None:
            selected = (gt_occupancy if use_predicted is None else
                        torch.where(use_predicted[:, None, None, None], selected, gt_occupancy))
        return DecoderOutput(occupancy, self._decode_gaussians(features, bounds, selected, packed=packed_gaussians))

    def render(self, decoded, viewmats, Ks, width, height, *, item=0, near_plane=None, far_plane=None, backend="auto"):
        """把选中帧的全部 GS 提交相机投影，渲染 RGB、期望深度与语义概率。"""
        from .renderer import render_gaussians

        fields = decoded.gaussians
        if isinstance(fields, PackedGaussianGrid):
            fields = fields.split(decoded.occupancy[-1].shape[0])
        gs = fields[item]
        near = self.settings["depth_near_m"] if near_plane is None else near_plane
        far = self.settings["depth_far_m"] if far_plane is None else far_plane
        return render_gaussians(
            gs.center, gs.scale, gs.rotation, gs.opacity,
            gs.color, gs.semantic, viewmats, Ks, width, height,
            sh_degree=self.sh_degree, near_plane=near, far_plane=far, backend=backend,
            rotation_orthonormal=gs.rotation_orthonormal, all_active=True, world_stretch=gs.world_stretch,
            feature_backend=self.settings.get("gaussian_feature_backend", "torch"),
        )
