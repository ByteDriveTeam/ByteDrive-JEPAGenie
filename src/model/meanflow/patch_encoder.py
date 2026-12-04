"""仅在原始Patch内执行分辨率受限卷积、固定低通下采样和通道处理。

模块: src/model/meanflow/patch_encoder.py
依赖: torch, src.model.meanflow.layers
读取配置: model.encoder_*、patch_size、tubelet_size、dim、norm_eps
对外接口: PatchEncoder, PatchDownsample
说明: 所有填充均在独立Patch内；低通滤波为固定buffer，未移植第三方代码。
"""

import torch
from torch import nn
from torch.nn import functional as F

from .layers import RMSNorm


class PatchDownsample(nn.Module):
    """偶数网格以半格相位下采样；2×2采用对称平均，避免大padding。"""
    def __init__(self, resolution):
        super().__init__()
        self.resolution = resolution
        coefficients = torch.tensor([1., 3., 3., 1.])
        self.register_buffer("filter", (coefficients[:, None] * coefficients[None, :])[None, None] / 64)

    def forward(self, x):
        if self.resolution == 1:
            return x
        if self.resolution == 2:
            return F.avg_pool2d(x, 2)
        # 4点对称滤波，中心在两像素之间；逐级保持Patch几何中心对齐。
        padded = F.pad(x, (1, 2, 1, 2), mode="reflect")
        weight = self.filter.to(x.dtype).expand(x.shape[1], 1, 4, 4)
        return F.conv2d(padded, weight, stride=2, groups=x.shape[1])


class LocalBlock(nn.Module):
    """ConvNeXt风格残差：Patch内DW卷积、RMSNorm和通道MLP。"""
    def __init__(self, dim, kernel, resolution, cfg):
        super().__init__()
        # 1×1/2×2网格不构造被padding主导的空间算子。
        largest = resolution if resolution % 2 else resolution - 1
        self.kernel = min(kernel, max(1, largest))
        self.spatial = nn.Conv2d(dim, dim, self.kernel, groups=dim, bias=False) \
            if self.kernel > 1 else nn.Identity()
        self.norm = RMSNorm(dim, cfg["norm_eps"])
        self.up = nn.Linear(dim, 4 * dim, bias=False)
        self.down = nn.Linear(4 * dim, dim, bias=False)
        self.scale = nn.Parameter(torch.full((dim,), cfg["encoder_layer_scale"]))

    def forward(self, x):
        residual = x
        if self.kernel > 1:
            pad = self.kernel // 2
            x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        x = self.spatial(x).permute(0, 2, 3, 1)
        x = self.down(F.gelu(self.up(self.norm(x)))) * self.scale
        return residual + x.permute(0, 3, 1, 2)


class PatchEncoder(nn.Module):
    """将[N,C,3,P,P]独立编码为[N,D]，不跨原始Patch或时间块。"""
    def __init__(self, channels, cfg):
        super().__init__()
        dims = cfg["encoder_dims"]
        self.stem = nn.Conv3d(channels, dims[0], (cfg["tubelet_size"], 2, 2),
                              (cfg["tubelet_size"], 2, 2), bias=False)
        resolution = cfg["patch_size"] // 2
        self.first_down = PatchDownsample(resolution)
        resolution = max(1, resolution // 2)
        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        self.transitions = nn.ModuleList()
        for index, (dim, depth, kernel) in enumerate(zip(dims, cfg["encoder_depths"], cfg["encoder_kernels"])):
            self.stages.append(nn.Sequential(*[LocalBlock(dim, kernel, resolution, cfg) for _ in range(depth)]))
            if index + 1 < len(dims):
                self.downsamples.append(PatchDownsample(resolution))
                self.transitions.append(nn.Sequential(
                    RMSNorm(dim, cfg["norm_eps"]), nn.Linear(dim, dims[index + 1], bias=False)))
                resolution = max(1, resolution // 2)
        self.output_norm = RMSNorm(dims[-1], cfg["norm_eps"])
        self.output = nn.Linear(dims[-1], cfg["dim"], bias=False)

    def forward(self, tiles):
        x = self.first_down(self.stem(tiles).squeeze(2))
        for index, stage in enumerate(self.stages):
            x = stage(x)
            if index < len(self.downsamples):
                x = self.downsamples[index](x).permute(0, 2, 3, 1)
                x = self.transitions[index](x).permute(0, 3, 1, 2)
        return self.output(self.output_norm(x.mean((-2, -1))))
