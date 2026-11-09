"""导出按需读取或重建的统一帧解析器。

模块: src/reconstruction/__init__.py
依赖: src.reconstruction.resolver
读取配置: cameras, force, modalities
对外接口: FrameResolver, reconstruct
"""
from .resolver import FrameResolver,reconstruct

__all__ = ['FrameResolver','reconstruct']
