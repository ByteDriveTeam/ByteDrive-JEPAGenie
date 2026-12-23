"""导出 3DWS 预测器的缓存准备、训练、续训和推理加载接口。

模块: src/training/world3d/world_model/__init__.py
依赖: .engine
读取配置: —
对外接口: load_model, prepare, train
"""

from .engine import load_model, prepare, train

__all__ = ["load_model", "prepare", "train"]
