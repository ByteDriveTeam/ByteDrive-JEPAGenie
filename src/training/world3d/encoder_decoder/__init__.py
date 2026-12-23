"""导出点云自编码器训练、续训和模型加载接口。

模块: src/training/world3d/encoder_decoder/__init__.py
依赖: .engine
读取配置: —
对外接口: load_model, select_device, train
"""

from .engine import load_model, select_device, train

__all__ = ["load_model", "select_device", "train"]
