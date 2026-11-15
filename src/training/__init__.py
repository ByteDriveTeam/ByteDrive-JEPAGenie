"""导出训练、验证、采样与检查点加载接口。

模块: src/training/__init__.py
依赖: src.training.engine
读取配置: model, training
对外接口: train, validate_checkpoint, sample_episode, load_model
"""

from .engine import train, validate_checkpoint, sample_episode, load_model

__all__ = ["train", "validate_checkpoint", "sample_episode", "load_model"]
