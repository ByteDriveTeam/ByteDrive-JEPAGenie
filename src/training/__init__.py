"""导出训练、验证、采样与检查点加载接口。

模块: src/training/__init__.py
依赖: src.training.meanflow.engine
读取配置: model, training
对外接口: train, validate_checkpoint, sample_episode, load_model
"""

import sys

from .meanflow import engine
from .meanflow.engine import train, validate_checkpoint, sample_episode, load_model

sys.modules[__name__ + ".engine"] = engine

__all__ = ["train", "validate_checkpoint", "sample_episode", "load_model"]
