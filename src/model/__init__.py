"""导出世界模型及其训练损失。

模块: src/model/__init__.py
依赖: torch, src.model.meanflow.world_model
读取配置: model, training（由调用方传入）
对外接口: WorldModel, MODEL_VERSION
"""

import sys

from .meanflow import layers, losses, patch_encoder, world_model
from .meanflow.world_model import WorldModel, MODEL_VERSION

for module in (layers, losses, patch_encoder, world_model):
    sys.modules[f"{__name__}.{module.__name__.rsplit('.', 1)[-1]}"] = module

__all__ = ["WorldModel", "MODEL_VERSION"]
