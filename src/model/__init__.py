"""导出世界模型及其训练损失。

模块: src/model/__init__.py
依赖: torch, src.model.world_model
读取配置: model, training（由调用方传入）
对外接口: WorldModel, MODEL_VERSION
"""

from .world_model import WorldModel, MODEL_VERSION

__all__ = ["WorldModel", "MODEL_VERSION"]
