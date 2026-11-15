"""集中导出模型与训练配置的静态约束。

模块: config/checks/__init__.py
依赖: config.checks.model_checks
读取配置: model, training
对外接口: validate_learning_config
"""

from .model_checks import validate_learning_config

__all__ = ["validate_learning_config"]
