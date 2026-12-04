"""集中导出模型与训练配置的静态约束。

模块: config/checks/__init__.py
依赖: config.checks.meanflow.model_checks
读取配置: model, training
对外接口: validate_learning_config
"""

import sys

from .meanflow import model_checks
from .meanflow.model_checks import validate_learning_config

sys.modules[__name__ + ".model_checks"] = model_checks

__all__ = ["validate_learning_config"]
