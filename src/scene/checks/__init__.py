"""导出已编译场景的运行前置条件检查。

模块: src/scene/checks/__init__.py
依赖: src.scene.checks.scene_checks
读取配置: cameras, modalities
对外接口: validate_scene, validate_aloha_assets
"""
from .scene_checks import validate_aloha_assets, validate_scene

__all__ = ['validate_scene', 'validate_aloha_assets']
