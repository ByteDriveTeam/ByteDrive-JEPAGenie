"""导出同步物理快照、状态布局、恢复与模型属性追踪。

模块: src/physics/__init__.py
依赖: src.physics.snapshot
读取配置: —
对外接口: snapshot, advance, restore, state_attributes, ModelTracker, MODEL_FIELDS, CONTACT_WIDTH
"""
from .snapshot import snapshot, advance, restore, state_attributes, ModelTracker, MODEL_FIELDS, CONTACT_WIDTH

__all__ = ['snapshot','advance','restore','state_attributes','ModelTracker','MODEL_FIELDS','CONTACT_WIDTH']
