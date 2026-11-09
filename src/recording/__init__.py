"""导出内置采集流程与外部逐帧记录会话。

模块: src/recording/__init__.py
依赖: src.recording.collector
读取配置: 全部
对外接口: collect, RecordSession
"""
from .collector import collect, RecordSession

__all__ = ['collect','RecordSession']
