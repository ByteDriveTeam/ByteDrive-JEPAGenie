"""导出版本化回合存储和统一数据读取接口。

模块: data/__init__.py
依赖: data.storage
读取配置: storage
对外接口: EpisodeWriter, EpisodeReader, save_bundle, SCHEMA_VERSION
"""
from .storage import EpisodeWriter, EpisodeReader, save_bundle, SCHEMA_VERSION

__all__ = ['EpisodeWriter','EpisodeReader','save_bundle','SCHEMA_VERSION']
