"""导出版本化回合存储和统一数据读取接口。

模块: data/__init__.py
依赖: data.storage, data.array_archive, data.array_codec
读取配置: storage
对外接口: EpisodeWriter, EpisodeReader, save_bundle, SCHEMA_VERSION, ArrayArchiveWriter, ArrayArchiveReader
"""
from .storage import EpisodeWriter, EpisodeReader, save_bundle, SCHEMA_VERSION
from .array_archive import ArrayArchiveWriter,ArrayArchiveReader

__all__ = ['EpisodeWriter','EpisodeReader','save_bundle','SCHEMA_VERSION','ArrayArchiveWriter','ArrayArchiveReader']
