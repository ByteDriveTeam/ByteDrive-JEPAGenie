"""导出统一回合、资产及世界模型数据预处理接口。

模块: data/__init__.py
依赖: data.storage, data.array_archive, data.array_codec, data.meanflow.learning
读取配置: storage, model, training
对外接口: 回合读写、资产、标准化统计、桌面投影、EpisodeDataset、collate_episodes
"""
import sys

from .storage import EpisodeWriter, EpisodeReader, save_bundle, SCHEMA_VERSION,frame_metadata,frame_physics
from .array_archive import ArrayArchiveWriter,ArrayArchiveReader
from .array_codec import canonical_array
from .meanflow import learning, learning_preprocessing
from .meanflow.learning import prepare_statistics, load_statistics, EpisodeDataset, collate_episodes
from .meanflow.learning_preprocessing import TableProjection, FramePreprocessor, ChannelMoments

sys.modules[__name__ + ".learning"] = learning
sys.modules[__name__ + ".learning_preprocessing"] = learning_preprocessing

__all__ = ['EpisodeWriter','EpisodeReader','save_bundle','SCHEMA_VERSION','ArrayArchiveWriter','ArrayArchiveReader','frame_metadata','frame_physics','canonical_array',
           'prepare_statistics','load_statistics','EpisodeDataset','collate_episodes',
           'TableProjection','FramePreprocessor','ChannelMoments']
