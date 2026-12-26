"""导出原始 3DWS 回合的点云与多视角训练读取接口。

模块: data/world3d/__init__.py
依赖: .point_clouds
读取配置: —
对外接口: FOREGROUND_SEMANTIC_NAMES, CloudFrames, ViewCloudFrames, cloud_episodes, semantic_class_lookup, split_episode_groups, split_episodes, split_view_episodes, stride_episode_entries, view_episodes
"""

from .point_clouds import (FOREGROUND_SEMANTIC_NAMES, CloudFrames, ViewCloudFrames, cloud_episodes,
                           semantic_class_lookup, split_episode_groups, split_episodes, split_view_episodes,
                           stride_episode_entries, view_episodes)

__all__ = [
    "FOREGROUND_SEMANTIC_NAMES",
    "CloudFrames",
    "ViewCloudFrames",
    "cloud_episodes",
    "semantic_class_lookup",
    "split_episode_groups",
    "split_episodes",
    "split_view_episodes",
    "stride_episode_entries",
    "view_episodes",
]
