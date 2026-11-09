"""导出输出帧的数据契约检查。

模块: data/checks/__init__.py
依赖: data.checks.frame_checks
读取配置: —
对外接口: validate_frame
"""
from .frame_checks import validate_frame

__all__ = ['validate_frame']
