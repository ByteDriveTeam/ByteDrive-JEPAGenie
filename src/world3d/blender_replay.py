"""保留 Blender 重放接口，几何恢复与点云着色由统一 RGB 重放器实现。

模块: src/world3d/blender_replay.py
依赖: src.world3d.replay
读取配置: world3d
对外接口: BlenderReplay
"""

from .replay import RGBReplay


class BlenderReplay(RGBReplay):
    """兼容既有 Blender 调用方；采集、重建和导出共用处理方法。"""
    def __init__(self,reader,settings):
        super().__init__(reader,settings,'blender')
