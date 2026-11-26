"""导出双臂世界模型数据采集入口。

模块: src/world3d/__init__.py
依赖: src.world3d.collector
读取配置: world3d, simulation, storage
对外接口: collect_world3d
"""

from .collector import collect_world3d

__all__=['collect_world3d']
