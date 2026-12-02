"""独立 PyTorch 物理仿真公开接口。

模块: src/jepagenie_sim/__init__.py
依赖: config, mesh, scene, simulator, state
读取配置: —
对外接口: Action, Collider, Config, Mesh, Scene, SceneBuilder, Simulator, Snapshot, StepStatus, load_config, load_obj
"""

from .config import Config, load_config
from .mesh import Mesh, load_obj
from .scene import Collider, Scene, SceneBuilder
from .simulator import Simulator
from .state import Action, Snapshot, StepStatus

__all__ = ['Action', 'Collider', 'Config', 'Mesh', 'Scene', 'SceneBuilder', 'Simulator', 'Snapshot',
           'StepStatus', 'load_config', 'load_obj']
