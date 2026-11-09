"""导出场景定义、内置模板与外部插件加载接口。

模块: src/scene/__init__.py
依赖: src.scene.model, src.scene.sampling
读取配置: scene, simulation, cameras, randomization, modalities
对外接口: SceneSpec, SurfaceSpec, load_scene, build_push_t, camera_frame, sample_goal, placement_bounds
"""
from .model import SceneSpec, SurfaceSpec, load_scene, build_push_t, camera_frame
from .sampling import sample_goal,placement_bounds

__all__ = ['SceneSpec', 'SurfaceSpec', 'load_scene', 'build_push_t', 'camera_frame', 'sample_goal', 'placement_bounds']
