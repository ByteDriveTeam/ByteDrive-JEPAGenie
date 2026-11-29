"""为在线采集、重建及导出提供持久 Blender EEVEE RGB 后端。

模块: src/world3d/blender.py
依赖: config, src.world3d.rendering, src.world3d.rgb_worker
读取配置: world3d.blender_dir, world3d.blender_gpu_backend
对外接口: BlenderWorker, BlenderScene, render_blender_cameras, blender_executable
"""

import os
from pathlib import Path
import subprocess
from config import project_path
from .rgb_worker import ExternalRGBWorker
from .rendering import SceneBridge as BlenderScene, render_cameras as render_blender_cameras


def blender_executable(directory):
    """解析配置中的 Blender 安装目录。"""
    executable=project_path(directory)/('blender.exe' if os.name=='nt' else 'blender')
    if not executable.is_file():
        raise FileNotFoundError(f'world3d.blender_dir 中找不到 Blender: {executable}')
    return executable


class BlenderWorker(ExternalRGBWorker):
    """保留 Blender 的 gzip 请求、PNG 返回和显式图形后端选择。"""
    def __init__(self,directory,gpu_backend='auto'):
        super().__init__(180)
        self.directory=directory
        self.gpu_backend=gpu_backend

    def _command(self):
        script=Path(__file__).with_name('blender_worker.py')
        args=[str(blender_executable(self.directory)),'--background','--factory-startup','--python-exit-code','17']
        if self.gpu_backend!='auto':
            args.extend(('--gpu-backend',self.gpu_backend))
        return args+['--python',str(script),'--',str(self.path)]
