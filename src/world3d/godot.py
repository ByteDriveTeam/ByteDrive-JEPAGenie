"""把 MuJoCo 同帧场景发送给常驻 Godot，并读回可写 RGB 数组。

模块: src/world3d/godot.py
依赖: numpy, config, src.world3d.rgb_worker, 标准库
读取配置: world3d.godot_executable, world3d.godot
对外接口: GodotWorker, mesh_corner_normals
说明: Godot 只负责 RGB，不运行物理；临时项目不依赖 output 中的文件。
"""

import json
from pathlib import Path
import shutil

import numpy as np

from config import project_path
from .rgb_worker import ExternalRGBWorker


def mesh_corner_normals(vertices,faces):
    """按 36 度折角拆分角点法线，避免跨机械臂硬边平均造成异常高光。"""
    vertices=np.asarray(vertices,dtype=np.float64)
    faces=np.asarray(faces,dtype=np.int32)
    triangles=vertices[faces]
    normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    unit=normals/np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-20)
    corner_vertices=faces.ravel()
    order=np.argsort(corner_vertices,kind='stable')
    boundaries=np.flatnonzero(np.diff(corner_vertices[order]))+1
    result=np.zeros((faces.size,3),np.float64)
    threshold=np.cos(np.deg2rad(36))
    for group in np.split(order,boundaries):
        adjacent=group//3
        values=(unit[adjacent]@unit[adjacent].T>=threshold)@normals[adjacent]
        values/=np.maximum(np.linalg.norm(values,axis=1,keepdims=True),1e-20)
        result[group]=values
    return result.tolist()


class GodotWorker(ExternalRGBWorker):
    """惰性启动 Godot，复用场景与多视口，使用 JSON 请求和原始 RGB 返回。"""
    engine='Godot'
    prefix='3DWS_GODOT '

    def __init__(self,executable,settings):
        super().__init__(settings['timeout_s'])
        self.executable=project_path(executable)
        self.settings=settings.copy()
        self.gpu_backend=settings['rendering_driver']

    def _command(self):
        if not self.executable.is_file():
            raise FileNotFoundError(f'world3d.godot_executable 中找不到 Godot: {self.executable}')
        source=Path(__file__).parent
        for name in ('godot_worker.gd','godot_cloth.gdshader'):
            shutil.copyfile(source/name,self.path/name)
        project=('config_version=5\n[application]\nconfig/name="JEPAGenie RGB Worker"\n'
                 '[display]\nwindow/size/viewport_width=64\nwindow/size/viewport_height=64\n'
                 'window/vsync/vsync_mode=0\n[rendering]\n'
                 f'lights_and_shadows/directional_shadow/size={self.settings["shadow_map_size"]}\n'
                 f'lights_and_shadows/directional_shadow/soft_shadow_filter_quality={self.settings["shadow_filter_quality"]}\n')
        (self.path/'project.godot').write_text(project,encoding='utf-8')
        return [str(self.executable),'--path',str(self.path),'--script','res://godot_worker.gd',
                '--rendering-method',self.settings['rendering_method'],
                '--rendering-driver',self.gpu_backend,'--audio-driver','Dummy','--disable-vsync',
                '--resolution','64x64','--position','-32000,-32000','--log-file',str(self.path/'engine.log'),
                '--',str(self.path)]

    def _prepare_definition(self,definition):
        meshes={key:[vertices,faces,mesh_corner_normals(vertices,faces)]
                for key,(vertices,faces) in definition['meshes'].items()}
        return {**definition,'meshes':meshes,'settings':self.settings}

    def _write_request(self,payload):
        (self.path/'request.json').write_bytes(payload)

    def _read_images(self,frame):
        images=[]
        for index,camera in enumerate(frame['cameras']):
            path=self.path/f'{index}.rgb'
            pixels=np.fromfile(path,dtype=np.uint8)
            expected=camera['width']*camera['height']*3
            if pixels.size!=expected:
                raise RuntimeError(f'Godot 返回意外 RGB 载荷长度: {pixels.size}，预期 {expected}')
            images.append(pixels.reshape(camera['height'],camera['width'],3))
            path.unlink()
        return images

    @property
    def attributes(self):
        values=super().attributes
        if values:
            values.update(godot_rendering_method=self.gpu_info['method'],
                          godot_render_settings=json.dumps(self.settings,sort_keys=True))
        return values
