"""将同帧场景和布料纹理发送给常驻 Godot，并读回可写 RGB 数组。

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
    """复用 Godot 场景和视口，通过临时项目交换请求、布料纹理和 RGB。"""
    engine='Godot'
    prefix='3DWS_GODOT '
    binary_cloth=True

    def __init__(self,executable,settings):
        super().__init__(settings['timeout_s'])
        self.executable=project_path(executable)
        self.settings=settings.copy()
        self.gpu_backend=settings['rendering_driver']
        # 保留其他图形后端原有的提交顺序，并行增益在默认 Vulkan 路径验证。
        self.overlap_geometry=(self.gpu_backend=='vulkan' and
                               settings['rendering_method']=='forward_plus')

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

    def _prepare_frame(self,frame):
        if frame['cloth'] is None:
            return frame
        vertices,normals,uv=frame['cloth']
        vertices=np.asarray(vertices,dtype='<f4').reshape(-1,3)
        count=len(vertices)
        width=min(count,1024)
        height=(count+width-1)//width
        uv=np.asarray(uv,dtype='<f4').reshape(-1,2)
        # 纹理的前三通道为 xyz，两个 alpha 通道分别保存 u 和 v。
        textures=np.zeros((2,width*height,4),dtype='<f4')
        textures[0,:count,:3]=vertices
        textures[1,:count,:3]=normals
        textures[:,:count,3]=uv.T
        if not np.isfinite(textures).all():
            raise ValueError('Godot 布料顶点、法线及 UV 必须为有限值')
        textures.tofile(self.path/'cloth.bin')
        return {**frame,'cloth':{
            'width':width,'height':height,'count':count,
            'lower':vertices.min(axis=0).tolist(),'upper':vertices.max(axis=0).tolist()}}

    def _read_images(self,frame):
        path=self.path/'frame.rgb'
        pixels=np.fromfile(path,dtype=np.uint8)
        sizes=[camera['width']*camera['height']*3 for camera in frame['cameras']]
        expected=sum(sizes)
        if pixels.size!=expected:
            raise RuntimeError(f'Godot 返回意外 RGB 载荷长度: {pixels.size}，预期 {expected}')
        path.unlink()
        images=[]
        offset=0
        for camera,size in zip(frame['cameras'],sizes):
            images.append(pixels[offset:offset+size].reshape(camera['height'],camera['width'],3))
            offset+=size
        return images

    @property
    def attributes(self):
        values=super().attributes
        if values:
            values.update(godot_rendering_method=self.gpu_info['method'],
                          godot_render_settings=json.dumps(self.settings,sort_keys=True))
        return values
