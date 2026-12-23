"""Blender 后台脚本，仅使用 Blender 自带的 Python 和 bpy。

模块: src/world3d/blender_worker.py
依赖: bpy, gpu, mathutils, 标准库
读取配置: —
对外接口: 独立 Blender 子进程脚本入口
"""

import gzip
import json
import math
from pathlib import Path
import sys
import traceback

import bpy
from gpu import platform
from mathutils import Matrix, Vector


def _linear(value):
    return value/12.92 if value <= 0.04045 else ((value+0.055)/1.055)**2.4


def _material(style, rgba):
    name=json.dumps([style,rgba])
    material=bpy.data.materials.get(name)
    if material is not None:
        return material
    material=bpy.data.materials.new(name)
    material.use_nodes=True
    nodes,links=material.node_tree.nodes,material.node_tree.links
    surface=nodes['Principled BSDF']
    surface.inputs['Base Color'].default_value=(*map(_linear,rgba[:3]),1)
    surface.inputs['Roughness'].default_value={
        'table':.72,'arm':.31,'finger':.48,'fabric':.79,'object':.48}[style]
    if style=='arm':
        surface.inputs['Metallic'].default_value=.30
        noise=nodes.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value=120
        levels=nodes.new('ShaderNodeMapRange')
        levels.inputs['To Min'].default_value=.25
        levels.inputs['To Max'].default_value=.37
        links.new(noise.outputs['Fac'],levels.inputs['Value'])
        links.new(levels.outputs['Result'],surface.inputs['Roughness'])
    if style=='fabric':
        surface.inputs['Sheen Weight'].default_value=.28
        surface.inputs['Sheen Roughness'].default_value=.62
        uv=nodes.new('ShaderNodeTexCoord')
        weave=nodes.new('ShaderNodeMath')
        weave.operation='MULTIPLY'
        for index,axis in enumerate(('X','Y')):
            wave=nodes.new('ShaderNodeTexWave')
            wave.bands_direction=axis
            wave.inputs['Scale'].default_value=22
            wave.inputs['Distortion'].default_value=1.35
            links.new(uv.outputs['UV'],wave.inputs['Vector'])
            links.new(wave.outputs['Fac'],weave.inputs[index])
        bump=nodes.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value=.25
        bump.inputs['Distance'].default_value=.00028
        links.new(weave.outputs[0],bump.inputs['Height'])
        links.new(bump.outputs['Normal'],surface.inputs['Normal'])
    return material


def _link(name,data):
    obj=bpy.data.objects.new(name,data)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _mesh(name,vertices,faces,smooth):
    data=bpy.data.meshes.new(name)
    data.from_pydata(vertices,[],faces)
    data.update()
    data.polygons.foreach_set('use_smooth',[smooth]*len(data.polygons))
    return data


def _primitive(kind):
    if kind=='box':
        bpy.ops.mesh.primitive_cube_add()
    elif kind=='sphere':
        bpy.ops.mesh.primitive_uv_sphere_add(segments=28,ring_count=16)
    elif kind=='cylinder':
        bpy.ops.mesh.primitive_cylinder_add(vertices=28)
    else:
        raise ValueError(f'Unsupported Blender primitive: {kind}')
    obj=bpy.context.object
    data=obj.data
    bpy.data.objects.remove(obj,do_unlink=True)
    if kind in ('sphere','cylinder'):
        for face in data.polygons:
            face.use_smooth=kind=='sphere' or len(face.vertices)==4
    return data


def _pose(obj,position,rotation):
    matrix=Matrix(rotation).to_4x4()
    matrix.translation=Vector(position)
    obj.matrix_world=matrix


class Scene:
    def __init__(self,source):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.scene=bpy.context.scene
        scene=self.scene
        scene.render.engine='BLENDER_EEVEE'
        scene.eevee.taa_render_samples=48
        scene.render.film_transparent=True
        scene.render.image_settings.file_format='PNG'
        scene.render.image_settings.color_mode='RGB'
        scene.render.resolution_percentage=100
        scene.view_settings.view_transform='Standard'
        scene.view_settings.exposure=0
        scene.view_settings.gamma=1

        self.geoms={}
        primitives={}
        meshes={}
        for geom in source['geoms']:
            kind=geom['kind']
            if kind=='mesh':
                key=geom['mesh']
                if key not in meshes:
                    vertices,faces=source['meshes'][key]
                    data=_mesh(key,vertices,faces,True)
                    data.set_sharp_from_angle(angle=math.radians(36))
                    meshes[key]=data
                data=meshes[key]
            else:
                if kind not in primitives:
                    primitives[kind]=_primitive(kind)
                data=primitives[kind]
            material=_material(geom['style'],geom['rgba'])
            if not data.materials:
                data.materials.append(material)
            obj=_link(geom['id'],data)
            obj.material_slots[0].link='OBJECT'
            obj.material_slots[0].material=material
            self.geoms[geom['id']]=obj

        self.cloth=None
        if source['cloth'] is not None:
            count,rgba=source['cloth']
            data=_mesh('Cloth',[(0,0,0)]*(3*count),
                       [(i,i+1,i+2) for i in range(0,3*count,3)],True)
            data.uv_layers.new(name='Fabric UV')
            data.materials.append(_material('fabric',rgba))
            self.cloth=_link('Cloth',data)

        self.lights=[]
        for index,light in enumerate(source['lights']):
            lamp=bpy.data.lights.new(f'Scene light {index}','SUN')
            lamp.energy=4.5*sum(light['diffuse'])/3
            lamp.angle=math.radians(9 if light['shadow'] else 18)
            lamp.use_shadow=light['shadow']
            lamp.use_shadow_jitter=light['shadow']
            obj=_link(lamp.name,lamp)
            obj.rotation_mode='QUATERNION'
            self.lights.append(obj)

        camera=bpy.data.cameras.new('MuJoCo camera')
        camera.sensor_fit='VERTICAL'
        camera.sensor_height=24
        scene.camera=_link('MuJoCo camera',camera)

    def render(self,frame,directory):
        for id,position,rotation,scale in frame['geoms']:
            obj=self.geoms[id]
            _pose(obj,position,rotation)
            if scale is not None:
                obj.scale=scale
        if self.cloth is not None:
            vertices,normals,uv=frame['cloth']
            data=self.cloth.data
            data.vertices.foreach_set('co',vertices)
            data.uv_layers.active.uv.foreach_set('vector',uv)
            data.update()
            data.normals_split_custom_set_from_vertices(normals)
        for light,direction in zip(self.lights,frame['light_directions']):
            light.rotation_quaternion=Vector(direction).to_track_quat('-Z','Y')

        for index,calibration in enumerate(frame['cameras']):
            scene=self.scene
            _pose(scene.camera,calibration['camera_to_world_t'],calibration['camera_to_world_R'])
            width,height=calibration['width'],calibration['height']
            camera=scene.camera.data
            camera.lens=24*calibration['K'][1][1]/height
            camera.clip_start=calibration['near']
            camera.clip_end=calibration['far']
            scene.render.resolution_x=width
            scene.render.resolution_y=height
            scene.render.filepath=str(directory/f'{index}.png')
            bpy.ops.render.render(write_still=True)


def _reply(**values):
    print('3DWS_BLENDER '+json.dumps(values,ensure_ascii=True),flush=True)


def main():
    directory=Path(sys.argv[sys.argv.index('--')+1])
    scene=None
    reported_gpu=False
    _reply(version=bpy.app.version_string)
    for request in sys.stdin:
        try:
            with gzip.open(directory/'request.json.gz','rt',encoding='utf-8') as stream:
                data=json.load(stream)
            if request.strip()=='scene':
                scene=Scene(data)
            elif request.strip()=='frame':
                scene.render(data,directory)
                if not reported_gpu:
                    _reply(ok=True,gpu={'backend':platform.backend_type_get().lower(),
                                        'device':platform.renderer_get()})
                    reported_gpu=True
                    continue
            _reply(ok=True)
        except Exception:
            _reply(error=traceback.format_exc())
            return


if __name__=='__main__':
    main()
