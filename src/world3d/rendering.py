"""为三个 RGB 后端共用可见几何、柔体表面、相机及工作区掩码。

模块: src/world3d/rendering.py
依赖: mujoco, numpy, src.world3d.scene
读取配置: world3d
对外接口: SceneBridge, render_cameras, create_rgb_worker
"""

import mujoco
import numpy as np
from .scene import cloth_uv, flex_base_color


def create_rgb_worker(settings,backend=None):
    """按已校验配置创建惰性工作进程；OpenGL 直接由 MuJoCo 绘制。"""
    backend=backend or settings.get('rgb_backend','opengl')
    if backend=='blender':
        from .blender import BlenderWorker
        return BlenderWorker(settings['blender_dir'],settings.get('blender_gpu_backend','auto'))
    if backend=='godot':
        from .godot import GodotWorker
        return GodotWorker(settings['godot_executable'],settings['godot'])
    return None


_PRIMITIVES={int(mujoco.mjtGeom.mjGEOM_BOX):'box',
             int(mujoco.mjtGeom.mjGEOM_SPHERE):'sphere',
             int(mujoco.mjtGeom.mjGEOM_CYLINDER):'cylinder'}
_MESH=int(mujoco.mjtGeom.mjGEOM_MESH)
_GEOM=int(mujoco.mjtObj.mjOBJ_GEOM)
_IDENTITY=np.eye(3).tolist()


class SceneBridge:
    """复用 MuJoCo 的可见几何与柔体表面，保留相机投影约定。"""
    def __init__(self,worker,model,settings):
        self.worker=worker
        self.model=model
        self.scene=mujoco.MjvScene(model,maxgeom=10000)
        self.option=mujoco.MjvOption()
        self.option.geomgroup[3:]=0
        self.option.sitegroup[:]=0
        self.camera=mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(model,self.camera)
        self.cloth_uv=cloth_uv(settings['cloth']['mesh_size']) if 2 in model.flex_dim else None
        self.rope=1 in model.flex_dim
        self._binary_cloth=getattr(worker,'binary_cloth',False)
        self.overlap_geometry=getattr(worker,'overlap_geometry',False)
        self._geometry_key=None
        self._scene_token=object()

    def _definition(self,visible,cloth_count):
        model=self.model
        meshes={}
        geoms=[]
        for geom in visible:
            id=geom.objid
            rgba=geom.rgba.tolist()
            name=model.geom(id).name
            style=('table' if name=='worktop' else
                   'finger' if model.geom_group[id]==2 and rgba[0]>1.5*rgba[1] else
                   'arm' if model.geom_group[id]==2 else 'object')
            item={'id':str(id),'style':style,'rgba':rgba}
            if geom.type==_MESH:
                mesh=int(model.geom_dataid[id])
                key=str(mesh)
                item.update(kind='mesh',mesh=key)
                if key not in meshes:
                    vertices,faces=int(model.mesh_vertadr[mesh]),int(model.mesh_faceadr[mesh])
                    meshes[key]=(model.mesh_vert[vertices:vertices+model.mesh_vertnum[mesh]].tolist(),
                                 model.mesh_face[faces:faces+model.mesh_facenum[mesh]].tolist())
            else:
                item['kind']=_PRIMITIVES[geom.type]
            geoms.append(item)
        cloth=None
        if cloth_count:
            cloth=(cloth_count,flex_base_color(model,0).tolist())
        elif self.rope:
            rgba=flex_base_color(model,0).tolist()
            geoms.extend({'id':id,'style':'object','rgba':rgba,'kind':kind}
                         for id,kind,*_ in self._rope_parts())
        lights=[{'diffuse':diffuse.tolist(),'shadow':bool(shadow)}
                for diffuse,shadow in zip(model.light_diffuse,model.light_castshadow)]
        return {'meshes':meshes,'geoms':geoms,'cloth':cloth,'lights':lights}

    def _rope_parts(self):
        model=self.model
        for index in range(model.flex_vertnum[0]):
            yield f'rope_vertex_{index}','sphere',index
        start=model.flex_elemdataadr[0]
        edges=model.flex_elem[start:start+2*model.flex_elemnum[0]].reshape(-1,2)
        for index,(first,last) in enumerate(edges):
            yield f'rope_edge_{index}','cylinder',first,last

    def _rope_poses(self,data):
        radius=float(self.model.flex_radius[0])
        points=data.flexvert_xpos
        for id,kind,*indices in self._rope_parts():
            if kind=='sphere':
                yield id,points[indices[0]].tolist(),_IDENTITY,[radius]*3
            else:
                a,b=points[indices]
                axis=b-a
                length=np.linalg.norm(axis)
                forward=axis/length if length else np.array([0.,0.,1.])
                right=np.cross(np.eye(3)[np.argmin(np.abs(forward))],forward)
                right/=np.linalg.norm(right)
                rotation=np.column_stack((right,np.cross(forward,right),forward))
                yield id,((a+b)*.5).tolist(),rotation.tolist(),[radius,radius,length*.5]

    def _cloth_pose(self,data,count):
        vertices=self.scene.flexface[:9*count].reshape(-1,3)
        normals=self.scene.flexnormal[:9*count].reshape(-1,3)
        uv=self.scene.flextexcoord[:6*count]
        if self.model.flex_texcoord.size==0:
            # 历史场景没有显式 UV。把自带厚度的表面顶点映射回布料网格。
            points=data.flexvert_xpos
            nearest=np.argmin(((vertices[:,None,:]-points[None,:,:])**2).sum(axis=2),axis=1)
            uv=self.cloth_uv[nearest].ravel()
        if self._binary_cloth:
            return vertices,normals,uv
        return vertices.ravel().tolist(),normals.tolist(),uv.tolist()

    def render(self,data,calibration,*,during_render=None):
        """提交同一物理状态下的场景和指定相机，返回相机名到 RGB 的映射。"""
        mujoco.mjv_updateScene(self.model,data,self.option,None,self.camera,
                              mujoco.mjtCatBit.mjCAT_ALL,self.scene)
        visible=[geom for geom in self.scene.geoms[:self.scene.ngeom] if geom.objtype==_GEOM and geom.rgba[3]>0]
        count=int(self.scene.flexfaceused[0]) if self.model.nflex else 0
        key=(count,tuple((geom.objid,*geom.rgba) for geom in visible))
        if key!=self._geometry_key:
            self._scene_token=object()
            self._geometry_key=key
        poses=[]
        for geom in visible:
            kind=_PRIMITIVES.get(geom.type)
            scale=([float(geom.size[0])]*3 if kind=='sphere' else geom.size.tolist()) if kind else None
            poses.append((str(geom.objid),geom.pos.tolist(),geom.mat.reshape(3,3).tolist(),scale))
        if self.rope:
            poses.extend(self._rope_poses(data))
        frame={'geoms':poses,'cloth':self._cloth_pose(data,count) if count else None,
               'light_directions':data.light_xdir.tolist(),'cameras':list(calibration.values())}
        options={'during_render':during_render} if during_render is not None else {}
        images=self.worker.render(self._scene_token,lambda:self._definition(visible,count),frame,**options)
        return dict(zip(calibration,images))


def render_cameras(cameras,scene,data,names,modalities,calibration):
    """外部后端生成 RGB，MuJoCo 负责深度、标签和裁剪掩码。"""
    if scene is None or 'rgb' not in modalities:
        return cameras.render(data,modalities,camera_names=names)
    result={}
    masks={}
    geometry=set(modalities)-{'rgb'}

    def render_geometry():
        for name in names:
            crop=cameras.cameras[name].get('clip_workspace',False)
            needed=geometry|({'depth'} if crop else set())
            raw=cameras.render(data,needed,camera_names=(name,)) if needed else {}
            if crop:
                masks[name]=raw[name+'/depth_valid']
            if 'depth' not in geometry:
                raw.pop(name+'/depth',None)
                raw.pop(name+'/depth_valid',None)
            result.update(raw)

    selected={name:calibration[name] for name in names}
    if getattr(scene,'overlap_geometry',False):
        images=scene.render(data,selected,during_render=render_geometry)
    else:
        render_geometry()
        images=scene.render(data,selected)
    for name,rgb in images.items():
        if name in masks:
            rgb[~masks[name]]=0
        result[name+'/rgb']=rgb
    return result
