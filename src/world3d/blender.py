"""为 3DWS 的在线采集和离线导出提供 Blender RGB。"""

from collections import deque
import gzip
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread

import mujoco
import numpy as np
from PIL import Image

from config import project_path
from .scene import cloth_uv, flex_base_color


def blender_executable(directory):
    executable=project_path(directory)/('blender.exe' if os.name=='nt' else 'blender')
    if not executable.is_file():
        raise FileNotFoundError(f'world3d.blender_dir 中找不到 Blender: {executable}')
    return executable


class BlenderWorker:
    """持有一个同步请求的后台进程，和每次请求复用的临时目录。"""
    def __init__(self,directory,gpu_backend='auto'):
        self.directory=directory
        self.gpu_backend=gpu_backend
        self.gpu_info=None
        self.process=None
        self.temp=None
        self.active_scene=None
        self.version=None
        self._reader=None
        self._replies=Queue()
        self._log=deque(maxlen=16)

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()

    def _start(self):
        executable=blender_executable(self.directory)
        self._replies=Queue()
        self._log.clear()
        self.version=None
        self.temp=TemporaryDirectory(prefix='jepagenie-blender-')
        self.path=Path(self.temp.name)
        script=Path(__file__).with_name('blender_worker.py')
        args=[str(executable),'--background','--factory-startup','--python-exit-code','17']
        if self.gpu_backend!='auto':
            args.extend(('--gpu-backend',self.gpu_backend))
        args.extend(('--python',str(script),'--',str(self.path)))
        self.gpu_info=None
        try:
            self.process=subprocess.Popen(args,
                cwd=self.path,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                encoding='utf-8',errors='replace',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            self._reader=Thread(target=self._read_output,args=(self.process.stdout,),daemon=True)
            self._reader.start()
            self.version=self._reply()['version']
        except BaseException:
            self.close()
            raise

    def _read_output(self,stream):
        try:
            for line in stream:
                if line.startswith('3DWS_BLENDER '):
                    self._replies.put(json.loads(line.split(' ',1)[1]))
                else:
                    self._log.append(line.rstrip())
        finally:
            self._replies.put(None)

    def _reply(self):
        try:
            reply=self._replies.get(timeout=180)
        except Empty:
            raise TimeoutError('Blender 后台渲染超时（180 秒）') from None
        if reply is None:
            raise RuntimeError('Blender 后台进程退出\n'+'\n'.join(self._log))
        if 'error' in reply:
            raise RuntimeError('Blender 后台渲染失败\n'+reply['error'])
        return reply

    def _request(self,kind,data):
        payload=json.dumps(data,separators=(',',':'),allow_nan=False).encode('utf-8')
        with gzip.open(self.path/'request.json.gz','wb',compresslevel=1) as stream:
            stream.write(payload)
        try:
            self.process.stdin.write(kind+'\n')
            self.process.stdin.flush()
        except OSError:
            raise RuntimeError('Blender 后台进程停止响应\n'+'\n'.join(self._log)) from None
        return self._reply()

    def render(self,scene,definition,frame):
        if self.process is None:
            self._start()
        try:
            if self.active_scene is not scene:
                self._request('scene',definition())
                self.active_scene=scene
            reply=self._request('frame',frame)
            if 'gpu' in reply:
                self.gpu_info=reply['gpu']
                actual=self.gpu_info['backend']
                if self.gpu_backend!='auto' and actual!=self.gpu_backend:
                    raise RuntimeError(f'Blender 请求的 GPU 后端是 {self.gpu_backend}，实际为 {actual}')
            images=[]
            for index,camera in enumerate(frame['cameras']):
                path=self.path/f'{index}.png'
                with Image.open(path) as image:
                    if image.size!=(camera['width'],camera['height']):
                        raise RuntimeError(f'Blender 返回意外图像尺寸: {image.size}')
                    images.append(np.array(image.convert('RGB')))
                path.unlink()
            return images
        except BaseException:
            self.close()
            raise

    @property
    def attributes(self):
        if self.gpu_info is None:
            return {}
        return {'blender_version':self.version,'blender_gpu_backend':self.gpu_info['backend'],
                'blender_gpu_device':self.gpu_info['device']}

    def close(self):
        process=self.process
        if process is not None:
            try:
                try:
                    process.stdin.close()
                except OSError:
                    pass
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            finally:
                if self._reader is not None:
                    self._reader.join()
                process.stdout.close()
                self.process=None
        self.active_scene=None
        if self.temp is not None:
            self.temp.cleanup()
            self.temp=None


_PRIMITIVES={int(mujoco.mjtGeom.mjGEOM_BOX):'box',
             int(mujoco.mjtGeom.mjGEOM_SPHERE):'sphere',
             int(mujoco.mjtGeom.mjGEOM_CYLINDER):'cylinder'}
_MESH=int(mujoco.mjtGeom.mjGEOM_MESH)
_GEOM=int(mujoco.mjtObj.mjOBJ_GEOM)
_IDENTITY=np.eye(3).tolist()


class BlenderScene:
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
        return vertices.ravel().tolist(),normals.tolist(),uv.tolist()

    def render(self,data,calibration):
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
        return dict(zip(calibration,self.worker.render(self._scene_token,lambda:self._definition(visible,count),frame)))


def render_blender_cameras(cameras,scene,data,names,modalities,calibration):
    """Blender 生成 RGB，MuJoCo 负责深度、标记和裁剪掩码。"""
    if 'rgb' not in modalities:
        return cameras.render(data,modalities,camera_names=names)
    result={}
    masks={}
    geometry=set(modalities)-{'rgb'}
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
    for name,rgb in scene.render(data,{name:calibration[name] for name in names}).items():
        if name in masks:
            rgb[~masks[name]]=0
        result[name+'/rgb']=rgb
    return result
