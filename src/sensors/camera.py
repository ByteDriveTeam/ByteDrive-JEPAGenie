"""生成对齐的相机模态，复用同尺寸离屏资源，并按世界工作区裁剪。

模块: src/sensors/camera.py
依赖: mujoco, numpy, src.sensors.rendering
读取配置: cameras, scene.hide_target（由调用方传入；省略时遵循模型自身分组）
对外接口: CameraSuite
"""

import numpy as np
import mujoco
import hashlib
import json
from .rendering import CameraRenderer


class CameraSuite:
    """按需创建离屏上下文；无图像需求时不会实例化 renderer。"""
    def __init__(self,model,cameras,entities,hide_target=None,*,geom_groups=None,flex_entities=None,workspace=None):
        self.model, self.cameras = model,cameras
        self.renderers = {}
        self.entities = entities
        self._baseline_cache = {}
        self.workspace=None if workspace is None else np.asarray(workspace,dtype=float)
        self._pixel_rays={}
        self._fixed_workspace_rays={}
        self._scene_option=mujoco.MjvOption()
        self._scene_option.geomgroup[5]=0
        if geom_groups is not None:
            self._scene_option.geomgroup[:]=0
            self._scene_option.geomgroup[list(geom_groups)]=1
        self.flex_entities={mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_FLEX,name):entities[body]
                            for name,body in (flex_entities or {}).items()}
        self.ids = np.zeros(model.nbody,np.int32)
        self.classes = np.zeros(model.nbody,np.int32)
        self.hide_target=hide_target
        targets=np.zeros(model.nbody,bool)
        for name,entity in entities.items():
            self.ids[model.body(name).id] = entity['id']
            self.classes[model.body(name).id] = entity['class_id']
            targets[model.body(name).id]=(name == 'target' or entity.get('class_name') == 'target' or entity.get('role') == 'target')
        # 子 body 若未显式注册，则继承最近父实体。
        for bid in range(1,model.nbody):
            if self.ids[bid] == 0:
                self.ids[bid] = self.ids[model.body_parentid[bid]]
                self.classes[bid] = self.classes[model.body_parentid[bid]]
                targets[bid]=targets[model.body_parentid[bid]]
        self.target_geoms=targets[model.geom_bodyid]
        if hide_target is None and self.target_geoms.any() and np.all(model.geom_group[self.target_geoms] == 5):
            self.hide_target=True

    def _renderer(self,camera):
        size=camera['height'],camera['width']
        if size not in self.renderers:
            self.renderers[size]=CameraRenderer(self.model,height=size[0],width=size[1])
        return self.renderers[size]

    def _update_scene(self,renderer,data,camera):
        """在构建渲染场景时排除目标，随后恢复模型分组，不污染物理快照。"""
        original=self.model.geom_group[self.target_geoms].copy()
        try:
            if self.hide_target is not None:
                self.model.geom_group[self.target_geoms]=5 if self.hide_target else 1
            renderer.update_scene(data,camera=camera,scene_option=self._scene_option)
        finally:
            self.model.geom_group[self.target_geoms]=original

    def _intrinsics(self,cid,camera):
        fy=camera['height']/(2*np.tan(np.deg2rad(self.model.cam_fovy[cid])/2))
        return fy,(camera['width']-1)/2,(camera['height']-1)/2

    def _workspace_mask(self,data,name,camera,depth,valid):
        cid=self.model.camera(name).id
        fy,cx,cy=self._intrinsics(cid,camera)
        key=(fy,cx,cy)
        cached=self._pixel_rays.get(name)
        if cached is None or cached[0]!=key:
            u=(np.arange(camera['width'])-cx)/fy
            v=(cy-np.arange(camera['height']))[:,None]/fy
            cached=self._pixel_rays[name]=key,u,v
        _,u,v=cached
        mask=valid.copy()
        rotation=data.cam_xmat[cid].reshape(3,3)
        origin=data.cam_xpos[cid]
        if camera.get('mount')=='world':
            fixed_key=key,rotation.tobytes()
            fixed=self._fixed_workspace_rays.get(name)
            if fixed is None or fixed[0]!=fixed_key:
                fixed=self._fixed_workspace_rays[name]=fixed_key,tuple(x*u+y*v-z for x,y,z in rotation)
            directions=fixed[1]
        else:
            directions=(x*u+y*v-z for x,y,z in rotation)
        for axis,direction in enumerate(directions):
            component=origin[axis]+depth*direction
            mask &= (component>=self.workspace[0,axis]) & (component<=self.workspace[1,axis])
        return mask

    def calibration(self,data):
        """给出 OpenGL 相机坐标架的外参及 +Z 向前、+Y 向下的图像内参。"""
        result = {}
        for name,camera in self.cameras.items():
            cid = self.model.camera(name).id
            fy,cx,cy=self._intrinsics(cid,camera)
            result[name] = {'K':[[fy,0,cx],[0,fy,cy],[0,0,1]],
                            'camera_to_world_R':data.cam_xmat[cid].reshape(3,3).tolist(),
                            'camera_to_world_t':data.cam_xpos[cid].tolist(),
                            'opencv_to_opengl_R':[[1,0,0],[0,-1,0],[0,0,-1]],
                            'width':camera['width'],'height':camera['height'],
                            'near':camera['near'],'far':camera['far']}
        return result

    def depth_baselines(self,data,class_names):
        """仅渲染指定类别的几何深度；相机/基准几何不变时复用最近基准。"""
        classes={entity['class_id'] for entity in self.entities.values() if entity.get('class_name') in class_names}
        included=np.isin(self.classes[self.model.geom_bodyid],list(classes))
        if self.hide_target:
            included &= ~self.target_geoms
        calibration=self.calibration(data)
        result={}
        for name,camera in self.cameras.items():
            key=hashlib.sha256(included.tobytes()+self.model.geom_size[included].tobytes()+
                               self.model.geom_rgba[included].tobytes()+
                               data.geom_xpos[included].tobytes()+data.geom_xmat[included].tobytes()+
                               json.dumps(calibration[name],sort_keys=True).encode()).digest()
            previous=self._baseline_cache.get(name)
            if previous is not None and previous[0] == key:
                result[name+'/depth']=previous[1]
                continue
            renderer=self._renderer(camera)
            original=self.model.geom_group.copy()
            option=mujoco.MjvOption()
            option.geomgroup[:]=0;option.geomgroup[1]=1
            try:
                self.model.geom_group[:]=np.where(included,1,0)
                self.model.vis.map.znear=camera['near']/self.model.stat.extent
                self.model.vis.map.zfar=camera['far']/self.model.stat.extent
                renderer.update_scene(data,camera=name,scene_option=option)
                renderer.enable_depth_rendering()
                depth=renderer.render()
                valid=np.isfinite(depth)&(depth >= camera['near'])&(depth < camera['far']*(1-1e-5))
                depth[~valid]=np.nan
            finally:
                self.model.geom_group[:]=original
            self._baseline_cache[name]=(key,depth)
            result[name+'/depth']=depth
        return result

    def geometry(self,data,arrays=None,index=None,time=None):
        """在线/离线光流共用未量化几何快照，避免用有损深度二次派生。"""
        values={name:value for name,value in (arrays or {}).items() if name.rsplit('/',1)[-1] in ('depth','depth_valid','seg_geom')}
        needed=set()
        if any(name+'/seg_geom' not in values for name in self.cameras):
            needed.add('seg_geom')
        if any(name+'/depth' not in values or name+'/depth_valid' not in values for name in self.cameras):
            needed.add('depth')
        if needed:
            values.update(self.render(data,needed,geometry=values))
        return {'arrays':values,'calibration':self.calibration(data),'positions':data.geom_xpos.copy(),
                'rotations':data.geom_xmat.reshape(-1,3,3).copy(),'sizes':self.model.geom_size.copy(),
                'index':index,'time':float(data.time) if time is None else time}

    def render(self,data,names,geometry=None,*,camera_names=None):
        """生成模态；可复用同帧未量化几何，seg_geom 的 -1 表示无几何。"""
        result = {}
        geometry=geometry or {}
        for name,camera in self.cameras.items():
            if camera_names is not None and name not in camera_names:
                continue
            raw_geom=geometry.get(name+'/seg_geom')
            raw_depth=geometry.get(name+'/depth')
            raw=None
            semantic_requested = bool({'seg', 'seg_semantic', 'seg_class'} & names)
            instance_requested = bool({'seg', 'seg_instance'} & names)
            segmentation=semantic_requested or instance_requested or 'seg_geom' in names
            crop=(self.workspace is not None and camera.get('clip_workspace',False) and
                  ('rgb' in names or 'depth' in names or segmentation))
            rgb_key=f'{name}/rgb'
            needs_depth='depth' in names or crop
            needs_render=('rgb' in names or (needs_depth and raw_depth is None) or
                          (segmentation and raw_geom is None))
            renderer=self._renderer(camera) if needs_render else None
            # MuJoCo 的裁剪面是模型级；每台相机单独设置后再更新场景。
            if needs_render:
                self.model.vis.map.znear = camera['near']/self.model.stat.extent
                self.model.vis.map.zfar = camera['far']/self.model.stat.extent
                self._update_scene(renderer,data,name)
            if 'rgb' in names:
                renderer.disable_depth_rendering(); renderer.disable_segmentation_rendering()
                result[rgb_key] = renderer.render()
            joint=(needs_depth and raw_depth is None and segmentation and raw_geom is None)
            if joint:
                depth,raw=renderer.render_depth_segmentation()
            if needs_depth:
                if raw_depth is None:
                    if not joint:
                        renderer.enable_depth_rendering()
                        depth = renderer.render()
                    mask = np.isfinite(depth) & (depth >= camera['near']) & (depth < camera['far']*(1-1e-5))
                else:
                    depth=raw_depth
                    mask=geometry[name+'/depth_valid']
                if crop:
                    mask=self._workspace_mask(data,name,camera,depth,mask)
                    if rgb_key in result:
                        result[rgb_key][~mask]=0
                if 'depth' in names:
                    if raw_depth is None:
                        depth[~mask]=np.nan
                    elif crop:
                        depth=np.where(mask,depth,np.nan)
                    result[f'{name}/depth'] = depth
                    result[f'{name}/depth_valid'] = mask
            if segmentation:
                if raw_geom is None:
                    if not joint:
                        renderer.enable_segmentation_rendering()
                        raw = renderer.render()
                    valid = (raw[:,:,1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (raw[:,:,0] >= 0)
                    raw_geom=np.where(valid,raw[:,:,0],-1).astype(np.int32)
                else:
                    valid=raw_geom >= 0
                if crop:
                    valid &= mask
                    raw_geom=np.where(valid,raw_geom,-1)
                if 'seg_geom' in names:
                    result[f'{name}/seg_geom'] = raw_geom
                if instance_requested or semantic_requested:
                    bodies = self.model.geom_bodyid[raw_geom[valid]]
                    for requested,suffix,labels in ((instance_requested,'seg_instance',self.ids),
                                                    (semantic_requested,'seg_class',self.classes)):
                        if requested:
                            image=np.zeros(raw_geom.shape,np.int32)
                            image[valid]=labels[bodies]
                            if self.flex_entities and raw is not None:
                                flex_pixels=raw[:,:,1]==int(mujoco.mjtObj.mjOBJ_FLEX)
                                if crop:
                                    flex_pixels &= mask
                                key='id' if suffix=='seg_instance' else 'class_id'
                                for flex,entity in self.flex_entities.items():
                                    image[flex_pixels&(raw[:,:,0]==flex)]=entity[key]
                            result[f'{name}/{suffix}']=image
        return result

    def close(self):
        """释放所有 OpenGL 上下文。"""
        for renderer in self.renderers.values():
            renderer.close()
        self.renderers.clear()
        self._baseline_cache.clear()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
