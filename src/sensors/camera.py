"""生成对齐的 RGB、米制深度和稳定实例/类别分割。

模块: src/sensors/camera.py
依赖: mujoco, numpy
读取配置: cameras
对外接口: CameraSuite
"""

import numpy as np
import mujoco
import hashlib
import json


class CameraSuite:
    """按需创建离屏上下文；无图像需求时不会实例化 renderer。"""
    def __init__(self,model,cameras,entities):
        self.model, self.cameras = model,cameras
        self.renderers = {}
        self.entities = entities
        self._baseline_cache = {}
        self.ids = np.zeros(model.nbody,np.int32)
        self.classes = np.zeros(model.nbody,np.int32)
        for name,entity in entities.items():
            self.ids[model.body(name).id] = entity['id']
            self.classes[model.body(name).id] = entity['class_id']
        # 子 body 若未显式注册，则继承最近父实体。
        for bid in range(1,model.nbody):
            if self.ids[bid] == 0:
                self.ids[bid] = self.ids[model.body_parentid[bid]]
                self.classes[bid] = self.classes[model.body_parentid[bid]]

    def calibration(self,data):
        """给出 OpenGL 相机坐标架的外参及 +Z 向前、+Y 向下的图像内参。"""
        result = {}
        for name,camera in self.cameras.items():
            cid = self.model.camera(name).id
            fy = camera['height']/(2*np.tan(np.deg2rad(self.model.cam_fovy[cid])/2))
            result[name] = {'K':[[fy,0,(camera['width']-1)/2],[0,fy,(camera['height']-1)/2],[0,0,1]],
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
            if name not in self.renderers:
                self.renderers[name]=mujoco.Renderer(self.model,height=camera['height'],width=camera['width'])
            renderer=self.renderers[name]
            original=self.model.geom_group.copy()
            option=mujoco.MjvOption()
            option.geomgroup[:]=0;option.geomgroup[1]=1
            try:
                self.model.geom_group[:]=np.where(included,1,0)
                self.model.vis.map.znear=camera['near']/self.model.stat.extent
                self.model.vis.map.zfar=camera['far']/self.model.stat.extent
                renderer.update_scene(data,camera=name,scene_option=option)
                renderer.enable_depth_rendering()
                depth=renderer.render().copy()
                valid=np.isfinite(depth)&(depth >= camera['near'])&(depth < camera['far']*(1-1e-5))
                depth[~valid]=np.nan
            finally:
                self.model.geom_group[:]=original
            self._baseline_cache[name]=(key,depth)
            result[name+'/depth']=depth
        return result

    def geometry(self,data,arrays=None,index=None,time=None):
        """在线/离线光流共用未量化几何快照，避免用有损深度二次派生。"""
        values=dict(arrays or {})
        needed={'seg_geom'}
        if any(name+'/depth' not in values or name+'/depth_valid' not in values for name in self.cameras):
            needed.add('depth')
        values.update(self.render(data,needed))
        return {'arrays':values,'calibration':self.calibration(data),'positions':data.geom_xpos.copy(),
                'rotations':data.geom_xmat.reshape(-1,3,3).copy(),'sizes':self.model.geom_size.copy(),
                'index':index,'time':float(data.time) if time is None else time}

    def render(self,data,names):
        """生成相机模态；seg_geom 仅供几何光流使用，-1 表示无几何。"""
        result = {}
        for name,camera in self.cameras.items():
            if name not in self.renderers:
                self.renderers[name] = mujoco.Renderer(self.model,height=camera['height'],width=camera['width'])
            renderer = self.renderers[name]
            # MuJoCo 的裁剪面是模型级；每台相机单独设置后再更新场景。
            self.model.vis.map.znear = camera['near']/self.model.stat.extent
            self.model.vis.map.zfar = camera['far']/self.model.stat.extent
            renderer.update_scene(data,camera=name)
            if 'rgb' in names:
                renderer.disable_depth_rendering(); renderer.disable_segmentation_rendering()
                result[f'{name}/rgb'] = renderer.render().copy()
            if 'depth' in names:
                renderer.enable_depth_rendering()
                depth = renderer.render().copy()
                mask = np.isfinite(depth) & (depth >= camera['near']) & (depth < camera['far']*(1-1e-5))
                depth[~mask] = np.nan
                result[f'{name}/depth'] = depth
                result[f'{name}/depth_valid'] = mask
            semantic_requested = bool({'seg', 'seg_semantic', 'seg_class'} & names)
            instance_requested = bool({'seg', 'seg_instance'} & names)
            if semantic_requested or instance_requested or 'seg_geom' in names:
                renderer.enable_segmentation_rendering()
                raw = renderer.render()
                valid = (raw[:,:,1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (raw[:,:,0] >= 0)
                if 'seg_geom' in names:
                    result[f'{name}/seg_geom'] = np.where(valid, raw[:,:,0], -1).astype(np.int32)
                instance = np.zeros(raw.shape[:2],np.int32)
                semantic = instance.copy()
                bodies = self.model.geom_bodyid[raw[:,:,0][valid]]
                instance[valid] = self.ids[bodies]; semantic[valid] = self.classes[bodies]
                if instance_requested:
                    result[f'{name}/seg_instance'] = instance
                if semantic_requested:
                    result[f'{name}/seg_class'] = semantic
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
