"""按原曝光恢复 3DWS 状态，统一重建三个 RGB 后端和深度点云颜色。

模块: src/world3d/replay.py
依赖: mujoco, numpy, src.physics, src.world3d.rendering, src.world3d.points
读取配置: world3d 及原回合的点云、标定和状态布局
对外接口: RGBReplay
说明: 只恢复记录，不推进物理；深度、标签和点云坐标仍由 MuJoCo 生成。
"""

from collections import OrderedDict
import json

import mujoco
import numpy as np

from src.physics import MODEL_FIELDS, restore
from .rendering import SceneBridge, create_rgb_worker, render_cameras
from .points import DepthCloud


class RGBReplay:
    """按需恢复同一帧并缓存最多两帧，保留异步曝光与点云采样位置。"""
    def __init__(self,reader,settings,backend):
        from .collector import _state_attributes, world_cameras
        self.reader=reader
        self.backend=backend
        description=reader.description
        self.worker=create_rgb_worker(settings,backend)
        self.model=reader.world3d_render_model()
        if reader.world3d_render_upgrade:
            recorded=reader.file.attrs
            actual=_state_attributes(self.model)
            if (any(recorded.get(key)!=actual[key] for key in ('state_spec','nq','nv')) or
                    json.loads(recorded.get('state_layout','[]'))!=json.loads(actual['state_layout'])):
                raise ValueError('旧 3DWS 回合的物理状态布局与重编译场景不一致')
        self.data=mujoco.MjData(self.model)
        self.fields={name:getattr(self.model,name).copy() for name in MODEL_FIELDS}
        self.constants_changed=False
        self.scene=SceneBridge(self.worker,self.model,settings) if self.worker is not None else None
        self.cameras=world_cameras(self.model,settings,description['task'],description['entities'])
        point=description['task'].get('point_cloud',{'mode':'geometry'})
        self.cloud=None
        if point['mode']=='depth':
            recorded=reader.cfg['world3d']
            self.cloud=DepthCloud(description['task']['workspace'],recorded['point_spacing_m'],
                                  recorded['max_points'],point['cameras'])
        self.cache=OrderedDict()

    def _restore(self,frame):
        for name,baseline in self.fields.items():
            getattr(self.model,name)[:]=baseline
        patches=self.reader.patches(frame['index'])
        restore(self.model,frame,patches,self.data,self.constants_changed)
        self.constants_changed=any(name.startswith('body_') or name=='geom_size'
                                   for patch in patches for name in patch)
        actual=self.cameras.calibration(self.data)
        saved=frame['calibration']
        fields=('K','camera_to_world_R','camera_to_world_t','width','height','near','far')
        if set(actual)!=set(saved) or any(
                not np.allclose(saved[name][key],calibration[key],rtol=0,atol=1e-9)
                for name,calibration in actual.items() for key in fields):
            raise ValueError(f"源帧 {frame['source_index']} 的相机标定与恢复状态不一致")
        return saved

    def replace(self,frame,paths):
        """生成指定相机数组；点云重着色必须与原档采样坐标相符。"""
        paths={path for path in paths if path.rsplit('/',1)[0] in self.cameras.cameras or
               (path=='point_cloud/color' and self.cloud is not None)}
        if not paths:
            return {}
        index=frame['index']
        cached=self.cache.setdefault(index,{})
        self.cache.move_to_end(index)
        while len(self.cache)>2:
            self.cache.popitem(last=False)
        missing=paths-cached.keys()
        if missing:
            sample_cloud='point_cloud/color' in missing
            names={path.rsplit('/',1)[0] for path in missing if path.rsplit('/',1)[0] in self.cameras.cameras}
            modalities={path.rsplit('/',1)[1] for path in missing if path.rsplit('/',1)[0] in names}
            if 'depth_valid' in modalities:
                modalities.add('depth')
            if sample_cloud:
                names.update(self.cloud.camera_names)
                modalities.update(('rgb','depth'))
            names=[name for name in self.cameras.cameras if name in names]
            calibration=self._restore(frame)
            rendered=render_cameras(self.cameras,self.scene,self.data,names,modalities,calibration)
            if sample_cloud:
                xyz,color=self.cloud.sample(rendered,calibration)
                original=self.reader.modality(index,'point_cloud/xyz')
                if (original is None or original.shape!=xyz.shape or
                        not np.allclose(original,xyz,rtol=0,atol=1e-5)):
                    raise ValueError(f"源帧 {frame['source_index']} 的深度点云与恢复的采样位置不一致")
                cached['point_cloud/color']=color
            cached.update(rendered)
        return {path:cached[path] for path in paths if path in cached}

    @property
    def attributes(self):
        """记录实际后端与渲染设置；OpenGL 沿用原有元信息格式。"""
        return self.worker.attributes if self.worker is not None else {}

    @property
    def version(self):
        return self.worker.version if self.worker is not None else mujoco.__version__

    def close(self):
        try:
            self.cameras.close()
        finally:
            if self.worker is not None:
                self.worker.close()
