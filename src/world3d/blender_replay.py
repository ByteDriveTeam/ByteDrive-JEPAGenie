"""从已录制的 3DWS 状态生成 Blender RGB 和对应的深度点云颜色。"""

from collections import OrderedDict
import json

import mujoco
import numpy as np

from src.physics import MODEL_FIELDS, restore
from .blender import BlenderScene, BlenderWorker, render_blender_cameras
from .collector import POINT_COLOR, POINT_POS, _state_attributes, world_cameras
from .points import DepthCloud


class BlenderReplay:
    def __init__(self,reader,settings):
        self.reader=reader
        description=reader.description
        self.worker=BlenderWorker(settings['blender_dir'],settings.get('blender_gpu_backend','auto'))
        self.model=reader.world3d_render_model()
        if reader.world3d_render_upgrade:
            self._verify_layout()
        self.data=mujoco.MjData(self.model)
        self.fields={name:getattr(self.model,name).copy() for name in MODEL_FIELDS}
        self.constants_changed=False
        self.scene=BlenderScene(self.worker,self.model,settings)
        self.cameras=world_cameras(self.model,settings,description['task'],description['entities'])
        point=description['task'].get('point_cloud',{'mode':'geometry'})
        self.cloud=None
        if point['mode']=='depth':
            recorded=reader.cfg['world3d']
            self.cloud=DepthCloud(description['task']['workspace'],recorded['point_spacing_m'],
                                  recorded['max_points'],point['cameras'])
        self.cache=OrderedDict()

    def _verify_layout(self):
        recorded=self.reader.file.attrs
        actual=_state_attributes(self.model)
        if (any(recorded.get(key)!=actual[key] for key in ('state_spec','nq','nv')) or
                json.loads(recorded.get('state_layout','[]'))!=json.loads(actual['state_layout'])):
            raise ValueError('旧 3DWS 回合的物理状态布局与重编译场景不一致')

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
        paths={path for path in paths if path.endswith('/rgb') or (path==POINT_COLOR and self.cloud is not None)}
        if not paths:
            return {}
        index=frame['index']
        cached=self.cache.setdefault(index,{})
        self.cache.move_to_end(index)
        while len(self.cache)>2:
            self.cache.popitem(last=False)
        missing=paths-cached.keys()
        if not missing:
            return {path:cached[path] for path in paths}
        sample_cloud=POINT_COLOR in missing
        names={path.rsplit('/',1)[0] for path in missing if path.endswith('/rgb')}
        if sample_cloud:
            names.update(self.cloud.camera_names)
        cameras=[name for name in self.cameras.cameras if name in names]
        calibration=self._restore(frame)
        rendered=render_blender_cameras(self.cameras,self.scene,self.data,cameras,
                                        {'rgb','depth'} if sample_cloud else {'rgb'},calibration)
        if sample_cloud:
            xyz,color=self.cloud.sample(rendered,calibration)
            original=self.reader.modality(index,POINT_POS)
            if (original is None or original.shape!=xyz.shape or
                    not np.allclose(original,xyz,rtol=0,atol=1e-5)):
                raise ValueError(f"源帧 {frame['source_index']} 的深度点云与恢复的采样位置不一致")
            cached[POINT_COLOR]=color
        cached.update((path,value) for path,value in rendered.items() if path.endswith('/rgb'))
        return {path:cached[path] for path in paths}

    @property
    def version(self):
        return self.worker.version

    def close(self):
        try:
            self.cameras.close()
        finally:
            self.worker.close()
