"""复用已存模态/恢复状态，按需补齐几何与基准并归档同格式回合。

模块: src/reconstruction/resolver.py
依赖: data, src.physics, src.scene, src.sensors, h5py, numpy, 标准库
读取配置: cameras, scene.hide_target, force, modalities, storage.numeric_export, storage.encoding_workers,
          world3d, export.world3d_rgb_backend
对外接口: FrameResolver, reconstruct
"""

from copy import deepcopy
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
import mujoco
from data import EpisodeReader,ArrayArchiveWriter,frame_metadata,canonical_array
from data.array_archive import DeferredValues
from data.array_codec import prepare_array
from config import target_is_hidden
from src.physics import restore,MODEL_FIELDS
from src.scene import SurfaceSpec
from src.sensors import CameraSuite,ForceEstimator
from .cache import DerivedCache, source_identity, matches_source

_WORLD3D_ALIASES={'rgb':('rgb',),'depth':('depth','depth_valid'),
                  'seg':('seg_class','seg_instance'),'seg_semantic':('seg_class',),
                  'seg_instance':('seg_instance',)}


class FrameResolver:
    """请求参数不变则优先读原值；相机/力参数变化生成新派生结果。"""
    def __init__(self,reader,cfg=None,derived_paths=None,*,world3d_blender=False,world3d_rgb_backend=None):
        self.reader=reader
        self.cfg=deepcopy(cfg or reader.cfg)
        selection=(world3d_rgb_backend if world3d_rgb_backend is not None else 'blender' if world3d_blender else
                   (cfg or {}).get('export',{}).get('world3d_rgb_backend','recorded'))
        self.cfg['export']['world3d_rgb_backend']=selection
        from config import load_export_config
        effective=load_export_config(self.cfg)
        self.numeric=effective['storage']['numeric_export']
        self.encoding_workers=effective['storage']['encoding_workers']
        self._model=self._cameras=self._estimator=None
        self._data=None
        self._constants_changed = False
        self._restored_frame=None
        self._prepared_baselines=None
        self.camera_parameters_compatible=self.cfg['cameras'] == reader.cfg['cameras']
        self.camera_compatible=(self.camera_parameters_compatible and
                                target_is_hidden(self.cfg) == target_is_hidden(reader.cfg))
        self.force_compatible=self.cfg['force'] == reader.cfg['force'] and all(
            self.cfg['modalities'][name]['resolution'] == reader.cfg['modalities'][name]['resolution'] for name in ('cube_force','table_force'))
        self.surfaces=[SurfaceSpec(**value) for value in reader.description['surfaces']]
        for surface in self.surfaces:
            if surface.modality!='finger_contact':
                surface.resolution=self.cfg['modalities'][surface.modality]['resolution']
        self.cache = DerivedCache(reader, self.cfg, derived_paths)
        self._last_frame = None
        self._flow_resolver=None
        self.flow_pair=None
        self._geometry_frames=OrderedDict()
        self._lazy=False
        self.world3d=reader.file.attrs.get('pipeline')=='world3d'
        self.world3d_rgb_backend=(self.cfg['export'].get('world3d_rgb_backend','recorded') if self.world3d else 'recorded')
        self.world3d_blender=self.world3d_rgb_backend=='blender'
        self._rgb_settings=effective.get('world3d')
        self._rgb_backend=(self._rgb_settings.get('rgb_backend','opengl') if self.world3d_rgb_backend=='recorded'
                           else self.world3d_rgb_backend) if self.world3d else None
        self._rgb_replay=None
        self._cached_rgb_attributes={}
        self.rgb_used=False
        self._world3d_names=None

    @staticmethod
    def _matches_world3d(path,name):
        return path==name or path.startswith(name+'/') or path.rsplit('/',1)[-1] in _WORLD3D_ALIASES.get(name,())

    def world3d_modality_names(self,names=None):
        """列出 3D 回合可显示的记录路径，兼容从非曝光帧开头的派生子集。"""
        if self._world3d_names is None:
            indices=self.reader.source_indices
            sparse=indices[0]!=0 or indices[-1]!=self.reader.length-1
            self._world3d_names=(self.reader.modality_names() if sparse or 'source_bundle' in self.reader.file.attrs
                                 else self.reader.archive.array_names(indices[0]))
        available=self._world3d_names
        if names is None:
            return available
        unsupported=[name for name in names if not any(self._matches_world3d(path,name) for path in available)]
        if unsupported:
            available=self._world3d_names=self.reader.modality_names()
            unsupported=[name for name in unsupported if not any(self._matches_world3d(path,name) for path in available)]
        if unsupported:
            cameras=self.reader.description['task'].get('cameras',self._rgb_settings['cameras'])
            available=sorted(set(available)|{name+'/'+suffix for name in cameras
                for suffix in ('rgb','depth','depth_valid','seg_class','seg_instance','seg_geom')})
            unsupported=[name for name in unsupported if not any(self._matches_world3d(path,name) for path in available)]
            if unsupported:
                raise ValueError(f'3D 回合没有记录且无法重建这些模态: {unsupported}')
        return [path for path in available if any(self._matches_world3d(path,name) for name in names)]

    def _recorded_world3d(self,index,names,lazy):
        """转存已采样点云、连续动作及各相机的异步观测。"""
        frame=self.reader.frame(index,lazy=True)
        self._last_frame=frame
        self.calibration=frame['calibration']
        self.flow_pair=None
        available=self.reader.archive.array_names(frame['source_index'])
        if names is not None:
            selected=set(self.world3d_modality_names(names)) & set(available)
            cameras=self.reader.description['task'].get('cameras',self._rgb_settings['cameras'])
            for name,camera in cameras.items():
                if frame['source_index']%camera['every'] and not frame['terminal']:
                    continue
                for suffix in ('rgb','depth','depth_valid','seg_class','seg_instance','seg_geom'):
                    path=name+'/'+suffix
                    if any(self._matches_world3d(path,item) for item in names):
                        selected.add(path)
            available=sorted(selected)
        values=DeferredValues() if lazy else {}
        sources={}
        needed=set()
        force_rgb=self.world3d_rgb_backend!='recorded'
        for path in available:
            value=self.reader.modality(index,path,lazy=lazy)
            replace=force_rgb and (path.endswith('/rgb') or path=='point_cloud/color')
            cached=self.cache.read(index,path,lazy=lazy) if replace or value is None else None
            if cached is not None:
                values[path]=cached[0]
                sources[path]='cache'
                if path.endswith('/rgb'):
                    self.rgb_used=True
                    self._cached_rgb_attributes=self.cache.rgb_attributes(self._rgb_backend)
                continue
            if value is not None:
                values[path]=value
                sources[path]='recorded'
            if replace or value is None:
                needed.add(path)
        if needed:
            replacements=self._rgb_replacements(frame,needed)
            values.update(replacements)
            sources.update({path:self._rgb_backend if path.endswith('/rgb') or path=='point_cloud/color' else 'opengl'
                            for path in replacements})
        return values,sources,frame['diagnostics']

    def _rgb_replacements(self,frame,paths):
        if self._rgb_replay is None:
            from src.world3d.replay import RGBReplay
            self._rgb_replay=RGBReplay(self.reader,self._rgb_settings,self._rgb_backend)
        values=self._rgb_replay.replace(frame,paths)
        self.rgb_used |= any(path.endswith('/rgb') or path=='point_cloud/color' for path in values)
        return values

    def world3d_display_modality(self,index,path):
        """查找预览持帧的数组，抽帧时仍使用当前选定的 RGB 来源。"""
        value=self.reader.modality(index,path)
        if value is None:
            cached=self.cache.read(index,path)
            if cached is not None:
                if path.endswith('/rgb'):
                    self.rgb_used=True
                    self._cached_rgb_attributes=self.cache.rgb_attributes(self._rgb_backend)
                return cached[0]
            camera=path.rsplit('/',1)[0]
            settings=self.reader.description['task'].get('cameras',self._rgb_settings['cameras'])
            if camera in settings:
                frame=self.reader.frame(index,lazy=True)
                if frame['source_index']%settings[camera]['every']==0 or frame['terminal']:
                    return self._rgb_replacements(frame,(path,)).get(path)
            return None
        if value is not None and self.world3d_rgb_backend!='recorded' and (path.endswith('/rgb') or path=='point_cloud/color'):
            cached=self.cache.read(index,path)
            if cached is not None:
                return cached[0]
            return self._rgb_replacements(self.reader.frame(index,lazy=True),(path,)).get(path,value)
        return value

    @property
    def rgb_attributes(self):
        actual=self._rgb_replay.attributes if self._rgb_replay is not None else {}
        return actual or self._cached_rgb_attributes

    @property
    def rgb_backend(self):
        """本次按需生成数组所选的 RGB 后端。"""
        return self._rgb_backend

    @property
    def blender_attributes(self):
        return self.rgb_attributes if self.world3d_blender else {}

    def _ensure_runtime(self):
        """只有缺失模态或显式访问仿真资源时才创建模型、网格与工作区。"""
        if self._model is not None:
            return
        model=self.reader.model()
        base_fields={name:getattr(model,name).copy() for name in MODEL_FIELDS}
        data=mujoco.MjData(model)
        # 用户改变相机姿态时，只在派生模型上修改；原始资产不变。
        if not self.camera_parameters_compatible:
            from src.scene import camera_frame
            for name,camera in self.cfg['cameras'].items():
                cid=model.camera(name).id
                model.cam_pos[cid]=camera['position']
                mujoco.mju_mat2Quat(model.cam_quat[cid],camera_frame(camera['position'],camera['lookat'],camera['up']).ravel())
                model.cam_fovy[cid]=camera['fovy']
        model.vis.global_.offwidth=max(c['width'] for c in self.cfg['cameras'].values())
        model.vis.global_.offheight=max(c['height'] for c in self.cfg['cameras'].values())
        cameras=CameraSuite(model,self.cfg['cameras'],self.reader.description['entities'],hide_target=target_is_hidden(self.cfg))
        self._model,self._data,self._base_fields=model,data,base_fields
        self._cameras=cameras

    @property
    def model(self):
        self._ensure_runtime();return self._model

    @property
    def cameras(self):
        self._ensure_runtime();return self._cameras

    @property
    def estimator(self):
        self._ensure_runtime()
        if self._estimator is None:
            self._estimator=ForceEstimator(self.model,self.surfaces,self.cfg['force'],self.reader.description.get('sampler_plugin'))
        return self._estimator

    @property
    def last_frame(self):
        if not self._lazy and isinstance(self._last_frame,DeferredValues):
            self._last_frame=self._last_frame.materialize()
        return self._last_frame

    def resolve(self,index,names=None,*,prepare_baselines=False,lazy=False):
        """返回数组、逐数组来源、力诊断；names 默认请求全部相机和力模态。"""
        if self.world3d:
            self._lazy=lazy
            return self._recorded_world3d(index,names,lazy)
        wanted=set(['rgb','depth','flow','seg','cube_force','table_force'] if names is None else names)
        if 'seg' in wanted:
            wanted.remove('seg')
            wanted.update(('seg_semantic', 'seg_instance'))
        if 'seg_class' in wanted:
            wanted.remove('seg_class')
            wanted.add('seg_semantic')
        unknown = wanted - {'rgb','depth','flow','seg_semantic','seg_instance','cube_force','table_force'}
        if unknown:
            raise ValueError(f'未知重建模态: {sorted(unknown)}')
        self._lazy=lazy
        frame=self.reader.frame(index,lazy=True)
        self._prepared_baselines=None
        self._last_frame = frame
        index = frame['index']
        self.calibration=frame['calibration']
        arrays,sources=DeferredValues() if lazy else {},{}
        diagnostics=frame['diagnostics'].copy()

        def read_existing(name, original_compatible):
            stored=None
            if original_compatible:
                stored=self.reader.modality(index,name,lazy=lazy)
            if stored is not None:
                arrays[name] = stored
                sources[name] = 'recorded'
                return True
            cached = self.cache.read(index,name,lazy=lazy)
            if cached is not None:
                arrays[name], metadata = cached
                sources[name] = 'cached'
                diagnostics.update(metadata['diagnostics'])
                self.calibration = metadata['calibration']
                return True
            return False
        missing_camera=set(); missing_force=set()
        self.flow_pair=None
        for modality in wanted & {'rgb','depth','seg_semantic','seg_instance'}:
            suffixes={'rgb':['rgb'],'depth':['depth','depth_valid'],
                      'seg_semantic':['seg_class'],'seg_instance':['seg_instance']}[modality]
            for camera in self.cfg['cameras']:
                for suffix in suffixes:
                    name=f'{camera}/{suffix}'
                    if not read_existing(name, self.camera_compatible):
                        missing_camera.add(modality)
        for surface in self.surfaces:
            if surface.modality not in wanted:
                continue
            name='force/'+surface.name
            if not read_existing(name, self.force_compatible):
                missing_force.add(surface.modality)
        if missing_camera or missing_force:
            data=self._restore_frame(frame)
            self.calibration=self.cameras.calibration(data)
            if missing_camera:
                render_names=missing_camera.copy()
                if 'flow' in wanted:
                    render_names.update(('depth','seg_geom'))
                cached_geometry=self._geometry_frames.get(index)
                raw=cached_geometry['arrays'] if cached_geometry else None
                generated=self.cameras.render(data,render_names,geometry=raw)
                if 'flow' in wanted and cached_geometry is None:
                    self._remember_geometry(index,self.cameras.geometry(data,generated,
                        index=frame.get('source_index',index),time=frame['time']))
                for name,value in generated.items():
                    suffix=name.rsplit('/',1)[-1]
                    if suffix == 'seg_geom' or (suffix.startswith('depth') and 'depth' not in missing_camera):
                        continue
                    if name not in arrays:
                        if self.reader.compact:
                            value=(prepare_array if lazy else canonical_array)(name,value,self.numeric)
                        arrays[name]=value; sources[name]='reconstructed'
            if missing_force:
                generated,generated_diagnostics=self.estimator.estimate(data,frame['contacts'],missing_force)
                diagnostics.update(generated_diagnostics)
                for name,value in generated.items():
                    if name not in arrays:
                        arrays[name]=value; sources[name]='reconstructed'
        if prepare_baselines and any(name.endswith('/depth') for name in arrays):
            # 在光流读取相邻几何、改变当前恢复状态前准备归档需要的基准。
            self._prepared_baselines=(index,tuple(self.numeric['baseline_classes']),
                self.cameras.depth_baselines(self._restore_frame(frame),self.numeric['baseline_classes']))
        if 'flow' in wanted:
            from .flow import FlowResolver
            if self._flow_resolver is None:
                self._flow_resolver=FlowResolver(self)
            generated,pair=self._flow_resolver.resolve(index,frame)
            self.flow_pair={key:value for key,value in pair.items() if key != 'calibration'}
            self.calibration=pair['calibration']
            for name,value in generated.items():
                origin=self._flow_resolver.sources[name]
                if self.reader.compact and origin == 'geometry':
                    value=(prepare_array if lazy else canonical_array)(name,value,self.numeric)
                arrays[name]=value;sources[name]='reconstructed' if origin == 'geometry' else origin
        if self.reader.compact and not self.calibration:
            self.calibration=frame['calibration']
        return arrays,sources,diagnostics

    def _restore_frame(self, frame):
        """从基线恢复精确几何状态，缓存命中时也可用于相邻帧投影。"""
        self._ensure_runtime()
        if self._restored_frame is frame:
            return self._data
        for field in MODEL_FIELDS:
            getattr(self.model,field)[:] = self._base_fields[field]
        patches = self.reader.patches(frame['index'])
        data=restore(self.model,frame,patches,self._data,self._constants_changed)
        self._constants_changed = any(name.startswith('body_') or name == 'geom_size'
                                      for patch in patches for name in patch)
        if not self.camera_parameters_compatible:
            from src.scene import camera_frame
            for name,camera in self.cfg['cameras'].items():
                cid=self.model.camera(name).id
                self.model.cam_pos[cid]=camera['position']
                mujoco.mju_mat2Quat(self.model.cam_quat[cid],camera_frame(camera['position'],camera['lookat'],camera['up']).ravel())
                self.model.cam_fovy[cid]=camera['fovy']
            mujoco.mj_fwdPosition(self.model,data)
        self._restored_frame=frame
        return data

    def geometry(self, index):
        """返回深度、几何 ID、几何姿态与相机标定的独立快照，供光流投影。"""
        if index < 0:
            index+=self.reader.length
        if index in self._geometry_frames:
            self._geometry_frames.move_to_end(index)
            return self._geometry_frames[index]
        frame=self._last_frame if self._last_frame is not None and self._last_frame['index'] == index else self.reader.frame(index,lazy=True)
        data=self._restore_frame(frame)
        result=self.cameras.geometry(data,index=frame.get('source_index',frame['index']),time=float(frame['time']))
        self._remember_geometry(index,result)
        return result

    def _remember_geometry(self,index,geometry):
        self._geometry_frames[index]=geometry
        self._geometry_frames.move_to_end(index)
        while len(self._geometry_frames)>2:
            self._geometry_frames.popitem(last=False)

    def depth_baselines(self,index,class_names):
        """在原帧或显式相机覆盖下生成桌面/挡板基准，不移动任何真实实体。"""
        index=index+self.reader.length if index < 0 else index
        if self._prepared_baselines is not None and self._prepared_baselines[:2] == (index,tuple(class_names)):
            return self._prepared_baselines[2]
        frame=self._last_frame if self._last_frame is not None and self._last_frame['index'] == index else self.reader.frame(index,lazy=True)
        data=self._restore_frame(frame)
        return self.cameras.depth_baselines(data,class_names)

    def scene_patch(self,index):
        """为独立输出保留累计场景变化和本次显式相机覆盖。"""
        patch={}
        for value in self.reader.patches(index):
            patch.update(value)
        if not self.camera_parameters_compatible:
            frame=self._last_frame if self._last_frame is not None and self._last_frame['index'] == index else self.reader.frame(index,lazy=True)
            self._restore_frame(frame)
            for field in ('cam_pos','cam_quat','cam_fovy'):
                patch[field]=getattr(self.model,field).tolist()
        return patch

    def close(self):
        if self._rgb_replay is not None:
            self._rgb_replay.close()
        if self._cameras is not None:
            self._cameras.close()
        self.cache.close()
        self._geometry_frames.clear()
        if self._flow_resolver is not None:
            self._flow_resolver.frames.clear()
            self._flow_resolver.projections.clear()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()


def reconstruct(path,output=None,cfg=None,names=None,indices=None,*,rgb_backend=None):
    """向独立 HDF5 派生文件写结果；参数指纹区分不同相机与估计器。"""
    requested=rgb_backend or (cfg or {}).get('export',{}).get('world3d_rgb_backend','recorded')
    with EpisodeReader(path,allow_world3d_render_upgrade=requested!='recorded') as reader:
        from config import load_export_config
        effective=load_export_config(reader.cfg,cfg) if cfg is not None else None
        if requested!='recorded' and reader.file.attrs.get('pipeline')!='world3d':
            raise ValueError('RGB 后端重渲染只支持 3DWS 回合')
        with FrameResolver(reader,effective,world3d_rgb_backend=requested) as resolver:
            return _reconstruct(reader,resolver,path,output,names,indices)


def _reconstruct(reader,resolver,path,output,names,indices):
    """统一写入重建结果；真实渲染后补充后端、设备及设置元信息。"""
    signature=json.dumps({'config':resolver.cfg,'names':names,'indices':indices},sort_keys=True,separators=(',',':'))
    key=hashlib.sha256(signature.encode()).hexdigest()[:16]
    target=Path(output) if output else Path(path).with_name(Path(path).stem+'.derived-'+key+'.h5')
    if target.resolve() == Path(path).resolve():
        raise ValueError('派生输出不能覆盖原始回合')
    if target.exists():
        with h5py.File(target, 'r') as existing:
            if matches_source(existing, reader) and existing.attrs.get('parameters') == signature:
                return target
        raise FileExistsError(f'目标已存在但不匹配当前源记录或参数: {target}')
    target.parent.mkdir(parents=True,exist_ok=True)
    from config import load_export_config
    numeric=load_export_config(resolver.cfg)['storage']['numeric_export']
    context=reader.archive_context(resolver.cfg)
    context['attributes'].update(parameters=signature,**source_identity(reader))
    with ArrayArchiveWriter(target,numeric,**context,encoding_workers=resolver.encoding_workers) as out:
        copy_packets=(out.can_copy_from(reader.archive) and resolver.camera_compatible and resolver.force_compatible)
        selected=range(reader.length) if indices is None else indices
        for index in selected:
            arrays,sources,diag=resolver.resolve(index,names,prepare_baselines=not copy_packets,lazy=True)
            frame=resolver.last_frame
            metadata=frame_metadata(frame,resolver.calibration,sources,diag,resolver.flow_pair)
            metadata['patch']=resolver.scene_patch(frame['index'])
            if copy_packets and set(sources.values()) <= {'recorded'}:
                out.write_encoded(frame.get('source_index',frame['index']),reader.archive,arrays,metadata)
            else:
                baselines=(resolver.depth_baselines(index,numeric['baseline_classes'])
                           if not resolver.world3d and out.needs_baselines(arrays) else None)
                names_physics=('state','qacc','qacc_warmstart','bodies','contacts')
                physics=frame.subset(names_physics) if isinstance(frame,DeferredValues) else {name:frame[name] for name in names_physics}
                out.write(frame.get('source_index',frame['index']),arrays,physics,metadata,baselines)
        if resolver.rgb_used:
            out.set_attributes(rgb_backend=resolver.rgb_backend,render_mujoco_version=mujoco.__version__,
                               **resolver.rgb_attributes)
    return target
