"""在线采集统一紧凑回合，并兼容读取旧版无损 HDF5。

模块: data/storage.py
依赖: h5py, numpy, mujoco, data.array_archive, 标准库
读取配置: storage
对外接口: EpisodeWriter, EpisodeReader, save_bundle, SCHEMA_VERSION, frame_metadata, frame_physics
"""

import hashlib
from bisect import bisect_right
from copy import deepcopy
from functools import partial
import io
import json
from pathlib import Path
import platform
import zipfile
import uuid
import h5py
import numpy as np
import mujoco
from src.physics import CONTACT_WIDTH
from .array_archive import DeferredValues
from .checks import validate_frame

SCHEMA_VERSION = 2


def _json(value):
    return json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def _bundle_contents(spec,model):
    buffer = np.empty(mujoco.mj_sizeModel(model),np.uint8)
    mujoco.mj_saveModel(model,None,buffer)
    description = _json(spec.description()).encode('utf-8')
    entries = {'scene.xml':spec.xml.encode('utf-8'),'model.mjb':memoryview(buffer),'description.json':description}
    for name,content in spec.assets.items():
        asset_path = Path(name)
        if asset_path.is_absolute() or '..' in asset_path.parts:
            raise ValueError(f'资产名称必须是安全相对路径: {name}')
        entries['resources/'+name.replace('\\','/')] = content
    digest = hashlib.sha256()
    for name,content in sorted(entries.items()):
        digest.update(name.encode()); digest.update(b'\x00'); digest.update(len(content).to_bytes(8,'little')); digest.update(content)
    return digest.hexdigest(),entries


def _write_bundle(target,entries):
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for name,content in entries.items():
            archive.writestr(name,content)


def _bundle_bytes(entries):
    with io.BytesIO() as target:
        _write_bundle(target,entries)
        return target.getvalue()


def save_bundle(root,spec,model):
    """共享保存 XML、原始资产和精确编译模型；返回 SHA256 标识。"""
    key,entries=_bundle_contents(spec,model)
    assets = Path(root)/'assets'; assets.mkdir(parents=True,exist_ok=True)
    path = assets/(key+'.zip')
    if not path.exists():
        temporary = path.with_suffix('.'+uuid.uuid4().hex+'.partial')
        try:
            _write_bundle(temporary,entries)
            if not path.exists():
                try:
                    temporary.replace(path)
                except OSError:
                    if not path.is_file():
                        raise
                    # 另一进程已发布相同内容地址的完整包，Windows 读句柄可能禁止替换。
        finally:
            temporary.unlink(missing_ok=True)
    return key


def frame_metadata(frame,calibration,sources,diagnostics,flow_pair=None):
    """统一帧元数据；来源可不同，字段和物理约定相同。"""
    return {'time':float(frame['time']),'action':frame['action'],'terminal':bool(frame['terminal']),
            'event':frame.get('event',{}),'patch':frame.get('patch',{}),'calibration':calibration,
            'sources':sources,'force_diagnostics':diagnostics,'flow_pair':flow_pair}


def frame_physics(frame):
    """选择归档物理数组，保留紧凑回合的延迟载荷。"""
    names=('state','qacc','qacc_warmstart','bodies','contacts')
    return frame.subset(names) if isinstance(frame,DeferredValues) else {name:frame[name] for name in names}


class EpisodeWriter:
    """在线采集适配器；与离线合成共用 ArrayArchiveWriter 编码。"""
    def __init__(self,path,cfg,bundle_id,spec,seed,*,encode_during_capture=False):
        from config import load_export_config
        from .array_archive import ArrayArchiveWriter
        self.path=Path(path)
        self.partial=self.path.with_suffix('.partial.h5')
        self.cfg=cfg
        self.entity_count=len(spec.entities)
        self.count=0
        self.closed=False
        self._needs_bundle=bundle_id is None
        effective=load_export_config(cfg)
        settings=effective['storage']['numeric_export']
        attributes=dict(schema_version=SCHEMA_VERSION,bundle_id=bundle_id,
                        config=_json(cfg),entities=_json(spec.entities),entity_order=_json(list(spec.entities)),
                        seed=seed,mujoco_version=mujoco.__version__,python_version=platform.python_version(),
                        status='recording',acceleration_semantics='isolated_forward_at_state_time',
                        cartesian_acceleration='world_inertial_kinematic_gravity_offset_removed',
                        body_columns='com_xyz,quat_wxyz,linear_velocity_xyz,angular_velocity_xyz,linear_acceleration_xyz,angular_acceleration_xyz')
        bundle=(self.path.parent/'assets'/(bundle_id+'.zip')).read_bytes() if bundle_id else None
        if bundle_id is None and cfg['storage'].get('write_mode','episode') != 'episode':
            raise ValueError('延迟绑定资产需要整回合内存模式')
        if bundle_id is None:
            attributes.pop('bundle_id')
        self.archive=ArrayArchiveWriter(self.path,settings,spec.description(),attributes,bundle,
                                       cfg['storage'].get('write_mode','episode'),cfg['storage']['flush_every'],
                                       effective['storage']['encoding_workers'],
                                       encode_during_capture=encode_during_capture)

    @property
    def file(self):
        return self.archive.file

    def set_attributes(self,**values):
        """注册公共回合头，兼容缓冲和流式写入。"""
        self.archive.set_attributes(**values)

    def attach_bundle(self, spec, model):
        """冻结自包含回合的场景资产，在发布回合时压缩。"""
        if not self._needs_bundle or self.closed:
            raise RuntimeError('仅可为开放的延迟资产回合绑定一次资产')
        key,entries=_bundle_contents(spec,model)
        self.archive.asset_bundle=partial(_bundle_bytes,entries)
        self.set_attributes(bundle_id=key)
        self._needs_bundle=False

    def discard(self):
        """释放未发布回合，不生成档案或 partial。"""
        self.archive.discard()
        self.closed=True

    def append(self,frame,modalities,patch,diagnostics,calibration,event,baselines=None):
        """提交精确状态与模态，使用统一紧凑回合格式。"""
        if self.closed:
            raise RuntimeError('回合已经关闭，禁止继续 append')
        validate_frame(frame,self.entity_count,CONTACT_WIDTH)
        metadata=frame_metadata(frame,calibration,{name:'recorded' for name in modalities},diagnostics)
        metadata.update(patch=patch,event=event)
        self.archive.write(self.count,modalities,frame_physics(frame),metadata,baselines)
        self.count+=1

    def add_modalities(self,index,arrays,flow_pair=None):
        """补齐需要下一帧才能计算的光流，使用相同编码与掩码。"""
        self.archive.add_arrays(index,arrays,{'sources':dict.fromkeys(arrays,'recorded'),'flow_pair':flow_pair})

    def finish(self,status,metrics=None):
        """结束回合并统一编码、压缩、原子发布。"""
        if self.closed:
            raise RuntimeError('回合已经关闭')
        if self._needs_bundle:
            raise RuntimeError('发布前必须绑定场景资产')
        self.set_attributes(status=status,metrics=_json(metrics or {}))
        try:
            self.archive.__exit__(None,None,None)
        finally:
            self.closed=True

    def abort(self,message):
        """可捕获异常保存统一格式的未完成前缀。"""
        if self.closed:
            return
        self.set_attributes(status='error',error=str(message))
        try:
            self.archive.__exit__(RuntimeError,message,None)
        finally:
            self.closed=True


class EpisodeReader:
    """从完整或可读的 partial 回合读取已提交帧，不执行任何动作重放。"""
    def __init__(self,path):
        self.path = Path(path).resolve()
        self.file = h5py.File(self.path,'r')
        try:
            self.compact=self.file.attrs.get('array_archive_version') == 3
            if self.file.attrs.get('schema_version') not in (1,SCHEMA_VERSION):
                raise ValueError('不支持的数据格式版本')
            if 'bundle_id' not in self.file.attrs and 'source_bundle' in self.file.attrs:
                raise ValueError('输入是派生重建文件；请使用原始回合路径，导出时可通过 --derived 指定此缓存')
            self.cfg = json.loads(self.file.attrs['config'])
            self.entity_order = json.loads(self.file.attrs['entity_order'])
            self.bundle_id = self.file.attrs['bundle_id']
            if len(self.bundle_id) != 64 or any(c not in '0123456789abcdef' for c in self.bundle_id):
                raise ValueError('无效资产包 ID')
            bundle = self.path.parent/'assets'/(self.bundle_id+'.zip')
            if 'assets/bundle' in self.file:
                self.bundle_bytes=self.file['assets/bundle'][:].tobytes()
            elif bundle.is_file():
                self.bundle_bytes=bundle.read_bytes()
            else:
                raise FileNotFoundError(f'缺失场景资产包: {bundle}')
            with zipfile.ZipFile(io.BytesIO(self.bundle_bytes)) as archive:
                digest=hashlib.sha256()
                scene={}
                for name in sorted(archive.namelist()):
                    content=archive.read(name)
                    digest.update(name.encode()); digest.update(b'\x00'); digest.update(len(content).to_bytes(8,'little')); digest.update(content)
                    if name in ('model.mjb','description.json'):
                        scene[name]=content
                if digest.hexdigest() != self.bundle_id:
                    raise ValueError('资产包内容哈希与回合记录不符')
                self.model_bytes=scene['model.mjb']
                self.description=json.loads(scene['description.json'])
            self.mujoco_version=self.file.attrs['mujoco_version']
            self.length = int(self.file.attrs['committed_frames'])
            self.archive=None
            if self.compact:
                from .array_archive import ArrayArchiveReader
                self.archive=ArrayArchiveReader(self.path,allow_partial=True)
                self.source_indices=self.archive.indices
                self.length=len(self.source_indices)
            else:
                self.source_indices=list(range(self.length))
            if not self.compact and len(self.file['contact_offsets']) < self.length+1:
                raise ValueError('接触索引损坏或帧未完整提交')
            self._datasets = {}
            self._modality_indices = {}
            self._patch_cursor = -1
            self._patch_indices = []
            self._patch_values = []
            self._merged_patch = {}
        except BaseException:
            if getattr(self,'archive',None) is not None:
                self.archive.close()
            self.file.close(); raise

    def model(self):
        """同版本加载 MJB；跨版本用原场景重编译并核对积分状态布局。"""
        if self.mujoco_version==mujoco.__version__:
            return mujoco.MjModel.from_binary_path('model.mjb',assets={'model.mjb':self.model_bytes})
        from src.physics import state_attributes
        with zipfile.ZipFile(io.BytesIO(self.bundle_bytes)) as bundle:
            assets={name.removeprefix('resources/'):bundle.read(name)
                    for name in bundle.namelist() if name.startswith('resources/')}
            model=mujoco.MjModel.from_xml_string(bundle.read('scene.xml').decode('utf-8'),assets)
        actual=state_attributes(model)
        recorded=self.file.attrs
        def populated(layout):
            return [(entry['name'],entry['offset'],entry['size']) for entry in json.loads(layout) if entry['size']]
        if (any(recorded.get(key)!=actual[key] for key in ('nq','nv')) or
                populated(recorded.get('state_layout','[]'))!=populated(actual['state_layout'])):
            raise ValueError('归档积分状态布局与重编译场景不一致')
        return model

    def _dataset(self, path):
        if path not in self._datasets:
            self._datasets[path] = self.file[path] if path in self.file else None
        return self._datasets[path]

    def _index(self, index):
        if index < 0:
            index += self.length
        if not 0 <= index < self.length:
            raise IndexError(index)
        return index

    def frame(self,index,*,lazy=False):
        """返回原始帧数组及 JSON 属性，负索引按 Python 规则处理。"""
        index = self._index(index)
        if self.compact:
            source=self.source_indices[index]
            metadata=self.archive.metadata(source)
            result={name:self.archive.physics(source,name,lazy=lazy) for name in ('state','qacc','qacc_warmstart','bodies','contacts')}
            result.update(time=metadata['time'],action=metadata['action'],terminal=metadata['terminal'],
                          patch=metadata['patch'],event=metadata['event'],calibration=metadata['calibration'],
                          diagnostics=metadata['force_diagnostics'],index=index,source_index=source)
            if lazy:
                return DeferredValues(result)
            return result
        result = {}
        for key in ('time','state','qacc','qacc_warmstart','bodies','terminal'):
            path = 'frames/'+key
            dataset = self._dataset(path)
            if dataset is not None:
                result[key] = dataset[index]
            else:
                shape = json.loads(self.file['empty'].attrs[path.replace('/','__')])
                result[key] = np.empty(shape,np.float64)
        result['action'] = self._dataset('frames/action').asstr()[index]
        for key in ('patch','diagnostics','calibration','event'):
            result[key] = json.loads(self._dataset('frames/'+key).asstr()[index])
        lo,hi = self._dataset('contact_offsets')[index:index+2]
        result['contacts'] = self._dataset('contacts')[lo:hi]
        result['index'] = index
        return result

    def patches(self,index):
        """随机访问时合并从起始到当前帧的最新模型属性。"""
        index = self._index(index)
        if index > self._patch_cursor:
            values=([_json(self.archive.metadata(self.source_indices[i])['patch']) for i in range(self._patch_cursor+1,index+1)]
                    if self.compact else self._dataset('frames/patch').asstr()[self._patch_cursor+1:index+1])
            for position, value in enumerate(values, self._patch_cursor+1):
                patch = json.loads(value)
                if patch:
                    self._merged_patch.update(patch)
                    self._patch_indices.append(position)
                    self._patch_values.append(self._merged_patch.copy())
            self._patch_cursor = index
        found = bisect_right(self._patch_indices, index)-1
        return [deepcopy(self._patch_values[found])] if found >= 0 else [{}]

    def modality(self,index,name,*,lazy=False):
        """存在该帧该模态时返回数组，否则返回 None。"""
        index = self._index(index)
        if self.compact:
            source=self.source_indices[index]
            return self.archive.array(source,name,missing_ok=True,lazy=lazy)
        path = 'modalities/'+name
        dataset = self._dataset(path+'/values')
        if dataset is None:
            return None
        if name not in self._modality_indices:
            self._modality_indices[name] = self._dataset(path+'/frame_index')[:]
        indices = self._modality_indices[name]
        found = np.searchsorted(indices,index)
        return dataset[found] if found < len(indices) and indices[found] == index else None

    def modality_names(self):
        """列出实际记录的模态路径。"""
        if self.compact:
            return self.archive.array_names()
        names = []
        self.file['modalities'].visititems(lambda name,obj: names.append(name[:-7]) if isinstance(obj,h5py.Dataset) and name.endswith('/values') else None)
        return names

    def close(self):
        if getattr(self,'archive',None) is not None:
            self.archive.close()
        self.file.close()

    def archive_context(self,cfg=None):
        """返回统一写入器所需的原始场景头和内嵌资产，离线输出与在线一致。"""
        attributes={key:value for key,value in self.file.attrs.items() if key not in
                    ('array_archive_version','settings','original_array_bytes','completed','committed_frames',
                     'parameters','source','source_bundle','source_bytes','source_mtime_ns','source_frames','cache_version')}
        attributes.update(schema_version=SCHEMA_VERSION,config=_json(cfg or self.cfg))
        return {'description':self.description,'attributes':attributes,'asset_bundle':self.bundle_bytes}

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
