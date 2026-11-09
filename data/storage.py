"""使用 HDF5 分块压缩保存快照，并共享内容寻址的完整模型资产包。

模块: data/storage.py
依赖: h5py, numpy, mujoco, 标准库
读取配置: storage
对外接口: EpisodeWriter, EpisodeReader, save_bundle, SCHEMA_VERSION
"""

import hashlib
import io
import json
from pathlib import Path
import platform
import zipfile
import h5py
import numpy as np
import mujoco
from src.physics import CONTACT_WIDTH
from .checks import validate_frame

SCHEMA_VERSION = 1


def _json(value):
    return json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def save_bundle(root,spec,model):
    """共享保存 XML、原始资产和精确编译模型；返回 SHA256 标识。"""
    buffer = np.empty(mujoco.mj_sizeModel(model),np.uint8)
    mujoco.mj_saveModel(model,None,buffer)
    description = _json(spec.description()).encode('utf-8')
    entries = {'scene.xml':spec.xml.encode('utf-8'),'model.mjb':buffer.tobytes(),'description.json':description}
    for name,content in spec.assets.items():
        asset_path = Path(name)
        if asset_path.is_absolute() or '..' in asset_path.parts:
            raise ValueError(f'资产名称必须是安全相对路径: {name}')
        entries['resources/'+name.replace('\\','/')] = content
    digest = hashlib.sha256()
    for name,content in sorted(entries.items()):
        digest.update(name.encode()); digest.update(b'\x00'); digest.update(len(content).to_bytes(8,'little')); digest.update(content)
    key = digest.hexdigest()
    assets = Path(root)/'assets'; assets.mkdir(parents=True,exist_ok=True)
    path = assets/(key+'.zip')
    if not path.exists():
        temporary = path.with_suffix('.partial')
        with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
            for name,content in entries.items():
                archive.writestr(name,content)
        temporary.replace(path)
    return key


class EpisodeWriter:
    """仅单写者；每次提交完整帧后才增加 committed_frames。"""
    def __init__(self,path,cfg,bundle_id,spec,seed):
        self.path = Path(path)
        self.partial = self.path.with_suffix('.partial.h5')
        self.path.parent.mkdir(parents=True,exist_ok=True)
        if self.path.exists() or self.partial.exists():
            raise FileExistsError(f'拒绝覆盖回合: {self.path}')
        self.file = h5py.File(self.partial,'x')
        self.cfg = cfg
        self.entity_count=len(spec.entities)
        self.filters = {'compression':cfg['storage']['compression'],'shuffle':True,'fletcher32':True}
        if self.filters['compression'] == 'gzip':
            self.filters['compression_opts'] = cfg['storage']['compression_level']
        self.file.attrs.update(schema_version=SCHEMA_VERSION,bundle_id=bundle_id,
                               config=_json(cfg),entities=_json(spec.entities),entity_order=_json(list(spec.entities)),
                               seed=seed,mujoco_version=mujoco.__version__,python_version=platform.python_version(),
                               completed=False,committed_frames=0,status='recording',
                               acceleration_semantics='isolated_forward_at_state_time',
                               cartesian_acceleration='world_inertial_kinematic_gravity_offset_removed',
                               body_columns='com_xyz,quat_wxyz,linear_velocity_xyz,angular_velocity_xyz,linear_acceleration_xyz,angular_acceleration_xyz')
        self.file.create_group('frames'); self.file.create_group('modalities')
        self.file.create_dataset('contacts',shape=(0,CONTACT_WIDTH),maxshape=(None,CONTACT_WIDTH),dtype='f8',chunks=(256,CONTACT_WIDTH),**self.filters)
        self.file.create_dataset('contact_offsets',data=np.array([0],np.int64),maxshape=(None,),chunks=True,**self.filters)
        self.count = 0

    def _append(self,path,value):
        value = np.asarray(value)
        if path not in self.file:
            # 零自由度模型的空 qacc 也允许序列化，不能创建零宽 chunk。
            if value.size == 0:
                self.file.require_group('empty').attrs[path.replace('/','__')] = _json(list(value.shape))
                return
            if value.dtype.kind in 'UO':
                dataset = self.file.create_dataset(path,shape=(0,),maxshape=(None,),dtype=h5py.string_dtype('utf-8'),chunks=True)
            else:
                shape = value.shape
                dataset = self.file.create_dataset(path,shape=(0,*shape),maxshape=(None,*shape),dtype=value.dtype,
                                                   chunks=(1,*shape),**self.filters)
        dataset = self.file[path]
        index = dataset.shape[0]
        dataset.resize(index+1,axis=0)
        dataset[index] = value

    def append(self,frame,modalities,patch,diagnostics,calibration,event):
        """原子语义提交一帧；异常时 committed_frames 不覆盖未完整帧。"""
        validate_frame(frame,self.entity_count,CONTACT_WIDTH)
        for key in ('time','state','qacc','qacc_warmstart','bodies'):
            self._append('frames/'+key,frame[key])
        for key,value in [('action',frame['action']),('terminal',frame['terminal']),
                          ('patch',_json(patch)),('diagnostics',_json(diagnostics)),
                          ('calibration',_json(calibration)),('event',_json(event))]:
            self._append('frames/'+key,value)
        contacts = self.file['contacts']; offset = contacts.shape[0]
        contacts.resize(offset+len(frame['contacts']),axis=0)
        contacts[offset:] = frame['contacts']
        self._append('contact_offsets',offset+len(frame['contacts']))
        for name,value in modalities.items():
            self._append('modalities/'+name+'/values',value)
            self._append('modalities/'+name+'/frame_index',np.int64(self.count))
        self.count += 1
        if self.count % self.cfg['storage']['flush_every'] == 0:
            self.file.flush()
            self.file.attrs['committed_frames'] = self.count
            self.file.flush()

    def finish(self,status,metrics=None):
        """关闭成功回合并原子发布最终名称。"""
        self.file.attrs.update(committed_frames=self.count,completed=True,status=status,metrics=_json(metrics or {}))
        self.file.flush(); self.file.close()
        self.partial.replace(self.path)

    def abort(self,message):
        """保留可读的已提交前缀，显式记录异常。"""
        if self.file.id.valid:
            self.file.attrs.update(committed_frames=self.count,completed=False,status='error',error=str(message))
            self.file.flush(); self.file.close()


class EpisodeReader:
    """从完整或可读的 partial 回合读取已提交帧，不执行任何动作重放。"""
    def __init__(self,path):
        self.path = Path(path).resolve()
        self.file = h5py.File(self.path,'r')
        try:
            if self.file.attrs.get('schema_version') != SCHEMA_VERSION:
                raise ValueError('不支持的数据格式版本')
            self.cfg = json.loads(self.file.attrs['config'])
            self.entity_order = json.loads(self.file.attrs['entity_order'])
            self.bundle_id = self.file.attrs['bundle_id']
            if len(self.bundle_id) != 64 or any(c not in '0123456789abcdef' for c in self.bundle_id):
                raise ValueError('无效资产包 ID')
            bundle = self.path.parent/'assets'/(self.bundle_id+'.zip')
            if not bundle.is_file():
                raise FileNotFoundError(f'缺失场景资产包: {bundle}')
            with zipfile.ZipFile(bundle) as archive:
                digest=hashlib.sha256()
                for name in sorted(archive.namelist()):
                    content=archive.read(name)
                    digest.update(name.encode()); digest.update(b'\x00'); digest.update(len(content).to_bytes(8,'little')); digest.update(content)
                if digest.hexdigest() != self.bundle_id:
                    raise ValueError('资产包内容哈希与回合记录不符')
                self.model_bytes = archive.read('model.mjb')
                self.description = json.loads(archive.read('description.json'))
            if self.file.attrs['mujoco_version'] != mujoco.__version__:
                raise ValueError('精确回放要求与采集相同的 MuJoCo 版本')
            self.length = int(self.file.attrs['committed_frames'])
            if len(self.file['contact_offsets']) < self.length+1:
                raise ValueError('接触索引损坏或帧未完整提交')
        except BaseException:
            self.file.close(); raise

    def model(self):
        """从资产包中的 MJB 恢复原始模型；不需要原场景插件。"""
        return mujoco.MjModel.from_binary_path('model.mjb',assets={'model.mjb':self.model_bytes})

    def frame(self,index):
        """返回原始帧数组及 JSON 属性，负索引按 Python 规则处理。"""
        if index < 0:
            index += self.length
        if not 0 <= index < self.length:
            raise IndexError(index)
        result = {}
        for key in ('time','state','qacc','qacc_warmstart','bodies','terminal'):
            path = 'frames/'+key
            if path in self.file:
                result[key] = self.file[path][index]
            else:
                shape = json.loads(self.file['empty'].attrs[path.replace('/','__')])
                result[key] = np.empty(shape,np.float64)
        result['action'] = self.file['frames/action'].asstr()[index]
        for key in ('patch','diagnostics','calibration','event'):
            result[key] = json.loads(self.file['frames/'+key].asstr()[index])
        lo,hi = self.file['contact_offsets'][index:index+2]
        result['contacts'] = self.file['contacts'][lo:hi]
        return result

    def patches(self,index):
        """随机访问时合并从起始到当前帧的最新模型属性。"""
        merged = {}
        for value in self.file['frames/patch'].asstr()[:index+1]:
            merged.update(json.loads(value))
        return [merged]

    def modality(self,index,name):
        """存在该帧该模态时返回数组，否则返回 None。"""
        path = 'modalities/'+name
        if path not in self.file:
            return None
        indices = self.file[path+'/frame_index'][:]
        found = np.searchsorted(indices,index)
        return self.file[path+'/values'][found] if found < len(indices) and indices[found] == index else None

    def modality_names(self):
        """列出实际记录的模态路径。"""
        names = []
        self.file['modalities'].visititems(lambda name,obj: names.append(name[:-7]) if isinstance(obj,h5py.Dataset) and name.endswith('/values') else None)
        return names

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
