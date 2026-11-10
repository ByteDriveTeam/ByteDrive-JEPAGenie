"""保存自包含紧凑数值导出包，复用静态基准并提供按帧读取。

模块: data/array_archive.py
依赖: h5py, numpy, config, data.array_codec, 标准库
读取配置: storage.numeric_export（写入时传入；读取使用文件内精度）
对外接口: ArrayArchiveWriter, ArrayArchiveReader
说明: 原始回合格式不变；离散 RGB 使用数值包版本 2，读取兼容旧版本 1。
"""

from collections import OrderedDict
from copy import deepcopy
import hashlib
import json
import struct

import h5py
import numpy as np
from config import project_path

from .array_codec import encode_array,decode_array,quantize


class ArrayArchiveWriter:
    """逐帧写入；失败保留 partial，完整关闭后原子发布，拒绝覆盖。"""
    def __init__(self,path,settings,description=None):
        self.path=project_path(path)
        self.partial=self.path.with_suffix('.partial.h5')
        self.settings=deepcopy(settings)
        self.original_bytes=0
        if self.path.exists() or self.partial.exists():
            raise FileExistsError(f'拒绝覆盖数值导出包: {self.path}')
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.file=h5py.File(self.partial,'x')
        version=2 if self.settings.get('rgb_bits',8) < 8 else 1
        self.file.attrs.update(array_archive_version=version,completed=False,settings=json.dumps(self.settings))
        self.file.create_dataset('description',data=json.dumps(description or {},ensure_ascii=False,allow_nan=False),dtype=h5py.string_dtype('utf-8'))
        self.file.create_group('frames');self.file.create_group('baselines')

    def _baseline(self,depth):
        step=self.settings['depth_step_m']
        result=quantize(depth,step)
        if result is None:
            return None,None
        quantized,_=result
        key=hashlib.sha256(struct.pack('<d',step)+str(quantized.shape).encode()+quantized.tobytes()).hexdigest()
        path='baselines/'+key
        if path not in self.file:
            packet=encode_array(quantized,level=self.settings['compression_level'])
            self.file.create_dataset(path,data=np.frombuffer(packet,np.uint8))
        return key,quantized

    def write(self,index,arrays,physics,metadata,baselines=None):
        """保存一帧；RGB 按位宽量化，标签/物理/力值均无损。"""
        group=self.file.create_group(f'frames/{index:08d}')
        group.create_dataset('metadata',data=json.dumps(metadata,ensure_ascii=False,allow_nan=False),dtype=h5py.string_dtype('utf-8'))
        for category,values in (('arrays',arrays),('physics',physics)):
            for name,array in values.items():
                step=None;baseline=None;baseline_id=None
                if category == 'arrays' and name.endswith('/depth'):
                    step=self.settings['depth_step_m']
                    if baselines and name in baselines:
                        baseline_id,baseline=self._baseline(baselines[name])
                elif category == 'arrays' and name.endswith('/flow'):
                    step=self.settings['flow_step_px']
                bits=self.settings.get('rgb_bits',8) if category == 'arrays' and name.endswith('/rgb') else None
                packet=encode_array(array,step,baseline,baseline_id,self.settings['compression_level'],rgb_bits=bits)
                group.create_dataset(category+'/'+name,data=np.frombuffer(packet,np.uint8))
                self.original_bytes+=np.asarray(array).nbytes

    def __enter__(self):
        return self

    def __exit__(self,kind,value,trace):
        try:
            self.file.attrs.update(completed=kind is None,original_array_bytes=self.original_bytes)
            self.file.flush()
        finally:
            self.file.close()
        if kind is None:
            self.partial.replace(self.path)


class ArrayArchiveReader:
    """按源帧号随机读取原形状数值，无需 MuJoCo 或原回合资产。"""
    def __init__(self,path):
        self.file=h5py.File(project_path(path),'r')
        try:
            if self.file.attrs.get('array_archive_version') not in (1,2) or not self.file.attrs.get('completed',False):
                raise ValueError('数值包未完成或版本不受支持')
            self.indices=[int(key) for key in sorted(self.file['frames'])]
            self.settings=json.loads(self.file.attrs['settings'])
            self.description=json.loads(self.file['description'].asstr()[()]) if 'description' in self.file else {}
            self._baselines=OrderedDict()
        except BaseException:
            self.file.close();raise

    def _baseline(self,key):
        if key not in self._baselines:
            self._baselines[key]=decode_array(self.file['baselines/'+key][:])
        self._baselines.move_to_end(key)
        while len(self._baselines)>2:
            self._baselines.popitem(last=False)
        return self._baselines[key]

    def array(self,index,name):
        """按源帧号和原模态名返回 ndarray，例如 overhead/depth。"""
        return decode_array(self.file[f'frames/{index:08d}/arrays/{name}'][:],self._baseline)

    def physics(self,index,name):
        """读取无损 state/qacc/qacc_warmstart/bodies/contacts。"""
        return decode_array(self.file[f'frames/{index:08d}/physics/{name}'][:])

    def metadata(self,index):
        """返回当前帧事件、动作、标定、来源和光流配对。"""
        return json.loads(self.file[f'frames/{index:08d}/metadata'].asstr()[()])

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
