"""统一紧凑回合读写、载荷复用、采集期间的有界内存编码和帧回填。

模块: data/array_archive.py
依赖: h5py, numpy, config, data.array_codec, data.hdf5_io, 标准库
读取配置: storage.numeric_export、write_mode、encoding_workers（写入时传入；旧设置缺少编码方式时补中央默认；读取使用文件内精度）
对外接口: ArrayArchiveWriter, ArrayArchiveReader, DeferredValues, StoredArray
说明: 在线采集和离线合成共用数值包版本 3，读取兼容旧版本 1/2。
"""

from collections import OrderedDict,deque
from collections.abc import MutableMapping
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import struct
import time

import h5py
import numpy as np
from config import project_path

from .array_codec import PreparedArray,encode_array,decode_array,inspect_packet,quantize
from .hdf5_io import save_memory_hdf5


@dataclass(frozen=True)
class _EncodedArray:
    """归档拥有的已校验载荷；与调用方可变 ndarray 明确区分。"""
    packet: bytes
    nbytes: int


@dataclass(frozen=True)
class StoredArray:
    """内部只读数组引用；不解码即可移交归档载荷。"""
    reader: object
    index: int
    name: str
    category: str = 'arrays'

    def decode(self):
        return (self.reader.physics(self.index,self.name) if self.category == 'physics' else
                self.reader.array(self.index,self.name))

    def prepare(self):
        packet=self.reader.file[f'frames/{self.index:08d}/{self.category}/{self.name}'][:]
        return decode_array(packet,self.reader._baseline,prepared=True)


class DeferredValues(MutableMapping):
    """显式延迟模式的只读数值视图；普通读取接口仍返回原有 dict/ndarray。"""
    def __init__(self,values=()):
        self._values=dict(values)
        self._decoded={}

    def __getitem__(self,key):
        value=self._values[key]
        if isinstance(value,(StoredArray,PreparedArray)):
            if key not in self._decoded:
                decoded=value.decode();decoded.flags.writeable=False
                self._decoded[key]=decoded
            return self._decoded[key]
        return value

    def __setitem__(self,key,value):
        self._values[key]=value;self._decoded.pop(key,None)

    def __delitem__(self,key):
        del self._values[key];self._decoded.pop(key,None)

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def __contains__(self,key):
        return key in self._values

    def raw_items(self):
        return self._values.items()

    def subset(self,names):
        return DeferredValues((name,self._values[name]) for name in names)

    def materialize(self):
        """公共完整帧访问保持普通 dict 和可写数组，与默认读取契约一致。"""
        return {key:value.copy() if isinstance(value,np.ndarray) else value for key,value in self.items()}


class ArrayArchiveWriter:
    """在线/离线统一紧凑写入器；支持整回合缓冲和同格式流式写入。"""
    def __init__(self,path,settings,description=None,attributes=None,asset_bundle=None,write_mode='episode',flush_every=None,encoding_workers=None,*,encode_during_capture=False):
        self.path=project_path(path)
        self.partial=self.path.with_suffix('.partial.h5')
        self.settings=deepcopy(settings)
        if any(key not in self.settings for key in ('depth_encoding','flow_encoding')):
            from config import load_config
            defaults=load_config()['storage']['numeric_export']
            for key in ('depth_encoding','flow_encoding'):
                self.settings.setdefault(key,defaults[key])
        self.original_bytes=0
        self._pending=[]
        self._pending_positions={}
        self._indices=set()
        self._raw_baselines={}
        self._encoded_baselines={}
        self._copied_baselines={}
        self.closed=False
        self.file=None
        self.attributes=deepcopy(attributes or {})
        self.asset_bundle=asset_bundle
        self.write_mode=write_mode
        self.flush_every=flush_every
        # 线程数只由调用方传入；不指定时无需创建线程池。
        self.encoding_workers=encoding_workers
        self.encode_during_capture=encode_during_capture and write_mode=='episode'
        self._capture_pending=deque()
        self._executor=None
        if self.path.exists() or self.partial.exists():
            raise FileExistsError(f'拒绝覆盖数值导出包: {self.path}')
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.description=deepcopy(description or {})
        if self.write_mode == 'stream':
            self._open_file()

    def _open_file(self):
        if self.path.exists():
            raise FileExistsError(f'拒绝覆盖数值导出包: {self.path}')
        if self.partial.exists():
            raise FileExistsError(f'拒绝覆盖数值导出包: {self.partial}')
        if callable(self.asset_bundle):
            self.asset_bundle=self.asset_bundle()
        # 批量扩容内存镜像，发布时只提取已使用的字节。
        self.file=(h5py.File(self.partial,'x') if self.write_mode == 'stream' else
                   h5py.File(str(self.partial),'w',driver='core',backing_store=False,block_size=4*1024**2))
        self.file.attrs.update(self.attributes)
        if 'config' in self.file.attrs:
            cfg=json.loads(self.file.attrs['config'])
            cfg['storage']['numeric_export']=deepcopy(self.settings)
            self.file.attrs['config']=json.dumps(cfg,ensure_ascii=False,allow_nan=False)
        self.file.attrs.update(array_archive_version=3,completed=False,committed_frames=0,settings=json.dumps(self.settings))
        self.file.create_dataset('description',data=json.dumps(self.description,ensure_ascii=False,allow_nan=False),dtype=h5py.string_dtype('utf-8'))
        self.file.create_group('frames');self.file.create_group('baselines')
        if self.asset_bundle is not None:
            self.file.create_dataset('assets/bundle',data=np.frombuffer(self.asset_bundle,np.uint8))

    def set_attributes(self,**values):
        """注册公共回合头；缓冲和流式使用相同属性。"""
        self.attributes.update(values)
        if self.file is not None:
            self.file.attrs.update(values)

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
        """复制一帧；episode 模式收尾才编码，stream 模式立即写入相同结构。"""
        if self.closed:
            raise RuntimeError('数值包已经关闭')
        if index in self._indices:
            raise ValueError(f'重复源帧号: {index}')
        references={}
        for name,baseline in (baselines or {}).items():
            baseline=np.asarray(baseline)
            key=hashlib.sha256(str(baseline.shape).encode()+baseline.dtype.str.encode()+baseline.tobytes()).hexdigest()
            if key not in self._raw_baselines:
                self._raw_baselines[key]=baseline.copy()
            references[name]=key
        def own(values):
            result={}
            for name,value in values.raw_items() if isinstance(values,DeferredValues) else values.items():
                if isinstance(value,StoredArray):
                    if self.can_copy_from(value.reader,value.name,value.category):
                        value=self._copy_packet(value,references)
                    else:
                        value=value.prepare()
                result[name]=(value if isinstance(value,_EncodedArray) else value.copy() if
                              isinstance(value,PreparedArray) else np.array(value,copy=True))
            return result
        copied_arrays=own(arrays)
        copied_physics=own(physics)
        metadata_json=json.dumps(metadata,ensure_ascii=False,allow_nan=False)
        size=sum(value.nbytes for values in (copied_arrays,copied_physics) for value in values.values())
        self._queue_frame(index,copied_arrays,copied_physics,metadata_json,references,size)

    def can_copy_from(self,source,name=None,category='arrays'):
        """仅复用精度、表示、压缩等设置完全相同的包；format 只控制导出产物。"""
        if source is None or source.file.attrs.get('array_archive_version') != 3:
            return False
        if name is None:
            relevant=lambda settings:{key:value for key,value in settings.items() if key != 'format'}
            return relevant(source.settings) == relevant(self.settings)
        keys=['compression_level']
        if category == 'arrays':
            if name.endswith('/rgb'):
                keys+=['rgb_bits']
            elif name.endswith('/depth'):
                keys+=['depth_step_m','depth_encoding','baseline_classes']
            elif name.endswith('/flow'):
                keys+=['flow_step_px','flow_encoding']
        return all(source.settings.get(key) == self.settings.get(key) for key in keys)

    def needs_baselines(self,arrays):
        """只有需要重新编码的深度才生成基准，缓存载荷自带其基准引用。"""
        items=arrays.raw_items() if isinstance(arrays,DeferredValues) else arrays.items()
        return any(name.endswith('/depth') and not (isinstance(value,StoredArray) and
                   self.can_copy_from(value.reader,name)) for name,value in items)

    def write_encoded(self,index,source,names,metadata):
        """拥有并复用已存模态、无损物理和引用基准；元数据仍按当前选择生成。"""
        if not self.can_copy_from(source):
            raise ValueError('编码载荷设置不匹配，必须重新编码')
        if self.closed or index in self._indices:
            raise ValueError('无法写入已关闭或重复帧')
        values={'arrays':{},'physics':{}};baselines={};size=0
        for category,selected in (('arrays',names),('physics',('state','qacc','qacc_warmstart','bodies','contacts'))):
            for name in selected:
                value=self._copy_packet(StoredArray(source,index,name,category),baselines)
                values[category][name]=value;size+=value.nbytes
        self._queue_frame(index,values['arrays'],values['physics'],
                          json.dumps(metadata,ensure_ascii=False,allow_nan=False),baselines,size)

    def _copy_packet(self,value,baselines):
        source,index,name,category=value.reader,value.index,value.name,value.category
        packet=source.file[f'frames/{index:08d}/{category}/{name}'][:].tobytes()
        header,_=inspect_packet(packet)
        count=int(np.prod(header['shape'],dtype=np.int64))*np.dtype(header['dtype']).itemsize
        key=header.get('baseline')
        if key is not None:
            if key not in self._copied_baselines:
                baseline=source.file['baselines/'+key][:].tobytes()
                inspect_packet(baseline)
                self._copied_baselines[key]=baseline
            baselines[key]=self._copied_baselines[key]
        return _EncodedArray(packet,count)

    def _queue_frame(self,index,arrays,physics,metadata_json,baselines,size):
        """接收已拥有的数组或载荷，统一处理缓冲、帧序号及流式提交点。"""
        entry=(index,arrays,physics,metadata_json,baselines)
        if self.write_mode == 'stream':
            self._write_frame(*entry)
        else:
            position=len(self._pending)
            self._pending_positions[index]=position
            if self.encode_during_capture and not baselines:
                workers=self.encoding_workers or 1
                if workers==1:
                    self._pending.append(self._encode_buffered_frame(*entry))
                else:
                    if self._executor is None:
                        self._executor=ThreadPoolExecutor(max_workers=workers,thread_name_prefix='array-encode')
                    self._capture_pending.append((position,self._executor.submit(self._encode_buffered_frame,*entry)))
                    self._pending.append(None)
                    if len(self._capture_pending)>=2*workers:
                        self._collect_buffered_frame()
            else:
                self._pending.append(entry)
        self._indices.add(index)
        self.original_bytes+=size
        if self.write_mode == 'stream' and self.flush_every and len(self._indices)%self.flush_every == 0:
            self.file.flush();self.file.attrs['committed_frames']=len(self._indices);self.file.flush()

    def add_arrays(self,index,arrays,metadata_updates=None):
        """为已提交帧补入数组及其来源，保留已记录数组的来源。"""
        if self.closed or index not in self._indices:
            raise ValueError('无法补齐未提交或已关闭的帧')
        copied={name:np.array(value,copy=True) for name,value in arrays.items()}

        def updated_metadata(text):
            metadata=json.loads(text)
            updates=dict(metadata_updates or {})
            if 'sources' in updates:
                updates['sources']={**metadata.get('sources',{}),**updates['sources']}
            metadata.update(updates)
            return json.dumps(metadata,ensure_ascii=False,allow_nan=False)

        if self.write_mode == 'episode':
            position=self._pending_positions[index]
            while self._pending[position] is None:
                self._collect_buffered_frame()
            frame_index,values,physics,metadata,baselines=self._pending[position]
            if values.keys() & copied.keys():
                raise ValueError('模态已存在，拒绝覆盖')
            metadata=updated_metadata(metadata)
            values.update(copied)
            self._pending[position]=(frame_index,values,physics,metadata,baselines)
        else:
            group=self.file[f'frames/{index:08d}']
            metadata=updated_metadata(group['metadata'].asstr()[()])
            for name,value in copied.items():
                self._encode_dataset(group,'arrays',name,value,{})
            group['metadata'][()]=metadata
        self.original_bytes+=sum(value.nbytes for value in copied.values())

    def _write_frame(self,index,arrays,physics,metadata_json,baselines):
        """用共享编码器压缩一帧，写入已打开的同一 HDF5 文件。"""
        jobs=self._prepare_jobs(arrays,physics,baselines)
        self._commit_frame(index,metadata_json,self._encode_jobs(jobs))

    def _encode_buffered_frame(self,index,arrays,physics,metadata,baselines):
        """把独立帧压成内存载荷，采集过程中不打开 HDF5。"""
        jobs=self._prepare_jobs(arrays,physics,baselines)
        packed={'arrays':{},'physics':{}}
        for path,packet in self._encode_jobs(jobs):
            category,name=path.split('/',1)
            packed[category][name]=_EncodedArray(packet,len(packet))
        return index,packed['arrays'],packed['physics'],metadata,baselines

    def _collect_buffered_frame(self):
        position,future=self._capture_pending.popleft()
        self._pending[position]=future.result()

    def _stop_encoder(self):
        if self._executor is not None:
            self._executor.shutdown(wait=True,cancel_futures=True)
            self._executor=None
        self._capture_pending.clear()

    def _prepare_jobs(self,arrays,physics,baselines):
        """HDF5 基准只在拥有文件的线程准备；每帧合并成一个编码任务。"""
        # 串行和跨进程导出以相同路径顺序建包，避免哈希迭代顺序改变 HDF5 分配。
        for key,packet in sorted(baselines.items()):
            if isinstance(packet,bytes) and 'baselines/'+key not in self.file:
                self.file.create_dataset('baselines/'+key,data=np.frombuffer(packet,np.uint8))
        jobs=[]
        for category,values in (('arrays',arrays),('physics',physics)):
            for name,array in sorted(values.items()):
                arguments=None if isinstance(array,_EncodedArray) else self._encoding_arguments(category,name,baselines)
                jobs.append((category+'/'+name,array,arguments))
        return jobs

    @staticmethod
    def _encode_jobs(jobs):
        """纯 CPU 工作，不读取文件；物理小数组与图像一起按帧调度。"""
        return [(path,array.packet if arguments is None else encode_array(array,*arguments))
                for path,array,arguments in jobs]

    def _commit_frame(self,index,metadata_json,packets):
        group=self.file.create_group(f'frames/{index:08d}')
        group.create_dataset('metadata',data=metadata_json,dtype=h5py.string_dtype('utf-8'))
        parents={}
        for path,packet in packets:
            parent,_,name=path.rpartition('/')
            if parent not in parents:
                parents[parent]=group.require_group(parent)
            parents[parent].create_dataset(name,data=np.frombuffer(packet,np.uint8))

    def _encode_dataset(self,group,category,name,array,baselines):
        packet=encode_array(array,*self._encoding_arguments(category,name,baselines))
        group.create_dataset(category+'/'+name,data=np.frombuffer(packet,np.uint8))

    def _encoding_arguments(self,category,name,baselines):
        """基准和 HDF5 操作由回合写入线程准备，编码线程只处理独立数组。"""
        step=None;baseline=None;baseline_id=None;encoding='runs'
        if category == 'arrays' and name.endswith('/depth'):
            step=self.settings['depth_step_m']
            encoding=self.settings['depth_encoding']
            if baselines and name in baselines:
                key=baselines[name]
                previous=self._encoded_baselines.get(name)
                if previous is None or previous[0] != key:
                    previous=(key,self._baseline(self._raw_baselines[key]))
                    self._encoded_baselines[name]=previous
                baseline_id,baseline=previous[1]
        elif category == 'arrays' and name.endswith('/flow'):
            step=self.settings['flow_step_px']
            encoding=self.settings['flow_encoding']
        bits=self.settings.get('rgb_bits',8) if category == 'arrays' and name.endswith('/rgb') else None
        return step,baseline,baseline_id,self.settings['compression_level'],bits,encoding

    def __enter__(self):
        return self

    def discard(self):
        """释放尚未写盘的回合缓冲。"""
        if self.closed or self.file is not None:
            raise RuntimeError('仅支持丢弃尚未打开 HDF5 的回合')
        self._stop_encoder()
        self._pending.clear()
        self._pending_positions.clear()
        self._raw_baselines.clear()
        self._encoded_baselines.clear()
        self._copied_baselines.clear()
        self._indices.clear()
        self.asset_bundle=None
        self.closed=True

    def __exit__(self,kind,value,trace):
        started=time.perf_counter()
        try:
            if self.encode_during_capture:
                while self._capture_pending:
                    self._collect_buffered_frame()
                self._stop_encoder()
            if self.file is None:
                self._open_file()
            if (self.write_mode=='episode' and not self.encode_during_capture and
                    self.encoding_workers is not None and self.encoding_workers>1):
                self._executor=ThreadPoolExecutor(max_workers=self.encoding_workers,thread_name_prefix='array-encode')
            pending=deque()
            def commit_one():
                position,index,metadata,future=pending.popleft()
                self._commit_frame(index,metadata,future.result())
                self._pending[position]=None
            for position,entry in enumerate(self._pending):
                if self._executor is None:
                    self._write_frame(*entry);self._pending[position]=None
                else:
                    index,arrays,physics,metadata,baselines=entry
                    future=self._executor.submit(self._encode_jobs,self._prepare_jobs(arrays,physics,baselines))
                    pending.append((position,index,metadata,future))
                    if len(pending) >= 2*self.encoding_workers:
                        commit_one()
            while pending:
                commit_one()
            self.file.attrs.update(completed=kind is None,committed_frames=len(self._indices),original_array_bytes=self.original_bytes)
            metrics=json.loads(self.file.attrs.get('metrics','{}'))
            metrics['storage_build_s']=time.perf_counter()-started
            self.file.attrs['metrics']=json.dumps(metrics)
            if self.write_mode == 'episode':
                save_memory_hdf5(self.file,self.partial)
            else:
                self.file.flush()
        finally:
            self._stop_encoder()
            if self.file is not None and self.file.id.valid:
                self.file.close()
            self._pending.clear();self._pending_positions.clear();self._raw_baselines.clear();self._encoded_baselines.clear()
            self._copied_baselines.clear();self.closed=True
        if kind is None:
            if self.path.exists():
                raise FileExistsError(f'拒绝覆盖数值导出包: {self.path}')
            self.partial.replace(self.path)


class ArrayArchiveReader:
    """按源帧号读取统一包或旧数值包；解码不依赖 MuJoCo。"""
    def __init__(self,path,allow_partial=False):
        self.file=h5py.File(project_path(path),'r')
        try:
            if self.file.attrs.get('array_archive_version') not in (1,2,3) or (not allow_partial and not self.file.attrs.get('completed',False)):
                raise ValueError('数值包未完成或版本不受支持')
            self.indices=[int(key) for key in sorted(self.file['frames'])]
            if allow_partial:
                self.indices=self.indices[:int(self.file.attrs.get('committed_frames',len(self.indices)))]
            self.index_set=set(self.indices)
            self.settings=json.loads(self.file.attrs['settings'])
            self.description=json.loads(self.file['description'].asstr()[()]) if 'description' in self.file else {}
            self._baselines=OrderedDict()
            self._metadata=OrderedDict()
        except BaseException:
            self.file.close();raise

    def _baseline(self,key):
        if key not in self._baselines:
            self._baselines[key]=decode_array(self.file['baselines/'+key][:])
        self._baselines.move_to_end(key)
        while len(self._baselines)>2:
            self._baselines.popitem(last=False)
        return self._baselines[key]

    def array(self,index,name,*,missing_ok=False,lazy=False):
        """按源帧号和原模态名返回 ndarray，例如 overhead/depth。"""
        path=f'frames/{index:08d}/arrays/{name}'
        dataset=self.file.get(path) if missing_ok else self.file[path]
        if lazy and dataset is not None:
            return StoredArray(self,index,name)
        return decode_array(dataset[:],self._baseline) if dataset is not None else None

    def physics(self,index,name,*,lazy=False):
        """读取无损 state/qacc/qacc_warmstart/bodies/contacts。"""
        return StoredArray(self,index,name,'physics') if lazy else decode_array(self.file[f'frames/{index:08d}/physics/{name}'][:])

    def metadata(self,index):
        """缓存最近两帧 JSON；返回独立副本，调用方修改不污染后续读取。"""
        if index not in self._metadata:
            self._metadata[index]=json.loads(self.file[f'frames/{index:08d}/metadata'].asstr()[()])
        self._metadata.move_to_end(index)
        while len(self._metadata)>2:
            self._metadata.popitem(last=False)
        return deepcopy(self._metadata[index])

    def array_names(self,index=None):
        """列出指定源帧或所有帧拥有的模态名称。"""
        names=set()
        for current in self.indices if index is None else [index]:
            path=f'frames/{current:08d}/arrays'
            if path in self.file:
                self.file[path].visititems(lambda name,obj:names.add(name) if isinstance(obj,h5py.Dataset) else None)
        return sorted(names)

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
