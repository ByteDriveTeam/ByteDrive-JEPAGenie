"""编码离散 RGB、基准深度残差、稀疏光流及无损数值数组。

模块: data/array_codec.py
依赖: numpy, zlib, json, struct
读取配置: 参数中的量化步长、RGB 位宽、固定编码方式和压缩等级
对外接口: encode_array, decode_array, inspect_packet, inspect_packet_header, quantize, canonical_array, prepare_array, PreparedArray
说明: 编码版本独立于原回合格式；量化越界回退无损，NaN 掩码独立保留。
"""

import json
import struct
import zlib
from functools import lru_cache
from dataclasses import dataclass

import numpy as np


@lru_cache(maxsize=8)
def _rgb_tables(bits):
    """8-bit 输入域有限，查表严格沿用原浮点舍入公式。"""
    values=np.arange(256,dtype=np.float64)
    levels=(1 << bits)-1
    codes=np.rint(values*levels/255).astype(np.uint8)
    restored=np.rint(values*255/levels).clip(0,255).astype(np.uint8)
    codes.flags.writeable=False;restored.flags.writeable=False
    return codes,restored


@dataclass(frozen=True)
class PreparedArray:
    """一次量化的内部结果；原 dtype/shape 不变，编码直接使用整数码。"""
    codes: np.ndarray
    dtype: np.dtype
    step: float | None = None
    rgb_bits: int | None = None
    finite: np.ndarray | None = None
    lossless: bool = False

    @property
    def shape(self):
        return self.codes.shape

    @property
    def nbytes(self):
        return self.codes.size*self.dtype.itemsize

    def decode(self):
        """只在消费者需要浮点/显示值时物化，和公共解析器的精度一致。"""
        if self.lossless:
            return self.codes.copy()
        if self.rgb_bits is not None:
            return _rgb_tables(self.rgb_bits)[1][self.codes]
        values=(self.codes.astype(np.float64)*self.step).astype(self.dtype)
        if self.finite is not None:
            values[~self.finite]=np.nan
        return values

    def copy(self):
        """隔离写入器所有权；紧凑整数缓存通常比 float32 原数组更小。"""
        return PreparedArray(self.codes.copy(),self.dtype,self.step,self.rgb_bits,
                             None if self.finite is None else self.finite.copy(),self.lossless)


def prepare_array(name,array,settings):
    """生成可直接编码的一次量化结果；Inf/越界仍使用原无损路径。"""
    if name.endswith('/rgb'):
        bits=settings.get('rgb_bits',8)
        if bits < 8:
            return PreparedArray(_rgb_tables(bits)[0][array],array.dtype,rgb_bits=bits)
    elif name.endswith('/depth') or name.endswith('/flow'):
        step=settings['depth_step_m'] if name.endswith('/depth') else settings['flow_step_px']
        result=quantize(array,step)
        if result is not None:
            values,finite=result
            return PreparedArray(values.astype(_integer_dtype(values)),array.dtype,step=step,
                                 finite=None if finite.all() else finite)
        return PreparedArray(np.asarray(array),array.dtype,step=step,lossless=True)
    return array


def quantize(array, step):
    """返回 int64 量化值和有限性；无法安全量化时返回 None，禁止截断溢出。"""
    values=np.asarray(array)
    if np.isinf(values).any():
        return None
    finite=np.isfinite(values)
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        scaled=np.rint(np.where(finite,values,0).astype(np.float64)/step)
    # 给有符号加减留余量，基准和实际深度的差也不会溢出。
    if not np.isfinite(scaled).all() or np.max(np.abs(scaled),initial=0) >= 2**61:
        return None
    with np.errstate(over='ignore',invalid='ignore'):
        restored=scaled*step
    if values.dtype.kind == 'f':
        limit=np.finfo(values.dtype).max
        if not np.isfinite(restored).all() or np.any(np.abs(restored)>limit):
            return None
    return scaled.astype(np.int64),finite


def _integer_dtype(values):
    low,high=int(values.min(initial=0)),int(values.max(initial=0))
    for dtype in ('<i1','<i2','<i4','<i8'):
        info=np.iinfo(dtype)
        if info.min <= low and high <= info.max:
            return np.dtype(dtype)


def _pack(header, parts, level):
    payload=[];offset=0;header={'version':1,**header,'parts':{}}
    for name,block in parts.items():
        header['parts'][name]=[offset,len(block)]
        payload.append(block);offset+=len(block)
    metadata=json.dumps(header,separators=(',',':'),allow_nan=False).encode('utf-8')
    body=metadata+zlib.compress(b''.join(payload),level)
    return b'JGA1'+struct.pack('<II',len(metadata),zlib.crc32(body))+body


def _shuffle(array):
    values=np.ascontiguousarray(array)
    return values.view(np.uint8).reshape(-1,values.dtype.itemsize).T.copy().tobytes()


def _unshuffle(block,dtype,shape):
    count=int(np.prod(shape,dtype=np.int64))
    raw=np.frombuffer(block,np.uint8).reshape(dtype.itemsize,count).T.copy()
    return raw.reshape(-1).view(dtype).reshape(shape)


def encode_array(array, step=None, baseline=None, baseline_id=None, level=6,rgb_bits=None,encoding='runs'):
    """生成自描述压缩包；按指定的固定表示仅压缩一次。

    baseline 是与深度同形状的 int64 绝对量化值；残差使用两个绝对
    量化结果相减，避免基准与残差两次舍入叠加误差。
    """
    prepared=array if isinstance(array,PreparedArray) else None
    if prepared is not None and (prepared.step != step or prepared.rgb_bits != rgb_bits):
        return encode_array(prepared.decode(),step,baseline,baseline_id,level,rgb_bits,encoding)
    values=prepared.codes if prepared is not None else np.asarray(array)
    dtype=prepared.dtype if prepared is not None else values.dtype
    if encoding not in ('dense','coo','runs'):
        raise ValueError('encoding 必须为 dense/coo/runs')
    if dtype.kind not in 'buif':
        raise ValueError('数值包仅支持 bool/整数/浮点数组')
    header={'shape':list(values.shape),'dtype':dtype.str}
    if rgb_bits is not None:
        if type(rgb_bits) is not int or not 1 <= rgb_bits <= 8:
            raise ValueError('rgb_bits 必须为 1..8 整数')
        if dtype != np.uint8 or values.ndim != 3 or values.shape[-1] != 3:
            raise ValueError('RGB 量化要求 uint8 H×W×3')
        if step is not None or baseline is not None:
            raise ValueError('RGB 位宽量化不能与深度/光流量化叠加')
        if rgb_bits < 8:
            levels=(1 << rgb_bits)-1
            codes=values if prepared is not None else _rgb_tables(rgb_bits)[0][values]
            return _pack({**header,'version':2,'mode':'rgb_uniform','rgb_bits':rgb_bits,
                          'quantization':'round(x * ((1 << bits) - 1) / 255)',
                          'reconstruction':'round(code * 255 / ((1 << bits) - 1))'},
                         {'values':_shuffle(codes)},level)
    result=((None if prepared.lossless else (values,prepared.finite)) if prepared is not None else quantize(values,step)) if step is not None else None
    if result is None:
        if values.dtype.kind == 'b':
            return _pack({**header,'mode':'bool'}, {'values':np.packbits(values).tobytes()},level)
        return _pack({**header,'mode':'lossless','fallback':step is not None}, {'values':_shuffle(values)},level)
    quantized,finite=result
    if baseline is not None:
        if baseline.shape != values.shape:
            raise ValueError('深度基准与原数组形状不同')
        quantized=quantized-baseline if finite is None else np.where(finite,quantized-baseline,0)
    dtype=_integer_dtype(quantized)
    quantized=quantized.astype(dtype)
    has_mask=finite is not None and not finite.all()
    header.update(step=float(step),integer_dtype=dtype.str,baseline=baseline_id,finite_mask=has_mask)
    common={'finite':np.packbits(finite).tobytes()} if has_mask else {}
    if encoding == 'dense':
        return _pack({**header,'mode':'dense'},{**common,'values':_shuffle(quantized)},level)
    # 光流按像素共享索引；其他数组逐元素稀疏编码。
    channels=values.shape[-1] if values.ndim == 3 else 1
    flat=quantized.reshape(-1,channels)
    active=np.any(flat != 0,axis=1)
    indices=np.flatnonzero(active)
    index_dtype=np.dtype('<u4' if len(flat) <= np.iinfo(np.uint32).max else '<u8')
    sparse_header={**header,'channels':channels,'index_dtype':index_dtype.str,'count':len(indices)}
    selected=flat[indices]
    if encoding == 'coo':
        return _pack({**sparse_header,'mode':'coo'},
                     {**common,'indices':_shuffle(indices.astype(index_dtype)),'values':_shuffle(selected)},level)
    padded=np.r_[False,active,False].astype(np.int8)
    changes=np.diff(padded)
    starts=np.flatnonzero(changes == 1)
    lengths=np.flatnonzero(changes == -1)-starts
    return _pack({**sparse_header,'mode':'runs','runs':len(starts)},
                 {**common,'starts':_shuffle(starts.astype(index_dtype)),
                  'lengths':_shuffle(lengths.astype(index_dtype)),'values':_shuffle(selected)},level)


def _packet_layout(prefix, length):
    if len(prefix)<12 or prefix[:4] != b'JGA1':
        raise ValueError('无效的数值编码包')
    size,checksum=struct.unpack_from('<II',prefix,4)
    if not 0<size<length-12:
        raise ValueError('数值编码包头长度无效')
    return 12+size,checksum


def _packet_header(raw_header):
    header=json.loads(raw_header)
    if header['version'] not in (1,2):
        raise ValueError('不支持的数值编码版本')
    return header


def inspect_packet_header(packet):
    """读取可切片字节容器的包头，压缩载荷由完整读取时校验。"""
    prefix=bytes(packet[:512])
    offset,_=_packet_layout(prefix,len(packet))
    header=prefix[12:offset] if offset<=len(prefix) else bytes(packet[12:offset])
    return _packet_header(header)


def inspect_packet(packet):
    """校验编码包并返回头及压缩载荷偏移；归档复用不需要解压数组。"""
    packet=bytes(packet)
    offset,checksum=_packet_layout(packet,len(packet))
    if zlib.crc32(packet[12:]) != checksum:
        raise ValueError('数值编码包校验失败')
    return _packet_header(packet[12:offset]),offset


def decode_array(packet, baseline_loader=None,*,prepared=False):
    """恢复原形状/dtype/NaN；只读取包内精度，解码不依赖当前默认配置。"""
    packet=bytes(packet)
    header,offset=inspect_packet(packet)
    payload=zlib.decompress(packet[offset:])
    parts={name:payload[offset:offset+length] for name,(offset,length) in header['parts'].items()}
    shape=tuple(header['shape']);dtype=np.dtype(header['dtype']);mode=header['mode']
    count=int(np.prod(shape,dtype=np.int64))
    if mode == 'bool':
        return np.unpackbits(np.frombuffer(parts['values'],np.uint8),count=count).astype(bool).reshape(shape)
    if mode == 'lossless':
        return _unshuffle(parts['values'],dtype,shape)
    if mode == 'rgb_uniform':
        bits=header['rgb_bits']
        if header['version'] != 2 or type(bits) is not int or not 1 <= bits < 8 or dtype != np.uint8 or len(shape) != 3 or shape[-1] != 3:
            raise ValueError('无效的 RGB 离散量化编码参数')
        codes=_unshuffle(parts['values'],dtype,shape)
        levels=(1 << bits)-1
        if codes.max(initial=0) > levels:
            raise ValueError('RGB 量化码超出保存的位宽')
        return PreparedArray(codes,dtype,rgb_bits=bits) if prepared else _rgb_tables(bits)[1][codes]
    integer_dtype=np.dtype(header['integer_dtype'])
    if mode == 'dense':
        quantized=_unshuffle(parts['values'],integer_dtype,shape).astype(np.int64)
    elif mode in ('coo','runs'):
        channels=header['channels'];flat=np.zeros((count//channels,channels),np.int64)
        ids_dtype=np.dtype(header['index_dtype'])
        if mode == 'coo':
            indices=_unshuffle(parts['indices'],ids_dtype,(header['count'],))
        else:
            starts=_unshuffle(parts['starts'],ids_dtype,(header['runs'],)).astype(np.int64)
            lengths=_unshuffle(parts['lengths'],ids_dtype,(header['runs'],)).astype(np.int64)
            offsets=np.cumsum(lengths)-lengths
            indices=np.repeat(starts-offsets,lengths)+np.arange(header['count'],dtype=np.int64)
        flat[indices]=_unshuffle(parts['values'],integer_dtype,(header['count'],channels))
        quantized=flat.reshape(shape)
    else:
        raise ValueError(f'不支持的数值编码方式: {mode}')
    if header['baseline'] is not None:
        if baseline_loader is None:
            raise ValueError('深度残差缺少对应基准')
        quantized+=baseline_loader(header['baseline'])
    finite=None
    if header['finite_mask']:
        finite=np.unpackbits(np.frombuffer(parts['finite'],np.uint8),count=count).reshape(shape).astype(bool)
    if prepared:
        if finite is not None:
            quantized=np.where(finite,quantized,0)
        return PreparedArray(quantized.astype(_integer_dtype(quantized)),dtype,step=header['step'],finite=finite)
    result=(quantized.astype(np.float64)*header['step']).astype(dtype)
    if finite is not None:
        result[~finite]=np.nan
    return result


def canonical_array(name,array,settings):
    """将重建值规范到保存精度，使缺失后补齐与已存模态读取结果一致。"""
    prepared=prepare_array(name,array,settings)
    return prepared.decode() if isinstance(prepared,PreparedArray) else prepared
