"""检查必存状态、加速度、实体运动和接触记录的有限性与维度。"""

import numpy as np


def validate_frame(frame,entity_count,contact_width):
    """拒绝非有限物理状态、错误实体数和接触行宽。"""
    if not np.isfinite(frame['time']):
        raise ValueError('frame.time 必须是有限数')
    for name in ('state','qacc','qacc_warmstart'):
        value=np.asarray(frame[name])
        if value.ndim != 1 or value.dtype != np.float64 or not np.isfinite(value).all():
            raise ValueError(f'frame.{name} 必须为有限 float64 向量')
    if frame['qacc'].shape != frame['qacc_warmstart'].shape:
        raise ValueError('qacc 与 qacc_warmstart 自由度不一致')
    if frame['bodies'].shape != (entity_count,19) or not np.isfinite(frame['bodies']).all():
        raise ValueError('实体运动数组必须为 [entity_count,19] 有限数')
    contacts=np.asarray(frame['contacts'])
    if contacts.ndim != 2 or contacts.shape[1] != contact_width or not np.isfinite(contacts).all():
        raise ValueError('接触记录形状无效或含非有限数')
