"""检查网格索引、退化单元、刚体质量参数及场景数值。"""

import numpy as np


def check_elements(vertices, elements, width, name):
    """检查单一拓扑数组，错误定位到资产的单元索引。"""
    elements = np.asarray(elements)
    if elements.ndim != 2 or elements.shape[1] != width or not len(elements):
        raise ValueError(f'{name}: 单元必须为非空 [N,{width}] 数组')
    if not np.issubdtype(elements.dtype, np.integer):
        raise ValueError(f'{name}: 单元索引必须为整数')
    sorted_indices = np.sort(elements, axis=1)
    seen = set()
    for index, row in enumerate(sorted_indices):
        if row[0] < 0 or row[-1] >= len(vertices):
            raise ValueError(f'{name}: 单元 {index} 的索引越界')
        key = tuple(row)
        if len(set(key)) != width or key in seen:
            raise ValueError(f'{name}: 单元 {index} 的索引重复或单元重复')
        seen.add(key)
    if len(np.unique(elements)) != len(vertices):
        raise ValueError(f'{name}: 存在未被单元引用的顶点')
    return elements.astype(np.int64, copy=True)


def check_measure(measure, dimension, vertices, name):
    """拒绝退化的线、面或四面体，阈值随资产尺度变化。"""
    scale = float(np.ptp(vertices, axis=0).max())
    degenerate = np.flatnonzero(np.abs(measure) <= 1e-10 * scale ** dimension)
    if degenerate.size:
        raise ValueError(f'{name}: 单元 {degenerate[0]} 退化')


def vector(value, size, name):
    """检查可安全转换为 float32 的定长有限向量。"""
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (size,) or np.any(~np.isfinite(array)) or np.any(np.abs(array) > np.finfo(np.float32).max):
        raise ValueError(f'{name} 必须是 {size} 个有限 float32 范围内的数')
    return tuple(float(component) for component in array)


def scalar(value, name, *, positive=False):
    """检查非负物理参数和需要严格为正的参数。"""
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(f'{name} 必须是有限数值')
    value = float(value)
    if not 0 <= value <= np.finfo(np.float32).max or (positive and value == 0):
        raise ValueError(f'{name} 超出有效范围')
    return value
