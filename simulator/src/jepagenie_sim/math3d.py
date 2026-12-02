"""批量几何运算及 wxyz 四元数工具。

模块: src/jepagenie_sim/math3d.py
依赖: torch
读取配置: —
对外接口: dot, cross, unit, multiply, conjugate, rotate, rotation_vector, rotation_quat, slerp, select_rows, gather_batch
"""

import torch


def dot(a, b):
    return (a * b).sum(dim=-1, keepdim=True)


def cross(a, b):
    return torch.linalg.cross(a, b, dim=-1)


def unit(value):
    return value / torch.linalg.vector_norm(value, dim=-1, keepdim=True).clamp_min(1e-12)


def multiply(a, b):
    """组合主动旋转。"""
    scalar = a[..., :1] * b[..., :1] - dot(a[..., 1:], b[..., 1:])
    vector = a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:] + cross(a[..., 1:], b[..., 1:])
    return torch.cat((scalar, vector), dim=-1)


def conjugate(q):
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def rotate(q, value):
    """旋转末轴为 XYZ 的向量，支持广播。"""
    twice = 2 * cross(q[..., 1:], value)
    return value + q[..., :1] * twice + cross(q[..., 1:], twice)


def rotation_quat(vector):
    """将轴角向量转换为单位四元数。"""
    half_angle = 0.5 * torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    return torch.cat((half_angle.cos(), 0.5 * torch.sinc(half_angle / torch.pi) * vector), dim=-1)


def rotation_vector(q):
    """取单位四元数的最短弧轴角向量。"""
    q = torch.where(q[..., :1] < 0, -q, q)
    sine = torch.linalg.vector_norm(q[..., 1:], dim=-1, keepdim=True)
    angle = 2 * torch.atan2(sine, q[..., :1])
    scale = torch.where(sine > 1e-6, angle / sine.clamp_min(1e-12), 2.0)
    return q[..., 1:] * scale


def slerp(start, target, fraction):
    """沿最短弧插值，保证每个子步等角速度。"""
    delta = multiply(target, conjugate(start))
    return unit(multiply(rotation_quat(fraction * rotation_vector(delta)), start))


def select_rows(values, indices, axis=0):
    """用固定形状索引选择共享拓扑，避免 XPU 高级索引内核。"""
    selected = values.index_select(axis, indices.flatten())
    return selected.reshape(*values.shape[:axis], *indices.shape, *values.shape[axis + 1:])


def gather_batch(values, indices):
    """按环境选取索引，可将多个候选维度展平后一次 gather。"""
    batch = values.shape[0]
    tail = values.shape[2:]
    # B 空间之外的候选维度可为空或含零长度，显式给出展平宽度。
    width = indices.numel() // batch
    flat = indices.reshape(batch, width, *((1,) * len(tail)))
    selected = values.gather(1, flat.expand(batch, width, *tail))
    return selected.reshape(*indices.shape, *tail)
