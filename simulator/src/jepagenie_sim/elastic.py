"""预计算软体 XPBD 拓扑，着色求解拉伸和体积并批量累积弯曲。

模块: src/jepagenie_sim/elastic.py
依赖: numpy, torch, math3d, scene
读取配置: materials
对外接口: ElasticConstraints
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch

from .math3d import cross, dot, select_rows, unit


def _length(positions):
    delta = positions[..., 0, :] - positions[..., 1, :]
    length = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
    direction = delta / length.clamp_min(1e-12)
    return length.squeeze(-1), torch.stack((direction, -direction), dim=-2)


def _rope_bend(positions):
    first, center, last = positions.unbind(-2)
    left, right = first - center, last - center
    length_left = torch.linalg.vector_norm(left, dim=-1, keepdim=True).clamp_min(1e-12)
    length_right = torch.linalg.vector_norm(right, dim=-1, keepdim=True).clamp_min(1e-12)
    u, v = left / length_left, right / length_right
    # 2 cos(theta/2) 的梯度在接近直绳的位置保持可用。
    bisector = u + v
    length = torch.linalg.vector_norm(bisector, dim=-1, keepdim=True)
    tangent = bisector / length.clamp_min(1e-12)
    grad_left = (tangent - u * dot(u, tangent)) / length_left
    grad_right = (tangent - v * dot(v, tangent)) / length_right
    return length.squeeze(-1), torch.stack((grad_left, -grad_left - grad_right, grad_right), dim=-2)


def _dihedral(positions):
    first, second, left, right = positions.unbind(-2)
    edge, arm_a, arm_b = second - first, left - first, right - first
    axis = unit(edge)
    normal_a = cross(edge, arm_a)
    normal_b = cross(arm_b, edge)
    length_a = torch.linalg.vector_norm(normal_a, dim=-1, keepdim=True)
    length_b = torch.linalg.vector_norm(normal_b, dim=-1, keepdim=True)
    scale_a = length_a.clamp_min(1e-12).reciprocal()
    scale_b = length_b.clamp_min(1e-12).reciprocal()
    a = normal_a * scale_a
    b = normal_b * scale_b
    angle = torch.atan2(dot(axis, cross(a, b)), dot(a, b)).squeeze(-1)
    # 法向变化先转化为对叉积两个输入向量的梯度。
    grad_a = -cross(axis, a) * scale_a
    grad_b = cross(axis, b) * scale_b
    grad_edge = cross(arm_a, grad_a) + cross(grad_b, arm_b)
    grad_left = cross(grad_a, edge)
    grad_right = cross(edge, grad_b)
    grad_first = -grad_edge - grad_left - grad_right
    gradients = torch.stack((grad_first, grad_edge, grad_left, grad_right), dim=-2)
    valid = (length_a > 1e-12) & (length_b > 1e-12)
    return angle, torch.where(valid.unsqueeze(-1), gradients, 0)


def _tetra_kinematics(positions, inverse_rest):
    deformation = (positions[..., 1:, :] - positions[..., :1, :]).transpose(-2, -1) @ inverse_rest
    a, b, c = deformation.unbind(-1)
    normal = cross(b, c)
    jacobian = dot(a, normal).squeeze(-1)
    return deformation, jacobian, torch.stack((normal, cross(c, a), cross(a, b)), dim=-1)


def _tetra_gradient(gradient, inverse_rest):
    remaining = (gradient @ inverse_rest.transpose(-2, -1)).transpose(-2, -1)
    return torch.cat((-remaining.sum(dim=-2, keepdim=True), remaining), dim=-2)


def _tetra_constraint(positions, inverse_rest, target):
    deformation, jacobian, cofactor = _tetra_kinematics(positions, inverse_rest)
    shape = torch.linalg.vector_norm(deformation, dim=(-2, -1))
    grad_volume = _tetra_gradient(cofactor, inverse_rest)
    grad_shape = _tetra_gradient(deformation / shape[..., None, None].clamp_min(1e-12), inverse_rest)
    return jacobian - target, shape, grad_volume, grad_shape


def _cloth_hinges(faces):
    adjacency = {}
    hinges = []
    for a, b, c in faces:
        for first, second, opposite in ((a, b, c), (b, c, a), (c, a, b)):
            key = tuple(sorted((first, second)))
            if key in adjacency:
                hinges.append((*key, adjacency[key], opposite))
            else:
                adjacency[key] = opposite
    return hinges


def _rope_hinges(edges):
    neighbors = defaultdict(list)
    for first, second in edges:
        neighbors[first].append(second)
        neighbors[second].append(first)
    return [(first, center, last) for center, vertices in neighbors.items() for first, last in combinations(vertices, 2)]


def _color(rows):
    groups = []
    occupied = defaultdict(int)
    for index, row in enumerate(rows):
        used = 0
        for vertex in row:
            used |= occupied[vertex]
        available = (~used) & (used + 1)
        color = available.bit_length() - 1
        if color == len(groups):
            groups.append([])
        groups[color].append(index)
        for vertex in row:
            occupied[vertex] |= available
    return groups


def _default(value, default):
    return default if value is None else value


@dataclass
class _Group:
    kind: str
    rows: torch.Tensor
    flat: torch.Tensor
    inverse_mass: torch.Tensor
    target: torch.Tensor
    alpha: torch.Tensor
    inverse_rest: torch.Tensor | None
    multipliers: torch.Tensor
    relaxation: torch.Tensor | None

    def project(self, position):
        current = select_rows(position, self.rows, axis=1)
        if self.kind == 'tetrahedral':
            delta = self._block(current)
        else:
            delta = self._scalar(current)
        delta = self.inverse_mass * delta
        if self.relaxation is None:
            position.index_copy_(1, self.flat, (current + delta).flatten(1, 2))
        else:
            position.index_add_(1, self.flat, delta.flatten(1, 2))

    def _scalar(self, current):
        value, gradient = _SCALAR[self.kind](current)
        residual = value - self.target
        if self.kind == 'dihedral':
            residual = torch.atan2(residual.sin(), residual.cos())
        diagonal = (self.inverse_mass * gradient.square()).sum(dim=(-2, -1)) + self.alpha
        multiplier = self.multipliers[..., 0]
        increment = -(residual + self.alpha * multiplier) / diagonal.clamp_min(1e-20)
        increment = torch.where(diagonal > 1e-20, increment, 0)
        if self.relaxation is not None:
            increment = increment * self.relaxation
        multiplier.add_(increment)
        return gradient * increment[..., None, None]

    def _block(self, current):
        volume, shape, grad_volume, grad_shape = _tetra_constraint(current, self.inverse_rest, self.target)
        a = (self.inverse_mass * grad_volume.square()).sum(dim=(-2, -1))
        b = (self.inverse_mass * grad_volume * grad_shape).sum(dim=(-2, -1))
        d = (self.inverse_mass * grad_shape.square()).sum(dim=(-2, -1))
        alpha_v, alpha_s = self.alpha.unbind(-1)
        lambda_v, lambda_s = self.multipliers.unbind(-1)
        rhs_v = -volume - alpha_v * lambda_v
        rhs_s = -shape - alpha_s * lambda_s
        # 静止时两个梯度近共线。先展开柔度项，避免直接相减丢失正则化。
        determinant = ((a * d - b.square()).clamp_min(0) + a * alpha_s + d * alpha_v + alpha_v * alpha_s)
        determinant = determinant.clamp_min(1e-30)
        dv = ((d + alpha_s) * rhs_v - b * rhs_s) / determinant
        ds = ((a + alpha_v) * rhs_s - b * rhs_v) / determinant
        self.multipliers.add_(torch.stack((dv, ds), dim=-1))
        return grad_volume * dv[..., None, None] + grad_shape * ds[..., None, None]


_SCALAR = {'length': _length, 'dihedral': _dihedral, 'rope_bend': _rope_bend}


class ElasticConstraints:
    """准备静止形态、无冲突投影和可共享顶点的弯曲约束组。"""

    def __init__(self, scene, starts, initial, inverse_mass, config, batch_size):
        entries = defaultdict(list)
        fixed = []
        for body, start in zip(scene.soft, starts, strict=True):
            mesh = body.mesh
            fixed.extend(start + vertex for vertex in body.fixed_vertices)
            if mesh.kind == 'tetrahedral':
                shear = _default(body.shear_modulus_pa, config.materials.shear_modulus_pa)
                volume = _default(body.volumetric_stiffness_pa, config.materials.volumetric_stiffness_pa)
                for row, measure in zip(mesh.elements, mesh.measures, strict=True):
                    vertices = mesh.vertices[row].astype(np.float64)
                    inverse_rest = np.linalg.inv((vertices[1:] - vertices[0]).T)
                    entries['tetrahedral'].append((row + start, (1 / (volume * measure), 1 / (shear * measure)),
                                                   1 + shear / volume, inverse_rest))
                continue
            stretch = _default(body.stretch_compliance, config.materials.stretch_compliance)
            bend = _default(body.bend_compliance, config.materials.bend_compliance)
            entries['length'].extend((row + start, stretch) for row in mesh.edges)
            kind = 'dihedral' if mesh.kind == 'cloth' else 'rope_bend'
            hinges = _cloth_hinges(mesh.elements) if mesh.kind == 'cloth' else _rope_hinges(mesh.elements)
            if hinges:
                entries[kind].extend((np.asarray(row) + start, bend) for row in hinges)

        h = config.simulation.substep_dt_s
        self.groups = []
        self.tetra_groups = []
        for kind, constraints in entries.items():
            topology = np.stack([entry[0] for entry in constraints])
            bending = kind in ('dihedral', 'rope_bend')
            colors = _color(topology)
            # 合并少量相邻颜色，限制每批的顶点争用和松弛幅度。
            group_width = 3 if bending else 1
            for first in range(0, len(colors), group_width):
                block = [index for color in colors[first:first + group_width] for index in color]
                selected = [constraints[index] for index in block]
                indices = topology[block]
                relaxation = None
                if bending:
                    degree = np.bincount(indices.ravel(), minlength=len(initial))
                    if np.any(degree > 1):
                        degree[fixed] = 1
                        # 同一约束的各顶点共用松弛系数，保持成对修正。
                        relaxation = initial.new_tensor(1 / degree[indices].max(axis=1))
                rows = torch.tensor(indices, device=initial.device)
                alpha = initial.new_tensor([entry[1] for entry in selected]).div_(h * h)
                rest = None
                if kind == 'tetrahedral':
                    target = initial.new_tensor([entry[2] for entry in selected])
                    rest = initial.new_tensor(np.stack([entry[3] for entry in selected]))
                    self.tetra_groups.append((rows, rest))
                else:
                    target = _SCALAR[kind](select_rows(initial, rows))[0]
                multipliers = initial.new_zeros((batch_size, len(block), 2 if rest is not None else 1))
                self.groups.append(_Group(kind, rows, rows.flatten(), select_rows(inverse_mass, rows).unsqueeze(-1), target,
                                          alpha, rest, multipliers, relaxation))

    def begin_substep(self):
        """重置仅在同一个子步内累积的约束乘子。"""
        for group in self.groups:
            group.multipliers.zero_()

    def project(self, position):
        """执行一轮弹性投影，在每种弯曲约束内并行累积修正。"""
        for group in self.groups:
            group.project(position)

    def minimum_jacobian(self, position):
        """返回各环境当前四面体最小有符号体积比。"""
        if not self.tetra_groups:
            return None
        return torch.stack([_tetra_kinematics(select_rows(position, rows, axis=1), rest)[1].amin(-1)
                            for rows, rest in self.tetra_groups], dim=-1).amin(-1)
