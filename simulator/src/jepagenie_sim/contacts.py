"""设备端固定形状接触缓冲与双向 XPBD 摩擦投影。

模块: src/jepagenie_sim/contacts.py
依赖: torch, math3d
读取配置: collision.max_contacts
对外接口: Anchor, ContactRows, ContactBuffer, ContactSolver
"""

from dataclasses import dataclass

import torch

from .math3d import conjugate, cross, dot, gather_batch, multiply, rotate, rotation_quat, select_rows, unit


@dataclass(frozen=True)
class Anchor:
    """单侧力的作用位置，软体以最多三个顶点加权，刚体以局部杠杆臂表示。"""

    rows: torch.Tensor
    weights: torch.Tensor
    local: torch.Tensor | None = None


@dataclass(frozen=True)
class ContactRows:
    """独立接触快照，所有字段的前两维为 [环境, 容量]。"""

    valid: torch.Tensor
    entity_ids: torch.Tensor
    point_m: torch.Tensor
    gap_m: torch.Tensor
    normal_b_to_a: torch.Tensor
    impulse_on_a_n_s: torch.Tensor


class ContactBuffer:
    """紧凑写入有效候选，保持固定形状并逐环境标记容量超出。"""

    def __init__(self, example, capacity):
        batch = example.shape[0]
        self.capacity = capacity
        self.count = torch.zeros(batch, dtype=torch.long, device=example.device)
        self.candidate_overflow = torch.zeros_like(self.count, dtype=torch.bool)
        self.slots = torch.arange(capacity, device=example.device)
        # 最后一槽是无效行的写入目标，求解从不读取它。
        self.rows = example.new_zeros((batch, capacity + 1, 6), dtype=torch.long)
        self.ids = example.new_zeros((batch, capacity + 1, 2), dtype=torch.long)
        self.weights = example.new_zeros((batch, capacity + 1, 6))
        self.local = example.new_zeros((batch, capacity + 1, 2, 3))
        self.normal = example.new_zeros((batch, capacity + 1, 3))
        self.depth = example.new_zeros((batch, capacity + 1, 1))
        self.friction = example.new_zeros((batch, capacity + 1, 1))

    def clear(self):
        """开始新的碰撞查询。"""
        for tensor in (self.count, self.candidate_overflow, self.rows, self.ids, self.weights,
                       self.local, self.normal, self.depth, self.friction):
            tensor.zero_()

    @property
    def overflow(self):
        return (self.count > self.capacity) | self.candidate_overflow

    @property
    def valid(self):
        return self.slots < self.count[:, None]

    def append(self, a, b, ids, normal, depth, valid, friction):
        """按候选顺序写入，无效或超限项进入零贡献槽。"""
        offsets = valid.cumsum(1) + self.count[:, None] - 1
        self.count.add_(valid.sum(1))
        keep = valid & (offsets < self.capacity)
        index = torch.where(keep, offsets, self.capacity)
        batch, count = valid.shape
        zero = torch.zeros_like(normal)
        rows = torch.cat((a.rows.expand(batch, count, 3), b.rows.expand(batch, count, 3)), dim=-1)
        weights = torch.cat((a.weights.expand(batch, count, 3), -b.weights.expand(batch, count, 3)), dim=-1)
        arm_a = zero if a.local is None else a.local
        arm_b = zero if b.local is None else b.local
        local = torch.stack((arm_a, arm_b), dim=-2)
        for target, values in ((self.rows, rows), (self.weights, weights), (self.local, local),
                               (self.ids, ids), (self.normal, normal), (self.depth, depth.unsqueeze(-1)),
                               (self.friction, friction)):
            tail = (1,) * (target.ndim - 2)
            values = values.expand(batch, count, *target.shape[2:])
            destination = index.reshape(batch, count, *tail).expand_as(values)
            target.scatter_add_(1, destination, torch.where(keep.reshape(batch, count, *tail), values, 0))


def _inverse_inertia(q, diagonal, vector):
    return rotate(q, diagonal * rotate(conjugate(q), vector))


class ContactSolver:
    """在同一子步内累积法向和切向乘子，向两个实体对称施加修正。"""

    def __init__(self, buffer, position, orientation, previous, previous_orientation, inverse_mass, inverse_inertia):
        batch, count = buffer.valid.shape
        self.indices = buffer.rows[:, :count]
        self.body_indices = self.indices[..., ::3].clamp_max(orientation.shape[1])
        self.weights = buffer.weights[:, :count]
        self.normal = buffer.normal[:, :count]
        self.valid = buffer.valid.unsqueeze(-1)
        self.local = buffer.local[:, :count]
        self.inverse_mass = inverse_mass
        self.inverse_inertia = select_rows(torch.nn.functional.pad(inverse_inertia, (0, 0, 0, 1)), self.body_indices)
        self.ids = buffer.ids[:, :count]
        self.friction = buffer.friction[:, :count]
        self.normal_lambda = torch.zeros_like(self.friction)
        self.friction_lambda = torch.zeros_like(self.normal)
        self.identity = orientation.new_tensor([1, 0, 0, 0]).expand(batch, 1, 4)
        self.position_delta = torch.zeros_like(position)
        self.orientation_delta = orientation.new_zeros((batch, orientation.shape[1] + 1, 3))
        mass = select_rows(inverse_mass, self.indices)
        self.linear_factor = (mass * self.weights.square()).sum(-1, keepdim=True)
        a, b, _, _ = self._anchors(position, orientation)
        self.target = dot(a - b, self.normal) + buffer.depth[:, :count]
        old_a, old_b, _, _ = self._anchors(previous, previous_orientation)
        self.previous_difference = old_a - old_b

        # 每个接触两端使用相同的 Jacobi 缩放，维持等大反向的作用。
        degree = torch.zeros_like(position[..., 0])
        participating = (self.weights != 0) & (mass > 0) & self.valid
        degree.scatter_add_(1, self.indices.flatten(1), participating.flatten(1).to(degree.dtype))
        maximum = torch.where(participating, gather_batch(degree, self.indices), 1).amax(-1, keepdim=True)
        self.relaxation = maximum.clamp_min(1).reciprocal()

    def _anchors(self, x, orientation):
        q = gather_batch(torch.cat((orientation, self.identity), dim=1), self.body_indices)
        lever = rotate(q, self.local)
        vertices = gather_batch(x, self.indices) * self.weights.unsqueeze(-1)
        a = vertices[..., :3, :].sum(-2) + lever[..., 0, :]
        b = -vertices[..., 3:, :].sum(-2) + lever[..., 1, :]
        return a, b, lever, q

    def _effective(self, lever, q, direction):
        angular = cross(lever, direction.unsqueeze(-2))
        rot = _inverse_inertia(q, self.inverse_inertia, angular)
        return self.linear_factor + dot(angular, rot).sum(-2)

    def project(self, x, orientation):
        """投影非穿透约束与库仑摩擦锥，原位更新刚软体位置和刚体姿态。"""
        a, b, lever, q = self._anchors(x, orientation)
        difference = a - b
        gap = dot(difference, self.normal) - self.target
        effective = self._effective(lever, q, self.normal)
        active = self.valid & (effective > 1e-20)
        normal_change = (self.normal_lambda - gap / effective.clamp_min(1e-20)).clamp_min(0) - self.normal_lambda
        normal_change = torch.where(active, self.relaxation * normal_change, 0)
        self.normal_lambda.add_(normal_change)

        slip = difference - self.previous_difference
        slip = slip - dot(slip, self.normal) * self.normal
        tangent_effective = self._effective(lever, q, unit(slip))
        tangent = self.friction_lambda - self.relaxation * slip / tangent_effective.clamp_min(1e-20)
        limit = self.friction * self.normal_lambda
        scale = (limit / torch.linalg.vector_norm(tangent, dim=-1, keepdim=True).clamp_min(1e-20)).clamp_max(1)
        tangent_change = torch.where(active, tangent * scale - self.friction_lambda, 0)
        self.friction_lambda.add_(tangent_change)

        total = normal_change * self.normal + tangent_change
        per_vertex = self.weights.unsqueeze(-1) * total.unsqueeze(-2)
        self.position_delta.zero_().scatter_add_(1, self.indices.flatten(1).unsqueeze(-1).expand(-1, -1, 3),
                                                 per_vertex.flatten(1, 2))
        x.add_(self.position_delta * self.inverse_mass[None, :, None])
        if orientation.shape[1]:
            torque = cross(lever, torch.stack((total, -total), dim=-2))
            rotation = _inverse_inertia(q, self.inverse_inertia, torque)
            self.orientation_delta.zero_().scatter_add_(1,
                self.body_indices.flatten(1).unsqueeze(-1).expand(-1, -1, 3), rotation.flatten(1, 2))
            delta = rotation_quat(self.orientation_delta[:, :-1])
            orientation.copy_(unit(multiply(delta, orientation)))

    def report(self, x, orientation, duration):
        """导出当前子步接触和由 XPBD 乘子换算的冲量估计。"""
        a, b, _, _ = self._anchors(x, orientation)
        gap = torch.where(self.valid, dot(a - b, self.normal) - self.target, 0).squeeze(-1)
        return ContactRows(self.valid.squeeze(-1), self.ids, (a + b) / 2, gap, self.normal,
                           (self.normal_lambda * self.normal + self.friction_lambda) / duration)
