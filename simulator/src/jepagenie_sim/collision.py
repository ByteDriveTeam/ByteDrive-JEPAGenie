"""刚软体碰撞候选、窄阶段与接触锚点构造。

模块: src/jepagenie_sim/collision.py
依赖: numpy, torch, contacts, geometry, math3d, scene
读取配置: collision
对外接口: CollisionPipeline
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch

from .contacts import Anchor, ContactBuffer
from .geometry import closest_edges, closest_segment, closest_triangle, convex_probe, separating_axis
from .math3d import conjugate, cross, dot, gather_batch, rotate, select_rows, unit


def _friction(value, default):
    return default if value is None else value


def _bounds(features):
    return features.amin(dim=-2), features.amax(dim=-2)


def _overlap(low_a, high_a, low_b, high_b, margin):
    return ((low_a <= high_b + margin) & (low_b <= high_a + margin)).all(-1)


def _poly_features(shape):
    vertices = shape.geometry.vertices.astype(np.float64)
    triangles = vertices[shape.faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    # 共面三角形的剖分对角线不属于凸包棱边。
    adjacency = {}
    edges = []
    for face, normal in zip(shape.faces, normals, strict=True):
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            key = tuple(sorted((a, b)))
            if key in adjacency:
                if normal @ adjacency[key] < 1 - 1e-8:
                    edges.append(key)
            else:
                adjacency[key] = normal
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    directions = vertices[edges[:, 1]] - vertices[edges[:, 0]]
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    # 保留真实边方向，近似共线不会删掉潜在分离轴。
    return vertices, normals, edges, np.unique(directions, axis=0)


@dataclass
class _RigidShape:
    body: int
    entity: int
    mode: str
    kind: str
    offset: torch.Tensor
    rows: torch.Tensor
    weights: torch.Tensor
    radius: float = 0.0
    vertices: torch.Tensor | None = None
    normals: torch.Tensor | None = None
    faces: torch.Tensor | None = None
    edges: torch.Tensor | None = None
    directions: torch.Tensor | None = None

    def world(self, position, orientation):
        origin, q = position[:, self.body, None], orientation[:, self.body, None]
        center = origin + rotate(q, self.offset)
        if self.kind == 'convex':
            points = origin + rotate(q, self.vertices)
            low, high = _bounds(points)
            return _WorldRigid(self, origin, q, center, low, high, points,
                               rotate(q, self.normals), rotate(q, self.directions))
        if self.kind == 'sphere':
            return _WorldRigid(self, origin, q, center, center[:, 0] - self.radius, center[:, 0] + self.radius)
        return _WorldRigid(self, origin, q, center, None, None, normals=rotate(q, self.normals))


@dataclass
class _WorldRigid:
    shape: _RigidShape
    origin: torch.Tensor
    orientation: torch.Tensor
    center: torch.Tensor
    low: torch.Tensor | None
    high: torch.Tensor | None
    vertices: torch.Tensor | None = None
    normals: torch.Tensor | None = None
    directions: torch.Tensor | None = None

    def anchor(self, point):
        return Anchor(self.shape.rows, self.shape.weights, rotate(conjugate(self.orientation), point - self.origin))


@dataclass
class _SoftShape:
    entity: int
    points: torch.Tensor
    edges: torch.Tensor
    faces: torch.Tensor
    adjacent: torch.Tensor
    thickness: float


def _soft_anchor(rows, weights):
    if rows.shape[-1] != 3:
        padding = 3 - rows.shape[-1]
        rows = torch.nn.functional.pad(rows, (0, padding))
        weights = torch.nn.functional.pad(weights, (0, padding))
    return Anchor(rows, weights)


def _normal(delta, fallback, axis):
    length = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
    has_previous = dot(fallback, fallback) > 1e-20
    fallback = torch.where(has_previous, unit(fallback), axis)
    return length.squeeze(-1), torch.where(length > 1e-10, delta / length.clamp_min(1e-10), fallback)


def _face_distance(point, face, old_point, old_face):
    nearest, weights, normal = closest_triangle(point, face)
    old_nearest = dot_barycentric(weights, old_face)
    old_delta = old_point - old_nearest
    length, direction = _normal(point - nearest, old_delta, normal)
    # 相邻时刻跨越面内部时仍向入射的一侧推回。
    current = dot(point - nearest, normal).squeeze(-1)
    previous = dot(old_delta, normal).squeeze(-1)
    crossing = (previous * current < 0) & (weights > 1e-5).all(dim=-1)
    direction = torch.where(crossing.unsqueeze(-1), -direction, direction)
    return torch.where(crossing, -length, length), direction, weights


def dot_barycentric(weights, points):
    return (weights.unsqueeze(-1) * points).sum(-2)


def _edge_distance(a, b, old_a, old_b, reference):
    point_a, point_b, s, t = closest_edges(a, b)
    wa, wb = torch.stack((1 - s, s), dim=-1), torch.stack((1 - t, t), dim=-1)
    old = dot_barycentric(wa, old_a) - dot_barycentric(wb, old_b)
    edge = unit(a[..., 1, :] - a[..., 0, :])
    axis = unit(cross(edge, b[..., 1, :] - b[..., 0, :]))
    perpendicular = unit(cross(edge, torch.roll(edge, 1, dims=-1)))
    fallback = torch.where(dot(perpendicular, perpendicular) > 0, perpendicular, reference)
    length, direction = _normal(point_a - point_b, old, torch.where(dot(axis, axis) > 0, axis, fallback))
    skew = (s > 1e-5) & (s < 1 - 1e-5) & (t > 1e-5) & (t < 1 - 1e-5)
    crossing = skew & (dot(old, axis) * dot(point_a - point_b, axis) < 0).squeeze(-1)
    return (torch.where(crossing, -length, length), torch.where(crossing.unsqueeze(-1), -direction, direction),
            wa, wb)


class CollisionPipeline:
    """准备共享拓扑并在每个子步生成固定容量接触。"""

    def __init__(self, scene, starts, example, total_vertices, cfg):
        self.config = cfg
        self.buffer = ContactBuffer(example, cfg.max_contacts)
        self.vertex_count = total_vertices
        self.rigid = []
        self.soft = []
        entities = sorted((*scene.rigid, *scene.soft), key=lambda body: body.id)
        ids = np.arange(len(entities), dtype=np.int64)
        self._entity_pairs = torch.tensor(np.stack(np.meshgrid(ids, ids, indexing='ij'), axis=-1), device=example.device)
        coefficients = np.asarray([_friction(body.friction, cfg.friction) for body in entities])
        self._friction = example.new_tensor(np.sqrt(np.outer(coefficients, coefficients)))
        self._weights = example.new_tensor([1, 0, 0])
        self._axis = example.new_tensor([1, 0, 0])
        for index, body in enumerate(scene.rigid):
            for item in body.colliders:
                offset = example.new_tensor(item.offset).reshape(1, 1, 3)
                rows = torch.full((3,), index, dtype=torch.long, device=example.device)
                shape = _RigidShape(index, body.id, body.mode, item.kind, offset, rows, self._weights)
                if item.kind == 'sphere':
                    shape.radius = item.geometry
                elif item.kind == 'plane':
                    shape.normals = example.new_tensor(item.geometry).reshape(1, 1, 3)
                else:
                    points, normals, edges, directions = _poly_features(item)
                    shape.vertices = example.new_tensor(points).unsqueeze(0) + offset
                    shape.normals = example.new_tensor(normals).unsqueeze(0)
                    shape.directions = example.new_tensor(directions).unsqueeze(0)
                    shape.faces = torch.tensor(item.faces, device=example.device)
                    shape.edges = torch.tensor(edges, device=example.device)
                self.rigid.append(shape)
        self.rigid_pairs = [(a, b) for a, b in combinations(range(len(self.rigid)), 2)
                            if self.rigid[a].body != self.rigid[b].body
                            and 'dynamic' in (self.rigid[a].mode, self.rigid[b].mode)]
        for body, start in zip(scene.soft, starts, strict=True):
            mesh = body.mesh
            used = np.unique(mesh.edges)
            edges = mesh.edges + start
            adjacent = edges[:, 0] * total_vertices + edges[:, 1]
            self.soft.append(_SoftShape(
                body.id, torch.tensor(used[:, None] + start, device=example.device),
                torch.tensor(edges, device=example.device), torch.tensor(mesh.surface + start, device=example.device),
                torch.tensor(np.sort(adjacent), device=example.device),
                _friction(body.thickness_m, cfg.thickness_m),
            ))
        self.has_pairs = bool(self.rigid_pairs or self.soft)
        self._cpu = example.device.type == 'cpu'
        self._finite_rigids = {index: len(self.soft) + column for column, index in enumerate(
            index for index, shape in enumerate(self.rigid) if shape.kind != 'plane')}
        self._single_xpu = (example.device.type == 'xpu' and example.shape[0] == 1 and bool(self.soft)
                            and (bool(self._finite_rigids) or len(self.soft) > 1))
        if self._single_xpu:
            margins = example.new_tensor([shape.thickness for shape in self.soft] + [0] * len(self._finite_rigids))
            self._pair_margins = (margins[:len(self.soft), None] + margins[None, :]).unsqueeze(-1)

    def _add(self, a, b, entity_a, entity_b, normal, depth, valid):
        mask = valid & (depth > 0) & (dot(normal, normal).squeeze(-1) > 0.5)
        self.buffer.append(a, b, self._entity_pairs[entity_a, entity_b], normal, depth, mask,
                           self._friction[entity_a, entity_b])

    def _rigid_contact(self, a, b, points_a, points_b, normal, depth, valid):
        self._add(a.anchor(points_a), b.anchor(points_b), a.shape.entity, b.shape.entity, normal, depth, valid)

    def detect(self, position, orientation, previous, previous_orientation):
        """生成当前子步的候选接触，返回设备端接触缓冲。"""
        self.buffer.clear()
        world = [shape.world(position, orientation) for shape in self.rigid]
        for i, j in self.rigid_pairs:
            self._rigid_pair(world[i], world[j])
        if self.soft:
            allowed = self._single_world_pairs(position, world) if self._single_xpu else None
            old = {}
            for first, soft in enumerate(self.soft):
                for index, shape in enumerate(world):
                    column = self._finite_rigids.get(index)
                    if column is not None:
                        if allowed is not None and not allowed[first, column]:
                            continue
                        if index not in old:
                            old[index] = shape.shape.world(previous, previous_orientation)
                    self._soft_rigid(soft, shape, old.get(index), position, previous)
                for index in range(first, len(self.soft)):
                    if allowed is None or allowed[first, index]:
                        self._soft_pair(soft, self.soft[index], position, previous)
        return self.buffer

    def _single_world_pairs(self, position, world):
        # 单 XPU 环境回读一次物体级掩码，省去明显分离的窄阶段批次。
        bounds = [_bounds(select_rows(position, soft.points[:, 0], axis=1)) for soft in self.soft]
        bounds.extend((world[index].low, world[index].high) for index in self._finite_rigids)
        lows, highs = (torch.cat(values) for values in zip(*bounds, strict=True))
        count = len(self.soft)
        overlap = _overlap(lows[:count, None], highs[:count, None], lows, highs, self._pair_margins)
        return overlap.cpu().numpy()

    def _rigid_pair(self, a, b):
        if a.shape.kind == 'plane':
            a, b = b, a
        if b.shape.kind == 'plane':
            points = a.vertices if a.shape.kind == 'convex' else a.center - a.shape.radius * b.normals
            distances = dot(points - b.center, b.normals).squeeze(-1)
            depth, indices = torch.topk(-distances, min(4, points.shape[1]), dim=1)
            points = points.gather(1, indices.unsqueeze(-1).expand(-1, -1, 3))
            normal = b.normals.expand_as(points)
            self._rigid_contact(a, b, points, points + depth.unsqueeze(-1) * normal, normal, depth, depth > 0)
            return
        broad = _overlap(a.low, a.high, b.low, b.high, 0).unsqueeze(-1)
        if self._cpu and not broad.any().item():
            return
        if a.shape.kind == b.shape.kind == 'sphere':
            delta = a.center - b.center
            distance, normal = _normal(delta, delta, self._axis)
            self._rigid_contact(a, b, a.center - a.shape.radius * normal, b.center + b.shape.radius * normal,
                                normal, a.shape.radius + b.shape.radius - distance, broad)
            return
        if b.shape.kind == 'sphere':
            a, b = b, a
        if a.shape.kind == 'sphere':
            distance, normal, point = self._convex_probe(a.center, b)
            self._rigid_contact(a, b, a.center - a.shape.radius * normal, point, normal, a.shape.radius - distance, broad)
            return
        self._convex_pair(a, b, broad)

    def _convex_probe(self, points, shape, *, exact=True):
        return convex_probe(points, shape.vertices, shape.shape.faces, shape.normals, self.config.tile_size, exact=exact)

    def _convex_pair(self, a, b, broad):
        normal, depth = separating_axis(a, b, self.config.tile_size * 4)
        normal = normal.unsqueeze(1)
        pa = dot(a.vertices, normal).squeeze(-1)
        pb = dot(b.vertices, normal).squeeze(-1)
        alignment_a = pa - pa.amin(1, keepdim=True)
        alignment_b = pb.amax(1, keepdim=True) - pb
        # 面略微倾斜时，处于参考面内的多个顶点仍可支撑。各顶点保留自己的法向间隙。
        depth_a = depth[:, None] - alignment_a
        depth_b = depth[:, None] - alignment_b
        pass_a = (self._convex_probe(a.vertices, b, exact=False)[0] <= 1e-5) & (depth_a > 0)
        pass_b = (self._convex_probe(b.vertices, a, exact=False)[0] <= 1e-5) & (depth_b > 0)
        shift = depth[:, None, None] * normal
        points_a = torch.cat((a.vertices, b.vertices - depth_b.unsqueeze(-1) * normal), dim=1)
        points_b = torch.cat((a.vertices + depth_a.unsqueeze(-1) * normal, b.vertices), dim=1)
        depths = torch.cat((depth_a, depth_b), dim=1)
        middle = (points_a + points_b) / 2
        remaining = torch.cat((pass_a, pass_b), dim=1)
        had_vertex = remaining.any(dim=1, keepdim=True)
        support_a = alignment_a < 1e-5
        support_b = alignment_b < 1e-5
        center_a = (a.vertices * support_a.unsqueeze(-1)).sum(1) / support_a.sum(1, keepdim=True).clamp_min(1)
        center_b = (b.vertices * support_b.unsqueeze(-1)).sum(1) / support_b.sum(1, keepdim=True).clamp_min(1)
        fallback = (center_a + center_b).unsqueeze(1) / 2
        scores = depth.new_zeros(remaining.shape)
        selected_a, selected_b, selected_depths, masks = [], [], [], []
        for index in range(4):
            row = torch.where(remaining, scores, -1).argmax(1)[:, None, None].expand(-1, 1, 3)
            first = points_a.gather(1, row)
            second = points_b.gather(1, row)
            selected_depth = depths.gather(1, row[..., 0])
            active = remaining.any(1, keepdim=True)
            if index == 0:
                first = torch.where(had_vertex.unsqueeze(-1), first, fallback - shift / 2)
                second = torch.where(had_vertex.unsqueeze(-1), second, fallback + shift / 2)
                selected_depth = torch.where(had_vertex, selected_depth, depth[:, None])
                active = torch.ones_like(active)
            selected_a.append(first)
            selected_b.append(second)
            selected_depths.append(selected_depth)
            masks.append(active)
            delta = middle - (first + second) / 2
            distance2 = (delta - dot(delta, normal) * normal).square().sum(-1)
            scores = distance2 if index == 0 else torch.minimum(scores, distance2)
            remaining = remaining & (distance2 > 1e-10)
        self._rigid_contact(a, b, torch.cat(selected_a, dim=1), torch.cat(selected_b, dim=1), normal.expand(-1, 4, -1),
                            torch.cat(selected_depths, dim=1), torch.cat(masks, dim=1) & broad)

    def _tiles(self, first, second, margin, filters=None):
        """筛选分块 AABB，CPU 压缩空列，加速器保留固定长度。"""
        low_a, high_a = _bounds(first)
        low_b, high_b = _bounds(second)
        block = self.config.tile_size
        for a in range(0, first.shape[1], block):
            end_a = min(a + block, first.shape[1])
            for b in range(0, second.shape[1], block * block):
                end_b = min(b + block * block, second.shape[1])
                width = end_b - b
                mask = _overlap(low_a[:, a:end_a, None], high_a[:, a:end_a, None],
                                low_b[:, None, b:end_b], high_b[:, None, b:end_b], margin)
                if filters is not None:
                    mask = mask & filters(a, end_a, b, end_b)
                flat = mask.flatten(1)
                limit = min(flat.shape[1], self.config.max_candidates_per_tile)
                if limit < flat.shape[1]:
                    priority = torch.arange(flat.shape[1], device=flat.device, dtype=torch.long)
                    scores = torch.where(flat, -priority, -flat.shape[1])
                    value, selected = torch.topk(scores, limit, dim=1)
                    valid = value > -flat.shape[1]
                    self.buffer.candidate_overflow.logical_or_(flat.sum(1) > limit)
                else:
                    selected = torch.arange(flat.shape[1], device=flat.device).expand(flat.shape[0], -1)
                    valid = flat
                if self._cpu:
                    # 保留所有环境有候选的列；逐环境的排序和容量判断已完成。
                    columns = valid.any(dim=0).nonzero(as_tuple=True)[0]
                    if not columns.numel():
                        continue
                    selected = selected.index_select(1, columns)
                    valid = valid.index_select(1, columns)
                yield a + selected // width, b + selected % width, valid

    def _soft_pair(self, a, b, x, old):
        margin = a.thickness + b.thickness
        if b.faces.shape[0]:
            self._point_faces(a, b, x, old, margin)
        if a is not b and a.faces.shape[0]:
            self._point_faces(b, a, x, old, margin)
        self._edge_pairs(a.edges, b.edges, a, b, x, old, margin)

    def _point_faces(self, a, b, x, old, margin):
        pairs = a.adjacent

        def non_adjacent(first, end_first, second, end_second):
            point = a.points[first:end_first, :, None]
            face = b.faces[None, second:end_second, :]
            key = torch.minimum(point, face) * self.vertex_count + torch.maximum(point, face)
            pos = torch.searchsorted(pairs, key).clamp_max(pairs.numel() - 1)
            return ~((key == select_rows(pairs, pos)) | (point == face)).any(-1)

        points, faces = select_rows(x, a.points, axis=1), select_rows(x, b.faces, axis=1)
        for ia, ib, valid in self._tiles(points, faces, margin, non_adjacent if a is b else None):
            va, vb = select_rows(a.points, ia), select_rows(b.faces, ib)
            point, face = gather_batch(x, va).squeeze(-2), gather_batch(x, vb)
            depth, normal, weights = _face_distance(point, face, gather_batch(old, va).squeeze(-2), gather_batch(old, vb))
            self._add(_soft_anchor(va, torch.ones_like(weights[..., :1])), _soft_anchor(vb, weights),
                      a.entity, b.entity, normal, margin - depth, valid)

    def _edge_pairs(self, ea, eb, a, b, x, old, margin):
        def disjoint(first, end_first, second, end_second):
            rows = torch.arange(first, end_first, device=x.device)
            cols = torch.arange(second, end_second, device=x.device)
            shared = (ea[first:end_first, None, :, None] == eb[None, second:end_second, None, :]).any(dim=(-2, -1))
            return (rows[:, None] < cols) & ~shared

        edges_a, edges_b = select_rows(x, ea, axis=1), select_rows(x, eb, axis=1)
        for ia, ib, valid in self._tiles(edges_a, edges_b, margin, disjoint if a is b else None):
            va, vb = select_rows(ea, ia), select_rows(eb, ib)
            distance, normal, wa, wb = _edge_distance(gather_batch(x, va), gather_batch(x, vb),
                                                       gather_batch(old, va), gather_batch(old, vb), self._axis)
            self._add(_soft_anchor(va, wa), _soft_anchor(vb, wb), a.entity, b.entity, normal, margin - distance, valid)

    def _soft_rigid(self, a, b, old_b, x, old):
        kind = b.shape.kind
        if kind == 'plane':
            for rows in a.points.split(self.config.tile_size):
                points = select_rows(x, rows[:, 0], axis=1)
                normal = b.normals.expand_as(points)
                distance = dot(points - b.center, normal)
                closest = points - distance * normal
                depth = a.thickness - distance.squeeze(-1)
                self._add(_soft_anchor(rows, self._weights[:1]), b.anchor(closest), a.entity, b.shape.entity,
                          normal, depth, depth > 0)
        elif kind == 'sphere':
            cells = a.faces if a.faces.shape[0] else a.edges
            radius = b.shape.radius + a.thickness
            for rows in cells.split(self.config.tile_size):
                vertices = select_rows(x, rows, axis=1)
                if cells.shape[-1] == 3:
                    closest, weights, normal = closest_triangle(b.center, vertices)
                else:
                    closest, t = closest_segment(b.center, vertices[..., 0, :], vertices[..., 1, :])
                    weights = torch.stack((1 - t, t), dim=-1)
                    normal = self._axis
                delta = closest - b.center
                old_delta = dot_barycentric(weights, select_rows(old, rows, axis=1)) - old_b.center
                distance, normal = _normal(delta, old_delta, normal)
                point = b.center + b.shape.radius * normal
                self._add(_soft_anchor(rows, weights), b.anchor(point), a.entity, b.shape.entity,
                          normal, radius - distance, distance < radius)
        else:
            self._soft_convex(a, b, old_b, x, old)

    def _soft_convex(self, a, b, old_b, x, old):
        for rows in a.points.split(self.config.tile_size):
            points = select_rows(x, rows[:, 0], axis=1)
            broad = _overlap(points, points, b.low[:, None], b.high[:, None], a.thickness)
            distance, normal, closest = self._convex_probe(points, b)
            self._add(_soft_anchor(rows, self._weights[:1]), b.anchor(closest), a.entity, b.shape.entity,
                      normal, a.thickness - distance, broad)
        if a.faces.shape[0]:
            faces = select_rows(x, a.faces, axis=1)
            for ia, ib, valid in self._tiles(faces, b.vertices.unsqueeze(-2), a.thickness):
                rows = select_rows(a.faces, ia)
                point, old_point = gather_batch(b.vertices, ib), gather_batch(old_b.vertices, ib)
                distance, normal, weights = _face_distance(point, gather_batch(x, rows),
                                                           old_point, gather_batch(old, rows))
                self._add(_soft_anchor(rows, weights), b.anchor(point), a.entity, b.shape.entity,
                          -normal, a.thickness - distance, valid)
        edges = select_rows(b.vertices, b.shape.edges, axis=1)
        old_edges = select_rows(old_b.vertices, b.shape.edges, axis=1)
        for ia, ib, valid in self._tiles(select_rows(x, a.edges, axis=1), edges, a.thickness):
            rows = select_rows(a.edges, ia)
            paired = gather_batch(edges, ib)
            distance, normal, wa, wb = _edge_distance(gather_batch(x, rows), paired,
                                                       gather_batch(old, rows), gather_batch(old_edges, ib), self._axis)
            point = dot_barycentric(wb, paired)
            self._add(_soft_anchor(rows, wa), b.anchor(point), a.entity, b.shape.entity,
                      normal, a.thickness - distance, valid)
