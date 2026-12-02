"""批量最近点、凸网格有符号距离与分离轴运算。

模块: src/jepagenie_sim/geometry.py
依赖: torch, math3d
读取配置: —
对外接口: closest_segment, closest_edges, closest_triangle, convex_probe, separating_axis
"""

import torch

from .math3d import cross, dot, select_rows, unit


def closest_segment(point, first, second):
    """返回点在线段内的最近点和第二个顶点的权重。"""
    edge = second - first
    t = (dot(point - first, edge) / dot(edge, edge).clamp_min(1e-20)).clamp(0, 1)
    return first + t * edge, t.squeeze(-1)


def closest_edges(a, b):
    """返回两条有限线段的最近点和插值参数，包含平行边。"""
    a0, a1 = a.unbind(-2)
    b0, b1 = b.unbind(-2)
    u, v, w = a1 - a0, b1 - b0, a0 - b0
    uu, vv, uv = dot(u, u), dot(v, v), dot(u, v)
    uw, vw = dot(u, w), dot(v, w)
    area = cross(u, v)
    det = dot(area, area)
    s = torch.where(det > 1e-7 * uu * vv, (uv * vw - vv * uw) / det.clamp_min(1e-30), 0)
    s = s.clamp(0, 1)
    t = (uv * s + vw) / vv.clamp_min(1e-20)
    s = torch.where(t < 0, (-uw / uu.clamp_min(1e-20)).clamp(0, 1), s)
    s = torch.where(t > 1, ((uv - uw) / uu.clamp_min(1e-20)).clamp(0, 1), s)
    s = torch.where(vv <= 1e-20, (-uw / uu.clamp_min(1e-20)).clamp(0, 1), s)
    t = t.clamp(0, 1)
    return a0 + s * u, b0 + t * v, s.squeeze(-1), t.squeeze(-1)


def closest_triangle(point, triangle):
    """返回最近点、重心坐标及所在面的单位法向。"""
    a, b, c = triangle.unbind(-2)
    u, v = b - a, c - a
    w = point - a
    raw_normal = cross(u, v)
    det = dot(raw_normal, raw_normal)
    safe = det.clamp_min(1e-30)
    t = dot(cross(w, v), raw_normal) / safe
    s = dot(cross(u, w), raw_normal) / safe
    plane = torch.cat((1 - t - s, t, s), dim=-1)
    inside = (plane >= 0).all(dim=-1, keepdim=True) & (det > 1e-30)
    ab, tab = closest_segment(point, a, b)
    bc, tbc = closest_segment(point, b, c)
    ca, tca = closest_segment(point, c, a)
    zeros = torch.zeros_like(tab)
    sides = torch.stack((torch.stack((1 - tab, tab, zeros), dim=-1),
                         torch.stack((zeros, 1 - tbc, tbc), dim=-1),
                         torch.stack((tca, zeros, 1 - tca), dim=-1)), dim=-2)
    distances = (torch.stack((ab, bc, ca), dim=-2) - point.unsqueeze(-2)).square().sum(-1)
    index = distances.argmin(dim=-1, keepdim=True).unsqueeze(-1).expand(*distances.shape[:-1], 1, 3)
    weights = torch.where(inside, plane, sides.gather(-2, index).squeeze(-2))
    return (triangle * weights.unsqueeze(-1)).sum(dim=-2), weights, unit(raw_normal)


def convex_probe(points, vertices, faces, normals, tile_size, *, exact=True):
    """返回外正内负的凸网格距离、外法向和最近边界点。"""
    top_distance = points.new_full(points.shape[:-1], -torch.inf)
    nearest_distance = points.new_full(points.shape[:-1], torch.inf)
    top_normal = torch.zeros_like(points)
    nearest = torch.zeros_like(points)
    for first in range(0, faces.shape[0], tile_size):
        rows = faces[first:first + tile_size]
        triangles = select_rows(vertices, rows, axis=1)
        axes = normals[:, first:first + tile_size]
        signed = dot(points[:, :, None] - triangles[:, None, :, 0], axes[:, None]).squeeze(-1)
        distance, feature = signed.max(dim=-1)
        normal = axes.gather(1, feature.unsqueeze(-1).expand(-1, -1, 3))
        top_normal = torch.where((distance > top_distance).unsqueeze(-1), normal, top_normal)
        top_distance = torch.maximum(distance, top_distance)
        if exact:
            projected, _, _ = closest_triangle(points[:, :, None], triangles[:, None])
            distances = (points[:, :, None] - projected).square().sum(-1)
            distances, feature = distances.min(dim=-1)
            index = feature[..., None, None].expand(-1, -1, 1, 3)
            selected = projected.gather(-2, index).squeeze(-2)
            nearest = torch.where((distances < nearest_distance).unsqueeze(-1), selected, nearest)
            nearest_distance = torch.minimum(distances, nearest_distance)
    nearest_plane = points - top_distance.unsqueeze(-1) * top_normal
    if not exact:
        return top_distance, top_normal, nearest_plane
    inside = top_distance <= 0
    direction = torch.where((nearest_distance > 1e-20).unsqueeze(-1), unit(points - nearest), top_normal)
    return (torch.where(inside, top_distance, nearest_distance.sqrt()),
            torch.where(inside.unsqueeze(-1), top_normal, direction),
            torch.where(inside.unsqueeze(-1), nearest_plane, nearest))


def separating_axis(a, b, tile_size):
    """返回凸体 B 指向 A 的最浅分离方向和重叠深度。"""
    best = a.vertices.new_full((len(a.vertices),), torch.inf)
    normal = a.vertices.new_zeros((len(a.vertices), 3))
    edges_a, edges_b = a.directions, b.directions
    axes = torch.cat((a.normals, b.normals), dim=1)
    edge_axes = edges_a.shape[1] * edges_b.shape[1]
    count = axes.shape[1]
    for first in range(0, count + edge_axes, tile_size):
        last = min(first + tile_size, count + edge_axes)
        directions = axes[:, first:min(last, count)]
        if last > count:
            ids = torch.arange(max(first - count, 0), last - count, device=axes.device)
            rows, cols = ids // edges_b.shape[1], ids % edges_b.shape[1]
            paired = cross(select_rows(edges_a, rows, axis=1), select_rows(edges_b, cols, axis=1))
            directions = torch.cat((directions, paired), dim=1)
        valid = dot(directions, directions).squeeze(-1) > 1e-12
        directions = unit(directions)
        projected_a = a.vertices @ directions.transpose(1, 2)
        projected_b = b.vertices @ directions.transpose(1, 2)
        positive = projected_b.amax(dim=1) - projected_a.amin(dim=1)
        negative = projected_a.amax(dim=1) - projected_b.amin(dim=1)
        overlap = torch.where(valid, torch.minimum(positive, negative), torch.inf)
        value, index = overlap.min(-1)
        direction = directions.gather(1, index[:, None, None].expand(-1, 1, 3)).squeeze(1)
        side = (positive <= negative).gather(1, index[:, None])
        direction = torch.where(side, direction, -direction)
        normal = torch.where((value < best).unsqueeze(-1), direction, normal)
        best = torch.minimum(value, best)
    return normal, best
