"""不可变网格资产及三角 OBJ 加载入口。

模块: src/jepagenie_sim/mesh.py
依赖: numpy, config, checks.scene_checks
读取配置: —
对外接口: Mesh, load_obj
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .checks.scene_checks import check_elements, check_measure
from .config import resolve_path


def _read_only(array):
    array.setflags(write=False)
    return array


@dataclass(frozen=True, eq=False, init=False)
class Mesh:
    """米制顶点及一类拓扑。四面体输入统一为正方向。"""

    name: str
    vertices: np.ndarray
    elements: np.ndarray
    kind: str
    surface: np.ndarray
    edges: np.ndarray
    measures: np.ndarray

    def __init__(self, vertices, *, segments=None, triangles=None, tetrahedra=None, name='mesh'):
        vertices = np.asarray(vertices, dtype=np.float64)
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
                or np.any(~np.isfinite(vertices)) or np.any(np.abs(vertices) > np.finfo(np.float32).max)):
            raise ValueError(f'{name}: 顶点必须为非空有限 [V,3] 数组')
        # 在实际使用的 float32 顶点上检查退化，避免大坐标下不同顶点舍入为同一点。
        vertices = vertices.astype(np.float32)
        exact = vertices.astype(np.float64)
        topology = [(kind, cells, width) for kind, cells, width in (
            ('rope', segments, 2), ('cloth', triangles, 3), ('tetrahedral', tetrahedra, 4),
        ) if cells is not None]
        if len(topology) != 1:
            raise ValueError(f'{name}: 必须提供一种拓扑（segments、triangles 或 tetrahedra）')
        kind, cells, width = topology[0]
        elements = check_elements(exact, cells, width, name)
        offsets = exact[elements[:, 1:]] - exact[elements[:, :1]]
        if width == 2:
            measure = np.linalg.norm(offsets[:, 0], axis=-1)
            surface = np.empty((0, 3), dtype=np.int64)
        elif width == 3:
            measure = np.linalg.norm(np.cross(offsets[:, 0], offsets[:, 1]), axis=-1) / 2
            surface = elements
            if np.any(_edge_counts(elements)[1] > 2):
                raise ValueError(f'{name}: 三角网格存在关联超过两个面的边')
        else:
            measure = np.linalg.det(offsets) / 6
            check_measure(measure, 3, exact, name)
            negative = measure < 0
            elements[negative, 2:] = elements[negative, 2:][:, ::-1]
            measure = np.abs(measure)
            surface = _tet_surface(elements, name)
        check_measure(measure, width - 1, exact, name)
        edge_source = elements if width < 4 else surface
        edges = np.unique(np.sort(np.concatenate([edge_source[:, pair] for pair in
                          combinations(range(edge_source.shape[1]), 2)]), axis=1), axis=0)
        object.__setattr__(self, 'name', str(name))
        object.__setattr__(self, 'vertices', _read_only(vertices))
        object.__setattr__(self, 'elements', _read_only(elements))
        object.__setattr__(self, 'kind', kind)
        object.__setattr__(self, 'surface', _read_only(surface))
        object.__setattr__(self, 'edges', _read_only(edges))
        object.__setattr__(self, 'measures', _read_only(measure))


def _edge_counts(triangles):
    edges = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
    return np.unique(np.sort(edges, axis=-1), axis=0, return_counts=True)


def _tet_surface(elements, name):
    faces = {}
    for index, (a, b, c, d) in enumerate(elements):
        for face in ((b, c, d), (a, d, c), (a, b, d), (a, c, b)):
            key = tuple(sorted(face))
            face = tuple(np.roll(face, -face.index(min(face))))
            shared = faces.setdefault(key, [])
            if len(shared) >= 2 or (shared and shared[0] == face):
                raise ValueError(f'{name}: 四面体 {index} 在共享面 {key} 的拓扑不合法')
            shared.append(face)
    return np.asarray([values[0] for values in faces.values() if len(values) == 1], dtype=np.int64).reshape(-1, 3)


def convex_faces(mesh):
    """检验封闭凸网格并返回朝外的面索引，允许三角面原始朝向混合。"""
    if mesh.kind != 'cloth' or not np.all(_edge_counts(mesh.surface)[1] == 2):
        raise ValueError(f'{mesh.name}: 凸碰撞体需要封闭三角网格')
    vertices = mesh.vertices.astype(np.float64)
    faces = mesh.surface.copy()
    scale = float(np.ptp(vertices, axis=0).max())
    tolerance = 1e-6 * scale
    center = vertices.mean(axis=0)
    if np.linalg.matrix_rank(vertices - center, tol=tolerance) != 3:
        raise ValueError(f'{mesh.name}: 凸碰撞网格需要非零体积')
    for face_index, face in enumerate(faces):
        a, b, c = vertices[face]
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal)
        if np.dot(normal, center - a) > 0:
            faces[face_index, 1:] = face[1:][::-1]
            normal = -normal
        if np.any((vertices - a) @ normal > tolerance):
            raise ValueError(f'{mesh.name}: 面 {face_index} 未通过凸性校验')
    return _read_only(faces)


def load_obj(path, *, workdir=None):
    """读取三角 OBJ 的几何索引，支持正负索引及 v/vt/vn 写法。"""
    source = resolve_path(path, workdir)
    vertices, triangles = [], []
    with source.open(encoding='utf-8-sig') as stream:
        for number, line in enumerate(stream, 1):
            tokens = line.partition('#')[0].split()
            if not tokens:
                continue
            try:
                if tokens[0] == 'v':
                    if len(tokens) != 4:
                        raise ValueError('v 必须有三个坐标')
                    vertices.append(tuple(map(float, tokens[1:])))
                elif tokens[0] == 'f':
                    if len(tokens) != 4:
                        raise ValueError('f 必须为三角面')
                    refs = [int(token.split('/')[0]) for token in tokens[1:]]
                    if any(ref == 0 or ref < -len(vertices) for ref in refs):
                        raise ValueError('顶点索引无效')
                    triangles.append([ref - 1 if ref > 0 else len(vertices) + ref for ref in refs])
            except ValueError as error:
                raise ValueError(f'{source}:{number}: {error}') from error
    return Mesh(vertices, triangles=triangles, name=source.name)
