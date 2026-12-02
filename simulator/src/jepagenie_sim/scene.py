"""构建共享场景、稳定实体目录和碰撞几何。

模块: src/jepagenie_sim/scene.py
依赖: numpy, mesh, checks.scene_checks
读取配置: —
对外接口: Collider, Scene, SceneBuilder
"""

from dataclasses import dataclass, fields
import hashlib
import json

import numpy as np

from .checks.scene_checks import scalar, vector
from .mesh import Mesh, convex_faces


@dataclass(frozen=True, init=False, eq=False)
class Collider:
    """刚体局部坐标中的球、平面或凸多面体。"""

    kind: str
    offset: tuple
    geometry: tuple | float | Mesh
    faces: np.ndarray | None

    def __init__(self, kind, geometry, *, offset=(0, 0, 0)):
        offset = vector(offset, 3, 'collider.offset')
        faces = None
        if kind == 'sphere':
            geometry = scalar(geometry, 'sphere.radius_m', positive=True)
        elif kind == 'plane':
            normal = np.array(vector(geometry, 3, 'plane.normal'))
            length = np.linalg.norm(normal)
            if not length:
                raise ValueError('plane.normal 不能为零')
            geometry = tuple(normal / length)
        elif kind == 'convex':
            if not isinstance(geometry, Mesh):
                raise TypeError('凸碰撞体需要 Mesh')
            faces = convex_faces(geometry)
        else:
            raise ValueError(f'未知碰撞体类型 {kind}')
        object.__setattr__(self, 'kind', kind)
        object.__setattr__(self, 'offset', offset)
        object.__setattr__(self, 'geometry', geometry)
        object.__setattr__(self, 'faces', faces)

    @classmethod
    def sphere(cls, radius_m, *, offset=(0, 0, 0)):
        """创建具有米制半径的球形碰撞体。"""
        return cls('sphere', radius_m, offset=offset)

    @classmethod
    def plane(cls, normal=(0, 0, 1), *, offset=(0, 0, 0)):
        """创建朝法向开放、另一侧为实体的无限平面。"""
        return cls('plane', normal, offset=offset)

    @classmethod
    def convex(cls, mesh, *, offset=(0, 0, 0)):
        """使用封闭三角凸网格作为实际碰撞几何。"""
        return cls('convex', mesh, offset=offset)

    @classmethod
    def box(cls, half_extents_m, *, offset=(0, 0, 0)):
        """用三个轴向半长构造盒形凸碰撞体。"""
        half = np.asarray(vector(half_extents_m, 3, 'box.half_extents_m'))
        if np.any(half <= 0):
            raise ValueError('box.half_extents_m 必须为正')
        corners = np.asarray([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                              [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])
        faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
                 (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
        return cls.convex(Mesh(corners * half, triangles=faces, name='box'), offset=offset)


@dataclass(frozen=True)
class Rigid:
    """刚体初态、质量、惯性及碰撞体集合。"""

    id: int
    name: str
    mode: str
    colliders: tuple[Collider, ...]
    position: tuple
    orientation: tuple
    linear_velocity: tuple
    angular_velocity: tuple
    mass_kg: float
    inertia_kg_m2: tuple
    friction: float | None
    visual_mesh: Mesh | None


@dataclass(frozen=True)
class Soft:
    """软体初态、网格、固定点和材料覆盖。"""

    id: int
    name: str
    mesh: Mesh
    offset: tuple
    linear_velocity: tuple
    density: float
    fixed_vertices: tuple[int, ...]
    stretch_compliance: float | None
    bend_compliance: float | None
    shear_modulus_pa: float | None
    volumetric_stiffness_pa: float | None
    thickness_m: float | None
    friction: float | None


def _manifest(value):
    if isinstance(value, Mesh):
        return {'name': value.name, 'kind': value.kind, 'vertices': value.vertices.tolist(),
                'elements': value.elements.tolist()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (Rigid, Soft, Collider)):
        return {field.name: _manifest(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, tuple):
        return [_manifest(element) for element in value]
    return value


@dataclass(frozen=True)
class Scene:
    """不可变的共享场景，实体 ID 由添加顺序决定。"""

    rigid: tuple[Rigid, ...]
    soft: tuple[Soft, ...]
    id: str

    def describe(self):
        """返回独立的 JSON 兼容场景目录，含几何与实体初态。"""
        return {'version': 1, 'scene_id': self.id, 'rigid': _manifest(self.rigid), 'soft': _manifest(self.soft)}


def _inertia(colliders, mass):
    if len(colliders) == 1 and colliders[0].kind == 'sphere':
        collider = colliders[0]
        origin = np.asarray(collider.offset)
        return tuple(0.4 * mass * collider.geometry ** 2 + mass * (origin @ origin - origin ** 2))
    bounds = []
    for shape in colliders:
        offset = np.asarray(shape.offset)
        if shape.kind == 'sphere':
            bounds.append((offset - shape.geometry, offset + shape.geometry))
        else:
            points = shape.geometry.vertices + offset
            bounds.append((points.min(axis=0), points.max(axis=0)))
    low = np.min([item[0] for item in bounds], axis=0)
    high = np.max([item[1] for item in bounds], axis=0)
    squares = (high - low) ** 2
    origin = (low + high) / 2
    return tuple((mass / 12) * (squares.sum() - squares) + mass * (origin @ origin - origin ** 2))


def _optional(value, name, *, positive=False):
    return None if value is None else scalar(value, name, positive=positive)


class SceneBuilder:
    """注册实体与资产并生成带内容身份的共享场景。"""

    def __init__(self):
        self._rigid = []
        self._soft = []
        self._names = set()

    def _next_id(self, name):
        if not isinstance(name, str) or not name or name in self._names:
            raise ValueError(f'实体名称为空或重复: {name!r}')
        return len(self._names)

    def add_rigid(self, name, colliders, *, mode='dynamic', position=(0, 0, 0), orientation=(1, 0, 0, 0),
                  linear_velocity=(0, 0, 0), angular_velocity=(0, 0, 0), mass_kg=None,
                  inertia_kg_m2=None, friction=None, visual_mesh=None):
        """添加刚体，返回稳定实体 ID。动态刚体必须提供质量。"""
        entity_id = self._next_id(name)
        colliders = (colliders,) if isinstance(colliders, Collider) else tuple(colliders)
        if not colliders or any(not isinstance(item, Collider) for item in colliders):
            raise ValueError(f'{name}: 需要一个或多个 Collider')
        if mode not in ('dynamic', 'static', 'kinematic'):
            raise ValueError(f'{name}: 刚体模式无效 {mode!r}')
        if any(shape.kind == 'plane' for shape in colliders) and mode == 'dynamic':
            raise ValueError(f'{name}: 无限平面仅支持静态或运动学模式')
        if visual_mesh is not None and not isinstance(visual_mesh, Mesh):
            raise TypeError(f'{name}: visual_mesh 需要 Mesh')
        if mode == 'dynamic' and mass_kg is None:
            raise ValueError(f'{name}: 动态刚体需要 mass_kg')
        mass = scalar(mass_kg, f'{name}.mass_kg', positive=True) if mode == 'dynamic' else 0.0
        if mode == 'dynamic':
            inertia = _inertia(colliders, mass) if inertia_kg_m2 is None else inertia_kg_m2
            inertia = vector(inertia, 3, f'{name}.inertia_kg_m2')
            if min(inertia) <= 0:
                raise ValueError(f'{name}: 三个主轴转动惯量必须为正')
        else:
            inertia = (0.0, 0.0, 0.0)
        quat = np.asarray(vector(orientation, 4, f'{name}.orientation'))
        norm = np.linalg.norm(quat)
        if not norm:
            raise ValueError(f'{name}: 四元数不能为零')
        self._rigid.append(Rigid(
            entity_id, name, mode, colliders, vector(position, 3, f'{name}.position'), tuple(quat / norm),
            vector(linear_velocity, 3, f'{name}.linear_velocity'), vector(angular_velocity, 3, f'{name}.angular_velocity'),
            mass, inertia, _optional(friction, f'{name}.friction'), visual_mesh,
        ))
        self._names.add(name)
        return entity_id

    def add_soft(self, name, mesh, *, density, offset=(0, 0, 0), linear_velocity=(0, 0, 0), fixed_vertices=(),
                 stretch_compliance=None, bend_compliance=None, shear_modulus_pa=None,
                 volumetric_stiffness_pa=None, thickness_m=None, friction=None):
        """添加软体。密度按拓扑为 kg/m、kg/m² 或 kg/m³。"""
        entity_id = self._next_id(name)
        if not isinstance(mesh, Mesh):
            raise TypeError(f'{name}: 软体需要 Mesh')
        pins = tuple(fixed_vertices)
        if any(isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer))
               or not 0 <= index < len(mesh.vertices) for index in pins):
            raise ValueError(f'{name}: 固定顶点索引无效')
        if mesh.kind == 'tetrahedral' and (stretch_compliance is not None or bend_compliance is not None):
            raise ValueError(f'{name}: 四面体使用 shear_modulus_pa 和 volumetric_stiffness_pa')
        if mesh.kind != 'tetrahedral' and (shear_modulus_pa is not None or volumetric_stiffness_pa is not None):
            raise ValueError(f'{name}: 布料或绳索使用 stretch_compliance 和 bend_compliance')
        self._soft.append(Soft(
            entity_id, name, mesh, vector(offset, 3, f'{name}.offset'), vector(linear_velocity, 3, f'{name}.linear_velocity'),
            scalar(density, f'{name}.density', positive=True), tuple(sorted(set(map(int, pins)))),
            _optional(stretch_compliance, f'{name}.stretch_compliance'), _optional(bend_compliance, f'{name}.bend_compliance'),
            _optional(shear_modulus_pa, f'{name}.shear_modulus_pa', positive=True),
            _optional(volumetric_stiffness_pa, f'{name}.volumetric_stiffness_pa', positive=True),
            _optional(thickness_m, f'{name}.thickness_m', positive=True), _optional(friction, f'{name}.friction'),
        ))
        self._names.add(name)
        return entity_id

    def build(self):
        """冻结当前定义，按资产与实体内容计算场景 SHA-256。"""
        if not self._names:
            raise ValueError('场景至少需要一个实体')
        rigid, soft = tuple(self._rigid), tuple(self._soft)
        payload = json.dumps((_manifest(rigid), _manifest(soft)), sort_keys=True, separators=(',', ':'), allow_nan=False)
        return Scene(rigid, soft, hashlib.sha256(payload.encode('utf-8')).hexdigest())
