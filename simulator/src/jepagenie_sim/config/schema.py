"""配置类型与静态校验。

模块: src/jepagenie_sim/config/schema.py
依赖: 标准库
读取配置: simulation, collision, materials, benchmark
对外接口: Config, parse_config
"""

from dataclasses import dataclass
import math
import re


@dataclass(frozen=True)
class SimulationConfig:
    """动作周期与设备设置。"""

    device: str
    step_dt_s: float
    substeps: int
    solver_iterations: int
    gravity_m_s2: tuple[float, float, float]
    damping_per_s: float

    @property
    def substep_dt_s(self):
        """实际积分步长，单位为秒。"""
        return self.step_dt_s / self.substeps


@dataclass(frozen=True)
class CollisionConfig:
    """碰撞厚度、摩擦及工作区尺寸。"""

    tile_size: int
    max_candidates_per_tile: int
    max_contacts: int
    thickness_m: float
    friction: float


@dataclass(frozen=True)
class MaterialConfig:
    """柔体材料默认参数。"""

    stretch_compliance: float
    bend_compliance: float
    shear_modulus_pa: float
    volumetric_stiffness_pa: float


@dataclass(frozen=True)
class BenchmarkConfig:
    """离线示例与测量预算。"""

    batch_sizes: tuple[int, ...]
    warmup_steps: int
    timing_steps: int
    comparison_steps: int


@dataclass(frozen=True)
class Config:
    """完整且冻结的子项目配置。"""

    simulation: SimulationConfig
    collision: CollisionConfig
    materials: MaterialConfig
    benchmark: BenchmarkConfig


def _real(value, key, *, positive=False, signed=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f'{key} 必须是有限数值')
    if (positive and value <= 0) or (not signed and value < 0):
        raise ValueError(f'{key} 超出有效范围')
    return float(value)


def _integer(value, key):
    if type(value) is not int or value < 1:
        raise ValueError(f'{key} 必须是正整数')
    return value


def parse_config(values):
    """校验合并后的配置及派生子步长度。"""
    sim = values['simulation']
    device = sim['device']
    if not isinstance(device, str) or not re.fullmatch(r'auto|gpu|cpu|(?:xpu|cuda)(?::[0-9]+)?', device.lower()):
        raise ValueError('simulation.device 应为 auto、gpu、cpu、xpu[:N] 或 cuda[:N]')
    gravity = sim['gravity_m_s2']
    if not isinstance(gravity, (list, tuple)) or len(gravity) != 3:
        raise ValueError('simulation.gravity_m_s2 必须包含 XYZ 三个分量')
    simulation = SimulationConfig(
        device.lower(), _real(sim['step_dt_s'], 'simulation.step_dt_s', positive=True),
        _integer(sim['substeps'], 'simulation.substeps'),
        _integer(sim['solver_iterations'], 'simulation.solver_iterations'),
        tuple(_real(component, 'simulation.gravity_m_s2', signed=True) for component in gravity),
        _real(sim['damping_per_s'], 'simulation.damping_per_s'),
    )
    # FP32 的 h² 必须能直接用于柔度缩放。
    if not 1e-19 <= simulation.substep_dt_s <= 1e19:
        raise ValueError('物理子步长度超出 float32 求解范围')
    collision = values['collision']
    material = values['materials']
    benchmark = values['benchmark']
    sizes = benchmark['batch_sizes']
    if not isinstance(sizes, (list, tuple)) or not sizes:
        raise ValueError('benchmark.batch_sizes 必须为非空整数列表')
    return Config(
        simulation,
        CollisionConfig(
            _integer(collision['tile_size'], 'collision.tile_size'),
            _integer(collision['max_candidates_per_tile'], 'collision.max_candidates_per_tile'),
            _integer(collision['max_contacts'], 'collision.max_contacts'),
            _real(collision['thickness_m'], 'collision.thickness_m', positive=True),
            _real(collision['friction'], 'collision.friction'),
        ),
        MaterialConfig(
            _real(material['stretch_compliance'], 'materials.stretch_compliance'),
            _real(material['bend_compliance'], 'materials.bend_compliance'),
            _real(material['shear_modulus_pa'], 'materials.shear_modulus_pa', positive=True),
            _real(material['volumetric_stiffness_pa'], 'materials.volumetric_stiffness_pa', positive=True),
        ),
        BenchmarkConfig(
            tuple(_integer(size, 'benchmark.batch_sizes') for size in sizes),
            _integer(benchmark['warmup_steps'], 'benchmark.warmup_steps'),
            _integer(benchmark['timing_steps'], 'benchmark.timing_steps'),
            _integer(benchmark['comparison_steps'], 'benchmark.comparison_steps'),
        ),
    )
