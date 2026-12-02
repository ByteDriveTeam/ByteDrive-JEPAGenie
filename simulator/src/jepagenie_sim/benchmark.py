"""刚软混合示例、独立计时与相同迭代预算的质量对照。

模块: src/jepagenie_sim/benchmark.py
依赖: numpy, torch, scene, simulator, state
读取配置: benchmark, simulation
对外接口: demo_scene, run_demo, benchmark, compare_substeps
"""

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import replace
from time import perf_counter

import numpy as np
import torch

from .mesh import Mesh
from .scene import Collider, SceneBuilder
from .simulator import Simulator
from .state import StepStatus


def _cloth():
    points = [(0.14 + j * 0.025, (i - 1.5) * 0.025, 0.027 + j * 0.008)
              for i in range(4) for j in range(4)]
    faces = []
    for i in range(3):
        for j in range(3):
            a = i * 4 + j
            faces.extend(((a, a + 1, a + 4), (a + 1, a + 5, a + 4)))
    return Mesh(points, triangles=faces, name='cloth-grid')


def demo_scene():
    """构造含堆叠、布料、绳索与四面体的固定混合场景。"""
    scene = SceneBuilder()
    box = Collider.box((0.04, 0.04, 0.04))
    scene.add_rigid('floor', Collider.plane(), mode='static')
    scene.add_rigid('lower-box', box, position=(0, 0, 0.04), mass_kg=0.4)
    scene.add_rigid('upper-box', box, position=(0.006, 0, 0.121), mass_kg=0.28)
    scene.add_soft('cloth', _cloth(), density=0.35, fixed_vertices=(3, 15))
    rope = Mesh([(0.26 + i * 0.026, 0.02 * (i % 2), 0.025) for i in range(5)],
                segments=[(i, i + 1) for i in range(4)], name='rope-chain')
    scene.add_soft('rope', rope, density=0.1)
    tet = Mesh([(0.42, 0, 0.006), (0.46, 0, 0.006), (0.42, 0.04, 0.006), (0.42, 0, 0.046)],
               tetrahedra=[(0, 1, 2, 3)], name='tetra-sample')
    scene.add_soft('tetra', tet, density=1000.0)
    return scene.build()


def _synchronize(device):
    if device.type != 'cpu':
        getattr(torch, device.type).synchronize(device)


def _run(simulator, steps):
    for _ in range(steps):
        status = simulator.step()
    return status


def _check_completed(simulator, status):
    invalid = status.cpu().numpy()
    if np.any(invalid != int(StepStatus.OK)):
        values, counts = np.unique(invalid[invalid != 0], return_counts=True)
        errors = {StepStatus(int(value)).name: int(count) for value, count in zip(values, counts, strict=True)}
        raise RuntimeError(f'{simulator.device} 基准场景包含未提交环境: {errors}')


def _device_name(device):
    if device.type == 'cpu':
        return 'CPU'
    return getattr(torch, device.type).get_device_name(device)


def run_demo(config):
    """运行一个环境，返回可直接输出为 JSON 的状态摘要。"""
    scene = demo_scene()
    simulator = Simulator(scene, 1, config)
    status = _run(simulator, config.benchmark.timing_steps)
    _check_completed(simulator, status)
    snapshot = simulator.snapshot().to_numpy()
    return {'device': str(simulator.device), 'device_name': _device_name(simulator.device),
            'steps': int(snapshot['step'][0]), 'time_s': float(snapshot['time_s'][0]),
            'rigid_position_m': snapshot['rigid_position_m'][0].tolist(),
            'soft_vertices': snapshot['soft_position_m'].shape[1],
            'active_contacts': int(snapshot['contacts']['valid'].sum()),
            'minimum_tetra_jacobian': float(snapshot['minimum_tetra_jacobian'][0])}


def _phase_timings(simulator, config, steps):
    elapsed = defaultdict(float)

    @contextmanager
    def timer(name):
        _synchronize(simulator.device)
        start = perf_counter()
        yield
        _synchronize(simulator.device)
        elapsed[name] += perf_counter() - start

    profiled = Simulator(simulator.scene, simulator.batch_size, config, profile=timer)
    profiled.restore(simulator.snapshot())
    _check_completed(profiled, _run(profiled, steps))
    return {name.removeprefix('sim.'): seconds * 1000 / steps for name, seconds in elapsed.items()}


def benchmark(config):
    """分开测量端到端吞吐和显式同步的诊断阶段。"""
    scene = demo_scene()
    setup = config.benchmark
    results = []
    for batch in setup.batch_sizes:
        simulator = Simulator(scene, batch, config)
        device = simulator.device
        accelerator = None if device.type == 'cpu' else getattr(torch, device.type)
        _check_completed(simulator, _run(simulator, setup.warmup_steps))
        if accelerator is not None:
            accelerator.reset_peak_memory_stats(device)
        _synchronize(device)
        start = perf_counter()
        status = _run(simulator, setup.timing_steps)
        _synchronize(device)
        elapsed = perf_counter() - start
        _check_completed(simulator, status)
        peak = None if accelerator is None else accelerator.max_memory_allocated(device) / 1024 ** 2
        updates_per_s = batch * setup.timing_steps / elapsed
        phases = _phase_timings(simulator, config, 1)
        results.append({'device': str(device), 'device_name': _device_name(device), 'batch_size': batch,
                        'torch_cpu_threads': torch.get_num_threads(), 'steps': setup.timing_steps,
                        'step_dt_s': config.simulation.step_dt_s, 'substeps': config.simulation.substeps,
                        'solver_iterations': config.simulation.solver_iterations,
                        'outer_step_ms': elapsed * 1000 / setup.timing_steps,
                        'environment_steps_per_s': updates_per_s,
                        'simulated_seconds_per_wall_second_all_worlds': updates_per_s * config.simulation.step_dt_s,
                        'peak_device_allocated_mib': peak, 'synchronized_phase_ms': phases})
    return results


def _quality_metrics(snapshot, initial, faces):
    cloth = snapshot['soft_position_m'][0]
    delta = cloth[faces[:, 1]] - cloth[faces[:, 0]]
    reference = initial['soft_position_m'][0]
    rest = reference[faces[:, 1]] - reference[faces[:, 0]]
    stretch = np.linalg.norm(delta, axis=-1) / np.linalg.norm(rest, axis=-1) - 1
    contact = snapshot['contacts']
    drift = snapshot['rigid_position_m'][0, 1:, :2] - initial['rigid_position_m'][0, 1:, :2]
    return np.asarray((np.maximum(stretch, 0).max(), np.linalg.norm(drift, axis=-1).max(),
                       np.maximum(-contact['gap_m'][contact['valid']], 0).max(initial=0),
                       abs(float(snapshot['minimum_tetra_jacobian'][0]) - 1)))


def compare_substeps(config):
    """在等物理时长与等约束预算下比较三种子步划分。"""
    scene = demo_scene()
    horizon = config.benchmark.comparison_steps
    results = []
    edges = scene.soft[0].mesh.edges
    for substeps, iterations in ((4, 6), (8, 3), (24, 1)):
        variant = replace(config, simulation=replace(config.simulation, substeps=substeps, solver_iterations=iterations))
        simulator = Simulator(scene, 1, variant)
        _check_completed(simulator, _run(simulator, config.benchmark.warmup_steps))
        simulator.reset()
        initial = simulator.snapshot().to_numpy()
        maxima = np.zeros(4)
        elapsed = 0.0
        _synchronize(simulator.device)
        for _ in range(horizon):
            start = perf_counter()
            status = simulator.step()
            _synchronize(simulator.device)
            elapsed += perf_counter() - start
            maxima = np.maximum(maxima, _quality_metrics(simulator.snapshot().to_numpy(), initial, edges))
        _check_completed(simulator, status)
        results.append(dict(zip(('max_cloth_extension_fraction', 'max_stack_xy_drift_m',
                                 'max_contact_residual_penetration_m', 'max_tetra_volume_error_fraction'),
                                map(float, maxima), strict=True)) |
                       {'device': str(simulator.device), 'substeps': substeps, 'solver_iterations': iterations,
                        'simulated_seconds': horizon * config.simulation.step_dt_s, 'wall_seconds': elapsed})
    return results
