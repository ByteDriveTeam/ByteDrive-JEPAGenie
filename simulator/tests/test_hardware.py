"""在实际设备上对照混合场景、快照续跑和设备端容量标记。

模块: tests/test_hardware.py
依赖: numpy, pytest, torch, jepagenie_sim
读取配置: simulation, collision
对外接口: pytest 测试
"""

import numpy as np
import pytest
import torch

from jepagenie_sim import Action, Collider, Mesh, SceneBuilder, Simulator, StepStatus, load_config
from jepagenie_sim.benchmark import demo_scene


def _config(device, **collision):
    return load_config(overrides={'simulation': {'device': device, 'substeps': 1, 'solver_iterations': 2},
                                  'collision': collision})


@pytest.mark.parametrize('backend', ('xpu', 'cuda'))
def test_batched_accelerator_matches_cpu(backend):
    if not getattr(torch, backend).is_available():
        pytest.skip(f'{backend} unavailable')
    scene = demo_scene()
    reference = Simulator(scene, 2, _config('cpu'))
    sim = Simulator(scene, 2, _config(backend))
    for _ in range(3):
        reference.step()
        sim.step()
    saved = sim.snapshot()
    accelerator = saved.to_numpy()
    cpu = reference.snapshot().to_numpy()
    assert accelerator['status'].tolist() == cpu['status'].tolist() == [0, 0]
    for key in ('rigid_position_m', 'soft_position_m', 'minimum_tetra_jacobian'):
        np.testing.assert_allclose(accelerator[key], cpu[key], atol=3e-4, rtol=2e-4)
        np.testing.assert_allclose(accelerator[key][0], accelerator[key][1], atol=1e-5, rtol=0)
    sim.step()
    ahead = sim.snapshot().to_numpy()
    sim.restore(saved)
    sim.step()
    replayed = sim.snapshot().to_numpy()
    for name in ('rigid_position_m', 'soft_position_m'):
        np.testing.assert_allclose(replayed[name], ahead[name], atol=1e-5)
    sim.reset([0])
    reset = sim.snapshot().to_numpy()
    assert reset['step'].tolist() == [0, 4]
    np.testing.assert_array_equal(reset['rigid_position_m'][1], replayed['rigid_position_m'][1])


def test_explicit_xpu_capacity_is_per_environment():
    if not torch.xpu.is_available():
        pytest.skip('xpu unavailable')
    builder = SceneBuilder()
    builder.add_rigid('plane', Collider.plane(), mode='static')
    builder.add_rigid('box', Collider.box((.05, .05, .05)), position=(0, 0, .10), mass_kg=1)
    sim = Simulator(builder.build(), 2, _config('xpu:0', max_contacts=1))
    force = torch.zeros((2, 2, 3))
    force[0, 1, 2] = -5000
    result = sim.step(Action(rigid_force_n=force.to(sim.device))).cpu().tolist()
    assert result == [StepStatus.CONTACT_OVERFLOW, StepStatus.OK]
    assert sim.snapshot().to_numpy()['step'].tolist() == [0, 1]
    assert Simulator(builder.build(), 1, _config('gpu')).device.type == 'xpu'


def test_single_xpu_skips_separated_pair_and_recovers_contact():
    if not torch.xpu.is_available():
        pytest.skip('xpu unavailable')
    builder = SceneBuilder()
    ball = builder.add_rigid('mover', Collider.sphere(.05), mode='kinematic', position=(.3, 0, 0))
    rope = builder.add_soft('rope', Mesh([[-.1, 0, .049], [.1, 0, .049]], segments=[(0, 1)]), density=.2)
    scene = builder.build()
    results = []
    for device in ('cpu', 'xpu'):
        sim = Simulator(scene, 1, _config(device))
        assert sim.step().item() == StepStatus.OK
        assert not sim.snapshot().contacts.valid.any().item()
        target = torch.zeros((1, 1, 3), device=sim.device)
        assert sim.step(Action(kinematic_position_m=target)).item() == StepStatus.OK
        frame = sim.snapshot().to_numpy()
        rows = frame['contacts']
        assert [rope, ball] in rows['entity_ids'][rows['valid']].tolist()
        results.append(frame['soft_position_m'])
    np.testing.assert_allclose(*results, atol=2e-6)
