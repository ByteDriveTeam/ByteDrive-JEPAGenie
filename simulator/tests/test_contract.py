"""覆盖配置、Mesh、动作、快照恢复及逐环境事务边界。

模块: tests/test_contract.py
依赖: pytest, numpy, torch, jepagenie_sim
读取配置: simulation, collision
对外接口: pytest 测试
"""

from dataclasses import replace

import numpy as np
import pytest
import torch

from jepagenie_sim import Action, Collider, Mesh, SceneBuilder, Simulator, StepStatus, load_config, load_obj
from jepagenie_sim.benchmark import demo_scene


def _config(**fields):
    return load_config(overrides={'simulation': {'device': 'cpu', 'damping_per_s': 0} | fields})


def _sphere_scene():
    scene = SceneBuilder()
    scene.add_rigid('ball', Collider.sphere(.02), mass_kg=.5, position=(0, 0, 2))
    return scene.build()


def test_settings_overlay_and_path(tmp_path):
    (tmp_path / 'small.yaml').write_text('simulation:\n  step_dt_s: 0.05\n  substeps: 5\n', encoding='utf-8')
    config = load_config('small.yaml', workdir=tmp_path, overrides={'simulation': {'solver_iterations': 2}})
    assert config.simulation.step_dt_s == .05
    assert config.simulation.substep_dt_s == .01
    assert config.simulation.solver_iterations == 2
    with pytest.raises(ValueError, match='工作目录'):
        load_config('small.yaml')
    for bad in (0, -1, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match='step_dt_s'):
            _config(step_dt_s=bad)
    with pytest.raises(ValueError, match='未知配置项'):
        load_config(overrides={'simulation': {'misspelled': 1}})


@pytest.mark.parametrize(('dt', 'substeps'), [(.02, 1), (.01, 2), (.025, 5)])
def test_configured_fall_and_time(dt, substeps):
    sim = Simulator(_sphere_scene(), 2, _config(step_dt_s=dt, substeps=substeps))
    steps = 8
    for _ in range(steps):
        assert sim.step().tolist() == [0, 0]
    h = dt / substeps
    n = steps * substeps
    frame = sim.snapshot().to_numpy()
    np.testing.assert_allclose(frame['rigid_position_m'][:, 0, 2], 2 - .5 * 9.81 * h ** 2 * n * (n + 1), atol=4e-5)
    np.testing.assert_allclose(frame['rigid_linear_velocity_m_s'][:, 0, 2], -9.81 * n * h, atol=8e-5)
    np.testing.assert_equal(frame['time_s'], [steps * dt, steps * dt])


def test_snapshot_resume_isolated_and_transactional():
    sim = Simulator(_sphere_scene(), 2, _config(gravity_m_s2=[0, 0, 0]))
    force = torch.zeros((2, 1, 3))
    force[0, 0, 1] = 3
    action = Action(rigid_force_n=force)
    sim.step(action)
    saved = sim.snapshot()
    sim.step(action)
    future = sim.snapshot()
    sim.restore(saved)
    sim.step(action)
    replay = sim.snapshot()
    torch.testing.assert_close(replay.rigid_position_m, future.rigid_position_m, rtol=0, atol=0)
    assert replay.status.tolist() == [0, 0]
    exported = saved.to_numpy()
    exported['rigid_position_m'].fill(0)
    assert saved.rigid_position_m[0, 0, 2] == 2
    sim.reset([0])
    frame = sim.snapshot()
    assert frame.step.tolist() == [0, 2]
    torch.testing.assert_close(frame.rigid_position_m[1], future.rigid_position_m[1])
    with pytest.raises(ValueError, match='时间或状态'):
        sim.restore(replace(frame, step=torch.tensor([-1, 2])))
    assert sim.snapshot().step.tolist() == [0, 2]
    incompatible = Simulator(_sphere_scene(), 2, _config(step_dt_s=.1))
    with pytest.raises(ValueError, match='物理配置'):
        incompatible.restore(frame)


def test_actions_kinematic_and_nonfinite_separation():
    builder = SceneBuilder()
    builder.add_rigid('mover', Collider.sphere(.02), mode='kinematic')
    builder.add_rigid('dynamic', Collider.sphere(.02), mass_kg=1, position=(0, 0, 5))
    sim = Simulator(builder.build(), 3, _config(step_dt_s=.1, substeps=5, gravity_m_s2=[0, 0, 0]))
    target = torch.tensor([[[.2, 0, 0], [0, 0, 0]], [[1., 0, 0], [0, 0, 0]], [[0., 0, 0], [0, 0, 0]]])
    quat = torch.tensor([[[0., 0, 0, 1], [0, 0, 0, 0]], [[0., 0, 0, 0], [0, 0, 0, 0]],
                         [[1., 0, 0, 0], [0, 0, 0, 0]]])
    force = torch.zeros_like(target)
    force[2, 1, 2] = torch.nan
    result = sim.step(Action(rigid_force_n=force, kinematic_position_m=target, kinematic_orientation_wxyz=quat))
    assert result.tolist() == [StepStatus.OK, StepStatus.INVALID_TARGET, StepStatus.NONFINITE]
    frame = sim.snapshot().to_numpy()
    np.testing.assert_equal(frame['step'], [1, 0, 0])
    np.testing.assert_allclose(frame['rigid_position_m'][0, 0], [.2, 0, 0], atol=1e-6)
    np.testing.assert_allclose(frame['rigid_orientation_wxyz'][0, 0], [0, 0, 0, 1], atol=1e-6)
    np.testing.assert_allclose(frame['rigid_linear_velocity_m_s'][0, 0], [2, 0, 0], atol=1e-5)
    np.testing.assert_allclose(frame['rigid_angular_velocity_rad_s'][0, 0], [0, 0, np.pi / .1], atol=3e-5)
    sim.reset([1, 2])
    assert sim.step().tolist() == [0, 0, 0]


def test_contact_buffer_overflow_preserves_last_state():
    scene = SceneBuilder()
    scene.add_rigid('floor', Collider.plane(), mode='static')
    scene.add_rigid('box', Collider.box((.05, .05, .05)), position=(0, 0, .09), mass_kg=1)
    cfg = load_config(overrides={'simulation': {'device': 'cpu', 'substeps': 1}, 'collision': {'max_contacts': 1}})
    sim = Simulator(scene.build(), 2, cfg)
    sim.step()
    before = sim.snapshot().to_numpy()
    force = torch.zeros((2, 2, 3))
    force[0, 1, 2] = -1000
    status = sim.step(Action(rigid_force_n=force))
    assert status.tolist() == [StepStatus.CONTACT_OVERFLOW, StepStatus.OK]
    after = sim.snapshot().to_numpy()
    np.testing.assert_equal(after['step'], [1, 2])
    np.testing.assert_equal(after['rigid_position_m'][0], before['rigid_position_m'][0])
    assert sim.step().tolist() == [StepStatus.CONTACT_OVERFLOW, StepStatus.OK]
    sim.reset([0])
    assert sim.snapshot().status.tolist() == [0, 0]


def test_candidate_tile_overflow_is_reported():
    config = load_config(overrides={'simulation': {'device': 'cpu', 'substeps': 1},
                                  'collision': {'max_candidates_per_tile': 1}})
    sim = Simulator(demo_scene(), 1, config)
    assert sim.step().item() == StepStatus.CONTACT_OVERFLOW
    assert sim.snapshot().step.item() == 0


def test_obj_and_convex_mesh_errors(tmp_path):
    obj = tmp_path / 'tet.obj'
    obj.write_text('v 0 0 0\nv .1 0 0\nv 0 .1 0\nv 0 0 .1\n'
                   'f 1 2 3\nf -4 -2 -1\nf 1 4 2\nf 2 4 3\n', encoding='utf-8')
    mesh = load_obj(obj.name, workdir=tmp_path)
    collider = Collider.convex(mesh)
    builder = SceneBuilder()
    builder.add_rigid('imported', collider, mass_kg=.3, position=(0, 0, .02), visual_mesh=mesh)
    builder.add_rigid('floor', Collider.plane(), mode='static')
    sim = Simulator(builder.build(), 1, _config())
    for _ in range(8):
        assert sim.step().item() == 0
    assert sim.snapshot().contacts.valid.any().item()
    assert builder.build().describe()['rigid'][0]['visual_mesh']['name'] == 'tet.obj'
    with pytest.raises(ValueError, match='封闭'):
        Collider.convex(Mesh(mesh.vertices[:3], triangles=[(0, 1, 2)], name='open'))
    with pytest.raises(ValueError, match='单元 0'):
        Mesh(mesh.vertices, tetrahedra=[(0, 1, 2, 4)], name='malformed')
    with pytest.raises(ValueError, match='退化'):
        Mesh([(0, 0, 0), (1, 0, 0), (2, 0, 0)], triangles=[(0, 1, 2)], name='flat')
    corrected = Mesh(mesh.vertices, tetrahedra=[(0, 1, 3, 2)])
    assert corrected.elements.tolist() == [[0, 1, 2, 3]]
