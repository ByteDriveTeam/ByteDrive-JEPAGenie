"""验证刚体转动、刚软双向作用、自接触与体积软体恢复。

模块: tests/test_physics.py
依赖: dataclasses, numpy, torch, jepagenie_sim
读取配置: simulation, collision
对外接口: pytest 测试
"""

from dataclasses import replace

import numpy as np
import torch

from jepagenie_sim import Action, Collider, Mesh, SceneBuilder, Simulator, load_config
from jepagenie_sim.benchmark import demo_scene
from jepagenie_sim.elastic import _dihedral
from jepagenie_sim.geometry import closest_triangle


def _config(*, gravity=0, **settings):
    return load_config(overrides={'simulation': {'device': 'cpu', 'gravity_m_s2': [0, 0, gravity],
                                                 'damping_per_s': 0} | settings})


def _advance(sim, count, action=None):
    for _ in range(count):
        assert sim.step(action).item() == 0
    return sim.snapshot().to_numpy()


def test_box_stack_retains_support_and_orientation():
    sim = Simulator(demo_scene(), 1, _config(gravity=-9.81))
    result = _advance(sim, 45)
    xyz = result['rigid_position_m'][0, 1:]
    np.testing.assert_allclose(xyz[:, 2], [.04, .12], atol=.003)
    np.testing.assert_allclose(xyz[:, :2], [[0, 0], [.006, 0]], atol=.003)
    assert np.all(np.abs(result['rigid_orientation_wxyz'][0, 1:, 1:]) < .025)
    contact = result['contacts']
    assert contact['valid'].sum() >= 8
    assert contact['gap_m'][contact['valid']].min() > -.003


def test_eccentric_hit_rotates_box():
    scene = SceneBuilder()
    box = scene.add_rigid('box', Collider.box((.05, .05, .05)), mass_kg=.35, friction=0)
    ball = scene.add_rigid('hit', Collider.sphere(.02), mass_kg=.2, position=(-.09, .031, .01),
                           linear_velocity=(.5, 0, 0), friction=0)
    sim = Simulator(scene.build(), 1, _config())
    seen = False
    for _ in range(10):
        frame = _advance(sim, 1)
        contact = frame['contacts']
        seen |= any(set(ids) == {ball, box} for ids in contact['entity_ids'][contact['valid']])
    assert seen
    assert abs(frame['rigid_angular_velocity_rad_s'][0, 0, 2]) > .2
    assert frame['rigid_linear_velocity_m_s'][0, 0, 0] > .03


def test_sphere_and_rope_exchange_linear_momentum():
    scene = SceneBuilder()
    scene.add_rigid('ball', Collider.sphere(.05), mass_kg=.2, friction=0)
    rope = Mesh([[-.1, 0, .049], [.1, 0, .049]], segments=[(0, 1)])
    scene.add_soft('rope', rope, density=1, friction=0, thickness_m=.001)
    sim = Simulator(scene.build(), 1, _config(substeps=1))
    frame = _advance(sim, 1)
    ball_v = frame['rigid_linear_velocity_m_s'][0, 0]
    rope_v = frame['soft_velocity_m_s'][0]
    assert ball_v[2] < -.02
    assert rope_v[:, 2].min() > .02
    np.testing.assert_allclose(.2 * ball_v + .1 * rope_v.sum(0), 0, atol=5e-7)
    assert frame['contacts']['valid'].any()


def test_rope_crossing_within_one_rope():
    points = [(-.05, 0, 0), (.05, 0, 0), (.05, -.06, .002),
              (0, -.05, .002), (0, .05, .002)]
    mesh = Mesh(points, segments=[(0, 1), (1, 2), (2, 3), (3, 4)])
    scene = SceneBuilder()
    rope = scene.add_soft('crossed', mesh, density=.1, fixed_vertices=[0, 1])
    sim = Simulator(scene.build(), 1, _config(substeps=1))
    frame = _advance(sim, 1)
    contacts = frame['contacts']
    assert any(tuple(row) == (rope, rope) for row in contacts['entity_ids'][contacts['valid']])
    assert frame['soft_position_m'][0, 3:, 2].mean() > .004


def test_folded_cloth_self_contact():
    points = [(x, y, z) for x, z in ((0, 0), (.12, 0), (.12, .004), (0, .004)) for y in (-.04, .04)]
    faces = [(i, i + 1, i + 2) for i in (0, 2, 4)] + [(i + 1, i + 3, i + 2) for i in (0, 2, 4)]
    mesh = Mesh(points, triangles=faces)
    scene = SceneBuilder()
    entity = scene.add_soft('fold', mesh, density=.4, fixed_vertices=[0, 1, 2, 3], thickness_m=.003)
    sim = Simulator(scene.build(), 1, _config(substeps=1, solver_iterations=8))
    frame = _advance(sim, 1)
    contact = frame['contacts']
    assert any(tuple(row) == (entity, entity) for row in contact['entity_ids'][contact['valid']])
    assert frame['soft_position_m'][0, 6:, 2].mean() > .0045
    np.testing.assert_array_equal(frame['soft_position_m'][0, :4], np.asarray(points[:4], dtype=np.float32))


def test_dihedral_gradient_agrees_with_autograd():
    points = torch.tensor([[[.02, .03, .01], [.15, -.01, .07], [.09, .12, .08], [.11, -.13, .10]]],
                          dtype=torch.float64, requires_grad=True)
    angle, gradient = _dihedral(points)
    expected, = torch.autograd.grad(angle.sum(), points)
    torch.testing.assert_close(gradient, expected, rtol=1e-9, atol=1e-9)


def test_triangle_projection_batch_preserves_edge_barycentrics():
    points = torch.tensor([[.3, -.1, .4], [.7, .7, .1], [-.1, .4, .6], [.2, .3, -.2]])
    triangles = torch.tensor([[0., 0, 0], [1, 0, 0], [0, 1, 0]]).expand(4, -1, -1)
    closest, weights, normal = closest_triangle(points, triangles)
    torch.testing.assert_close(closest, torch.tensor([[.3, 0, 0], [.5, .5, 0], [0, .4, 0], [.2, .3, 0]]))
    torch.testing.assert_close(weights, torch.tensor([[.7, .3, 0], [0, .5, .5], [.6, 0, .4], [.5, .2, .3]]))
    torch.testing.assert_close(normal, torch.tensor([[0., 0, 1]]).expand(4, -1))


def test_contact_between_different_soft_meshes():
    scene = SceneBuilder()
    first = scene.add_soft('sheet', Mesh([(-.1, -.1, 0), (.1, -.1, 0), (0, .1, 0)], triangles=[(0, 1, 2)]),
                           density=.4, fixed_vertices=(0, 1, 2))
    second = scene.add_soft('rope', Mesh([(0,0,.003), (0,.15,.003)], segments=[(0, 1)]), density=.1)
    sim = Simulator(scene.build(), 1, _config(substeps=1))
    frame = _advance(sim, 1)
    contact = frame['contacts']
    assert any(set(row) == {first, second} for row in contact['entity_ids'][contact['valid']])
    assert frame['soft_position_m'][0, 3, 2] > .004


def test_sparse_contact_columns_and_snapshot_capacity():
    scene = SceneBuilder()
    horizontal = Mesh([(-.1, 0, 0), (0, 0, 0), (.1, 0, 0)], segments=[(0, 1), (1, 2)])
    vertical = Mesh([(0, -.05, .003), (0, .05, .003)], segments=[(0, 1)])
    first = scene.add_soft('horizontal', horizontal, density=.1, fixed_vertices=(0, 1, 2))
    second = scene.add_soft('vertical', vertical, density=.1)
    config = _config(substeps=1)
    sim = Simulator(scene.build(), 3, config)
    initial = sim.snapshot()
    position = initial.to_numpy()['soft_position_m']
    position[:, 3:, 0] = np.array([-.05, .05, .3])[:, None]
    sim.restore(replace(initial, soft_position_m=torch.from_numpy(position)))

    assert sim.step().tolist() == [0, 0, 0]
    rows = sim.snapshot().contacts
    capacity = config.collision.max_contacts
    assert rows.valid.shape == (3, capacity)
    assert rows.valid.sum(dim=1).tolist() == [1, 1, 0]
    assert rows.entity_ids[rows.valid].tolist() == [[first, second], [first, second]]
    torch.testing.assert_close(rows.point_m[:2, 0, 0], torch.tensor([-.05, .05]))
    for name in ('entity_ids', 'point_m', 'gap_m', 'normal_b_to_a', 'impulse_on_a_n_s'):
        assert not getattr(rows, name)[~rows.valid].any().item()

    force = torch.zeros_like(initial.soft_position_m)
    force[:, 3:, 2] = 1
    assert sim.step(Action(soft_force_n=force)).tolist() == [0, 0, 0]
    assert not sim.snapshot().contacts.valid.any().item()


def test_tetra_block_rest_and_compression_recovery():
    scene = SceneBuilder()
    mesh = Mesh([[0, 0, 0], [.08, 0, 0], [0, .08, 0], [0, 0, .08]], tetrahedra=[(0, 1, 2, 3)])
    scene.add_soft('gel', mesh, density=1000, fixed_vertices=[0, 1, 2])
    sim = Simulator(scene.build(), 1, _config(damping_per_s=5))
    state = _advance(sim, 4)
    np.testing.assert_allclose(state['soft_position_m'][0], mesh.vertices, atol=2e-5)
    force = torch.zeros((1, 4, 3))
    force[0, 3, 2] = -6
    compressed = _advance(sim, 16, Action(soft_force_n=force))
    assert .55 < compressed['minimum_tetra_jacobian'][0] < .98
    released = _advance(sim, 35)
    assert abs(released['minimum_tetra_jacobian'][0] - 1) < .05
