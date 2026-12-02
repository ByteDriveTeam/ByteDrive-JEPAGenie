"""管理批量刚软体积分、约束、提交及快照恢复。

模块: src/jepagenie_sim/simulator.py
依赖: numpy, torch, collision, contacts, elastic, math3d, state, config, checks.runtime_checks
读取配置: simulation, collision, materials
对外接口: Simulator
"""

from contextlib import nullcontext
from dataclasses import asdict, fields
import json
import math

import numpy as np
import torch

from .checks.runtime_checks import check_tensor, reset_indices, resolve_device
from .collision import CollisionPipeline
from .config import load_config
from .contacts import ContactRows, ContactSolver
from .elastic import ElasticConstraints
from .math3d import conjugate, cross, multiply, rotate, rotation_quat, rotation_vector, slerp, unit
from .state import Action, Snapshot, StepStatus


def _soft_arrays(scene, rigid_count):
    vertices, velocity, inverse_mass, offsets = [], [], [], [0]
    for body in scene.soft:
        mesh = body.mesh
        count = len(mesh.vertices)
        weights = np.zeros(count, dtype=np.float64)
        np.add.at(weights, mesh.elements.ravel(), np.repeat(body.density * mesh.measures / mesh.elements.shape[1],
                                                          mesh.elements.shape[1]))
        mass = 1 / weights
        mass[list(body.fixed_vertices)] = 0
        if np.any(~np.isfinite(mass.astype(np.float32))):
            raise ValueError(f'{body.name}: 软体逆质量超出 float32 范围')
        vertices.append(mesh.vertices + np.asarray(body.offset))
        velocity.append(np.broadcast_to(body.linear_velocity, (count, 3)) * (mass > 0)[:, None])
        inverse_mass.extend(mass)
        offsets.append(offsets[-1] + count)
    starts = [rigid_count + offset for offset in offsets[:-1]]
    points = np.concatenate(vertices) if vertices else np.empty((0, 3))
    speeds = np.concatenate(velocity) if velocity else np.empty((0, 3))
    return points, speeds, inverse_mass, offsets, starts


def _all_finite(value):
    return torch.isfinite(value).flatten(1).all(-1)


def _choose(mask, new, old):
    return torch.where(mask.reshape((-1,) + (1,) * (new.ndim - 1)), new, old)


def _merge_rows(record, old, mask):
    return type(record)(*(_choose(mask, getattr(record, field.name), getattr(old, field.name)) for field in fields(record)))


def _copy_rows(record):
    return type(record)(*(getattr(record, field.name).clone() for field in fields(record)))


class Simulator:
    """同一场景拓扑上的批量、固定步长 PyTorch 仿真。"""

    @torch.inference_mode()
    def __init__(self, scene, batch_size, config=None, *, profile=False):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('batch_size 必须为正整数')
        self.scene = scene
        self.batch_size = batch_size
        self.config = load_config() if config is None else config
        self.device = resolve_device(self.config.simulation.device)
        config = asdict(self.config)
        config['simulation'].pop('device')
        config.pop('benchmark')
        self._physics_config_json = json.dumps(config, sort_keys=True, separators=(',', ':'), allow_nan=False)
        if callable(profile):
            self._phase = profile
        else:
            self._phase = torch.profiler.record_function if profile else lambda _: nullcontext()
        self._rigids = len(scene.rigid)
        rigid = scene.rigid
        soft_position, soft_velocity, soft_mass, offsets, starts = _soft_arrays(scene, self._rigids)
        rigid_x = np.asarray([body.position for body in rigid]).reshape(-1, 3)
        initial = self._tensor(np.concatenate((rigid_x, soft_position)))
        rigid_speed = np.asarray([body.linear_velocity if body.mode == 'dynamic' else (0, 0, 0)
                                  for body in rigid]).reshape(-1, 3)
        initial_speed = self._tensor(np.concatenate((rigid_speed, soft_velocity)))
        self._initial = initial.unsqueeze(0).expand(batch_size, -1, -1).clone()
        self._initial_velocity = initial_speed.unsqueeze(0).expand_as(self._initial).clone()
        self._initial_q = self._tensor([body.orientation for body in rigid]).reshape(1, self._rigids, 4).expand(batch_size, -1, -1).clone()
        angular = [body.angular_velocity if body.mode == 'dynamic' else (0, 0, 0) for body in rigid]
        self._initial_angular = self._tensor(angular).reshape(1, self._rigids, 3).expand(batch_size, -1, -1).clone()
        self._rigid_ids = self._tensor([body.id for body in rigid], torch.long)
        self._soft_ids = self._tensor([body.id for body in scene.soft], torch.long)
        self._soft_offsets = self._tensor(offsets, torch.long)
        self._dynamic = self._tensor([body.mode == 'dynamic' for body in rigid], torch.bool).reshape(1, -1, 1)
        self._kinematic = self._tensor([body.mode == 'kinematic' for body in rigid], torch.bool).reshape(1, -1, 1)
        self._has_kinematic = any(body.mode == 'kinematic' for body in rigid)
        self._inverse_mass = self._tensor([1 / body.mass_kg if body.mass_kg else 0 for body in rigid] + soft_mass)
        self._inertia = self._tensor([body.inertia_kg_m2 for body in rigid]).reshape(-1, 3)
        self._inverse_inertia = torch.where(self._inertia > 0, self._inertia.reciprocal(), 0)
        for name, tensor in (('初态', initial), ('逆质量', self._inverse_mass), ('逆惯量', self._inverse_inertia)):
            if not torch.isfinite(tensor).all().item():
                raise ValueError(f'场景{name}超出 float32 范围')
        self._movable = (self._inverse_mass > 0)[None, :, None]
        simulation = self.config.simulation
        self._gravity = self._tensor(simulation.gravity_m_s2)
        self._h = simulation.substep_dt_s
        self._damping = math.exp(-simulation.damping_per_s * self._h)
        self._elastic = ElasticConstraints(scene, starts, initial, self._inverse_mass, self.config, batch_size)
        self._collision = CollisionPipeline(scene, starts, self._initial, len(initial), self.config.collision)
        self._position, self._orientation = self._initial.clone(), self._initial_q.clone()
        self._velocity, self._angular = self._initial_velocity.clone(), self._initial_angular.clone()
        self._step = self._tensor([0] * batch_size, torch.long)
        self._status = torch.zeros_like(self._step)
        self._empty_contacts = self._make_empty_contacts()
        self._contacts = _copy_rows(self._empty_contacts)
        self._action = self._complete_action(Action(), self._position, self._orientation)

    def _tensor(self, value, dtype=torch.float32):
        return torch.tensor(value, device=self.device, dtype=dtype)

    def _make_empty_contacts(self):
        shape = (self.batch_size, self.config.collision.max_contacts)
        return ContactRows(self._position.new_zeros(shape, dtype=torch.bool),
                           self._position.new_zeros((*shape, 2), dtype=torch.long),
                           self._position.new_zeros((*shape, 3)), self._position.new_zeros(shape),
                           self._position.new_zeros((*shape, 3)), self._position.new_zeros((*shape, 3)))

    def _complete_action(self, action, x, q):
        n = self._rigids
        zeros = torch.zeros_like(x)
        rigid, soft = zeros[:, :n], zeros[:, n:]
        references = (rigid, rigid, soft, x[:, :n], q)
        result = []
        for field, reference in zip(fields(action), references, strict=True):
            value = getattr(action, field.name)
            if value is None:
                result.append(reference)
            else:
                check_tensor(value, field.name, reference, same_device=True)
                result.append(value)
        return Action(*result)

    @torch.inference_mode()
    def reset(self, indices=None):
        """恢复指定环境的场景初态、时钟、接触和动作。"""
        ids = reset_indices(indices, self.batch_size, self.device)
        for current, initial in ((self._position, self._initial), (self._orientation, self._initial_q),
                                 (self._velocity, self._initial_velocity), (self._angular, self._initial_angular)):
            current.index_copy_(0, ids, initial.index_select(0, ids))
        self._step.index_fill_(0, ids, 0)
        self._status.index_fill_(0, ids, 0)
        defaults = self._complete_action(Action(), self._initial, self._initial_q)
        for current, empty in ((self._contacts, self._empty_contacts), (self._action, defaults)):
            for field in fields(current):
                getattr(current, field.name).index_copy_(0, ids, getattr(empty, field.name).index_select(0, ids))

    def _predict(self, x, q, velocity, angular, force, torque, start, initial_q, target, iteration):
        n, h = self._rigids, self._h
        speed = (velocity + h * (self._gravity + force * self._inverse_mass[None, :, None])) * self._damping
        speed = torch.where(self._movable, speed, 0)
        x_new = x + h * speed
        angular_new = angular
        if n:
            local_angular = rotate(conjugate(q), angular)
            momentum = rotate(q, self._inertia * local_angular)
            local_torque = rotate(conjugate(q), torque - cross(angular, momentum))
            angular_new = torch.where(self._dynamic, (angular + h * rotate(q, self._inverse_inertia * local_torque)) * self._damping, 0)
            q_new = torch.where(self._dynamic, unit(multiply(rotation_quat(h * angular_new), q)), q)
            if self._has_kinematic:
                fraction = (iteration + 1) / self.config.simulation.substeps
                x_new[:, :n] = torch.where(self._kinematic, torch.lerp(start[:, :n], target.kinematic_position_m, fraction), x_new[:, :n])
                q_new = torch.where(self._kinematic, slerp(initial_q, target.kinematic_orientation_wxyz, fraction), q_new)
        else:
            q_new = q.clone()
        return x_new, q_new, speed, angular_new

    @torch.inference_mode()
    def step(self, action=None):
        """推进一个配置的外层步，返回 [B] int64 的逐环境 StepStatus。"""
        if action is not None and not isinstance(action, Action):
            raise TypeError('action 必须为 Action')
        initial, initial_q = self._position, self._orientation
        x, q, velocity, angular = initial, initial_q, self._velocity, self._angular
        action = self._complete_action(Action() if action is None else action, x, q)
        force = torch.cat((torch.where(self._dynamic, action.rigid_force_n, 0), action.soft_force_n), dim=1)
        torque = torch.where(self._dynamic, action.rigid_torque_nm, 0)
        force = torch.where(self._movable, force, 0)
        target_pos = torch.where(self._kinematic, action.kinematic_position_m, initial[:, :self._rigids])
        target_quat = torch.where(self._kinematic, action.kinematic_orientation_wxyz, q)
        quat_norm = torch.linalg.vector_norm(target_quat, dim=-1)
        bad_target = ((quat_norm < 1e-8) & self._kinematic.squeeze(-1)).any(-1)
        action = Action(force[:, :self._rigids], torque, force[:, self._rigids:], target_pos, unit(target_quat))
        overflow = torch.zeros_like(self._step, dtype=torch.bool)
        contacts = self._empty_contacts
        simulation = self.config.simulation
        n = self._rigids
        if self._has_kinematic:
            kinematic_speed = (target_pos - initial[:, :n]) / simulation.step_dt_s
            kinematic_angular = rotation_vector(multiply(action.kinematic_orientation_wxyz, conjugate(initial_q))) / simulation.step_dt_s
        projects_position = bool(self._elastic.groups or self._collision.has_pairs)
        for substep in range(simulation.substeps):
            with self._phase('sim.integrate'):
                x_new, q_new, speed, spin = self._predict(x, q, velocity, angular, force, torque, initial, initial_q, action, substep)
                before_projection = x_new.clone() if projects_position else None
                before_rotation = q_new.clone() if self._collision.has_pairs and n else None
            solver = None
            if self._collision.has_pairs:
                with self._phase('sim.collision'):
                    buffer = self._collision.detect(x_new, q_new, x, q)
                    overflow.logical_or_(buffer.overflow)
                    count = buffer.solver_slots
                    if count:
                        solver = ContactSolver(buffer, count, x_new, q_new, x, q,
                                               self._inverse_mass, self._inverse_inertia)
            with self._phase('sim.solve'):
                self._elastic.begin_substep()
                for _ in range(simulation.solver_iterations):
                    self._elastic.project(x_new)
                    if solver is not None:
                        solver.project(x_new, q_new)
                if solver is not None and substep == simulation.substeps - 1:
                    contacts = solver.report(x_new, q_new, self._h)
            with self._phase('sim.integrate'):
                # 只对约束修正做位置差分，避免自由运动在绝对坐标较大时丢失速度精度。
                velocity = speed if before_projection is None else speed + (x_new - before_projection) / self._h
                if before_rotation is None:
                    angular = spin
                else:
                    correction = rotation_vector(unit(multiply(q_new, conjugate(before_rotation))))
                    angular = spin + correction / self._h
                if self._has_kinematic:
                    velocity[:, :n] = torch.where(self._kinematic, kinematic_speed, velocity[:, :n])
                    angular = torch.where(self._kinematic, kinematic_angular, angular)
            x, q = x_new, q_new

        with self._phase('sim.commit'):
            finite = (_all_finite(x) & _all_finite(q) & _all_finite(velocity) & _all_finite(angular)
                      & _all_finite(force) & _all_finite(torque) & _all_finite(target_pos) & _all_finite(target_quat)
                      & torch.isfinite(quat_norm).all(-1) & _all_finite(contacts.impulse_on_a_n_s)
                      & _all_finite(contacts.gap_m))
            status = torch.where(overflow, int(StepStatus.CONTACT_OVERFLOW), int(StepStatus.OK))
            status = torch.where(~finite, int(StepStatus.NONFINITE), status)
            status = torch.where(bad_target, int(StepStatus.INVALID_TARGET), status)
            ready = self._status == int(StepStatus.OK)
            commit = ready & (status == int(StepStatus.OK))
            self._status = torch.where(ready, status, self._status)
            self._position = _choose(commit, x, self._position)
            self._orientation = _choose(commit, q, self._orientation)
            self._velocity = _choose(commit, velocity, self._velocity)
            self._angular = _choose(commit, angular, self._angular)
            self._step.add_(commit)
            self._contacts = _merge_rows(contacts, self._contacts, commit)
            self._action = _merge_rows(action, self._action, commit)
        return self._status.clone()

    @torch.inference_mode()
    def snapshot(self):
        """复制设备状态。读取快照不会隐式把数据移动到 CPU。"""
        n = self._rigids
        return Snapshot(1, self.scene.id, self._physics_config_json, str(self.device), self._step.clone(), self._status.clone(),
                        self._rigid_ids.clone(), self._soft_ids.clone(), self._soft_offsets.clone(),
                        self._position[:, :n].clone(), self._orientation.clone(), self._velocity[:, :n].clone(),
                        self._angular.clone(), self._position[:, n:].clone(), self._velocity[:, n:].clone(),
                        _copy_rows(self._action), _copy_rows(self._contacts), self._elastic.minimum_jacobian(self._position))

    @torch.inference_mode()
    def restore(self, snapshot):
        """恢复同一场景和配置的快照，在全部校验完成后提交。"""
        if (not isinstance(snapshot, Snapshot) or snapshot.version != 1 or snapshot.scene_id != self.scene.id
                or snapshot.physics_config_json != self._physics_config_json):
            raise ValueError('快照版本、场景或物理配置不匹配')
        template = self.snapshot()
        tensor_names = ('step', 'status', 'rigid_ids', 'soft_ids', 'soft_vertex_offsets', 'rigid_position_m',
                        'rigid_orientation_wxyz', 'rigid_linear_velocity_m_s', 'rigid_angular_velocity_rad_s',
                        'soft_position_m', 'soft_velocity_m_s')
        for name in tensor_names:
            check_tensor(getattr(snapshot, name), name, getattr(template, name), finite=True)
        for name in ('rigid_ids', 'soft_ids', 'soft_vertex_offsets'):
            if not torch.equal(getattr(snapshot, name).cpu(), getattr(template, name).cpu()):
                raise ValueError(f'快照实体目录不一致: {name}')
        orientation = snapshot.rigid_orientation_wxyz
        if (snapshot.step < 0).any().item() or ((snapshot.status < 0) | (snapshot.status > max(StepStatus))).any().item():
            raise ValueError('快照时间或状态无效')
        norms = torch.linalg.vector_norm(orientation, dim=-1)
        if ((norms - 1).abs() > 1e-4).any().item():
            raise ValueError('快照含未归一化的刚体姿态')

        def import_record(value, reference):
            if type(value) is not type(reference):
                raise ValueError(f'快照需要 {type(reference).__name__}')
            converted = []
            for field in fields(reference):
                item = getattr(value, field.name)
                check_tensor(item, field.name, getattr(reference, field.name), finite=True)
                converted.append(item.to(self.device, copy=True))
            return type(value)(*converted)

        action = import_record(snapshot.action, template.action)
        contacts = import_record(snapshot.contacts, template.contacts)
        position = torch.cat((snapshot.rigid_position_m.to(self.device), snapshot.soft_position_m.to(self.device)), dim=1)
        velocity = torch.cat((snapshot.rigid_linear_velocity_m_s.to(self.device), snapshot.soft_velocity_m_s.to(self.device)), dim=1)
        orientation = orientation.to(self.device, copy=True)
        angular = snapshot.rigid_angular_velocity_rad_s.to(self.device, copy=True)
        steps = snapshot.step.to(self.device, copy=True)
        status = snapshot.status.to(self.device, copy=True)
        self._position, self._velocity, self._orientation, self._angular = position, velocity, orientation, angular
        self._step, self._status, self._action, self._contacts = steps, status, action, contacts
