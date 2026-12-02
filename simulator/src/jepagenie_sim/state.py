"""定义动作、状态快照和设备端步进状态。

模块: src/jepagenie_sim/state.py
依赖: torch, contacts
读取配置: —
对外接口: Action, Snapshot, StepStatus
"""

from dataclasses import dataclass, fields
from enum import IntEnum
import json

import torch

from .contacts import ContactRows


class StepStatus(IntEnum):
    """每环境的提交状态。异常环境保留最后有效状态，直到重置。"""

    OK = 0
    CONTACT_OVERFLOW = 1
    NONFINITE = 2
    INVALID_TARGET = 3


@dataclass(frozen=True)
class Action:
    """单步外力和运动学目标。None 表示零外力或保持当前目标。"""

    rigid_force_n: torch.Tensor | None = None
    rigid_torque_nm: torch.Tensor | None = None
    soft_force_n: torch.Tensor | None = None
    kinematic_position_m: torch.Tensor | None = None
    kinematic_orientation_wxyz: torch.Tensor | None = None


@dataclass(frozen=True)
class Snapshot:
    """独立时刻快照，包括恢复所需的状态和用于数据接入的接触观测。"""

    version: int
    scene_id: str
    physics_config_json: str
    device: str
    step: torch.Tensor
    status: torch.Tensor
    rigid_ids: torch.Tensor
    soft_ids: torch.Tensor
    soft_vertex_offsets: torch.Tensor
    rigid_position_m: torch.Tensor
    rigid_orientation_wxyz: torch.Tensor
    rigid_linear_velocity_m_s: torch.Tensor
    rigid_angular_velocity_rad_s: torch.Tensor
    soft_position_m: torch.Tensor
    soft_velocity_m_s: torch.Tensor
    action: Action
    contacts: ContactRows
    minimum_tetra_jacobian: torch.Tensor | None

    @property
    def step_dt_s(self):
        """返回外层步长，单位为秒。"""
        return json.loads(self.physics_config_json)['simulation']['step_dt_s']

    def to_numpy(self):
        """显式同步并返回独立的 NumPy 数组和元数据。"""
        result = {field.name: _export(getattr(self, field.name)) for field in fields(self)}
        result['physics_config'] = json.loads(result.pop('physics_config_json'))
        result['time_s'] = result['step'].astype('float64') * self.step_dt_s
        return result


def _export(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().copy()
    if isinstance(value, (Action, ContactRows)):
        return {field.name: _export(getattr(value, field.name)) for field in fields(value)}
    return value
