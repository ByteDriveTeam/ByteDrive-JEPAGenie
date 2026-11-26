"""检查外部或内置场景的实体、相机及矩形传感面运行约束。"""

import numpy as np
import mujoco


def validate_scene(spec,model,cfg):
    """所有记录对象必须在编译模型中存在，传感面必须为有限右手坐标架。"""
    for name in spec.entities:
        try:
            model.body(name)
        except KeyError as error:
            raise ValueError(f'实体 body 不存在: {name}') from error
        entity = spec.entities[name]
        for field in ('id', 'class_id'):
            if type(entity[field]) is not int or not 0 < entity[field] <= np.iinfo(np.int32).max:
                raise ValueError(f'{name}.{field}: 必须是 int32 范围内的正整数')
    for name in cfg['cameras']:
        try:
            model.camera(name)
        except KeyError as error:
            raise ValueError(f'配置相机不在 MJCF 中: {name}') from error
    surface_names=set()
    for surface in spec.surfaces:
        if surface.name in surface_names:
            raise ValueError(f'传感面名称重复: {surface.name}')
        surface_names.add(surface.name)
        model.geom(surface.geom)
        if surface.modality not in ('cube_force','table_force'):
            raise ValueError(f'未知力模态: {surface.modality}')
        axes=np.asarray([surface.u,surface.v,surface.normal],float)
        if axes.shape != (3,3) or not np.isfinite(axes).all() or not np.allclose(axes@axes.T,np.eye(3),atol=1e-8) or not np.allclose(np.cross(axes[0],axes[1]),axes[2]):
            raise ValueError(f'{surface.name}: 传感面轴必须是右手正交单位向量')
        if len(surface.size) != 2 or not np.isfinite(surface.size).all() or min(surface.size) <= 0:
            raise ValueError(f'{surface.name}: 传感面尺寸必须为有限正数')
        if len(surface.center) != 3 or not np.isfinite(surface.center).all():
            raise ValueError(f'{surface.name}: 中心必须为有限三维向量')
    if model.opt.integrator != mujoco.mjtIntegrator.mjINT_IMPLICITFAST:
        raise ValueError('当前帧物理语义要求 implicitfast 积分器')


def validate_aloha_assets(root):
    """采集前确认外部机器人模型、执行器及许可证存在。"""
    for name in ('aloha.xml','joint_position_actuators.xml','LICENSE'):
        path=root/name
        if not path.is_file():
            raise FileNotFoundError(f'缺少 ALOHA 2 资产 {path}，参阅 README 的安装命令')
