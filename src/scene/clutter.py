"""生成具有独立实例、共享类别和真实碰撞属性的桌面球体与方块。

模块: src/scene/clutter.py
依赖: numpy, 标准库
读取配置: scene.clutter, scene.initial_clearance, randomization
对外接口: add_clutter
说明: 杂物在基础任务采样完成后生成，不改变基础任务的随机序列。
"""

import colorsys
import math
from xml.etree.ElementTree import SubElement

import numpy as np


def _vector(values):
    return ' '.join(format(float(value), '.17g') for value in values)


def _segment_distance(point, start, end):
    direction = end - start
    fraction = np.clip((point - start) @ direction / max(direction @ direction, 1e-15), 0, 1)
    return float(np.linalg.norm(point - start - fraction * direction))


def add_clutter(world, cfg, rng, start, goal, pusher, boxes):
    """向 MJCF 添加无初始重叠的实体，返回实体表与全部实际采样属性。

    语义类别 6=sphere、7=box，实例从 6 起逐个分配。保护 T 的完整
    旋转包络和质心到目标的扫掠通道，同时保护方块的初始接近通道。
    """
    scene = cfg['scene']
    if 'clutter' not in scene:
        return {}, []  # 历史场景配置的含义是没有新增杂物。
    settings = scene['clutter']
    if not settings['enabled']:
        return {}, []

    half_table = scene['table_size'] / 2
    t_radius = max(
        float(np.linalg.norm(np.asarray(center[:2]) + np.asarray(half_size[:2]) * [sx, sy]))
        for center, half_size in boxes for sx in (-1, 1) for sy in (-1, 1)
    )
    pusher_radius = scene['object_height'] / math.sqrt(2)
    entities, objects = {}, []

    for kind, count, class_id in (
        ('sphere', settings['sphere_count'], 6),
        ('box', settings['box_count'], 7),
    ):
        for index in range(count):
            name = f'clutter_{kind}_{index}'
            size_range = settings['sphere_radius'] if kind == 'sphere' else settings['box_size']
            size = float(rng.uniform(*size_range))
            radius = size if kind == 'sphere' else size * math.sqrt(3) / 2
            half_height = size if kind == 'sphere' else size / 2
            bound = half_table - radius - settings['clearance']
            if bound <= 0:
                raise ValueError(f'{name}: 物体尺寸和边界间距不允许放入工作台')
            for _ in range(settings['placement_attempts']):
                xy = rng.uniform(-bound, bound, 2)
                if _segment_distance(xy, start, goal) < t_radius + radius + settings['task_clearance']:
                    continue
                if _segment_distance(xy, pusher, start) < pusher_radius + radius + settings['task_clearance']:
                    continue
                if any(np.linalg.norm(xy - np.asarray(other['position'][:2])) < radius + other['bounding_radius'] + settings['clearance'] for other in objects):
                    continue
                break
            else:
                raise ValueError(f'{name}: 在 {settings["placement_attempts"]} 次尝试内无法无重叠放置，请减少数量或尺寸')

            mass = float(rng.uniform(*settings['mass_range']))
            mu = float(rng.uniform(*settings['friction_range'])) if cfg['randomization']['friction_enabled'] else float(np.mean(settings['friction_range']))
            hsv = [
                float(rng.uniform(*settings['colors_hsv'][channel])) if cfg['randomization']['colors_enabled']
                else float(np.mean(settings['colors_hsv'][channel]))
                for channel in ('h', 's', 'v')
            ]
            rgba = list(colorsys.hsv_to_rgb(*hsv)) + [1.0]
            yaw = float(rng.uniform(-math.pi, math.pi))
            position = [*xy.tolist(), half_height + scene['initial_clearance']]
            body = SubElement(world, 'body', name=name, pos=_vector(position), euler=_vector([0, 0, yaw]))
            if settings['dynamic']:
                SubElement(body, 'freejoint', name=name + '_joint')
            geom_name = name + '_geom'
            SubElement(
                body, 'geom', name=geom_name, type=kind,
                size=str(size) if kind == 'sphere' else _vector([size / 2] * 3),
                mass=str(mass), rgba=_vector(rgba),
                friction=_vector([mu, scene['torsional_friction'], scene['rolling_friction']]),
            )
            entities[name] = {'id': 6 + len(objects), 'class_id': class_id, 'class_name': kind, 'role': 'clutter'}
            objects.append({
                'name': name, 'geom': geom_name, 'kind': kind, 'position': position,
                'yaw': yaw, 'size': size, 'mass': mass, 'friction': mu, 'rgba': rgba,
                'dynamic': settings['dynamic'], 'bounding_radius': radius,
            })
    return entities, objects
