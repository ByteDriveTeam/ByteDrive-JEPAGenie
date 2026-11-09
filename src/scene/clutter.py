"""生成具有独立实例、共享类别和真实碰撞属性的桌面球体与方块。

模块: src/scene/clutter.py
依赖: numpy, src.scene.sampling, 标准库
读取配置: scene.clutter, scene.initial_clearance, randomization
对外接口: add_clutter
说明: 杂物在基础任务采样完成后生成，不改变基础任务的随机序列。
"""

import colorsys
import math
from xml.etree.ElementTree import SubElement

import numpy as np
from .sampling import overlaps_task


def _vector(values):
    return ' '.join(format(float(value), '.17g') for value in values)


def _segment_distance(point, start, end):
    direction = end - start
    fraction = np.clip((point - start) @ direction / max(direction @ direction, 1e-15), 0, 1)
    return float(np.linalg.norm(point - start - fraction * direction))


def add_clutter(world, cfg, rng, start, goal, pusher, boxes, rotation=None):
    """向 MJCF 添加无初始重叠的实体，返回实体表与全部实际采样属性。

    interactive 只保护初始真实轮廓，混合路径附近与全桌面候选位置。
    clear 或旧配置保留完整任务通道保护。语义 6=sphere、7=box。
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
    interactive = settings.get('placement') == 'interactive'
    if rotation is None:
        rotation = np.eye(2)
    total = settings['sphere_count']+settings['box_count']
    path_count = round(total*settings.get('path_fraction',0))
    # 球和方块按全体创建序号均匀分配近路径候选，避免只把球放在路径旁。
    path_slots = set(np.linspace(0,total-1,path_count,dtype=int)) if path_count else set()
    direction = goal-start
    length = np.linalg.norm(direction)
    direction = direction/max(length,1e-15)
    normal = np.array([-direction[1],direction[0]])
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
            yaw = float(rng.uniform(-math.pi, math.pi)) if interactive else None
            object_rotation = np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]]) if interactive else np.eye(2)
            bound = half_table - radius - settings['clearance']
            if bound <= 0:
                raise ValueError(f'{name}: 物体尺寸和边界间距不允许放入工作台')
            for attempt in range(settings['placement_attempts']):
                region = 'global'
                if interactive and len(objects) in path_slots and attempt < settings['placement_attempts']//2:
                    xy = start+rng.uniform(0,1)*(goal-start)+normal*rng.uniform(-settings['path_band'],settings['path_band'])
                    region = 'path'
                    if np.any(np.abs(xy) > bound):
                        continue
                else:
                    xy = rng.uniform(-bound, bound, 2)
                if interactive:
                    if overlaps_task(xy,size,kind,object_rotation,start,rotation,boxes,pusher,
                                     scene['object_height']/2,settings['clearance']):
                        continue
                else:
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
            if yaw is None:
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
                'placement_region':region,
            })
    return entities, objects
