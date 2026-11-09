"""校验统一配置的字段、类型、范围及跨字段约束。

模块: config/schema.py
依赖: 标准库
读取配置: 全部
对外接口: validate_config(cfg) -> None
"""

import math


def validate_config(cfg: dict) -> None:
    """拒绝非法频率、尺寸、范围和模态配置，错误包含字段路径。"""
    def positive(value, path):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{path}: 必须是有限正数")

    def interval(value, path, unit=False):
        if not isinstance(value, list) or len(value) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in value):
            raise ValueError(f"{path}: 必须是两个有限数的列表")
        if value[0] > value[1] or value[0] < 0 or (unit and value[1] > 1):
            raise ValueError(f"{path}: 范围无效")

    sim = cfg['simulation']
    for key in ('physics_hz', 'frame_hz', 'duration_s', 'settle_s', 'episodes'):
        positive(sim[key], f'simulation.{key}')
    for key in ('physics_hz', 'frame_hz', 'episodes'):
        if not isinstance(sim[key], int):
            raise ValueError(f'simulation.{key}: 必须为整数')
    if sim['physics_hz'] % sim['frame_hz']:
        raise ValueError('simulation: physics_hz 必须是 frame_hz 的整数倍')
    if sim['integrator'] != 'implicitfast':
        raise ValueError('simulation.integrator: 精确快照目前仅支持 implicitfast')
    if not isinstance(sim['seed'], int) or sim['seed'] < 0:
        raise ValueError('simulation.seed: 必须为非负整数')
    if len(sim['gravity']) != 3 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in sim['gravity']):
        raise ValueError('simulation.gravity: 必须为有限三维向量')
    for key, value in cfg['scene'].items():
        if key not in ('provider', 'initial_distance', 'contact_solref', 'contact_solimp', 'clutter'):
            positive(value, f'scene.{key}')
    scene = cfg['scene']
    if not 0 < scene['t_bar_width'] < scene['t_size'] < scene['table_size'] * 0.5:
        raise ValueError('scene: 要求 0 < t_bar_width < t_size < table_size/2')
    interval(scene['initial_distance'], 'scene.initial_distance')
    if scene['object_height'] >= scene['t_size']:
        raise ValueError('scene.object_height: 必须小于 T 尺寸')
    # 历史回合没有 clutter 配置，重建时不能注入新场景默认值。
    if 'clutter' in scene:
        _validate_clutter(scene['clutter'], scene, interval)
    for key, val in cfg['randomization']['friction_ranges'].items():
        interval(val, f'randomization.friction_ranges.{key}')
    for group, hsv in cfg['randomization']['colors_hsv'].items():
        for channel in ('h', 's', 'v'):
            interval(hsv[channel], f'randomization.colors_hsv.{group}.{channel}', True)
    for key in ('friction_enabled', 'colors_enabled'):
        if not isinstance(cfg['randomization'][key], bool):
            raise ValueError(f'randomization.{key}: 必须为布尔值')
    ctrl = cfg['controller']
    if ctrl['mode'] not in ('random', 'feedback', 'plugin'):
        raise ValueError('controller.mode: 必须是 random/feedback/plugin')
    if ctrl['mode'] == 'plugin' and not ctrl['plugin']:
        raise ValueError('controller.plugin: 插件模式必须提供 module:factory')
    for key, value in ctrl.items():
        if key not in ('mode', 'plugin'):
            positive(value, f'controller.{key}')
    for key in ('success_frames', 'prediction_frames','replan_frames'):
        if not isinstance(ctrl[key], int):
            raise ValueError(f'controller.{key}: 必须为整数')
    for name, camera in cfg['cameras'].items():
        for key in ('width', 'height'):
            if not isinstance(camera[key], int) or camera[key] <= 0:
                raise ValueError(f'cameras.{name}.{key}: 必须为正整数')
        if not 0 < camera['fovy'] < 180 or not 0 < camera['near'] < camera['far']:
            raise ValueError(f'cameras.{name}: 视角或裁剪面无效')
        for key in ('position', 'lookat', 'up'):
            if len(camera[key]) != 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in camera[key]):
                raise ValueError(f'cameras.{name}.{key}: 必须为有限三维向量')
    for name, spec in cfg['modalities'].items():
        if not isinstance(spec['enabled'], bool) or not isinstance(spec['every'], int) or spec['every'] <= 0:
            raise ValueError(f'modalities.{name}: enabled/every 无效')
        if 'resolution' in spec and (len(spec['resolution']) != 2 or not all(isinstance(v, int) and v > 0 for v in spec['resolution'])):
            raise ValueError(f'modalities.{name}.resolution: 必须为两个正整数')
    for key in ('semantic', 'instance'):
        if key in cfg['modalities']['seg'] and not isinstance(cfg['modalities']['seg'][key], bool):
            raise ValueError(f'modalities.seg.{key}: 必须为布尔值')
    if cfg['storage']['compression'] not in ('gzip', 'lzf', None):
        raise ValueError('storage.compression: 必须为 gzip/lzf/null')
    if not isinstance(cfg['storage']['compression_level'], int) or not 0 <= cfg['storage']['compression_level'] <= 9:
        raise ValueError('storage.compression_level: 必须在 0..9')
    for key in ('flush_every',):
        if not isinstance(cfg['storage'][key], int) or cfg['storage'][key] <= 0:
            raise ValueError(f'storage.{key}: 必须为正整数')
    for key in ('fallback_sigma_pixels', 'fallback_cutoff_sigma', 'penetration_epsilon'):
        positive(cfg['force'][key], f'force.{key}')
    if cfg['force']['method'] != 'penetration_weighted_net_force_v1':
        raise ValueError('force.method: 不支持的估计模型')


def _validate_clutter(clutter, scene, interval):
    """校验新增的可选杂物配置；不更改历史记录中未出现的字段。"""
    if not isinstance(clutter, dict):
        raise ValueError('scene.clutter: 必须为配置映射')
    for key in ('enabled', 'dynamic'):
        if not isinstance(clutter[key], bool):
            raise ValueError(f'scene.clutter.{key}: 必须为布尔值')
    for key in ('sphere_count', 'box_count'):
        if type(clutter[key]) is not int or clutter[key] < 0:
            raise ValueError(f'scene.clutter.{key}: 必须为非负整数')
    if type(clutter['placement_attempts']) is not int or clutter['placement_attempts'] <= 0:
        raise ValueError('scene.clutter.placement_attempts: 必须为正整数')
    for key in ('sphere_radius', 'box_size', 'mass_range', 'friction_range'):
        interval(clutter[key], f'scene.clutter.{key}')
        if key != 'friction_range' and clutter[key][0] <= 0:
            raise ValueError(f'scene.clutter.{key}: 下界必须为正数')
    for key in ('clearance', 'task_clearance'):
        value = clutter[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f'scene.clutter.{key}: 必须为有限非负数')
    for channel in ('h', 's', 'v'):
        interval(clutter['colors_hsv'][channel], f'scene.clutter.colors_hsv.{channel}', True)
    if clutter['sphere_radius'][1] * 2 >= scene['table_size'] or clutter['box_size'][1] * math.sqrt(3) >= scene['table_size']:
        raise ValueError('scene.clutter: 物体尺寸超过桌面可放置范围')
