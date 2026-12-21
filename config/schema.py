"""校验统一配置的字段、类型、范围及跨字段约束。

模块: config/schema.py
依赖: config.checks, 标准库
读取配置: 全部
对外接口: validate_config, world3d_workspace
"""

import math

WORLD3D_EXTRA_FAILURE_TEMPLATES={
    'assembly':('plug_grasp_miss','plug_dropped','tilted_plug','socket_shifted'),
    'cloth':('both_edges_missed','edge_slipped','incomplete_unfold','misregistered_fold'),
    'pusht':('missed_contact','wrong_direction_push','sideways_push','overshoot_target'),
    'box':('missed_lid_contact','one_sided_support','stalled_hinge_under_load','contact_wrong_surface'),
    'rope':('rope_end_grasp_miss','lost_anchor_hold','withdraw_after_crossing','rim_contact_stall'),
    'marker':('marker_handoff_miss','marker_dropped','tilted_marker','pulled_back_after_insertion'),
}


def validate_config(cfg: dict, *, include_learning=True) -> None:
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
    if sim.get('physics_backend','cpu') not in ('cpu','cuda'):
        raise ValueError('simulation.physics_backend: 必须为 cpu/cuda')
    if 'cuda' in sim:
        cuda=sim['cuda']
        if not isinstance(cuda,dict):
            raise ValueError('simulation.cuda: 必须为映射')
        for key in ('device','batch_size','nconmax','nccdmax','njmax'):
            value=cuda[key]
            if key in ('nconmax','nccdmax','njmax') and value is None:
                continue
            if type(value) is not int or value < (0 if key=='device' else 1):
                raise ValueError(f'simulation.cuda.{key}: 整数取值无效')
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
    if 'end_on_success' in sim and not isinstance(sim['end_on_success'],bool):
        raise ValueError('simulation.end_on_success: 必须为布尔值')
    for key, value in cfg['scene'].items():
        if key not in ('provider', 'initial_distance', 'contact_solref', 'contact_solimp', 'clutter', 'sampling', 'hide_target'):
            positive(value, f'scene.{key}')
    scene = cfg['scene']
    if 'hide_target' in scene and type(scene['hide_target']) is not bool:
        raise ValueError('scene.hide_target: 必须为布尔值')
    if not 0 < scene['t_bar_width'] < scene['t_size'] < scene['table_size'] * 0.5:
        raise ValueError('scene: 要求 0 < t_bar_width < t_size < table_size/2')
    interval(scene['initial_distance'], 'scene.initial_distance')
    if scene['object_height'] >= scene['t_size']:
        raise ValueError('scene.object_height: 必须小于 T 尺寸')
    if 'sampling' in scene:
        sampling = scene['sampling']
        if sampling['mode'] not in ('table','legacy'):
            raise ValueError('scene.sampling.mode: 必须为 table/legacy')
        for key in ('boundary_margin','minimum_goal_distance'):
            positive(sampling[key],f'scene.sampling.{key}')
        if type(sampling['attempts']) is not int or sampling['attempts'] <= 0:
            raise ValueError('scene.sampling.attempts: 必须为正整数')
        probability = sampling['pusher_near_probability']
        if isinstance(probability,bool) or not isinstance(probability,(int,float)) or not 0 <= probability <= 1:
            raise ValueError('scene.sampling.pusher_near_probability: 必须在 0..1')
        interval(sampling['pusher_gap'],'scene.sampling.pusher_gap')
        if sampling['boundary_margin']*2+scene['t_size']*math.sqrt(2) >= scene['table_size']:
            raise ValueError('scene.sampling.boundary_margin: 余量过大，无法容纳全部 T 朝向')
        if sampling['minimum_goal_distance'] >= scene['table_size']*math.sqrt(2):
            raise ValueError('scene.sampling.minimum_goal_distance: 超过桌面最大距离')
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
    if ctrl.get('push_mode','predictive') not in ('feedback','predictive'):
        raise ValueError('controller.push_mode: 必须为 feedback/predictive')
    for key, value in ctrl.items():
        if key not in ('mode', 'plugin', 'push_mode', 'action_hold_s', 'exploration_probability', 'goal_resample_s'):
            positive(value, f'controller.{key}')
    if 'action_hold_s' in ctrl:
        interval(ctrl['action_hold_s'],'controller.action_hold_s')
    for key in ('exploration_probability','goal_resample_s'):
        if key in ctrl:
            value = ctrl[key]
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f'controller.{key}: 必须是有限非负数')
    if ctrl.get('exploration_probability',0) > 1:
        raise ValueError('controller.exploration_probability: 必须在 0..1')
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
    if 'write_mode' in cfg['storage'] and cfg['storage']['write_mode'] not in ('episode','stream'):
        raise ValueError('storage.write_mode: 必须为 episode/stream')
    if 'encoding_workers' in cfg['storage'] and (type(cfg['storage']['encoding_workers']) is not int or cfg['storage']['encoding_workers'] < 1):
        raise ValueError('storage.encoding_workers: 必须为正整数')
    for section in ('storage','export'):
        if 'episode_workers' in cfg[section] and (type(cfg[section]['episode_workers']) is not int or cfg[section]['episode_workers'] < 1):
            raise ValueError(f'{section}.episode_workers: 必须为正整数')
    if 'overlap_episodes' in cfg['storage'] and type(cfg['storage']['overlap_episodes']) is not bool:
        raise ValueError('storage.overlap_episodes: 必须为布尔值')
    if not isinstance(cfg['storage']['compression_level'], int) or not 0 <= cfg['storage']['compression_level'] <= 9:
        raise ValueError('storage.compression_level: 必须在 0..9')
    for key in ('flush_every',):
        if not isinstance(cfg['storage'][key], int) or cfg['storage'][key] <= 0:
            raise ValueError(f'storage.{key}: 必须为正整数')
    if 'numeric_export' in cfg['storage']:
        numeric = cfg['storage']['numeric_export']
        for key in ('depth_encoding','flow_encoding'):
            if key in numeric and numeric[key] not in ('dense','coo','runs'):
                raise ValueError(f'storage.numeric_export.{key}: 必须为 dense/coo/runs 固定编码')
        if numeric['format'] not in ('compact','npy','both'):
            raise ValueError('storage.numeric_export.format: 必须为 compact/npy/both')
        if 'rgb_bits' in numeric and (type(numeric['rgb_bits']) is not int or not 1 <= numeric['rgb_bits'] <= 8):
            raise ValueError('storage.numeric_export.rgb_bits: 必须为 1..8 整数，8 为无损')
        for key in ('depth_step_m','flow_step_px'):
            positive(numeric[key],f'storage.numeric_export.{key}')
        if type(numeric['compression_level']) is not int or not 0 <= numeric['compression_level'] <= 9:
            raise ValueError('storage.numeric_export.compression_level: 必须为 0..9 整数')
        if not isinstance(numeric['baseline_classes'],list) or not all(isinstance(name,str) and name for name in numeric['baseline_classes']):
            raise ValueError('storage.numeric_export.baseline_classes: 必须为类别名称列表')
    for key in ('fallback_sigma_pixels', 'fallback_cutoff_sigma', 'penetration_epsilon'):
        positive(cfg['force'][key], f'force.{key}')
    if cfg['force']['method'] != 'penetration_weighted_net_force_v1':
        raise ValueError('force.method: 不支持的估计模型')
    export = cfg['export']
    if export.get('world3d_rgb_backend','recorded') not in ('recorded','opengl','blender','godot'):
        raise ValueError('export.world3d_rgb_backend 必须为 recorded、godot、opengl 或 blender')
    interval(export['depth_range_m'], 'export.depth_range_m')
    if export['depth_range_m'][0] == export['depth_range_m'][1]:
        raise ValueError('export.depth_range_m: 上界必须大于下界')
    positive(export['force_scale_n'], 'export.force_scale_n')
    if 'finger_contact_scale_n' in export:
        positive(export['finger_contact_scale_n'], 'export.finger_contact_scale_n')
    positive(export['video_fps'], 'export.video_fps')
    if 'instance_view' in export and export['instance_view'] not in ('flow', 'instance', 'both'):
        raise ValueError('export.instance_view: 必须为 flow/instance/both')
    if 'flow_display' in export:
        positive(export['flow_display']['max_displacement_px'], 'export.flow_display.max_displacement_px')
    if 'video_mode' in export and export['video_mode'] not in ('combined', 'separate', 'both'):
        raise ValueError('export.video_mode: 必须为 combined/separate/both')
    if 'video_quality' in export and (not isinstance(export['video_quality'], (int, float)) or not 0 <= export['video_quality'] <= 10):
        raise ValueError('export.video_quality: 必须在 0..10')
    if 'video_threads' in export and (type(export['video_threads']) is not int or export['video_threads'] <= 0):
        raise ValueError('export.video_threads: 必须为正整数')
    if 'point_cloud_view_size' in export:
        size=export['point_cloud_view_size']
        if type(size) is not int or size<64 or size%4:
            raise ValueError('export.point_cloud_view_size: 必须为不小于 64 的 4 的整数倍')
    if 'layout' in export:
        layout = export['layout']
        if type(layout['main_width']) is not int or layout['main_width'] < 64 or layout['main_width'] % 4:
            raise ValueError('export.layout.main_width: 必须为不小于 64 的 4 的整数倍')
        for key in ('caption_height', 'status_height'):
            if type(layout[key]) is not int or layout[key] < 0:
                raise ValueError(f'export.layout.{key}: 必须为非负整数')
        if len(layout['background']) != 3 or not all(type(v) is int and 0 <= v <= 255 for v in layout['background']):
            raise ValueError('export.layout.background: 必须为 RGB 整数列表')
    if 'depth_display' in export:
        depth = export['depth_display']
        if depth['mode'] not in ('auto', 'fixed'):
            raise ValueError('export.depth_display.mode: 必须为 auto/fixed')
        interval(depth['percentiles'], 'export.depth_display.percentiles')
        if not depth['percentiles'][0] < depth['percentiles'][1] <= 100:
            raise ValueError('export.depth_display.percentiles: 必须为递增的 0..100 百分位')
        positive(depth['minimum_span_m'], 'export.depth_display.minimum_span_m')
        positive(depth['gamma'], 'export.depth_display.gamma')
        if not isinstance(depth['padding_m'], (int, float)) or not math.isfinite(depth['padding_m']) or depth['padding_m'] < 0:
            raise ValueError('export.depth_display.padding_m: 必须为有限非负数')
        if not isinstance(depth['near_bright'], bool):
            raise ValueError('export.depth_display.near_bright: 必须为布尔值')
        if 'palette' in depth and depth['palette'] not in ('spectrum', 'gray', 'heatmap'):
            raise ValueError('export.depth_display.palette: 必须为 spectrum/gray/heatmap')
        if 'color_stops' in depth:
            stops = depth['color_stops']
            if not isinstance(stops, list) or len(stops) < 2 or any(
                not isinstance(color, list) or len(color) != 3 or not all(type(v) is int and 0 <= v <= 255 for v in color)
                for color in stops
            ):
                raise ValueError('export.depth_display.color_stops: 至少需要两个 0..255 RGB 色点')
    if 'world3d' in cfg:
        _validate_world3d(cfg['world3d'],positive)
    if include_learning:
        from .checks import validate_learning_config
        validate_learning_config(cfg)
        if "world3d_encoder_decoder" in cfg:
            from .checks.world3d_encoder_decoder import validate_encoder_decoder
            validate_encoder_decoder(cfg["world3d_encoder_decoder"])
        if "world3d_world_model" in cfg:
            from .checks.world3d_world_model import validate_world_model
            validate_world_model(cfg["world3d_world_model"])


def world3d_workspace(settings,task):
    """返回任务的有效世界 XYZ 边界；旧配置可直接提供逐任务边界。"""
    shared=settings.get('workspace',{})
    limit=settings['limits'][task]
    return [limit.get(bound,shared.get(bound)) for bound in ('lower','upper')]


def _validate_world3d(settings,positive):
    if settings.get('rgb_backend','opengl') not in ('opengl','blender','godot'):
        raise ValueError('world3d.rgb_backend 必须为 godot、opengl 或 blender')
    if 'godot_executable' in settings and (not isinstance(settings['godot_executable'],str) or not settings['godot_executable'].strip()):
        raise ValueError('world3d.godot_executable 必须为 Godot 可执行文件路径')
    if 'godot' in settings:
        godot=settings['godot']
        method=godot['rendering_method']
        driver=godot['rendering_driver']
        if method not in ('forward_plus','mobile','gl_compatibility'):
            raise ValueError('world3d.godot.rendering_method 必须为 forward_plus、mobile 或 gl_compatibility')
        if driver not in ('vulkan','d3d12','opengl3') or (method=='gl_compatibility')!=(driver=='opengl3'):
            raise ValueError('world3d.godot.rendering_driver 必须与 rendering_method 匹配')
        if type(godot['taa']) is not bool or (method=='gl_compatibility' and godot['taa']):
            raise ValueError('world3d.godot.taa 必须为布尔值，且 gl_compatibility 须关闭 TAA')
        if type(godot['msaa_samples']) is not int or godot['msaa_samples'] not in (0,2,4,8):
            raise ValueError('world3d.godot.msaa_samples 必须为 0、2、4 或 8')
        for key in ('taa_settle_frames','shadow_map_size'):
            if type(godot[key]) is not int:
                raise ValueError(f'world3d.godot.{key} 必须为正整数')
            positive(godot[key],f'world3d.godot.{key}')
        size=godot['shadow_map_size']
        if size&(size-1) or not 256<=size<=16384:
            raise ValueError('world3d.godot.shadow_map_size 必须为 256..16384 的二次幂')
        if type(godot['shadow_filter_quality']) is not int or not 0<=godot['shadow_filter_quality']<=5:
            raise ValueError('world3d.godot.shadow_filter_quality 必须为 0..5 的整数')
        for key in ('light_energy_scale','shadow_pancake_size_m','shadow_distance_m','timeout_s'):
            positive(godot[key],f'world3d.godot.{key}')
        for key in ('shadow_angle_deg','shadow_bias','shadow_normal_bias'):
            value=godot[key]
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
                raise ValueError(f'world3d.godot.{key} 必须为有限非负数')
    if 'blender_dir' in settings and (not isinstance(settings['blender_dir'],str) or not settings['blender_dir'].strip()):
        raise ValueError('world3d.blender_dir 必须为 Blender 安装目录')
    if settings.get('blender_gpu_backend','auto') not in ('auto','opengl','vulkan'):
        raise ValueError('world3d.blender_gpu_backend 必须为 auto、opengl 或 vulkan')
    tasks=settings['tasks']
    if not isinstance(tasks,list) or not tasks or any(name not in settings['limits'] for name in tasks) or len(set(tasks))!=len(tasks):
        raise ValueError('world3d.tasks 必须为六种已知任务的非空无重复列表')
    for key in ('output','robot_assets'):
        if not isinstance(settings[key],str) or not settings[key].strip():
            raise ValueError(f'world3d.{key} 必须为非空路径')
    for key in ('frame_hz','success_hold_s','phase_timeout_s','max_speed_m_s',
                'max_rotation_rad_s','ik_damping','workspace_margin_m','point_spacing_m',
                'max_points','light_intensity','light_fill'):
        positive(settings[key],f'world3d.{key}')
    if 'max_joint_target_speed_rad_s' in settings:
        positive(settings['max_joint_target_speed_rad_s'],'world3d.max_joint_target_speed_rad_s')
    if any(type(settings[key]) is not int for key in ('frame_hz','max_points')):
        raise ValueError('world3d.frame_hz 与 max_points 必须为整数')
    if type(settings.get('record_robot_arrays',True)) is not bool:
        raise ValueError('world3d.record_robot_arrays 必须为布尔值')
    servo=settings['servo']
    if not isinstance(servo['position_gains'],list) or len(servo['position_gains'])!=6:
        raise ValueError('world3d.servo.position_gains 必须对应六个关节')
    for value in servo['position_gains']:
        positive(value,'world3d.servo.position_gains')
    for key,value in servo.items():
        if key!='position_gains':
            positive(value,f'world3d.servo.{key}')
    if not .002<=servo['jaw_closed_m']<servo['jaw_open_m']<=.037:
        raise ValueError('world3d.servo 开度必须与 ALOHA 执行器范围一致')
    for key in ('random_hold_s','fault_random_hold_s'):
        values=settings[key]
        if not isinstance(values,list) or len(values)!=2:
            raise ValueError(f'world3d.{key} 必须为两项区间')
        for value in values:
            positive(value,f'world3d.{key}')
        if values[0]>values[1]:
            raise ValueError(f'world3d.{key} 范围无效')
    if 'failure_templates' in settings:
        supported={
            'assembly':{'off_axis_insertion','shallow_seating'},
            'cloth':{'missed_edge','skewed_pull'},
            'pusht':{'off_center_push','short_push'},
            'box':{'partial_close_stop','lost_lid_support'},
            'rope':{'missed_eye','short_thread'},
            'marker':{'misaligned_insertion','shallow_insertion'},
        }
        library=settings['failure_templates']
        if not isinstance(library,dict) or library.keys()!=supported.keys():
            raise ValueError('world3d.failure_templates 必须覆盖六项任务')
        for task,values in library.items():
            allowed=supported[task].union(WORLD3D_EXTRA_FAILURE_TEMPLATES[task])
            if (not isinstance(values,list) or not values or
                    any(not isinstance(value,str) or value not in allowed for value in values)
                    or len(set(values))!=len(values)):
                raise ValueError(f'world3d.failure_templates.{task} 有重复或未知模板')
    for key,probability in (('random_grasp_probability',settings['random_grasp_probability']),
                            ('expert_random_probability',settings.get('expert_random_probability',.25))):
        if type(probability) not in (int,float) or not 0<=probability<=1:
            raise ValueError(f'world3d.{key} 必须在 [0,1]')
    frames=settings['random_preference_frames']
    if type(frames) is not int or frames<1:
        raise ValueError('world3d.random_preference_frames 必须为正整数')
    ratio=settings['random_probability_ratio']
    if type(ratio) not in (int,float) or not 1<ratio<=1.30:
        raise ValueError('world3d.random_probability_ratio 必须在 (1, 1.30]')
    positive(settings['random_action_offset_m'],'world3d.random_action_offset_m')
    positive(settings['random_boundary_margin_m'],'world3d.random_boundary_margin_m')
    margin=settings['camera_workspace_margin']
    if type(margin) not in (int,float) or not 0<=margin<=1:
        raise ValueError('world3d.camera_workspace_margin 必须在 [0,1]')
    quota_keys={'expert','expert_mixed','random','retries','failure_limit'}
    seconds_keys={'expert_seconds','expert_mixed_seconds','expert_random_seconds'}

    def quotas(values,path):
        if not isinstance(values,dict) or set(values)-(quota_keys|seconds_keys|{'expert_random'}):
            raise ValueError(f'{path} 包含未知配额字段')
        for key,value in values.items():
            if key in seconds_keys:
                if type(value) not in (int,float) or not math.isfinite(value) or value<0:
                    raise ValueError(f'{path}.{key} 必须为有限非负秒数')
            elif type(value) is not int or value<0:
                raise ValueError(f'{path}.{key} 必须为非负整数')

    quotas(settings['quotas'],'world3d.quotas')
    if quota_keys-set(settings['quotas']):
        raise ValueError('world3d.quotas 缺少字段')

    def vector(value,path):
        if not isinstance(value,list) or len(value)!=3 or any(type(x) not in (int,float) or not math.isfinite(x) for x in value):
            raise ValueError(f'{path} 必须是有限三维向量')

    def workspace(bounds,path):
        lower,upper=bounds
        vector(lower,path+'.lower')
        vector(upper,path+'.upper')
        if any(hi-lo<=2*settings['workspace_margin_m'] for lo,hi in zip(lower,upper)):
            raise ValueError(f'{path} 工作区小于控制边界余量')

    if 'workspace' in settings:
        shared=settings['workspace']
        if not isinstance(shared,dict) or set(shared)!={'lower','upper'}:
            raise ValueError('world3d.workspace 必须提供 lower 和 upper')
        workspace((shared['lower'],shared['upper']),'world3d.workspace')
    vector(settings['random_span_m'],'world3d.random_span_m')
    for value in settings['random_span_m']:
        positive(value,'world3d.random_span_m')
    for task,limit in settings['limits'].items():
        path=f'world3d.limits.{task}'
        positive(limit['duration_s'],path+'.duration_s')
        workspace(world3d_workspace(settings,task),path)
        quotas(limit['quotas'],path+'.quotas')
    if 'initial_randomization' in settings:
        initial=settings['initial_randomization']
        if set(initial['tasks'])!=set(settings['limits']):
            raise ValueError('world3d.initial_randomization.tasks 必须覆盖所有任务')
        for task,values in initial['tasks'].items():
            xy=values['xy_m']
            if not isinstance(xy,list) or len(xy)!=2:
                raise ValueError(f'{task}.xy_m 必须有两个半幅')
            for axis in xy:
                if type(axis) not in (int,float) or not math.isfinite(axis) or axis<0:
                    raise ValueError(f'{task}.xy_m 必须为有限非负数')
            if type(values['yaw_deg']) not in (int,float) or not 0<=values['yaw_deg']<=180:
                raise ValueError(f'{task}.yaw_deg 必须在 [0,180]')
        for key,limit in (('rope_arch_m',.1),('saturation',1),('value',1)):
            values=initial[key]
            if not isinstance(values,list) or len(values)!=2 or not all(type(x) in (int,float) for x in values) or not 0<=values[0]<=values[1]<=limit:
                raise ValueError(f'world3d.initial_randomization.{key} 区间无效')
        delta=initial['pusht_goal_delta_deg']
        if type(delta) not in (int,float) or not 0<=delta<=180:
            raise ValueError('world3d.initial_randomization.pusht_goal_delta_deg 必须在 [0,180]')
    if 'finger_force_resolution' in settings:
        size=settings['finger_force_resolution']
        if not isinstance(size,list) or len(size)!=2 or any(type(n) is not int or n<2 for n in size):
            raise ValueError('world3d.finger_force_resolution 必须是两个不小于 2 的整数')
    if 'cloth' in settings:
        cloth=settings['cloth']
        if 'size_m' in cloth:
            sides=cloth['size_m']
            if not isinstance(sides,list) or len(sides)!=2:
                raise ValueError('world3d.cloth.size_m 必须是两条边长')
            for side in sides:
                positive(side,'world3d.cloth.size_m')
            if 'cloth' in settings['tasks'] and 'initial_randomization' in settings:
                lower,upper=world3d_workspace(settings,'cloth')
                jitter=settings['initial_randomization']['tasks']['cloth']
                max_yaw=math.radians(jitter['yaw_deg'])
                # 最大投影出现在允许的偏航边界或矩形对角线与该轴对齐时。
                for i,side in enumerate(sides):
                    other=sides[1-i]
                    angle=min(max_yaw,math.atan2(other,side))
                    extent=(side*math.cos(angle)+other*math.sin(angle))/2+jitter['xy_m'][i]
                    if extent>min(-lower[i],upper[i])-settings['workspace_margin_m']:
                        raise ValueError('world3d.cloth.size_m 与初态扰动合计超出叠布工作区')
        size=cloth['mesh_size']
        if not isinstance(size,list) or len(size)!=2 or any(type(n) is not int or n<5 or n%2==0 for n in size):
            raise ValueError('world3d.cloth.mesh_size 必须是两个不小于 5 的奇数')
        if type(cloth['solver_iterations']) is not int or cloth['solver_iterations']<1:
            raise ValueError('world3d.cloth.solver_iterations 必须为正整数')
        lo,hi=cloth['wrinkle_height_m']
        if not 0<=lo<=hi<=.025:
            raise ValueError('world3d.cloth.wrinkle_height_m 区间无效')
        if not servo['jaw_closed_m']<cloth['jaw_open_m']<=.037:
            raise ValueError('world3d.cloth.jaw_open_m 超出夹爪执行器范围')
        positive(cloth['minimum_z_m'],'world3d.cloth.minimum_z_m')
    if 'rope_pickup_minimum_z_m' in settings:
        positive(settings['rope_pickup_minimum_z_m'],'world3d.rope_pickup_minimum_z_m')
    for key in ('assembly_jaw_open_m','box_jaw_open_m'):
        if key in settings and not servo['jaw_closed_m']<settings[key]<=.037:
            raise ValueError(f'world3d.{key} 超出夹爪执行器范围')
    if 'box_lid_initial_rad' in settings and not 0<settings['box_lid_initial_rad']<math.pi:
        raise ValueError('world3d.box_lid_initial_rad 必须在 0 到 π 之间')
    if 'box_hinge_friction_nm' in settings:
        positive(settings['box_hinge_friction_nm'],'world3d.box_hinge_friction_nm')
    for name,camera in settings['cameras'].items():
        path=f'world3d.cameras.{name}'
        for key in ('fit_workspace','clip_workspace'):
            if key in camera and type(camera[key]) is not bool:
                raise ValueError(f'{path}.{key} 必须为布尔值')
        if not name or '/' in name or name in ('point_cloud','robot') or camera['mount'] not in ('world','left','right'):
            raise ValueError(f'{path} 名称或 mount 无效')
        for key in ('position','lookat','up'):
            vector(camera[key],path+'.'+key)
        for key in ('fovy','near','far','height','width','every'):
            positive(camera[key],path+'.'+key)
        if not (camera['fovy']<180 and camera['near']<camera['far']) or any(type(camera[key]) is not int for key in ('height','width','every')):
            raise ValueError(f'{path} 视场、裁剪或尺寸无效')
        names=camera['modalities']
        if not isinstance(names,list) or any(value not in ('rgb','depth','seg_semantic','seg_instance') for value in names) or len(set(names))!=len(names):
            raise ValueError(f'{path}.modalities 包含重复或未知项')
    if 'point_cloud' in settings:
        cloud=settings['point_cloud']
        if not isinstance(cloud,dict) or cloud.get('mode') not in ('geometry','depth','off'):
            raise ValueError('world3d.point_cloud.mode 必须为 geometry、depth 或 off')
        every=cloud.get('depth_every')
        if type(every) is not int or every<1:
            raise ValueError('world3d.point_cloud.depth_every 必须为正整数')
        cameras=cloud.get('cameras')
        if not isinstance(cameras,list) or any(not isinstance(name,str) or name not in settings['cameras'] for name in cameras) or len(set(cameras))!=len(cameras):
            raise ValueError('world3d.point_cloud.cameras 必须为无重复的已配置相机列表')
        if cloud['mode']=='depth' and not cameras and not any(camera['modalities'] for camera in settings['cameras'].values()):
            raise ValueError('深度点云需要启用相机或在 world3d.point_cloud.cameras 显式选择相机')


def _validate_clutter(clutter, scene, interval):
    """校验新增的可选杂物配置；不更改历史记录中未出现的字段。"""
    if not isinstance(clutter, dict):
        raise ValueError('scene.clutter: 必须为配置映射')
    for key in ('enabled', 'dynamic'):
        if not isinstance(clutter[key], bool):
            raise ValueError(f'scene.clutter.{key}: 必须为布尔值')
    if 'placement' in clutter and clutter['placement'] not in ('interactive','clear'):
        raise ValueError('scene.clutter.placement: 必须为 interactive/clear')
    if 'path_fraction' in clutter:
        value = clutter['path_fraction']
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not 0 <= value <= 1:
            raise ValueError('scene.clutter.path_fraction: 必须在 0..1')
    if 'path_band' in clutter and (not isinstance(clutter['path_band'],(int,float)) or not math.isfinite(clutter['path_band']) or clutter['path_band'] <= 0):
        raise ValueError('scene.clutter.path_band: 必须为有限正数')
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
