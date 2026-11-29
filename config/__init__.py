"""安全加载 YAML（优先 LibYAML），提供递归覆盖、字段校验和项目路径解析。

模块: config/__init__.py
依赖: PyYAML, config.schema
读取配置: config/default.yaml 及显式覆盖
对外接口: load_config, merge_config, load_export_config, target_is_hidden, project_path, world3d_workspace, ROOT
"""

from copy import deepcopy
from pathlib import Path
import yaml
from .schema import validate_config, world3d_workspace

ROOT = Path(__file__).resolve().parent.parent
_SAFE_LOADER = getattr(yaml, 'CSafeLoader', yaml.SafeLoader)


def target_is_hidden(cfg):
    """读取数据生成策略；旧回合未保存开关时保留原来的可见目标。"""
    return cfg['scene'].get('hide_target',False)


def project_path(path) -> Path:
    """将相对路径固定解析到项目根目录。"""
    value = Path(path)
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


def _merge(base, override, prefix=''):
    for key, value in override.items():
        if prefix=='world3d.point_cloud.' and key=='mode' and value is False:
            # PyYAML 按 YAML 1.1 将未加引号的 off 解析为 False。
            value='off'
        if key not in base:
            # 相机名称是用户定义的键；相机字段仍按模板验证。
            if prefix in ('cameras.', 'world3d.cameras.'):
                template = deepcopy(next(iter(base.values())))
                _merge(template, value, prefix + key + '.')
                base[key] = template
                continue
            if prefix.startswith('world3d.limits.') and prefix.endswith('.quotas.'):
                base[key] = value
                continue
            if key in ('lower','upper') and prefix.startswith('world3d.limits.') and prefix.count('.')==3:
                base[key] = value
                continue
            raise ValueError(f'未知配置字段: {prefix}{key}')
        if isinstance(base[key], dict) and isinstance(value, dict):
            _merge(base[key], value, prefix + key + '.')
        else:
            base[key] = value


def load_config(path=None, overrides=None) -> dict:
    """加载默认 YAML 并递归合并覆盖；返回独立配置对象。"""
    # LibYAML 使用相同安全构造器；仍逐次读文件并返回独立配置，避免缓存过期。
    cfg = yaml.load((ROOT / 'config/default.yaml').read_text(encoding='utf-8'), Loader=_SAFE_LOADER)
    if path is not None:
        loaded = yaml.load(project_path(path).read_text(encoding='utf-8'), Loader=_SAFE_LOADER)
        if not isinstance(loaded, dict):
            raise ValueError('配置文件必须包含映射')
        _merge(cfg, loaded)
    if overrides:
        _merge(cfg, deepcopy(overrides))
    validate_config(cfg)
    return cfg


def merge_config(base, override):
    """基于已保存配置应用用户覆盖，避免新的默认值污染历史记录。"""
    result = deepcopy(base)
    result['scene'].setdefault('hide_target',target_is_hidden(base))
    if any(key not in result['controller'] for key in ('push_mode','push_alignment_m')):
        current=load_config()['controller']
        result['controller'].setdefault('push_mode','predictive')
        result['controller'].setdefault('push_alignment_m',current['push_alignment_m'])
    for section in ('storage','export'):
        if 'episode_workers' not in result[section]:
            result[section]['episode_workers']=load_config()[section]['episode_workers']
    _merge(result, override)
    validate_config(result, include_learning=False)
    return result


def load_export_config(recorded, overrides=None):
    """数据配置读记录，导出显示读当前默认值，显式覆盖最后应用。

    export 下的布局、色带、显示范围、编码和播放设置与采集无关，
    不应被回合中旧的 export 快照覆盖。其他节保持保存值；旧记录缺失
    的新增 numeric_export 节、固定编码方式和存储执行选项单独补默认；缺少 hide_target
    的历史记录保留可见目标语义，不能被当前隐藏默认值改写。
    旧记录缺少推动策略时保留 predictive 身份，新增反馈尺度只补中央默认。
    """
    result = deepcopy(recorded)
    current = load_config()
    if 'world3d' in result:
        # 缺少后端字段的历史回合使用 MuJoCo，不能被新的 Godot 默认值改写。
        result['world3d'].setdefault('rgb_backend','opengl')
        # 旧式回合没有点云模式字段，当时采集的是几何点云。
        legacy_cloud={**current['world3d']['point_cloud'],'mode':'geometry'}
        result['world3d'].setdefault('point_cloud',legacy_cloud)
        for key,value in current['world3d'].items():
            result['world3d'].setdefault(key,deepcopy(value))
        result['world3d']['quotas'].setdefault('expert_random',0)
        for key in ('expert_seconds','expert_mixed_seconds','expert_random_seconds'):
            result['world3d']['quotas'].setdefault(key,0.0)
        # 外部渲染运行机可以与采集机不同；质量配置保留记录或显式覆盖。
        result['world3d']['blender_dir']=current['world3d']['blender_dir']
        result['world3d']['blender_gpu_backend']=current['world3d']['blender_gpu_backend']
        result['world3d']['godot_executable']=current['world3d']['godot_executable']
        if 'cloth' not in recorded['world3d']:
            # 历史布料尺寸由内嵌场景决定。
            result['world3d']['cloth'].pop('size_m',None)
    result['export'] = current['export']
    result['scene'].setdefault('hide_target',target_is_hidden(recorded))
    # 历史采集使用物理预测；新增默认反馈不应改写其策略身份。
    result['controller'].setdefault('push_mode','predictive')
    result['controller'].setdefault('push_alignment_m',current['controller']['push_alignment_m'])
    for key in ('encoding_workers','overlap_episodes','episode_workers'):
        result['storage'].setdefault(key,current['storage'][key])
    # 旧记录没有此独立导出格式；仅为新增字段补默认，不覆盖已保存的精度选择。
    if 'numeric_export' not in result['storage']:
        result['storage']['numeric_export'] = deepcopy(current['storage']['numeric_export'])
    elif 'rgb_bits' not in result['storage']['numeric_export']:
        # 新增选项未被历史配置明确选择时补默认；已保存位宽不得被当前默认覆盖。
        result['storage']['numeric_export']['rgb_bits'] = current['storage']['numeric_export']['rgb_bits']
    for key in ('depth_encoding','flow_encoding'):
        result['storage']['numeric_export'].setdefault(key,current['storage']['numeric_export'][key])
    if overrides:
        _merge(result, deepcopy(overrides))
    # 回合中历史训练配置仅为记录，不要求它符合当前模型结构。
    validate_config(result, include_learning=False)
    return result
