"""提供递归覆盖、字段校验和项目根目录路径解析。

模块: config/__init__.py
依赖: PyYAML, config.schema
读取配置: config/default.yaml 及显式覆盖
对外接口: load_config, merge_config, load_export_config, project_path, ROOT
"""

from copy import deepcopy
from pathlib import Path
import yaml
from .schema import validate_config

ROOT = Path(__file__).resolve().parent.parent


def project_path(path) -> Path:
    """将相对路径固定解析到项目根目录。"""
    value = Path(path)
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


def _merge(base, override, prefix=''):
    for key, value in override.items():
        if key not in base:
            # 相机名称是用户定义的键；相机字段仍按模板验证。
            if prefix == 'cameras.':
                template = deepcopy(next(iter(base.values())))
                _merge(template, value, prefix + key + '.')
                base[key] = template
                continue
            raise ValueError(f'未知配置字段: {prefix}{key}')
        if isinstance(base[key], dict) and isinstance(value, dict):
            _merge(base[key], value, prefix + key + '.')
        else:
            base[key] = value


def load_config(path=None, overrides=None) -> dict:
    """加载默认 YAML 并递归合并覆盖；返回独立配置对象。"""
    cfg = yaml.safe_load((ROOT / 'config/default.yaml').read_text(encoding='utf-8'))
    if path is not None:
        loaded = yaml.safe_load(project_path(path).read_text(encoding='utf-8'))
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
    _merge(result, override)
    validate_config(result)
    return result


def load_export_config(recorded, overrides=None):
    """数据配置读记录，导出显示读当前默认值，显式覆盖最后应用。

    export 下的布局、色带、显示范围、编码和播放设置与采集无关，
    不应被回合中旧的 export 快照覆盖。其他节保持保存值。
    """
    result = deepcopy(recorded)
    result['export'] = load_config()['export']
    if overrides:
        _merge(result, deepcopy(overrides))
    validate_config(result)
    return result
