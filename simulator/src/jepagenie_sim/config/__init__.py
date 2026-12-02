"""加载打包默认值、显式工作目录与递归配置覆盖。

模块: src/jepagenie_sim/config/__init__.py
依赖: PyYAML, config.schema
读取配置: default.yaml 及调用方覆盖
对外接口: Config, load_config, resolve_path
"""

from collections.abc import Mapping
from importlib.resources import files
from pathlib import Path

import yaml

from .schema import Config, parse_config

__all__ = ['Config', 'load_config', 'resolve_path']


def resolve_path(path, workdir=None):
    """解析绝对路径，或基于显式的绝对工作目录解析相对路径。"""
    path = Path(path)
    if not path.is_absolute():
        if workdir is None or not Path(workdir).is_absolute():
            raise ValueError(f'相对路径 {path} 需要显式的绝对工作目录')
        path = Path(workdir) / path
    return path.resolve()


def _merge(base, overlay, prefix=''):
    if not isinstance(overlay, Mapping):
        raise ValueError(f'{prefix or "配置"} 必须是映射')
    for key, value in overlay.items():
        if key not in base:
            raise ValueError(f'未知配置项 {prefix}{key}')
        if isinstance(base[key], dict):
            _merge(base[key], value, f'{prefix}{key}.')
        else:
            base[key] = value


def load_config(path=None, *, overrides=None, workdir=None):
    """依次合并打包默认值、YAML 文件及调用方覆盖。"""
    values = yaml.safe_load(files(__package__).joinpath('default.yaml').read_text(encoding='utf-8'))
    if path is not None:
        source = resolve_path(path, workdir)
        _merge(values, yaml.safe_load(source.read_text(encoding='utf-8')))
    if overrides is not None:
        _merge(values, overrides)
    return parse_config(values)
