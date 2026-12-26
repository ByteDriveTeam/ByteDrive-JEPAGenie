"""合并 YAML 默认配置和覆盖，并解析子项目路径。

模块: config/__init__.py
依赖: PyYAML, config/schema.py
读取配置: config/default.yaml 及显式覆盖
对外接口: load_config, project_path, ROOT
"""

from pathlib import Path

import yaml

from .schema import PATHS, normalize_supervision, validate_config


ROOT = Path(__file__).resolve().parents[1]


def project_path(value):
    """以子项目根目录为相对路径的解析基准。"""
    return (ROOT / value).resolve()


def _merge(default, override, prefix=""):
    if not isinstance(override, dict):
        raise ValueError(f"{prefix.rstrip('.') or '配置'} 必须是映射")
    for key, value in override.items():
        field = f"{prefix}{key}"
        if key not in default:
            raise ValueError(f"未知配置字段 {field}")
        if isinstance(default[key], dict):
            _merge(default[key], value, field + ".")
        else:
            default[key] = value


def load_config(path=None, *, overrides=None, **paths):
    """加载配置并返回带绝对路径的设置。"""
    settings = yaml.safe_load((ROOT / "config/default.yaml").read_text(encoding="utf-8"))
    if path is not None:
        source = project_path(path)
        override = yaml.safe_load(source.read_text(encoding="utf-8"))
        if override is not None:
            if not isinstance(override, dict):
                raise ValueError(f"{source} 的配置必须是映射")
            if isinstance(override.get("supervision"), dict):
                override["supervision"] = normalize_supervision(override["supervision"])
            _merge(settings, override)
    if overrides is not None:
        if not isinstance(overrides, dict):
            raise ValueError("overrides 必须是映射")
        if isinstance(overrides.get("supervision"), dict):
            overrides = {**overrides, "supervision": normalize_supervision(overrides["supervision"])}
        _merge(settings, overrides)
    _merge(settings, {name: str(value) for name, value in paths.items() if value is not None})
    validate_config(settings)
    for name in PATHS:
        settings[name] = str(project_path(settings[name]))
    cache_dir = settings["training"]["dino_cache_dir"]
    if cache_dir is not None:
        settings["training"]["dino_cache_dir"] = str(project_path(cache_dir))
    return settings
