"""机器人三视角视觉特征与训练系统。

模块: robotic_vision
依赖: 标准库
读取配置: —
对外接口: 见 robotic_vision.model、robotic_vision.config。
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys


def _load_config_package():
    """将项目根目录下的配置包注册为唯一的外部子包。"""
    name = f"{__name__}.config"
    if name in sys.modules:
        return sys.modules[name]
    directory = Path(__file__).resolve().parents[1] / "config"
    spec = spec_from_file_location(name, directory / "__init__.py", submodule_search_locations=[str(directory)])
    module = module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


config = _load_config_package()
