"""为归档读取及 3DWS 监督绑定显式指定的主项目。

模块: robotic_vision/collector.py
依赖: 标准库
读取配置: collector_root
对外接口: bind_collector
"""

import builtins
from dataclasses import dataclass
from importlib import import_module
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec, SourceFileLoader
from importlib.util import spec_from_file_location
from pathlib import Path
import sys
from threading import Lock


_PACKAGES = frozenset(("config", "data", "src"))


@dataclass(frozen=True)
class _Collector:
    """同一源码树的模块通过同一私有前缀导入。"""

    namespace: str

    def load(self, name):
        """读取指定的主项目模块。"""
        return import_module(f"{self.namespace}.{name}")


class _CollectorLoader(SourceFileLoader):
    """只对采集器代码的绝对导入应用私有前缀。"""

    def exec_module(self, module):
        namespace = module.__name__.partition(".")[0]
        original_import = builtins.__import__

        def collector_import(name, globals=None, locals=None, fromlist=(), level=0):
            package = name.partition(".")[0]
            if level or package not in _PACKAGES:
                return original_import(name, globals, locals, fromlist, level)
            imported = original_import(f"{namespace}.{name}", globals, locals, fromlist, 0)
            # 无 fromlist 时，Python 绑定导入名称的顶层包。
            return imported if fromlist else sys.modules[f"{namespace}.{package}"]

        module.__dict__["__builtins__"] = dict(vars(builtins), __import__=collector_import)
        super().exec_module(module)


class _CollectorFinder(MetaPathFinder):
    """仅解析已绑定源码树中的三个主项目包。"""

    def __init__(self):
        self.roots = {}

    def find_spec(self, fullname, path=None, target=None):
        namespace, _, name = fullname.partition(".")
        root = self.roots.get(namespace)
        if root is None:
            return None
        if not name:
            return ModuleSpec(fullname, loader=None, is_package=True)
        parts = name.split(".")
        if parts[0] not in _PACKAGES or not all(part.isidentifier() for part in parts):
            return None
        source = root.joinpath(*parts)
        package = source / "__init__.py"
        if package.is_file():
            loader = _CollectorLoader(fullname, str(package))
            return spec_from_file_location(fullname, package, loader=loader, submodule_search_locations=[str(source)])
        source = source.with_suffix(".py")
        if source.is_file():
            return spec_from_file_location(fullname, source, loader=_CollectorLoader(fullname, str(source)))
        return None


_FINDER = _CollectorFinder()
_COLLECTORS = {}
_BIND_LOCK = Lock()


def bind_collector(root):
    """返回与显式指定源码树关联的私有导入入口。"""
    root = Path(root).resolve()
    with _BIND_LOCK:
        if root not in _COLLECTORS:
            if any(not (root / name / "__init__.py").is_file() for name in _PACKAGES):
                raise FileNotFoundError(f"collector_root 缺少 ByteDrive-JEPAGenie 源码: {root}")
            namespace = f"_robotic_vision_collector_{len(_COLLECTORS)}"
            _FINDER.roots[namespace] = root
            if not _COLLECTORS:
                # 私有包的所有 Python 子模块需要经此查找器加载。
                sys.meta_path.insert(0, _FINDER)
            _COLLECTORS[root] = _Collector(namespace)
        return _COLLECTORS[root]
