"""检查子项目全部功能文件和 Doc/Index.md 一一对应。

模块: tools/check_index.py
依赖: 标准库
读取配置: —
对外接口: main
"""

from collections import Counter
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
IGNORED = {'.git', '.venv', '__pycache__', '.pytest_cache', 'build', 'dist', 'output'}


def main():
    """检查未登记、重复、失效或无职责描述的索引条目。"""
    files = set()
    for directory, children, names in os.walk(ROOT):
        children[:] = [child for child in children if child not in IGNORED and not child.endswith('.egg-info')]
        for name in names:
            files.add((Path(directory) / name).relative_to(ROOT).as_posix())
    entries = Counter()
    for line in (ROOT / 'Doc/Index.md').read_text(encoding='utf-8').splitlines():
        if not line.startswith('- `'):
            continue
        path, separator, purpose = line[3:].partition('` — ')
        if not path or not separator or not purpose.strip():
            raise SystemExit(f'索引格式错误: {line}')
        entries[path] += 1
    missing = sorted(files - entries.keys())
    stale = sorted(entries.keys() - files)
    duplicate = sorted(path for path, count in entries.items() if count > 1)
    if missing or stale or duplicate:
        raise SystemExit(f'缺失: {missing}\n失效: {stale}\n重复: {duplicate}')
    print(f'Index OK: {len(files)} files')


if __name__ == '__main__':
    main()
