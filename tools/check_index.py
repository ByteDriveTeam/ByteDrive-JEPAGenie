"""检查项目文件与 Doc/Index.md 的完整一一对应关系。

模块: tools/check_index.py
依赖: 标准库
读取配置: —
对外接口: main
"""

import os
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
EXCLUDED={'.git','.venv','.remotion','output','artifacts','__pycache__','.pytest_cache','.cache','build','dist'}


def main():
    """排除运行产物和本地权重目录，检查主项目及 ByteDrive-Robotic 子项目索引的缺漏、失效及重复项。"""
    files=set()
    for directory,children,names in os.walk(ROOT):
        current = Path(directory)
        if current == ROOT and 'simulator' in children:
            children.remove('simulator')
        if current == ROOT/'ByteDrive-Robotic' and 'model' in children:
            children.remove('model')
        children[:]=[name for name in children if name not in EXCLUDED and not name.endswith('.egg-info')]
        for name in names:
            path=current/name
            if path.suffix in ('.py','.yaml','.toml','.txt','.md','.gd','.gdshader') or name in ('.gitignore','.gitattributes'):
                files.add(path.relative_to(ROOT).as_posix())
    entries=[]
    for line in (ROOT/'Doc/Index.md').read_text(encoding='utf-8').splitlines():
        if line.startswith('- `') and '` — ' in line:
            entries.append(line.split('`',2)[1])
    indexed=set(entries)
    missing=sorted(files-indexed); stale=sorted(indexed-files)
    duplicate=sorted({name for name in entries if entries.count(name)>1})
    if missing or stale or duplicate:
        raise SystemExit(f'缺失: {missing}\n失效: {stale}\n重复: {duplicate}')
    print(f'Index OK: {len(files)} files')


if __name__ == '__main__':
    main()
