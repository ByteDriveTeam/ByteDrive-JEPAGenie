"""提供 python -m jepagenie_sim 入口。

模块: src/jepagenie_sim/__main__.py
依赖: cli
读取配置: —
对外接口: main
"""

from .cli import main

if __name__ == '__main__':
    raise SystemExit(main())
