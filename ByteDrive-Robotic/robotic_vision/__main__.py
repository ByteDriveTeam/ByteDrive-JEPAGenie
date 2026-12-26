"""视觉项目的数据检查、训练和验证命令。

模块: robotic_vision/__main__.py
依赖: robotic_vision.config, archives, training
读取配置: config/default.yaml 及显式覆盖
对外接口: main
"""

import argparse
import json

from .config import load_config, project_path


def main(argv=None):
    """解析参数并调用对应业务入口。"""
    parser = argparse.ArgumentParser(prog="python -m robotic_vision")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("check-data", "train", "validate"):
        sub = commands.add_parser(command)
        sub.add_argument("--data")
        sub.add_argument("--collector-root")
        if command != "validate":
            sub.add_argument("--config")
        if command != "check-data":
            sub.add_argument("--dino-weights")
        if command == "train":
            sub.add_argument("--output")
            sub.add_argument("--total-steps", type=int)
            sub.add_argument("--max-steps", type=int)
            sub.add_argument("--resume", action="store_true")
        if command == "validate":
            sub.add_argument("checkpoint")
            sub.add_argument("--dino-cache-dir")
            sub.add_argument("--precision", choices=("fp32", "bf16"))
            sub.add_argument("--num-workers", type=int, help="覆盖验证的 DataLoader 进程数，0 表示在主进程加载")
            sub.add_argument("--saved-split", action="store_true", help="在 --data 中恢复检查点的验证划分")
    args = parser.parse_args(argv)
    if args.command == "validate":
        if args.saved_split and args.data is None:
            commands.choices["validate"].error("--saved-split 需要同时指定 --data")
        from .training import validate

        paths = {key: project_path(value) for key in ("data", "collector_root", "dino_weights", "dino_cache_dir")
                 if (value := getattr(args, key)) is not None}
        print(json.dumps(validate(project_path(args.checkpoint), saved_split=args.saved_split, precision=args.precision,
                                  num_workers=args.num_workers,
                                  **paths),
                         ensure_ascii=False, indent=2))
        return 0
    train_overrides = {
        key: value for key in ("total_steps", "max_steps")
        if (value := getattr(args, key, None)) is not None
    }
    overrides = {"training": train_overrides} if train_overrides else None
    settings = load_config(args.config, overrides=overrides, data=args.data, collector_root=args.collector_root,
                           output=getattr(args, "output", None), dino_weights=getattr(args, "dino_weights", None))
    if args.command == "check-data":
        from .archives import ARCHIVE_INDEX, discover

        entries, counts = discover(settings["data"], settings["collector_root"], cache_dir=ARCHIVE_INDEX, refresh=True)
        print(json.dumps(counts, ensure_ascii=False, indent=2))
        return 0 if entries else 2
    from .training import train

    train(settings, resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
