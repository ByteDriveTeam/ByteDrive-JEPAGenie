"""集中解析仿真示例与性能验收的命令行参数。

模块: src/jepagenie_sim/cli.py
依赖: 标准库, torch, benchmark, config
读取配置: simulation, benchmark
对外接口: main
"""

import argparse
import json
from pathlib import Path

import torch

from .benchmark import benchmark, compare_substeps, run_demo
from .config import load_config


def main(argv=None):
    """运行无渲染示例、吞吐基准或等预算子步对照。"""
    parser = argparse.ArgumentParser(prog='jepagenie-sim', description='PyTorch 批量刚软体物理仿真')
    parser.add_argument('command', choices=('demo', 'benchmark', 'compare-substeps'))
    parser.add_argument('--config', type=Path)
    parser.add_argument('--workdir', type=Path)
    parser.add_argument('--device')
    parser.add_argument('--step-dt-s', type=float)
    parser.add_argument('--substeps', type=int)
    parser.add_argument('--solver-iterations', type=int)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--warmup-steps', type=int)
    parser.add_argument('--batch-sizes', type=int, nargs='+')
    parser.add_argument('--cpu-threads', type=int)
    args = parser.parse_args(argv)
    if args.cpu_threads is not None:
        if args.cpu_threads < 1:
            parser.error('--cpu-threads 必须为正整数')
        torch.set_num_threads(args.cpu_threads)
    sections = {'simulation': ('device', 'step_dt_s', 'substeps', 'solver_iterations'),
                'benchmark': ('warmup_steps', 'batch_sizes')}
    overrides = {section: {name: getattr(args, name) for name in names if getattr(args, name) is not None}
                 for section, names in sections.items()}
    if args.steps is not None:
        field = 'comparison_steps' if args.command == 'compare-substeps' else 'timing_steps'
        overrides['benchmark'][field] = args.steps
    try:
        config = load_config(args.config, overrides=overrides, workdir=args.workdir)
        command = {'demo': run_demo, 'benchmark': benchmark, 'compare-substeps': compare_substeps}[args.command]
        result = command(config)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'{error}\n')
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0
