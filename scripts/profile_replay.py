"""测量同一真实回合的重建、导出和可选 cProfile，单独报告初始化耗时。

模块: scripts/profile_replay.py
依赖: data, src.reconstruction, vis, 标准库
读取配置: 输入回合中的配置，不覆盖当前默认 YAML
对外接口: main
"""

import argparse
import cProfile
import json
import inspect
from pathlib import Path
import time

from data import EpisodeReader
from src.reconstruction import FrameResolver, reconstruct
from vis import export_episode


def main():
    """输出基于相同帧集合的实测秒数；数组导出需显式启用以免展开大型文件。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('episode')
    parser.add_argument('--output', required=True)
    parser.add_argument('--frames', type=int, default=40)
    parser.add_argument('--arrays', action='store_true')
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args()
    path = Path(args.episode).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.frames <= 0:
        raise ValueError('--frames 必须为正整数')
    started = time.perf_counter()
    with EpisodeReader(path) as reader, FrameResolver(reader) as resolver:
        indices = list(range(min(args.frames, reader.length)))
        result = {'source': str(path), 'frames': len(indices), 'setup_s': time.perf_counter()-started,
                  'implementation': inspect.getfile(FrameResolver)}
        started = time.perf_counter()
        for index in indices:
            resolver.resolve(index)
        result['resolve_s'] = time.perf_counter()-started
    started = time.perf_counter()
    reconstruct(path, output/'reconstructed.h5', indices=indices)
    result['reconstruct_s'] = time.perf_counter()-started
    started = time.perf_counter()
    export_episode(path, output/'export', indices, save_arrays=args.arrays)
    result['export_s'] = time.perf_counter()-started
    result['export_arrays'] = args.arrays
    if args.profile:
        with EpisodeReader(path) as reader, FrameResolver(reader) as resolver:
            profiler = cProfile.Profile()
            profiler.enable()
            for index in indices:
                resolver.resolve(index)
            profiler.disable()
            profiler.dump_stats(output/'resolve.prof')
    (output/'timing.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
