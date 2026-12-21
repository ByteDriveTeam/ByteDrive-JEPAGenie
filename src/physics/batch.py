"""在采样帧之间提交可批量推进的物理请求。

模块: src/physics/batch.py
依赖: 标准库
读取配置: —
对外接口: Step, StepResult, run_episodes, collection_backend
"""

from contextlib import ExitStack
from dataclasses import dataclass


def collection_backend(cfg,*,push_t=False):
    """仅在显式启用时加载 CUDA 依赖并检查设备。"""
    if cfg['simulation'].get('physics_backend')=='cuda':
        try:
            from .cuda import open_cuda
        except ImportError as error:
            raise RuntimeError('请安装 CUDA 采集依赖 requirements-cuda.txt') from error
        return open_cuda(cfg,push_t=push_t)
    return None


@dataclass
class Step:
    """一个回合在下一个记录边界前的积分请求。"""

    model: object
    data: object
    count: int
    scene: str
    seed: int
    workspace: tuple | None = None
    contacts: bool = False


@dataclass
class StepResult:
    """返回可用步数、失效原因和可选的末步夹持接触。"""

    steps: int
    reason: str | None = None
    contacts: tuple | None = None


def run_episodes(episodes, backend=None):
    """按帧推进一批协程，在写入器关闭前传播任何步进异常。"""
    episodes=list(episodes)
    active=dict.fromkeys(range(len(episodes)))
    results=[None]*len(episodes)
    with ExitStack() as stack:
        if backend is not None:
            stack.callback(backend.clear)
        for episode in episodes:
            stack.callback(episode.close)
        while active:
            waiting={}
            for index,result in active.items():
                try:
                    waiting[index]=episodes[index].send(result)
                except StopIteration as done:
                    results[index]=done.value
            if not waiting:
                break
            active=dict(zip(waiting,backend.step(list(waiting.values())),strict=True))
    return results
