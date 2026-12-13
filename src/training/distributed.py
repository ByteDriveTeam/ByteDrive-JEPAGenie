"""管理训练进程组、DDP 包装和按优化器边界归约的梯度。

模块: src/training/distributed.py
依赖: torch
读取配置: —（调用方提供设备，torchrun 提供 rank 环境）
对外接口: DistributedRun, distributed_run, LocalBackward, synchronize_gradients
"""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import os

import torch
from torch import distributed as dist, nn
from torch.nn.parallel import DistributedDataParallel


@dataclass(frozen=True)
class DistributedRun:
    """使用当前默认进程组的设备、rank 与集合通信。"""

    device: torch.device
    rank: int = 0
    size: int = 1
    local_size: int = 1

    def wrap(self, model, **options):
        if self.size == 1:
            return model
        devices = [self.device.index] if self.device.type == "cuda" else None
        return DistributedDataParallel(model, device_ids=devices, **options)

    def sum(self, tensor):
        if self.size > 1:
            dist.all_reduce(tensor)
        return tensor

    def minimum(self, value):
        if self.size == 1:
            return value
        tensor = torch.tensor(value, device=self.device)
        dist.all_reduce(tensor, op=dist.ReduceOp.MIN)
        return int(tensor.item())

    def gather(self, value):
        """仅在 rank 0 收集可序列化对象。"""
        if self.size == 1:
            return [value]
        result = [None] * self.size if self.rank == 0 else None
        dist.gather_object(value, result, dst=0)
        return result

    def primary(self, operation, *args, **kwargs):
        """执行一次共享 I/O，并让所有 rank 收到结果或失败。"""
        if self.size == 1:
            return operation(*args, **kwargs)
        outcome = [None, None]
        error = None
        if self.rank == 0:
            try:
                outcome[0] = operation(*args, **kwargs)
            except Exception as exc:
                error = exc
                outcome[1] = f"{type(exc).__name__}: {exc}"
        dist.broadcast_object_list(outcome, src=0)
        if error is not None:
            raise error
        if outcome[1] is not None:
            raise RuntimeError(outcome[1])
        return outcome[0]

    @contextmanager
    def check_local(self):
        """让本地分片的异常在下一次集合通信之前传到所有 rank。"""
        if self.size == 1:
            yield
            return
        error = None
        try:
            yield
        except Exception as exc:
            error = exc
        if not self.minimum(int(error is None)):
            messages = [None] * self.size
            detail = f"rank {self.rank}: {type(error).__name__}: {error}" if error else None
            dist.all_gather_object(messages, detail)
            if error is not None:
                raise error
            raise RuntimeError("; ".join(message for message in messages if message))


@contextmanager
def distributed_run(requested, select_device):
    """复用外部进程组，或根据 torchrun 环境初始化并释放进程组。"""
    initialized = dist.is_available() and dist.is_initialized()
    size = dist.get_world_size() if initialized else int(os.environ.get("WORLD_SIZE", 1))
    rank = dist.get_rank() if initialized else int(os.environ.get("RANK", 0))
    if size > 1 and (requested.startswith("cuda") or (requested == "auto" and torch.cuda.is_available())):
        requested = f"cuda:{os.environ['LOCAL_RANK']}"
    device = select_device(requested)
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        device = torch.device("cuda", index)
        torch.cuda.set_device(device)
    owns_group = size > 1 and not initialized
    if owns_group:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        local_size = int(os.environ.get("LOCAL_WORLD_SIZE", size))
        yield DistributedRun(device, rank, size, local_size)
    finally:
        if owns_group:
            dist.destroy_process_group()


class _TrainingForward(nn.Module):
    """将有独立反传边界的模型方法接入 DDP forward，支持单独绑定编译后入口。"""

    def __init__(self, model, methods=None):
        super().__init__()
        self.model = model
        self._methods = dict(methods) if methods else {}

    def forward(self, method, *args, **kwargs):
        fn = self._methods.get(method)
        return fn(*args, **kwargs) if fn is not None else getattr(self.model, method)(*args, **kwargs)


class LocalBackward:
    """保留多个局部前向/反传，在完整更新组结束后由调用方归约。"""

    def __init__(self, model, run, methods=None):
        self.wrapped = run.wrap(_TrainingForward(model, methods), broadcast_buffers=False)
        self.distributed = run.size > 1

    def no_sync(self):
        return self.wrapped.no_sync() if self.distributed else nullcontext()

    def __call__(self, method, *args, **kwargs):
        return self.wrapped(method, *args, **kwargs)


@torch.no_grad()
def synchronize_gradients(model, run):
    """分桶求和已按全局样本数加权的梯度，保留全局缺失的梯度。"""
    if run.size == 1:
        return
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    present = torch.tensor([p.grad is not None for p in parameters], device=run.device, dtype=torch.int32)
    used = [p for p, count in zip(parameters, run.sum(present).tolist(), strict=True) if count]
    # 训练主权重为 FP32，按 25 MiB 限制暂存；单个更大的参数独占一桶。
    bucket, elements = [], 0
    for parameter in used:
        if bucket and (elements + parameter.numel()) * parameter.element_size() > 25 * 1024**2:
            _sum_bucket(bucket, elements, run)
            bucket, elements = [], 0
        bucket.append(parameter)
        elements += parameter.numel()
    if bucket:
        _sum_bucket(bucket, elements, run)


def _sum_bucket(bucket, elements, run):
    buffer = bucket[0].new_zeros(elements)
    views = buffer.split([parameter.numel() for parameter in bucket])
    for parameter, view in zip(bucket, views, strict=True):
        if parameter.grad is not None:
            view.view_as(parameter).copy_(parameter.grad)
    run.sum(buffer)
    for parameter, view in zip(bucket, views, strict=True):
        if parameter.grad is None:
            parameter.grad = view.view_as(parameter).clone()
        else:
            parameter.grad.copy_(view.view_as(parameter))
