"""管理训练进程组、DDP 包装和按优化器边界归约的梯度。

模块: src/training/distributed.py
依赖: torch
读取配置: —（调用方提供设备，torchrun 提供 rank 环境）
对外接口: DistributedRun, distributed_run, LocalBackward
"""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from itertools import chain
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
    """分派有独立反传边界的模型方法，支持绑定编译后的入口。"""

    def __init__(self, model, methods=None):
        super().__init__()
        self.model = model
        self._methods = dict(methods) if methods else {}

    def forward(self, method, *args, **kwargs):
        fn = self._methods.get(method)
        return fn(*args, **kwargs) if fn is not None else getattr(self.model, method)(*args, **kwargs)


class LocalBackward:
    """管理独立的反传阶段及跨优化器步复用的梯度归约桶。"""

    def __init__(self, model, run, methods=None, *, parameter_groups=None):
        self.wrapped = _TrainingForward(model, methods)
        self.reducer = _GradientReducer(model, run, parameter_groups) if run.size > 1 else None

    def bind(self, methods):
        """绑定已编译的模型方法，保持原模型的权重键名。"""
        self.wrapped._methods.update(methods)

    def gradient_step(self):
        """归约本次更新的梯度，并在提交优化器之前汇总各 rank 的失败。"""
        return self.reducer.step() if self.reducer is not None else nullcontext()

    def last_backward(self, group=None):
        """在指定参数组的最后一次反传中提交已就绪的连续梯度桶。"""
        return self.reducer.last_backward(group) if self.reducer is not None else nullcontext()

    def close(self):
        """移除反传挂钩并释放通信桶。"""
        if self.reducer is not None:
            self.reducer.close()
            self.reducer = None

    def __call__(self, method, *args, **kwargs):
        return self.wrapped(method, *args, **kwargs)


_BUCKET_BYTES = 25 * 1024**2


def _bucket_parameters(parameters):
    bucket, size, placement = [], 0, None
    for parameter in parameters:
        if not parameter.requires_grad:
            continue
        key = (parameter.device, parameter.dtype)
        # 同一归约载荷中，每个参数另占一个元素记录梯度是否存在。
        width = (parameter.numel() + 1) * parameter.element_size()
        if bucket and (key != placement or size + width > _BUCKET_BYTES):
            yield bucket
            bucket, size = [], 0
        bucket.append(parameter)
        size += width
        placement = key
    if bucket:
        yield bucket


class _GradientBucket:
    def __init__(self, parameters):
        self.parameters = parameters
        lengths = [p.numel() for p in parameters]
        elements = sum(lengths)
        self.buffer = parameters[0].new_empty(elements + len(parameters))
        self.payload = self.buffer[:elements]
        self.values = tuple(view.view_as(p) for p, view in zip(
            parameters, self.payload.split(lengths), strict=True
        ))
        self.present = self.buffer[elements:]
        self.flags = self.present.unbind()

    @torch.no_grad()
    def broadcast_parameters(self):
        torch._foreach_copy_(self.values, self.parameters)
        dist.broadcast(self.payload, src=0)
        torch._foreach_copy_(self.parameters, self.values)

    @torch.no_grad()
    def submit(self, *, discard):
        if discard:
            self.buffer.zero_()
        else:
            gradients, destinations = [], []
            self.present.fill_(1)
            for parameter, view, flag in zip(self.parameters, self.values, self.flags, strict=True):
                if parameter.grad is None:
                    view.zero_()
                    flag.zero_()
                else:
                    gradients.append(parameter.grad)
                    destinations.append(view)
            if gradients:
                torch._foreach_copy_(destinations, gradients)
        return dist.all_reduce(self.buffer, async_op=True)


class _GradientReducer:
    def __init__(self, model, run, parameter_groups):
        self.run = run
        self.buckets, self.groups = [], []
        self.works = []
        self.hooks = []
        self.capture = range(0)
        with run.check_local():
            parameters = tuple(model.parameters())
            if parameter_groups is None:
                parameter_groups = (tuple(reversed(parameters)),)
            parameter_groups = tuple(tuple(group) for group in parameter_groups)
            trainable = tuple(p for p in chain.from_iterable(parameter_groups) if p.requires_grad)
            if len(set(trainable)) != len(trainable) or set(trainable) != {p for p in parameters if p.requires_grad}:
                raise ValueError("梯度参数组必须恰好覆盖当前模型的可训练参数")
            for group in parameter_groups:
                start = len(self.buckets)
                self.buckets.extend(_GradientBucket(bucket) for bucket in _bucket_parameters(group))
                self.groups.append(range(start, len(self.buckets)))
        positions = {p: index for index, p in enumerate(parameters)}
        layout = (tuple((tuple(p.shape), p.dtype, p.device.type, p.requires_grad) for p in parameters),
                  tuple(tuple(positions[p] for p in bucket.parameters) for bucket in self.buckets))
        layouts = [None] * run.size
        dist.all_gather_object(layouts, layout)
        if any(candidate != layout for candidate in layouts):
            raise ValueError("各 rank 的模型参数和梯度桶布局必须一致")
        for bucket in self.buckets:
            bucket.broadcast_parameters()
        with torch.no_grad():
            for parameter in parameters:
                if not parameter.requires_grad:
                    dist.broadcast(parameter, src=0)
        for index, bucket in enumerate(self.buckets):
            for parameter in bucket.parameters:
                self.hooks.append(parameter.register_post_accumulate_grad_hook(self._ready_hook(index)))

    def close(self):
        for handle in self.hooks:
            handle.remove()

    def _ready_hook(self, index):
        def ready(_parameter):
            if index in self.capture:
                self.remaining[index] -= 1
                # 固定提交顺序允许不同 rank 以不同次序产生局部梯度。
                while len(self.works) in self.capture and self.remaining[len(self.works)] == 0:
                    self._submit_through(len(self.works) + 1)
        return ready

    def _submit_through(self, stop, *, discard=False):
        while len(self.works) < stop:
            self.works.append(self.buckets[len(self.works)].submit(discard=discard))

    @torch.no_grad()
    def _copy_gradients(self):
        # 只在本 rank 确实缺失梯度时读取存在标记，每步至多一次回传。
        missing = [bucket for bucket in self.buckets if any(p.grad is None for p in bucket.parameters)]
        counts = torch.cat([bucket.present for bucket in missing]).tolist() if missing else []
        flags = iter(counts)
        marked = set(missing)
        for bucket in self.buckets:
            destinations, values = [], []
            for parameter, view in zip(bucket.parameters, bucket.values, strict=True):
                count = next(flags) if bucket in marked else 1
                if parameter.grad is None:
                    if count:
                        parameter.grad = torch.empty_like(parameter)
                    else:
                        continue
                destinations.append(parameter.grad)
                values.append(view)
            if destinations:
                torch._foreach_copy_(destinations, values)

    @contextmanager
    def last_backward(self, group):
        self.capture = range(len(self.buckets)) if group is None else self.groups[group]
        try:
            yield
            # 条件分支可能跳过某些叶子，在确认该组反传结束后补交。
            self._submit_through(self.capture.stop)
        finally:
            self.capture = range(0)

    @contextmanager
    def step(self):
        self.remaining = [len(bucket.parameters) for bucket in self.buckets]
        with self.run.check_local():
            try:
                yield
                self._submit_through(len(self.buckets))
            except Exception:
                # 本地计算失败后仍遵守已开始的通信序列，随后由 check_local 传播失败。
                self._submit_through(len(self.buckets), discard=True)
                for work in self.works:
                    work.wait()
                raise
            else:
                for work in self.works:
                    work.wait()
                self._copy_gradients()
            finally:
                self.works.clear()
