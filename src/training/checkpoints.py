"""维护训练 EMA、按 rank 的随机状态和原子最优检查点。

模块: src/training/checkpoints.py
依赖: torch, 标准库
读取配置: —（调用方传入 EMA 衰减值及可选的步级上限）
对外接口: EMA, rng_state, restore_rng, seed_torch, output_lock, update_best, save_checkpoint, recover_best
"""

from contextlib import contextmanager
import copy
import os
from shutil import copyfile

import torch


class EMA:
    """维持独立的 FP32 评估模型，按标准预热曲线更新，供验证和检查点共用。"""

    def __init__(self, model, decay, state=None, step=0):
        self.decay = float(decay)
        self.step = int(step)
        self.average = None
        self.model = model
        if self.decay:
            self.model = copy.deepcopy(model).requires_grad_(False).eval()
            if state is not None:
                self.model.load_state_dict(state)

    def effective_decay(self, step=None):
        """返回给定更新步（0 起始）的预热衰减率：min(decay, (1 + step) / (10 + step))。"""
        if not self.decay:
            return 0.0
        current = self.step if step is None else step
        return min(self.decay, (1.0 + current) / (10.0 + current))

    @torch.no_grad()
    def update(self, model, *, max_decay=1.0):
        """用当前在线权重更新 EMA，可为本步进一步限制衰减率。"""
        if not self.decay:
            return
        decay = min(self.effective_decay(), max_decay)
        self.step += 1
        averaged = [param for param in self.model.parameters() if param.is_floating_point()]
        current = [param.detach() for param in model.parameters() if param.is_floating_point()]
        if averaged:
            torch._foreach_lerp_(averaged, current, 1.0 - decay)


def seed_torch(seed, device):
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)


def rng_state(device):
    return {"cpu_rng": torch.get_rng_state(),
            "device_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(state, device):
    torch.set_rng_state(state["cpu_rng"])
    if state["device_rng"] is not None:
        torch.cuda.set_rng_state(state["device_rng"], device)


@contextmanager
def output_lock(output):
    """保持输出目录锁，进程退出后由操作系统释放。"""
    with (output / ".train.lock").open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"输出目录正在被另一个训练进程使用: {output}") from exc
        yield


def update_best(progress, score):
    """登记验证阶段严格更低的验证损失。"""
    previous = progress.get("best_score")
    if score is not None and (previous is None or score < previous):
        progress.update(best_score=score, best_step=progress["step"])


def _publish_best(path):
    best = path.with_name("best.pt")
    temporary = best.with_suffix(".tmp")
    copyfile(path, temporary)
    temporary.replace(best)


def save_checkpoint(path, payload):
    """先原子发布最新点，再发布完全相同的最优点。"""
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    progress = payload["progress"]
    if progress.get("best_step") == progress["step"]:
        _publish_best(path)


def recover_best(path, progress):
    """最近一次保存中断时，从对应的最新点修复最优点。"""
    if progress.get("best_step") == progress["step"]:
        _publish_best(path)
