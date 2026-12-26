"""维护训练 EMA、按 rank 的随机状态和检查点、权重及指标的原子发布。

模块: src/training/checkpoints.py
依赖: torch, 标准库
读取配置: —（调用方传入 EMA 衰减值及可选的步级上限）
对外接口: EMA, rng_state, restore_rng, seed_torch, output_lock, update_best,
    save_best, save_training_checkpoint, recover_weights, write_metrics
"""

from contextlib import contextmanager
import copy
import json
import os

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
        return True
    return False


def _atomic_save(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _weights(state):
    fields = ("kind", "version", "model", "settings", "training_objective_version")
    if "encoder" in state:
        fields += ("encoder", "stage", "horizon", "manifest", "split", "best_metric")
    snapshot = {key: state[key] for key in fields if key in state}
    progress = state["progress"]
    snapshot["progress"] = {key: progress[key] for key in ("step", "epoch", "best_step", "best_score")
                            if key in progress}
    history = progress["history"]
    snapshot["metrics"] = history[-1] if history and history[-1]["step"] == progress["step"] else None
    return snapshot


def save_best(output, state):
    """发布参与本次最佳验证的模型和指标。"""
    _atomic_save(output / "best.pt", _weights(state))


def _archive_number(path):
    return int(path.stem.split("_", 1)[1])


def _archive_weights(output, state):
    epoch = state.get("archive_epoch")
    if epoch is not None:
        path = output / f"epoch_{epoch:06d}.pt"
        if not path.is_file():
            _atomic_save(path, _weights(state))
        for expired in sorted(output.glob("epoch_[0-9]*.pt"), key=_archive_number)[:-10]:
            expired.unlink()
    step = state.get("archive_step")
    if step is not None:
        path = output / f"step_{step:06d}.pt"
        if not path.is_file():
            _atomic_save(path, _weights(state))
        for expired in sorted(output.glob("step_[0-9]*.pt"), key=_archive_number)[:-10]:
            expired.unlink()


def save_training_checkpoint(output, state, *, archive_epoch, archive_step=None, best):
    """先发布完整续训点，供中断后补发同一步的权重。"""
    state["archive_epoch"] = archive_epoch
    if archive_step is not None:
        state["archive_step"] = archive_step
    else:
        state.pop("archive_step", None)
    _atomic_save(output / "last.pt", state)
    _archive_weights(output, state)
    if best:
        save_best(output, state)


def recover_weights(output, state):
    """补齐完整续训点对应的发布，并保留独立发布的更优权重。"""
    _archive_weights(output, state)
    progress = state["progress"]
    path = output / "best.pt"
    published = torch.load(path, weights_only=True, map_location="cpu", mmap=True)["progress"] if path.is_file() else {}
    score = progress.get("best_score")
    published_score = published.get("best_score")
    if published_score is not None and (score is None or published_score <= score):
        return {"best_score": published_score, "best_step": published["best_step"]}
    if progress.get("best_step") == progress["step"]:
        save_best(output, state)
    return {key: progress[key] for key in ("best_score", "best_step") if key in progress}


def write_metrics(output, rows):
    """原子发布按优化步排序的训练与验证日志。"""
    temporary = output / "metrics.tmp"
    temporary.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8")
    temporary.replace(output / "metrics.jsonl")
