"""重叠时间窗口训练、DDP、裁剪监控、原子检查点、确定性续训及潜变量采样。

模块: src/training/engine.py
依赖: torch, numpy, config, data, src.model, 标准库
读取配置: model, training
对外接口: train, validate_checkpoint, sample_episode, load_model
说明: 只加载本项目可信的训练检查点；不启动MuJoCo仿真或渲染。
"""

from contextlib import nullcontext
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from config import project_path
from data import ArrayArchiveReader, EpisodeDataset, collate_episodes, load_statistics
from data.learning import window_frames
from src.model import WorldModel, MODEL_VERSION


def _device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    result = torch.device(name)
    if result.type == "cuda":
        torch.cuda.set_device(result)
    return result


def _autocast(cfg, device):
    if device.type == "cuda" and cfg["training"]["precision"] == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("目标CUDA设备不支持配置要求的BF16")
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def _batch(batch, device):
    return {name: value.to(device, non_blocking=device.type == "cuda") for name, value in batch.items()}


def _rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _save(path, model, optimizer, scheduler, cfg, statistics, projection, step, epoch, next_batch, rank, world,
          clipped_steps):
    local = _rng_state()
    states = [None] * world
    if world > 1:
        dist.all_gather_object(states, local)
    else:
        states[0] = local
    if rank:
        return
    payload = {"version": MODEL_VERSION, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "scheduler": scheduler.state_dict(), "config": deepcopy(cfg),
               "statistics": statistics, "projection": projection, "step": step, "epoch": epoch,
               "next_batch": next_batch, "rng": states, "world_size": world,
               "torch_version": torch.__version__, "clipped_steps": clipped_steps}
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_model(checkpoint_path, device="auto"):
    """检查点包含标准化和投影，推理不依赖外部统计文件。"""
    selected = _device(device)
    state = torch.load(project_path(checkpoint_path), map_location="cpu", weights_only=False)
    if state["version"] != MODEL_VERSION:
        raise ValueError(f"模型结构v{MODEL_VERSION}不兼容旧结构检查点（包括v2时间编码），请重新训练；采集数据与标准化可复用")
    model = WorldModel(state["config"]).to(selected)
    model.load_state_dict(state["model"])
    model.eval()
    return model, state, selected


def _loader(dataset, cfg, rank, world, epoch, train):
    sampler = (DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True,
                                  seed=cfg["training"]["seed"]) if train else
               list(range(rank, len(dataset), world)))
    if train:
        sampler.set_epoch(epoch)
    generator = torch.Generator().manual_seed(cfg["training"]["seed"] + epoch)
    return DataLoader(dataset, batch_size=cfg["training"]["batch_size"], sampler=sampler,
                      num_workers=cfg["training"]["workers"], collate_fn=collate_episodes,
                      generator=generator, pin_memory=torch.cuda.is_available())


@torch.no_grad()
def _evaluate(model, dataset, cfg, device, rank=0, world=1):
    if not len(dataset):
        return {"episodes": 0, "windows": 0}
    totals = {}
    count = 0
    was_training = model.training
    model.eval()
    # 验证随机性不改变训练的mask/noise采样序列。
    devices = [device.index if device.index is not None else torch.cuda.current_device()] \
        if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(cfg["training"]["seed"] + rank)
        for batch in _loader(dataset, cfg, rank, world, 0, False):
            size = batch["image"].shape[0]
            with _autocast(cfg, device):
                losses = model(_batch(batch, device))
            if not torch.isfinite(losses["loss"]):
                raise FloatingPointError("验证损失出现NaN/Inf")
            for name, value in losses.items():
                totals[name] = totals.get(name, 0.0) + float(value) * size
            count += size
    if world > 1:
        # 空验证分片也参加同一次集合通信；按名字合并避免rank形状不一致。
        gathered = [None] * world
        dist.all_gather_object(gathered, (totals, count))
        totals = {name: sum(part.get(name, 0.0) for part, _ in gathered)
                  for name in set().union(*(part for part, _ in gathered))}
        count = sum(number for _, number in gathered)
    model.train(was_training)
    episodes = len({record["path"] for record in dataset.records})
    return {"episodes": episodes, "windows": count, **{name: value / count for name, value in totals.items()}}


def train(cfg, resume=None):
    """torchrun环境下自动DDP；检查点仅在优化器步边界保存。"""
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    owns_group = world > 1 and not dist.is_initialized()
    requested = cfg["training"]["device"]
    if world > 1 and (requested == "auto" or requested.startswith("cuda")) and torch.cuda.is_available():
        requested = "cuda:" + os.environ.get("LOCAL_RANK", "0")
    device = _device(requested)
    if owns_group:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        return _train(cfg, resume, device, rank, world)
    finally:
        if owns_group:
            dist.destroy_process_group()


def _train(cfg, resume, device, rank, world):
    c = cfg["training"]
    output = project_path(c["output"])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "last.pt").exists() and resume is None:
        raise FileExistsError("输出目录已有last.pt，请显式--resume或更换training.output")
    random.seed(c["seed"] + rank)
    np.random.seed(c["seed"] + rank)
    torch.manual_seed(c["seed"] + rank)
    statistics, projection = load_statistics(cfg)
    training = EpisodeDataset(cfg, statistics, projection, "train")
    validation = EpisodeDataset(cfg, statistics, projection, "validation")
    if not len(training):
        raise ValueError("训练窗口集合为空：源回合需包含至少一个标注完整的training.window_s窗口")
    model = WorldModel(cfg).to(device)
    wrapped = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None) \
        if world > 1 else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=c["learning_rate"], weight_decay=c["weight_decay"])
    batches = len(_loader(training, cfg, rank, world, 0, True))
    total = math.ceil(batches / c["accumulation_steps"]) * c["epochs"]
    warmup = int(total * c["warmup_fraction"])

    def schedule(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
        return .5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    step, first_epoch, first_batch, clipped_steps = 0, 0, 0, 0
    if resume:
        saved = torch.load(project_path(resume), map_location="cpu", weights_only=False)
        if saved["version"] != MODEL_VERSION:
            raise ValueError(f"模型结构v{MODEL_VERSION}不能续训旧结构检查点，请重新训练")
        comparable = deepcopy({name: cfg[name] for name in ("model", "training")})
        old = deepcopy({name: saved["config"][name] for name in ("model", "training")})
        # 路径可迁移，停止步数可调整；其余训练设置必须一致以保证续训语义。
        for candidate in (comparable, old):
            for name in ("data", "statistics", "output", "device", "max_steps", "workers"):
                candidate["training"].pop(name)
        if comparable != old or saved["statistics"]["identity"] != statistics["identity"]:
            raise ValueError("续训配置或数据身份不一致")
        if saved["world_size"] != world:
            raise ValueError("精确续训要求相同DDP world size")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        step, first_epoch, first_batch = saved["step"], saved["epoch"], saved["next_batch"]
        clipped_steps = saved.get("clipped_steps", 0)
        _restore_rng(saved["rng"][rank])
    if rank == 0:
        (output / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    start = time.perf_counter()
    frames_seen = 0
    optimizer.zero_grad(set_to_none=True)
    epoch, next_batch = first_epoch, first_batch
    stop = bool(c["max_steps"] and step >= c["max_steps"])
    for epoch in range(first_epoch, c["epochs"]):
        if stop:
            break
        model.train()
        loader = _loader(training, cfg, rank, world, epoch, True)
        for index, batch in enumerate(loader):
            if epoch == first_epoch and index < first_batch:
                continue
            group_start = index // c["accumulation_steps"] * c["accumulation_steps"]
            group_size = min(c["accumulation_steps"], len(loader) - group_start)
            boundary = index + 1 == len(loader) or (index + 1) % c["accumulation_steps"] == 0
            synchronize = wrapped.no_sync() if world > 1 and not boundary else nullcontext()
            with synchronize:
                with _autocast(cfg, device):
                    losses = wrapped(_batch(batch, device))
                    loss = losses["loss"] / group_size
                if not torch.isfinite(loss):
                    raise FloatingPointError("训练损失出现NaN/Inf")
                loss.backward()
            frames_seen += int(batch["block_valid"].sum()) * cfg["model"]["tubelet_size"]
            if not boundary:
                continue
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), c["clip_grad"], error_if_nonfinite=True)
            grad_clipped = bool(grad_norm > c["clip_grad"])
            clipped_steps += int(grad_clipped)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            next_batch = index + 1
            checkpoint_epoch = epoch
            if next_batch == len(loader):
                checkpoint_epoch, next_batch = epoch + 1, 0
            if rank == 0 and step % c["log_every"] == 0:
                record = {"step": step, "epoch": epoch, "elapsed_s": time.perf_counter() - start,
                          "grad_norm": float(grad_norm), "learning_rate": optimizer.param_groups[0]["lr"],
                          "grad_clipped": grad_clipped, "grad_clip_fraction": clipped_steps / step,
                          "device": str(device), **{name: float(value.detach()) for name, value in losses.items()}}
                record["processed_frames_per_s"] = frames_seen * world / record["elapsed_s"]
                if device.type == "cuda":
                    record["peak_memory_bytes"] = torch.cuda.max_memory_allocated(device)
                with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                print(json.dumps(record, allow_nan=False), flush=True)
            if step % c["validate_every"] == 0:
                report = _evaluate(model, validation, cfg, device, rank, world)
                if rank == 0:
                    print(json.dumps({"validation": report, "step": step}), flush=True)
            if step % c["checkpoint_every"] == 0:
                _save(output / f"step_{step:08d}.pt", model, optimizer, scheduler, cfg, statistics,
                      projection, step, checkpoint_epoch, next_batch, rank, world, clipped_steps)
            stop = bool(c["max_steps"] and step >= c["max_steps"])
            if stop:
                break
        first_batch = 0
        if not stop:
            checkpoint_epoch, next_batch = epoch + 1, 0
    # 即使从已达到停止步数的检查点加载，也使用其准确游标。
    final_epoch = checkpoint_epoch if "checkpoint_epoch" in locals() else first_epoch
    _save(output / "last.pt", model, optimizer, scheduler, cfg, statistics, projection,
          step, final_epoch, next_batch, rank, world, clipped_steps)
    return {"step": step, "checkpoint": str(output / "last.pt"), "device": str(device),
            "world_size": world, "elapsed_s": time.perf_counter() - start,
            "training_windows": len(training), "validation_windows": len(validation)}


def validate_checkpoint(checkpoint_path, device="auto", data=None):
    model, state, selected = load_model(checkpoint_path, device)
    cfg = deepcopy(state["config"])
    if data is not None:
        cfg["training"]["data"] = str(data)
    dataset = EpisodeDataset(cfg, state["statistics"], state["projection"], "validation")
    return _evaluate(model, dataset, cfg, selected)


def sample_episode(checkpoint_path, episode, block, actions, output, device="auto", seed=None, samples=None):
    """只编码截至指定块的最近窗口，9个动作必须由调用方显式提供。"""
    model, state, selected = load_model(checkpoint_path, device)
    cfg = state["config"]
    seed = cfg["training"]["seed"] if seed is None else seed
    samples = cfg["training"]["sample_count"] if samples is None else samples
    if samples <= 0:
        raise ValueError("采样数量必须为正数")
    # 只读指定源文件；不展开训练清单，采样不依赖原训练目录仍然存在。
    dataset = EpisodeDataset(cfg, state["statistics"], state["projection"], None)
    if block < 0:
        raise IndexError("采样块超出episode范围")
    frames = (block + 1) * cfg["model"]["tubelet_size"]
    start = 0
    if "window_s" in cfg["training"]:
        with ArrayArchiveReader(project_path(episode)) as reader:
            frame_hz = json.loads(reader.file.attrs["config"])["simulation"]["frame_hz"]
        length, _ = window_frames(cfg, frame_hz)
        start = max(0, frames - length)
    raw = dataset.read(project_path(episode), start, frames)
    batch = _batch(collate_episodes([{name: torch.from_numpy(value) for name, value in raw.items()}]), selected)
    ids = torch.tensor([[cfg["model"]["action_vocabulary"].index(a) for a in actions]], device=selected)
    if ids.shape[1] != 9:
        raise ValueError("采样需要前一块/当前块/预测块共9个动作")
    with torch.no_grad():
        encoded = model.encode(batch)
        generator = torch.Generator(device=selected).manual_seed(seed)
        features = encoded["features"][:, -1].expand(samples, -1, -1)
        visible = encoded["visible"][:, -1].expand(samples, -1)
        result = model.sample_next(features, visible, ids.expand(samples, -1), generator=generator)
    path = project_path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, features=result[:, :-1].cpu().numpy(), cls=result[:, -1].cpu().numpy(),
                        metadata=json.dumps({"episode": str(episode), "block": block,
                                             "actions": actions, "seed": seed}))
    return {"output": str(path), "samples": samples, "features_shape": list(result[:, :-1].shape)}
