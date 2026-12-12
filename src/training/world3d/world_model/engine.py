"""准备冻结 Encoder 缓存并训练、验证和恢复 3DWS 预测器。

模块: src/training/world3d/world_model/engine.py
依赖: numpy, torch, config, data.world3d, src.model.world3d, src.training.world3d.encoder_decoder
读取配置: world3d_world_model
对外接口: prepare, train, load_model
"""

from contextlib import contextmanager, ExitStack
from functools import partial
import hashlib
import json
from math import ceil
import os

import numpy as np
import torch

from config import project_path
from config.checks.world3d_world_model import HISTORY_FRAMES, STAGE_COUNT, TEACHER_FORCING_STAGES, rollout_steps
from data.world3d.latent_windows import LatentWindows, cache_episode, load_manifest, publish_manifest
from data.world3d.point_clouds import cloud_episodes, split_episode_groups
from src.model.world3d.world_model import WorldModel
from src.training.world3d.encoder_decoder import load_model as load_encoder, select_device

from .rollout import calibrate_batch, epoch_precision, noisy_history, rollout


VERSION = 10
KIND = "world3d_world_model"
MODEL_SETTINGS = ("layers", "rope_base")


@torch.no_grad()
def prepare(settings):
    """逐回合编码原始点云，返回可在四个阶段共享的 manifest。"""
    if not settings["encoder_checkpoint"].strip():
        raise ValueError("离线编码需要 --encoder-checkpoint")
    horizons = rollout_steps(settings)
    checkpoint = project_path(settings["encoder_checkpoint"])
    sources = cloud_episodes(settings["data"])
    device = select_device(settings["device"])
    before = checkpoint.stat()
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    encoder = load_encoder(checkpoint, device).requires_grad_(False)
    after = checkpoint.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"编码器加载期间检查点发生变化: {checkpoint}")
    identity = {"sha256": digest, "grid_size": list(encoder.sizes[-1]),
                "latent_channels": encoder.settings["latent_channels"],
                "device": str(device), "torch": str(torch.__version__)}

    def encode(clouds):
        xyz, rgb, bounds = zip(*((torch.from_numpy(value).to(device) for value in cloud)
                                 for cloud in clouds), strict=True)
        return encoder.encode(xyz, rgb, bounds).float().cpu().numpy()

    root = project_path(settings["cache"])
    entries, skipped = [], []
    window_counts = np.zeros(STAGE_COUNT, dtype=np.int64)
    hits = 0
    for source in sources:
        entry, lengths, reused = cache_episode(root, source, identity, settings["encoding_batch_size"], encode)
        if entry is None:
            skipped.append(source["path"])
        else:
            entries.append(entry)
            window_counts += [np.count_nonzero(lengths >= horizon) for horizon in horizons]
            hits += reused
    if not entries:
        raise ValueError("未找到连续对齐的点云与有效双臂命令窗口。"
                         "一步训练需要连续 9 帧彩色点云和第 7、8 帧的有效双臂命令。")
    manifest = publish_manifest(root, identity, entries)
    return {"manifest": str(manifest), "episodes": len(entries), "reused": hits, "skipped": skipped,
            "windows_by_stage": window_counts.tolist()}


def _load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("kind") != KIND:
        raise ValueError(f"不支持的 3DWS 预测器检查点: {path}")
    if state.get("version") != VERSION:
        raise ValueError(f"3DWS 预测器检查点版本 {state.get('version')} 不兼容，"
                         f"当前版本为 v{VERSION}，请使用匹配的 latent 缓存从第 1 阶段训练: {path}")
    return state


def _model(settings, encoder):
    return WorldModel(settings, encoder["latent_channels"], encoder["grid_size"])


def load_model(path, device="auto"):
    """恢复预测器及其对应 Encoder 的 SHA256 摘要。"""
    state = _load(project_path(path))
    model = _model(state["settings"], state["encoder"])
    model.load_state_dict(state["model"])
    model.encoder_sha256 = state["encoder"]["sha256"]
    return model.to(select_device(device)).eval()


def _batch(dataset, indices, device):
    values = zip(*(dataset[int(index)] for index in indices), strict=True)
    return tuple(torch.from_numpy(np.stack(value)).to(device) for value in values)


def _report(totals, count):
    predicted, baseline = (np.asarray(values) / count for values in totals)
    return {"loss": float(predicted.mean()), "per_step": predicted.tolist(),
            "copy_last": float(baseline.mean()), "copy_last_per_step": baseline.tolist()}


def _evaluate(model, validation, batch_size, device, precision, stage):
    if not len(validation):
        return None
    model.eval()
    totals = 0
    for start in range(0, len(validation), batch_size):
        frames, actions = _batch(validation, range(start, min(start + batch_size, len(validation))), device)
        totals = totals + rollout(model, frames[:, :HISTORY_FRAMES], frames[:, HISTORY_FRAMES:],
                                  actions, precision, teacher_forcing=stage <= TEACHER_FORCING_STAGES)
    if not torch.isfinite(totals).all():
        raise FloatingPointError("3DWS 验证损失出现非有限值")
    return _report(totals.cpu().tolist(), len(validation))


def _save(output, model, optimizer, contract, progress, device):
    state = {**contract, "kind": KIND, "version": VERSION, "model": model.state_dict(),
             "optimizer": optimizer.state_dict(), "progress": progress, "cpu_rng": torch.get_rng_state(),
             "device_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
    temporary = output / "last.tmp"
    torch.save(state, temporary)
    temporary.replace(output / "last.pt")


def _write_metrics(output, progress):
    rows = list(progress["history"])
    if progress["cursor"]:
        rows.append({"epoch": progress["epoch"] + 1, "step": progress["step"], "partial": True,
                     **progress["run"], "train": _report(progress["totals"], progress["cursor"]),
                     "validation": progress["partial_validation"]})
    text = "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
    temporary = output / "metrics.tmp"
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(output / "metrics.jsonl")


@contextmanager
def _lock_output(output):
    # 文件锁随句柄关闭而释放，进程意外退出后仍可直接续训。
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


def _resume_contract(settings, stage, horizon, path, manifest, splits, device):
    # 精度和噪声复用原阶段的轮数及有效批量。
    runtime = ("seed", "epochs", "batch_size", "accumulation_steps", "learning_rate", "weight_decay",
               "clip_grad", "precision", "fp32_epochs", "adaptive_batch", "memory_fraction",
               "noise_max", "noise_ramp_fraction")
    return {"settings": {key: settings[key] for key in (*MODEL_SETTINGS, *runtime)}, "stage": stage, "horizon": horizon,
            "encoder": manifest["encoder"], "manifest": path.stem, "device": str(device),
            "split": {name: [entry["shard"] for entry in episodes] for name, episodes in splits.items()}}


def _restore(checkpoint, resume, contract, model, optimizer, device):
    epoch_totals = np.zeros((2, contract["horizon"])).tolist()
    progress = {"epoch": 0, "cursor": 0, "step": 0, "totals": epoch_totals, "history": [],
                "run": {}, "partial_validation": None, "fp32_batch_size": None}
    if checkpoint is None:
        return progress
    state = _load(checkpoint)
    if resume is not None:
        if any(state.get(key) != value for key, value in contract.items()):
            raise ValueError("续训要求同一阶段、步数、设备、模型、训练日程、缓存及划分")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        if state["device_rng"] is not None:
            torch.cuda.set_rng_state(state["device_rng"], device)
        return state["progress"]
    if (state["stage"] != contract["stage"] - 1
            or any(state["settings"][key] != contract["settings"][key] for key in MODEL_SETTINGS)
            or any(state[key] != contract[key] for key in ("encoder", "manifest", "split"))):
        raise ValueError("阶段迁移要求上一阶段的同架构检查点及相同缓存和划分")
    model.load_state_dict(state["model"])
    return progress


def _train_epoch(model, optimizer, training, settings, stage, progress, device, effective):
    epoch = progress["epoch"]
    precision = epoch_precision(settings, stage, epoch, device)
    microbatch = settings["batch_size"]
    teacher_forcing = stage <= TEACHER_FORCING_STAGES
    planned_steps = ceil(len(training) / effective) * settings["epochs"]
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("目标 CUDA 设备不支持 BF16，请配置 precision: fp32")
    if precision == "fp32" and device.type == "cuda" and settings["adaptive_batch"]:
        if progress["fp32_batch_size"] is None:
            augment = partial(noisy_history, step=1, total=planned_steps, settings=settings) if stage == 2 else None
            progress["fp32_batch_size"] = calibrate_batch(model, optimizer, training[0], settings,
                                                           stage, device, len(training), augment)
        microbatch = progress["fp32_batch_size"]
    progress["run"] = {"stage": stage, "horizon": training.horizon, "precision": precision, "batch_size": microbatch,
                       "accumulation_steps": effective // microbatch, "effective_batch_size": effective}
    model.train()
    order = np.random.default_rng(settings["seed"] + epoch).permutation(len(training))
    for start in range(progress["cursor"], len(training), effective):
        group = order[start:start + effective]
        optimizer.zero_grad(set_to_none=True)
        totals = 0
        augment = (partial(noisy_history, step=progress["step"], total=planned_steps, settings=settings)
                   if stage == 2 else None)
        for offset in range(0, len(group), microbatch):
            frames, actions = _batch(training, group[offset:offset + microbatch], device)
            totals = totals + rollout(model, frames[:, :HISTORY_FRAMES], frames[:, HISTORY_FRAMES:], actions,
                                      precision, len(group), teacher_forcing=teacher_forcing, augment=augment)
        if not torch.isfinite(totals).all():
            raise FloatingPointError("3DWS 训练损失出现非有限值")
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings["clip_grad"], error_if_nonfinite=True)
        optimizer.step()
        progress["totals"] = (np.asarray(progress["totals"]) + totals.cpu().numpy()).tolist()
        progress["cursor"] += len(group)
        progress["step"] += 1
        yield precision, microbatch


def train(settings, stage, resume=None, init_from=None):
    """每次训练一个阶段，跨阶段只继承模型，同阶段恢复优化器及游标。"""
    if (type(stage) is not int or not 1 <= stage <= STAGE_COUNT
            or (resume and init_from) or (stage == 1 and init_from)
            or (stage > 1 and not (resume or init_from))):
        raise ValueError("需要阶段 1–4。阶段 2–4 使用 --init-from 或 --resume")
    if not settings["manifest"].strip():
        raise ValueError("训练需要 --manifest")
    path, manifest = load_manifest(settings["manifest"])
    splits = split_episode_groups(manifest["episodes"], settings["validation_fraction"], settings["seed"])
    output = project_path(settings["output"])
    device = select_device(settings["device"])
    if device.type == "cuda":
        torch.cuda.set_device(device)
        device = torch.device("cuda", torch.cuda.current_device())
    horizon = rollout_steps(settings)[stage - 1]
    contract = _resume_contract(settings, stage, horizon, path, manifest, splits, device)
    encoder = manifest["encoder"]
    shape = (encoder["latent_channels"], *encoder["grid_size"])
    torch.random.default_generator.manual_seed(settings["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed(settings["seed"])
    model = _model(settings, encoder).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    checkpoint = output / "last.pt" if resume == "latest" else None
    if checkpoint is None and (resume or init_from):
        checkpoint = project_path(resume or init_from)
    same_output = bool(resume and checkpoint == output / "last.pt")
    effective = settings["batch_size"] * settings["accumulation_steps"]
    limit = settings["max_steps"]
    with (LatentWindows(path.parent, splits["train"], stage, shape, settings=settings) as training,
          LatentWindows(path.parent, splits["validation"], stage, shape, settings=settings) as validation,
          ExitStack() as run):
        if not len(training):
            raise ValueError(f"阶段 {stage} 的训练划分没有完整的 {horizon} 步窗口")
        if same_output:
            run.enter_context(_lock_output(output))
        progress = _restore(checkpoint, resume, contract, model, optimizer, device)
        if not same_output:
            output.mkdir(parents=True, exist_ok=False)
            run.enter_context(_lock_output(output))
        while progress["epoch"] < settings["epochs"] and (not limit or progress["step"] < limit):
            for precision, microbatch in _train_epoch(model, optimizer, training, settings, stage,
                                                      progress, device, effective):
                finished = progress["cursor"] == len(training)
                stopped = bool(limit and progress["step"] >= limit)
                if finished:
                    report = _evaluate(model, validation, microbatch, device, precision, stage)
                    progress["epoch"] += 1
                    progress["history"].append({"epoch": progress["epoch"], "step": progress["step"],
                                                **progress["run"], "validation": report,
                                                "train": _report(progress["totals"], len(training))})
                    progress.update(cursor=0, totals=np.zeros((2, training.horizon)).tolist(),
                                    partial_validation=None)
                elif stopped:
                    progress["partial_validation"] = _evaluate(model, validation, microbatch, device, precision, stage)
                else:
                    progress["partial_validation"] = None
                if finished or stopped or progress["step"] % settings["checkpoint_every"] == 0:
                    _save(output, model, optimizer, contract, progress, device)
                    _write_metrics(output, progress)
                if finished or stopped:
                    break
        if not (output / "last.pt").is_file():
            _save(output, model, optimizer, contract, progress, device)
        _write_metrics(output, progress)
    row = progress["history"][-1] if progress["history"] and not progress["cursor"] else {}
    return {"checkpoint": str(output / "last.pt"), "stage": stage, "horizon": horizon, "step": progress["step"],
            "epoch": progress["epoch"], "device": str(device), "train_windows": len(training),
            "validation_windows": len(validation), "train": (_report(progress["totals"], progress["cursor"])
                                                             if progress["cursor"] else row.get("train")),
            "validation": progress["partial_validation"] if progress["cursor"] else row.get("validation")}
