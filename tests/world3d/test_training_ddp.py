"""真实双进程 CPU 验证 3DWS 异步梯度归约、分片训练和 EMA 精确续训。

模块: tests/world3d/test_training_ddp.py
依赖: pytest, numpy, torch.distributed, config, data, src.training
读取配置: world3d_encoder_decoder, world3d_world_model（合成小模型）
对外接口: —
"""

from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")
from torch import distributed as dist, multiprocessing as mp

from config import load_config
from data import ArrayArchiveWriter
from data.world3d.latent_windows import LatentWindows, load_manifest
from data.world3d.point_clouds import split_episode_groups
from src.model.world3d.encoder_decoder import PointCloudAutoencoder
from src.training import checkpoints
from src.training.distributed import DistributedRun, LocalBackward
from src.training.schedule import warmup_cosine
from src.training.world3d.encoder_decoder import engine as encoder_engine
from src.training.world3d.encoder_decoder import train as train_encoder
from src.training.world3d.world_model import load_model, prepare, train as train_predictor
from src.training.world3d.world_model.engine import _evaluate, _evaluate_schedule, _stage2_validation_schedule
from src.training.world3d.world_model.rollout import in_fp32_tail
from test_world_model import _archive


def _checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _gradient_worker(rank, store):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        params = torch.nn.ParameterList(torch.nn.Parameter(torch.tensor(rank + 1.0)) for _ in range(3))
        early, late, unused = params
        run = DistributedRun(torch.device("cpu"), rank, 2, 2)
        with pytest.raises(ValueError, match="梯度桶布局必须一致"):
            LocalBackward(torch.nn.Linear(rank + 1, 1), run)
        forward = LocalBackward(params, run, parameter_groups=((early,), (late, unused)))
        assert all(p.item() == 1.0 for p in params)
        all_reduce = dist.all_reduce
        submitted = []
        blocking = []

        def observe(tensor, *args, **kwargs):
            if kwargs.get("async_op"):
                submitted.append((tensor.data_ptr(), late.grad is None))
            else:
                blocking.append(tensor.shape)
            return all_reduce(tensor, *args, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(dist, "all_reduce", observe)
            weight = (rank + 1) / 3
            with forward.gradient_step():
                (early * weight).backward()
                assert not submitted
                # 同一次反传中，第一个桶应在晚到梯度产生前提交。
                with forward.last_backward():
                    (early * (late.square() * weight)).backward()
            assert len(submitted) == 2 and submitted[0][1]
            assert blocking == [torch.Size()]
            buffers = [ptr for ptr, _ in submitted]
            assert early.grad.item() == late.grad.item() == 2.0
            assert unused.grad is None

            def tail():
                params.zero_grad(set_to_none=True)
                submitted.clear()
                blocking.clear()
                with forward.gradient_step():
                    if rank == 0:
                        (3 * late).backward()
                    assert not submitted
                assert [ptr for ptr, _ in submitted] == buffers
                assert blocking == [torch.Size()]
                assert early.grad is None and unused.grad is None and late.grad.item() == 3.0

            tail()
            params.zero_grad(set_to_none=True)
            with pytest.raises(ValueError if rank == 0 else RuntimeError, match="injected backward failure"):
                with forward.gradient_step():
                    with forward.last_backward(0):
                        early.backward()
                    if rank == 0:
                        raise ValueError("injected backward failure")
                    with forward.last_backward(1):
                        late.backward()
            tail()
        forward.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="需要 Gloo")
def test_async_gradient_buckets_overlap_and_drain(tmp_path):
    mp.spawn(_gradient_worker, args=((tmp_path / "gradient-rendezvous").as_uri(),), nprocs=2, join=True)


def _worker(rank, encoder, predictor, store):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        phases = []
        last_backward = LocalBackward.last_backward

        def capture_phase(forward, group=None):
            phases.append(group)
            return last_backward(forward, group)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(LocalBackward, "last_backward", capture_phase)
            first = train_encoder({**encoder, "max_steps": 1})
        assert phases == [0, 1]
        assert (first["grad_norms"] is not None) == (rank == 0)
        assert first["train"]["generated_voxels"] > 0
        train_encoder(encoder, resume="latest")
        train_encoder({**encoder, "output": encoder["output"] + "-baseline", "grad_norm_log_every": 0})
        previous = predictor["previous"]
        for stage in (2, 3):
            output = f"{predictor['output']}-{stage}"
            settings = {**predictor, "output": output}
            train_predictor({**settings, "max_steps": 1}, stage, init_from=previous)
            with pytest.MonkeyPatch.context() as patch:
                phases.clear()
                patch.setattr(LocalBackward, "last_backward", capture_phase)
                completed = train_predictor(settings, stage, resume="latest")
            assert phases and all(phase is None for phase in phases)
            train_predictor({**settings, "output": output + "-baseline"}, stage, init_from=previous)
            previous = completed["best_checkpoint"]
    finally:
        dist.destroy_process_group()


def _encoder_archive(root, archive):
    root.mkdir()
    validation = np.random.default_rng(0).permutation(2)[0]
    empty_first_rank_one = set(np.random.default_rng(0).permutation(5)[1:4:2])
    cal = {
        "overhead": {
            "K": [[16.0, 0.0, 7.5], [0.0, 16.0, 7.5], [0.0, 0.0, 1.0]],
            "camera_to_world_R": np.eye(3).tolist(),
            "camera_to_world_t": [0.5, 0.5, 1.5],
            "width": 16,
            "height": 16,
            "near": 0.01,
            "far": 5.0,
        }
    }
    cal["front"] = {**cal["overhead"], "camera_to_world_t": [0.6, 0.5, 1.5]}
    entities = {
        "task_table": {"id": 1, "class_id": 1, "class_name": "table", "role": "table"},
        "cloth_0": {"id": 2, "class_id": 2, "class_name": "cloth_0", "role": "object"},
    }
    for seed in range(2):
        description = {"task": {"workspace": [[0, 0, 0], [1, 1, 1]]}, "entities": entities}
        attributes = {"pipeline": "world3d", "task": "cloth", "seed": seed, "bundle_id": f"{seed:064x}"}
        with ArrayArchiveWriter(root / f"{seed}.h5", archive, description, attributes) as writer:
            for frame in range(1 if seed == validation else 5):
                points = np.array([[.1, .1, .1], [.13, .14, .15], [.52, .52, .52]], np.float32)
                if seed != validation and frame in empty_first_rank_one:
                    points = points[:0]
                colors = np.full_like(points, 20 + frame * 40, dtype=np.uint8)
                rgb = np.full((16, 16, 3), 20 + frame * 40, dtype=np.uint8)
                depth = np.full((16, 16), 1.4, dtype=np.float32)
                valid = np.ones((16, 16), dtype=bool)
                seg = np.full((16, 16), 2, dtype=np.int32)
                arrays = {
                    "point_cloud/xyz": points + frame / 100,
                    "point_cloud/color": colors,
                }
                for camera in cal:
                    arrays.update({f"{camera}/rgb": rgb, f"{camera}/depth": depth,
                                   f"{camera}/depth_valid": valid, f"{camera}/seg_class": seg})
                writer.write(frame, arrays, {}, {"calibration": cal})


def _assert_resumed(state, baseline):
    assert state["world_size"] == baseline["world_size"] == 2
    for name in ("online_model", "model", "optimizer", "scheduler", "ranks"):
        torch.testing.assert_close(state[name], baseline[name], rtol=0, atol=0)
    assert state["scheduler"]["last_epoch"] == state["progress"]["step"]


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="需要 Gloo")
def test_distributed_ema_and_exact_resume(tmp_path):
    config = load_config()
    archive = config["storage"]["numeric_export"]
    source = tmp_path / "clouds"
    _encoder_archive(source, archive)
    encoder = {**config["world3d_encoder_decoder"], "grid_size": [8, 8, 8], "latent_channels": 8,
               "gaussians_per_voxel": 2, "render_size": [16, 16], "output": str(tmp_path / "encoder"),
               "num_workers": 0, "batch_size": 1, "accumulation_steps": 2, "epochs": 2, "device": "cpu",
               "data": str(source), "ema_decay": .9, "grad_norm_log_every": 2, "cameras_per_step": 1}
    model_checkpoint = tmp_path / "encoder.pt"
    torch.save({"kind": "world3d_encoder_decoder", "version": encoder_engine.VERSION, "settings": encoder,
                "model": PointCloudAutoencoder(encoder).state_dict()}, model_checkpoint)
    episodes = tmp_path / "episodes"
    episodes.mkdir()
    validation_seed = np.random.default_rng(config["world3d_world_model"]["seed"]).permutation(3)[0]
    for seed in range(3):
        _archive(episodes / f"{seed}.h5", archive, seed, frames=24 if seed == validation_seed else 28)
    predictor = {**config["world3d_world_model"], "dim": 16, "heads": 2, "layers": 2, "film_hidden": 8,
                 "no_rope_heads": 1, "data": str(episodes), "device": "cpu", "latent_residency": "mmap",
                 "encoder_checkpoint": str(model_checkpoint), "cache": str(tmp_path / "cache"),
                 "epochs": 2, "batch_size": 1, "accumulation_steps": 1, "tbptt_steps": 2, "ema_decay": .9,
                 "output": str(tmp_path / "predictor")}
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        predictor["manifest"] = prepare(predictor)["manifest"]
        previous = train_predictor({**predictor, "output": str(tmp_path / "previous"), "max_steps": 1}, 1)
        predictor["previous"] = previous["checkpoint"]
        mp.spawn(_worker, args=(encoder, predictor, (tmp_path / "rendezvous").as_uri()), nprocs=2, join=True)

        latest = "last.pt"
        state = _checkpoint(Path(encoder["output"]) / latest)
        _assert_resumed(state, _checkpoint(Path(encoder["output"] + "-baseline") / latest))
        assert state["progress"]["step"] == 4
        assert state["progress"]["grad_norms"]["step"] == 4
        best = _checkpoint(Path(encoder["output"]) / "best.pt")
        assert best["progress"]["best_score"] == min(row["validation"]["total"] for row in state["progress"]["history"])
        assert {"online_model", "optimizer", "scheduler", "ranks"}.isdisjoint(best)
        excluded = {**encoder, "validation_fraction": 0, "ema_decay": 0, "epochs": 1,
                    "output": str(tmp_path / "encoder-no-validation")}
        empty = train_encoder(excluded)
        assert empty["validation"] is None and empty["best_checkpoint"] is None
        assert not (Path(excluded["output"]) / "best.pt").exists()
        state = _checkpoint(empty["checkpoint"])
        torch.testing.assert_close(state["model"], state["online_model"], rtol=0, atol=0)

        path, manifest = load_manifest(predictor["manifest"])
        splits = split_episode_groups(manifest["episodes"], predictor["validation_fraction"], predictor["seed"])
        device = torch.device("cpu")
        for stage in (2, 3):
            output = f"{predictor['output']}-{stage}"
            root = Path(output)
            state = _checkpoint(root / "last.pt")
            baseline = _checkpoint(Path(output + "-baseline") / "last.pt")
            _assert_resumed(state, baseline)
            history = state["progress"]["history"]
            assert history[0]["partial"] and history[0]["step"] == 1
            assert [row for row in history if not row.get("partial")] == baseline["progress"]["history"]
            assert state["progress"]["step"] == 18
            assert all(row["validation"]["per_step_counts"] == [2] * 8 for row in history)

            key = "validation_open_loop" if stage == 2 else "validation"
            best = _checkpoint(root / "best.pt")
            assert best["progress"]["best_score"] == min(row[key]["loss"] for row in history)
            assert {"online_model", "optimizer", "scheduler", "ranks"}.isdisjoint(best)
            with LatentWindows(path.parent, splits["validation"], stage, (8, 1, 1, 1), settings=predictor) as validation:
                for name, row in (("best.pt", best["metrics"]), ("last.pt", history[-1])):
                    model = load_model(root / name, device)
                    if stage == 2:
                        run = DistributedRun(device)
                        schedule = _stage2_validation_schedule(validation, predictor, run)
                        assert schedule.windows == 1 and row[key]["per_step_counts"] == [1] * 16
                        report = _evaluate_schedule(model, validation, schedule, 1, device, "fp32", predictor,
                                                    run, teacher_forcing=False)
                    else:
                        report = _evaluate(model, validation, 1, device, "fp32", stage, predictor)
                    assert report["per_step_counts"] == row[key]["per_step_counts"]
                    assert report["loss"] == pytest.approx(row[key]["loss"], rel=1e-7)
    finally:
        torch.set_num_threads(previous_threads)


def test_shared_warmup_cosine_tracks_optimizer_steps():
    parameter = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    schedule = warmup_cosine(optimizer, 8, .25)
    rates = []
    for _ in range(8):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        schedule.step()
    assert rates[:3] == [0.5, 1.0, 1.0]
    assert rates[2:] == sorted(rates[2:], reverse=True)
    assert rates[-1] > 0 and optimizer.param_groups[0]["lr"] == 0

    optimizer_abs = torch.optim.SGD([torch.nn.Parameter(torch.zeros(()))], lr=1.0)
    schedule_abs = warmup_cosine(optimizer_abs, 8, 0.9, warmup_steps=3)
    abs_rates = []
    for _ in range(8):
        abs_rates.append(optimizer_abs.param_groups[0]["lr"])
        optimizer_abs.step()
        schedule_abs.step()
    assert abs_rates[:3] == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert abs_rates[2:] == sorted(abs_rates[2:], reverse=True)
    assert optimizer_abs.param_groups[0]["lr"] == 0


@pytest.mark.parametrize(("preset", "expected_tail_rate"), [
    (None, 4.0612175e-6), ("config/world3d-train-4h.yaml", 5.6802608e-6),
])
def test_predictor_cosine_floor_in_fp32_tail(preset, expected_tail_rate):
    settings = load_config(preset)["world3d_world_model"]
    assert settings["min_lr_ratio"] == 0.05 and settings["fp32_ema_decay"] == 0.99
    rounds = 10
    epochs = settings["epochs"]
    tail_epoch = epochs - settings["fp32_epochs"][3]
    assert not in_fp32_tail(settings, 4, tail_epoch - 1)
    assert in_fp32_tail(settings, 4, tail_epoch)
    assert not in_fp32_tail(settings, 3, epochs - 1)
    peak = settings["learning_rate"] * settings["stage_learning_rate_scales"][3]
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(()))], lr=peak)
    total_steps = rounds * epochs
    scheduler = warmup_cosine(optimizer, total_steps, settings["warmup_fraction"],
                              min_lr_ratio=settings["min_lr_ratio"])
    rates = [scheduler.get_last_lr()[0]]
    for _ in range(total_steps):
        optimizer.step()
        scheduler.step()
        rates.append(scheduler.get_last_lr()[0])
    assert rates[0] == pytest.approx(peak / int(total_steps * settings["warmup_fraction"]))
    assert max(rates) == peak
    tail = rates[tail_epoch * rounds:]
    assert tail[0] == pytest.approx(expected_tail_rate)
    assert tail == sorted(tail, reverse=True)
    assert tail[-1] == pytest.approx(3.75e-6)


def test_ema_update_caps_decay_without_resetting_the_step():
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    ema = checkpoints.EMA(model, .999, step=10000)
    with torch.no_grad():
        model.weight.fill_(1.0)
    ema.update(model, max_decay=.99)
    assert ema.model.weight.item() == pytest.approx(.01)
    ema.update(model)
    assert ema.model.weight.item() == pytest.approx(.01099)
    assert ema.step == 10002
    lower_decay = checkpoints.EMA(model, .9, step=10000)
    with torch.no_grad():
        model.weight.zero_()
    lower_decay.update(model, max_decay=.99)
    assert lower_decay.model.weight.item() == pytest.approx(.9)


def test_ema_warmup_and_deterministic_step_resume():
    model = torch.nn.Linear(4, 2)
    with torch.no_grad():
        model.weight.fill_(1.0)
        model.bias.fill_(0.0)

    disabled = checkpoints.EMA(model, 0.0)
    assert disabled.model is model
    assert disabled.effective_decay() == 0.0
    disabled.update(model)

    decay = 0.999
    ema = checkpoints.EMA(model, decay)
    for step, expected in [(0, 1.0 / 10.0), (1, 2.0 / 11.0), (10, 11.0 / 20.0), (500, 501.0 / 510.0), (10000, decay)]:
        assert ema.effective_decay(step) == pytest.approx(expected)

    uninterrupted = checkpoints.EMA(model, decay)
    partial = checkpoints.EMA(model, decay)
    for step in range(6):
        with torch.no_grad():
            model.weight.add_(step + 1.0)
            model.bias.sub_(0.5 * (step + 1.0))
        uninterrupted.update(model)
        if step < 2:
            partial.update(model)
    assert uninterrupted.step == 6
    assert partial.step == 2

    resumed = checkpoints.EMA(model, decay, state=partial.model.state_dict(), step=2)
    with torch.no_grad():
        model.weight.fill_(1.0)
        model.bias.fill_(0.0)
    # 重新按完全相同的 2..5 步序列更新，验证与连续 6 步比特级等价。
    for step in range(6):
        with torch.no_grad():
            model.weight.add_(step + 1.0)
            model.bias.sub_(0.5 * (step + 1.0))
        if step >= 2:
            resumed.update(model)
    assert resumed.step == 6
    for left, right in zip(uninterrupted.model.parameters(), resumed.model.parameters(), strict=True):
        assert torch.equal(left, right)


def test_best_recovered_after_publication_interruption(tmp_path, monkeypatch):
    latest = tmp_path / "last.pt"
    best = tmp_path / "best.pt"
    epoch = tmp_path / "epoch_000002.pt"
    progress = {"step": 1, "epoch": 1, "history": []}
    state = {"model": {"weight": torch.ones(1)}, "online_model": {}, "optimizer": {}, "ranks": [], "progress": progress}
    assert checkpoints.update_best(progress, 1.0)
    checkpoints.save_training_checkpoint(tmp_path, state, archive_epoch=1, best=True)
    progress.update(step=2, epoch=2)
    assert not checkpoints.update_best(progress, 1.0)
    assert checkpoints.update_best(progress, .9)
    with monkeypatch.context() as broken:
        atomic_save = checkpoints._atomic_save

        def fail(path, payload):
            if path == epoch:
                raise OSError("weight publication interrupted")
            atomic_save(path, payload)

        broken.setattr(checkpoints, "_atomic_save", fail)
        with pytest.raises(OSError, match="interrupted"):
            checkpoints.save_training_checkpoint(tmp_path, state, archive_epoch=2, best=True)
    assert _checkpoint(best)["progress"]["best_step"] == 1
    assert not epoch.exists()
    assert checkpoints.recover_weights(tmp_path, _checkpoint(latest)) == {"best_score": .9, "best_step": 2}
    assert _checkpoint(best)["progress"]["best_step"] == _checkpoint(epoch)["progress"]["step"] == 2

    progress.update(step=3)
    assert checkpoints.update_best(progress, .8)
    checkpoints.save_best(tmp_path, state)
    published = best.read_bytes()
    assert checkpoints.recover_weights(tmp_path, _checkpoint(latest)) == {"best_score": .8, "best_step": 3}
    assert best.read_bytes() == published


def test_epoch_weights_retain_ten_and_keep_full_state_in_last(tmp_path):
    model = {"weight": torch.arange(4)}
    for epoch in range(1, 13):
        state = {"model": model, "online_model": model, "optimizer": {"buffer": torch.ones(1000)},
                 "scheduler": {}, "ranks": [], "progress": {"step": epoch, "epoch": epoch, "history": []}}
        checkpoints.save_training_checkpoint(tmp_path, state, archive_epoch=epoch, best=False)
    assert sorted(path.name for path in tmp_path.glob("*.pt")) == [
        *(f"epoch_{epoch:06d}.pt" for epoch in range(3, 13)), "last.pt"]
    snapshot = _checkpoint(tmp_path / "epoch_000012.pt")
    last = _checkpoint(tmp_path / "last.pt")
    assert {"online_model", "optimizer", "scheduler", "ranks"}.isdisjoint(snapshot)
    torch.testing.assert_close(snapshot["model"], last["model"], rtol=0, atol=0)
    assert (tmp_path / "epoch_000012.pt").stat().st_size < (tmp_path / "last.pt").stat().st_size


def test_step_weights_retain_ten_numeric_sort_and_recover(tmp_path, monkeypatch):
    model = {"weight": torch.arange(4)}
    steps = [999995 + i for i in range(12)]
    for step in steps:
        state = {"model": model, "online_model": model, "optimizer": {"buffer": torch.ones(10)},
                 "scheduler": {}, "ranks": [], "progress": {"step": step, "epoch": 1, "history": []}}
        checkpoints.save_training_checkpoint(tmp_path, state, archive_epoch=None, archive_step=step, best=False)
    assert sorted(
        (path.name for path in tmp_path.glob("step_*.pt")),
        key=lambda name: int(name.split("_", 1)[1].split(".", 1)[0]),
    ) == [f"step_{step:06d}.pt" for step in steps[-10:]]
    latest_step = steps[-1]
    assert (tmp_path / f"step_{latest_step:06d}.pt").is_file()
    snapshot = _checkpoint(tmp_path / f"step_{latest_step:06d}.pt")
    assert {"online_model", "optimizer", "scheduler", "ranks"}.isdisjoint(snapshot)

    recover_step = latest_step + 1
    target = tmp_path / f"step_{recover_step:06d}.pt"
    progress = {"step": recover_step, "epoch": 1, "history": []}
    state = {"model": model, "online_model": model, "optimizer": {}, "ranks": [], "progress": progress}
    with monkeypatch.context() as broken:
        atomic_save = checkpoints._atomic_save

        def fail(path, payload):
            if path == target:
                raise OSError("step publication interrupted")
            atomic_save(path, payload)

        broken.setattr(checkpoints, "_atomic_save", fail)
        with pytest.raises(OSError, match="step publication interrupted"):
            checkpoints.save_training_checkpoint(tmp_path, state, archive_epoch=None,
                                                 archive_step=recover_step, best=False)
    assert not target.exists()
    checkpoints.recover_weights(tmp_path, _checkpoint(tmp_path / "last.pt"))
    assert target.is_file()


@pytest.mark.parametrize(("section", "key", "value"), [
    ("world3d_encoder_decoder", "accumulation_steps", 0),
    ("world3d_encoder_decoder", "checkpoint_every_epochs", -1),
    ("world3d_encoder_decoder", "checkpoint_every_steps", -1),
    ("world3d_encoder_decoder", "total_steps", 0),
    ("world3d_world_model", "checkpoint_every_epochs", True),
    ("world3d_world_model", "checkpoint_every_steps", True),
    ("world3d_world_model", "warmup_steps", -1),
    ("world3d_encoder_decoder", "precision", "fp16"),
    ("world3d_encoder_decoder", "ema_decay", 1.0),
    ("world3d_world_model", "warmup_fraction", -.2),
    ("world3d_world_model", "stage_learning_rate_scales", [1, 1, 0, .25]),
])
def test_training_settings_validation(section, key, value):
    with pytest.raises(ValueError, match=key):
        load_config(overrides={section: {key: value}})


def _sharded_worker(rank, predictor, store, out_queue):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        result = train_predictor(predictor, 1)
        out_queue.put((rank, result["latent_io"]))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="需要 Gloo")
def test_ddp_sharded_latent_residency(tmp_path):
    config = load_config()
    archive = config["storage"]["numeric_export"]
    encoder = {**config["world3d_encoder_decoder"], "grid_size": [8, 8, 8], "latent_channels": 8, "gaussians_per_voxel": 2}
    model_checkpoint = tmp_path / "encoder.pt"
    torch.save({"kind": "world3d_encoder_decoder", "version": encoder_engine.VERSION, "settings": encoder,
                "model": PointCloudAutoencoder(encoder).state_dict()}, model_checkpoint)
    episodes = tmp_path / "episodes"
    episodes.mkdir()
    for seed in range(6):
        _archive(episodes / f"{seed}.h5", archive, seed)
    predictor = {**config["world3d_world_model"], "dim": 16, "heads": 2, "layers": 2, "film_hidden": 8,
                 "no_rope_heads": 1, "data": str(episodes), "device": "cpu", "latent_residency": "host",
                 "latent_ram_fraction": 0.99, "encoder_checkpoint": str(model_checkpoint),
                 "cache": str(tmp_path / "cache"), "epochs": 1, "batch_size": 1, "accumulation_steps": 1,
                 "tbptt_steps": 2, "ema_decay": 0, "output": str(tmp_path / "predictor")}
    predictor["manifest"] = prepare(predictor)["manifest"]
    ctx = mp.get_context("spawn")
    queue = ctx.SimpleQueue()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        mp.spawn(_sharded_worker, args=(predictor, (tmp_path / "ddp_shard").as_uri(), queue), nprocs=2, join=True)
        reports = dict(queue.get() for _ in range(2))
        assert len(reports) == 2
        for info in reports.values():
            assert info["sharded"] is True and info["residency"] == "ram"
            assert info["bytes"] < info["total_bytes"]
    finally:
        torch.set_num_threads(previous_threads)
