"""检查 3DWS 预测器、动作缓存及四阶段训练。

模块: tests/world3d/test_world_model.py
依赖: pytest, numpy, torch, config, data, src.model, src.training
读取配置: world3d_world_model, world3d_encoder_decoder, storage.numeric_export
对外接口: —
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from config import load_config
from data import ArrayArchiveWriter
from data.world3d.latent_windows import LatentWindows, action_conditions, load_manifest
from src.model.world3d.encoder_decoder import PointCloudAutoencoder
from src.model.world3d.world_model import WorldModel
from src.training.precision import select_batch
from src.training.world3d.world_model import load_model, prepare, train
from src.training.world3d.world_model.engine import _lock_output
from src.training.world3d.world_model.rollout import epoch_precision, noisy_history, rollout


@pytest.fixture(autouse=True)
def cpu_threads():
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def test_initial_fusion_shared_action_film_and_decoder_contract():
    config = load_config()
    encoder = PointCloudAutoencoder({**config["world3d_encoder_decoder"], "grid_size": [16, 16, 16]})
    model = WorldModel(config["world3d_world_model"], 32, encoder.sizes[-1])
    assert len(model.blocks) == 12
    assert [i + 1 for i, block in enumerate(model.blocks) if block.film is not None] == [1, 3, 5, 7, 9, 11]
    features = torch.randn(1, 9, 8, 256)
    for block in model.blocks:
        torch.testing.assert_close(block.gate(features).sigmoid(), torch.full_like(features, 0.5), rtol=0, atol=0)
        torch.testing.assert_close(block.modulate(features, torch.randn(1, 52)), features, rtol=0, atol=0)
        assert block.spatial.qkv.weight is not block.temporal.qkv.weight
    history = torch.nn.functional.normalize(torch.randn(1, 8, 32, 2, 2, 2), dim=2)
    actions = torch.zeros(1, 2, 7)
    actions[..., 1, -1] = 1
    block_inputs = []
    with torch.no_grad(), model.blocks[0].register_forward_pre_hook(
        lambda _module, inputs: block_inputs.append(inputs)
    ):
        model._features(history, actions)
    tokens, condition, *_ = block_inputs[0]
    assert model.query.unique(dim=0).shape == (8, 256)
    torch.testing.assert_close(tokens[:, -1], model.query.unsqueeze(0), rtol=0, atol=0)
    gripper_one_hot = condition.unflatten(-1, (2, 26))[..., -2:]
    torch.testing.assert_close(gripper_one_hot, torch.tensor([[[1., 0.], [0., 1.]]]))
    result = model(history, actions)
    torch.testing.assert_close(result.norm(dim=1), torch.ones_like(result[:, 0]))
    result[:, 0].mean().backward()
    assert all(block.gate.weight.grad.abs().sum() > 0 for block in model.blocks)
    assert all(block.film[-1].weight.grad.abs().sum() > 0 for block in model.blocks if block.film is not None)
    assert (model.query.grad.abs().sum(dim=-1) > 0).all()
    with torch.no_grad():
        assert encoder.decode(result.detach()).occupancy[-1].shape == (1, 16, 16, 16)
        block = model.blocks[0]
        block.film[-1].weight.normal_(std=0.01)
        modulation = block.film(condition)
        assert modulation.shape == (1, 512)
        scale, shift = modulation[0].chunk(2)
        torch.testing.assert_close(block.modulate(features, condition), (1 + scale) * features + shift)
        reference = model._features(history, actions)
        alternate = actions.clone()
        alternate[..., 0] = 0.25
        changed = model._features(history, alternate)
        assert (reference != changed).flatten(2).any(dim=-1).all()


def test_cpu_bf16_autocast_returns_unit_fp32_latents():
    settings = {**load_config()["world3d_world_model"], "layers": 1}
    model = WorldModel(settings, 8, (1, 2, 2))
    history = torch.randn(1, 8, 8, 1, 2, 2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = model(history, torch.zeros(1, 2, 7))
    assert output.dtype == torch.float32
    torch.testing.assert_close(output.norm(dim=1), torch.ones_like(output[:, 0]))
    output[:, 0].mean().backward()
    assert model.blocks[0].film[-1].weight.grad.isfinite().all()


@pytest.mark.parametrize("version", [1, 2, 3, 4, 5])
def test_load_rejects_prior_predictor_checkpoint(tmp_path, version):
    checkpoint = tmp_path / f"world-model-v{version}.pt"
    torch.save({"kind": "world3d_world_model", "version": version}, checkpoint)
    with pytest.raises(ValueError, match="当前版本为 v6"):
        load_model(checkpoint, "cpu")


def test_rejects_prior_action_layout(tmp_path):
    settings = {**load_config()["world3d_world_model"], "layers": 1}
    model = WorldModel(settings, 8, (1, 1, 1))
    with pytest.raises(ValueError, match=r"\[B,2,7\]"):
        model(torch.zeros(1, 8, 8, 1, 1, 1), torch.zeros(1, 9, 2, 7))

    manifest = tmp_path / "manifest-v2.json"
    manifest.write_text('{"version": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="需要 v3"):
        load_manifest(manifest)


def _command(frame):
    command = np.array([[.2, .3, .4, 1, 0, 0, 0, 1, 0, 0],
                        [.7, .6, .5, 1, 0, 0, 0, 1, 0, 1]], np.float32)
    command[:, 0] += frame * (frame + 1) / 100000
    return command


def test_action_condition_uses_world_relative_rotation():
    bounds = [[0, 0, 0], [2, 1, 1]]
    previous = _command(0)
    current = previous.copy()
    current[:, 0] += .2
    current[0, 3:9] = 0, 1, 0, -1, 0, 0
    conditions = action_conditions(previous, current, bounds)
    np.testing.assert_allclose(conditions, [[.1, 0, 0, 0, 0, .5, 0], [.1, 0, 0, 0, 0, 0, 1]], atol=1e-6)


def test_noise_ramp_and_random_window_scales(monkeypatch):
    settings = load_config()["world3d_world_model"]
    history = torch.zeros(2, 8, 2, 1, 1, 1)
    history[:, :, 0] = 1
    direction = 1 - history
    monkeypatch.setattr(torch, "randn_like", lambda _value: direction)
    monkeypatch.setattr(torch, "rand", lambda _size, device: torch.tensor([0., .8], device=device)
                        .reshape(2, 1, 1, 1, 1, 1))
    assert noisy_history(history, 0, 12, settings) is history
    for step, expected in [(1, [.125, .125]), (2, [.25, .25]), (3, [0, .2])]:
        changed = noisy_history(history, step, 12, settings)
        ratio = (changed[:, 0, 1] / changed[:, 0, 0]).flatten() * 2 ** 0.5
        torch.testing.assert_close(ratio, torch.tensor(expected, dtype=ratio.dtype))
        torch.testing.assert_close(changed.norm(dim=2), torch.ones_like(changed[:, :, 0]))


@pytest.mark.parametrize("horizon", [8, 16])
def test_rollout_supervises_every_step_and_detaches_every_pair(horizon):
    class Predictor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(.1))
            self.history_grad = []

        def forward(self, history, actions):
            previous = history[:, -1]
            self.history_grad.append(previous.requires_grad)
            updated = previous + self.weight * actions[:, 0, 0].view(-1, 1, 1, 1, 1)
            return updated

    model = Predictor()
    history = torch.zeros(1, 8, 1, 1, 1, 1)
    targets = torch.ones(1, horizon, 1, 1, 1, 1)
    actions = torch.zeros(1, horizon, 2, 7)
    actions[0, :, 0, 0] = torch.arange(1, horizon + 1)
    with pytest.raises(ValueError, match="动作序列的批大小和步数"):
        rollout(model, history, targets, torch.zeros(1, 8 + horizon, 2, 7), "fp32", 1)
    result = rollout(model, history, targets, actions, "fp32", 1)
    assert model.history_grad == [False, True] * (horizon // 2)
    coefficient = torch.arange(1, horizon + 1, dtype=torch.float32)
    torch.testing.assert_close(result[0], 1 - .1 * coefficient.cumsum(0))
    torch.testing.assert_close(result[1], torch.ones(horizon))
    torch.testing.assert_close(model.weight.grad, -(coefficient.sum() + coefficient[::2].sum()) / horizon)


def test_precision_tail_and_batch_choice():
    settings = load_config()["world3d_world_model"]
    cuda, cpu = SimpleNamespace(type="cuda"), SimpleNamespace(type="cpu")
    assert [epoch_precision(settings, 4, epoch, cuda) for epoch in (95, 96, 99)] == ["bf16", "fp32", "fp32"]
    assert epoch_precision(settings, 3, 99, cuda) == "bf16"
    assert epoch_precision(settings, 3, 0, cpu) == "fp32"
    assert select_batch(8, 8, lambda size: size <= 3) == 2
    with pytest.raises(RuntimeError, match="batch_size=1"):
        select_batch(8, 8, lambda _size: False)


def test_output_lock_is_released(tmp_path):
    with _lock_output(tmp_path):
        with pytest.raises(RuntimeError, match="另一个训练进程"):
            with _lock_output(tmp_path):
                pytest.fail("已有运行占用同一输出目录")
    with _lock_output(tmp_path):
        assert (tmp_path / ".train.lock").exists()


def _archive(path, settings, seed, sparse=False):
    description = {"task": {"workspace": [[0, 0, 0], [1, 1, 1]]}}
    attributes = {"pipeline": "world3d", "task": "cloth", "seed": seed, "bundle_id": f"{seed:064x}"}
    xyz = np.array([[.1, .1, .1], [.13, .14, .15], [.52, .52, .52]], np.float32)
    with ArrayArchiveWriter(path, settings, description, attributes) as writer:
        for frame in range(28):
            terminal = frame == 27
            action_valid = 6 <= frame < 27
            arrays = {"robot/cartesian_action": _command(frame)} if action_valid else {}
            if not sparse or frame % 2 == 0:
                arrays.update({"point_cloud/xyz": xyz + frame / 1000,
                               "point_cloud/color": np.full_like(xyz, 40 + frame * 3, dtype=np.uint8)})
            writer.write(frame, arrays, {}, {"time": frame / 10, "terminal": terminal,
                                             "event": {"action_valid": action_valid}})


def test_prepare_cache_and_train_four_stages(tmp_path):
    config = load_config()
    data = tmp_path / "data"
    data.mkdir()
    for seed in range(3):
        _archive(data / f"{seed}.h5", config["storage"]["numeric_export"], seed, sparse=seed == 2)
    autoencoder = {**config["world3d_encoder_decoder"], "grid_size": [8, 8, 8], "latent_channels": 8}
    checkpoint = tmp_path / "encoder.pt"
    encoder = PointCloudAutoencoder(autoencoder)
    torch.save({"kind": "world3d_encoder_decoder", "version": 6, "settings": autoencoder,
                "model": encoder.state_dict()}, checkpoint)
    settings = {**config["world3d_world_model"], "device": "cpu", "layers": 1, "epochs": 1,
                "batch_size": 2, "accumulation_steps": 1, "data": str(data),
                "encoder_checkpoint": str(checkpoint), "cache": str(tmp_path / "cache")}
    prepared = prepare(settings)
    assert prepared["episodes"] == 2 and prepared["reused"] == 0 and len(prepared["skipped"]) == 1
    assert prepared["windows_by_stage"] == [40, 40, 26, 10]
    reused = prepare(settings)
    assert reused["reused"] == 2 and reused["manifest"] == prepared["manifest"]
    path, manifest = load_manifest(prepared["manifest"])
    with LatentWindows(path.parent, manifest["episodes"][:1], 4, (8, 1, 1, 1)) as windows:
        bounds = [[0, 0, 0], [1, 1, 1]]
        np.testing.assert_allclose(windows[0][1][0], action_conditions(_command(6), _command(7), bounds))
        frames, conditions = windows[len(windows) - 1]
        assert frames.shape == (24, 8, 1, 1, 1) and conditions.shape == (16, 2, 7)
        np.testing.assert_allclose(conditions[0], action_conditions(_command(10), _command(11), bounds))
        np.testing.assert_allclose(conditions[-1], action_conditions(_command(25), _command(26), bounds))
    settings.update(manifest=prepared["manifest"], output=str(tmp_path / "stage1"), max_steps=1)
    first = train(settings, 1)
    assert first["validation_windows"] == 20
    second = {**settings, "output": str(tmp_path / "stage2"), "max_steps": 2}
    train(second, 2, init_from=first["checkpoint"])
    continued = train({**second, "max_steps": 4}, 2, resume="latest")
    baseline = train({**second, "output": str(tmp_path / "baseline"), "max_steps": 4},
                     2, init_from=first["checkpoint"])
    a, b = (torch.load(run["checkpoint"], weights_only=True) for run in (continued, baseline))
    assert a["progress"] == b["progress"]
    assert all(torch.equal(a["model"][key], b["model"][key]) for key in a["model"])
    assert {int(value["step"]) for value in a["optimizer"]["state"].values()} == {4}
    third = train({**settings, "output": str(tmp_path / "stage3")}, 3, init_from=continued["checkpoint"])
    fourth = train({**settings, "output": str(tmp_path / "stage4")}, 4, init_from=third["checkpoint"])
    assert len(third["validation"]["per_step"]) == 8 and len(fourth["validation"]["per_step"]) == 16
    assert load_model(fourth["checkpoint"], "cpu").encoder_sha256 == manifest["encoder"]["sha256"]
    assert Path(fourth["checkpoint"]).with_name("metrics.jsonl").is_file()

    checkpoint = tmp_path / "different-encoder.pt"
    with torch.no_grad():
        encoder.latent.bias.add_(.1)
    torch.save({"kind": "world3d_encoder_decoder", "version": 6, "settings": autoencoder,
                "model": encoder.state_dict()}, checkpoint)
    different = prepare({**settings, "encoder_checkpoint": str(checkpoint)})
    assert different["manifest"] != prepared["manifest"] and different["reused"] == 0
