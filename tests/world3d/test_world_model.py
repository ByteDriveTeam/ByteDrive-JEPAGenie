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
from data import ArrayArchiveReader, ArrayArchiveWriter
from data.world3d.latent_windows import LatentWindows, _timeline, _window_lengths, action_conditions, load_manifest
from src.model.world3d.encoder_decoder import PointCloudAutoencoder
from src.model.world3d.world_model import WorldModel
from src.model.world3d.world_model.model import DIM, _memory_scan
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
    model = WorldModel(config["world3d_world_model"], 64, encoder.sizes[-1])
    assert len(model.blocks) == 12
    assert [i + 1 for i, block in enumerate(model.blocks) if block.film is not None] == [1, 3, 5, 7, 9, 11]
    assert [i + 1 for i, block in enumerate(model.blocks) if block.memory is not None] == [2, 4, 6, 8, 10, 12]
    added = sum(p.numel() for block in model.blocks if block.memory is not None for p in block.memory.parameters())
    assert added == 4_752_384
    features = torch.randn(1, 9, 8, 256)
    history = torch.randn(1, 8, 64, 2, 2, 2)
    history = history / history.square().mean(dim=2, keepdim=True).sqrt()
    actions = torch.zeros(1, 2, 7)
    actions[0, 0, 0] = .031
    actions[0, 1, 4] = -.031
    actions[..., 1, -1] = 1
    block_inputs = []
    with torch.no_grad(), model.blocks[0].register_forward_pre_hook(
        lambda _module, inputs: block_inputs.append(inputs)
    ):
        model(history, actions)
    tokens, condition, *_ = block_inputs[0]
    assert model.query.unique(dim=0).shape == (8, 256)
    torch.testing.assert_close(tokens[:, -1], model.query.unsqueeze(0), rtol=0, atol=0)
    assert condition.shape == (1, 76)
    arms = condition.unflatten(-1, (2, 38))
    pose = arms[..., :-2].unflatten(-1, (6, 6))
    phase = .031 * torch.pi * torch.tensor([1., 4., 16.])
    torch.testing.assert_close(pose[0, 0, 0], torch.cat((phase.sin(), phase.cos())))
    torch.testing.assert_close(pose[0, 1, 4], torch.cat((-phase.sin(), phase.cos())))
    torch.testing.assert_close(arms[..., -2:], torch.tensor([[[1., 0.], [0., 1.]]]))
    for block in model.blocks:
        torch.testing.assert_close(block.gate(features).sigmoid(), torch.full_like(features, 0.5), rtol=0, atol=0)
        torch.testing.assert_close(block.modulate(features, condition), features, rtol=0, atol=0)
        assert block.spatial.qkv.weight is not block.temporal.qkv.weight
    result = model(history, actions)
    assert result.shape == (1, 64, 2, 2, 2)
    torch.testing.assert_close(result.square().mean(dim=1), torch.ones_like(result[:, 0]),
                               atol=5e-3, rtol=0)
    result[:, 0].mean().backward()
    assert all(block.gate.weight.grad.abs().sum() > 0 for block in model.blocks)
    assert all(block.film[-1].weight.grad.abs().sum() > 0 for block in model.blocks if block.film is not None)
    assert (model.query.grad.abs().sum(dim=-1) > 0).all()
    with torch.no_grad():
        bounds = torch.tensor([[[-.29, -.27, -.03], [.29, .27, .28]]])
        assert encoder.decode(result.detach(), bounds).occupancy[-1].shape == (1, 16, 16, 16)
        block = model.blocks[0]
        block.film[-1].weight.normal_(std=0.01)
        modulation = block.film(condition)
        assert modulation.shape == (1, 512)
        scale, shift = modulation[0].chunk(2)
        torch.testing.assert_close(block.modulate(features, condition), (1 + scale) * features + shift)
        reference, _ = model._features(history, actions, (1, 1), (None,) * 6)
        alternate = actions.clone()
        alternate[..., 0] = 0.25
        changed, _ = model._features(history, alternate, (1, 1), (None,) * 6)
        assert (reference != changed).flatten(2).any(dim=-1).all()


def test_cpu_bf16_autocast_returns_rms_normalized_fp32_latents():
    settings = {**load_config()["world3d_world_model"], "layers": 2}
    model = WorldModel(settings, 8, (1, 2, 2))
    history = torch.randn(1, 8, 8, 1, 2, 2)
    head_outputs = []
    with model.head.register_forward_hook(lambda _module, _inputs, raw: head_outputs.append(raw)):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            _, state = model.forward_step(history, torch.zeros(1, 2, 7))
            output, state = model.forward_step(history, torch.zeros(1, 2, 7), state)
    assert output.dtype == torch.float32
    assert state[0].dtype == torch.float32 and state[0].isfinite().all()
    raw = head_outputs[-1].float()
    expected = raw / (raw.square().mean(dim=-1, keepdim=True) + 1e-5).sqrt()
    torch.testing.assert_close(output.flatten(2).transpose(1, 2), expected)
    output[:, 0].mean().backward()
    assert model.blocks[0].film[-1].weight.grad.isfinite().all()
    assert model.blocks[1].memory.high_gate.weight.grad.isfinite().all()
    norms = [module for module in model.blocks[1].memory.modules() if isinstance(module, torch.nn.LayerNorm)]
    assert len(norms) == 6
    assert all(norm.normalized_shape == (DIM,) for norm in norms)
    parameters = [param for norm in norms for param in norm.parameters()]
    assert len({param.data_ptr() for param in parameters}) == 12
    assert all(param.grad is not None and param.grad.isfinite().all() for param in parameters)


def test_predictor_rms_normalization_backpropagates_at_zero_and_near_zero():
    model = WorldModel({**load_config()["world3d_world_model"], "layers": 1}, 2, (1, 1, 1))
    raw = torch.tensor([[[0., 0.]], [[1e-8, -1e-8]]], requires_grad=True)
    with model.head.register_forward_hook(lambda *_args: raw):
        predictions = model(torch.zeros(2, 8, 2, 1, 1, 1), torch.zeros(2, 2, 7))
    expected = raw.flatten(1) / (raw.square().mean(dim=-1) + 1e-5).sqrt()
    torch.testing.assert_close(predictions.flatten(1), expected)
    assert not predictions[0].any()
    predictions[:, 0].sum().backward()
    assert raw.grad.isfinite().all()
    torch.testing.assert_close(raw.grad[:, 0, 0], torch.full((2,), 1 / 1e-5**0.5))


def test_memory_film_normalizes_inputs_separately_and_preserves_modulation():
    settings = {**load_config()["world3d_world_model"], "layers": 2}
    memory = WorldModel(settings, 8, (1, 1, 1)).blocks[1].memory
    source = torch.linspace(-20, 0, DIM)
    target = torch.linspace(40, 50, DIM)
    for film in (memory.high_film, memory.token_film):
        features = []
        with torch.no_grad(), film.layers.register_forward_pre_hook(
            lambda _module, inputs: features.append(inputs[0])
        ):
            film.source_norm.bias.fill_(2)
            film.target_norm.bias.fill_(-3)
            film.layers[-1].weight.zero_()
            film.layers[-1].bias.zero_()
            torch.testing.assert_close(film(source, target), target, atol=0, rtol=0)
            film.layers[-1].bias[:DIM].fill_(0.25)
            film.layers[-1].bias[DIM:].fill_(-0.5)
            torch.testing.assert_close(film(source, target), 1.25 * target - 0.5, atol=0, rtol=0)
        torch.testing.assert_close(features[0].reshape(2, DIM).mean(1), torch.tensor([2., -3.]))


def test_parallel_scan_matches_sequential_states_and_gradients():
    logits = torch.randn(2, 8, 3, 2 * DIM, requires_grad=True)
    values = torch.randn(2, 8, 3, DIM, requires_grad=True)
    initial = torch.randn(2, 3, DIM, requires_grad=True)
    actual = _memory_scan(logits, values, initial)
    forget, write = logits.unflatten(-1, (2, DIM)).softmax(-2).unbind(-2)
    current, reference = initial, []
    for f, g, x in zip(forget.unbind(1), write.unbind(1), values.unbind(1), strict=True):
        current = f * current + g * x
        reference.append(current)
    expected = torch.stack(reference, dim=1)
    torch.testing.assert_close(actual, expected)
    variables = (logits, values, initial)
    actual_grad = torch.autograd.grad(actual.square().mean(), variables)
    expected_grad = torch.autograd.grad(expected.square().mean(), variables)
    for computed, correct in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(computed, correct)


def test_query_reads_eight_frames_and_does_not_write_memory():
    settings = {**load_config()["world3d_world_model"], "layers": 4}
    model = WorldModel(settings, 8, (1, 1, 1)).eval()
    memory_block = model.blocks[1].memory
    attention = model.blocks[0].temporal
    history = torch.randn(2, 8, 8, 1, 1, 1)
    actions = torch.zeros(2, 2, 7)
    with torch.no_grad():
        attention.qkv.weight.zero_()
        attention.qkv.weight[2 * DIM:].copy_(torch.eye(DIM))
        attention.output.weight.copy_(torch.eye(DIM))
        tokens = torch.zeros(1, 1, 9, DIM)
        tokens[0, 0, :8, :8] = torch.eye(8)
        attended = attention(tokens, (model.time_cos, model.time_sin), causal=True)
        torch.testing.assert_close(attended[0, 0, -1, :8], torch.full((8,), 1 / 9))
        torch.testing.assert_close(attended[0, 0, 0], tokens[0, 0, 0])

        _, original = model.forward_step(history, actions)
        model.query.add_(torch.randn_like(model.query))
        _, changed = model.forward_step(history, actions)
        for first, second in zip(original, changed, strict=True):
            torch.testing.assert_close(first, second)

        mixed = torch.randn(1, 9, 1, DIM)
        gated, _ = memory_block(mixed, (1, 1), None)
        assert (gated[:, -1] - mixed[:, -1]).abs().sum() > 0
        changed_history = mixed.clone()
        changed_history[:, 6:8] += 1
        later, _ = memory_block(changed_history, (1, 1), None)
        torch.testing.assert_close(gated[:, :6], later[:, :6])


def test_parallel_teacher_windows_match_sequential_predictions_and_gradients():
    settings = {**load_config()["world3d_world_model"], "layers": 4}
    model = WorldModel(settings, 8, (1, 1, 1))
    frames = torch.randn(2, 9, 8, 1, 1, 1)
    windows = torch.stack((frames[:, :8], frames[:, 1:]), dim=1)
    actions = torch.randn(2, 2, 2, 7)
    pairs, final = model.forward_windows(windows, actions)
    first, memory = model.forward_step(windows[:, 0], actions[:, 0])
    second, expected_final = model.forward_step(windows[:, 1], actions[:, 1], memory)
    torch.testing.assert_close(pairs, torch.stack((first, second), dim=1))
    for computed, expected in zip(final, expected_final, strict=True):
        torch.testing.assert_close(computed, expected)
    weights = tuple(block.memory.high_gate.weight for block in model.blocks if block.memory is not None)
    parallel = torch.autograd.grad(pairs[:, 1, 0].sum(), weights)
    sequential = torch.autograd.grad(second[:, 0].sum(), weights)
    for computed, expected in zip(parallel, sequential, strict=True):
        assert computed.abs().sum() > 0
        torch.testing.assert_close(computed, expected)


@pytest.mark.parametrize("version", [1, 2, 3, 4, 5, 6, 7, 8, 9])
def test_load_rejects_prior_predictor_checkpoint(tmp_path, version):
    checkpoint = tmp_path / f"world-model-v{version}.pt"
    torch.save({"kind": "world3d_world_model", "version": version}, checkpoint)
    with pytest.raises(ValueError, match="当前版本为 v10"):
        load_model(checkpoint, "cpu")


def test_rejects_prior_action_layout(tmp_path):
    settings = {**load_config()["world3d_world_model"], "layers": 1}
    model = WorldModel(settings, 8, (1, 1, 1))
    with pytest.raises(ValueError, match=r"\[B,2,7\]"):
        model(torch.zeros(1, 8, 8, 1, 1, 1), torch.zeros(1, 9, 2, 7))
    with pytest.raises(ValueError, match="FP32 状态"):
        model.forward_step(torch.zeros(1, 8, 8, 1, 1, 1), torch.zeros(1, 2, 7), (torch.zeros(1),))

    manifest = tmp_path / "manifest-v3.json"
    manifest.write_text('{"version": 3}', encoding="utf-8")
    with pytest.raises(ValueError, match="需要 v4"):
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
    current[:, -1] = [1, 0]
    conditions = action_conditions(previous, current, bounds)
    np.testing.assert_allclose(conditions, [[.1, 0, 0, 0, 0, .5, 1], [.1, 0, 0, 0, 0, 0, 0]], atol=1e-6)


def test_noise_ramp_and_random_window_scales(monkeypatch):
    settings = load_config()["world3d_world_model"]
    history = torch.zeros(2, 8, 2, 1, 1, 1)
    history[:, :7, 0] = torch.tensor([1., 2.])[:, None, None, None, None]
    direction = torch.ones_like(history)
    monkeypatch.setattr(torch, "randn_like", lambda _value: direction)
    monkeypatch.setattr(torch, "rand", lambda _size, device: torch.tensor([0., .8], device=device)
                        .reshape(2, 1, 1, 1, 1, 1))
    assert noisy_history(history, 0, 12, settings) is history
    for step, expected in [(1, [.125, .125]), (2, [.25, .25]), (3, [0, .2])]:
        changed = noisy_history(history, step, 12, settings)
        ratio = (changed[:, 0, 1] / history[:, 0, 0]).flatten() * 2 ** 0.5
        torch.testing.assert_close(ratio, torch.tensor(expected, dtype=ratio.dtype))
        torch.testing.assert_close(changed[:, :, 0], history[:, :, 0] + changed[:, :, 1])
        assert not changed[:, -1].any()


@pytest.mark.parametrize("horizon", [8, 16, 17])
def test_rollout_supervises_every_step_and_detaches_every_pair(horizon):
    class Predictor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(.1))
            self.history_grad = []
            self.memory_grad = []

        def forward_step(self, history, actions, memory):
            previous = history[:, -1]
            self.history_grad.append(previous.requires_grad)
            self.memory_grad.append(None if memory is None else memory[0].requires_grad)
            updated = previous + self.weight * actions[:, 0, 0].view(-1, 1, 1, 1, 1)
            return updated, (updated,)

    model = Predictor()
    history = torch.zeros(1, 8, 1, 1, 1, 1)
    targets = torch.ones(1, horizon, 1, 1, 1, 1)
    actions = torch.zeros(1, horizon, 2, 7)
    actions[0, :, 0, 0] = torch.arange(1, horizon + 1)
    with pytest.raises(ValueError, match="动作序列的批大小和步数"):
        rollout(model, history, targets, torch.zeros(1, 8 + horizon, 2, 7), "fp32", 1)
    result = rollout(model, history, targets, actions, "fp32", 1)
    expected_grad = [index % 2 == 1 for index in range(horizon)]
    assert model.history_grad == expected_grad
    assert model.memory_grad == [None, *expected_grad[1:]]
    coefficient = torch.arange(1, horizon + 1, dtype=torch.float32)
    residual = .1 * coefficient.cumsum(0) - 1
    torch.testing.assert_close(result[0], .5 * residual.square())
    torch.testing.assert_close(result[1], torch.full((horizon,), .5))
    local_gradient = coefficient.clone()
    local_gradient[1::2] += coefficient[:horizon - 1:2]
    torch.testing.assert_close(model.weight.grad, (residual * local_gradient).mean())


def test_teacher_forcing_uses_clean_targets_and_truncates_only_memory():
    class Predictor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(.1))
            self.inputs, self.memory_grad = [], []

        def forward_windows(self, history, actions, memory):
            self.inputs.extend(history.unbind(1))
            self.memory_grad.append(None if memory is None else memory[0].requires_grad)
            state = self.weight * actions[:, :, 0, 0].reshape(1, -1, 1, 1, 1, 1).cumsum(dim=1)
            if memory is not None:
                state = state + memory[0][:, None]
            return state, (state[:, -1],)

    model = Predictor()
    history = torch.arange(8, dtype=torch.float32).reshape(1, 8, 1, 1, 1, 1)
    targets = torch.ones(1, 4, 1, 1, 1, 1)
    actions = torch.zeros(1, 4, 2, 7)
    actions[0, :, 0, 0] = torch.arange(1, 5)
    totals = rollout(model, history, targets, actions, "fp32", 1, teacher_forcing=True, augment=lambda x: x + 10)
    frames = torch.cat((history, targets), dim=1)
    for index, actual in enumerate(model.inputs):
        torch.testing.assert_close(actual, frames[:, index:index + 8] + 10)
    assert model.memory_grad == [None, False]
    residual = .1 * torch.tensor([1., 3., 6., 10.]) - 1
    torch.testing.assert_close(totals[0], .5 * residual.square())
    torch.testing.assert_close(totals[1], torch.tensor([18., 0., 0., 0.]))
    torch.testing.assert_close(model.weight.grad, (residual * torch.tensor([1., 3., 3., 7.])).mean())


def test_precision_tail_and_batch_choice():
    settings = load_config()["world3d_world_model"]
    cuda, cpu = SimpleNamespace(type="cuda"), SimpleNamespace(type="cpu")
    assert [epoch_precision(settings, 4, epoch, cuda) for epoch in (95, 96, 99)] == ["bf16", "fp32", "fp32"]
    assert epoch_precision(settings, 3, 99, cuda) == "bf16"
    assert epoch_precision(settings, 3, 0, cpu) == "fp32"
    assert select_batch(8, 8, lambda size: size <= 3) == 2
    with pytest.raises(RuntimeError, match="batch_size=1"):
        select_batch(8, 8, lambda _size: False)


@pytest.mark.parametrize("steps", [0, -1, True, 17.0])
def test_config_rejects_invalid_stage4_horizon(steps):
    with pytest.raises(ValueError, match="stage4_rollout_steps"):
        load_config(overrides={"world3d_world_model": {"stage4_rollout_steps": steps}})


def test_output_lock_is_released(tmp_path):
    with _lock_output(tmp_path):
        with pytest.raises(RuntimeError, match="另一个训练进程"):
            with _lock_output(tmp_path):
                pytest.fail("已有运行占用同一输出目录")
    with _lock_output(tmp_path):
        assert (tmp_path / ".train.lock").exists()


def test_window_lengths_keep_discontinuous_segments_separate():
    starts = np.r_[np.arange(20), np.arange(25, 30)]
    expected = np.r_[np.arange(20, 0, -1), np.arange(5, 0, -1)]
    rows = np.column_stack((starts, np.minimum(expected, 16)))
    np.testing.assert_array_equal(_window_lengths(rows, 38, "test.h5"), expected)
    rows[19, 1] = 2
    with pytest.raises(ValueError, match="窗口长度无效"):
        _window_lengths(rows, 38, "test.h5")


def _archive(path, settings, seed, sparse=False, gap=None):
    description = {"task": {"workspace": [[0, 0, 0], [1, 1, 1]]}}
    attributes = {"pipeline": "world3d", "task": "cloth", "seed": seed, "bundle_id": f"{seed:064x}"}
    xyz = np.array([[.1, .1, .1], [.13, .14, .15], [.52, .52, .52]], np.float32)
    with ArrayArchiveWriter(path, settings, description, attributes) as writer:
        for frame in range(28):
            terminal = frame == 27
            action_valid = 6 <= frame < 27 and (gap, frame) != ("action", 14)
            arrays = {"robot/cartesian_action": _command(frame)} if action_valid else {}
            if (not sparse or frame % 2 == 0) and (gap, frame) != ("cloud", 14):
                arrays.update({"point_cloud/xyz": xyz + frame / 1000,
                               "point_cloud/color": np.full_like(xyz, 40 + frame * 3, dtype=np.uint8)})
            time = (frame + int(gap == "clock" and frame >= 14)) / 10
            writer.write(frame, arrays, {}, {"time": time, "terminal": terminal,
                                             "event": {"action_valid": action_valid}})


@pytest.mark.parametrize(("gap", "first_steps", "second_start", "second_steps"),
                         [("cloud", 6, 15, 5), ("action", 7, 9, 11), ("clock", 6, 14, 6)])
def test_archive_windows_stop_at_source_gaps(tmp_path, gap, first_steps, second_start, second_steps):
    path = tmp_path / "gap.h5"
    _archive(path, load_config()["storage"]["numeric_export"], seed=0, gap=gap)
    with ArrayArchiveReader(path) as reader:
        frames = [i for i in reader.indices if not (gap == "cloud" and i == 14)]
        entry = {"frames": frames, "bounds": [[0, 0, 0], [1, 1, 1]], "path": path}
        indices, _, rows, _ = _timeline(reader, entry)
    expected_starts = np.r_[np.arange(first_steps), second_start + np.arange(second_steps)]
    expected_lengths = np.r_[np.arange(first_steps, 0, -1), np.arange(second_steps, 0, -1)]
    np.testing.assert_array_equal(rows[:, 0], expected_starts)
    np.testing.assert_array_equal(_window_lengths(rows, len(indices), path), expected_lengths)


def test_prepare_cache_and_train_four_stages(tmp_path):
    config = load_config()
    data = tmp_path / "data"
    data.mkdir()
    for seed in range(3):
        _archive(data / f"{seed}.h5", config["storage"]["numeric_export"], seed, sparse=seed == 2)
    autoencoder = {**config["world3d_encoder_decoder"], "grid_size": [8, 8, 8]}
    checkpoint = tmp_path / "encoder.pt"
    encoder = PointCloudAutoencoder(autoencoder)
    torch.save({"kind": "world3d_encoder_decoder", "version": 9, "settings": autoencoder,
                "model": encoder.state_dict()}, checkpoint)
    settings = {**config["world3d_world_model"], "device": "cpu", "layers": 2, "epochs": 1,
                "batch_size": 2, "accumulation_steps": 1, "data": str(data),
                "encoder_checkpoint": str(checkpoint), "cache": str(tmp_path / "cache")}
    prepared = prepare(settings)
    assert prepared["episodes"] == 2 and prepared["reused"] == 0 and len(prepared["skipped"]) == 1
    assert prepared["windows_by_stage"] == [26, 26, 26, 10]
    reused = prepare({**settings, "stage4_rollout_steps": 17})
    assert reused["reused"] == 2 and reused["manifest"] == prepared["manifest"]
    assert reused["windows_by_stage"] == [26, 26, 26, 8]
    path, manifest = load_manifest(prepared["manifest"])
    assert manifest["version"] == 4 and manifest["encoder"]["latent_channels"] == 64
    assert all(Path(entry["file"]).parts[0] == "v4" for entry in manifest["episodes"])
    with LatentWindows(path.parent, manifest["episodes"][:1], 4, (64, 1, 1, 1)) as windows:
        bounds = [[0, 0, 0], [1, 1, 1]]
        np.testing.assert_allclose(windows[0][1][0], action_conditions(_command(6), _command(7), bounds))
        frames, conditions = windows[len(windows) - 1]
        assert frames.shape == (24, 64, 1, 1, 1) and conditions.shape == (16, 2, 7)
        assert frames.dtype == np.float32
        np.testing.assert_allclose(np.mean(frames**2, axis=1), 1., atol=5e-3, rtol=0)
        np.testing.assert_allclose(conditions[0], action_conditions(_command(10), _command(11), bounds))
        np.testing.assert_allclose(conditions[-1], action_conditions(_command(25), _command(26), bounds))
    with LatentWindows(path.parent, manifest["episodes"][:1], 4, (64, 1, 1, 1),
                       settings={**settings, "stage4_rollout_steps": 17}) as windows:
        frames, actions = windows[len(windows) - 1]
        assert len(windows) == 4 and frames.shape[0] == 25 and actions.shape[0] == 17
        np.testing.assert_allclose(actions[-1], action_conditions(_command(25), _command(26), bounds))
    settings.update(manifest=prepared["manifest"], output=str(tmp_path / "stage1"), max_steps=1)
    first = train(settings, 1)
    assert first["validation_windows"] == 13 and len(first["validation"]["per_step"]) == 8
    second = {**settings, "output": str(tmp_path / "stage2"), "max_steps": 2}
    train(second, 2, init_from=first["checkpoint"])
    continued = train({**second, "max_steps": 4}, 2, resume="latest")
    baseline = train({**second, "output": str(tmp_path / "baseline"), "max_steps": 4},
                     2, init_from=first["checkpoint"])
    a, b = (torch.load(run["checkpoint"], weights_only=True) for run in (continued, baseline))
    assert a["version"] == b["version"] == 10
    assert a["progress"] == b["progress"]
    assert all(torch.equal(a["model"][key], b["model"][key]) for key in a["model"])
    assert {int(value["step"]) for value in a["optimizer"]["state"].values()} == {4}
    third = train({**settings, "output": str(tmp_path / "stage3")}, 3, init_from=continued["checkpoint"])
    fourth = train({**settings, "output": str(tmp_path / "stage4")}, 4, init_from=third["checkpoint"])
    assert len(third["validation"]["per_step"]) == 8 and len(fourth["validation"]["per_step"]) == 16
    long = {**settings, "output": str(tmp_path / "stage4-long"), "stage4_rollout_steps": 17}
    longer = train(long, 4, init_from=third["checkpoint"])
    assert len(longer["validation"]["per_step"]) == 17
    with pytest.raises(ValueError, match="续训.*步数"):
        train({**long, "stage4_rollout_steps": 16, "max_steps": 2}, 4, resume="latest")
    with pytest.raises(ValueError, match="21 步窗口"):
        train({**long, "stage4_rollout_steps": 21}, 4, init_from=third["checkpoint"])
    assert load_model(fourth["checkpoint"], "cpu").encoder_sha256 == manifest["encoder"]["sha256"]
    assert Path(fourth["checkpoint"]).with_name("metrics.jsonl").is_file()

    checkpoint = tmp_path / "different-encoder.pt"
    with torch.no_grad():
        encoder.latent.bias.add_(.1)
    torch.save({"kind": "world3d_encoder_decoder", "version": 9, "settings": autoencoder,
                "model": encoder.state_dict()}, checkpoint)
    different = prepare({**settings, "encoder_checkpoint": str(checkpoint)})
    assert different["manifest"] != prepared["manifest"] and different["reused"] == 0
