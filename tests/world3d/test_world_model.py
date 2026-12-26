"""检查 3DWS 预测器、动作缓存及四阶段训练。

模块: tests/world3d/test_world_model.py
依赖: pytest, numpy, torch, config, data, src.model, src.training
读取配置: world3d_world_model, world3d_encoder_decoder, storage.numeric_export
对外接口: —
"""

import hashlib
from pathlib import Path
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from config import load_config
from data import ArrayArchiveReader, ArrayArchiveWriter
from data.world3d.latent_windows import (LatentWindows, _timeline, _window_lengths, action_conditions,
                                        cache_episode, load_manifest, publish_manifest)
from data.world3d.point_clouds import cloud_episodes
from src.model.world3d.encoder_decoder import PointCloudAutoencoder, normalize_latent
from src.model.world3d.world_model import WorldModel
from src.model.world3d.world_model.model import (HIGH_MEMORY_TIMESCALE, LOW_MEMORY_TIMESCALE,
                                               _memory_gate_bias, _memory_scan, _phase)
from src.training.distributed import DistributedRun
from src.training.optimizer import adamw_param_groups
from src.training.world3d.encoder_decoder.engine import VERSION as ENCODER_VERSION
from src.training.world3d.world_model import engine
from src.training.world3d.world_model import load_model, prepare, train
from src.training.world3d.world_model.engine import _evaluate_long, _lock_output
from src.training.world3d.world_model.rollout import epoch_precision, noisy_history, rollout, stage_microbatch
from src.training.world3d.world_model.stream import StreamSchedule, stream_group


@pytest.fixture(autouse=True)
def cpu_threads():
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def test_shared_action_film_and_decoder_contract():
    config = load_config()
    encoder = PointCloudAutoencoder({**config["world3d_encoder_decoder"], "grid_size": [16, 16, 16]})
    channels = encoder.settings["latent_channels"]
    model = WorldModel(config["world3d_world_model"], channels, encoder.sizes[-1])
    assert len(model.blocks) == 12
    assert [i + 1 for i, block in enumerate(model.blocks) if block.film is not None] == [1, 3, 5, 7, 9, 11]
    assert [i + 1 for i, block in enumerate(model.blocks) if block.memory is not None] == [2, 4, 6, 8, 10, 12]
    added = sum(p.numel() for block in model.blocks if block.memory is not None for p in block.memory.parameters())
    assert added == 8_893_440
    default = WorldModel(config["world3d_world_model"], channels, (6, 6, 3))
    assert sum(parameter.numel() for parameter in default.parameters()) == 27_841_728
    attention = default.blocks[0].attention
    assert (attention.heads, attention.head_dim, attention.rope_heads) == (12, 32, 10)
    assert attention.q_norm.weight.shape == (32,)
    assert attention.k_norm.weight.shape == (32,)
    assert default.rotary_cos.shape == (972, 16)
    assert default.attention_mask.shape == (972, 972)
    assert default.attention_mask.sum().item() == 524_880
    assert model.blocks[0].ffn.down.weight.shape == (384, 768)
    assert model.head.down.weight.shape == (96, 768)
    assert model.blocks[0].film[0].weight.shape == (96, 76)
    for film in (model.blocks[1].memory.high_film, model.blocks[1].memory.token_film):
        assert film.source_projection.weight.shape == (384, 384)
        assert film.output.weight.shape == (768, 384)
    features = torch.randn(1, 9, 8, 384)
    history = torch.randn(1, 8, channels, 2, 2, 2)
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
    assert model.query.unique(dim=0).shape == (8, 384)
    torch.testing.assert_close(tokens[:, -1], model.query.unsqueeze(0), rtol=0, atol=0)
    assert condition.shape == (1, 76)
    arms = condition.unflatten(-1, (2, 38))
    pose = arms[..., :-2].unflatten(-1, (6, 6))
    phase = .031 * torch.pi * torch.tensor([1., 4., 16.])
    torch.testing.assert_close(pose[0, 0, 0], torch.cat((phase.sin(), phase.cos())))
    torch.testing.assert_close(pose[0, 1, 4], torch.cat((-phase.sin(), phase.cos())))
    torch.testing.assert_close(arms[..., -2:], torch.tensor([[[1., 0.], [0., 1.]]]))
    for block in model.blocks:
        torch.testing.assert_close(block.modulate(features, condition), features, rtol=0, atol=0)
    result, memory = model.forward_step(history, actions)
    assert result.shape == (1, 96, 2, 2, 2)
    assert len(memory) == 6
    assert all(state.shape == (1, 8, 384) and state.dtype == torch.float32 for state in memory)
    torch.testing.assert_close(result.square().mean(dim=1), torch.ones_like(result[:, 0]),
                               atol=5e-3, rtol=0)
    result[:, 0].mean().backward()
    assert all(block.attention.qkv.weight.grad.abs().sum() > 0 for block in model.blocks)
    assert all(block.attention.q_norm.weight.grad.abs().sum() > 0
               and block.attention.k_norm.weight.grad.abs().sum() > 0 for block in model.blocks)
    assert all(block.film[-1].weight.grad.abs().sum() > 0 for block in model.blocks if block.film is not None)
    assert (model.query.grad.abs().sum(dim=-1) > 0).all()
    with torch.no_grad():
        bounds = torch.tensor([[[-.29, -.27, -.03], [.29, .27, .28]]])
        assert encoder.decode(result.detach(), bounds).occupancy[-1].shape == (1, 16, 16, 16)
        block = model.blocks[0]
        block.film[-1].weight.normal_(std=0.01)
        modulation = block.film(condition)
        assert modulation.shape == (1, 768)
        scale, shift = modulation[0].chunk(2)
        torch.testing.assert_close(block.modulate(features, condition), (1 + scale) * features + shift)
        reference, _ = model._features(history, actions, (1, 1), (None,) * 6)
        alternate = actions.clone()
        alternate[..., 0] = 0.25
        changed, _ = model._features(history, alternate, (1, 1), (None,) * 6)
        assert (reference != changed).flatten(2).any(dim=-1).all()


@pytest.mark.parametrize("no_rope_heads", [0, 1, 2])
def test_spacetime_rotary_and_content_heads(no_rope_heads, monkeypatch):
    settings = load_config(overrides={"world3d_world_model": {
        "dim": 57, "heads": 3, "no_rope_heads": no_rope_heads,
        "ffn_mult": 1.25, "film_hidden": 11, "layers": 2,
    }})["world3d_world_model"]
    model = WorldModel(settings, 8, (2, 2, 2))
    block = model.blocks[0]
    assert block.ffn.up.weight.shape == (142, 57)
    assert model.head.down.weight.shape == (8, 71)
    assert block.film[0].weight.shape == (11, 76)
    assert block.film[-1].weight.shape == (114, 11)
    assert model.blocks[1].memory.token_film.output.weight.shape == (114, 57)
    attention = block.attention
    with torch.no_grad():
        attention.qkv.weight.copy_(torch.eye(57).repeat(3, 1))
    tokens = torch.zeros(1, 9, 8, 57)
    tokens.unflatten(-1, (3, 19))[..., ::2] = 1
    inputs = []

    def record(q, k, v, *, attn_mask):
        inputs.append((q, k, v, attn_mask))
        return v

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", record)
    attention(tokens, (model.rotary_cos, model.rotary_sin), model.attention_mask)
    (q, k, v, mask), = inputs
    raw = tokens.reshape(1, 72, 3, 19).transpose(1, 2)
    normalized = attention.q_norm(raw)
    rope_heads = 3 - no_rope_heads
    assert mask is model.attention_mask
    torch.testing.assert_close(v, raw)
    torch.testing.assert_close(q, k)
    torch.testing.assert_close(q[:, rope_heads:], normalized[:, rope_heads:])
    torch.testing.assert_close(q[..., 16:], normalized[..., 16:])
    torch.testing.assert_close(q[:, :, 0], normalized[:, :, 0])
    for axis, (token_index, base) in enumerate(zip((8, 4, 2, 1), settings["rope_base"], strict=True)):
        expected_angle = torch.tensor([1.0, base ** -0.5])
        scale = normalized[0, 0, token_index, 0]
        expected = normalized[:, :rope_heads, token_index].clone()
        expected[..., 4 * axis:4 * (axis + 1)] = (
            scale * torch.stack((expected_angle.cos(), expected_angle.sin()), -1)
        ).flatten()
        torch.testing.assert_close(q[:, :rope_heads, token_index], expected)


def test_cpu_bf16_autocast_returns_rms_normalized_fp32_latents():
    settings = {**load_config()["world3d_world_model"], "layers": 2}
    model = WorldModel(settings, 8, (1, 2, 2))
    history = torch.randn(1, 8, 8, 1, 2, 2)
    head_outputs = []
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with model.head.register_forward_hook(lambda _module, _inputs, raw: head_outputs.append(raw)):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                _, state = model.forward_step(history, torch.zeros(1, 2, 7))
                _, state = model.forward_step(history, torch.zeros(1, 2, 7), state)
                output, state = model.forward_step(history, torch.zeros(1, 2, 7), state)
        assert output.dtype == torch.float32
        assert state[0].dtype == torch.float32 and state[0].isfinite().all()
        raw = head_outputs[-1].float()
        expected = raw / (raw.square().mean(dim=-1, keepdim=True) + 1e-5).sqrt()
        torch.testing.assert_close(output.flatten(2).transpose(1, 2), expected)
        output[:, 0].mean().backward()
    assert all(block.attention.q_norm.weight.grad.isfinite().all()
               and block.attention.k_norm.weight.grad.isfinite().all() for block in model.blocks)
    assert model.blocks[0].film[-1].weight.grad.isfinite().all()
    assert model.blocks[1].memory.high_gate.weight.grad.isfinite().all()
    norms = [module for module in model.blocks[1].memory.modules() if isinstance(module, torch.nn.LayerNorm)]
    assert len(norms) == 6
    assert all(norm.normalized_shape == (settings["dim"],) for norm in norms)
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


@pytest.mark.parametrize("repeat_last", [False, True])
def test_split_memory_film_matches_concatenated_forward_and_gradients(repeat_last):
    settings = {**load_config()["world3d_world_model"], "layers": 2}
    memory = WorldModel(settings, 8, (1, 1, 1)).blocks[1].memory
    film = memory.token_film if repeat_last else memory.high_film
    film.double()
    dim = settings["dim"]
    source = torch.randn(2, 7 if repeat_last else 1, 3, dim, dtype=torch.float64, requires_grad=True)
    target = torch.randn(2, 8, 3, dim, dtype=torch.float64, requires_grad=True)
    actual_scale, actual_shift = film(source, target, repeat_last=repeat_last)
    normalized = film.source_norm(source)
    if repeat_last:
        normalized = torch.cat((normalized, normalized[:, -1:]), dim=1)
    features = torch.cat((normalized.expand_as(target), film.target_norm(target)), dim=-1)
    weight = torch.cat((film.source_projection.weight, film.target_projection.weight), dim=-1)
    hidden = torch.nn.functional.linear(features, weight, film.target_projection.bias)
    expected_scale, expected_shift = film.output(torch.nn.functional.silu(hidden)).chunk(2, -1)
    torch.testing.assert_close(actual_scale, expected_scale)
    torch.testing.assert_close(actual_shift, expected_shift)
    variables = (source, target, *film.parameters())
    actual_loss = actual_scale.square().mean() + actual_shift.square().mean()
    expected_loss = expected_scale.square().mean() + expected_shift.square().mean()
    for computed, correct in zip(torch.autograd.grad(actual_loss, variables),
                                 torch.autograd.grad(expected_loss, variables), strict=True):
        torch.testing.assert_close(computed, correct)


def test_parallel_scan_matches_sequential_states_and_gradients():
    dim = 32
    two_logits = torch.randn(2, 8, 3, 2, dim, requires_grad=True)
    forget_logit, write_logit = two_logits.unbind(-2)
    logits = write_logit - forget_logit
    values = torch.randn(2, 8, 3, dim, requires_grad=True)
    initial = torch.randn(2, 3, dim, requires_grad=True)
    actual = _memory_scan(logits, values, initial)
    forget, write = two_logits.softmax(-2).unbind(-2)
    current, reference = initial, []
    for f, g, x in zip(forget.unbind(1), write.unbind(1), values.unbind(1), strict=True):
        current = f * current + g * x
        reference.append(current)
    expected = torch.stack(reference, dim=1)
    torch.testing.assert_close(actual, expected)
    variables = (two_logits, values, initial)
    actual_grad = torch.autograd.grad(actual.square().mean(), variables)
    expected_grad = torch.autograd.grad(expected.square().mean(), variables)
    for computed, correct in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(computed, correct)
    cold = _memory_scan(logits, values)
    torch.testing.assert_close(cold[:, 0], values[:, 0], rtol=0, atol=0)
    torch.testing.assert_close(cold[:, 1:], _memory_scan(logits[:, 1:], values[:, 1:], values[:, 0]))


def test_query_reads_eight_frames_and_does_not_write_memory():
    settings = {**load_config()["world3d_world_model"], "layers": 4}
    dim = settings["dim"]
    model = WorldModel(settings, 8, (1, 1, 2)).eval()
    memory_block = model.blocks[1].memory
    attention = model.blocks[0].attention
    history = torch.randn(2, 8, 8, 1, 1, 2)
    actions = torch.zeros(2, 2, 7)
    with torch.no_grad():
        attention.qkv.weight.zero_()
        attention.qkv.weight[2 * dim:].copy_(torch.eye(dim))
        attention.output.weight.copy_(torch.eye(dim))
        tokens = torch.zeros(1, 9, 2, dim)
        tokens.reshape(18, dim)[:, :18] = torch.eye(18)
        attended = attention(tokens, (model.rotary_cos, model.rotary_sin), model.attention_mask)
        for frame in range(9):
            expected = tokens[:, :frame + 1].mean(dim=(1, 2), keepdim=True)
            torch.testing.assert_close(attended[:, frame:frame + 1], expected.expand(-1, -1, 2, -1))

        _, original = model.forward_step(history, actions)
        model.query.add_(torch.randn_like(model.query))
        _, changed = model.forward_step(history, actions)
        for first, second in zip(original, changed, strict=True):
            torch.testing.assert_close(first, second)

        original_features, _ = model._features(history, actions, (2, 1), (None, None))
        changed_history = history.clone()
        changed_history[:, 6:] += 1
        changed_features, _ = model._features(changed_history, actions, (2, 1), (None, None))
        torch.testing.assert_close(original_features[:, :6], changed_features[:, :6])

        mixed = torch.randn(1, 9, 1, dim)
        reads = []
        with memory_block.high_film.register_forward_pre_hook(lambda _module, args: reads.append(args[0])):
            gated, seeded = memory_block(mixed, (1, 1), None)
            assert reads == []
            warm, _ = memory_block(mixed, (1, 1), seeded)
        low = _memory_scan(memory_block.low_gate(memory_block.low_gate_norm(mixed[:, :-1])), mixed[:, :-1])
        torch.testing.assert_close(seeded, low[:, -1], rtol=0, atol=0)
        torch.testing.assert_close(reads[0][:, 0, 0], seeded, rtol=0, atol=0)
        torch.testing.assert_close(gated[:, 0], mixed[:, 0], rtol=0, atol=0)
        torch.testing.assert_close(warm[:, 0], mixed[:, 0], rtol=0, atol=0)
        assert not torch.equal(gated[:, 1:], warm[:, 1:])
        assert (gated[:, -1] - mixed[:, -1]).abs().sum() > 0
        changed_history = mixed.clone()
        changed_history[:, 6:8] += 1
        later, _ = memory_block(changed_history, (1, 1), None)
        torch.testing.assert_close(gated[:, :6], later[:, :6])


def test_parallel_teacher_windows_match_sequential_predictions_and_gradients():
    settings = {**load_config()["world3d_world_model"], "layers": 4}
    model = WorldModel(settings, 8, (1, 1, 1))
    frames = torch.randn(2, 10, 8, 1, 1, 1)
    windows = torch.stack((frames[:, :8], frames[:, 1:9], frames[:, 2:]), dim=1)
    actions = torch.randn(2, 3, 2, 7)
    pairs, final = model.forward_windows(windows, actions)
    first, memory = model.forward_step(windows[:, 0], actions[:, 0])
    second, memory = model.forward_step(windows[:, 1], actions[:, 1], memory)
    third, expected_final = model.forward_step(windows[:, 2], actions[:, 2], memory)
    torch.testing.assert_close(pairs, torch.stack((first, second, third), dim=1))
    for computed, expected in zip(final, expected_final, strict=True):
        torch.testing.assert_close(computed, expected)
    weights = tuple(block.memory.high_gate.weight for block in model.blocks if block.memory is not None)
    parallel = torch.autograd.grad(pairs[:, 2, 0].sum(), weights)
    sequential = torch.autograd.grad(third[:, 0].sum(), weights)
    for computed, expected in zip(parallel, sequential, strict=True):
        assert computed.abs().sum() > 0
        torch.testing.assert_close(computed, expected)


@pytest.mark.parametrize("bf16", [False, True])
def test_activation_checkpoint_preserves_predictions_and_gradients(bf16):
    settings = {**load_config()["world3d_world_model"], "layers": 2, "dim": 48, "heads": 3}
    eager = WorldModel(settings, 8, (1, 1, 1))
    recomputed = WorldModel(settings, 8, (1, 1, 1), activation_checkpointing=True)
    recomputed.load_state_dict(eager.state_dict())
    history = torch.randn(1, 3, 8, 8, 1, 1, 1)
    actions = torch.randn(1, 3, 2, 7)
    results = []
    for model in (eager, recomputed):
        with torch.autocast("cpu", torch.bfloat16, enabled=bf16):
            prediction, state = model.forward_windows(history, actions)
        prediction[:, :, 0].sum().backward()
        results.append((prediction, state))
    torch.testing.assert_close(*results)
    for direct, checkpointed in zip(eager.parameters(), recomputed.parameters(), strict=True):
        assert direct.grad is not None
        torch.testing.assert_close(direct.grad, checkpointed.grad)


@pytest.mark.parametrize("version", range(1, 15))
def test_load_rejects_prior_predictor_checkpoint(tmp_path, version):
    checkpoint = tmp_path / f"world-model-v{version}.pt"
    torch.save({"kind": "world3d_world_model", "version": version}, checkpoint)
    with pytest.raises(ValueError, match="当前版本为 v16"):
        load_model(checkpoint, "cpu")


def test_online_compile_option_uses_cpu_eager_fallback(monkeypatch):
    from src.training.world3d.world_model import engine

    settings = load_config()["world3d_world_model"]
    encoder = {"latent_channels": 8, "grid_size": (2, 2, 2), "sha256": "fixture"}
    reference = engine._model(settings, encoder)
    monkeypatch.setattr(engine, "_load", lambda path: {
        "model": reference.state_dict(), "settings": settings, "encoder": encoder,
    })
    model = engine.load_model("fixture.pt", "cpu", compile_online=True)
    assert not model.training and model.encoder_sha256 == "fixture"
    assert model.forward_step.__self__ is model and model._block_mask is None
    assert model.state_dict().keys() == reference.state_dict().keys()


def test_high_memory_parallel_film_preserves_initial_gradients_and_symmetry():
    torch.manual_seed(0)
    settings = {**load_config()["world3d_world_model"], "layers": 4}
    dim = settings["dim"]
    model = WorldModel(settings, 8, (1, 2, 2))
    memory_module = model.blocks[1].memory
    token_targets, high_targets = [], []
    with (memory_module.token_film.register_forward_pre_hook(lambda _m, args: token_targets.append(args[1].detach())),
          memory_module.high_film.register_forward_pre_hook(lambda _m, args: high_targets.append(args[1].detach()))):
        frames = torch.randn(1, 11, 8, 1, 2, 2)
        frames = frames / frames.square().mean(dim=2, keepdim=True).sqrt()
        windows = torch.stack([frames[:, i:i + 8] for i in range(4)], dim=1)
        actions = torch.randn(1, 4, 2, 7) * 0.1
        actions[..., -1] = (actions[..., -1] > 0).float()
        pairs, memory = model.forward_windows(windows, actions)
        assert high_targets[0].shape == (1, 3, 8, 4, dim)
        torch.testing.assert_close(high_targets[0], token_targets[0].unflatten(0, (1, 4))[:, 1:], rtol=0, atol=0)
        token_targets.clear()
        high_targets.clear()
        (0.5 * (pairs - torch.randn_like(pairs)).square().mean()).backward()

    def _rms(tensor):
        return tensor.square().mean().sqrt().item()

    high_film_rms = _rms(memory_module.high_film.output.weight.grad)
    token_film_rms = _rms(memory_module.token_film.output.weight.grad)
    assert 0.25 <= high_film_rms / token_film_rms <= 4.0
    for param in (memory_module.high_gate.weight, memory_module.high_gate.bias):
        assert param.grad.isfinite().all()
        assert (param.grad.abs() > 0).all()
        assert _rms(param.grad) > 1e-6

    with (memory_module.token_film.register_forward_pre_hook(lambda _m, args: token_targets.append(args[1].detach())),
          memory_module.high_film.register_forward_pre_hook(lambda _m, args: high_targets.append(args[1].detach())),
          torch.no_grad()):
        model.forward_step(windows[:, -1], actions[:, -1], memory)
        assert high_targets[0].shape == (1, 1, 8, 4, dim)
        torch.testing.assert_close(high_targets[0][0], token_targets[0], rtol=0, atol=0)
        mixed = torch.randn(1, 9, 4, dim)
        _, seeded = memory_module(mixed, (1, 1), None)
        warm, _ = memory_module(mixed, (1, 1), seeded)
        changed = mixed.clone()
        changed[:, 6:8] += 1
        warm_changed, _ = memory_module(changed, (1, 1), seeded)
        torch.testing.assert_close(warm[:, :6], warm_changed[:, :6])


def test_memory_gate_bias_spans_timescales_and_retains_long_horizon():
    settings = {**load_config()["world3d_world_model"], "layers": 2}
    dim = settings["dim"]
    memory = WorldModel(settings, 8, (1, 1, 1)).blocks[1].memory
    assert HIGH_MEMORY_TIMESCALE == (8.0, 64.0)
    torch.testing.assert_close(memory.low_gate.bias, _memory_gate_bias(dim, LOW_MEMORY_TIMESCALE))
    torch.testing.assert_close(memory.high_gate.bias, _memory_gate_bias(dim, HIGH_MEMORY_TIMESCALE))
    assert (memory.low_gate.bias[:-1] > memory.low_gate.bias[1:]).all()
    assert (memory.high_gate.bias[:-1] > memory.high_gate.bias[1:]).all()
    assert _memory_gate_bias(1, HIGH_MEMORY_TIMESCALE).shape == (1,)

    low_logits = memory.low_gate.bias.view(1, 1, 1, dim).expand(1, 7, 1, dim)
    low_retained = _memory_scan(low_logits, torch.zeros_like(low_logits), torch.ones(1, 1, dim))
    low_tau = torch.linspace(torch.tensor(LOW_MEMORY_TIMESCALE[0]).log(),
                              torch.tensor(LOW_MEMORY_TIMESCALE[1]).log(), dim).exp()
    torch.testing.assert_close(low_retained[0, -1, 0], (-7.0 / low_tau).exp(), atol=1e-5, rtol=1e-5)
    assert low_retained[0, -1, 0, -1].item() > 0.40

    high_logits = memory.high_gate.bias.view(1, 1, 1, dim).expand(1, 64, 1, dim)
    high_retained = _memory_scan(high_logits, torch.zeros_like(high_logits), torch.ones(1, 1, dim))
    high_tau = torch.linspace(torch.tensor(HIGH_MEMORY_TIMESCALE[0]).log(),
                               torch.tensor(HIGH_MEMORY_TIMESCALE[1]).log(), dim).exp()
    for step in (8, 16, 32, 64):
        torch.testing.assert_close(high_retained[0, step - 1, 0], (-float(step) / high_tau).exp(),
                                   atol=1e-4, rtol=1e-4)
    assert high_retained[0, 7, 0, 0].item() == pytest.approx(float(torch.tensor(-1.0).exp()), rel=1e-4)
    assert high_retained[0, 63, 0, -1].item() == pytest.approx(float(torch.tensor(-1.0).exp()), rel=1e-4)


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
    base_settings = load_config()["world3d_world_model"]
    history = torch.zeros(2, 8, 2, 1, 1, 1)
    history[:, :7, 0] = torch.tensor([1., 2.])[:, None, None, None, None]
    # 确保非零体素输入本身位于单位 RMS 流形上（channel 0 = sqrt(2), channel 1 = 0）。
    history[:, :7, 0] = history[:, :7, 0] * (2 ** 0.5) / torch.tensor([1., 2.])[:, None, None, None, None]
    assert noisy_history(history, 0, 12, base_settings) is history
    assert noisy_history(history, 3, 12, {**base_settings, "noise_max": 0.0}) is history

    # 1) rho=0 时的线性升幅与逐帧独立均匀采样 + 重归一化精确闭式检查。
    iid_settings = {**base_settings, "noise_ar_rho": 0.0}
    frame_u = torch.linspace(0.1, 0.8, 16, dtype=torch.float32).reshape(2, 8, 1, 1, 1, 1)
    unit_noise = torch.zeros_like(history)
    unit_noise[:, :, 1] = 1.0
    monkeypatch.setattr(torch, "rand", lambda size, device=None, dtype=None: (
        assert_shape(size, (2, 8, 1, 1, 1, 1)), frame_u.to(device=device, dtype=dtype))[1])
    monkeypatch.setattr(torch, "randn", lambda size, device=None, dtype=None: (
        assert_shape(size, history.shape), unit_noise.to(device=device, dtype=dtype))[1])

    def assert_shape(actual, expected):
        assert tuple(actual) == tuple(expected)

    for step, ceiling in [(1, 0.125), (2, 0.25), (3, 0.25)]:
        changed = noisy_history(history, step, 12, iid_settings)
        sigma = frame_u * ceiling
        expected_raw = history.clone()
        expected_raw[:, :7, 1] = sigma[:, :7, 0]
        expected = normalize_latent(expected_raw.movedim(2, -1)).movedim(-1, 2)
        torch.testing.assert_close(changed, expected, atol=1e-5, rtol=1e-5)
        rms = changed[:, :7].square().mean(dim=2).sqrt()
        torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-4, rtol=1e-4)
        assert not changed[:, -1].any()

    # 2) rho>0 时 AR(1) 递推与流形重归一化 + BF16 dtype 保持。
    rho = 0.7
    ar_settings = {**base_settings, "noise_ar_rho": rho}
    changed_ar = noisy_history(history.to(torch.bfloat16), 2, 12, ar_settings)
    assert changed_ar.dtype == torch.bfloat16
    assert not changed_ar[:, -1].any()
    ar_rms = changed_ar[:, :7].float().square().mean(dim=2).sqrt()
    torch.testing.assert_close(ar_rms, torch.ones_like(ar_rms), atol=2e-2, rtol=2e-2)

    ar_noise = []
    innovation = (1.0 - rho * rho) ** 0.5
    for t in range(8):
        ar_noise.append(unit_noise[:, 0] if t == 0 else rho * ar_noise[-1] + innovation * unit_noise[:, t])
    expected_ar_raw = history.clone()
    expected_ar_raw[:, :, 1] = torch.stack(ar_noise, dim=1)[:, :, 1] * (frame_u[:, :, 0] * 0.25) * (
        history.square().mean(dim=2, keepdim=True).sqrt()[:, :, 0])
    expected_ar = normalize_latent(expected_ar_raw.movedim(2, -1)).movedim(-1, 2).to(torch.bfloat16)
    torch.testing.assert_close(changed_ar, expected_ar)


def test_noisy_history_ar1_statistics(monkeypatch):
    settings = load_config()["world3d_world_model"]
    torch.manual_seed(0)
    history = torch.zeros(2048, 8, 64, 1, 1, 1)
    history[:, :, 0] = 8.0  # RMS = 1.0
    # 固定 sigma=0.2 以直接观测各帧 AR(1) 噪声统计量（仅验证通道 1..63 的正交噪声分量）。
    monkeypatch.setattr(torch, "rand", lambda size, device=None, dtype=None: torch.ones(size, device=device, dtype=dtype))
    for rho in (0.7, 0.0):
        out = noisy_history(history, 4, 12, {**settings, "noise_max": 0.2, "noise_ar_rho": rho})
        rms = out.square().mean(dim=2).sqrt()
        torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-4, rtol=1e-4)
        # 在正交方向（channels 1..63）上反推加入的相对噪声幅度（~0.2 * ar_noise / sqrt(1 + 0.2^2)）。
        eps = out[:, :, 1:, 0, 0, 0]
        per_frame_var = eps.var(dim=0, unbiased=False).mean(dim=-1)
        expected_var = (0.2 ** 2) / (1.0 + 0.2 ** 2)
        torch.testing.assert_close(per_frame_var, torch.full_like(per_frame_var, expected_var), rtol=0.1, atol=1e-3)
        lag1 = (eps[:, :-1] * eps[:, 1:]).mean(dim=(0, 2)) / eps[:, :-1].pow(2).mean(dim=(0, 2)).sqrt() / eps[:, 1:].pow(2).mean(dim=(0, 2)).sqrt()
        torch.testing.assert_close(lag1, torch.full_like(lag1, rho), atol=0.05, rtol=0)


@pytest.mark.parametrize("tbptt_steps", [4, 8, 16])
def test_rollout_supervises_every_step_and_detaches_at_tbptt_boundary(tbptt_steps):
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
    horizon = 17
    history = torch.zeros(1, 8, 1, 1, 1, 1)
    targets = torch.ones(1, horizon, 1, 1, 1, 1)
    actions = torch.zeros(1, horizon, 2, 7)
    actions[0, :, 0, 0] = torch.arange(1, horizon + 1)
    with pytest.raises(ValueError, match="动作序列的批大小和步数"):
        rollout(model, history, targets, torch.zeros(1, 8 + horizon, 2, 7), "fp32", horizon,
                tbptt_steps=tbptt_steps, dynamic_voxel_alpha=4.0)
    result, memory, final_history = rollout(model, history, targets, actions, "fp32", horizon,
                                            tbptt_steps=tbptt_steps, dynamic_voxel_alpha=4.0)
    expected_grad = [index % tbptt_steps != 0 for index in range(horizon)]
    assert model.history_grad == expected_grad
    assert model.memory_grad == [None, *expected_grad[1:]]
    coefficient = torch.arange(1, horizon + 1, dtype=torch.float32)
    residual = .1 * coefficient.cumsum(0) - 1
    torch.testing.assert_close(result[0], .5 * residual.square())
    torch.testing.assert_close(result[1], torch.full((horizon,), .5))
    local_gradient = torch.cat([chunk.cumsum(0) for chunk in coefficient.split(tbptt_steps)])
    torch.testing.assert_close(model.weight.grad, (residual * local_gradient).mean())
    assert not memory[0].requires_grad and not final_history.requires_grad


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
    totals, _, _ = rollout(model, history, targets, actions, "fp32", 4, tbptt_steps=2,
                           dynamic_voxel_alpha=4.0, teacher_forcing=True, augment=lambda x: x + 10)
    frames = torch.cat((history, targets), dim=1)
    for index, actual in enumerate(model.inputs):
        torch.testing.assert_close(actual, frames[:, index:index + 8] + 10)
    assert model.memory_grad == [None, False]
    residual = .1 * torch.tensor([1., 3., 6., 10.]) - 1
    torch.testing.assert_close(totals[0], .5 * residual.square())
    torch.testing.assert_close(totals[1], torch.tensor([18., 0., 0., 0.]))
    torch.testing.assert_close(model.weight.grad, (residual * torch.tensor([1., 3., 3., 7.])).mean())


@pytest.mark.parametrize(("alpha", "moving", "weight"), [(0., True, 1.), (4., True, 5.), (4., False, 1.)])
def test_dynamic_loss_weights_clean_voxel_changes_and_gradients(alpha, moving, weight):
    class Predictor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.prediction = torch.nn.Parameter(torch.tensor([0., .5, 0., .5]).reshape(1, 1, 2, 2, 1, 1))

        def forward_windows(self, history, actions, memory):
            assert (history == 10).all()
            return self.prediction, ()

    model = Predictor()
    history = torch.zeros(1, 8, 2, 2, 1, 1)
    targets = torch.zeros_like(history[:, :1])
    targets[:, :, :, 0] = float(moving)
    totals, _, _ = rollout(model, history, targets, torch.zeros(1, 1, 2, 7), "fp32", 1, tbptt_steps=1,
                           dynamic_voxel_alpha=alpha, teacher_forcing=True, augment=lambda frames: frames + 10)
    error = (weight * moving + .25) / (weight + 1) * .5
    baseline = weight * moving / (weight + 1) * .5
    torch.testing.assert_close(totals[:, 0], torch.tensor([error, baseline]))
    gradient = torch.tensor([-weight * moving, .5, -weight * moving, .5]) / (2 * (weight + 1))
    torch.testing.assert_close(model.prediction.grad.flatten(), gradient)


class _SyntheticStream:
    horizon = 16

    def __init__(self, runs):
        self.runs = runs
        self.reads = []

    def read_chunk(self, episode, start, steps, *, include_history=True):
        self.reads.append((episode, start, steps, include_history))
        first = start if include_history else start + 8
        frames = np.arange(first, start + 8 + steps, dtype=np.float32).reshape(-1, 1, 1, 1, 1)
        actions = np.zeros((steps, 2, 7), dtype=np.float32)
        actions[:, 0, 0] = np.arange(start + 7, start + 7 + steps)
        return frames, actions


class _StreamPredictor(torch.nn.Module):
    def forward_step(self, history, actions, memory):
        previous = history[:, -1]
        age = torch.zeros_like(previous) if memory is None else memory[0]
        prediction = previous + actions[:, 0, :1].reshape(-1, 1, 1, 1, 1) * .01 + age * .002
        return prediction, (age + 1,)


def test_four_chunk_stream_matches_continuous_rollout_then_resets_at_tail_and_gaps():
    class TwoVoxelStream(_SyntheticStream):
        def read_chunk(self, *args, **kwargs):
            frames, actions = super().read_chunk(*args, **kwargs)
            return np.concatenate((frames, np.zeros_like(frames)), axis=2), actions

    dataset = TwoVoxelStream([(0, 0, 65), (0, 90, 17)])
    schedule = StreamSchedule(dataset.runs, dataset.horizon, 2, chunks_per_stream=4)
    model = _StreamPredictor()
    active, losses = {}, {}
    for group in schedule.groups(7):
        reports, active = stream_group(model, dataset, group, active, 1, torch.device("cpu"), "fp32", 8,
                                       teacher_forcing=False, dynamic_voxel_alpha=4.0)
        for (chunk,), totals in reports:
            losses[chunk.start] = totals
    assert active == {}
    assert sorted(dataset.reads) == [(0, 0, 16, True), (0, 16, 16, False), (0, 32, 16, False),
                                     (0, 48, 16, False), (0, 64, 1, True), (0, 90, 16, True),
                                     (0, 106, 1, False)]
    for start, length, blocks in [(0, 64, (0, 16, 32, 48)), (64, 1, (64,)), (90, 17, (90, 106))]:
        frames, actions = (torch.from_numpy(value[None]) for value in dataset.read_chunk(0, start, length))
        expected, _, _ = rollout(model, frames[:, :8], frames[:, 8:], actions, "fp32", tbptt_steps=8,
                                 dynamic_voxel_alpha=4.0)
        torch.testing.assert_close(torch.cat([losses[block] for block in blocks], dim=1), expected)


@pytest.mark.parametrize("horizon", (8, 16))
def test_training_streams_overlap_and_keep_separate_rollout_state(horizon):
    dataset = _SyntheticStream([(0, 0, 70), (0, 90, 17)])
    schedule = StreamSchedule(dataset.runs, horizon, 2, chunks_per_stream=4,
                              start_stride=engine.TRAINING_START_STRIDE)
    device = torch.device("cpu")
    model = _StreamPredictor()
    active, start_steps = {}, {}
    for group in schedule.groups(7):
        _, active = stream_group(model, dataset, group, active, 1, device, "fp32", 8,
                                 teacher_forcing=False, dynamic_voxel_alpha=4.0)
        for lane, chunk in group.items():
            if not chunk.age:
                start_steps[chunk.start] = chunk.steps
            if chunk.continues:
                memory, _, baseline, _ = active[lane]
                assert memory[0].item() == chunk.age + chunk.steps
                assert baseline.item() == chunk.start - chunk.age + 7
    assert sorted(start_steps) == [*range(0, 70, 4), *range(90, 107, 4)]
    assert [start_steps[start] for start in (0, 4, 8)] == [horizon] * 3
    assert start_steps[68] == 2 and start_steps[106] == 1
    assert active == {}
    assert all(start + steps <= (70 if start < 90 else 107) for _, start, steps, _ in dataset.reads)
    histories = [start for _, start, _, include_history in dataset.reads if include_history]
    assert sorted(histories) == sorted(start_steps)
    for start in (0, 4, 8):
        frames, actions = dataset.read_chunk(0, start, horizon)
        np.testing.assert_array_equal(frames[:9].reshape(-1), np.arange(start, start + 9))
        np.testing.assert_array_equal(actions[:, 0, 0], np.arange(start + 7, start + 7 + horizon))


def test_long_evaluation_reports_only_available_contiguous_steps():
    dataset = _SyntheticStream([(0, 0, 70), (0, 90, 55), (1, 0, 32), (2, 0, 16), (3, 0, 15)])
    settings = load_config()["world3d_world_model"]
    model = _StreamPredictor()
    metrics = _evaluate_long(model, dataset, 2, torch.device("cpu"), "fp32", settings)
    assert {step: row["count"] for step, row in metrics.items()} == {"16": 3, "32": 2, "64": 1}
    for step, row in metrics.items():
        assert row["copy_last"] == .5 * int(step) ** 2
        assert np.isfinite(row["loss"])
    assert not any(start >= 90 or episode == 3 for episode, start, *_ in dataset.reads)
    assert sum(steps for episode, _, steps, _ in dataset.reads if episode == 0) == 64


def test_stage2_open_loop_sampling_and_feedback():
    dataset = _SyntheticStream([(0, 0, 12), (0, 30, 38), (1, 100, 40), (2, 0, 15)])
    settings = load_config()["world3d_world_model"]
    device = torch.device("cpu")
    run = DistributedRun(device)
    schedule = engine._stage2_validation_schedule(dataset, settings, run)
    sharded = engine._stage2_validation_schedule(dataset, settings, DistributedRun(device, size=3))
    windows = sorted(window for lane in schedule.lanes for window in lane)
    assert windows == sorted(window for lane in sharded.lanes for window in lane)
    assert len(windows) == len(set(windows)) == 32
    assert all(30 <= start <= 52 if episode == 0 else episode == 1 and 100 <= start <= 124
               for episode, start, _ in windows)

    rng = torch.get_rng_state()
    report = engine._evaluate_schedule(_StreamPredictor(), dataset, schedule, 2, device, "fp32", settings,
                                       run, teacher_forcing=False)
    assert torch.equal(rng, torch.get_rng_state())
    assert sorted(dataset.reads) == [(episode, start, 16, True) for episode, start, _ in windows]
    assert report["per_step_counts"] == [32] * 16
    ages = np.arange(16)
    increments = [(start + 7 + ages) * .01 + ages * .002 for _, start, _ in windows]
    steps = ages + 1
    losses = .5 * np.mean((np.cumsum(increments, axis=1) - steps) ** 2, axis=0)
    np.testing.assert_allclose(report["per_step"], losses, rtol=1e-5)
    assert report["loss"] == pytest.approx(losses.mean(), rel=1e-5)
    assert report["copy_last_per_step"] == (.5 * steps**2).tolist()


@pytest.mark.parametrize("runs", [[], [(0, 0, 15), (0, 30, 15)]])
def test_stage2_open_loop_skips_missing_full_windows(runs):
    dataset = _SyntheticStream(runs)
    settings = load_config()["world3d_world_model"]
    device = torch.device("cpu")
    run = DistributedRun(device)
    schedule = engine._stage2_validation_schedule(dataset, settings, run)
    assert engine._evaluate_schedule(_StreamPredictor(), dataset, schedule, 2, device, "fp32", settings,
                                     run, teacher_forcing=False) is None
    assert dataset.reads == []


def test_precision_tail_and_batch_choice():
    settings = load_config()["world3d_world_model"]
    cuda, cpu = SimpleNamespace(type="cuda"), SimpleNamespace(type="cpu")
    assert [epoch_precision(settings, 4, epoch, cuda) for epoch in (95, 96, 99)] == ["bf16", "fp32", "fp32"]
    assert epoch_precision(settings, 3, 99, cuda) == "bf16"
    assert epoch_precision(settings, 3, 0, cpu) == "fp32"
    assert stage_microbatch({**settings, "batch_size": 4, "accumulation_steps": 4}, "bf16", cuda) == 4
    assert stage_microbatch({**settings, "batch_size": 4, "accumulation_steps": 4}, "fp32", cuda) == 2
    assert stage_microbatch({**settings, "batch_size": 2, "accumulation_steps": 4}, "fp32", cuda) == 1
    assert stage_microbatch({**settings, "batch_size": 1, "accumulation_steps": 4}, "fp32", cuda) == 1
    assert stage_microbatch({**settings, "batch_size": 5, "accumulation_steps": 1}, "fp32", cuda) == 1
    assert stage_microbatch({**settings, "batch_size": 5, "accumulation_steps": 2}, "fp32", cuda) == 2
    assert stage_microbatch({**settings, "batch_size": 4, "precision": "fp32"}, "fp32", cuda) == 4
    assert stage_microbatch({**settings, "batch_size": 4}, "fp32", cpu) == 4
    with pytest.raises(ValueError, match="未知配置字段"):
        load_config(overrides={"world3d_world_model": {"adaptive_batch": True}})


@pytest.mark.parametrize("steps", [0, -1, True, 17.0])
def test_config_rejects_invalid_stage4_horizon(steps):
    with pytest.raises(ValueError, match="stage4_rollout_steps"):
        load_config(overrides={"world3d_world_model": {"stage4_rollout_steps": steps}})


@pytest.mark.parametrize(("key", "value"), [("tbptt_steps", 0), ("stream_chunks", True),
                                            ("activation_checkpointing", 1), ("dynamic_voxel_alpha", -1),
                                            ("dynamic_voxel_alpha", True), ("dynamic_voxel_alpha", float("inf")),
                                            ("dynamic_voxel_alpha", float("nan"))])
def test_config_rejects_invalid_stream_settings(key, value):
    with pytest.raises(ValueError, match=key):
        load_config(overrides={"world3d_world_model": {key: value}})


@pytest.mark.parametrize(("key", "value"), [
    ("dim", 383), ("dim", 84), ("heads", 0), ("heads", True), ("film_hidden", 0),
    ("ffn_mult", True), ("ffn_mult", 0.001), ("ffn_mult", float("inf")), ("ffn_mult", float("nan")),
    ("no_rope_heads", -1), ("no_rope_heads", 12),
    ("rope_base", 100.0), ("rope_base", [32.0, 16.0, 4.0]), ("rope_base", [32.0, 16.0, 16.0, 1.0]),
    ("rope_base", [32.0, 16.0, 16.0, True]), ("rope_base", [32.0, 16.0, float("inf"), 4.0]),
    ("rope_base", [32.0, 16.0, float("nan"), 4.0]),
])
def test_config_rejects_invalid_predictor_architecture(key, value):
    with pytest.raises(ValueError, match=key):
        load_config(overrides={"world3d_world_model": {key: value}})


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


def _archive(path, settings, seed, sparse=False, gap=None, *, frames=28):
    description = {"task": {"workspace": [[0, 0, 0], [1, 1, 1]]}}
    attributes = {"pipeline": "world3d", "task": "cloth", "seed": seed, "bundle_id": f"{seed:064x}"}
    xyz = np.array([[.1, .1, .1], [.13, .14, .15], [.52, .52, .52]], np.float32)
    with ArrayArchiveWriter(path, settings, description, attributes) as writer:
        for frame in range(frames):
            terminal = frame == frames - 1
            action_valid = frame >= 6 and not terminal and (gap, frame) != ("action", 14)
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


def test_prepare_cache_and_train_four_stages(tmp_path, monkeypatch):
    from src.training.world3d.world_model import latent_residency

    monkeypatch.setattr(latent_residency, "_available_ram", lambda: 10**8)
    config = load_config()
    data = tmp_path / "data"
    data.mkdir()
    for seed in range(3):
        _archive(data / f"{seed}.h5", config["storage"]["numeric_export"], seed, sparse=seed == 2)
    autoencoder = {**config["world3d_encoder_decoder"], "grid_size": [16, 8, 8]}
    checkpoint = tmp_path / "encoder.pt"
    encoder = PointCloudAutoencoder(autoencoder)
    torch.save({"kind": "world3d_encoder_decoder", "version": ENCODER_VERSION, "settings": autoencoder,
                "model": encoder.state_dict()}, checkpoint)
    architecture = {"dim": 48, "heads": 3, "ffn_mult": 1.5, "film_hidden": 24, "no_rope_heads": 2}
    settings = {**config["world3d_world_model"], **architecture, "device": "cpu", "layers": 2, "epochs": 1,
                "batch_size": 2, "accumulation_steps": 1, "data": str(data),
                "encoder_checkpoint": str(checkpoint), "cache": str(tmp_path / "cache")}
    root = Path(settings["cache"])
    latent_shape = (autoencoder["latent_channels"], *encoder.sizes[-1])
    legacy_encoder = {"sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(), "grid_size": [2, 1, 1],
                      "latent_channels": latent_shape[0], "device": "cpu", "torch": str(torch.__version__),
                      "encoding_revision": 4}
    legacy_entry, _, _ = cache_episode(root, cloud_episodes(data / "0.h5")[0], legacy_encoder, 4,
                                       lambda clouds: np.ones((len(clouds), *latent_shape), dtype=np.float32))
    legacy_path = publish_manifest(root, legacy_encoder, [legacy_entry])
    prepared = prepare(settings)
    assert prepared["episodes"] == 2 and prepared["reused"] == 0 and len(prepared["skipped"]) == 1
    assert prepared["windows_by_stage"] == [26, 26, 26, 10]
    reused = prepare({**settings, "stage4_rollout_steps": 17, "dim": 96})
    assert reused["reused"] == 2 and reused["manifest"] == prepared["manifest"]
    assert not prepared["packed_reused"] and reused["packed_reused"]
    assert reused["windows_by_stage"] == [26, 26, 26, 8]
    path, manifest = load_manifest(prepared["manifest"])
    assert manifest["version"] == 4 and manifest["encoder"]["latent_channels"] == 96
    assert manifest["encoder"]["encoding_revision"] == 6
    assert legacy_entry["shard"] not in {entry["shard"] for entry in manifest["episodes"]}
    _, legacy_manifest = load_manifest(legacy_path)
    with LatentWindows(root, legacy_manifest["episodes"], 1, latent_shape) as windows:
        assert (windows[0][0] == 1).all()
    assert all(Path(entry["file"]).parts[0] == "v4" for entry in manifest["episodes"])
    with LatentWindows(path.parent, manifest["episodes"][:1], 4, latent_shape) as windows:
        bounds = [[0, 0, 0], [1, 1, 1]]
        np.testing.assert_allclose(windows[0][1][0], action_conditions(_command(6), _command(7), bounds))
        frames, conditions = windows[len(windows) - 1]
        assert frames.shape == (24, *latent_shape) and conditions.shape == (16, 2, 7)
        assert frames.dtype == np.float32
        np.testing.assert_allclose(np.mean(frames**2, axis=1), 1., atol=5e-3, rtol=0)
        np.testing.assert_allclose(conditions[0], action_conditions(_command(10), _command(11), bounds))
        np.testing.assert_allclose(conditions[-1], action_conditions(_command(25), _command(26), bounds))
        assert windows.runs == [(0, 0, 20)]
        tail, tail_actions = windows.read_chunk(0, 16, 4, include_history=False)
        np.testing.assert_allclose(tail, frames[-4:])
        np.testing.assert_allclose(tail_actions, conditions[-4:])
    with LatentWindows(path.parent, manifest["episodes"][:1], 4, latent_shape,
                       settings={**settings, "stage4_rollout_steps": 17}) as windows:
        frames, actions = windows[len(windows) - 1]
        assert len(windows) == 4 and frames.shape[0] == 25 and actions.shape[0] == 17
        np.testing.assert_allclose(actions[-1], action_conditions(_command(25), _command(26), bounds))
    settings.update(manifest=prepared["manifest"], output=str(tmp_path / "stage1"), max_steps=1)
    with pytest.raises(ValueError, match="encoding_revision: 6.*prepare-3dws-world-model"):
        train({**settings, "manifest": str(legacy_path)}, 1)
    Path(prepared["packed_cache"]).rename(tmp_path / "packed-before-training")
    first = train(settings, 1)
    assert not first["latent_io"]["reused"]
    assert first["train_windows"] == 9
    assert first["validation_windows"] == 3 and len(first["validation"]["per_step"]) == 8
    assert first["validation"]["per_step_counts"] == [3] * 4 + [2] * 4

    old_schedule_checkpoint = tmp_path / "old-schedule.pt"
    old_schedule = torch.load(first["checkpoint"], weights_only=True)
    assert old_schedule.pop("training_start_stride") == 4
    torch.save(old_schedule, old_schedule_checkpoint)
    assert load_model(old_schedule_checkpoint, "cpu").encoder_sha256 == manifest["encoder"]["sha256"]
    with pytest.raises(ValueError, match="训练流起点步长"):
        train(settings, 1, resume=old_schedule_checkpoint)

    second = {**settings, "output": str(tmp_path / "stage2"), "max_steps": 2}
    with pytest.raises(ValueError, match="阶段迁移要求.*同架构"):
        train({**second, "no_rope_heads": 1}, 2, init_from=first["checkpoint"])
    interrupted = train({**second, "latent_residency": "mmap"}, 2, init_from=first["checkpoint"])
    assert interrupted["train_windows"] == 9
    assert interrupted["latent_io"]["residency"] == "mmap"
    state = torch.load(interrupted["checkpoint"], weights_only=True)
    streams = state["ranks"][0]["streams"]
    assert streams and all(stream[1:] == (None, None, None) for stream in streams.values())
    with pytest.raises(ValueError, match="续训要求.*模型"):
        train({**second, "no_rope_heads": 1}, 2, resume="latest")
    continued = train({**second, "max_steps": 4}, 2, resume="latest")
    assert continued["latent_io"]["residency"] == "ram"
    baseline = train({**second, "output": str(tmp_path / "baseline"), "max_steps": 4},
                     2, init_from=old_schedule_checkpoint)
    a, b = (torch.load(run["checkpoint"], weights_only=True) for run in (continued, baseline))
    assert a["version"] == b["version"] == 16
    assert {key: a["settings"][key] for key in architecture} == architecture
    assert a["progress"]["history"][-1] == b["progress"]["history"][-1]
    assert a["progress"]["totals"] == b["progress"]["totals"]
    assert torch.equal(a["ranks"][0]["cpu_rng"], b["ranks"][0]["cpu_rng"])
    assert all(torch.equal(a["model"][key], b["model"][key]) for key in a["model"])
    assert all(torch.equal(a["online_model"][key], b["online_model"][key]) for key in a["online_model"])
    assert a["scheduler"] == b["scheduler"]
    assert {int(value["step"]) for value in a["optimizer"]["state"].values()} == {4}

    legacy_checkpoint = tmp_path / "legacy-v15.pt"
    legacy_state = torch.load(first["checkpoint"], weights_only=True)
    legacy_state["version"] = 15
    legacy_state["encoder"] = legacy_encoder
    del legacy_state["settings"]["dynamic_voxel_alpha"]
    torch.save(legacy_state, legacy_checkpoint)
    assert load_model(legacy_checkpoint, "cpu").encoder_sha256 == legacy_encoder["sha256"]
    with pytest.raises(ValueError, match="精确续训需要 v16"):
        train(settings, 1, resume=legacy_checkpoint)
    with pytest.raises(ValueError, match="阶段迁移需要 v16"):
        train(second, 2, init_from=legacy_checkpoint)

    legacy_single_group = tmp_path / "single-group.pt"
    single_state = torch.load(continued["checkpoint"], weights_only=True)
    single_state["optimizer"]["param_groups"] = [single_state["optimizer"]["param_groups"][0]]
    torch.save(single_state, legacy_single_group)
    with pytest.raises(ValueError, match="优化器参数组"):
        train({**second, "output": str(tmp_path / "resume-single-group")}, 2, resume=legacy_single_group)
    third_settings = {**settings, "output": str(tmp_path / "stage3")}
    partial = train(third_settings, 3, init_from=continued["checkpoint"])
    assert partial["train_windows"] == 9
    state = torch.load(partial["checkpoint"], weights_only=True)
    streams = state["ranks"][0]["streams"]
    assert streams
    for _, history, baseline, previous_target in streams.values():
        assert history.shape == (8, *latent_shape)
        assert baseline.shape == previous_target.shape == latent_shape
        assert not torch.equal(previous_target, baseline)
    assert state["optimizer"]["param_groups"][0]["initial_lr"] == pytest.approx(1.5e-4)
    third = train({**third_settings, "max_steps": 0}, 3, resume="latest")
    third_baseline = train({**third_settings, "output": str(tmp_path / "stage3-baseline"), "max_steps": 0},
                           3, init_from=continued["checkpoint"])
    a, b = (torch.load(run["checkpoint"], weights_only=True) for run in (third, third_baseline))
    assert a["progress"]["history"][-1] == b["progress"]["history"][-1]
    assert a["ranks"][0]["streams"] == b["ranks"][0]["streams"] == {}
    assert torch.equal(a["ranks"][0]["cpu_rng"], b["ranks"][0]["cpu_rng"])
    assert all(torch.equal(a["model"][key], b["model"][key]) for key in a["model"])
    for key, expected in b["optimizer"]["state"].items():
        assert all(torch.equal(a["optimizer"]["state"][key][name], value) for name, value in expected.items())
    fourth_settings = {**settings, "output": str(tmp_path / "stage4"), "epochs": 2,
                       "fp32_epochs": [0, 0, 0, 1], "fp32_ema_decay": .2}
    caps = []
    update_ema = engine.EMA.update

    def track_ema(ema, model, *, max_decay=1.0):
        caps.append(max_decay)
        update_ema(ema, model, max_decay=max_decay)

    with monkeypatch.context() as patch:
        patch.setattr(engine.EMA, "update", track_ema)
        interrupted = train({**fourth_settings, "max_steps": 4}, 4, init_from=third["checkpoint"])
        assert interrupted["train_windows"] == 6
        assert interrupted["epoch"] == 1 and caps == [1.0, 1.0, 1.0, .2]
        for override in ({"min_lr_ratio": 0.0}, {"fp32_ema_decay": .3}, {"dynamic_voxel_alpha": 0.0}):
            with pytest.raises(ValueError, match="续训要求.*训练日程"):
                train({**fourth_settings, **override}, 4, resume="latest")
        fourth = train({**fourth_settings, "max_steps": 0}, 4, resume="latest")
        assert caps == [1.0, 1.0, 1.0, .2, .2, .2]

    fourth_baseline = train({**fourth_settings, "output": str(tmp_path / "stage4-baseline"), "max_steps": 0},
                            4, init_from=third["checkpoint"])
    state = torch.load(fourth["checkpoint"], weights_only=True)
    baseline = torch.load(fourth_baseline["checkpoint"], weights_only=True)
    for key in ("online_model", "model", "optimizer", "scheduler", "ranks"):
        torch.testing.assert_close(state[key], baseline[key], rtol=0, atol=0)
    completed_rows = [row for row in state["progress"]["history"] if not row.get("partial")]
    assert completed_rows == baseline["progress"]["history"]
    assert len(completed_rows) == 2
    assert all(row["long_validation"].keys() == {"16", "32", "64"} for row in completed_rows)
    assert state["optimizer"]["param_groups"][0]["initial_lr"] == pytest.approx(7.5e-5)
    assert state["optimizer"]["param_groups"][0]["lr"] == pytest.approx(3.75e-6)
    assert state["settings"]["min_lr_ratio"] == .05 and state["settings"]["fp32_ema_decay"] == .2

    legacy_settings = {**fourth_settings, "output": str(tmp_path / "stage4-legacy"),
                       "min_lr_ratio": 0.0, "fp32_ema_decay": 1.0}
    legacy = train(legacy_settings, 4, init_from=third["checkpoint"])
    legacy_state = torch.load(legacy["checkpoint"], weights_only=True)
    assert {"min_lr_ratio", "fp32_ema_decay"}.isdisjoint(legacy_state["settings"])
    assert train({**legacy_settings, "max_steps": 2}, 4, resume="latest")["step"] == 2
    assert len(third["validation"]["per_step"]) == 8 and len(fourth["validation"]["per_step"]) == 16
    long = {**settings, "output": str(tmp_path / "stage4-long"), "stage4_rollout_steps": 17}
    longer = train(long, 4, init_from=third["checkpoint"])
    assert len(longer["validation"]["per_step"]) == 17
    with pytest.raises(ValueError, match="续训.*步数"):
        train({**long, "stage4_rollout_steps": 16, "max_steps": 2}, 4, resume="latest")
    with pytest.raises(ValueError, match="21 步窗口"):
        train({**long, "stage4_rollout_steps": 21}, 4, init_from=third["checkpoint"])
    model = load_model(fourth["checkpoint"], "cpu")
    assert model.encoder_sha256 == manifest["encoder"]["sha256"]
    prediction, memory = model.forward_step(torch.zeros(1, 8, *latent_shape), torch.zeros(1, 2, 7))
    assert prediction.shape == (1, *latent_shape)
    assert prediction.isfinite().all()
    assert memory[0].shape == (1, 2, architecture["dim"])
    assert Path(fourth["checkpoint"]).with_name("metrics.jsonl").is_file()

    checkpoint = tmp_path / "different-encoder.pt"
    with torch.no_grad():
        encoder.latent.bias.add_(.1)
    torch.save({"kind": "world3d_encoder_decoder", "version": ENCODER_VERSION, "settings": autoencoder,
                "model": encoder.state_dict()}, checkpoint)
    different = prepare({**settings, "encoder_checkpoint": str(checkpoint)})
    assert different["manifest"] != prepared["manifest"] and different["reused"] == 0


def test_stream_non_overlapping_and_periodic_validation(tmp_path, monkeypatch):
    from src.training.world3d.world_model import latent_residency

    monkeypatch.setattr(latent_residency, "_available_ram", lambda: 10**8)
    # 1) 验证 non_overlapping=True 时任意两段流含 8 帧历史在内的完整帧范围零交叠。
    schedule = StreamSchedule([(0, 0, 120)], horizon=8, lanes=4, chunks_per_stream=4, non_overlapping=True)
    intervals = []
    for lane in schedule.lanes:
        for episode, start, length in lane:
            intervals.append((start, start + 8 + length))
    intervals.sort()
    for (_, stop), (next_start, _) in zip(intervals, intervals[1:], strict=False):
        assert stop <= next_start
    # 同流内部各块仍然连续前进。
    for group in schedule.groups(0):
        for chunk in group.values():
            assert chunk.steps <= 8

    # 2) 验证 validate_every=1 轮内周期验证可原子更新 best.pt 且 metrics.jsonl 无重复 step。
    config = load_config()
    data = tmp_path / "data"
    data.mkdir()
    for seed in range(3):
        _archive(data / f"{seed}.h5", config["storage"]["numeric_export"], seed, sparse=False)
    autoencoder = {**config["world3d_encoder_decoder"], "grid_size": [8, 8, 8]}
    checkpoint = tmp_path / "encoder.pt"
    torch.save({"kind": "world3d_encoder_decoder", "version": ENCODER_VERSION, "settings": autoencoder,
                "model": PointCloudAutoencoder(autoencoder).state_dict()}, checkpoint)
    settings = {**config["world3d_world_model"], "dim": 48, "heads": 3, "ffn_mult": 1.5, "film_hidden": 24,
                "no_rope_heads": 2, "device": "cpu", "layers": 2, "epochs": 1, "batch_size": 1,
                "accumulation_steps": 1, "data": str(data), "encoder_checkpoint": str(checkpoint),
                "cache": str(tmp_path / "cache"), "validate_every": 1,
                "ema_decay": 0, "output": str(tmp_path / "run")}
    settings["manifest"] = prepare(settings)["manifest"]
    step_reports = []
    train_epoch = engine._train_epoch

    def track_step_reports(*args, **kwargs):
        for state in train_epoch(*args, **kwargs):
            step_reports.append(engine._report(*state[2:]))
            yield state

    monkeypatch.setattr(engine, "_train_epoch", track_step_reports)
    result = train(settings, 1)
    assert result["best_checkpoint"] is not None and Path(result["best_checkpoint"]).is_file()
    assert result["compiled"] is False and result["flex_attention"] is False
    import json
    rows = [json.loads(line) for line in (Path(settings["output"]) / "metrics.jsonl").read_text().splitlines()]
    steps = [row["step"] for row in rows]
    assert len(steps) == len(set(steps)) == result["step"]
    assert rows[-1].get("partial", False) is False
    assert [row["train"] for row in rows[:-1]] == step_reports[:-1]
    epoch_weights = Path(settings["output"]) / "epoch_000001.pt"
    assert {"optimizer", "ranks", "online_model"}.isdisjoint(torch.load(epoch_weights, weights_only=True))
    with pytest.raises(ValueError, match="完整训练检查点"):
        train(settings, 1, resume=epoch_weights)

    # 教师强制偏好第一轮，开环偏好第二轮，轮内周期验证同步执行开环并可更新 best.pt。
    partial_scores = [0.0] * (result["step"] - 1)
    clean_scores = iter([*partial_scores, .1, *partial_scores, .2])
    open_scores = iter([.7, *([.8] * (result["step"] - 2)), .6, *([.8] * (result["step"] - 1)), .4])
    evaluate, evaluate_schedule = engine._evaluate, engine._evaluate_schedule

    def clean_report(*args, **kwargs):
        return {**evaluate(*args, **kwargs), "loss": next(clean_scores)}

    def open_report(*args, teacher_forcing, **kwargs):
        report = evaluate_schedule(*args, teacher_forcing=teacher_forcing, **kwargs)
        return report if teacher_forcing else {**report, "loss": next(open_scores)}

    monkeypatch.setattr(engine, "_evaluate", clean_report)
    monkeypatch.setattr(engine, "_evaluate_schedule", open_report)
    stage2 = {**settings, "output": str(tmp_path / "stage2"), "epochs": 2, "checkpoint_every_epochs": 3}
    partial = train({**stage2, "max_steps": 1}, 2, init_from=epoch_weights)
    assert partial["validation"]["loss"] == 0.0 and partial["validation_open_loop"]["loss"] == .7
    best = torch.load(partial["best_checkpoint"], weights_only=True)
    assert best["progress"]["best_score"] == .7 and best["metrics"]["partial"] is True
    completed = train(stage2, 2, resume="latest")
    best = torch.load(completed["best_checkpoint"], weights_only=True)
    assert best["progress"]["best_score"] == .4
    assert best["progress"]["best_step"] == completed["step"]
    rows = [json.loads(line) for line in (Path(stage2["output"]) / "metrics.jsonl").read_text().splitlines()]
    assert [row["validation"]["loss"] for row in rows if not row.get("partial")] == [.1, .2]
    assert [row["validation_open_loop"]["loss"] for row in rows if not row.get("partial")] == [.6, .4]
    assert all("validation_open_loop" in row for row in rows)
    assert [row["validation_open_loop"]["loss"] for row in rows if row.get("partial")][0] == .7
    assert len({row["step"] for row in rows}) == len(rows)
    assert [path.name for path in Path(stage2["output"]).glob("epoch_*.pt")] == ["epoch_000002.pt"]


def test_compile_helper_local_backward_and_flex_attention_routing(monkeypatch):
    from src.model.world3d.world_model import model as wm_model
    from src.training.compile import resolve_compile
    from src.training.distributed import DistributedRun, LocalBackward

    assert resolve_compile(False, torch.device("cuda")) is False
    assert resolve_compile("auto", torch.device("cpu")) is False
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object() if name == "triton" else None)
    assert resolve_compile("auto", torch.device("cuda")) is True

    settings = {**load_config()["world3d_world_model"], "layers": 2, "dim": 48, "heads": 3, "no_rope_heads": 1}
    model = WorldModel(settings, 8, (1, 1, 1))
    # head_dim=16 在 CPU 上也应安全回退 SDPA。
    assert model.prepare_flex_attention(torch.device("cpu")) is False
    # 非 2 的幂次或超出 [16, 256] 范围的 head_dim 即使在 CUDA 下也安全回退。
    odd_settings = {**load_config()["world3d_world_model"], "layers": 2, "dim": 40, "heads": 2, "no_rope_heads": 0}
    odd_model = WorldModel(odd_settings, 8, (1, 1, 1))
    assert odd_model.prepare_flex_attention(torch.device("cuda")) is False
    wide_settings = {**load_config()["world3d_world_model"], "layers": 2, "dim": 512, "heads": 1, "no_rope_heads": 0}
    wide_model = WorldModel(wide_settings, 8, (1, 1, 1))
    assert wide_model.prepare_flex_attention(torch.device("cuda")) is False

    # 真实 BlockMask 与 flex_attention 输出应与显式块因果掩码 SDPA 一致。
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention as eager_flex

    voxels = 2
    seq_len = 9 * voxels
    block_mask = create_block_mask(
        lambda _b, _h, q_idx, kv_idx: (q_idx // voxels) >= (kv_idx // voxels),
        B=None, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device="cpu", _compile=False,
    )
    frame_index = torch.arange(seq_len) // voxels
    dense_mask = frame_index[:, None] >= frame_index[None, :]
    q_cmp = torch.randn(2, 4, seq_len, 16)
    k_cmp = torch.randn(2, 4, seq_len, 16)
    v_cmp = torch.randn(2, 4, seq_len, 16)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="flex_attention called without torch.compile", category=UserWarning)
        flex_out = eager_flex(q_cmp, k_cmp, v_cmp, block_mask=block_mask)
    sdpa_out = torch.nn.functional.scaled_dot_product_attention(q_cmp, k_cmp, v_cmp, attn_mask=dense_mask)
    torch.testing.assert_close(flex_out, sdpa_out, rtol=1e-5, atol=1e-5)

    # _compiled_flex_attention 缓存唯一可调用对象，且 BlockMask 分支正确路由。
    assert wm_model._compiled_flex_attention() is wm_model._compiled_flex_attention()

    # 当 mask 为 BlockMask 实例时 SpaceTimeAttention 应走 flex_attention 分支。
    class FakeBlockMask:
        pass

    called = []
    monkeypatch.setattr(wm_model, "BlockMask", FakeBlockMask)
    monkeypatch.setattr(wm_model, "flex_attention", lambda q, k, v, block_mask: (called.append(block_mask), v)[1])
    tokens = torch.zeros(1, 9, 1, 48)
    fake_mask = FakeBlockMask()
    model.blocks[0].attention(tokens, (model.rotary_cos, model.rotary_sin), fake_mask)
    assert called == [fake_mask]

    # LocalBackward 绑定自定义编译方法不污染 model.state_dict。
    keys_before = list(model.state_dict().keys())
    invoked = []
    forward = LocalBackward(model, DistributedRun(torch.device("cpu")),
                            methods={"forward_step": lambda *a, **kw: (invoked.append(True), model.forward_step(*a, **kw))[1]})
    out, _ = forward("forward_step", torch.zeros(1, 8, 8, 1, 1, 1), torch.zeros(1, 2, 7))
    assert invoked == [True] and out.shape == (1, 8, 1, 1, 1)
    assert list(model.state_dict().keys()) == keys_before


def test_qk_norm_preserves_rope_shift_invariance_and_scale_invariance():
    from src.model.world3d.world_model.model import _rotate

    settings = {**load_config()["world3d_world_model"], "layers": 1}
    model = WorldModel(settings, 8, (6, 6, 3))
    attention = model.blocks[0].attention
    with torch.no_grad():
        attention.q_norm.weight.copy_(torch.linspace(0.5, 1.5, attention.head_dim))
        attention.k_norm.weight.copy_(torch.linspace(1.5, 0.5, attention.head_dim))
    q_raw = torch.randn(1, 2, 12, attention.head_dim)
    torch.testing.assert_close(attention.q_norm(q_raw * 5.0), attention.q_norm(q_raw), rtol=1e-4, atol=1e-4)

    # 相同内容特征在整体平移 (ΔT, ΔX, ΔY, ΔZ) 后，先 QK-Norm 再 RoPE 应严格保持内积不变。
    feat_a = torch.randn(attention.head_dim)
    feat_b = torch.randn(attention.head_dim)
    q_vec = attention.q_norm(feat_a[None, None, None])[0, 0, 0]
    k_vec = attention.k_norm(feat_b[None, None, None])[0, 0, 0]
    coords = torch.tensor([[1, 1, 2, 0], [3, 4, 3, 1], [4, 2, 3, 1], [6, 5, 4, 2]])
    phase = _phase(coords, attention.head_dim // 8, settings["rope_base"])
    cos, sin = phase.cos(), phase.sin()
    q_rot = _rotate(q_vec.expand(4, -1), cos, sin)
    k_rot = _rotate(k_vec.expand(4, -1), cos, sin)
    dot_first = (q_rot[0] * k_rot[1]).sum()
    dot_shifted = (q_rot[2] * k_rot[3]).sum()
    torch.testing.assert_close(dot_first, dot_shifted, rtol=1e-5, atol=1e-5)


def test_4d_rope_per_axis_bases_balance_band_utilization():
    settings = load_config()["world3d_world_model"]
    assert settings["rope_base"] == [32.0, 16.0, 16.0, 4.0]
    spans = torch.tensor([9, 6, 6, 3])
    max_coords = torch.diag(spans - 1)
    pairs_per_axis = (settings["dim"] // settings["heads"]) // 8
    phase = _phase(max_coords, pairs_per_axis, settings["rope_base"])
    lowest_band_angles = [phase[axis, axis * pairs_per_axis + (pairs_per_axis - 1)].item() for axis in range(4)]
    assert all(angle >= 0.5 for angle in lowest_band_angles)
    assert lowest_band_angles[3] == pytest.approx(2.0 * 4.0 ** (-0.75), rel=1e-6)


@pytest.mark.parametrize(("key", "value"), [
    ("latent_cache_dtype", "fp8"),
    ("stream_non_overlapping", 1),
    ("validate_every", -1),
    ("compile", 1),
    ("noise_ar_rho", -0.1),
    ("noise_ar_rho", 1.0),
    ("noise_ar_rho", True),
    ("noise_ar_rho", float("nan")),
    ("min_lr_ratio", -0.01),
    ("min_lr_ratio", 1.01),
    ("min_lr_ratio", True),
    ("min_lr_ratio", float("nan")),
    ("fp32_ema_decay", -0.01),
    ("fp32_ema_decay", 1.01),
    ("fp32_ema_decay", False),
    ("fp32_ema_decay", float("inf")),
])
def test_world_model_new_settings_validation(key, value):
    with pytest.raises(ValueError, match=key):
        load_config(overrides={"world3d_world_model": {key: value}})


def test_world_model_adamw_param_groups_preserve_memory_gate_bias_and_query():
    settings = {**load_config()["world3d_world_model"], "layers": 2, "dim": 48, "heads": 3, "no_rope_heads": 1}
    model = WorldModel(settings, 8, (2, 2, 2))
    groups = adamw_param_groups(model, settings["weight_decay"])
    assert len(groups) == 2
    assert groups[0]["weight_decay"] == settings["weight_decay"]
    assert groups[1]["weight_decay"] == 0.0

    decay_ids = {id(p) for p in groups[0]["params"]}
    no_decay_ids = {id(p) for p in groups[1]["params"]}
    all_params = list(model.parameters())
    assert decay_ids.isdisjoint(no_decay_ids)
    assert (decay_ids | no_decay_ids) == {id(p) for p in all_params}

    memory = model.blocks[1].memory
    for expected_no_decay in (
        model.query,
        memory.low_gate.bias,
        memory.high_gate.bias,
        memory.low_gate_norm.weight,
        memory.low_gate_norm.bias,
        memory.high_gate_norm.weight,
        memory.high_gate_norm.bias,
        model.blocks[0].attention.q_norm.weight,
        model.blocks[0].attention.k_norm.weight,
        model.blocks[0].attention_norm.weight,
        model.blocks[0].attention_norm.bias,
        model.norm.weight,
        model.norm.bias,
    ):
        assert id(expected_no_decay) in no_decay_ids

    for expected_decay in (
        model.input.weight,
        model.blocks[0].attention.qkv.weight,
        memory.low_gate.weight,
        memory.high_gate.weight,
        model.head.up.weight,
    ):
        assert id(expected_decay) in decay_ids

    initial_high_bias = memory.high_gate.bias.detach().clone()
    initial_query = model.query.detach().clone()
    initial_input_weight = model.input.weight.detach().clone()
    optimizer = torch.optim.AdamW(adamw_param_groups(model, 0.5), lr=0.1)
    optimizer.zero_grad(set_to_none=True)
    for param in model.parameters():
        param.grad = torch.zeros_like(param)
    optimizer.step()
    torch.testing.assert_close(memory.high_gate.bias, initial_high_bias, rtol=0, atol=0)
    torch.testing.assert_close(model.query, initial_query, rtol=0, atol=0)
    assert model.input.weight.abs().sum() < initial_input_weight.abs().sum()


def test_spacetime_rotary_and_reshape_on_three_axis_asymmetric_grid(monkeypatch):
    rope_base = [32.0, 20.0, 12.0, 4.0]
    settings = load_config(overrides={"world3d_world_model": {
        "dim": 48, "heads": 3, "no_rope_heads": 1, "layers": 2, "rope_base": rope_base,
    }})["world3d_world_model"]
    grid_size = (3, 2, 4)
    model = WorldModel(settings, 8, grid_size)
    assert model.voxel_count == 24
    assert model.sequence_length == 9 * 24

    attention = model.blocks[0].attention
    with torch.no_grad():
        attention.qkv.weight.copy_(torch.eye(48).repeat(3, 1))
    tokens = torch.zeros(1, 9, 24, 48)
    tokens.unflatten(-1, (3, 16))[..., ::2] = 1.0
    recorded = []

    def record(q, k, v, *, attn_mask):
        recorded.append((q, k, v, attn_mask))
        return v

    with monkeypatch.context() as patch:
        patch.setattr(torch.nn.functional, "scaled_dot_product_attention", record)
        attention(tokens, (model.rotary_cos, model.rotary_sin), model.attention_mask)
    (q, k, _, _), = recorded
    raw = tokens.reshape(1, 216, 3, 16).transpose(1, 2)
    normalized = attention.q_norm(raw)
    rope_heads = 2
    torch.testing.assert_close(q[:, rope_heads:], normalized[:, rope_heads:])
    for axis, (token_index, base) in enumerate(zip((24, 8, 4, 1), rope_base, strict=True)):
        expected_angle = torch.tensor([1.0, base ** -0.5])
        scale = normalized[0, 0, token_index, 0]
        expected = normalized[:, :rope_heads, token_index].clone()
        expected[..., 4 * axis:4 * (axis + 1)] = (
            scale * torch.stack((expected_angle.cos(), expected_angle.sin()), -1)
        ).flatten()
        torch.testing.assert_close(q[:, :rope_heads, token_index], expected)
        torch.testing.assert_close(k[:, :rope_heads, token_index], expected)

    torch.manual_seed(0)
    history = torch.randn(2, 8, 8, *grid_size)
    history = history / history.square().mean(dim=2, keepdim=True).sqrt()
    actions = torch.randn(2, 2, 7) * 0.1
    actions[..., -1] = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    head_outputs = []
    with model.head.register_forward_hook(lambda _m, _i, out: head_outputs.append(out.detach())):
        step_out, memory = model.forward_step(history, actions)
    assert step_out.shape == (2, 8, *grid_size)
    assert all(state.shape == (2, 24, 48) for state in memory)
    expected_step = (head_outputs[-1].float() / (head_outputs[-1].float().square().mean(dim=-1, keepdim=True) + 1e-5).sqrt())
    torch.testing.assert_close(step_out.flatten(2).transpose(1, 2), expected_step)

    windows = torch.stack((history, history), dim=1)
    win_actions = actions[:, None].expand(2, 2, 2, 7)
    with model.head.register_forward_hook(lambda _m, _i, out: head_outputs.append(out.detach())):
        win_out, win_memory = model.forward_windows(windows, win_actions)
    assert win_out.shape == (2, 2, 8, *grid_size)
    assert all(state.shape == (2, 24, 48) for state in win_memory)
    expected_win = (head_outputs[-1].float() / (head_outputs[-1].float().square().mean(dim=-1, keepdim=True) + 1e-5).sqrt())
    torch.testing.assert_close(win_out.flatten(0, 1).flatten(2).transpose(1, 2), expected_win)
    win_out.square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_prepare_flex_attention_runs_before_place_latents(tmp_path, monkeypatch):
    from src.training.world3d.world_model import latent_residency

    monkeypatch.setattr(latent_residency, "_available_ram", lambda: 10**8)
    config = load_config()
    data = tmp_path / "data"
    data.mkdir()
    for seed in range(3):
        _archive(data / f"{seed}.h5", config["storage"]["numeric_export"], seed, sparse=False)
    autoencoder = {**config["world3d_encoder_decoder"], "grid_size": [8, 8, 8]}
    checkpoint = tmp_path / "encoder.pt"
    torch.save({"kind": "world3d_encoder_decoder", "version": ENCODER_VERSION, "settings": autoencoder,
                "model": PointCloudAutoencoder(autoencoder).state_dict()}, checkpoint)
    base_settings = {
        **config["world3d_world_model"], "dim": 48, "heads": 3, "ffn_mult": 1.5, "film_hidden": 24,
        "no_rope_heads": 1, "device": "cpu", "layers": 2, "epochs": 1, "max_steps": 1,
        "batch_size": 1, "accumulation_steps": 1, "data": str(data), "encoder_checkpoint": str(checkpoint),
        "cache": str(tmp_path / "cache"), "ema_decay": 0,
    }
    base_settings["manifest"] = prepare(base_settings)["manifest"]

    events = []
    original_prepare_flex = WorldModel.prepare_flex_attention
    original_place = engine.place_latents

    def record_flex(self, device=None):
        events.append("prepare_flex_attention")
        return original_prepare_flex(self, device)

    def record_place(*args, **kwargs):
        events.append(("place_latents", kwargs.get("compiled")))
        return original_place(*args, **kwargs)

    monkeypatch.setattr(WorldModel, "prepare_flex_attention", record_flex)
    monkeypatch.setattr(engine, "place_latents", record_place)
    monkeypatch.setattr(engine, "compile_callable", lambda fn, **_kwargs: fn)

    monkeypatch.setattr(engine, "resolve_compile", lambda *_args: True)
    compiled_run = train({**base_settings, "output": str(tmp_path / "compiled")}, 1)
    assert compiled_run["compiled"] is True
    assert events == ["prepare_flex_attention", ("place_latents", True)]

    events.clear()
    monkeypatch.setattr(engine, "resolve_compile", lambda *_args: False)
    uncompiled_run = train({**base_settings, "output": str(tmp_path / "uncompiled")}, 1)
    assert uncompiled_run["compiled"] is False
    assert events == [("place_latents", False)]


def test_memory_scan_dynamic_compile_avoids_step_recompiles_and_falls_back():
    settings = {**load_config()["world3d_world_model"], "layers": 2, "dim": 48, "heads": 3, "no_rope_heads": 1}
    model = WorldModel(settings, 8, (1, 1, 1))
    compiled_windows = torch.compile(model.forward_windows, backend="eager", dynamic=True)
    counters = torch._dynamo.utils.counters

    # 1) 独立验证 _memory_scan 编译分支（S <= 16）与超长回退分支（S=32 > max_steps）前反向等价。
    for has_init in (False, True):
        for steps in (1, 2, 3, 5, 8, 16, 32):
            logits = torch.randn(2, steps, 2, 16, requires_grad=True)
            values = torch.randn(2, steps, 2, 16, requires_grad=True)
            initial = torch.randn(2, 2, 16, requires_grad=True) if has_init else None
            eager_out = _memory_scan(logits, values, initial)
            compiled_scan = torch.compile(lambda l, v, i: _memory_scan(l, v, i, max_steps=16),
                                          backend="eager", dynamic=True)
            got_out = compiled_scan(logits, values, initial)
            torch.testing.assert_close(got_out, eager_out, atol=1e-6, rtol=1e-6)
            vars_ = (logits, values, initial) if has_init else (logits, values)
            for g_got, g_ref in zip(
                torch.autograd.grad(got_out.square().mean(), vars_, allow_unused=True),
                torch.autograd.grad(eager_out.square().mean(), vars_, allow_unused=True),
                strict=True,
            ):
                if g_ref is None:
                    assert g_got is None or not g_got.any()
                else:
                    torch.testing.assert_close(g_got, g_ref, atol=1e-6, rtol=1e-6)

    # 2) 验证 WorldModel.forward_windows 在变步长 S=(8,6,5,3,2) 冷/热路径零图打断，且 S=(6,5,3) 不重编译。
    counters.clear()
    for batch_size, steps in ((4, 8), (4, 6), (2, 5), (3, 3), (2, 2)):
        history = torch.randn(batch_size, steps, 8, 8, 1, 1, 1)
        actions = torch.randn(batch_size, steps, 2, 7) * 0.1
        with torch.no_grad():
            eager_cold, eager_mem = model.forward_windows(history, actions)
            got_cold, got_mem = compiled_windows(history, actions)
            torch.testing.assert_close(got_cold, eager_cold, atol=1e-5, rtol=1e-5)
            for actual_state, expected_state in zip(got_mem, eager_mem, strict=True):
                torch.testing.assert_close(actual_state, expected_state, atol=1e-5, rtol=1e-5)

            eager_warm, _ = model.forward_windows(history, actions, eager_mem)
            got_warm, _ = compiled_windows(history, actions, got_mem)
            torch.testing.assert_close(got_warm, eager_warm, atol=1e-5, rtol=1e-5)
        if (batch_size, steps) == (4, 6):
            baseline_frames = counters["frames"]["total"]
        if (batch_size, steps) == (3, 3):
            assert counters["frames"]["total"] == baseline_frames
    assert counters["graph_break"] == {}
    assert counters["frames"]["total"] <= baseline_frames + 1


def test_compiled_training_blocks_preserve_tbptt_gradients():
    settings = {**load_config()["world3d_world_model"], "layers": 2, "dim": 16, "heads": 2,
                "film_hidden": 8, "no_rope_heads": 1}
    eager = WorldModel(settings, 8, (1, 1, 1), activation_checkpointing=True)
    compiled = WorldModel(settings, 8, (1, 1, 1), activation_checkpointing=True)
    compiled.load_state_dict(eager.state_dict())
    compiled.compile_training_blocks(lambda fn, **kwargs: torch.compile(fn, backend="aot_eager", **kwargs))
    history = torch.randn(1, 8, 8, 1, 1, 1)
    targets = torch.randn(1, 4, 8, 1, 1, 1)
    actions = torch.zeros(1, 4, 2, 7)
    for teacher_forcing in (True, False):
        results = []
        for model in (compiled, eager):
            model.zero_grad(set_to_none=True)
            results.append(rollout(model, history, targets, actions, "fp32", 4, tbptt_steps=2,
                                   dynamic_voxel_alpha=0.0, teacher_forcing=teacher_forcing))
        torch.testing.assert_close(*results, atol=1e-6, rtol=1e-5)
        for observed, reference in zip(compiled.parameters(), eager.parameters(), strict=True):
            torch.testing.assert_close(observed.grad, reference.grad, atol=1e-6, rtol=1e-5)


def test_world_model_ema_enables_flex_attention_and_compiled_eval(tmp_path, monkeypatch):
    from src.training.world3d.world_model import latent_residency

    monkeypatch.setattr(latent_residency, "_available_ram", lambda: 10**8)
    config = load_config()
    data = tmp_path / "data"
    data.mkdir()
    for seed in range(3):
        _archive(data / f"{seed}.h5", config["storage"]["numeric_export"], seed, sparse=False)
    autoencoder = {**config["world3d_encoder_decoder"], "grid_size": [8, 8, 8]}
    checkpoint = tmp_path / "encoder.pt"
    torch.save({"kind": "world3d_encoder_decoder", "version": ENCODER_VERSION, "settings": autoencoder,
                "model": PointCloudAutoencoder(autoencoder).state_dict()}, checkpoint)
    base_settings = {
        **config["world3d_world_model"], "dim": 48, "heads": 3, "ffn_mult": 1.5, "film_hidden": 24,
        "no_rope_heads": 1, "device": "cpu", "layers": 2, "epochs": 1, "max_steps": 1,
        "batch_size": 1, "accumulation_steps": 1, "data": str(data), "encoder_checkpoint": str(checkpoint),
        "cache": str(tmp_path / "cache"), "ema_decay": 0.9, "output": str(tmp_path / "run"),
    }
    base_settings["manifest"] = prepare(base_settings)["manifest"]

    events = []
    compiled_eval_calls = []

    def fake_prepare_flex(self, device=None):
        events.append(("prepare_flex_attention", id(self), self.training))
        return True

    def fake_place_latents(*args, **kwargs):
        events.append(("place_latents", kwargs.get("compiled")))
        return {"residency": "ram", "sharded": False, "bytes": 0, "total_bytes": 0, "dtype": "fp32", "fallback": []}

    def fake_compile(fn, *, dynamic=None):
        owner = getattr(fn, "__self__", None)
        method_name = getattr(fn, "__name__", "")
        events.append(("compile", method_name, getattr(owner, "training", None), dynamic))

        def wrapped(*a, **kw):
            if owner is not None and not owner.training:
                compiled_eval_calls.append(method_name)
            return fn(*a, **kw)

        return wrapped

    stage1 = train({**base_settings, "output": str(tmp_path / "s1")}, 1)["checkpoint"]
    stage2 = train({**base_settings, "output": str(tmp_path / "s2-prep")}, 2, init_from=stage1)["checkpoint"]

    monkeypatch.setattr(WorldModel, "prepare_flex_attention", fake_prepare_flex)
    monkeypatch.setattr(engine, "place_latents", fake_place_latents)
    monkeypatch.setattr(engine, "compile_callable", fake_compile)
    monkeypatch.setattr(engine, "resolve_compile", lambda *_args: True)

    result2 = train({**base_settings, "output": str(tmp_path / "s2")}, 2, init_from=stage1)
    assert result2["compiled"] is True and result2["flex_attention"] is True
    flex_events = [item for item in events if item[0] == "prepare_flex_attention"]
    place_idx = next(idx for idx, item in enumerate(events) if item[0] == "place_latents")
    assert len(flex_events) == 2 and flex_events[0][1] != flex_events[1][1]
    assert {item[2] for item in flex_events} == {True, False}
    assert all(idx < place_idx for idx, item in enumerate(events) if item[0] == "prepare_flex_attention")
    assert events[place_idx] == ("place_latents", True)
    assert [item for item in events if item[0] == "compile"] == [
        ("compile", "forward_windows", True, True),
        ("compile", "forward_step", True, True),
        ("compile", "forward_windows", False, True),
        ("compile", "forward_step", False, True),
    ]
    assert "forward_windows" in compiled_eval_calls and "forward_step" in compiled_eval_calls

    compiled_eval_calls.clear()
    events.clear()
    # 验证 stage 3 完整 epoch（触发 _evaluate 与 _evaluate_long）同样走编译 EMA 路径。
    result3 = train({**base_settings, "output": str(tmp_path / "s3"), "max_steps": 0}, 3, init_from=stage2)
    assert result3["compiled"] is True
    assert "forward_step" in compiled_eval_calls


def test_fp16_bf16_stream_preserves_target_precision_and_uses_exact_fp32_for_validation_and_tail(tmp_path, monkeypatch):
    import json
    import h5py
    from data.world3d import latent_pack
    from data.world3d.point_clouds import split_episode_groups
    from src.training.world3d.world_model import latent_residency

    monkeypatch.setattr(latent_residency, "_available_ram", lambda: 10**8)
    config = load_config()
    root = tmp_path / "cache"
    encoder = {"sha256": "0" * 64, "grid_size": [2, 1, 1], "latent_channels": 8,
               "device": "cpu", "torch": str(torch.__version__),
               "encoding_revision": PointCloudAutoencoder.encoding_revision}
    latent_shape = (8, 2, 1, 1)
    entries = []
    # 构造带微小 10 Hz 帧差（~1.5e-3）的单位 RMS latent：voxel 0 慢动、voxel 1 静止。
    # 1.5e-3 在 BF16（ulp ~ 7.8e-3）下会被截断为 0 或跳变到 7.8e-3，但在 FP16（ulp ~ 9.8e-4）与 FP32 下仍可分辨。
    frames = 28
    for seed in range(3):
        shard_dir = root / f"v4/{encoder['sha256']}/{seed}"
        shard_dir.mkdir(parents=True)
        shard_file = shard_dir / "latent.h5"
        latents = np.zeros((frames, *latent_shape), dtype=np.float32)
        t = np.arange(frames, dtype=np.float32)[:, None]
        raw_v0 = np.ones((frames, 8), dtype=np.float32)
        raw_v0[:, 1] = 0.0015 * (t[:, 0] + seed * 0.25)
        raw_v0 /= np.sqrt(np.mean(raw_v0**2, axis=1, keepdims=True))
        latents[:, :, 0, 0, 0] = raw_v0
        latents[:, :, 1, 0, 0] = 1.0  # 静态体素，单位 RMS=1
        conditions = np.zeros((frames, 2, 7), dtype=np.float32)
        conditions[:, 0, 0] = 0.01 * np.arange(frames, dtype=np.float32)
        starts = [(offset, frames - 8 - offset) for offset in range(frames - 8)]
        with h5py.File(shard_file, "w") as handle:
            handle.attrs["identity"] = f"shard-{seed}"
            handle["frame_index"] = np.arange(frames)
            handle["windows"] = [(start, min(16, length)) for start, length in starts]
            handle["latents"] = latents
            handle["conditions"] = conditions
        entries.append({"shard": f"shard-{seed}", "identity": ["cloth", str(seed)],
                        "file": shard_file.relative_to(root).as_posix(),
                        "windows": [sum(length >= total for _, length in starts) for total in (1, 1, 8, 16)]})
    manifest_path = publish_manifest(root, encoder, entries)
    _, manifest = load_manifest(manifest_path)

    # 1) 验证 stream_group 在 BF16 训练下保持 FP16 目标/帧差精度，而在 FP32 模式下对半精度缓存回退读取精确 FP32 分片。
    class DtypeRecorder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input_dtypes = []

        def forward_windows(self, history, actions, memory=None):
            self.input_dtypes.append(history.dtype)
            base = history[:, :, -1].float()
            pred = base + 0.002 * actions[:, :, 0, :1].reshape(*base.shape[:2], 1, 1, 1, 1)
            return pred, (torch.zeros(history.shape[0], 2, 16),)

        def forward_step(self, history, actions, memory=None):
            self.input_dtypes.append(history.dtype)
            base = history[:, -1].float()
            pred = base + 0.002 * actions[:, 0, :1].reshape(base.shape[0], 1, 1, 1, 1)
            return pred, (torch.zeros(history.shape[0], 2, 16),)

    splits = split_episode_groups(manifest["episodes"], 0.1, 0)
    fp16_dir, _ = latent_pack.ensure_pack(manifest_path, manifest, dtype="fp16")
    bf16_dir, _ = latent_pack.ensure_pack(manifest_path, manifest, dtype="bf16")
    schedule = StreamSchedule([(0, 0, 16)], horizon=8, lanes=1, chunks_per_stream=2)
    group = next(schedule.groups(0))

    with LatentWindows(root, splits["validation"], 1, latent_shape) as exact_windows:
        for teacher_forcing in (True, False):
            ref_reports, _ = stream_group(DtypeRecorder(), exact_windows, group, {}, 1, torch.device("cpu"), "fp32",
                                          4, teacher_forcing=teacher_forcing, dynamic_voxel_alpha=4.0)
            ref_losses = ref_reports[0][1]
            for cache_dtype, cache_dir in (("fp16", fp16_dir), ("bf16", bf16_dir)):
                with (latent_pack.PackedLatents(cache_dir, manifest_path, manifest, dtype=cache_dtype) as packed,
                      LatentWindows(root, splits["validation"], 1, latent_shape, packed=packed) as half_win):
                    # FP32 验证必须与直读 v4 FP32 分片比特级一致（而非量化上转）。
                    got_reports, _ = stream_group(DtypeRecorder(), half_win, group, {}, 1, torch.device("cpu"), "fp32",
                                                  4, teacher_forcing=teacher_forcing, dynamic_voxel_alpha=4.0)
                    torch.testing.assert_close(got_reports[0][1], ref_losses, rtol=0, atol=0)

            # BF16 训练读取 FP16 缓存：送入模型的输入转为 bfloat16，但监督目标保持 10-bit float16。
            with (latent_pack.PackedLatents(fp16_dir, manifest_path, manifest, dtype="fp16") as fp16_pack,
                  LatentWindows(root, splits["validation"], 1, latent_shape, packed=fp16_pack) as fp16_win):
                recorder = DtypeRecorder()
                fp16_reports, _ = stream_group(recorder, fp16_win, group, {}, 1, torch.device("cpu"), "bf16",
                                               4, teacher_forcing=teacher_forcing, dynamic_voxel_alpha=4.0)
                assert recorder.input_dtypes and recorder.input_dtypes[0] == torch.bfloat16
                assert all(dtype in (torch.bfloat16, torch.float32) for dtype in recorder.input_dtypes)
                # 对照：用 FP16 目标 vs 错误截断成 BF16 目标计算的 rollout 损失应显著不同。
                chunks = [group[0]]
                frames_fp16, actions = fp16_win.read_batch(chunks, torch.device("cpu"), include_history=True)
                assert frames_fp16.dtype == torch.float16
                ref_fp16, _, _ = rollout(DtypeRecorder(), frames_fp16[:, :8], frames_fp16[:, 8:],
                                         actions, "bf16", tbptt_steps=4, dynamic_voxel_alpha=4.0,
                                         teacher_forcing=teacher_forcing)
                trunc_bf16, _, _ = rollout(DtypeRecorder(), frames_fp16[:, :8].to(torch.bfloat16),
                                           frames_fp16[:, 8:].to(torch.bfloat16), actions, "bf16", tbptt_steps=4,
                                           dynamic_voxel_alpha=4.0, teacher_forcing=teacher_forcing)
                torch.testing.assert_close(fp16_reports[0][1], ref_fp16, rtol=0, atol=0)
                assert not torch.allclose(fp16_reports[0][1], trunc_bf16, rtol=1e-2, atol=1e-8)

    # 2) 端到端阶段 4 含 fp32_epochs 尾部（显式半精度缓存）：FP32 验证对齐精确分片、进入尾部释放驻留并支持断点续训。
    settings = {
        **config["world3d_world_model"], "dim": 16, "heads": 2, "layers": 2, "film_hidden": 8,
        "no_rope_heads": 1, "device": "cpu", "manifest": str(manifest_path),
        "latent_cache_dtype": "bf16", "latent_residency": "host", "latent_ram_fraction": 0.99,
        "epochs": 2, "batch_size": 1, "accumulation_steps": 1, "tbptt_steps": 2,
        "ema_decay": 0.9, "fp32_epochs": [0, 0, 0, 1], "fp32_ema_decay": 0.5,
    }
    stage1 = train({**settings, "output": str(tmp_path / "s1"), "epochs": 1, "max_steps": 1}, 1)
    assert stage1["latent_io"]["dtype"] == "bf16" and stage1["latent_io"]["fp32_source"] == "shards"
    stage2 = train({**settings, "output": str(tmp_path / "s2"), "epochs": 1, "max_steps": 1}, 2,
                   init_from=stage1["checkpoint"])
    stage3 = train({**settings, "output": str(tmp_path / "s3"), "epochs": 1, "max_steps": 1}, 3,
                   init_from=stage2["checkpoint"])

    # 模拟前一轮 BF16 后切入 FP32 尾部，确认进入 FP32 轮次时自动释放半精度驻留副本，且精确续训可恢复。
    release_calls = 0
    orig_release = latent_pack.PackedLatents.release_resident

    def count_release(self):
        nonlocal release_calls
        if self.resident is not None:
            release_calls += 1
        orig_release(self)

    with monkeypatch.context() as patch:
        patch.setattr(engine, "epoch_precision",
                      lambda _settings, _stage, epoch, _device: "fp32" if epoch >= 1 else "bf16")
        patch.setattr(latent_pack.PackedLatents, "release_resident", count_release)
        stage4_out = tmp_path / "s4"
        train({**settings, "output": str(stage4_out), "max_steps": 1}, 4, init_from=stage3["checkpoint"])
        result4 = train({**settings, "output": str(stage4_out)}, 4, resume="latest")
        assert result4["latent_io"]["residency"] == "ram"
        assert result4["latent_io"]["fp32_source"] == "shards"
        assert release_calls >= 1

    # 用无 packed 缓存的精确 v4 分片重算阶段 4 末轮验证损失，应与 metrics.jsonl 完全一致（非量化上转值）。
    rows = [json.loads(line) for line in (stage4_out / "metrics.jsonl").read_text().splitlines()]
    loaded = load_model(stage4_out / "last.pt", "cpu")
    with LatentWindows(root, splits["validation"], 4, latent_shape, settings=settings) as val_shards:
        exact_report = engine._evaluate(loaded, val_shards, 1, torch.device("cpu"), "fp32", 4, settings)
        exact_frames = val_shards.read_chunk(0, 0, 16, include_history=True)[0]
    assert rows[-1]["validation"]["loss"] == pytest.approx(exact_report["loss"], rel=1e-6)
    assert rows[-1]["validation"]["copy_last"] == pytest.approx(exact_report["copy_last"], rel=0, abs=0)
    with latent_pack.PackedLatents(bf16_dir, manifest_path, manifest, dtype="bf16") as bf16_pack:
        # 对照：如果错误使用 bf16 上转值，同一批数据的输入帧会明显偏离精确 FP32 分片。
        bf16_only_frames = torch.from_numpy(bf16_pack.read_latents_numpy(slice(0, frames)))
        assert not np.allclose(bf16_only_frames[:24].numpy(), exact_frames, rtol=1e-4, atol=1e-4)


def test_prepare_encoding_precision_validation_and_cache_identity(tmp_path, monkeypatch):
    from contextlib import nullcontext

    config = load_config()
    data = tmp_path / "episodes"
    data.mkdir()
    bounds = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32)
    archive = config["storage"]["numeric_export"]
    for episode in range(2):
        with ArrayArchiveWriter(data / f"{episode}.h5", archive, {"task": {"workspace": bounds.tolist()}},
                                {"pipeline": "world3d", "task": "cloth", "seed": episode,
                                 "bundle_id": f"{episode:064x}"}) as writer:
            command = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0]], dtype=np.float32)
            for frame in range(18):
                writer.write(
                    frame,
                    {
                        "point_cloud/xyz": np.array([[0.2, 0.3, 0.4], [0.5, 0.5, 0.5]], dtype=np.float32),
                        "point_cloud/color": np.full((2, 3), 120, dtype=np.uint8),
                        "robot/cartesian_action": command,
                    },
                    {},
                    {"time": frame * 0.1, "event": {"action_valid": True}, "terminal": frame == 17},
                )

    enc_cfg = {**config["world3d_encoder_decoder"], "grid_size": [8, 8, 8], "latent_channels": 16}
    encoder = PointCloudAutoencoder(enc_cfg)
    enc_ckpt = tmp_path / "encoder.pt"
    torch.save({"kind": "world3d_encoder_decoder", "version": ENCODER_VERSION, "settings": enc_cfg,
                "model": encoder.state_dict()}, enc_ckpt)

    # _encode_cloud_batch CPU 路径应与 encoder.encode 完全一致。
    sample_cloud = (
        np.array([[0.2, 0.3, 0.4], [0.5, 0.5, 0.5]], dtype=np.float32),
        np.full((2, 3), 120, dtype=np.uint8),
        bounds,
    )
    ref_latent = encoder.encode([torch.from_numpy(sample_cloud[0])], [torch.from_numpy(sample_cloud[1])],
                                [torch.from_numpy(sample_cloud[2])])
    got_latent = engine._encode_cloud_batch(encoder, [sample_cloud], torch.device("cpu"))
    torch.testing.assert_close(got_latent, ref_latent, rtol=0, atol=0)

    # CPU 上禁止 encoding_precision="bf16"。
    wm_base = {**config["world3d_world_model"], "data": str(data), "encoder_checkpoint": str(enc_ckpt),
               "cache": str(tmp_path / "cache"), "device": "cpu"}
    with pytest.raises(ValueError, match="离线 BF16 编码需要 CUDA 设备"):
        prepare({**wm_base, "encoding_precision": "bf16"})

    # 模拟 CUDA：bf16 编码应写入独立 identity 字段生成不同 manifest，且 HDF5 分片保持 float32。
    monkeypatch.setattr(engine, "select_device", lambda _name: torch.device("cuda", 0))
    monkeypatch.setattr(engine, "require_cuda_bf16", lambda *_a, **_kw: None)
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr(engine, "_encode_cloud_batch",
                        lambda _enc, clouds, _dev: torch.zeros(len(clouds), 16, 1, 1, 1, dtype=torch.bfloat16))
    monkeypatch.setattr(engine, "load_encoder", lambda _path, _dev: encoder)

    fp32_info = prepare({**wm_base, "encoding_precision": "fp32"})
    bf16_info = prepare({**wm_base, "encoding_precision": "bf16"})
    assert fp32_info["manifest"] != bf16_info["manifest"]
    _, fp32_manifest = load_manifest(fp32_info["manifest"])
    _, bf16_manifest = load_manifest(bf16_info["manifest"])
    assert "encoding_precision" not in fp32_manifest["encoder"]
    assert bf16_manifest["encoder"]["encoding_precision"] == "bf16"
    with LatentWindows(Path(bf16_info["manifest"]).parent, bf16_manifest["episodes"], 1, (16, 1, 1, 1)) as windows:
        chunk, _ = windows.read_chunk(0, 0, 2, include_history=True)
        assert chunk.dtype == np.float32


def test_noise_ramp_steps_and_fp32_steps_helpers(monkeypatch):
    from contextlib import contextmanager
    from src.training.world3d.world_model import rollout as rollout_module

    base = load_config()["world3d_world_model"]
    history = torch.ones(2, 4, 4, 1, 1, 1)
    # noise_ramp_steps=0: 第 0 步即加噪。
    torch.manual_seed(0)
    got_zero = noisy_history(history, 0, 100, {**base, "noise_ramp_steps": 0, "noise_max": 0.2})
    assert not torch.equal(got_zero, history)
    # noise_ramp_steps=1: 第 0 步保持干净，第 1 步满噪。
    assert torch.equal(noisy_history(history, 0, 100, {**base, "noise_ramp_steps": 1, "noise_max": 0.2}), history)
    torch.manual_seed(0)
    assert not torch.equal(noisy_history(history, 1, 100, {**base, "noise_ramp_steps": 1, "noise_max": 0.2}), history)
    # noise_ramp_steps=4: 第 0 步干净，第 2 步低于满噪。
    assert torch.equal(noisy_history(history, 0, 100, {**base, "noise_ramp_steps": 4, "noise_max": 0.2}), history)

    cuda, cpu = SimpleNamespace(type="cuda"), SimpleNamespace(type="cpu")
    step_cfg = {**base, "epochs": None, "total_steps": 10, "fp32_steps": [0, 0, 0, 3]}
    assert [rollout_module.in_fp32_tail_step(step_cfg, 4, s, 10) for s in (6, 7, 9)] == [False, True, True]
    assert [rollout_module.step_precision(step_cfg, 4, s, 10, cuda) for s in (6, 7, 9)] == ["bf16", "fp32", "fp32"]
    assert rollout_module.step_precision(step_cfg, 4, 0, 10, cpu) == "fp32"

    observed = []

    @contextmanager
    def accept_all(*_args, **_kwargs):
        yield lambda batch, prec, _budget: (observed.append((batch, prec)), True)[1]

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (1000, 2000))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 200)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 100)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(rollout_module, "_memory_probe", accept_all)
    assert rollout_module.can_cache_cuda(None, None, lambda: None, step_cfg, 4, torch.device("cuda"),
                                         {"epoch": 0, "step": 0}, 8, 100, total_steps=10)
    assert observed == [(2, "bf16"), (1, "fp32")]
    observed.clear()
    assert not rollout_module.can_cache_cuda(None, None, lambda: None, step_cfg, 4, torch.device("cuda"),
                                             {"epoch": 0, "step": 7}, 8, 100, cache_dtype="fp16", total_steps=10)
    assert observed == []


def test_world_model_step_budget_mid_epoch_fp32_resume_and_long_validation(tmp_path, monkeypatch):
    import json
    from data.world3d import latent_pack
    from src.training.world3d.world_model import latent_residency

    monkeypatch.setattr(latent_residency, "_available_ram", lambda: 10**8)
    config = load_config()
    data = tmp_path / "data"
    data.mkdir()
    for seed in range(3):
        _archive(data / f"{seed}.h5", config["storage"]["numeric_export"], seed, sparse=False)
    autoencoder = {**config["world3d_encoder_decoder"], "grid_size": [8, 8, 8]}
    enc_ckpt = tmp_path / "encoder.pt"
    torch.save({"kind": "world3d_encoder_decoder", "version": ENCODER_VERSION, "settings": autoencoder,
                "model": PointCloudAutoencoder(autoencoder).state_dict()}, enc_ckpt)
    base = {
        **config["world3d_world_model"], "dim": 48, "heads": 3, "ffn_mult": 1.5, "film_hidden": 24,
        "no_rope_heads": 2, "device": "cpu", "layers": 2, "batch_size": 1, "accumulation_steps": 1,
        "data": str(data), "encoder_checkpoint": str(enc_ckpt), "cache": str(tmp_path / "cache"),
        "epochs": None, "total_steps": 5, "warmup_steps": 1,
        "checkpoint_every_epochs": 0, "checkpoint_every_steps": 2,
        "ema_decay": 0.9, "fp32_steps": [0, 0, 0, 2], "fp32_ema_decay": 0.4,
        "latent_cache_dtype": "bf16", "latent_residency": "host", "latent_ram_fraction": 0.99,
    }
    base["manifest"] = prepare(base)["manifest"]
    s1 = train({**base, "output": str(tmp_path / "s1"), "total_steps": 1, "checkpoint_every_steps": 0}, 1)
    s2 = train({**base, "output": str(tmp_path / "s2"), "total_steps": 1, "checkpoint_every_steps": 0}, 2,
               init_from=s1["checkpoint"])
    s3 = train({**base, "output": str(tmp_path / "s3"), "total_steps": 1, "checkpoint_every_steps": 0}, 3,
               init_from=s2["checkpoint"])
    assert "long_validation" in s3 and s3["long_validation"].keys() == {"16", "32", "64"}

    caps = []
    orig_update = engine.EMA.update

    def track_ema(ema, model, *, max_decay=1.0):
        caps.append(max_decay)
        orig_update(ema, model, max_decay=max_decay)

    release_calls = 0
    orig_release = latent_pack.PackedLatents.release_resident

    def count_release(self):
        nonlocal release_calls
        if self.resident is not None:
            release_calls += 1
        orig_release(self)

    with monkeypatch.context() as patch:
        patch.setattr(engine.EMA, "update", track_ema)
        patch.setattr(engine, "step_precision",
                      lambda cfg, stage, step, total, _dev, **_kw: "fp32" if step >= total - cfg["fp32_steps"][stage - 1] else "bf16")
        patch.setattr(latent_pack.PackedLatents, "release_resident", count_release)
        s4_dir = tmp_path / "s4"
        part = train({**base, "output": str(s4_dir), "max_steps": 3}, 4, init_from=s3["checkpoint"])
        assert part["step"] == 3 and caps == [1.0, 1.0, 1.0]
        assert sorted(p.name for p in s4_dir.glob("step_*.pt")) == ["step_000002.pt"]
        assert not list(s4_dir.glob("epoch_*.pt"))
        resumed = train({**base, "output": str(s4_dir), "max_steps": 0}, 4, resume="latest")
        assert caps == [1.0, 1.0, 1.0, 0.4, 0.4]
        assert release_calls >= 1
        baseline = train({**base, "output": str(tmp_path / "s4-baseline"), "max_steps": 0}, 4, init_from=s3["checkpoint"])
    assert resumed["step"] == baseline["step"] == 5
    assert sorted(p.name for p in s4_dir.glob("step_*.pt")) == ["step_000002.pt", "step_000004.pt", "step_000005.pt"]
    assert "long_validation" in resumed and resumed["long_validation"].keys() == {"16", "32", "64"}
    a = torch.load(resumed["checkpoint"], weights_only=True)
    b = torch.load(baseline["checkpoint"], weights_only=True)
    for key in ("online_model", "model", "optimizer", "scheduler", "ranks"):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    rows = [json.loads(line) for line in (s4_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["step"] for row in rows] == [3, 5]
    assert rows[0]["partial"] is True and rows[-1].get("partial", False) is False
