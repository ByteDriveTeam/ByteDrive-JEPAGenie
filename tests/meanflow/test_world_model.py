"""验证块因果、内容隔离、寄存器、掩码、官方时间尺度及自适应MeanFlow梯度。

模块: tests/meanflow/test_world_model.py
依赖: pytest, torch, config, src.model
读取配置: model, training（测试显式缩小）
对外接口: —
"""

from copy import deepcopy
import pytest

torch = pytest.importorskip("torch")
from torch.nn.attention import sdpa_kernel, SDPBackend
from config import load_config
from src.model import WorldModel
from src.model.meanflow.layers import AdaFuse, Attention, Layout
from src.model.meanflow.losses import meanflow_loss, visreg_regularizer, global_visreg
from src.model.meanflow.world_model import sample_visibility
from src.model.meanflow.world_model import TimeCondition
from src.model.meanflow.patch_encoder import PatchDownsample


@pytest.fixture
def tiny_config():
    return load_config(overrides={
        "model": {"dim": 24, "heads": 2, "low_dim": 12, "low_heads": 2, "blocks": 2,
                  "decoder_blocks": 1, "image_size": [32, 32], "force_size": [32, 32],
                  "max_blocks": 0, "query_chunk": 7, "checkpoint_blocks": False, "time_frequencies": 4,
                  "encoder_dims": [8, 16, 24, 32], "encoder_depths": [1, 1, 1, 1]},
        "training": {"visreg_slices": 16}})


def synthetic_batch(cfg, blocks=3, batch_size=1):
    c = cfg["model"]
    t, h, w = blocks * 3, *c["image_size"]
    fh, fw = c["force_size"]
    p = h // c["patch_size"] * (w // c["patch_size"]) + len(c["force_faces"]) * (fh // c["patch_size"]) * (fw // c["patch_size"])
    return {"image": torch.randn(batch_size, t, 9, h, w),
            "table": torch.randn(batch_size, t, 4, h, w),
            "cube": torch.randn(batch_size, t, len(c["force_faces"]), 3, fh, fw),
            "semantic": torch.zeros(batch_size, t, h, w, dtype=torch.long),
            "instance": torch.zeros(batch_size, t, h, w, dtype=torch.long),
            "actions": torch.zeros(batch_size, t, dtype=torch.long),
            "block_valid": torch.ones(batch_size, blocks, dtype=torch.bool),
            "dynamic": torch.zeros(batch_size, blocks, p, dtype=torch.bool)}


def test_context_limit_rejects_before_patch_encoding(tiny_config, monkeypatch):
    tiny_config["model"]["max_blocks"] = 2
    model = WorldModel(tiny_config)

    def unexpected(*args, **kwargs):
        pytest.fail("超长窗口不应执行Patch编码")

    monkeypatch.setattr(model.tokenizer, "forward", unexpected)
    with pytest.raises(ValueError, match="max_blocks"):
        model.encode(synthetic_batch(tiny_config, blocks=3))


def test_block_causality_and_cls_cannot_write(tiny_config):
    torch.manual_seed(1)
    model = WorldModel(tiny_config).eval()
    batch = synthetic_batch(tiny_config)
    before = model.encode(batch)
    changed = deepcopy(batch)
    for name in ("image", "table", "cube"):
        changed[name][:, 6:] += torch.randn_like(changed[name][:, 6:]) * 10
    after = model.encode(changed)
    torch.testing.assert_close(before["features"][:, :2], after["features"][:, :2], rtol=0, atol=0)
    torch.testing.assert_close(before["cls"][:, :2], after["cls"][:, :2], rtol=0, atol=0)
    with torch.no_grad():
        model.cls_query.add_(torch.randn_like(model.cls_query) * 20)
    query_changed = model.encode(batch)
    torch.testing.assert_close(before["features"], query_changed["features"], rtol=0, atol=0)
    assert not torch.allclose(before["cls"], query_changed["cls"])


def test_masked_values_and_gradients_are_isolated(tiny_config):
    model = WorldModel(tiny_config).eval()
    batch = synthetic_batch(tiny_config)
    batch["image"].requires_grad_()
    visible = torch.ones(1, 3, 5, dtype=torch.bool)
    visible[:, 1, 0] = False
    before = model.encode(batch, visible)
    changed = {name: value.detach().clone() for name, value in batch.items()}
    changed["image"][:, 3:6] += 100
    after = model.encode(changed, visible)
    torch.testing.assert_close(before["features"], after["features"], rtol=0, atol=0)
    torch.testing.assert_close(before["cls"], after["cls"], rtol=0, atol=0)
    before["cls"].square().sum().backward()
    assert batch["image"].grad[:, 3:6].count_nonzero() == 0
    assert batch["image"].grad[:, :3].count_nonzero() > 0


def test_empty_blocks_read_history_and_empty_prefix_stays_zero(tiny_config):
    model = WorldModel(tiny_config).eval()
    batch = synthetic_batch(tiny_config)
    visible = torch.zeros(1, 3, 5, dtype=torch.bool)
    visible[:, 1, 0] = True
    output = model.encode(batch, visible)
    assert output["cls_valid"].tolist() == [[False, True, True]]
    assert output["cls"][:, 0].count_nonzero() == 0
    assert output["cls"][:, 2].abs().sum() > 0
    assert torch.isfinite(output["cls"]).all()
    assert output["features"][~visible].count_nonzero() == 0


def test_zero_values_cannot_output_query(tiny_config):
    model = WorldModel(tiny_config).eval()
    for module in model.modules():
        if isinstance(module, Attention):
            with torch.no_grad():
                module.qkv.weight[2 * module.out.in_features:].zero_()
    output = model.encode(synthetic_batch(tiny_config))
    assert output["cls"].count_nonzero() == 0


def test_registers_unmasked_and_not_prediction_targets(tiny_config):
    model = WorldModel(tiny_config)
    visible = torch.zeros(1, 2, 5, dtype=torch.bool)
    visible[:, 0, 0] = True
    layout = model._backbone_layout(visible, torch.ones(1, 2, dtype=torch.bool))
    active = layout.active.reshape(1, 2, 10)
    assert active[:, :, 5:9].all()
    output = model.encode(synthetic_batch(tiny_config, blocks=2), visible)
    assert output["features"].shape == (1, 2, 5, 24)


def test_adafuse_per_channel_and_no_post_norm(tiny_config):
    fuse = AdaFuse(tiny_config["model"])
    features = [torch.randn(2, 3, 24), torch.randn(2, 3, 24) * 10]
    expected = (fuse.norms[0](features[0]) + fuse.norms[1](features[1])) / 2
    torch.testing.assert_close(fuse(features), expected)
    with torch.no_grad():
        fuse.logits[0, :12] = 30
        fuse.logits[1, 12:] = 30
    out = fuse(features)
    torch.testing.assert_close(out[..., :12], fuse.norms[0](features[0])[..., :12])
    torch.testing.assert_close(out[..., 12:], fuse.norms[1](features[1])[..., 12:])


def test_mask_count_and_five_percentage_point_marginals():
    torch.manual_seed(42)
    valid = torch.ones(3000, 1, 100, dtype=torch.bool)
    dynamic = torch.zeros_like(valid)
    dynamic[:, :, :20] = True
    visible = sample_visibility(valid, dynamic, .75, .05)
    assert ((~visible).sum((1, 2)) == 75).all()
    dynamic_rate = (~visible[:, :, :20]).float().mean()
    static_rate = (~visible[:, :, 20:]).float().mean()
    assert abs(float(dynamic_rate) - .79) < .01
    assert abs(float(static_rate) - .74) < .01


def test_jvp_time_encoding_matches_finite_difference(tiny_config):
    model = WorldModel(tiny_config).double().eval()
    z = torch.randn(1, 6, 24, dtype=torch.float64)
    r, t = torch.tensor([.2], dtype=torch.float64), torch.tensor([.7], dtype=torch.float64)
    condition, visible = torch.randn(1, 5, 24, dtype=torch.float64), torch.ones(1, 5, dtype=torch.bool)
    actions = torch.zeros(1, 9, dtype=torch.long)
    _, pos, _ = model.content_geometry(1, z.device)
    # AdaLN-Zero初始为零门控，需要非零调制才能测试时间链式导数。
    for module in model.decoder.modules():
        if hasattr(module, "modulation") and module.modulation is not None:
            torch.nn.init.normal_(module.modulation.weight, std=.01)
    function = lambda a, b, c: model.velocity(a, b, c, condition, visible, actions, pos[0])
    tangent = torch.randn_like(z) * .1
    with sdpa_kernel(SDPBackend.MATH):
        _, derivative = torch.func.jvp(function, (z, r, t), (tangent, torch.zeros_like(r), torch.ones_like(t)))
        # double精度下检查两路时间MLP和噪声路径的联合方向导数。
        eps = 1e-7
        difference = (function(z + eps * tangent, r, t + eps) - function(z - eps * tangent, r, t - eps)) / (2 * eps)
    torch.testing.assert_close(derivative, difference, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("power", [0., .5, 1.])
def test_full_meanflow_target_is_stopped(tiny_config, power):
    tiny_config["training"]["meanflow_weight_power"] = power
    torch.manual_seed(9)
    target = torch.randn(2, 3, 24, requires_grad=True)
    scale = torch.tensor(.3, requires_grad=True)
    function = lambda z, r, t: scale * z + t[:, None, None]
    before = torch.get_rng_state()
    loss = meanflow_loss(function, target, tiny_config["training"])
    gradient = torch.autograd.grad(loss, (target, scale))
    torch.set_rng_state(before)
    c = tiny_config["training"]
    times = (torch.randn(2, 2) * c["time_std"] + c["time_mean"]).sigmoid()
    r, t = times.min(-1).values, times.max(-1).values
    r = torch.where(torch.rand(2) < c["unequal_time_probability"], r, t)
    noise = torch.randn_like(target)
    z = (1 - t[:, None, None]) * target + t[:, None, None] * noise
    v = noise - target
    u = scale * z + t[:, None, None]
    derivative = scale * v + 1
    error = (u - (v - (t - r)[:, None, None] * derivative).detach()).square()
    per_pair = (error[:, :-1].mean((1, 2)) + error[:, -1].mean(1)) / 2
    weights = (per_pair.detach() + c["meanflow_weight_eps"]).pow(-power)
    expected = (weights * per_pair).mean()
    reference = torch.autograd.grad(expected, (target, scale))
    for actual, wanted in zip(gradient, reference):
        torch.testing.assert_close(actual, wanted)
    assert gradient[0].abs().sum() > 0


def test_meanflow_weight_limits_outlier_gradient_and_keeps_raw_metrics(tiny_config):
    target = torch.zeros(2, 3, 24)
    amplitude = torch.tensor([1., 1e6], requires_grad=True)
    function = lambda z, r, t: amplitude[:, None, None].expand_as(z)
    torch.manual_seed(12)
    weighted, metrics = meanflow_loss(function, target, tiny_config["training"], return_metrics=True)
    gradient = torch.autograd.grad(weighted, amplitude)[0]
    cfg = dict(tiny_config["training"], meanflow_weight_power=0.)
    torch.manual_seed(12)
    raw = meanflow_loss(function, target, cfg)
    raw_gradient = torch.autograd.grad(raw, amplitude)[0]
    assert gradient[1].abs() < 1e-4 and raw_gradient[1].abs() > 1e5
    assert gradient[0].abs() > gradient[1].abs()
    assert weighted < 1 and metrics["meanflow_raw_mse"] > 1e11
    torch.testing.assert_close(raw.detach(), metrics["meanflow_raw_mse"])
    assert metrics["meanflow_residual_rms_p99"] >= metrics["meanflow_residual_rms_p95"]
    assert all(not value.requires_grad and torch.isfinite(value) for value in metrics.values())


@pytest.mark.parametrize("unequal", [0., 1.])
def test_meanflow_correction_diagnostics_and_legacy_mse(tiny_config, unequal):
    cfg = dict(tiny_config["training"], unequal_time_probability=unequal, meanflow_weight_power=0.)
    target = torch.zeros(4, 3, 24)
    function = lambda z, r, t: z * .3 + t[:, None, None]
    torch.manual_seed(2)
    loss, metrics = meanflow_loss(function, target, cfg, return_metrics=True)
    assert metrics["meanflow_unequal_fraction"] == unequal
    assert (metrics["meanflow_correction_rms"] == 0) == (unequal == 0)
    torch.testing.assert_close(metrics["meanflow_correction_ratio"],
                               metrics["meanflow_correction_rms"] / metrics["meanflow_velocity_rms"])
    torch.testing.assert_close(loss, metrics["meanflow_raw_mse"])
    del cfg["meanflow_weight_power"], cfg["meanflow_weight_eps"]
    torch.manual_seed(2)
    torch.testing.assert_close(meanflow_loss(function, target, cfg), loss)


@pytest.mark.parametrize("section,name,value", [
    ("training", "meanflow_weight_power", -1.), ("training", "meanflow_weight_power", float("inf")),
    ("training", "meanflow_weight_eps", 0.), ("training", "meanflow_weight_eps", float("nan")),
    ("model", "time_max_period", .5), ("model", "time_mlp_init_std", 0.)])
def test_meanflow_stability_config_rejects_invalid_values(section, name, value):
    with pytest.raises(ValueError, match=name):
        load_config(overrides={section: {name: value}})


def test_time_condition_uses_official_unscaled_angular_frequencies(tiny_config):
    encoder = TimeCondition(tiny_config["model"]).double()
    bins = tiny_config["model"]["time_frequencies"]
    expected = 10000. ** (-torch.arange(bins, dtype=torch.float64) / bins)
    torch.testing.assert_close(encoder.frequencies, expected)
    time = torch.tensor([0., 1.], dtype=torch.float64)
    encoded, derivative = torch.func.jvp(encoder.embedding, (time,), (torch.ones_like(time),))
    phase = time[:, None] * encoder.frequencies
    torch.testing.assert_close(encoded, torch.cat((phase.cos(), phase.sin()), -1))
    torch.testing.assert_close(derivative, torch.cat((-phase.sin(), phase.cos()), -1) * encoder.frequencies.repeat(2))
    assert derivative.abs().max() <= 1
    assert encoder.mlps[0][0].weight.data_ptr() != encoder.mlps[1][0].weight.data_ptr()
    r = time * .3
    torch.testing.assert_close(encoder(r, time),
                               encoder.mlps[0](encoder.embedding(time)) + encoder.mlps[1](encoder.embedding(time - r)))


def test_visreg_global_invariance_and_distribution(tiny_config):
    torch.manual_seed(3)
    x = torch.randn(512, 24, requires_grad=True)
    healthy = visreg_regularizer(x, 64, 1e-4)
    collapsed = visreg_regularizer(x * .001, 64, 1e-4)
    assert collapsed["scale"] > healthy["scale"]
    view = {"cls": x.reshape(2, 256, 24), "cls_valid": torch.ones(2, 256, dtype=torch.bool)}
    _, components = global_visreg(view, view, tiny_config["training"])
    assert components["invariance"] == 0
    sum(healthy.values()).backward()
    assert torch.isfinite(x.grad).all()


def test_end_to_end_gradient_checkpoint_and_sampling(tiny_config):
    tiny_config["model"]["checkpoint_blocks"] = True
    model = WorldModel(tiny_config)
    batch = synthetic_batch(tiny_config)
    losses = model(batch)
    losses["loss"].backward()
    for parameter in (model.tokenizer.visual.stem.weight, model.tokenizer.table.stem.weight,
                      model.tokenizer.cube.stem.weight, model.adafuse.logits, model.output.weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    model.eval()
    encoded = model.encode(batch)
    output = model.sample_next(encoded["features"][:, -1], encoded["visible"][:, -1],
                               torch.zeros(1, 9, dtype=torch.long))
    assert output.shape == (1, 6, 24) and torch.isfinite(output).all()


def test_bf16_autocast_forward_jvp_backward(tiny_config):
    model = WorldModel(tiny_config)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        losses = model(synthetic_batch(tiny_config))
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])
    assert model.output.weight.grad is not None and torch.isfinite(model.output.weight.grad).all()


def test_padding_and_same_block_interaction(tiny_config):
    model = WorldModel(tiny_config).eval()
    batch = synthetic_batch(tiny_config)
    batch["block_valid"][:, -1] = False
    original = model.encode(batch)
    changed = deepcopy(batch)
    changed["cube"][:, 6:] += 100
    padded = model.encode(changed)
    torch.testing.assert_close(original["features"], padded["features"], rtol=0, atol=0)
    assert padded["cls"][:, -1].count_nonzero() == 0
    changed["cube"][:, :3] += 100
    exchanged = model.encode(changed)
    assert not torch.allclose(exchanged["features"][:, 0, 0], original["features"][:, 0, 0])


def enable_decoder_modulation(model):
    for module in model.decoder.modules():
        if hasattr(module, "modulation") and module.modulation is not None:
            torch.nn.init.normal_(module.modulation.weight, std=.01)


@pytest.mark.parametrize("resolution", [1, 2, 4, 8, 16])
def test_patch_downsampling_preserves_dc_and_center_phase(resolution):
    downsample = PatchDownsample(resolution)
    x = torch.randn(2, 3, resolution, resolution)
    torch.testing.assert_close(downsample(torch.ones_like(x)), torch.ones_like(downsample(x)))
    torch.testing.assert_close(downsample(x.flip(-1)).flip(-1), downsample(x), atol=2e-7, rtol=2e-6)
    if resolution > 1:
        grid = torch.arange(resolution)
        checkerboard = ((grid[:, None] + grid[None, :]) % 2).float() * 2 - 1
        assert downsample(checkerboard[None, None]).abs().max() == 0


def test_local_encoder_never_reads_neighboring_patch(tiny_config):
    tiny_config["model"]["image_size"] = [32, 64]
    model = WorldModel(tiny_config).eval()
    batch = synthetic_batch(tiny_config, blocks=2)
    batch["image"].requires_grad_()
    before = model.tokenizer(batch)
    changed = {name: value.detach().clone() for name, value in batch.items()}
    changed["image"][:, :3, :, :, 32:] += torch.randn_like(changed["image"][:, :3, :, :, 32:]) * 10
    after = model.tokenizer(changed)
    torch.testing.assert_close(before[:, 0, 0], after[:, 0, 0], rtol=0, atol=0)
    assert not torch.allclose(before[:, 0, 1], after[:, 0, 1])
    before[:, 0, 0].square().sum().backward()
    assert batch["image"].grad[:, :, :, :, 32:].count_nonzero() == 0
    assert batch["image"].grad[:, 3:].count_nonzero() == 0


def test_encoder_kernels_fit_each_resolution(tiny_config):
    tiny_config["model"]["encoder_kernels"] = [7, 7, 7, 7]
    model = WorldModel(tiny_config)
    assert [stage[0].kernel for stage in model.tokenizer.visual.stages] == [7, 3, 1, 1]
    for stage, resolution in zip(model.tokenizer.visual.stages, (8, 4, 2, 1)):
        x = torch.ones(1, stage[0].scale.numel(), resolution, resolution)
        output = stage(x)
        torch.testing.assert_close(output, output[:, :, :1, :1].expand_as(output))


def test_actions_are_ordered_adaln_conditions_only(tiny_config):
    model = WorldModel(tiny_config).eval()
    batch = synthetic_batch(tiny_config)
    encoded = model.encode(batch)
    changed = deepcopy(batch)
    changed["actions"][:] = 3
    other = model.encode(changed)
    torch.testing.assert_close(encoded["features"], other["features"], rtol=0, atol=0)
    actions = torch.tensor([[1, 1, 1, 2, 2, 2, 3, 3, 3]])
    reversed_actions = actions.flip(-1)
    assert not torch.allclose(model.action_condition(actions), model.action_condition(reversed_actions))
    enable_decoder_modulation(model)
    z = torch.randn(1, 6, 24)
    visible = torch.ones(1, 5, dtype=torch.bool)
    a = model.velocity(z, torch.tensor([.2]), torch.tensor([.7]), encoded["features"][:, -1], visible, actions)
    b = model.velocity(z, torch.tensor([.2]), torch.tensor([.7]), encoded["features"][:, -1], visible, reversed_actions)
    assert not torch.allclose(a, b)


def test_decoder_readonly_context_has_gradients_and_noise_is_frame_local(tiny_config):
    model = WorldModel(tiny_config).eval()
    enable_decoder_modulation(model)
    condition = torch.randn(2, 5, 24, requires_grad=True)
    saved = condition.detach().clone()
    visible = torch.ones(2, 5, dtype=torch.bool)
    visible[:, 0] = False
    z = torch.randn(2, 6, 24, requires_grad=True)
    actions = torch.zeros(2, 9, dtype=torch.long)
    observed = []
    handle = model.decoder[0].attn.register_forward_pre_hook(
        lambda module, inputs: observed.append((inputs[0].shape[1], inputs[3].features.shape[1])))
    r, t = torch.tensor([.2, .2]), torch.tensor([.7, .7])
    result = model.velocity(z, r, t, condition, visible, actions)
    handle.remove()
    assert observed == [(10, 9)]  # 5内容+4寄存器+CLS作Q；条件没有动作token
    torch.testing.assert_close(condition, saved, rtol=0, atol=0)
    changed = saved.clone()
    changed[:, 0] += torch.randn_like(changed[:, 0]) * 100
    masked = model.velocity(z, r, t, changed, visible, actions)
    torch.testing.assert_close(result, masked, rtol=0, atol=0)
    noise = z.detach().clone()
    noise[1] += torch.randn_like(noise[1]) * 10
    other = model.velocity(noise, r, t, condition, visible, actions)
    torch.testing.assert_close(result[0], other[0], rtol=0, atol=0)
    result[0].square().sum().backward()
    assert condition.grad[0, 1:].abs().sum() > 0
    assert condition.grad[:, 0].count_nonzero() == 0
    assert z.grad[1].count_nonzero() == 0


def test_temporal_rope_and_local_positions_align_condition_and_target(tiny_config):
    model = WorldModel(tiny_config).eval()
    assert not hasattr(model, "force_time")
    spatial, positions, _ = model.content_geometry(2049, torch.device("cpu"))
    torch.testing.assert_close(positions[0], positions[-1], rtol=0, atol=0)
    assert spatial[1:].count_nonzero() == 0
    context, target = model.decoder_layouts(torch.ones(1, 5, dtype=torch.bool))
    assert context.coordinates[:, 0].eq(0).all()
    assert target.coordinates[:, 0].eq(1).all()
    torch.testing.assert_close(context.coordinates[:5, 1:], target.coordinates[:5, 1:], rtol=0, atol=0)
    torch.testing.assert_close(context.position[:5], target.position[:5], rtol=0, atol=0)
    q = torch.ones(1, 2, 10, 12)
    rotated = model.decoder[0].attn.rotate(q, target)
    torch.testing.assert_close(rotated[:, :, 1:5, 4:], q[:, :, 1:5, 4:], rtol=0, atol=0)
    assert not torch.allclose(rotated[:, :, 1:5, :4], q[:, :, 1:5, :4])


def test_adaptive_low_layer_preserves_small_gate_amplitude(tiny_config):
    model = WorldModel(tiny_config).double().eval()
    layer = model.decoder[0].low[0]
    _, layout = model.decoder_layouts(torch.ones(1, 5, dtype=torch.bool))
    x = torch.randn(1, 10, 24, dtype=torch.float64)
    condition = torch.zeros(1, 24, dtype=torch.float64)
    assert layer(x, layout, condition).count_nonzero() == 0
    with torch.no_grad():
        layer.attn_norm.modulation.bias[-12:] = .001
        layer.ffn_norm.modulation.bias[-12:] = .001
    first = layer(x, layout, condition)
    finer = deepcopy(layer)
    for module in finer.modules():
        if hasattr(module, "eps"):
            module.eps = 1e-8
    # 小门控增量不应被1/sqrt(eps)放大，结果不能强依赖归一化epsilon。
    torch.testing.assert_close(finer(x, layout, condition), first, atol=1e-7, rtol=.001)
    with torch.no_grad():
        layer.attn_norm.modulation.bias[-12:] = .002
        layer.ffn_norm.modulation.bias[-12:] = .002
    second = layer(x, layout, condition)
    assert first.norm() > 0
    torch.testing.assert_close(second, first * 2, atol=2e-5, rtol=.02)
