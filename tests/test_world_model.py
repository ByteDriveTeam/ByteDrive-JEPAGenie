"""验证块因果、查询内容隔离、寄存器、固定概率掩码及MeanFlow梯度。

模块: tests/test_world_model.py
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
from src.model.layers import AdaFuse, Attention, Layout
from src.model.losses import meanflow_loss, visreg_regularizer, global_visreg
from src.model.world_model import sample_visibility


@pytest.fixture
def tiny_config():
    return load_config(overrides={
        "model": {"dim": 24, "heads": 2, "low_dim": 12, "low_heads": 2, "blocks": 2,
                  "decoder_blocks": 1, "image_size": [32, 32], "force_size": [32, 32],
                  "max_blocks": 16, "query_chunk": 7, "checkpoint_blocks": False, "time_frequencies": 4},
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
        # 高频编码需要足够小的差分步长。
        eps = 1e-7
        difference = (function(z + eps * tangent, r, t + eps) - function(z - eps * tangent, r, t - eps)) / (2 * eps)
    torch.testing.assert_close(derivative, difference, atol=1e-4, rtol=1e-4)


def test_full_meanflow_target_is_stopped(tiny_config):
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
    expected = (error[:, :-1].mean() + error[:, -1].mean()) / 2
    reference = torch.autograd.grad(expected, (target, scale))
    for actual, wanted in zip(gradient, reference):
        torch.testing.assert_close(actual, wanted)
    assert gradient[0].abs().sum() > 0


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
    for parameter in (model.tokenizer.visual.weight, model.tokenizer.table.weight,
                      model.tokenizer.cube.weight, model.adafuse.logits, model.output.weight):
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
