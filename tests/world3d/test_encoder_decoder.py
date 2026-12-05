"""验证 3DWS 模型空间契约、纹理、数组训练和断点恢复。"""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.nn import functional as F

from config import load_config
from data import ArrayArchiveWriter
from data.world3d import split_episodes
from src.model.world3d.encoder_decoder import PointCloudAutoencoder
from src.model.world3d.encoder_decoder.losses import (PointTargets, complete_assignment, coordinate_loss,
                                                      reconstruction_terms, texture_sample)
from src.model.world3d.encoder_decoder.model import normalize_xyz, pixel_shuffle_3d
from src.model.world3d.encoder_decoder.sparse import (PointBlock, SparseBlock, SparseDownsample, point_neighborhood,
                                                     voxel_coordinates)
from src.training.world3d.encoder_decoder import load_model, train


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def settings():
    return load_config(overrides={"world3d_encoder_decoder": {"grid_size": [8, 8, 8],
                                                             "gaussians_per_voxel": 2,
                                                             "batch_size": 1}})["world3d_encoder_decoder"]


@pytest.mark.parametrize("kernel_size", [3, 7])
def test_sparse_convolutions_and_shuffle_match_dense(kernel_size):
    shape = (8, 6, 4)
    keys = torch.tensor([0, 1, 4, 46, 142, 191])
    values = torch.randn(len(keys), 2, requires_grad=True)
    dense = values.new_zeros((192, 2)).index_copy(0, keys, values).T.reshape(1, 2, *shape)
    block = SparseBlock(2, 2, kernel_size)
    kernel = block.kernel.T.reshape(2, 1, kernel_size, kernel_size, kernel_size)
    reference = F.conv3d(dense, kernel, padding=kernel_size // 2, groups=2).reshape(2, -1).T[keys]
    expected = values + block.mix(reference)
    observed = block(values, keys, shape)
    torch.testing.assert_close(observed, expected)
    torch.testing.assert_close(torch.autograd.grad(observed.square().sum(), values, retain_graph=True)[0],
                               torch.autograd.grad(expected.square().sum(), values, retain_graph=True)[0])
    down = SparseDownsample(2, 3)
    result, parents = down(values, keys, shape)
    kernel = down.projections.permute(1, 2, 0).reshape(3, 2, 2, 2, 2)
    dense_result = F.conv3d(dense, kernel, stride=2).reshape(3, -1).T
    expected_down = down.norm(dense_result[parents])
    torch.testing.assert_close(result, expected_down)
    torch.testing.assert_close(torch.autograd.grad(result.square().sum(), values, retain_graph=True)[0],
                               torch.autograd.grad(expected_down.square().sum(), values)[0])
    shuffled = pixel_shuffle_3d(torch.arange(8).view(1, 8, 1, 1, 1), 1)
    assert shuffled.shape == (1, 1, 2, 2, 2) and shuffled.flatten().tolist() == list(range(8))


def test_point_layout_gap_and_full_decode():
    cfg = settings()
    cfg["grid_size"] = [16, 16, 16]
    model = PointCloudAutoencoder(cfg)
    assert [block.kernel[2].out_features for block in model.point_blocks] == [8, 8, 16, 16]
    assert (model.point_expand.in_features, model.point_expand.out_features) == (8, 16)
    assert (model.voxel_projection.in_features, model.voxel_projection.out_features) == (16, 8)
    assert [len(stage) for stage in model.sparse] == [1, 1, 4, 1]
    assert [[block.kernel.shape for block in stage] for stage in model.sparse] == [
        [(343, 8)], [(343, 16)], [(27, 64)] * 4, [(27, 128)]
    ]
    assert [[block.depthwise.kernel_size[0] for block in stage] for stage in model.refine] == [
        [3] * 2, [3] * 4, [7] * 3, [7] * 2
    ]
    bounds = torch.tensor([[0., 1., 2.], [1., 3., 6.]])
    lo, hi = normalize_xyz(bounds, bounds)
    torch.testing.assert_close(lo, torch.full((3,), -1.))
    torch.testing.assert_close(hi, torch.ones(3))
    xyz = torch.tensor([[-.96, -.93, -.94], [-.95, -.94, -.94]])
    other = xyz.clone()
    other[1, 1] += .05
    rgb = torch.full((2, 3), 128, dtype=torch.uint8)
    src, dest = point_neighborhood(xyz, torch.zeros(2, dtype=torch.long), 1)
    assert set(zip(src.tolist(), dest.tolist())) == {(0, 0), (1, 0), (0, 1), (1, 1)}
    last, fills = [], []
    first_hook = model.sparse[-1][-1].register_forward_hook(lambda _module, _args, result: last.append(result))
    second_hook = model.fill.register_forward_pre_hook(lambda _module, args: fills.append(args[0]))
    latent = model.encode_normalized([xyz, other, xyz[:0]], [rgb, rgb, rgb[:0]])
    first_hook.remove()
    second_hook.remove()
    assert latent.shape == (3, 32, 2, 2, 2)
    assert not torch.allclose(latent[0], latent[1])
    torch.testing.assert_close(fills[0][:, :128], last[0].mean(0).expand(len(fills[0]), -1))
    assert not fills[2][:, :128].any()
    torch.testing.assert_close(latent.norm(dim=1), torch.ones(3, 2, 2, 2))
    decoded = model.decode(torch.zeros_like(latent))
    with pytest.raises(ValueError, match=r"\[B,32,2,2,2\]"):
        model.decode(torch.zeros(1, 8, 2, 2, 2))
    with pytest.raises(ValueError, match="latent_channels"):
        load_config(overrides={"world3d_encoder_decoder": {"latent_channels": 0}})
    assert [value.shape[-3:] for value in decoded.occupancy] == list(reversed(model.sizes))
    gs = decoded.gaussians
    assert gs.texture.shape == (3, 16, 16, 16, 2, 2, 2, 3)
    assert (gs.scale > 0).all() and (gs.scale[..., 2] <= gs.scale[..., :2].amin(-1)).all()
    torch.testing.assert_close(gs.rotation.norm(dim=-1), torch.ones_like(gs.opacity))


@pytest.mark.parametrize("channels", [8, 16])
def test_point_kernel_zero_output_and_learns(channels):
    torch.manual_seed(0)
    block = PointBlock(channels)
    features = torch.randn(2, channels)
    local = torch.tensor([[-.2, .3, -.4], [.2, -.4, .5]])
    source, target = point_neighborhood(local, torch.zeros(2, dtype=torch.long), 1)
    delta = (local[source] - local[target]) / 2
    optimizer = torch.optim.AdamW(block.parameters(), lr=3e-4)
    assert not block.kernel(delta).any()
    block(features, source, target, delta).square().mean().backward()
    assert not block.kernel[0].weight.grad.any()
    assert block.kernel[2].weight.grad.norm() > 0
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    block(features, source, target, delta).square().mean().backward()
    assert block.kernel[0].weight.grad.norm() > 0


def test_assignment_texture_and_empty_supervision():
    pytest.importorskip("scipy")
    src, dst = complete_assignment(np.array([[0., 2.], [1., 0.], [3., 1.]]))
    assert set(src) == {0, 1, 2} and len(set(dst)) == 2
    texture = torch.tensor([[[1., 0., 0.], [0., 1., 0.]], [[0., 0., 1.], [1., 1., 1.]]])
    torch.testing.assert_close(texture_sample(texture, torch.tensor([.5, .5])), torch.full((3,), .5))
    torch.testing.assert_close(texture_sample(texture, torch.tensor([1., 0.])), texture[1, 0])
    cfg = settings()
    model = PointCloudAutoencoder(cfg)
    target = PointTargets(torch.empty(0, 3), torch.empty(0, 3, dtype=torch.uint8), model.sizes)
    outputs = model.decode(torch.zeros(1, 32, 1, 1, 1))
    terms, _ = reconstruction_terms(outputs, [target], cfg)
    assert terms["background"] > 0 and terms["occupancy"] > 0
    assert terms["coordinates"] == terms["color"] == 0
    xyz = torch.tensor([[-.9, -.9, .9], [-.9, -.6, -.9]])
    isolated = PointTargets(xyz, torch.zeros((2, 3), dtype=torch.uint8), model.sizes)
    assert (isolated.neighbors >= 0).sum(1).tolist() == [1, 1]


@torch.no_grad()
def test_gaussian_centers_can_match_across_neighboring_voxels():
    pytest.importorskip("scipy")
    model = PointCloudAutoencoder(settings())
    model.splat_head.weight.zero_()
    offset = torch.full((3,), 2 / 3).atanh()
    model.splat_head.bias.view(2, 23)[:, :3].copy_(torch.stack((offset, -offset)))
    gaussian = model.decode(torch.zeros(1, 32, 1, 1, 1)).gaussians
    xyz = torch.tensor([[-.125, -.125, -.125], [.125, .125, .125]])
    centers = torch.stack((gaussian.center[0, 3, 3, 3, 0], gaussian.center[0, 4, 4, 4, 1]))[:, None]
    torch.testing.assert_close(centers[:, 0], xyz.flip(0), atol=1e-6, rtol=0)
    target = PointTargets(xyz, torch.zeros((2, 3), dtype=torch.uint8), model.sizes)
    torch.testing.assert_close(coordinate_loss(centers, target), torch.zeros(()))
    assert (gaussian.center.abs() <= 1).all()
    near_edge = torch.full((3,), 1 - (1 - 2 / 3) / 8)
    torch.testing.assert_close(gaussian.center[0, 0, 0, 0, 1], -near_edge)
    torch.testing.assert_close(gaussian.center[0, 7, 7, 7, 0], near_edge)
    model.splat_head.bias.view(2, 23)[0, :3].fill_(20)
    model.splat_head.bias.view(2, 23)[1, :3].fill_(-20)
    centers = model.decode(torch.zeros(1, 32, 1, 1, 1)).gaussians.center[0]
    anchors = torch.stack(torch.meshgrid(*[torch.arange(8)] * 3, indexing="ij"), dim=-1)
    assert (centers.abs() <= 1).all()
    assert ((voxel_coordinates(centers, (8, 8, 8)) - anchors[..., None, :]).abs() <= 1).all()


def test_epoch_rotation_mid_epoch_resume_and_reload(tmp_path):
    pytest.importorskip("scipy")
    data = tmp_path / "episodes"
    data.mkdir()
    archive = load_config()["storage"]["numeric_export"]
    bounds = [[0., 0., 0.], [1., 1., 1.]]
    for episode in range(2):
        description = {"task": {"workspace": bounds}}
        attributes = {"pipeline": "world3d", "bundle_id": f"{episode:064x}"}
        with ArrayArchiveWriter(data / f"{episode}.h5", archive, description, attributes) as writer:
            xyz = np.array([[.1, .1, .1], [.11, .12, .13], [.51, .52, .52]], np.float32)
            rgb = np.full_like(xyz, 127, dtype=np.uint8)
            writer.write(0, {"point_cloud/xyz": xyz, "point_cloud/color": rgb}, {}, {})
            writer.write(1, {}, {}, {})
            writer.write(2, {"point_cloud/xyz": xyz, "point_cloud/color": rgb}, {}, {})
    from shutil import copyfile
    duplicate = data / "duplicate.h5"
    copyfile(data / "0.h5", duplicate)
    distinct = split_episodes(data, .1, 0)
    assert sorted(map(len, distinct.values())) == [1, 2]
    assert len({tuple(entry["identity"]) for batch in distinct.values() if len(batch) == 2 for entry in batch}) == 1
    duplicate.unlink()
    cfg = {**settings(), "data": str(data), "device": "cpu", "epochs": 6, "max_steps": 1,
           "output": str(tmp_path / "resumed"), "latent_channels": 16}
    first = train(cfg)
    assert first["step"] == 1 and first["epoch"] == 0
    assert Path(first["checkpoint"]).name == "last.pt"
    assert load_model(first["checkpoint"], "cpu").decoder_input.in_channels == 16
    with pytest.raises(ValueError, match="latent_channels: 16"):
        train({**cfg, "latent_channels": 32}, resume="latest")
    widened = train({**cfg, "latent_channels": 32, "output": str(tmp_path / "widened")})
    assert load_model(widened["checkpoint"], "cpu").decoder_input.in_channels == 32
    continued = train({**cfg, "max_steps": 0}, resume="latest")
    uninterrupted = train({**cfg, "max_steps": 0, "output": str(tmp_path / "baseline")})
    left = torch.load(continued["checkpoint"], weights_only=True)
    right = torch.load(uninterrupted["checkpoint"], weights_only=True)
    assert left["version"] == right["version"] == 5
    assert left["settings"]["latent_channels"] == 16
    assert continued["step"] == uninterrupted["step"] == 12
    assert all(torch.equal(tensor, right["model"][name]) for name, tensor in left["model"].items())
    resume_dir = Path(cfg["output"])
    assert sorted(p.name for p in resume_dir.glob("*.pt")) == [f"epoch_{i:06d}.pt" for i in range(2, 7)]
    logs = [json.loads(line) for line in (resume_dir / "metrics.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in logs] == list(range(1, 7))
    assert all(row["validation"]["color"] >= 0 for row in logs)
    model = load_model(continued["checkpoint"], "cpu")
    assert model.decode(torch.zeros(1, 16, 1, 1, 1)).gaussians.opacity.shape == (1, 8, 8, 8, 2)
    legacy = tmp_path / "legacy.pt"
    torch.save({**left, "version": 4}, legacy)
    previous = load_model(legacy, "cpu")
    with torch.no_grad():
        previous.splat_head.weight.zero_()
        previous.splat_head.bias.fill_(1)
        center = previous.decode(torch.zeros(1, 16, 1, 1, 1)).gaussians.center[0, 3, 3, 3, 0]
        torch.testing.assert_close(center, torch.full((3,), -.125 + np.tanh(1) / 8))
    with pytest.raises(ValueError, match="版本 4"):
        train(cfg, resume=legacy)
    torch.save({"kind": "world3d_encoder_decoder", "version": 3}, legacy)
    with pytest.raises(ValueError, match="版本 3"):
        load_model(legacy, "cpu")
