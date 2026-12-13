"""验证 3DWS 打包编码、Gaussian 监督、分图反传和断点恢复。

模块: tests/world3d/test_encoder_decoder.py
依赖: pytest, numpy, torch, config, data, src.model, src.training
读取配置: world3d_encoder_decoder, storage.numeric_export
对外接口: —
"""

from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
import weakref

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.nn import functional as F

from config import load_config
from data import ArrayArchiveWriter
from data.world3d import CloudFrames, split_episodes
from src.model.world3d.encoder_decoder import (PointCloudAutoencoder, orthonormalize_6d, rotation_matrix)
from src.model.world3d.encoder_decoder import losses, sparse
from src.model.world3d.encoder_decoder.losses import (PointTargets, augmented_view, compute_point_weights,
                                                      consistency_loss, coordinate_loss, point_color,
                                                      reconstruction_terms, scheduled_loss_weights, texture_sample)
from src.model.world3d.encoder_decoder.model import FuseBlock, icnr_init_3d, normalize_xyz, pixel_shuffle_3d
from src.model.world3d.encoder_decoder.sparse import (PointBlock, SparseBlock, SparseDownsample, flat_index,
                                                     point_neighborhood, voxel_coordinates)
from src.training.world3d.encoder_decoder import load_model, train
from src.training.distributed import DistributedRun
from src.training.world3d.encoder_decoder.cloud_batches import cloud_loader
from src.training.world3d.encoder_decoder.engine import _evaluate, _step


UNIT_BOUNDS = torch.tensor([[-1., -1., -1.], [1., 1., 1.]])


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
    values = torch.randn(len(keys), 2, dtype=torch.float64, requires_grad=True)
    dense = values.new_zeros((192, 2)).index_copy(0, keys, values).T.reshape(1, 2, *shape)
    block = SparseBlock(2, 2, kernel_size).double()
    kernel = block.kernel.T.reshape(2, 1, kernel_size, kernel_size, kernel_size)
    reference = F.conv3d(dense, kernel, padding=kernel_size // 2, groups=2).reshape(2, -1).T[keys]
    expected = values + block.mix(reference)
    observed = block(values, keys, shape)
    torch.testing.assert_close(observed, expected)
    torch.testing.assert_close(torch.autograd.grad(observed.square().sum(), values, retain_graph=True)[0],
                               torch.autograd.grad(expected.square().sum(), values, retain_graph=True)[0])
    down = SparseDownsample(2, 3).double()
    result, parents = down(values, keys, shape)
    kernel = down.projections.permute(1, 2, 0).reshape(3, 2, 2, 2, 2)
    dense_result = F.conv3d(dense, kernel, stride=2).reshape(3, -1).T
    expected_down = down.norm(dense_result[parents])
    torch.testing.assert_close(result, expected_down)
    torch.testing.assert_close(torch.autograd.grad(result.square().sum(), values, retain_graph=True)[0],
                               torch.autograd.grad(expected_down.square().sum(), values)[0])
    shuffled = pixel_shuffle_3d(torch.arange(8).view(1, 8, 1, 1, 1), 1)
    assert shuffled.shape == (1, 1, 2, 2, 2) and shuffled.flatten().tolist() == list(range(8))


def test_sparse_rulebook_matches_dense_across_chunks_and_batch_items(monkeypatch):
    shape = (8, 10, 8)
    volume = 640
    keys = torch.cat((torch.arange(520), 2 * volume + torch.tensor([0, 1, 511, 512, 639])))
    features = torch.randn(len(keys), 3, dtype=torch.float64, requires_grad=True)
    blocks = [SparseBlock(3, 2, 3).double() for _ in range(2)]
    dense_rb = blocks[0].build_rulebook(keys, shape, batch_size=3)
    assert isinstance(dense_rb, sparse._DenseRulebook)
    actual_dense = expected = features
    for block in blocks:
        actual_dense = block(actual_dense, rulebook=dense_rb)
        dense = expected.new_zeros((3 * volume, 3)).index_copy(0, keys, expected)
        dense = dense.view(3, *shape, 3).movedim(-1, 1)
        kernel = block.kernel.T.reshape(3, 1, 3, 3, 3)
        spatial = F.conv3d(dense, kernel, padding=1, groups=3).movedim(1, -1).reshape(-1, 3)
        expected = expected + block.mix(spatial[keys])
    torch.testing.assert_close(actual_dense, expected)
    inputs = (features, *(block.kernel for block in blocks))
    torch.testing.assert_close(torch.autograd.grad(actual_dense.square().sum(), inputs, retain_graph=True),
                               torch.autograd.grad(expected.square().sum(), inputs, retain_graph=True))

    monkeypatch.setattr(sparse, "_SPARSE_DENSE_BUDGET", 0)
    monkeypatch.setattr(sparse, "_SPARSE_PAIR_BUDGET", 27 * 256)
    sparse_rb = blocks[0].build_rulebook(keys, shape, batch_size=3)
    assert isinstance(sparse_rb, sparse._SparseRulebook)
    assert len(sparse_rb.chunks) == 3
    actual_sparse = features
    for block in blocks:
        actual_sparse = block(actual_sparse, rulebook=sparse_rb)
    torch.testing.assert_close(actual_sparse, expected)
    torch.testing.assert_close(torch.autograd.grad(actual_sparse.square().sum(), inputs),
                               torch.autograd.grad(expected.square().sum(), inputs))


def test_sparse_empty_inputs_and_ncdhw_gather_path(monkeypatch):
    block = SparseBlock(4, 2, 3).double()
    down = SparseDownsample(4, 6).double()
    empty_features = torch.empty(0, 4, dtype=torch.float64, requires_grad=True)
    empty_keys = torch.empty(0, dtype=torch.long)
    block_out = block(empty_features, empty_keys, (4, 4, 4), batch_size=2)
    assert block_out.shape == (0, 4)
    down_out, parents = down(empty_features, empty_keys, (4, 4, 4))
    assert down_out.shape == (0, 6) and len(parents) == 0
    assert torch.autograd.grad(block_out.sum() + down_out.sum(), (empty_features,))[0].shape == (0, 4)

    shape = (8, 8, 8)
    keys = torch.tensor([0, 7, 65, 511])
    features = torch.randn(len(keys), 4, dtype=torch.float64, requires_grad=True)
    expected = block(features, keys, shape)
    orig_conv3d = F.conv3d
    monkeypatch.setattr(F, "conv3d", lambda *args, **kwargs: orig_conv3d(*args, **kwargs).contiguous())
    observed = block(features, keys, shape)
    torch.testing.assert_close(observed, expected)
    torch.testing.assert_close(
        torch.autograd.grad(observed.square().sum(), (features, block.kernel)),
        torch.autograd.grad(expected.square().sum(), (features, block.kernel)),
    )


def test_encoder_avoids_sync_and_small_kernel_bottlenecks(monkeypatch):
    cfg = {**settings(), "grid_size": [16, 16, 16]}
    model = PointCloudAutoencoder(cfg).eval()
    gen = torch.Generator().manual_seed(17)
    xyz = [torch.rand((180, 3), generator=gen) * 1.8 - 0.9,
           torch.rand((190, 3), generator=gen) * 1.8 - 0.9]
    rgb = [torch.randint(256, pts.shape, dtype=torch.uint8, generator=gen) for pts in xyz]
    bounds = UNIT_BOUNDS.expand(2, -1, -1)

    # 直接通过 encode_normalized 对照点邻域与同步计数。
    stats = {"pn_unique": 0, "total_unique": 0, "rb_where": 0, "down_bool_index": 0}
    in_pn = False
    in_rb = False
    in_down = False
    orig_unique = torch.Tensor.unique
    orig_where = torch.where
    orig_getitem = torch.Tensor.__getitem__
    orig_pn = sparse.point_neighborhood
    orig_rb = SparseBlock.build_rulebook
    orig_down = SparseDownsample.forward

    def tracked_unique(self, *args, **kwargs):
        stats["total_unique"] += 1
        if in_pn:
            stats["pn_unique"] += 1
        return orig_unique(self, *args, **kwargs)

    def tracked_where(*args, **kwargs):
        if in_rb and len(args) == 1:
            stats["rb_where"] += 1
        return orig_where(*args, **kwargs)

    def tracked_getitem(self, key):
        if in_down and isinstance(key, torch.Tensor) and key.dtype == torch.bool:
            stats["down_bool_index"] += 1
        return orig_getitem(self, key)

    def tracked_pn(*args, **kwargs):
        nonlocal in_pn
        in_pn = True
        try:
            return orig_pn(*args, **kwargs)
        finally:
            in_pn = False

    def tracked_rb(self, *args, **kwargs):
        nonlocal in_rb
        in_rb = True
        try:
            return orig_rb(self, *args, **kwargs)
        finally:
            in_rb = False

    def tracked_down(self, *args, **kwargs):
        nonlocal in_down
        in_down = True
        try:
            return orig_down(self, *args, **kwargs)
        finally:
            in_down = False

    monkeypatch.setattr(torch.Tensor, "unique", tracked_unique)
    monkeypatch.setattr(torch, "where", tracked_where)
    monkeypatch.setattr(torch.Tensor, "__getitem__", tracked_getitem)
    monkeypatch.setattr(sparse, "point_neighborhood", tracked_pn)
    monkeypatch.setattr("src.model.world3d.encoder_decoder.model.point_neighborhood", tracked_pn)
    monkeypatch.setattr(SparseBlock, "build_rulebook", tracked_rb)
    monkeypatch.setattr(SparseDownsample, "forward", tracked_down)

    with torch.no_grad():
        latent = model.encode_normalized(xyz, rgb, bounds)
    assert latent.shape == (2, cfg["latent_channels"], 2, 2, 2)
    assert stats["pn_unique"] == 0
    assert stats["total_unique"] == 1 + len(model.down)
    assert stats["rb_where"] == 0
    assert stats["down_bool_index"] == 0

    # 验证 >256 点的邻域搜索结果与暴力距离完全一致。
    positions = torch.cat(xyz) * 8.0
    batches = torch.arange(2).repeat_interleave(torch.tensor([len(p) for p in xyz]))
    voxel_coords = voxel_coordinates(torch.cat(xyz), (16, 16, 16))
    keys, inverse = (batches * 4096 + flat_index(voxel_coords, (16, 16, 16))).unique(
        sorted=True, return_inverse=True)
    neighborhoods = point_neighborhood(positions, keys, inverse, (16, 16, 16), batch_size=2)
    same_batch = batches[:, None] == batches[None, :]
    allowed = same_batch & ((voxel_coords[:, None] - voxel_coords).abs() <= 3).all(-1)
    distances = (positions[:, None] - positions).square().sum(-1)
    distances.fill_diagonal_(-1)
    expected = distances.masked_fill(~allowed, torch.inf).sort().values[:, :16]
    for idx, row in enumerate(expected):
        nbrs = neighborhoods[idx][neighborhoods[idx] >= 0]
        assert len(nbrs) == len(nbrs.unique()) and idx in nbrs
        torch.testing.assert_close(distances[idx, nbrs].sort().values, row[row.isfinite()])


def test_packed_encoder_builds_one_rulebook_per_level(monkeypatch):
    model = PointCloudAutoencoder(settings())
    original = SparseBlock.build_rulebook
    builders = []

    def record(block, *args):
        builders.append(block)
        return original(block, *args)

    monkeypatch.setattr(SparseBlock, "build_rulebook", record)
    xyz = torch.tensor([[.1, .2, .3], [-.2, -.3, -.4]])
    rgb = torch.zeros_like(xyz, dtype=torch.uint8)
    with torch.no_grad():
        model.encode_normalized((xyz, xyz[:0]), (rgb, rgb[:0]), UNIT_BOUNDS.expand(2, -1, -1))
    assert builders == [blocks[0] for blocks in model.sparse]
    assert len(model.sparse[2]) == 4


@pytest.mark.parametrize("pair_budget", [19, 262144])
def test_point_neighborhood_matches_brute_force(monkeypatch, pair_budget):
    monkeypatch.setattr(sparse, "_POINT_PAIR_BUDGET", pair_budget)
    actual_distances = sparse._point_distances

    def check_budget(sites, queries, candidates, valid):
        assert candidates.numel() <= pair_budget
        return actual_distances(sites, queries, candidates, valid)

    monkeypatch.setattr(sparse, "_point_distances", check_budget)
    shape = (8, 16, 8)
    random = torch.Generator().manual_seed(42)
    positions = torch.cat((
        torch.tensor([[.25, 12.25, .25], [3.25, 15.25, 3.25], [4.25, 12.25, .25], [8., 16., 8.]]),
        torch.full((25, 3), 1.25),
        4 * torch.rand(35, 3, generator=random),
    ))
    coordinates = positions.long().minimum(torch.tensor(shape) - 1)
    keys, inverse = flat_index(coordinates, shape).unique(return_inverse=True)
    neighborhoods = point_neighborhood(positions, keys, inverse, shape)
    allowed = ((coordinates[:, None] - coordinates).abs() <= 3).all(-1)
    distances = (positions[:, None] - positions).square().sum(-1)
    distances.fill_diagonal_(-1)
    expected = distances.masked_fill(~allowed, torch.inf).sort().values[:, :16]
    for index, row in enumerate(expected):
        neighbors = neighborhoods[index][neighborhoods[index] >= 0]
        assert len(neighbors) == len(neighbors.unique()) and index in neighbors
        assert allowed[index, neighbors].all()
        torch.testing.assert_close(distances[index, neighbors].sort().values, row[row.isfinite()])
    assert set(neighborhoods[0].tolist()) == {-1, 0, 1}


def test_point_neighborhood_checks_outer_shells_even_with_sixteen_points(monkeypatch):
    size = (16, 8, 8)
    volume = 16 * 8 * 8
    query = torch.tensor([[4.95, 4.95, 4.95]])
    cloud = torch.cat((query, torch.full((15, 3), 3.),
                       torch.tensor([[6., 4.95, 4.95], [7., 4.95, 4.95], [8., 4.95, 4.95]])))
    # 重叠的第二份点云用于检查搜索的批隔离。
    positions = torch.cat((cloud, query))
    packed = flat_index(positions.long(), size)
    packed[-1] += 2 * volume
    keys, inverse = packed.unique(return_inverse=True)
    actual_distances = sparse._point_distances
    examined = []

    def record(sites, queries, candidates, valid):
        examined.extend(candidates[queries == 0][valid[queries == 0]].tolist())
        return actual_distances(sites, queries, candidates, valid)

    monkeypatch.setattr(sparse, "_point_distances", record)
    result = point_neighborhood(positions, keys, inverse, size, batch_size=3)
    assert sorted(examined) == list(range(18))
    assert {0, 16, 17} <= set(result[0].tolist())
    assert len(result[0].unique()) == 16
    assert set(result[-1].tolist()) == {-1, 19}
    assert (result[:-1] < 19).all()


def test_point_neighborhood_expands_at_exact_cutoff_tie(monkeypatch):
    size = (8, 8, 8)
    positions = torch.cat((torch.tensor([[3.5, .5, .5]]),
                           torch.tensor([[2., .5, .5]]).expand(15, -1),
                           torch.tensor([[5., .5, .5]])))
    keys, inverse = flat_index(positions.long(), size).unique(return_inverse=True)
    actual_distances = sparse._point_distances
    outer_examined = []

    def record(sites, queries, candidates, valid):
        outer_examined.append(((candidates == 16) & valid & (queries[:, None] == 0)).any().item())
        return actual_distances(sites, queries, candidates, valid)

    monkeypatch.setattr(sparse, "_point_distances", record)
    result = point_neighborhood(positions, keys, inverse, size)
    assert any(outer_examined)
    assert 0 in result[0] and len(result[0].unique()) == 16


@pytest.mark.parametrize("pair_budget", [19, 262144])
def test_point_neighborhood_anisotropic_matches_metric_brute_force(monkeypatch, pair_budget):
    monkeypatch.setattr(sparse, "_POINT_PAIR_BUDGET", pair_budget)
    actual_distances = sparse._point_distances
    s2_query = 40 + 17
    s2_outer_examined = []

    def check_budget(sites, queries, candidates, valid):
        assert candidates.numel() <= pair_budget
        s2_outer_examined.append(((candidates == s2_query + 16) & valid & (queries[:, None] == s2_query)).any().item())
        return actual_distances(sites, queries, candidates, valid)

    monkeypatch.setattr(sparse, "_point_distances", check_budget)
    size = (8, 8, 8)
    volume = 8 * 8 * 8
    scales = torch.tensor([[1.074074, 1.0, 1.148148], [3.0, 1.0, 1.0], [1.0, 2.5, 1.5]])
    random = torch.Generator().manual_seed(7)
    sample0 = 8 * torch.rand(40, 3, generator=random)
    # 样本 1：1 格壳内已有 16 点但 X 轴缩放导致物理更远，迫使扩展到 2 格壳选入 Y 轴点。
    sample1 = torch.cat((
        torch.tensor([[3.5, 3.5, 3.5]]),
        torch.tensor([[2.6, 3.5, 3.5]]).expand(15, -1),
        torch.tensor([[3.5, 5.1, 3.5]]),
    ))
    # 样本 2：1 格壳截断距离与 2 格壳外点精确相等时仍继续搜索外层壳。
    sample2 = torch.cat((
        torch.tensor([[3.5, 3.5, 3.5]]),
        torch.tensor([[2.0, 3.5, 3.5]]).expand(15, -1),
        torch.tensor([[5.0, 3.5, 3.5]]),
    ))
    clouds = (sample0, sample1, sample2)
    voxel_pos = torch.cat(clouds)
    batches = torch.arange(len(clouds)).repeat_interleave(torch.tensor([len(c) for c in clouds]))
    coords = voxel_pos.long().clamp_min(0).minimum(torch.tensor(size) - 1)
    positions = voxel_pos * scales[batches]
    keys, inverse = (batches * volume + flat_index(coords, size)).unique(sorted=True, return_inverse=True)
    neighborhoods = point_neighborhood(positions, keys, inverse, size, batch_size=len(clouds), voxel_scale=scales)
    same_batch = batches[:, None] == batches[None, :]
    allowed = same_batch & ((coords[:, None] - coords).abs() <= 3).all(-1)
    distances = (positions[:, None] - positions).square().sum(-1)
    distances.fill_diagonal_(-1)
    expected = distances.masked_fill(~allowed, torch.inf).sort().values[:, :16]
    for index, row in enumerate(expected):
        neighbors = neighborhoods[index][neighborhoods[index] >= 0]
        assert len(neighbors) == len(neighbors.unique()) and index in neighbors
        assert allowed[index, neighbors].all()
        torch.testing.assert_close(distances[index, neighbors].sort().values, row[row.isfinite()])
    assert (len(sample0) + 16) in neighborhoods[len(sample0)]
    assert any(s2_outer_examined)
    assert len(neighborhoods[s2_query].unique()) == 16
    with pytest.raises(ValueError, match="voxel_scale"):
        point_neighborhood(positions, keys, inverse, size, batch_size=3, voxel_scale=scales[:2])
    with pytest.raises(ValueError, match="voxel_scale"):
        point_neighborhood(positions, keys, inverse, size, batch_size=3, voxel_scale=torch.tensor([1.0, 0.0, 1.0]))


def test_encoder_point_neighborhood_and_delta_are_isotropic_in_world_meters():
    cfg = load_config()
    workspace = cfg["world3d"]["workspace"]
    bounds = torch.tensor([workspace["lower"], workspace["upper"]], dtype=torch.float32)
    model = PointCloudAutoencoder(cfg["world3d_encoder_decoder"]).eval()
    size = torch.tensor(model.sizes[0], dtype=torch.float32)
    edge = (bounds[1] - bounds[0]).div(size).amin()
    query = torch.tensor([[0.0, 0.0, 0.10]])
    near = torch.tensor([[0.001, 0.0, 0.10]]).expand(14, -1)
    y_candidate = torch.tensor([[0.0, 0.0110, 0.10]])
    z_candidate = torch.tensor([[0.0, 0.0, 0.1118]])
    xyz = torch.cat((query, near, y_candidate, z_candidate))
    rgb = torch.full(xyz.shape, 128, dtype=torch.uint8)
    captured_inputs, captured_edges = [], []
    input_hook = model.point_input.register_forward_pre_hook(lambda _m, args: captured_inputs.append(args[0]))
    block_hook = model.point_blocks[0].register_forward_pre_hook(lambda _m, args: captured_edges.append(args[1:]))
    with torch.no_grad():
        latent = model.encode([xyz], [rgb], [bounds])
    input_hook.remove()
    block_hook.remove()

    local = captured_inputs[0][:, 6:9]
    norm_xyz = normalize_xyz(xyz, bounds)
    voxel_pos = (norm_xyz + 1) * (size / 2)
    expected_local = 2 * (voxel_pos - voxel_coordinates(norm_xyz, model.sizes[0])) - 1
    torch.testing.assert_close(local, expected_local)
    assert local.abs().max() <= 1.0

    positions, neighbors = captured_edges[0]
    row0 = set(neighbors[0].tolist())
    assert 15 in row0 and 16 not in row0
    valid = neighbors >= 0
    target = torch.arange(len(xyz))[:, None].expand_as(neighbors)
    source = neighbors[valid]
    destination = target[valid]
    torch.testing.assert_close(positions[source] - positions[destination],
                               (xyz[source] - xyz[destination]) / edge, atol=1e-5, rtol=1e-5)

    scaled_edges = []
    block_hook = model.point_blocks[0].register_forward_pre_hook(lambda _m, args: scaled_edges.append(args[1:]))
    with torch.no_grad():
        scaled_latent = model.encode([xyz * 2.0], [rgb], [bounds * 2.0])
    block_hook.remove()
    torch.testing.assert_close(scaled_edges[0][0], positions, atol=1e-5, rtol=1e-5)
    assert torch.equal(scaled_edges[0][1], neighbors)
    torch.testing.assert_close(scaled_latent, latent, atol=1e-6, rtol=1e-6)


def test_point_layout_gap_and_full_decode():
    cfg = settings()
    cfg["grid_size"] = [16, 16, 16]
    model = PointCloudAutoencoder(cfg)
    assert [block.kernel[2].out_features for block in model.point_blocks] == [8, 8, 16, 16]
    assert (model.point_expand.in_features, model.point_expand.out_features) == (8, 16)
    assert [len(stage) for stage in model.sparse] == [1, 1, 4, 1]
    assert [[block.kernel.shape for block in stage] for stage in model.sparse] == [
        [(343, 32)], [(343, 64)], [(27, 96)] * 4, [(27, 128)]
    ]
    assert [[block.depthwise.kernel_size[0] for block in stage] for stage in model.refine] == [
        [3] * 2, [3] * 4, [7] * 3, [7] * 2
    ]
    bounds = torch.tensor([[0., 1., 2.], [1., 3., 6.]])
    lo, hi = normalize_xyz(bounds, bounds)
    torch.testing.assert_close(lo, torch.full((3,), -1.))
    torch.testing.assert_close(hi, torch.ones(3))
    xyz = torch.tensor([[-.96, -.93, -.94], [-.80, -.94, -.94]])
    other = xyz.clone()
    other[1, 1] += .05
    rgb = torch.full((2, 3), 128, dtype=torch.uint8)
    last, fills, edges, projections = [], [], [], []
    first_hook = model.sparse[-1][-1].register_forward_hook(lambda _module, _args, result: last.append(result))
    second_hook = model.fill.register_forward_pre_hook(lambda _module, args: fills.append(args[0]))
    point_hook = model.point_blocks[0].register_forward_pre_hook(lambda _module, args: edges.append(args[1:]))
    with model.latent.register_forward_hook(lambda _module, _args, result: projections.append(result)):
        latent = model.encode_normalized([xyz, other, xyz[:0]], [rgb, rgb, rgb[:0]], bounds.expand(3, -1, -1))
    first_hook.remove()
    second_hook.remove()
    point_hook.remove()
    positions, neighbors = edges[0]
    assert [set(row.tolist()) for row in neighbors] == [{-1, 0, 1}] * 2 + [{-1, 2, 3}] * 2
    torch.testing.assert_close(positions, 8 * (torch.cat((xyz, other)) + 1) * torch.tensor([1., 2., 4.]))
    assert latent.shape == (3, 64, 2, 2, 2) and latent.dtype == torch.float32
    assert not torch.allclose(latent[0], latent[1])
    assert len(last) == len(fills) == 1
    first, second, empty = fills[0][:, :128].split((7, 7, 8))
    torch.testing.assert_close(first, last[0][0].expand_as(first))
    torch.testing.assert_close(second, last[0][1].expand_as(second))
    assert not empty.any()
    raw = projections[0]
    torch.testing.assert_close(latent, raw / (raw.square().mean(dim=1, keepdim=True) + 1e-5).sqrt())
    decoded = model.decode(torch.zeros_like(latent), bounds.expand(3, -1, -1))
    with pytest.raises(ValueError, match=r"\[B,64,2,2,2\]"):
        model.decode(torch.zeros(1, 8, 2, 2, 2), bounds[None])
    with pytest.raises(ValueError, match=r"\[3,2,3\]"):
        model.decode(torch.zeros_like(latent), bounds[None])
    with pytest.raises(ValueError, match="上界必须大于下界"):
        model.decode(torch.zeros_like(latent), bounds.flip(0).expand(3, -1, -1))
    with pytest.raises(ValueError, match=r"\[3,2,3\]"):
        model.encode_normalized([xyz, other, xyz[:0]], [rgb, rgb, rgb[:0]], bounds[None])
    with pytest.raises(ValueError, match="上界必须大于下界"):
        model.encode_normalized([xyz, other, xyz[:0]], [rgb, rgb, rgb[:0]], bounds.flip(0).expand(3, -1, -1))
    with pytest.raises(ValueError, match="latent_channels"):
        load_config(overrides={"world3d_encoder_decoder": {"latent_channels": 0}})
    assert [value.shape[-3:] for value in decoded.occupancy] == list(reversed(model.sizes))
    gs = decoded.gaussians
    assert gs.texture.shape == (3, 16, 16, 16, 2, 2, 2, 3)
    assert (gs.scale > 0).all() and (gs.scale[..., 2] <= gs.scale[..., :2].amin(-1)).all()
    assert gs.rotation.shape == (3, 16, 16, 16, 2, 6)
    b1, b2 = gs.rotation.split(3, dim=-1)
    torch.testing.assert_close(b1.norm(dim=-1), torch.ones_like(gs.opacity))
    torch.testing.assert_close(b2.norm(dim=-1), torch.ones_like(gs.opacity))
    torch.testing.assert_close((b1 * b2).sum(dim=-1), torch.zeros_like(gs.opacity))
    axes = rotation_matrix(gs.rotation)
    torch.testing.assert_close(axes.mT @ axes, torch.eye(3).expand_as(axes), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(torch.linalg.det(axes), torch.ones_like(gs.opacity), atol=1e-6, rtol=1e-5)


def test_point_pooling_separates_adjacent_voxels_and_preserves_negative_max():
    xyz = torch.tensor([[-.95, -.95, -.95], [-.9, -.95, -.95], [-.7, -.95, -.95]])
    shape = (8, 8, 8)
    keys, inverse = flat_index(voxel_coordinates(xyz, shape), shape).unique(return_inverse=True)
    features = torch.tensor([[-3., -1.], [-2., -5.], [-8., -6.]], requires_grad=True)
    pooled = sparse.pool_points(features, inverse, len(keys))
    torch.testing.assert_close(pooled, torch.tensor([[-2.5, -3., -2., -1.], [-8., -6., -8., -6.]]))
    pooled.sum().backward()
    torch.testing.assert_close(features.grad, torch.tensor([[.5, 1.5], [1.5, .5], [2., 2.]]))


def test_packed_encoder_matches_individual_outputs_and_gradients():
    torch.manual_seed(35)
    model = PointCloudAutoencoder({**settings(), "grid_size": [16, 16, 16]})
    with torch.no_grad():
        for block in model.point_blocks:
            block.kernel[2].weight.normal_(std=.1)
    first = torch.rand(23, 3) * 1.25 - 1
    second = torch.cat((first[:8], torch.tensor([[.95, .94, 1.], [-1., -1., 1.]])))
    xyz = [first.requires_grad_(), first[:0].detach(), second.requires_grad_()]
    rgb = [torch.randint(256, points.shape, dtype=torch.uint8) for points in xyz]
    bounds = torch.tensor([
        [[-0.29, -0.27, -0.03], [0.29, 0.27, 0.28]],
        [[0.0, 0.0, 0.0], [1.0, 2.0, 4.0]],
        [[-1.0, 0.5, -2.0], [3.0, 1.5, 0.0]],
    ])
    actual = model.encode_normalized(xyz, rgb, bounds)
    expected = torch.cat([model.encode_normalized([points], [colors], box[None])
                          for points, colors, box in zip(xyz, rgb, bounds, strict=True)])
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    weight = torch.randn_like(actual)
    inputs = (first, second, model.point_input.weight, model.point_blocks[3].kernel[2].weight,
              model.pool_mean_norm.weight, model.pool_max_norm.weight,
              model.sparse[0][0].kernel, model.down[0].projections, model.fill[0].weight, model.fuse[0].norm.weight)
    actual_grads = torch.autograd.grad((actual * weight).sum(), inputs)
    expected_grads = torch.autograd.grad((expected * weight).sum(), inputs)
    torch.testing.assert_close(actual_grads, expected_grads, rtol=1e-4, atol=3e-5)
    all_empty = model.encode_normalized([xyz[1]] * 2, [rgb[1]] * 2, bounds[:2])
    torch.testing.assert_close(all_empty, expected[1:2].expand_as(all_empty))


def test_third_fusion_layer_carries_local_context_and_normalizes_after_projection(monkeypatch):
    model = PointCloudAutoencoder({**settings(), "grid_size": [32, 8, 8]})
    assert len(model.fuse) == 3
    assert all(isinstance(block, FuseBlock) and block.norm.normalized_shape == (128,)
               and block.conv.kernel_size == (3, 3, 3) and block.conv.padding == (1, 1, 1)
               for block in model.fuse)
    dense = torch.zeros(1, 128, 4, 1, 1)
    dense[0, 0, 0] = 2
    empty = torch.empty(0, 3)
    monkeypatch.setattr(model, "_encode_packed", lambda *_args: dense)
    with torch.no_grad():
        for block in model.fuse:
            block.norm.weight.fill_(1)
            block.norm.bias.zero_()
            block.conv.bias.zero_()
            block.conv.weight.zero_()
            block.conv.weight[0, 0, 0, 1, 1] = 1
        model.latent.weight.zero_()
        model.latent.weight[0, 0, 0, 0, 0] = 1
        model.latent.bias.zero_()
        latents = model.encode_normalized([empty], [empty.byte()], UNIT_BOUNDS[None])
    expected_grid = dense.clone()
    for _ in range(3):
        normed = F.layer_norm(expected_grid.movedim(1, -1), (128,)).movedim(-1, 1)
        shifted = torch.zeros_like(expected_grid)
        shifted[:, :, 1:] = F.gelu(normed[:, :, :-1])
        expected_grid = expected_grid + shifted
    transferred = expected_grid[0, 0, 3, 0, 0]
    expected = transferred / (transferred.square() / 64 + 1e-5).sqrt()
    torch.testing.assert_close(latents[0, 0, 3, 0, 0], expected)
    # Pre-Norm 约束大尺度输入下单个 FuseBlock 残差支路的幅度（含 LayerNorm eps 微小差异）。
    with torch.no_grad():
        scaled_delta = model.fuse[0](dense * 100.0) - dense * 100.0
        base_delta = model.fuse[0](dense) - dense
    torch.testing.assert_close(scaled_delta, base_delta, atol=1e-3, rtol=1e-3)
    with torch.no_grad():
        model.fuse[2].conv.weight.zero_()
    without_third_hop = model.encode_normalized([empty], [empty.byte()], UNIT_BOUNDS[None])
    assert not without_third_hop[:, :, 3].any()
    without_third_hop[:, 0, 3].sum().backward()
    torch.testing.assert_close(model.latent.bias.grad[0], torch.tensor(1e-5).rsqrt())


def test_consistency_half_mse_balances_occupied_and_empty_voxels():
    target = PointTargets(torch.tensor([[-.96, -.96, -.96]]), torch.zeros(1, 3, dtype=torch.uint8),
                          [(16, 16, 16), (8, 8, 8), (4, 4, 4), (2, 2, 2)], UNIT_BOUNDS)
    first = torch.ones(1, 64, 2, 2, 2)
    second = first + torch.where(target.occupied[0], 2., 4.)
    result = consistency_loss(first, second, [target])
    torch.testing.assert_close(result, torch.tensor(5.))
    torch.testing.assert_close(consistency_loss(first, first, [target]), torch.zeros(()))


@torch.no_grad()
def test_gaussian_axes_and_texture_are_in_world_meters():
    config = load_config()
    workspace = config["world3d"]["workspace"]
    bounds = torch.tensor([workspace["lower"], workspace["upper"]])
    model = PointCloudAutoencoder({**config["world3d_encoder_decoder"], "gaussians_per_voxel": 2})
    model.splat_head.weight.zero_()
    geometry = model.splat_head.bias.view(2, 25)
    geometry.zero_()
    theta = np.pi / 4
    geometry[:, 6:12] = torch.tensor([
        [1., 0., 0., 0., 1., 0.],
        [np.cos(theta), 0., -np.sin(theta), 0., 1., 0.],
    ])
    geometry[:, 5] = -2
    geometry[:, 13:] = torch.linspace(-2, 2, 12)

    other = 2 * bounds + torch.tensor([.25, .125, -.25])
    latent = torch.zeros(2, model.decoder_input.in_channels, *model.sizes[-1])
    fields = model.decode(latent, torch.stack((bounds, other))).gaussians
    centers, scale, rotation, opacity, texture = (
        value[:, 0, 0, 0] for value in (fields.center, fields.scale, fields.rotation, fields.opacity, fields.texture)
    )
    anchor = 0.5 / torch.tensor(model.sizes[0])
    expected_centers = torch.stack([box[0] + (box[1] - box[0]) * anchor for box in (bounds, other)])
    torch.testing.assert_close(centers, expected_centers[:, None].expand_as(centers))
    edge = 0.54 / 48
    expected_scale = edge * torch.tensor([.4, .4, .05 + .35 / (1 + np.exp(2.))], dtype=scale.dtype)
    torch.testing.assert_close(scale[0], expected_scale.expand_as(scale[0]))
    torch.testing.assert_close(scale[1], 2 * scale[0])

    axes = rotation_matrix(rotation[0])
    basis = axes * scale[0, :, None, :]
    covariance = basis @ basis.mT
    torch.testing.assert_close(covariance @ axes, axes * scale[0, :, None, :].square(), atol=1e-11, rtol=1e-5)
    local = torch.tensor([.75, -.5, 1.25])
    points = centers[0] + basis @ local
    expected = texture_sample(texture[0], 0.5 + 0.25 * local[:2])
    minimum_mass = 1.0
    color, coverage = point_color(centers[0], scale[0], axes, opacity[0], texture[0],
                                  points, expected, torch.arange(2)[:, None], minimum_mass)
    torch.testing.assert_close(color, torch.zeros(()), atol=2e-6, rtol=0)
    mass = opacity[0] * torch.exp(-0.5 * local.square().sum())
    torch.testing.assert_close(coverage, (minimum_mass - mass).square().sum())


@pytest.mark.parametrize("offset_voxels, penalty, slope", [(0., 0., 0.), (.5, .125, .5), (2., 1.5, 1.)])
def test_coordinate_loss_uses_shortest_voxel_edge_for_all_axes(offset_voxels, penalty, slope):
    cfg = settings()
    sizes = PointCloudAutoencoder(cfg).sizes
    bounds = torch.tensor([[0., 0., 0.], [1., .5, .25]])
    xyz = torch.tensor([[.5, .25, .125]])
    target = PointTargets(xyz, torch.zeros(1, 3, dtype=torch.uint8), sizes, bounds)
    centers = xyz.expand(len(target.gaussian_keys), 1, 3)
    edge = .25 / 8
    offsets = (torch.eye(3) * (offset_voxels * edge)).requires_grad_()
    losses = torch.stack([coordinate_loss(centers + offset, target) for offset in offsets])
    torch.testing.assert_close(losses, torch.full_like(losses, penalty / 3))
    (gradients,) = torch.autograd.grad(losses.sum(), offsets)
    torch.testing.assert_close(gradients, torch.eye(3) * (slope / (3 * edge)))


@pytest.mark.parametrize("channels", [8, 16])
def test_point_kernel_zero_output_and_learns(channels):
    torch.manual_seed(0)
    block = PointBlock(channels)
    features = torch.randn(2, channels)
    positions = torch.tensor([[.9, .3, .4], [1.2, .4, .5]])
    neighbors = point_neighborhood(positions, torch.tensor([0, 64]), torch.arange(2), (8, 8, 8))
    delta = positions[:, None] - positions
    optimizer = torch.optim.AdamW(block.parameters(), lr=3e-4)
    assert not block.kernel(delta).any()
    block(features, positions, neighbors).square().mean().backward()
    assert not block.kernel[0].weight.grad.any()
    assert block.kernel[2].weight.grad.norm() > 0
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    block(features, positions, neighbors).square().mean().backward()
    assert block.kernel[0].weight.grad.norm() > 0


def test_checkpointed_point_chunks_match_edge_reference(monkeypatch):
    # 每块只处理两个目标，反向必须能从另一块读取源点。
    monkeypatch.setattr(sparse, "_POINT_EDGE_BUDGET", 32)
    torch.manual_seed(10)
    block = PointBlock(16)
    with torch.no_grad():
        block.kernel[2].weight.normal_(std=.1)
    features = torch.randn(5, 16, requires_grad=True)
    positions = torch.rand(5, 3, requires_grad=True)
    neighbors = torch.tensor([[0, 1, 3], [0, 1, 3], [2, -1, -1], [0, 1, 3], [4, -1, -1]])
    neighbors = F.pad(neighbors, (0, 13), value=-1)
    target, slot = torch.where(neighbors >= 0)
    source = neighbors[target, slot]
    delta = positions[source] - positions[target]
    weighted = features[source] * block.kernel(delta)
    reference = features + block.mix(sparse.mean_by_index(weighted, target, len(features)))
    saved = []

    def remember(tensor):
        saved.append((tensor.ndim, tensor.untyped_storage().data_ptr()))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(remember, lambda value: value):
        actual = block(features, positions, neighbors)
    assert any(pointer == neighbors.untyped_storage().data_ptr() for _, pointer in saved)
    assert all(ndim < 3 for ndim, _ in saved)
    torch.testing.assert_close(actual, reference)
    inputs = (features, positions, *block.parameters())
    expected_grads = torch.autograd.grad(reference.square().sum(), inputs)
    actual_grads = torch.autograd.grad(actual.square().sum(), inputs)
    torch.testing.assert_close(actual_grads, expected_grads, rtol=2e-5, atol=3e-6)


@pytest.mark.parametrize("pair_budget", [81, 1_048_576])
def test_chamfer_matches_dense_reference_with_shared_targets(monkeypatch, pair_budget):
    monkeypatch.setattr(losses, "_COORDINATE_PAIR_BUDGET", pair_budget)
    size = (8, 8, 8)
    xyz = torch.tensor([[-.9375, -.875, -.875], [-.8125, -.875, -.875],
                        [-.625, -.875, -.875], [.875, .875, .875]])
    xyz = torch.cat((xyz, xyz[0:1].expand(40, -1)))
    target = PointTargets(xyz, torch.zeros_like(xyz, dtype=torch.uint8), [size], UNIT_BOUNDS)
    anchors = sparse.grid_coordinates(target.gaussian_keys, size)
    centers = (anchors[:, None] * .25 - .875).expand(-1, 3, -1).clone()
    centers[-1, 0] = xyz[0]
    centers.requires_grad_()
    flat = centers.flatten(0, 1)
    voxel = voxel_coordinates(xyz, size)
    valid = ((voxel[:, None] - anchors).abs() <= 1).all(-1).repeat_interleave(centers.shape[1], dim=1)
    cost = (xyz[:, None] - flat.detach()).square().sum(-1).masked_fill(~valid, torch.inf)
    gaussian_ids, point_ids, _ = losses._coordinate_matches(centers, target)
    torch.testing.assert_close(gaussian_ids, cost.argmin(1))
    torch.testing.assert_close(point_ids, cost.argmin(0))
    assert gaussian_ids[0] == gaussian_ids[1] == 0
    assert point_ids[:3].tolist() == [0, 0, 0]

    to_points = (flat - xyz[cost.argmin(0)]) / target.edge
    to_gaussians = (flat[cost.argmin(1)] - xyz) / target.edge
    expected = 0.5 * (F.smooth_l1_loss(to_points, torch.zeros_like(to_points))
                      + F.smooth_l1_loss(to_gaussians, torch.zeros_like(to_gaussians)))
    actual = coordinate_loss(centers, target)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, centers)[0], torch.autograd.grad(expected, centers)[0])

    candidate_count = 27 * centers.shape[1]
    dense_cost = F.pad(cost.sort(dim=1).values, (0, max(0, candidate_count - len(flat))), value=torch.inf)
    for top_k in (1, 32, 1000):
        forward, reverse, retained = losses._coordinate_matches(centers, target, top_k)
        torch.testing.assert_close(forward, gaussian_ids)
        torch.testing.assert_close(reverse, point_ids)
        assert retained.shape == (len(xyz), min(top_k, candidate_count))
        actual_cost = cost.gather(1, retained.clamp_min(0)).masked_fill(retained < 0, torch.inf)
        torch.testing.assert_close(actual_cost.sort(dim=1).values, dense_cost[:, :retained.shape[1]])
        assert valid.gather(1, retained.clamp_min(0))[retained >= 0].all()
        for row in retained:
            chosen = row[row >= 0]
            assert chosen.unique().numel() == chosen.numel()


def test_point_color_matches_full_projection_and_limits_gradients():
    random = torch.Generator().manual_seed(3)
    centers = torch.rand(3, 2, 3, generator=random, requires_grad=True)
    scale = (.2 + .5 * torch.rand(3, 2, 3, generator=random)).requires_grad_()
    rotations = orthonormalize_6d(torch.randn(3, 2, 6, generator=random)).detach().requires_grad_()
    opacity = torch.full((3, 2), .1, requires_grad=True)
    texture = torch.rand(3, 2, 2, 2, 3, generator=random, requires_grad=True)
    points = torch.rand(2, 3, generator=random)
    expected = torch.rand(2, 3, generator=random)
    neighborhood = torch.tensor([[-1, 0, 2], [0, 1, -1]])
    ids = neighborhood.clamp_min(0)
    axes = rotation_matrix(rotations)
    offset = points[:, None, None, :] - centers[ids]
    relative = torch.einsum("pnki,pnkij->pnkj", offset, axes[ids]) / scale[ids]
    mass = opacity[ids].clamp_min(1e-8).log() - .5 * relative.square().sum(-1)
    mass = mass.masked_fill(neighborhood[..., None] < 0, -torch.inf).flatten(1)
    samples = texture_sample(texture[ids], (.5 + .25 * relative[..., :2]).clamp(0, 1)).flatten(1, 2)
    gold_color = ((mass.softmax(1)[..., None] * samples).sum(1) - expected).abs().mean(-1).sum()
    gold_continuity = (1 - mass.logsumexp(1).exp()).square().sum()

    packed = tuple(field.flatten(0, 1) for field in (centers, scale, axes, opacity, texture))
    candidates = (ids[..., None] * 2 + torch.arange(2)).masked_fill(neighborhood[..., None] < 0, -1).flatten(1)
    color, continuity = point_color(*packed, points, expected, candidates, 1.)
    torch.testing.assert_close((color, continuity), (gold_color, gold_continuity))
    inputs = (centers, scale, rotations, opacity, texture)
    torch.testing.assert_close(torch.autograd.grad(color + continuity, inputs, retain_graph=True),
                               torch.autograd.grad(gold_color + gold_continuity, inputs, retain_graph=True))

    chosen = torch.tensor([[1, -1], [4, -1]])
    color, continuity = point_color(*packed, points, expected, chosen, 1.)
    for gradient in torch.autograd.grad(color + continuity, inputs):
        per_gaussian = gradient.reshape(6, -1).abs().sum(1)
        assert per_gaussian[[1, 4]].min() > 0
        assert per_gaussian[[0, 2, 3, 5]].count_nonzero() == 0


def test_texture_and_empty_supervision():
    texture = torch.tensor([[[1., 0., 0.], [0., 1., 0.]], [[0., 0., 1.], [1., 1., 1.]]])
    torch.testing.assert_close(texture_sample(texture, torch.tensor([.5, .5])), torch.full((3,), .5))
    torch.testing.assert_close(texture_sample(texture, torch.tensor([1., 0.])), texture[1, 0])
    cfg = settings()
    model = PointCloudAutoencoder(cfg)
    target = PointTargets(torch.empty(0, 3), torch.empty(0, 3, dtype=torch.uint8), model.sizes, UNIT_BOUNDS)
    outputs = model.decode(torch.zeros(1, cfg["latent_channels"], 1, 1, 1), UNIT_BOUNDS[None])
    terms, _ = reconstruction_terms(outputs, [target], cfg)
    assert terms["background"] > 0 and terms["occupancy"] > 0
    assert all(terms[name] == 0 for name in ("coordinates", "color", "uniformity", "continuity"))
    assert target.background.all()
    centers = torch.empty(0, 2, 3, requires_grad=True)
    empty = coordinate_loss(centers, target)
    torch.testing.assert_close(empty, torch.zeros(()))
    torch.testing.assert_close(torch.autograd.grad(empty, centers)[0], torch.zeros_like(centers))


def test_neighboring_empty_anchors_receive_only_reconstruction_supervision():
    cfg = settings()
    model = PointCloudAutoencoder(cfg)
    xyz = torch.full((1, 3), -.875)
    target = PointTargets(xyz, torch.zeros(1, 3, dtype=torch.uint8), model.sizes, UNIT_BOUNDS)
    corner, adjacent, distant = (0, 0, 0, 0), (0, 1, 1, 1), (0, 2, 2, 2)
    assert target.occupied[-1].sum() == 1
    assert target.occupied[-1][corner[1:]]
    assert not target.occupied[-1][adjacent[1:]]
    assert target.gaussian_keys.tolist() == [0, 1, 8, 9, 64, 65, 72, 73]
    assert target.gaussian_neighbors[target.gaussian_neighbors >= 0].tolist() == list(range(8))
    assert target.background.sum() == 8**3 - 8

    with torch.no_grad():
        outputs = model.decode(torch.zeros(1, cfg["latent_channels"], 1, 1, 1), UNIT_BOUNDS[None])
        center = outputs.gaussians.center.clone()
        center[adjacent] = xyz + .03
    fields = replace(outputs.gaussians,
                     center=center.requires_grad_(),
                     opacity=torch.full_like(outputs.gaussians.opacity, .02, requires_grad=True),
                     texture=torch.full_like(outputs.gaussians.texture, .4, requires_grad=True))
    occupancy = tuple(torch.zeros_like(logits, requires_grad=True) for logits in outputs.occupancy)
    terms, _ = reconstruction_terms(replace(outputs, gaussians=fields, occupancy=occupancy), [target], cfg)

    (occupancy_grad,) = torch.autograd.grad(terms["occupancy"], occupancy[-1])
    assert occupancy_grad[corner] < 0 < occupancy_grad[adjacent]
    (center_grad,) = torch.autograd.grad(terms["coordinates"], fields.center)
    assert center_grad[adjacent].abs().sum() > 0 and center_grad[distant].count_nonzero() == 0
    (texture_grad,) = torch.autograd.grad(terms["color"], fields.texture)
    assert texture_grad[adjacent].abs().sum() > 0 and texture_grad[distant].count_nonzero() == 0
    opacity_grad, texture_grad = torch.autograd.grad(terms["background"], (fields.opacity, fields.texture))
    assert opacity_grad[adjacent].count_nonzero() == texture_grad[adjacent].count_nonzero() == 0
    assert (opacity_grad[distant] > 0).all() and (texture_grad[distant] < 0).all()


@torch.no_grad()
def test_gaussian_centers_can_match_across_neighboring_voxels():
    model = PointCloudAutoencoder(settings())
    model.splat_head.weight.zero_()
    offset = torch.full((3,), 2 / 3).atanh()
    model.splat_head.bias.view(2, 25)[:, :3].copy_(torch.stack((offset, -offset)))
    latent = torch.zeros(1, model.decoder_input.in_channels, 1, 1, 1)
    gaussian = model.decode(latent, UNIT_BOUNDS[None]).gaussians
    xyz = torch.tensor([[-.125, -.125, -.125], [.125, .125, .125]])
    target = PointTargets(xyz, torch.zeros((2, 3), dtype=torch.uint8), model.sizes, UNIT_BOUNDS)
    first_neighbors = target.gaussian_neighbors[target.inverse[0]]
    nearest_point = (~torch.isin(torch.arange(len(target.gaussian_keys)), first_neighbors)).long()
    centers = xyz[nearest_point, None]
    anchors = flat_index(torch.tensor([[3, 3, 3], [4, 4, 4]]), model.sizes[0])
    anchor_ids = torch.searchsorted(target.gaussian_keys, anchors)
    swapped = torch.stack((gaussian.center[0, 3, 3, 3, 0], gaussian.center[0, 4, 4, 4, 1]))
    torch.testing.assert_close(swapped, xyz.flip(0), atol=1e-6, rtol=0)
    centers[anchor_ids, 0] = swapped
    torch.testing.assert_close(coordinate_loss(centers, target), torch.zeros(()))
    assert (gaussian.center.abs() <= 1).all()
    near_edge = torch.full((3,), 1 - (1 - 2 / 3) / 8)
    torch.testing.assert_close(gaussian.center[0, 0, 0, 0, 1], -near_edge)
    torch.testing.assert_close(gaussian.center[0, 7, 7, 7, 0], near_edge)
    model.splat_head.bias.view(2, 25)[0, :3].fill_(20)
    model.splat_head.bias.view(2, 25)[1, :3].fill_(-20)
    centers = model.decode(latent, UNIT_BOUNDS[None]).gaussians.center[0]
    anchors = torch.stack(torch.meshgrid(*[torch.arange(8)] * 3, indexing="ij"), dim=-1)
    assert (centers.abs() <= 1).all()
    assert ((voxel_coordinates(centers, (8, 8, 8)) - anchors[..., None, :]).abs() <= 1).all()


@pytest.mark.parametrize("invalid", [0, -1, True, 1.5])
def test_color_top_k_requires_positive_integer(invalid):
    with pytest.raises(ValueError, match="world3d_encoder_decoder.color_top_k"):
        load_config(overrides={"world3d_encoder_decoder": {"color_top_k": invalid}})


def test_viewwise_backward_matches_joint_gradients_and_releases_decoder(monkeypatch):
    cfg = {**settings(), "color_top_k": 2, "color_chunk": 1}
    torch.manual_seed(13)
    model = PointCloudAutoencoder(cfg)
    reference = deepcopy(model)
    xyz = torch.tensor([[-.81, .1, .3], [.19, .2, .3], [.59, .4, .5]])
    rgb = torch.tensor([[15, 100, 230], [30, 50, 40], [120, 61, 3]], dtype=torch.uint8)
    targets = [PointTargets(xyz, rgb, model.sizes, UNIT_BOUNDS),
               PointTargets(xyz[:0], rgb[:0], model.sizes, UNIT_BOUNDS)]
    bounds = torch.stack([target.bounds for target in targets])
    saved = []
    encoder_backward = []
    decoded = []
    decode = model.decode

    def pack(tensor):
        packed = tensor.detach()
        saved.append(weakref.ref(packed))
        return packed

    def observe(latent, workspace):
        assert latent.is_leaf and latent.requires_grad
        assert not encoder_backward
        assert all(item() is None for item in saved)
        decoded.append(True)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            return decode(latent, workspace)

    monkeypatch.setattr(model, "decode", observe)
    model.latent.weight.register_hook(lambda grad: encoder_backward.append(grad))
    optimizer = torch.optim.AdamW(model.parameters())
    reference_optimizer = torch.optim.AdamW(reference.parameters())

    def reconstruction(latent):
        terms, _ = reconstruction_terms(reference.decode(latent, bounds), targets, cfg)
        return sum(cfg["loss_weights"][name] * term for name, term in terms.items())

    torch.manual_seed(23)
    latents = tuple(reference.encode_normalized(*zip(*(augmented_view(t.normalized_xyz, t.input_rgb, cfg)
                                                       for t in targets)), bounds) for _ in range(2))
    consistency = consistency_loss(*latents, targets)
    combined = sum(map(reconstruction, latents)) / 2 + cfg["loss_weights"]["consistency"] * consistency
    combined.backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), cfg["clip_grad"])
    reference_optimizer.step()

    matches = losses._coordinate_matches
    selections = []

    def record(centers, target, color_top_k):
        selections.append(color_top_k)
        return matches(centers, target, color_top_k)

    monkeypatch.setattr(losses, "_coordinate_matches", record)
    torch.manual_seed(23)
    report = _step(model, targets, cfg, sample_weight=1.0)
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad"])
    optimizer.step()
    assert len(decoded) == 2 and len(encoder_backward) == 1
    assert selections == [2, 2]
    assert saved and all(item() is None for item in saved)
    assert report["total"] == pytest.approx(combined.item())
    assert report["consistency"] == pytest.approx(consistency.item())
    for observed, expected in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(observed.grad, expected.grad, atol=1e-7, rtol=1e-4)
        torch.testing.assert_close(observed, expected, atol=3e-6, rtol=1e-4)


@pytest.mark.parametrize("empty", [False, True])
def test_bf16_geometry_and_supervision_stay_fp32(empty, monkeypatch):
    from src.training.world3d.encoder_decoder import engine

    cfg = settings()
    model = PointCloudAutoencoder(cfg)
    xyz = torch.tensor([[.2, .1, .05], [-.2, -.1, -.05]])
    if empty:
        xyz = xyz[:0]
    targets = [PointTargets(xyz, torch.zeros(len(xyz), 3, dtype=torch.uint8), model.sizes, UNIT_BOUNDS)]
    observed = []

    def supervise(outputs, targets, config, profile=None):
        gaussians = outputs.gaussians
        assert all(t.dtype == torch.float32 for t in (targets[0].normalized_xyz, gaussians.center,
                                                      gaussians.rotation, *outputs.occupancy))
        assert gaussians.rotation.shape[-1] == 6
        b1, b2 = gaussians.rotation.split(3, dim=-1)
        torch.testing.assert_close(b1.norm(dim=-1), torch.ones_like(gaussians.opacity))
        torch.testing.assert_close(b2.norm(dim=-1), torch.ones_like(gaussians.opacity))
        torch.testing.assert_close((b1 * b2).sum(dim=-1), torch.zeros_like(gaussians.opacity), atol=1e-6, rtol=0)
        terms, metrics = reconstruction_terms(outputs, targets, config, profile=profile)
        assert all(value.dtype == torch.float32 and value.isfinite() for value in terms.values())
        observed.append(True)
        return terms, metrics

    monkeypatch.setattr(engine, "reconstruction_terms", supervise)
    report = _step(model, targets, cfg, sample_weight=1.0, precision="bf16")
    assert len(observed) == 2 and report["total"] >= 0
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
    assert model.decoder_input.weight.grad is not None


def test_uneven_accumulation_matches_full_batch_gradients():
    cfg = {**settings(), "mask_fraction": 0.0, "noise_std": 0.0}
    model = PointCloudAutoencoder(cfg)
    reference = deepcopy(model)
    points = torch.tensor([[.2, .1, .05]])
    colors = torch.full((1, 3), 127, dtype=torch.uint8)
    targets = [PointTargets(points + .1 * index, colors, model.sizes, UNIT_BOUNDS) for index in range(3)]
    _step(model, targets[:2], cfg, sample_weight=2 / 3)
    _step(model, targets[2:], cfg, sample_weight=1 / 3)
    _step(reference, targets, cfg, sample_weight=1.0)
    for parameter, expected in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(parameter.grad, expected.grad, rtol=1e-3, atol=1e-4)


def test_epoch_rotation_mid_epoch_resume_and_reload(tmp_path):
    data = tmp_path / "episodes"
    data.mkdir()
    archive = load_config()["storage"]["numeric_export"]
    bounds = [[0., 0., 0.], [1., .75, .625]]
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
           "output": str(tmp_path / "resumed"), "latent_channels": 16, "warmup_fraction": .25}
    first = train(cfg)
    assert first["step"] == 1 and first["epoch"] == 0
    assert Path(first["checkpoint"]).name == "last.pt"
    assert first["best_checkpoint"] is None
    assert load_model(first["checkpoint"], "cpu").decoder_input.in_channels == 16
    state = torch.load(first["checkpoint"], weights_only=True)
    device = torch.device("cpu")
    with CloudFrames(state["manifest"]["validation"],
                     include_previous=cfg["foreground"]["dynamic_weight"] > 1.0) as validation:
        report = _evaluate(load_model(first["checkpoint"], device), cloud_loader(validation, cfg, device), cfg,
                           DistributedRun(device))
        assert report == state["progress"]["partial_validation"] == first["validation"]
    with pytest.raises(ValueError, match="latent_channels: 16"):
        train({**cfg, "latent_channels": 32}, resume="latest")
    widened = train({**cfg, "latent_channels": 32, "output": str(tmp_path / "widened")})
    assert load_model(widened["checkpoint"], "cpu").decoder_input.in_channels == 32
    continued = train({**cfg, "max_steps": 0}, resume="latest")
    uninterrupted = train({**cfg, "max_steps": 0, "output": str(tmp_path / "baseline")})
    left = torch.load(continued["checkpoint"], weights_only=True)
    right = torch.load(uninterrupted["checkpoint"], weights_only=True)
    assert left["version"] == right["version"] == 12
    assert left["training_objective_version"] == right["training_objective_version"] == 6
    assert left["settings"]["latent_channels"] == 16
    assert continued["step"] == uninterrupted["step"] == 12
    assert all(torch.equal(tensor, right["model"][name]) for name, tensor in left["model"].items())
    assert all(torch.equal(tensor, right["online_model"][name]) for name, tensor in left["online_model"].items())
    assert left["scheduler"] == right["scheduler"]
    assert left["scheduler"]["last_epoch"] == continued["step"]
    assert any(not torch.equal(tensor, left["online_model"][name]) for name, tensor in left["model"].items())
    resume_dir = Path(cfg["output"])
    assert sorted(p.name for p in resume_dir.glob("*.pt")) == ["best.pt", *(f"epoch_{i:06d}.pt" for i in range(2, 7))]
    logs = [json.loads(line) for line in (resume_dir / "metrics.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in logs] == list(range(1, 7))
    assert all(row["validation"]["color"] >= 0 for row in logs)
    best = torch.load(continued["best_checkpoint"], weights_only=True)
    assert best["progress"]["history"][-1]["validation"]["total"] == min(row["validation"]["total"] for row in logs)
    with CloudFrames(best["manifest"]["validation"],
                     include_previous=cfg["foreground"]["dynamic_weight"] > 1.0) as validation:
        for checkpoint in (continued["best_checkpoint"], continued["checkpoint"]):
            state = torch.load(checkpoint, weights_only=True)
            report = _evaluate(load_model(checkpoint, device), cloud_loader(validation, cfg, device), cfg,
                               DistributedRun(device))
            assert report == state["progress"]["history"][-1]["validation"]
    model = load_model(continued["checkpoint"], "cpu")
    assert (model.decode(torch.zeros(1, 16, 1, 1, 1), torch.tensor([bounds])).gaussians.opacity.shape
            == (1, 8, 8, 8, 2))
    previous_objective = tmp_path / "previous_objective.pt"
    left["training_objective_version"] = 5
    del left["settings"]["occupancy_focal_gamma"]
    torch.save(left, previous_objective)
    assert load_model(previous_objective, "cpu").decoder_input.in_channels == 16
    with pytest.raises(ValueError, match="训练目标与当前版本不兼容"):
        train(cfg, resume=previous_objective)
    old_settings = {**cfg, "shuffle_mode": "global", "num_workers": 0, "output": str(tmp_path / "old-sampling")}
    before = train(old_settings)
    state = torch.load(before["checkpoint"], weights_only=True)
    del state["sampling"]
    for key in ("shuffle_mode", "shuffle_block_frames", "shuffle_buffer_blocks", "num_workers", "prefetch_batches",
                "open_files_per_worker"):
        del state["settings"][key]
    torch.save(state, before["checkpoint"])
    after = train({**old_settings, "shuffle_mode": "episode_blocks", "max_steps": 2}, resume="latest")
    comparison = train({**old_settings, "max_steps": 2, "output": str(tmp_path / "global-sampling")})
    assert after["sampling"] == {"shuffle_mode": "global"}
    resumed_state, baseline_state = (torch.load(result["checkpoint"], weights_only=True)
                                     for result in (after, comparison))
    assert torch.equal(resumed_state["ranks"][0]["cpu_rng"], baseline_state["ranks"][0]["cpu_rng"])
    assert all(torch.equal(value, baseline_state["model"][key]) for key, value in resumed_state["model"].items())
    legacy = tmp_path / "legacy.pt"
    torch.save({"kind": "world3d_encoder_decoder", "version": 11}, legacy)
    with pytest.raises(ValueError, match="版本 11.*当前版本为 v12"):
        train(cfg, resume=legacy)
    with pytest.raises(ValueError, match="版本 11.*当前版本为 v12"):
        load_model(legacy, "cpu")


def test_rotation_6d_orthonormal_so3_and_degenerate_gradients():
    from scipy.spatial.transform import Rotation

    torch.manual_seed(0)
    raw = torch.cat((
        torch.randn(8, 6),
        torch.tensor([
            [0., 0., 0., 0., 0., 0.],
            [1., 0., 0., 2., 0., 0.],
            [0., 1., 0., 0., -3., 0.],
            [0., 0., 1., 0., 0., 0.],
            [1., 0., 0., 1., 1e-9, 0.],
        ]),
    )).requires_grad_()
    ortho = orthonormalize_6d(raw)
    matrices = rotation_matrix(raw)
    torch.testing.assert_close(rotation_matrix(ortho), matrices, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(matrices.mT @ matrices, torch.eye(3).expand_as(matrices), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(torch.linalg.det(matrices), torch.ones(len(raw)), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(matrices[8], torch.eye(3))
    # 验证与 robot/cartesian_action 的列优先 6D 朝向约定一致。
    sample = matrices[0].detach().numpy()
    action_6d = sample[:, :2].T.ravel()
    reconstructed = Rotation.from_matrix(np.column_stack((action_6d[:3], action_6d[3:], np.cross(action_6d[:3], action_6d[3:])))).as_matrix()
    np.testing.assert_allclose(reconstructed, sample, atol=1e-6)
    (matrices * torch.arange(1., 10.).view(3, 3)).sum().backward()
    assert raw.grad.isfinite().all()


def test_pool_mean_and_max_use_independent_rms_norms():
    cfg = settings()
    model = PointCloudAutoencoder(cfg).eval()
    xyz = torch.tensor([[-.9, -.9, -.9], [-.85, -.9, -.9], [.8, .8, .8]])
    rgb = torch.tensor([[10, 20, 30], [200, 150, 50], [60, 120, 180]], dtype=torch.uint8)
    pooled = []
    hook = model.sparse[0][0].register_forward_pre_hook(lambda _m, args: pooled.append(args[0].detach().clone()))
    with torch.no_grad():
        model.encode_normalized([xyz], [rgb], UNIT_BOUNDS[None])
        mean_part, max_part = pooled[-1].split(16, dim=-1)
        torch.testing.assert_close(mean_part[1], max_part[1], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(mean_part.square().mean(-1), torch.ones(2), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(max_part.square().mean(-1), torch.ones(2), atol=1e-4, rtol=1e-4)
        model.pool_mean_norm.weight.fill_(2.0)
        model.encode_normalized([xyz], [rgb], UNIT_BOUNDS[None])
        scaled_mean, unchanged_max = pooled[-1].split(16, dim=-1)
        torch.testing.assert_close(scaled_mean, 2.0 * mean_part, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(unchanged_max, max_part, atol=1e-5, rtol=1e-5)
    hook.remove()


def test_up_convolutions_use_3d_icnr_initialization():
    model = PointCloudAutoencoder(settings())
    assert len(model.up) == 3
    for conv in model.up:
        out_channels = conv.out_channels // 8
        grouped = conv.weight.view(out_channels, 8, conv.in_channels, *conv.kernel_size)
        for slot in range(1, 8):
            torch.testing.assert_close(grouped[:, slot], grouped[:, 0])
        assert not conv.bias.any()
        features = torch.randn(2, conv.in_channels, 2, 2, 2)
        shuffled = pixel_shuffle_3d(conv(features), out_channels)
        subkernel = grouped[:, 0].detach()
        nearest = F.interpolate(F.conv3d(features, subkernel), scale_factor=2, mode="nearest")
        torch.testing.assert_close(shuffled, nearest, atol=1e-6, rtol=1e-5)
        # 反向传播时各子体素槽应能获得独立梯度，而非共享权重。
        mask = torch.arange(shuffled.numel(), dtype=shuffled.dtype).reshape_as(shuffled)
        (shuffled * mask).sum().backward()
        grad_grouped = conv.weight.grad.view(out_channels, 8, conv.in_channels, *conv.kernel_size)
        assert not torch.allclose(grad_grouped[:, 0], grad_grouped[:, 1])
        conv.zero_grad(set_to_none=True)
    with pytest.raises(ValueError, match="8 的整数倍"):
        icnr_init_3d(torch.nn.Conv3d(4, 12, 1))


def test_fp32_gradient_flow_across_all_normalized_stages():
    cfg = {**settings(), "grid_size": [16, 16, 16], "mask_fraction": 0.0, "noise_std": 0.0,
           "color_top_k": 4, "color_chunk": 8}
    torch.manual_seed(7)
    model = PointCloudAutoencoder(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    xyz = torch.tensor([
        [-.9, -.9, -.9], [-.85, -.88, -.87], [-.2, .1, .3], [-.18, .12, .29], [.6, .5, .4],
    ])
    rgb = torch.tensor([
        [30, 60, 200], [180, 90, 40], [100, 180, 70], [120, 160, 90], [220, 200, 150],
    ], dtype=torch.uint8)
    targets = [PointTargets(xyz, rgb, model.sizes, UNIT_BOUNDS)]
    modules = {
        "point_input": model.point_input,
        "point_blocks": model.point_blocks,
        "point_expand": model.point_expand,
        "pool_mean_norm": model.pool_mean_norm,
        "pool_max_norm": model.pool_max_norm,
        "sparse": model.sparse,
        "down": model.down,
        "fill": model.fill,
        "fuse": model.fuse,
        "latent": model.latent,
        "decoder_input": model.decoder_input,
        "up": model.up,
        "refine": model.refine,
        "decoder_norm": model.decoder_norm,
        "occupancy": model.occupancy,
        "splat_head": model.splat_head,
    }
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        _step(model, targets, cfg, sample_weight=1.0, precision="fp32")
        for name, module in modules.items():
            grads = [param.grad for param in module.parameters() if param.grad is not None]
            assert grads, f"step {step} {name} 缺少梯度"
            assert all(g.isfinite().all() for g in grads), f"step {step} {name} 梯度非有限"
            total_norm = torch.stack([g.norm() for g in grads]).norm().item()
            assert total_norm > 0, f"step {step} {name} 梯度为零"
        if step == 1:
            assert model.point_blocks[0].kernel[0].weight.grad.norm() > 0
        optimizer.step()


def test_frame_stride_periodic_validation_and_compile_decode(tmp_path, monkeypatch):
    data = tmp_path / "episodes"
    data.mkdir()
    archive = load_config()["storage"]["numeric_export"]
    bounds = [[0., 0., 0.], [1., 1., 1.]]
    for episode in range(2):
        description = {"task": {"workspace": bounds}}
        attributes = {"pipeline": "world3d", "task": "cloth", "seed": episode, "bundle_id": f"{episode:064x}"}
        with ArrayArchiveWriter(data / f"{episode}.h5", archive, description, attributes) as writer:
            xyz = np.array([[.1, .1, .1], [.2, .2, .2], [.5, .5, .5]], np.float32)
            rgb = np.full_like(xyz, 100, dtype=np.uint8)
            for frame in range(6):
                writer.write(frame, {"point_cloud/xyz": xyz + frame * 0.01, "point_cloud/color": rgb}, {}, {})

    strided = split_episodes(data, 0.5, 0, frame_stride=2)
    assert len(strided["train"][0]["frames"]) == 3 and strided["train"][0]["frames"] == [0, 2, 4]

    cfg = {**settings(), "data": str(data), "device": "cpu", "epochs": 1, "batch_size": 1,
           "accumulation_steps": 1, "frame_stride": 2, "validate_every": 1, "ema_decay": 0,
           "checkpoint_every": 10, "output": str(tmp_path / "out")}
    modes = []
    orig_step = losses._coordinate_matches

    def spy_step(centers, target, color_top_k=None):
        modes.append(torch.is_grad_enabled())
        return orig_step(centers, target, color_top_k)

    monkeypatch.setattr(losses, "_coordinate_matches", spy_step)
    result = train(cfg)
    assert result["step"] == 3 and result["compiled"] is False
    assert result["best_checkpoint"] is not None and Path(result["best_checkpoint"]).is_file()
    rows = [json.loads(line) for line in (Path(cfg["output"]) / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [1, 2, 3]
    assert [row.get("partial", False) for row in rows] == [True, True, False]
    # 每步训练之后即使触发 periodic validation（ema_decay=0），下一训练步依然处于可微与 train() 状态。
    assert modes[:3]

    with pytest.raises(ValueError, match="不兼容"):
        train({**cfg, "frame_stride": 1}, resume="latest")

    # compile_decode 应保留模型 state_dict 键名并与未编译输出完全一致。
    from src.training import compile as compile_mod

    model = PointCloudAutoencoder(settings()).eval()
    before_keys = list(model.state_dict().keys())
    latent = torch.zeros(1, settings()["latent_channels"], 1, 1, 1)
    expected = model.decode(latent, UNIT_BOUNDS[None])
    monkeypatch.setattr(compile_mod, "compile_callable", lambda fn, dynamic=None: fn)
    model.compile_decode()
    assert list(model.state_dict().keys()) == before_keys
    actual = model.decode(latent, UNIT_BOUNDS[None])
    torch.testing.assert_close(actual.gaussians.center, expected.gaussians.center)

    preset = load_config("config/world3d-train-4h.yaml")
    assert preset["world3d_encoder_decoder"]["frame_stride"] == 5
    assert preset["world3d_world_model"]["stream_non_overlapping"] is True


@pytest.mark.parametrize(("key", "value"), [
    ("frame_stride", 0),
    ("validate_every", -1),
    ("compile", "triton"),
    ("occupancy_focal_gamma", -0.1),
    ("occupancy_dice_weight", -1.0),
    ("grad_norm_log_every", -1),
    ("loss_weights", {"extra": 1.0}),
    ("loss_weights", {"occupancy": 0.25, "coordinates": -0.1, "color": 2.0, "uniformity": 0.1,
                      "continuity": 0.1, "background": 0.5, "consistency": 0.1}),
    ("loss_curriculum", {"ramp_fraction": 1.5, "start_scales": {}}),
    ("loss_curriculum", {"ramp_fraction": 0.2, "start_scales": {"unknown": 1.0}}),
    ("foreground", {"table_height_m": 0.0, "height_margin_m": -0.001, "foreground_weight": 4.0, "dynamic_weight": 2.0}),
    ("foreground", {"table_height_m": 0.0, "height_margin_m": 0.001, "foreground_weight": 0.5, "dynamic_weight": 2.0}),
    ("foreground", {"table_height_m": 0.0, "height_margin_m": 0.001, "foreground_weight": 4.0, "dynamic_weight": 0.9}),
])
def test_encoder_decoder_new_settings_validation(key, value):
    with pytest.raises(ValueError, match=key):
        load_config(overrides={"world3d_encoder_decoder": {key: value}})


def test_occupancy_focal_dice_and_voxel_weighting():
    cfg_plain = {**settings(), "occupancy_focal_gamma": 0.0, "occupancy_dice_weight": 0.0}
    cfg_focal = {**settings(), "occupancy_focal_gamma": 2.0, "occupancy_dice_weight": 0.5}
    model = PointCloudAutoencoder(cfg_plain)
    xyz = torch.tensor([[-0.875, -0.875, -0.875], [0.875, 0.875, 0.875]])
    rgb = torch.zeros(2, 3, dtype=torch.uint8)
    pw = torch.tensor([1.0, 4.0])
    target_plain = PointTargets(xyz, rgb, model.sizes, UNIT_BOUNDS)
    target_weighted = PointTargets(xyz, rgb, model.sizes, UNIT_BOUNDS, point_weights=pw)
    outputs = model.decode(torch.zeros(1, cfg_plain["latent_channels"], 1, 1, 1), UNIT_BOUNDS[None])
    logits = tuple(torch.randn_like(level, requires_grad=True) for level in outputs.occupancy)
    wrapped = replace(outputs, occupancy=logits)

    terms_plain, _ = reconstruction_terms(wrapped, [target_plain], cfg_plain)
    ref_levels = []
    for pred, label in zip(logits, target_plain.occupied):
        s = pred[0].float()
        bce = F.binary_cross_entropy_with_logits(s, label.to(s.dtype), reduction="none")
        pos = label.sum()
        neg = label.numel() - pos
        pl = (bce * label).sum() / pos.clamp_min(1)
        nl = (bce * ~label).sum() / neg.clamp_min(1)
        ref_levels.append((pl + nl) / ((pos > 0).int() + (neg > 0).int()))
    ref_plain = torch.stack(ref_levels).mean()
    torch.testing.assert_close(terms_plain["occupancy"], ref_plain)
    torch.testing.assert_close(
        torch.autograd.grad(terms_plain["occupancy"], logits, retain_graph=True),
        torch.autograd.grad(ref_plain, logits, retain_graph=True),
    )

    terms_focal, _ = reconstruction_terms(wrapped, [target_weighted], cfg_focal)
    ref_focal_levels = []
    for pred, label, vw in zip(logits, target_weighted.occupied, target_weighted.voxel_weights):
        s = pred[0].float()
        y = label.to(s.dtype)
        bce = F.binary_cross_entropy_with_logits(s, y, reduction="none")
        fl = ((1.0 - torch.exp(-bce)) ** 2.0) * bce
        pos = label.sum()
        neg = label.numel() - pos
        pos_w = y * vw
        neg_w = (~label).to(s.dtype)
        pl = (fl * pos_w).sum() / pos_w.sum().clamp_min(1.0)
        nl = (fl * neg_w).sum() / neg_w.sum().clamp_min(1.0)
        term = (pl + nl) / ((pos > 0).int() + (neg > 0).int())
        probs = s.sigmoid()
        cw = torch.where(label, vw, torch.ones_like(vw))
        dice = 1.0 - (2.0 * (cw * probs * y).sum() + 1.0) / ((cw * probs).sum() + (cw * y).sum() + 1.0)
        ref_focal_levels.append(term + 0.5 * dice)
    ref_focal = torch.stack(ref_focal_levels).mean()
    torch.testing.assert_close(terms_focal["occupancy"], ref_focal)
    torch.testing.assert_close(
        torch.autograd.grad(terms_focal["occupancy"], logits, retain_graph=True),
        torch.autograd.grad(ref_focal, logits, retain_graph=True),
    )

    empty_target = PointTargets(xyz[:0], rgb[:0], model.sizes, UNIT_BOUNDS,
                                point_weights=torch.empty(0),
                                foreground_mask=torch.empty(0, dtype=torch.bool),
                                dynamic_mask=torch.empty(0, dtype=torch.bool))
    terms_empty, metrics_empty = reconstruction_terms(wrapped, [empty_target], cfg_focal)
    assert torch.isfinite(terms_empty["occupancy"]) and metrics_empty["foreground_occupancy_recall"] == 0.0


def test_foreground_and_dynamic_point_weights_and_losses():
    cfg = {
        **settings(),
        "foreground": {"table_height_m": 0.0, "height_margin_m": 0.001, "foreground_weight": 4.0, "dynamic_weight": 2.0},
    }
    bounds = torch.tensor([[-0.29, -0.27, -0.03], [0.29, 0.27, 0.28]])
    size = (8, 8, 8)
    prev_xyz = torch.tensor([[0.0, 0.0, 0.0]])
    curr_xyz = torch.tensor([
        [0.0, 0.0, 0.0],       # 桌面且在上一帧体素内 -> 1.0
        [0.0, 0.0, 0.0005],    # 未超过 epsilon 且同体素 -> 1.0
        [0.0, 0.0, 0.002],     # 高于 epsilon 且同体素 -> 4.0
        [0.2, 0.2, 0.05],      # 高于 epsilon 且新占用体素 -> 8.0
        [0.2, 0.2, 0.0],       # 桌面但新占用体素 -> 2.0
    ])
    weights, fg_mask, dyn_mask = compute_point_weights(curr_xyz, bounds, size, cfg, prev_xyz)
    assert fg_mask.tolist() == [False, False, True, True, False]
    assert dyn_mask.tolist() == [False, False, False, True, True]
    torch.testing.assert_close(weights, torch.tensor([1.0, 1.0, 4.0, 8.0, 2.0]))

    w_first, _, dyn_first = compute_point_weights(curr_xyz, bounds, size, cfg, None)
    assert not dyn_first.any()
    torch.testing.assert_close(w_first, torch.tensor([1.0, 1.0, 4.0, 4.0, 1.0]))

    model = PointCloudAutoencoder(cfg)
    rgb = torch.tensor([[10, 20, 30], [20, 30, 40], [200, 100, 50], [250, 200, 100], [50, 60, 70]], dtype=torch.uint8)
    target_unweighted = PointTargets(curr_xyz, rgb, model.sizes, bounds)
    target_weighted = PointTargets(curr_xyz, rgb, model.sizes, bounds,
                                   point_weights=weights, foreground_mask=fg_mask, dynamic_mask=dyn_mask)
    outputs = model.decode(torch.zeros(1, cfg["latent_channels"], 1, 1, 1), bounds[None])
    terms_u, metrics_u = reconstruction_terms(outputs, [target_unweighted], cfg)
    terms_w, metrics_w = reconstruction_terms(outputs, [target_weighted], cfg)
    assert "foreground_color" not in metrics_u
    assert metrics_w["foreground_fraction"] == pytest.approx(0.4)
    assert metrics_w["dynamic_fraction"] == pytest.approx(0.4)
    assert all(key in metrics_w for key in ("foreground_color", "table_color",
                                            "foreground_coordinates", "table_coordinates",
                                            "foreground_occupancy_recall"))
    assert all(not value.requires_grad for value in metrics_w.values())
    assert not torch.isclose(terms_u["color"], terms_w["color"])

    # 一致性损失：全 1 权重等价于无加权；加权后前景体素梯度提升。
    first = torch.zeros(1, 4, 2, 2, 2, requires_grad=True)
    second = torch.ones(1, 4, 2, 2, 2)
    cons_xyz = torch.tensor([[0.0, 0.0, 0.0], [0.2, 0.2, 0.20]])
    cons_rgb = torch.zeros(2, 3, dtype=torch.uint8)
    t_sub = PointTargets(cons_xyz, cons_rgb, [(2, 2, 2)], bounds,
                         point_weights=torch.tensor([1.0, 8.0]))
    t_ones = PointTargets(cons_xyz, cons_rgb, [(2, 2, 2)], bounds)
    g_w = torch.autograd.grad(consistency_loss(first, second, [t_sub]), first)[0]
    g_u = torch.autograd.grad(consistency_loss(first, second, [t_ones]), first)[0]
    assert g_w[0, 0, 1, 1, 1].abs() > g_u[0, 0, 1, 1, 1].abs()
    assert g_w[0, 0, 1, 1, 0].abs() < g_u[0, 0, 1, 1, 0].abs()


def test_loss_curriculum_and_stationary_validation(tmp_path, monkeypatch):
    cfg = {
        **settings(),
        "loss_weights": {"occupancy": 0.25, "coordinates": 2.0, "color": 2.0, "uniformity": 0.1,
                         "continuity": 0.1, "background": 0.5, "consistency": 0.1},
        "loss_curriculum": {"ramp_fraction": 0.5, "start_scales": {"occupancy": 2.0, "coordinates": 0.5, "color": 0.25}},
    }
    w0 = scheduled_loss_weights(cfg, 0, 8)
    assert w0["occupancy"] == pytest.approx(0.5)
    assert w0["coordinates"] == pytest.approx(1.0)
    assert w0["color"] == pytest.approx(0.5)
    assert w0["background"] == pytest.approx(0.5)
    w_mid = scheduled_loss_weights(cfg, 2, 8)
    assert w_mid["occupancy"] == pytest.approx(0.25 * 1.5)
    assert w_mid["coordinates"] == pytest.approx(2.0 * 0.75)
    w_end = scheduled_loss_weights(cfg, 4, 8)
    assert w_end == pytest.approx(cfg["loss_weights"])
    assert scheduled_loss_weights({**cfg, "loss_curriculum": {"ramp_fraction": 0.0, "start_scales": {"color": 0.1}}},
                                  0, 8) == pytest.approx(cfg["loss_weights"])

    from src.training.world3d.encoder_decoder import engine

    data = tmp_path / "episodes"
    data.mkdir()
    archive = load_config()["storage"]["numeric_export"]
    bounds = [[-0.5, -0.5, -0.1], [0.5, 0.5, 0.3]]
    for episode in range(2):
        with ArrayArchiveWriter(data / f"{episode}.h5", archive, {"task": {"workspace": bounds}},
                                {"pipeline": "world3d", "bundle_id": f"{episode:064x}"}) as writer:
            xyz = np.array([[0.0, 0.0, 0.0], [0.1, 0.1, 0.05]], np.float32)
            rgb = np.full_like(xyz, 120, dtype=np.uint8)
            writer.write(0, {"point_cloud/xyz": xyz, "point_cloud/color": rgb}, {}, {})
            writer.write(1, {"point_cloud/xyz": xyz + 0.05, "point_cloud/color": rgb}, {}, {})

    seen_eval_weights = []
    orig_step = engine._step

    def spy_step(model, targets, s, profile=None, *, sample_weight=None, precision="fp32", forward=None,
                 loss_weights=None, probe_grad_norms=False, grad_norms_out=None):
        if sample_weight is None:
            seen_eval_weights.append(s["loss_weights"] if loss_weights is None else loss_weights)
        return orig_step(model, targets, s, profile, sample_weight=sample_weight, precision=precision,
                         forward=forward, loss_weights=loss_weights, probe_grad_norms=probe_grad_norms,
                         grad_norms_out=grad_norms_out)

    monkeypatch.setattr(engine, "_step", spy_step)
    train({**cfg, "data": str(data), "device": "cpu", "epochs": 2, "max_steps": 1,
           "grad_norm_log_every": 0, "output": str(tmp_path / "out")})
    assert seen_eval_weights and all(w == cfg["loss_weights"] for w in seen_eval_weights)


def test_grad_norm_probing_is_side_effect_free_and_logged(tmp_path):
    data = tmp_path / "episodes"
    data.mkdir()
    archive = load_config()["storage"]["numeric_export"]
    bounds = [[-0.5, -0.5, -0.1], [0.5, 0.5, 0.3]]
    for episode in range(2):
        with ArrayArchiveWriter(data / f"{episode}.h5", archive, {"task": {"workspace": bounds}},
                                {"pipeline": "world3d", "bundle_id": f"{episode:064x}"}) as writer:
            xyz = np.array([[0.0, 0.0, 0.0], [0.1, 0.1, 0.05], [-0.1, 0.1, 0.08]], np.float32)
            rgb = np.array([[100, 100, 100], [200, 50, 50], [50, 200, 50]], dtype=np.uint8)
            for frame in range(3):
                writer.write(frame, {"point_cloud/xyz": xyz + frame * 0.02, "point_cloud/color": rgb}, {}, {})

    base_cfg = {**settings(), "data": str(data), "device": "cpu", "epochs": 2, "max_steps": 2, "ema_decay": 0.9}
    probed = train({**base_cfg, "grad_norm_log_every": 1, "output": str(tmp_path / "probed")})
    silent = train({**base_cfg, "grad_norm_log_every": 0, "output": str(tmp_path / "silent")})

    left = torch.load(probed["checkpoint"], weights_only=True)
    right = torch.load(silent["checkpoint"], weights_only=True)
    for field in ("model", "online_model", "optimizer", "scheduler"):
        torch.testing.assert_close(left[field], right[field], rtol=0, atol=0)
    assert torch.equal(left["ranks"][0]["cpu_rng"], right["ranks"][0]["cpu_rng"])

    assert silent["grad_norms"] is None
    assert probed["grad_norms"] is not None and probed["grad_norms"]["step"] == 2
    dec_norms = probed["grad_norms"]["decoder_input"]
    lat_norms = probed["grad_norms"]["latent"]
    ratios = probed["grad_norms"]["ratio_to_occupancy"]
    assert all(math.isfinite(dec_norms[k]) and dec_norms[k] >= 0 for k in ("occupancy", "coordinates", "color"))
    assert math.isfinite(lat_norms["consistency"]) and lat_norms["consistency"] >= 0
    assert ratios["occupancy"] == pytest.approx(1.0)
    rows = [json.loads(line) for line in (Path(base_cfg["data"]).parent / "probed" / "metrics.jsonl").read_text().splitlines()]
    assert rows[-1]["grad_norms"] == probed["grad_norms"]
    assert rows[-1]["loss_weights"] == probed["loss_weights"]
