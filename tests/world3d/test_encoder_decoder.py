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
from src.model.world3d.encoder_decoder.sparse import (LOCAL_GEOM_DIM, POINT_PATCH_SIZE, SerializedPointBlock,
                                                     SparseBlock, SparseDownsample, flat_index, local_geometry_features,
                                                     morton_code_3d, serialize_points, voxel_coordinates)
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

    # 直接通过 encode_normalized 对照点序列化与稀疏骨干的同步计数。
    stats = {"ser_unique": 0, "total_unique": 0, "rb_where": 0, "down_bool_index": 0}
    in_ser = False
    in_rb = False
    in_down = False
    orig_unique = torch.Tensor.unique
    orig_where = torch.where
    orig_getitem = torch.Tensor.__getitem__
    orig_ser = sparse.serialize_points
    orig_rb = SparseBlock.build_rulebook
    orig_down = SparseDownsample.forward

    def tracked_unique(self, *args, **kwargs):
        stats["total_unique"] += 1
        if in_ser:
            stats["ser_unique"] += 1
        return orig_unique(self, *args, **kwargs)

    def tracked_where(*args, **kwargs):
        if in_rb and len(args) == 1:
            stats["rb_where"] += 1
        return orig_where(*args, **kwargs)

    def tracked_getitem(self, key):
        if in_down and isinstance(key, torch.Tensor) and key.dtype == torch.bool:
            stats["down_bool_index"] += 1
        return orig_getitem(self, key)

    def tracked_ser(*args, **kwargs):
        nonlocal in_ser
        in_ser = True
        try:
            return orig_ser(*args, **kwargs)
        finally:
            in_ser = False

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
    monkeypatch.setattr(sparse, "serialize_points", tracked_ser)
    monkeypatch.setattr("src.model.world3d.encoder_decoder.model.serialize_points", tracked_ser)
    monkeypatch.setattr(SparseBlock, "build_rulebook", tracked_rb)
    monkeypatch.setattr(SparseDownsample, "forward", tracked_down)

    with torch.no_grad():
        latent = model.encode_normalized(xyz, rgb, bounds)
    assert latent.shape == (2, cfg["latent_channels"], 2, 2, 2)
    assert stats["ser_unique"] == 0
    assert stats["total_unique"] == 1 + len(model.down)
    assert stats["rb_where"] == 0
    assert stats["down_bool_index"] == 0

    # 验证 >256 点的双序莫顿序列化批隔离与双向映射精确可逆。
    positions = (torch.cat(xyz) + 1.0) * 8.0
    lengths = [len(p) for p in xyz]
    batches = torch.arange(2).repeat_interleave(torch.tensor(lengths))
    serialized = serialize_points(positions, batches, lengths)
    assert serialized.num_patches == sum((n + POINT_PATCH_SIZE - 1) // POINT_PATCH_SIZE for n in lengths)
    for order in serialized.orders:
        restored = order.positions.reshape(-1, 3)[order.scatter]
        torch.testing.assert_close(restored, positions)
        gathered_batches = batches[order.gather].view(serialized.num_patches, serialized.patch_size)
        for row, mask in zip(gathered_batches, serialized.valid_mask, strict=True):
            assert len(row[mask].unique()) == 1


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


def test_morton_code_and_serialization_isolation_and_roundtrip():
    coords = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [3, 5, 7], [65500, 65500, 65500]])
    codes = morton_code_3d(coords)
    assert codes[:4].tolist() == [0, 1, 2, 4]
    assert len(codes.unique()) == len(coords)

    # 覆盖空批次与包含中间空样本、单点、重复坐标的变长批次。
    empty = serialize_points(torch.empty(0, 3), torch.empty(0, dtype=torch.long), [0, 0])
    assert empty.num_patches == 0 and empty.valid_mask.shape == (0, POINT_PATCH_SIZE)
    assert local_geometry_features(empty).shape == (0, LOCAL_GEOM_DIM)

    gen = torch.Generator().manual_seed(11)
    s0 = torch.cat((torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]), 8.0 * torch.rand(33, 3, generator=gen)))
    s1 = torch.empty(0, 3)
    s2 = torch.tensor([[2.5, 3.5, 4.5]])
    lengths = [len(s0), len(s1), len(s2)]
    positions = torch.cat((s0, s1, s2))
    batch = torch.arange(len(lengths)).repeat_interleave(torch.tensor(lengths))
    serialized = serialize_points(positions, batch, lengths)
    # 样本 0 占 2 块，样本 1 占 0 块，样本 2 占 1 块。
    assert serialized.num_patches == 3
    assert serialized.valid_mask.sum(-1).tolist() == [32, 3, 1]
    assert serialized.valid_mask[:, 0].all()
    values = torch.arange(len(positions), dtype=torch.float32)[:, None].expand(-1, 4)
    for order in serialized.orders:
        gathered = values[order.gather]
        restored = gathered[order.scatter]
        torch.testing.assert_close(restored, values)
        assert (order.sq_distances.diagonal(dim1=-2, dim2=-1) == 0).all()
        assert order.sq_distances.isfinite().all()
        # 验证前两块仅含样本 0，第三块仅含样本 2。
        patch_batches = batch[order.gather].view(3, POINT_PATCH_SIZE)
        assert (patch_batches[:2][serialized.valid_mask[:2]] == 0).all()
        assert (patch_batches[2][serialized.valid_mask[2]] == 2).all()


def test_local_geometry_features_invariance_and_plane_covariance():
    # 孤立单点精确输出零向量。
    single = serialize_points(torch.tensor([[3.0, 4.0, 5.0]]), torch.tensor([0]), [1])
    torch.testing.assert_close(local_geometry_features(single), torch.zeros(1, LOCAL_GEOM_DIM))

    # Z=0 平面网格：法向 Z 方差为零，XX + YY 归一化迹接近 1，且具备平移与尺度不变性。
    xs, ys = torch.meshgrid(torch.linspace(-0.6, 0.6, 5), torch.linspace(-0.6, 0.6, 5), indexing="ij")
    plane = torch.stack((xs.flatten(), ys.flatten(), torch.zeros(25)), dim=-1) + 4.0
    plane = plane.requires_grad_()
    ser_plane = serialize_points(plane, torch.zeros(25, dtype=torch.long), [25])
    geom_plane = local_geometry_features(ser_plane)
    assert geom_plane.shape == (25, LOCAL_GEOM_DIM)
    assert geom_plane.isfinite().all()
    # 平面法向 Z 分量偏移和协方差均精确为零。
    torch.testing.assert_close(geom_plane[:, 2], torch.zeros(25))
    torch.testing.assert_close(geom_plane[:, 5], torch.zeros(25))
    torch.testing.assert_close(geom_plane[:, 7], torch.zeros(25))
    torch.testing.assert_close(geom_plane[:, 8], torch.zeros(25))
    # 中心点局部质心偏移为 0，归一化 XX+YY 接近 1。
    torch.testing.assert_close(geom_plane[12, :3], torch.zeros(3), atol=1e-6, rtol=0)
    assert geom_plane[12, 3] + geom_plane[12, 4] > 0.99
    geom_plane.square().sum().backward()
    assert plane.grad.isfinite().all() and plane.grad.norm() > 0

    # 平移不变性。
    shifted = serialize_points(plane.detach() + torch.tensor([17.25, -2.5, 9.0]),
                               torch.zeros(25, dtype=torch.long), [25])
    torch.testing.assert_close(local_geometry_features(shifted), geom_plane.detach(), atol=1e-5, rtol=1e-5)

    # 1D 线段各向异性：沿 X 轴排列时 cov_xx >> cov_yy = cov_zz = 0。
    line = torch.stack((torch.linspace(1.0, 2.5, 8), torch.full((8,), 2.0), torch.full((8,), 3.0)), dim=-1)
    geom_line = local_geometry_features(serialize_points(line, torch.zeros(8, dtype=torch.long), [8]))
    assert (geom_line[:, 3] > 0.99).all()
    torch.testing.assert_close(geom_line[:, 4:9], torch.zeros(8, 5))


def test_encoder_point_frontend_is_isotropic_and_scale_invariant():
    cfg = load_config()
    workspace = cfg["world3d"]["workspace"]
    bounds = torch.tensor([workspace["lower"], workspace["upper"]], dtype=torch.float32)
    model = PointCloudAutoencoder(cfg["world3d_encoder_decoder"]).eval()
    size = torch.tensor(model.sizes[0], dtype=torch.float32)
    edge = (bounds[1] - bounds[0]).div(size).amin()
    gen = torch.Generator().manual_seed(5)
    xyz = torch.rand((45, 3), generator=gen) * 0.20 + torch.tensor([-0.10, -0.10, 0.02])
    rgb = torch.randint(256, xyz.shape, dtype=torch.uint8, generator=gen)
    captured_inputs, captured_serialized = [], []
    input_hook = model.point_input.register_forward_pre_hook(lambda _m, args: captured_inputs.append(args[0]))
    block_hook = model.point_blocks[0].register_forward_pre_hook(lambda _m, args: captured_serialized.append(args[1]))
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

    # 验证序列化坐标间距与米制欧氏距离 / edge 完全一致（各向同性）。
    ser = captured_serialized[0]
    order0 = ser.orders[0]
    valid_count = ser.valid_mask[0].sum().item()
    idx0 = order0.gather[:valid_count]
    expected_d2 = ((xyz[idx0, None] - xyz[idx0]) / edge).square().sum(-1)
    torch.testing.assert_close(order0.sq_distances[0, :valid_count, :valid_count], expected_d2, atol=1e-4, rtol=1e-4)

    # 工作区等比放大 2 倍后，各向同性坐标、10D 局部几何和输出 latent 均保持不变。
    scaled_inputs, scaled_serialized = [], []
    input_hook = model.point_input.register_forward_pre_hook(lambda _m, args: scaled_inputs.append(args[0]))
    block_hook = model.point_blocks[0].register_forward_pre_hook(lambda _m, args: scaled_serialized.append(args[1]))
    with torch.no_grad():
        scaled_latent = model.encode([xyz * 2.0], [rgb], [bounds * 2.0])
    input_hook.remove()
    block_hook.remove()
    torch.testing.assert_close(scaled_inputs[0][:, -LOCAL_GEOM_DIM:], captured_inputs[0][:, -LOCAL_GEOM_DIM:],
                               atol=1e-5, rtol=1e-5)
    assert torch.equal(scaled_serialized[0].orders[0].gather, order0.gather)
    torch.testing.assert_close(scaled_latent, latent, atol=1e-6, rtol=1e-6)


def test_point_layout_gap_and_full_decode():
    cfg = settings()
    cfg["grid_size"] = [16, 16, 16]
    model = PointCloudAutoencoder(cfg)
    assert (model.point_input.in_features, model.point_input.out_features) == (9 + 24 + LOCAL_GEOM_DIM, 16)
    assert [(block.channels, block.heads) for block in model.point_blocks] == [(16, 2), (16, 2), (32, 4), (32, 4)]
    assert (model.point_expand.in_features, model.point_expand.out_features) == (16, 32)
    assert (model.pool_proj.in_features, model.pool_proj.out_features) == (64, 32)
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
    last, fills, serialized_calls, projections = [], [], [], []
    first_hook = model.sparse[-1][-1].register_forward_hook(lambda _module, _args, result: last.append(result))
    second_hook = model.fill.register_forward_pre_hook(lambda _module, args: fills.append(args[0]))
    point_hook = model.point_blocks[0].register_forward_pre_hook(
        lambda _module, args: serialized_calls.append(args[1]))
    with model.latent.register_forward_hook(lambda _module, _args, result: projections.append(result)):
        latent = model.encode_normalized([xyz, other, xyz[:0]], [rgb, rgb, rgb[:0]], bounds.expand(3, -1, -1))
    first_hook.remove()
    second_hook.remove()
    point_hook.remove()
    ser = serialized_calls[0]
    assert ser.num_patches == 2
    assert ser.valid_mask.sum(-1).tolist() == [2, 2]
    expected_positions = 8 * (torch.cat((xyz, other)) + 1) * torch.tensor([1., 2., 4.])
    torch.testing.assert_close(ser.orders[0].positions.reshape(-1, 3)[ser.orders[0].scatter], expected_positions)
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
    params = (model.point_input.weight, model.point_blocks[3].proj.weight,
              model.point_expand.weight, model.pool_mean_norm.weight, model.pool_max_norm.weight,
              model.pool_proj.weight, model.sparse[0][0].kernel, model.down[0].projections,
              model.fill[0].weight, model.fuse[0].norm.weight)
    actual_grads = torch.autograd.grad((actual * weight).sum(), params)
    expected_grads = torch.autograd.grad((expected * weight).sum(), params)
    torch.testing.assert_close(actual_grads, expected_grads, rtol=1e-4, atol=3e-5)
    # 含输入坐标梯度在内的数学严格等价性以 FP64 验证，消除跨批 BLAS 舍入放大。
    double_model = deepcopy(model).double()
    double_first = first.detach().double().requires_grad_()
    double_second = second.detach().double().requires_grad_()
    double_xyz = [double_first, double_first[:0].detach(), double_second]
    double_actual = double_model.encode_normalized(double_xyz, rgb, bounds.double())
    double_expected = torch.cat([double_model.encode_normalized([points], [colors], box[None])
                                 for points, colors, box in zip(double_xyz, rgb, bounds.double(), strict=True)])
    double_inputs = (double_first, double_second, double_model.point_input.weight,
                     double_model.point_blocks[3].proj.weight, double_model.point_expand.weight,
                     double_model.pool_mean_norm.weight, double_model.pool_max_norm.weight,
                     double_model.pool_proj.weight, double_model.sparse[0][0].kernel,
                     double_model.down[0].projections, double_model.fill[0].weight,
                     double_model.fuse[0].norm.weight)
    double_weight = weight.double()
    torch.testing.assert_close(
        torch.autograd.grad((double_actual * double_weight).sum(), double_inputs),
        torch.autograd.grad((double_expected * double_weight).sum(), double_inputs),
        rtol=2e-5, atol=2e-6,
    )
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


def test_serialized_point_block_padding_invariance_rope_and_decay():
    torch.manual_seed(19)
    block = SerializedPointBlock(16, 2)
    features = torch.randn(5, 16, requires_grad=True)
    positions = torch.rand(5, 3) * 2.0
    batch = torch.zeros(5, dtype=torch.long)

    padded_ser = serialize_points(positions, batch, [5], patch_size=POINT_PATCH_SIZE)
    tight_ser = serialize_points(positions, batch, [5], patch_size=5)
    padded_out = block(features, padded_ser, order_index=0)
    tight_out = block(features, tight_ser, order_index=0)
    torch.testing.assert_close(padded_out, tight_out, atol=1e-6, rtol=1e-5)
    inputs = (features, *block.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(padded_out.square().sum(), inputs, retain_graph=True),
        torch.autograd.grad(tight_out.square().sum(), inputs),
        atol=1e-5, rtol=1e-5,
    )

    # 3D RoPE 与距离衰减在整体坐标平移下保持不变。
    with torch.no_grad():
        shifted_ser = serialize_points(positions + 8.0, batch, [5], patch_size=5)
        torch.testing.assert_close(block(features, shifted_ser, order_index=0), tight_out, atol=1e-5, rtol=1e-5)

    # 高斯衰减抑制同一块内远距点对局部注意力的影响。
    far_positions = torch.cat((positions[:4], torch.tensor([[100.0, 100.0, 100.0]])))
    far_ser = serialize_points(far_positions, batch, [5], patch_size=5)
    altered_features = features.detach().clone()
    altered_features[4] += 10.0
    with torch.no_grad():
        base_far = block(features, far_ser, order_index=0)
        perturbed_far = block(altered_features, far_ser, order_index=0)
    torch.testing.assert_close(perturbed_far[:4], base_far[:4], atol=1e-5, rtol=1e-5)

    # 空点云与 CPU BF16 autocast 均不产生 NaN。
    empty_ser = serialize_points(torch.empty(0, 3), torch.empty(0, dtype=torch.long), [0])
    assert block(torch.empty(0, 16), empty_ser, order_index=0).shape == (0, 16)
    bf16_feat = features.detach().clone().requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        bf16_out = block(bf16_feat, padded_ser, order_index=1)
    assert bf16_out.isfinite().all()
    bf16_out.float().square().sum().backward()
    assert bf16_feat.grad.isfinite().all()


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
    assert left["version"] == right["version"] == 13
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
    torch.save({"kind": "world3d_encoder_decoder", "version": 12}, legacy)
    with pytest.raises(ValueError, match="版本 12.*当前版本为 v13"):
        train(cfg, resume=legacy)
    with pytest.raises(ValueError, match="版本 12.*当前版本为 v13"):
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
    hook = model.pool_proj.register_forward_pre_hook(lambda _m, args: pooled.append(args[0].detach().clone()))
    with torch.no_grad():
        model.encode_normalized([xyz], [rgb], UNIT_BOUNDS[None])
        mean_part, max_part = pooled[-1].split(32, dim=-1)
        torch.testing.assert_close(mean_part[1], max_part[1], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(mean_part.square().mean(-1), torch.ones(2), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(max_part.square().mean(-1), torch.ones(2), atol=1e-4, rtol=1e-4)
        model.pool_mean_norm.weight.fill_(2.0)
        model.encode_normalized([xyz], [rgb], UNIT_BOUNDS[None])
        scaled_mean, unchanged_max = pooled[-1].split(32, dim=-1)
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
        "pool_proj": model.pool_proj,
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
        for block in model.point_blocks:
            assert all(p.grad is not None and p.grad.isfinite().all() and p.grad.norm() > 0
                       for p in block.parameters())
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


@pytest.mark.parametrize("with_foreground", [False, True])
def test_reconstruction_terms_batched_matches_per_sample_values_and_gradients(with_foreground):
    torch.manual_seed(42)
    cfg = {
        **settings(),
        "color_top_k": 3,
        "color_chunk": 4,
        "occupancy_focal_gamma": 2.0 if with_foreground else 0.0,
        "occupancy_dice_weight": 0.5 if with_foreground else 0.0,
    }
    model = PointCloudAutoencoder(cfg)
    bounds_list = [
        torch.tensor([[-0.5, -0.4, -0.2], [0.5, 0.4, 0.3]]),
        torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]),
        torch.tensor([[-0.3, -0.6, -0.15], [0.6, 0.2, 0.45]]),
        torch.tensor([[-0.8, -0.5, -0.25], [0.4, 0.7, 0.35]]),
    ]
    counts = [5, 0, 3, 7]
    targets = []
    for box, count in zip(bounds_list, counts):
        if count == 0:
            xyz = torch.empty(0, 3)
            rgb = torch.empty(0, 3, dtype=torch.uint8)
            pw = torch.empty(0) if with_foreground else None
            fg = torch.empty(0, dtype=torch.bool) if with_foreground else None
            dyn = torch.empty(0, dtype=torch.bool) if with_foreground else None
        else:
            frac = torch.rand(count, 3)
            xyz = box[0] + (box[1] - box[0]) * frac
            rgb = torch.randint(0, 256, (count, 3), dtype=torch.uint8)
            if with_foreground:
                pw = torch.tensor([1.0 + (i % 4) * 1.5 for i in range(count)])
                fg = torch.tensor([i % 2 == 0 for i in range(count)], dtype=torch.bool)
                dyn = torch.tensor([i % 3 == 0 for i in range(count)], dtype=torch.bool)
            else:
                pw = fg = dyn = None
        targets.append(PointTargets(xyz, rgb, model.sizes, box,
                                    point_weights=pw, foreground_mask=fg, dynamic_mask=dyn))

    bounds = torch.stack(bounds_list)
    latent = torch.randn(len(targets), cfg["latent_channels"], *model.sizes[-1])
    with torch.no_grad():
        base = model.decode(latent, bounds)
    occupancy = tuple(torch.randn_like(level, requires_grad=True) for level in base.occupancy)
    fields = replace(
        base.gaussians,
        center=(base.gaussians.center + 0.01 * torch.randn_like(base.gaussians.center)).detach().requires_grad_(),
        scale=base.gaussians.scale.detach().requires_grad_(),
        rotation=base.gaussians.rotation.detach().requires_grad_(),
        opacity=base.gaussians.opacity.detach().requires_grad_(),
        texture=base.gaussians.texture.detach().requires_grad_(),
    )
    decoded = replace(base, occupancy=occupancy, gaussians=fields)

    batched_terms, batched_metrics = reconstruction_terms(decoded, targets, cfg)
    assert all(not value.requires_grad for value in batched_metrics.values())
    batched_loss = sum(cfg["loss_weights"][k] * v for k, v in batched_terms.items())
    leaf_inputs = (*occupancy, fields.center, fields.scale, fields.rotation, fields.opacity, fields.texture)
    batched_grads = torch.autograd.grad(batched_loss, leaf_inputs)

    per_terms, per_metrics = {}, {}
    per_losses = []
    for index, target in enumerate(targets):
        single_occ = tuple(level[index:index + 1] for level in occupancy)
        single_fields = replace(
            fields,
            center=fields.center[index:index + 1],
            scale=fields.scale[index:index + 1],
            rotation=fields.rotation[index:index + 1],
            opacity=fields.opacity[index:index + 1],
            texture=fields.texture[index:index + 1],
        )
        t_item, m_item = reconstruction_terms(replace(base, occupancy=single_occ, gaussians=single_fields),
                                              [target], cfg)
        for k, v in t_item.items():
            per_terms[k] = per_terms.get(k, 0) + v / len(targets)
        for k, v in m_item.items():
            per_metrics[k] = per_metrics.get(k, 0) + v / len(targets)
        per_losses.append(sum(cfg["loss_weights"][k] * v for k, v in t_item.items()) / len(targets))
    per_grads = torch.autograd.grad(sum(per_losses), leaf_inputs)

    for key in batched_terms:
        torch.testing.assert_close(batched_terms[key], per_terms[key], atol=1e-6, rtol=1e-5)
    assert set(batched_metrics) == set(per_metrics)
    for key in batched_metrics:
        torch.testing.assert_close(batched_metrics[key], per_metrics[key], atol=1e-6, rtol=1e-5)
    for actual_g, expected_g in zip(batched_grads, per_grads, strict=True):
        torch.testing.assert_close(actual_g, expected_g, atol=1e-6, rtol=1e-5)

    # 全空批次检查
    empty_targets = [
        PointTargets(torch.empty(0, 3), torch.empty(0, 3, dtype=torch.uint8), model.sizes, bounds_list[0],
                     point_weights=torch.empty(0) if with_foreground else None,
                     foreground_mask=torch.empty(0, dtype=torch.bool) if with_foreground else None,
                     dynamic_mask=torch.empty(0, dtype=torch.bool) if with_foreground else None)
        for _ in range(2)
    ]
    empty_occ = tuple(torch.zeros_like(level[:2], requires_grad=True) for level in occupancy)
    empty_fields = replace(
        fields,
        center=fields.center[:2].detach().requires_grad_(),
        scale=fields.scale[:2].detach().requires_grad_(),
        rotation=fields.rotation[:2].detach().requires_grad_(),
        opacity=fields.opacity[:2].detach().requires_grad_(),
        texture=fields.texture[:2].detach().requires_grad_(),
    )
    empty_terms, empty_metrics = reconstruction_terms(
        replace(base, occupancy=empty_occ, gaussians=empty_fields), empty_targets, cfg
    )
    assert all(torch.isfinite(v) and v.dtype == torch.float32 for v in empty_terms.values())
    assert all(empty_terms[k] == 0 for k in ("coordinates", "color", "uniformity", "continuity"))
    if with_foreground:
        assert empty_metrics["foreground_occupancy_recall"] == 0.0
        assert empty_metrics["foreground_color"] == 0.0
    empty_loss = sum(cfg["loss_weights"][k] * v for k, v in empty_terms.items())
    empty_loss.backward()
    assert all(t.grad is None or t.grad.isfinite().all() for t in (*empty_occ, empty_fields.opacity, empty_fields.texture))


@pytest.mark.parametrize("with_foreground", [False, True])
def test_reconstruction_terms_batches_calls_and_weighted_point_color(monkeypatch, with_foreground):
    torch.manual_seed(7)
    cfg = {**settings(), "color_top_k": 3, "color_chunk": 5}
    model = PointCloudAutoencoder(cfg)
    targets = []
    total_points = 0
    for count in (3, 4, 2, 3):
        xyz = torch.rand(count, 3) * 1.6 - 0.8
        rgb = torch.randint(0, 256, (count, 3), dtype=torch.uint8)
        pw = torch.linspace(1.0, 3.0, count) if with_foreground else None
        fg = torch.tensor([i % 2 == 0 for i in range(count)], dtype=torch.bool) if with_foreground else None
        targets.append(PointTargets(xyz, rgb, model.sizes, UNIT_BOUNDS,
                                    point_weights=pw, foreground_mask=fg))
        total_points += count

    bounds = UNIT_BOUNDS[None].expand(len(targets), -1, -1)
    outputs = model.decode(torch.zeros(len(targets), cfg["latent_channels"], *model.sizes[-1]), bounds)

    counts = {"matches": 0, "rotation": 0, "bce": 0, "color_chunks": 0}
    orig_matches = losses._coordinate_matches
    orig_rotation = losses.rotation_matrix
    orig_bce = F.binary_cross_entropy_with_logits
    orig_pc = losses.point_color
    orig_pcc = losses._point_color_chunk

    def count_matches(centers, target, color_top_k=None):
        counts["matches"] += 1
        return orig_matches(centers, target, color_top_k)

    def count_rotation(rotation):
        counts["rotation"] += 1
        return orig_rotation(rotation)

    def count_bce(*args, **kwargs):
        counts["bce"] += 1
        return orig_bce(*args, **kwargs)

    def count_pc(*args, **kwargs):
        counts["color_chunks"] += 1
        return orig_pc(*args, **kwargs)

    def count_pcc(*args, **kwargs):
        counts["color_chunks"] += 1
        return orig_pcc(*args, **kwargs)

    monkeypatch.setattr(losses, "_coordinate_matches", count_matches)
    monkeypatch.setattr(losses, "rotation_matrix", count_rotation)
    monkeypatch.setattr(F, "binary_cross_entropy_with_logits", count_bce)
    monkeypatch.setattr(losses, "point_color", count_pc)
    monkeypatch.setattr(losses, "_point_color_chunk", count_pcc)

    profile = {}
    with torch.no_grad():
        reconstruction_terms(outputs, targets, cfg, profile=profile)
    assert counts["matches"] == 1
    assert counts["rotation"] == 1
    assert counts["bce"] == len(outputs.occupancy)
    assert counts["color_chunks"] == math.ceil(total_points / cfg["color_chunk"])
    assert profile["matching"] > 0

    # 验证 point_color(..., weights=...) 行为
    c = torch.rand(2, 3)
    s = torch.full((2, 3), 0.3)
    ax = torch.eye(3).expand(2, 3, 3)
    op = torch.full((2,), 0.5)
    tx = torch.rand(2, 2, 2, 3)
    pts = torch.rand(3, 3)
    exp = torch.rand(3, 3)
    cand = torch.tensor([[0, 1], [1, -1], [0, -1]])
    w = torch.tensor([0.2, 0.5, 0.3])
    c_unweighted, cov_unweighted = orig_pc(c, s, ax, op, tx, pts, exp, cand, 0.25)
    c_ones, cov_ones = orig_pc(c, s, ax, op, tx, pts, exp, cand, 0.25, weights=torch.ones(3))
    torch.testing.assert_close((c_ones, cov_ones), (c_unweighted, cov_unweighted))
    c_w, cov_w = orig_pc(c, s, ax, op, tx, pts, exp, cand, 0.25, weights=w)
    per_c = torch.stack([orig_pc(c, s, ax, op, tx, pts[i:i + 1], exp[i:i + 1], cand[i:i + 1], 0.25)[0]
                         for i in range(3)])
    per_cov = torch.stack([orig_pc(c, s, ax, op, tx, pts[i:i + 1], exp[i:i + 1], cand[i:i + 1], 0.25)[1]
                           for i in range(3)])
    torch.testing.assert_close(c_w, (per_c * w).sum())
    torch.testing.assert_close(cov_w, (per_cov * w).sum())
    assert load_config()["world3d_encoder_decoder"]["color_chunk"] == 16384
