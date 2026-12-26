"""验证 3DWS 打包编码、逐类渲染监督与评估、分图反传、精度策略、梯度诊断和断点恢复。

模块: tests/world3d/test_encoder_decoder.py
依赖: pytest, numpy, torch, config, data, src.model, src.training
读取配置: world3d_encoder_decoder, storage.numeric_export
对外接口: —
"""

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.nn import functional as F

from config import load_config
from data import ArrayArchiveReader, ArrayArchiveWriter
from data.world3d import (FOREGROUND_SEMANTIC_NAMES, ViewCloudFrames, semantic_class_lookup, split_view_episodes,
                          view_episodes)
from src.model.world3d.encoder_decoder import (PointCloudAutoencoder, RenderedViews, camera_matrices, eval_sh_colors,
                                               gaussian_channels, matrix_to_quaternion, normalize_latent,
                                               orthonormalize_6d, render_gaussians, rotation_matrix)
from src.model.world3d.encoder_decoder import losses, renderer, sparse
from src.model.world3d.encoder_decoder import model as encoder_model
from src.model.world3d.encoder_decoder.losses import (RenderTargets, augmented_view, consistency_loss,
                                                      perturb_latent, reconstruction_terms, scheduled_loss_weights)
from src.model.world3d.encoder_decoder.model import (FuseBlock, icnr_init_3d, normalize_xyz, pixel_shuffle_3d,
                                                     voxel_centers)
from src.model.world3d.encoder_decoder.sparse import (LOCAL_GEOM_DIM, POINT_PATCH_SIZE, SerializedPointBlock,
                                                     SparseBlock, SparseDownsample, flat_index, grid_coordinates,
                                                     local_geometry_features, morton_code_3d, serialize_points,
                                                     voxel_coordinates)
from src.training.world3d.encoder_decoder import load_model, train
from src.training.distributed import DistributedRun
from src.training.world3d.encoder_decoder.cloud_batches import CloudOrder, cloud_loader
from src.training.world3d.encoder_decoder.engine import _accumulate, _batch, _evaluate, _step, _summarize_metrics
from src.world3d.points import DepthCloud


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
                                                             "render_size": [16, 16],
                                                             "batch_size": 1}})["world3d_encoder_decoder"]


def _synthetic_calibration(bounds=UNIT_BOUNDS, size=(16, 16)):
    w, h = size
    cx_box, cy_box, cz_box = ((bounds[0] + bounds[1]) * 0.5).tolist()
    top = {
        "K": [[float(w), 0.0, (w - 1) * 0.5], [0.0, float(h), (h - 1) * 0.5], [0.0, 0.0, 1.0]],
        "camera_to_world_R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "camera_to_world_t": [cx_box, cy_box, float(bounds[1, 2]) + 1.2],
        "width": w,
        "height": h,
        "near": 0.01,
        "far": 5.0,
    }
    angle = math.radians(30.0)
    ca, sa = math.cos(angle), math.sin(angle)
    side = {
        "K": [[float(w), 0.0, (w - 1) * 0.5], [0.0, float(h), (h - 1) * 0.5], [0.0, 0.0, 1.0]],
        "camera_to_world_R": [[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]],
        "camera_to_world_t": [cx_box, float(bounds[0, 1]) - 0.8, cz_box + 0.9],
        "width": w,
        "height": h,
        "near": 0.01,
        "far": 5.0,
    }
    return {"overhead": top, "front_left": side}


def _synthetic_views(bounds=UNIT_BOUNDS, size=(16, 16), num_cams=2, *, fill_rgb=0.5, fill_depth=1.5, fill_seg=4):
    w, h = size
    cals = list(_synthetic_calibration(bounds, size).values())[:num_cams]
    viewmats, ks, near_fars = [], [], []
    for cal in cals:
        vm, k_mat, _, _ = camera_matrices(cal)
        viewmats.append(torch.from_numpy(vm))
        ks.append(torch.from_numpy(k_mat))
        near_fars.append((cal["near"], cal["far"]))
    return {
        "rgb": torch.full((num_cams, h, w, 3), fill_rgb, dtype=torch.float32),
        "depth": torch.full((num_cams, h, w), fill_depth, dtype=torch.float32),
        "depth_valid": torch.ones((num_cams, h, w), dtype=torch.bool),
        "seg": torch.full((num_cams, h, w), fill_seg, dtype=torch.long),
        "viewmat": torch.stack(viewmats),
        "K": torch.stack(ks),
        "near_far": torch.tensor(near_fars, dtype=torch.float32),
    }


def _write_multiview_archive(path, archive, bounds, frames=3, size=(16, 16), seed=None, *, extra_cameras=0):
    w, h = size
    cals = _synthetic_calibration(torch.tensor(bounds, dtype=torch.float32), size)
    for index in range(extra_cameras):
        camera = deepcopy(cals["overhead"])
        camera["camera_to_world_t"][0] += (index + 1) * 0.1
        cals[f"extra_{index}"] = camera
    entities = {
        "task_table": {"id": 1, "class_id": 1, "class_name": "table", "role": "table"},
        "left/base_link": {"id": 2, "class_id": 2, "class_name": "left/base_link", "role": "robot"},
        "right/base_link": {"id": 3, "class_id": 3, "class_name": "right/base_link", "role": "robot"},
        "cloth_0": {"id": 4, "class_id": 4, "class_name": "cloth_0", "role": "object"},
    }
    description = {"task": {"workspace": bounds}, "entities": entities}
    attributes = {
        "pipeline": "world3d",
        "task": "cloth",
        "seed": path.stem if seed is None else seed,
        "bundle_id": f"{path.stem:0<64}",
    }
    xyz_base = np.array([[0.1, 0.1, 0.05], [0.15, 0.12, 0.06], [0.25, 0.22, 0.08]], np.float32)
    with ArrayArchiveWriter(path, archive, description, attributes) as writer:
        for frame in range(frames):
            arrays = {
                "point_cloud/xyz": xyz_base + frame * 0.01,
                "point_cloud/color": np.full_like(xyz_base, 120, dtype=np.uint8),
            }
            for cam in cals:
                arrays[f"{cam}/rgb"] = np.full((h, w, 3), 80 + frame * 10, dtype=np.uint8)
                arrays[f"{cam}/depth"] = np.full((h, w), 1.2 + frame * 0.02, dtype=np.float32)
                arrays[f"{cam}/depth_valid"] = np.ones((h, w), dtype=bool)
                arrays[f"{cam}/seg_class"] = np.full((h, w), 4, dtype=np.int32)
            writer.write(frame, arrays, {}, {"calibration": cals})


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


def test_point_layout_learned_empty_feature_and_full_decode():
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
    fills, dense_grids, serialized_calls, projections = [], [], [], []
    fill_hook = model.fill.register_forward_pre_hook(lambda _module, args: fills.append(args[0]))
    fuse_hook = model.fuse[0].register_forward_pre_hook(lambda _module, args: dense_grids.append(args[0]))
    point_hook = model.point_blocks[0].register_forward_pre_hook(
        lambda _module, args: serialized_calls.append(args[1]))
    with model.latent.register_forward_hook(lambda _module, _args, result: projections.append(result)):
        latent = model.encode_normalized([xyz, other, xyz[:0]], [rgb, rgb, rgb[:0]], bounds.expand(3, -1, -1))
    fill_hook.remove()
    fuse_hook.remove()
    point_hook.remove()
    ser = serialized_calls[0]
    assert ser.num_patches == 2
    assert ser.valid_mask.sum(-1).tolist() == [2, 2]
    expected_positions = 8 * (torch.cat((xyz, other)) + 1) * torch.tensor([1., 2., 4.])
    torch.testing.assert_close(ser.orders[0].positions.reshape(-1, 3)[ser.orders[0].scatter], expected_positions)
    assert latent.shape == (3, 96, 2, 2, 2) and latent.dtype == torch.float32
    assert not torch.allclose(latent[0], latent[1])
    assert len(fills) == len(dense_grids) == 1
    embedding, positions = fills[0].split((128, 24), dim=-1)
    assert positions.shape == (8, 24)
    torch.testing.assert_close(embedding, model.empty_feature.expand_as(embedding))
    empty_cells = dense_grids[0].flatten(2)[:, :, 1:]
    torch.testing.assert_close(empty_cells, empty_cells[2:3].expand_as(empty_cells), rtol=0, atol=0)
    raw = projections[0]
    torch.testing.assert_close(latent, raw / (raw.square().mean(dim=1, keepdim=True) + 1e-5).sqrt())
    selected = torch.zeros(3, *model.sizes[0], dtype=torch.bool)
    selected[0, 0, 0, 0] = True
    selected[2, :2, 0, 0] = True
    decoded = model.decode(torch.zeros_like(latent), bounds.expand(3, -1, -1), gt_occupancy=selected)
    with pytest.raises(ValueError, match=r"\[B,96,2,2,2\]"):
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
    assert [len(gs.opacity) for gs in decoded.gaussians] == [1, 0, 2]
    gs = decoded.gaussians[2]
    assert gs.color.shape == (2, 2, 4, 3)
    assert gs.semantic.shape == (2, 2, 4)
    torch.testing.assert_close(gs.semantic.sum(dim=-1), torch.ones_like(gs.opacity))
    assert (gs.scale > 0).all()
    assert gs.rotation.shape == (2, 2, 6)
    b1, b2 = gs.rotation.split(3, dim=-1)
    torch.testing.assert_close(b1.norm(dim=-1), torch.ones_like(gs.opacity))
    torch.testing.assert_close(b2.norm(dim=-1), torch.ones_like(gs.opacity))
    torch.testing.assert_close((b1 * b2).sum(dim=-1), torch.zeros_like(gs.opacity))
    axes = rotation_matrix(gs.rotation)
    torch.testing.assert_close(axes.mT @ axes, torch.eye(3).expand_as(axes), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(torch.linalg.det(axes), torch.ones_like(gs.opacity), atol=1e-6, rtol=1e-5)


def test_empty_voxel_outside_fusion_receptive_field_stays_constant():
    torch.manual_seed(33)
    model = PointCloudAutoencoder({**settings(), "grid_size": [40, 8, 8]})
    xyz = torch.tensor([[.02, .1, .2]])
    first = torch.full((1, 3), 40, dtype=torch.uint8)
    second = torch.full_like(first, 210)
    bounds = torch.tensor([[0., 0., 0.], [1., 1., 1.]])
    with torch.no_grad():
        latent = model.encode([xyz, xyz, xyz[:0]], [first, second, first[:0]], [bounds] * 3)
    assert latent.isfinite().all()
    assert not torch.allclose(latent[0, :, 1], latent[1, :, 1])
    torch.testing.assert_close(latent[:, :, 4], latent[2:3, :, 4].expand_as(latent[:, :, 4]))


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
              model.fill[0].weight, model.fuse[0].norm.weight, model.empty_feature)
    actual_grads = torch.autograd.grad((actual * weight).sum(), params)
    expected_grads = torch.autograd.grad((expected * weight).sum(), params)
    torch.testing.assert_close(actual_grads[0], expected_grads[0], rtol=1e-4, atol=6e-5)
    torch.testing.assert_close(actual_grads[1:], expected_grads[1:], rtol=1e-4, atol=3e-5)
    assert torch.count_nonzero(actual_grads[-1]) > 0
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
                     double_model.fuse[0].norm.weight, double_model.empty_feature)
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
    expected = transferred / (transferred.square() / model.latent.out_channels + 1e-5).sqrt()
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
    target = RenderTargets(torch.tensor([[-.96, -.96, -.96]]), torch.zeros(1, 3, dtype=torch.uint8),
                           [(16, 16, 16), (8, 8, 8), (4, 4, 4), (2, 2, 2)], UNIT_BOUNDS)
    first = torch.ones(1, 64, 2, 2, 2)
    second = first + torch.where(target.occupied[0], 2., 4.)
    result = consistency_loss(first, second, [target])
    torch.testing.assert_close(result, torch.tensor(5.))
    torch.testing.assert_close(consistency_loss(first, first, [target]), torch.zeros(()))


@torch.no_grad()
def test_gaussian_axes_sh_and_semantic_are_in_world_meters():
    config = load_config()
    workspace = config["world3d"]["workspace"]
    bounds = torch.tensor([workspace["lower"], workspace["upper"]])
    model = PointCloudAutoencoder({**config["world3d_encoder_decoder"], "gaussians_per_voxel": 2})
    channels = gaussian_channels(model.sh_degree, model.semantic_classes)
    assert channels == 13 + 3 * (model.sh_degree + 1) ** 2 + model.semantic_classes
    model.splat_head.weight.zero_()
    geometry = model.splat_head.bias.view(2, channels)
    geometry.zero_()
    theta = np.pi / 4
    geometry[:, 6:12] = torch.tensor([
        [1., 0., 0., 0., 1., 0.],
        [np.cos(theta), 0., -np.sin(theta), 0., 1., 0.],
    ])
    geometry[:, 3:6] = torch.tensor([0.0, 0.0, -2.0])
    geometry[:, 12] = math.log(.04 / .96)

    other = 2 * bounds + torch.tensor([.25, .125, -.25])
    latent = torch.zeros(2, model.decoder_input.in_channels, *model.sizes[-1])
    selected = torch.zeros(2, *model.sizes[0], dtype=torch.bool)
    selected[:, 0, 0, 0] = True
    fields = model.decode(latent, torch.stack((bounds, other)), gt_occupancy=selected).gaussians
    centers, scale, rotation, opacity, color, semantic = (
        torch.stack([getattr(gs, name)[0] for gs in fields])
        for name in ("center", "scale", "rotation", "opacity", "color", "semantic")
    )
    anchor = 0.5 / torch.tensor(model.sizes[0])
    expected_centers = torch.stack([box[0] + (box[1] - box[0]) * anchor for box in (bounds, other)])
    torch.testing.assert_close(centers, expected_centers[:, None].expand_as(centers))
    edge = 0.54 / 48
    expected_scale = edge * torch.tensor([.4, .4, .05 + .70 / (1 + np.exp(2.))], dtype=scale.dtype)
    torch.testing.assert_close(scale[0], expected_scale.expand_as(scale[0]))
    torch.testing.assert_close(scale[1], 2 * scale[0])
    torch.testing.assert_close(opacity, torch.full_like(opacity, 0.52))
    assert color.shape == (2, 2, 4, 3) and semantic.shape == (2, 2, 4)
    torch.testing.assert_close(semantic, torch.full_like(semantic, 0.25))
    axes = rotation_matrix(rotation[0])
    basis = axes * scale[0, :, None, :]
    covariance = basis @ basis.mT
    torch.testing.assert_close(covariance @ axes, axes * scale[0, :, None, :].square(), atol=1e-11, rtol=1e-5)


def test_splat_slots_initialize_in_octants_and_opacity_penalty_survives_saturation():
    cfg = {**settings(), "gaussians_per_voxel": 8}
    model = PointCloudAutoencoder(cfg)
    latent = torch.zeros(1, cfg["latent_channels"], 1, 1, 1)
    selected = torch.zeros(1, *model.sizes[0], dtype=torch.bool)
    selected[0, 3, 3, 3] = True
    output = model.decode(latent, UNIT_BOUNDS[None], gt_occupancy=selected).gaussians[0]
    torch.testing.assert_close(output.opacity, torch.full_like(output.opacity, cfg["opacity_init"]))
    anchor = UNIT_BOUNDS[0] + (UNIT_BOUNDS[1] - UNIT_BOUNDS[0]) * (3.5 / 8)
    assert len((output.center[0] - anchor).sign().unique(dim=0)) == 8
    with torch.no_grad():
        model.splat_head.bias.view(8, model.gaussian_channels)[:2, 12] = torch.tensor([-100., 100.])
    output = model.decode(latent, UNIT_BOUNDS[None], gt_occupancy=selected).gaussians[0]
    torch.testing.assert_close(output.opacity, 0.5 + 0.5 * output.opacity_logits.sigmoid())
    penalty = losses._opacity_bound_loss(output.opacity_logits, cfg["opacity_bounds"])
    gradient = torch.autograd.grad(penalty, model.splat_head.bias)[0].view(8, model.gaussian_channels)
    assert gradient[0, 12] < 0 < gradient[1, 12]
    assert not gradient[2:, 12].any()


def test_sparse_selection_passes_every_slot_to_projection(monkeypatch):
    from src.model.world3d.encoder_decoder import renderer

    cfg = {**settings(), "gaussians_per_voxel": 8}
    model = PointCloudAutoencoder(cfg).eval()
    selected = torch.zeros(2, *model.sizes[0], dtype=torch.bool)
    selected[:, 1, 2, 3] = True
    latent = torch.zeros(2, cfg["latent_channels"], 1, 1, 1)
    with torch.no_grad():
        model.occupancy[-1].weight.zero_()
        model.occupancy[-1].bias.fill_(-1)
    output = model.decode(latent, UNIT_BOUNDS.expand(2, -1, -1), gt_occupancy=selected,
                          use_predicted=torch.tensor([False, True]))
    assert [gs.opacity.numel() for gs in output.gaussians] == [8, 0]
    seen = []

    def project(means, rotations, scales, opacities, active, sh, semantic, views, ks, width, height, *args,
                stretch=None):
        assert active is None
        seen.append(len(means))
        return renderer._empty_views((len(views), height, width), semantic.shape[-1], means)

    monkeypatch.setattr(renderer, "_rasterize_torch", project)
    views = _synthetic_views()
    for item in range(2):
        result = model.render(output, views["viewmat"], views["K"], 16, 16, item=item)
        assert not result.depth.any()
    assert seen == [8]


def test_camera_matrices_match_depth_cloud_unprojection():
    from scipy.spatial.transform import Rotation

    rot = Rotation.from_euler("xyz", [25.0, -15.0, 40.0], degrees=True).as_matrix()
    cal = {
        "K": [[320.0, 0.0, 159.5], [0.0, 280.0, 119.5], [0.0, 0.0, 1.0]],
        "camera_to_world_R": rot.tolist(),
        "camera_to_world_t": [0.4, -0.6, 1.1],
        "width": 320,
        "height": 240,
        "near": 0.01,
        "far": 4.0,
    }
    depth = np.full((240, 320), 1.35, dtype=np.float32)
    valid = np.zeros((240, 320), dtype=bool)
    valid[53, 197] = True
    valid[180, 42] = True
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    dc = DepthCloud([[-5, -5, -5], [5, 5, 5]], 0.001, 100, ["cam"])
    pts, _ = dc.sample({"cam/depth": depth, "cam/depth_valid": valid, "cam/rgb": rgb}, {"cam": cal})
    assert len(pts) == 2

    viewmat, k_cv, w, h = camera_matrices(cal)
    assert (w, h) == (320, 240)
    cam_pts = (viewmat[:3, :3] @ pts.T + viewmat[:3, 3:4]).T
    assert (cam_pts[:, 2] > 0).all()
    np.testing.assert_allclose(cam_pts[:, 2], 1.35, atol=1e-5)
    uv = (k_cv @ cam_pts.T).T
    uv = uv[:, :2] / uv[:, 2:3]
    # 像素中心 convention 为 (col + 0.5, row + 0.5)
    expected_uv = np.array([[197.5, 53.5], [42.5, 180.5]], dtype=np.float32)
    np.testing.assert_allclose(uv, expected_uv, atol=1e-4)

    # 验证缩放后内参对应像素中心比例一致。
    vm2, k2, w2, h2 = camera_matrices(cal, render_size=(160, 120))
    assert (w2, h2) == (160, 120)
    np.testing.assert_allclose(vm2, viewmat)
    uv2 = (k2 @ cam_pts.T).T
    uv2 = uv2[:, :2] / uv2[:, 2:3]
    np.testing.assert_allclose(uv2, expected_uv * 0.5, atol=1e-4)


def test_matrix_to_quaternion_roundtrip_and_gradients():
    from scipy.spatial.transform import Rotation

    torch.manual_seed(5)
    rand_r = torch.tensor(Rotation.random(12, random_state=5).as_matrix(), dtype=torch.float32)
    edge_r = torch.stack((
        torch.eye(3),
        torch.diag(torch.tensor([1.0, -1.0, -1.0])),
        torch.diag(torch.tensor([-1.0, 1.0, -1.0])),
        torch.diag(torch.tensor([-1.0, -1.0, 1.0])),
    ))
    rotmats = torch.cat((rand_r, edge_r)).requires_grad_()
    quats = matrix_to_quaternion(rotmats)
    torch.testing.assert_close(quats.norm(dim=-1), torch.ones(len(rotmats)), atol=1e-6, rtol=1e-5)
    w, x, y, z = quats.unbind(-1)
    reconstructed = torch.stack((
        torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)), dim=-1),
        torch.stack((2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)), dim=-1),
        torch.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), dim=-1),
    ), dim=-2)
    torch.testing.assert_close(reconstructed, rotmats, atol=1e-5, rtol=1e-5)
    (reconstructed * torch.arange(1., 10.).view(3, 3)).sum().backward()
    assert rotmats.grad.isfinite().all()


def test_sh_evaluation_degrees_0_to_3_and_view_dependence():
    torch.manual_seed(9)
    means = torch.tensor([[0.0, 0.0, 0.0], [0.2, -0.1, 0.1]])
    cams = torch.tensor([[0.0, 0.0, 1.5], [1.5, 0.0, 0.0]])
    for degree in range(4):
        sh = torch.randn(2, (degree + 1) ** 2, 3, requires_grad=True)
        colors = eval_sh_colors(sh, means, cams, degree)
        assert colors.shape == (2, 2, 3)
        assert (colors > 0).all() and (colors < 1).all()
        if degree == 0:
            torch.testing.assert_close(colors[0], colors[1])
        else:
            assert not torch.allclose(colors[0], colors[1])
        colors.sum().backward()
        assert sh.grad.isfinite().all() and sh.grad.abs().sum() > 0


def test_torch_3dgs_renderer_rgb_depth_semantic_and_zero_culling():
    views = _synthetic_views(UNIT_BOUNDS, size=(16, 16), num_cams=2)
    viewmats, ks = views["viewmat"], views["K"]
    # 两颗先后遮挡的高斯 + 一颗精确零不透明度高斯
    center = torch.tensor([
        [0.0, 0.0, 0.2],
        [0.0, 0.0, -0.2],
        [0.0, 0.0, 0.5],
    ], requires_grad=True)
    scale = torch.tensor([[0.18, 0.10, 0.06]] * 3, requires_grad=True)
    rotation = torch.tensor([[0.9, 0.3, 0.1, -0.3, 0.9, 0.2]] * 3, requires_grad=True)
    opacity = torch.tensor([0.9, 0.9, 0.0], requires_grad=True)
    sh = torch.zeros(3, 4, 3)
    sh[0, 0] = 3.0
    sh[1, 0] = -3.0
    sh[2, 0] = 0.0
    sh = sh.detach().requires_grad_()
    sem = torch.tensor([
        [0.97, 0.01, 0.01, 0.01],
        [0.01, 0.97, 0.01, 0.01],
        [0.01, 0.01, 0.01, 0.97],
    ], requires_grad=True)

    out = render_gaussians(center, scale, rotation, opacity, sh, sem, viewmats, ks, 16, 16,
                           sh_degree=1, backend="torch")
    assert out.rgb.shape == (2, 16, 16, 3)
    assert out.depth.shape == (2, 16, 16)
    assert out.semantic.shape == (2, 16, 16, 4)
    assert out.alpha.shape == (2, 16, 16)
    # 概率单纯形：(1 - alpha) + sum(sem) == 1
    simplex = (1.0 - out.alpha) + out.semantic.sum(dim=-1)
    torch.testing.assert_close(simplex, torch.ones_like(simplex), atol=1e-5, rtol=1e-5)
    # 顶视相机位于 z=2.2，前排 z=0.2（深度 ~2.0）应遮挡后排 z=-0.2
    assert out.depth[0, 8, 8].item() < 2.15
    assert out.semantic[0, 8, 8, 0] > out.semantic[0, 8, 8, 1]

    loss = out.rgb.sum() + out.depth.sum() + out.semantic.sum()
    grads = torch.autograd.grad(loss, (center, scale, rotation, opacity, sh, sem))
    for g in grads:
        assert g.isfinite().all()
        assert g[:2].abs().sum() > 0
        # 精确 0 不透明度 Gaussian 已被统一剔除，梯度为 0
        assert g[2].abs().sum() == 0

    # 全零不透明度安全返回可微零输出
    zero_out = render_gaussians(center, scale, rotation, torch.zeros_like(opacity), sh, sem,
                                viewmats, ks, 16, 16, sh_degree=1, backend="torch")
    assert (zero_out.alpha == 0).all() and (zero_out.depth == 0).all()


@pytest.mark.parametrize("degree", range(4))
def test_packed_sh_matches_dense_values_and_gradients(monkeypatch, degree):
    generator = torch.Generator().manual_seed(29)
    centers = torch.tensor([[0., 0., 1.], [0., 0., 1.], [5., 0., 1.], [0.53, 0., 1.], [0., 0., -1.]])
    fields = tuple(value.requires_grad_() for value in (
        centers, torch.tensor([.04, .06, .08]).repeat(5, 1), torch.randn(5, 6, generator=generator),
        torch.tensor([.7, 0., .8, .6, .7]), torch.randn(5, (degree + 1) ** 2, 3, generator=generator),
        torch.rand(5, 4, generator=generator),
    ))
    viewmats = torch.eye(4).repeat(2, 1, 1)
    viewmats[1, 0, 3] = -5.0
    ks = torch.tensor([[16., 0., 8.], [0., 16., 8.], [0., 0., 1.]]).repeat(2, 1, 1)
    visible_colors = renderer._visible_colors
    seen = []

    def record(sh, means, views, cameras, gaussians, sh_degree, sources):
        seen.extend(zip(cameras.tolist(), sources.tolist(), strict=True))
        return visible_colors(sh, means, views, cameras, gaussians, sh_degree, sources)

    def render_and_grad(views):
        out = render_gaussians(*fields, views, ks, 16, 16, sh_degree=degree, backend="torch")
        values = (out.rgb, out.depth, out.semantic, out.alpha)
        return values, torch.autograd.grad(sum(value.sum() for value in values), fields)

    monkeypatch.setattr(renderer, "_visible_colors", record)
    packed, packed_grads = render_and_grad(viewmats)
    assert sorted(seen) == [(0, 0), (0, 3), (1, 2)]
    assert packed[3][0, :, -1].max() > 0.0

    def dense(sh, means, views, cameras, gaussians, sh_degree, sources):
        positions = -(views[:, :3, :3].mT @ views[:, :3, 3:4]).squeeze(-1)
        return eval_sh_colors(sh[fields[3] > 0], means, positions, sh_degree)[cameras, gaussians]

    monkeypatch.setattr(renderer, "_visible_colors", dense)
    expected, expected_grads = render_and_grad(viewmats)
    torch.testing.assert_close(packed, expected)
    torch.testing.assert_close(packed_grads, expected_grads, atol=1e-5, rtol=1e-5)
    viewmats[:, 2, 3] = -100.0
    empty, empty_grads = render_and_grad(viewmats)
    assert all(torch.count_nonzero(value).item() == 0 for value in (*empty, *empty_grads))


def test_gsplat_matches_torch_reference():
    if not torch.cuda.is_available():
        pytest.skip("无 CUDA 设备，跳过 gsplat 对齐测试")
    try:
        from gsplat import rasterization
    except ImportError:
        pytest.skip("未安装 gsplat，跳过 gsplat 对齐测试")

    torch.manual_seed(11)
    device = torch.device("cuda")
    views = _synthetic_views(UNIT_BOUNDS, size=(32, 32), num_cams=2)
    viewmats, ks = views["viewmat"].to(device), views["K"].to(device)
    n = 16
    center = (torch.rand(n, 3, device=device) * 0.8 - 0.4).requires_grad_()
    scale = torch.full((n, 3), 0.12, device=device, requires_grad=True)
    rotation = orthonormalize_6d(torch.randn(n, 6, device=device)).detach().requires_grad_()
    opacity = (0.2 + 0.6 * torch.rand(n, device=device)).requires_grad_()
    sh = torch.randn(n, 4, 3, device=device, requires_grad=True)
    sem = F.softmax(torch.randn(n, 4, device=device), dim=-1).detach().requires_grad_()

    out_ref = render_gaussians(center, scale, rotation, opacity, sh, sem, viewmats, ks, 32, 32,
                               sh_degree=1, backend="torch")
    out_gs = render_gaussians(center, scale, rotation, opacity, sh, sem, viewmats, ks, 32, 32,
                              sh_degree=1, backend="gsplat")
    torch.testing.assert_close(out_gs.alpha, out_ref.alpha, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out_gs.rgb, out_ref.rgb, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(out_gs.semantic, out_ref.semantic, atol=2e-3, rtol=2e-3)
    fg = out_ref.alpha > 0.05
    torch.testing.assert_close(out_gs.depth[fg], out_ref.depth[fg], atol=5e-3, rtol=5e-3)

    fields = (center, scale, rotation, opacity, sh, sem)
    positions = -(viewmats[:, :3, :3].mT @ viewmats[:, :3, 3:4]).squeeze(-1)
    features = torch.cat((eval_sh_colors(sh, center, positions, 1), sem[None].expand(len(viewmats), -1, -1)), -1)
    pixels, alphas, _ = rasterization(center, matrix_to_quaternion(rotation_matrix(rotation)), scale, opacity,
                                      features, viewmats, ks, 32, 32, near_plane=.01, far_plane=3.0,
                                      eps2d=.3, packed=True, sh_degree=None, render_mode="RGB+ED")
    expected = (pixels[..., :3], pixels[..., -1], pixels[..., 3:-1], alphas[..., 0])
    actual = (out_gs.rgb, out_gs.depth, out_gs.semantic, out_gs.alpha)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    actual_grads = torch.autograd.grad(sum(x.mean() for x in actual), fields)
    expected_grads = torch.autograd.grad(sum(x.mean() for x in expected), fields)
    torch.testing.assert_close(actual_grads, expected_grads, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("modern_api", [False, True])
def test_gsplat_uses_packed_projection_once(monkeypatch, modern_api):
    means = torch.tensor([[0., 0., 1.], [1., 0., 2.]], requires_grad=True)
    opacity = torch.tensor([0., .5], requires_grad=True)
    sh = torch.tensor([[[1., 2., 3.]], [[4., 5., 6.]]], requires_grad=True)
    semantic = torch.tensor([[.4, .3, .2, .1], [.1, .2, .3, .4]], requires_grad=True)
    views = torch.eye(4)[None]
    calls = []

    def project(*args, **kwargs):
        calls.append("projection")
        centers = args[0]
        torch.testing.assert_close(centers, means[1:])
        return (torch.tensor([0], dtype=torch.int32), torch.tensor([0], dtype=torch.int32),
                torch.ones((1, 2) if modern_api else (1,), dtype=torch.int32), centers[:, :2],
                centers[:, 2], torch.ones(1, 3), None)

    def project_modern(*args, opacities, **kwargs):
        torch.testing.assert_close(opacities, opacity[1:])
        return (torch.tensor([0], dtype=torch.int32), *project(*args, **kwargs))

    def intersect(*args, n_cameras, camera_ids, **kwargs):
        assert n_cameras == len(camera_ids) == 1
        calls.append("intersections")
        return None, torch.tensor([0]), torch.tensor([0])

    def intersect_modern(*args, n_images, image_ids, **kwargs):
        return intersect(*args, n_cameras=n_images, camera_ids=image_ids, **kwargs)

    def rasterize(means2d, conics, features, opacities, *args, packed):
        assert packed and features.shape == (1, 8)
        calls.append("rasterize")
        return (features * opacities[:, None]).reshape(1, 1, 1, 8), opacities.reshape(1, 1, 1, 1)

    monkeypatch.setitem(sys.modules, "gsplat", SimpleNamespace(
        fully_fused_projection=project_modern if modern_api else project,
        isect_tiles=intersect_modern if modern_api else intersect,
        isect_offset_encode=lambda *args: torch.zeros(1, 1, 1, dtype=torch.int32),
        rasterize_to_pixels=rasterize,
    ))
    outputs = render_gaussians(means, torch.full((2, 3), .1), torch.zeros(2, 6), opacity, sh, semantic,
                               views, torch.eye(3)[None], 1, 1, sh_degree=0, backend="gsplat")
    assert calls == ["projection", "intersections", "rasterize"]
    rgb = eval_sh_colors(sh[1:], means[1:], views[:, :3, 3], 0).reshape(1, 1, 1, 3)
    torch.testing.assert_close(outputs.rgb, rgb * .5)
    torch.testing.assert_close(outputs.semantic, semantic[1:].reshape(1, 1, 1, 4) * .5)
    torch.testing.assert_close(outputs.depth, means[1:, 2].reshape(1, 1, 1))
    torch.testing.assert_close(outputs.alpha, opacity[1:].reshape(1, 1, 1))


def test_multiview_3dgs_synthetic_convergence():
    torch.manual_seed(21)
    cfg = {
        **settings(),
        "grid_size": [8, 8, 8],
        "gaussians_per_voxel": 2,
        "render_size": [16, 16],
        "ssim_weight": 0.0,
        "random_background": False,
        "loss_weights": {"rgb": 1.0, "depth": 0.5, "coverage": 0.05, "seg": 0.5, "occupancy": 0.2, "opacity_bounds": 0.001, "consistency": 0.1},
    }
    bounds = torch.tensor([[-0.5, -0.5, -0.2], [0.5, 0.5, 0.4]])
    # 构造一个小方块前景点云并用固定参考高斯生成对齐的真值多视角图像
    xs, ys = torch.meshgrid(torch.linspace(-0.2, 0.2, 4), torch.linspace(-0.2, 0.2, 4), indexing="ij")
    xyz = torch.stack((xs.flatten(), ys.flatten(), torch.full((16,), 0.1)), dim=-1)
    rgb_pc = torch.full((16, 3), 200, dtype=torch.uint8)
    views_cal = _synthetic_views(bounds, size=(16, 16), num_cams=2)
    with torch.no_grad():
        gt_sh = torch.zeros(16, 4, 3)
        gt_sh[:, 0] = 2.0
        gt_sem = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(16, 4)
        gt_rendered = render_gaussians(
            xyz, torch.full((16, 3), 0.07), torch.tensor([[1., 0., 0., 0., 1., 0.]]).expand(16, 6),
            torch.full((16,), 0.95), gt_sh, gt_sem,
            views_cal["viewmat"], views_cal["K"], 16, 16, sh_degree=1, backend="torch",
        )
        gt_views = {
            **views_cal,
            "rgb": gt_rendered.rgb.detach(),
            "depth": gt_rendered.depth.detach(),
            "depth_valid": gt_rendered.alpha.detach() > 0.05,
            "seg": torch.where(gt_rendered.alpha.detach() > 0.05, 4, 0),
        }

    # 直接优化解码场张量以验证损失能把背景空体素压到精确 0.0 并提升渲染指标
    center = torch.stack(
        torch.meshgrid(
            torch.linspace(-0.4375, 0.4375, 8),
            torch.linspace(-0.4375, 0.4375, 8),
            torch.linspace(-0.1625, 0.3625, 8),
            indexing="ij",
        ),
        dim=-1,
    )[None, ..., None, :].expand(1, 8, 8, 8, 2, 3).clone()
    raw_opacity = torch.full((1, 8, 8, 8, 2), -1.0, requires_grad=True)
    raw_sh = torch.zeros((1, 8, 8, 8, 2, 4, 3), requires_grad=True)
    raw_sem = torch.zeros((1, 8, 8, 8, 2, 4), requires_grad=True)
    scale = torch.full((1, 8, 8, 8, 2, 3), 0.07)
    rotation = torch.tensor([1., 0., 0., 0., 1., 0.]).view(1, 1, 1, 1, 1, 6).expand(1, 8, 8, 8, 2, 6).clone()
    occ = tuple(torch.zeros((1, *s), requires_grad=True) for s in [(1, 1, 1), (2, 2, 2), (4, 4, 4), (8, 8, 8)])
    target = RenderTargets(xyz, rgb_pc, [(8, 8, 8), (4, 4, 4), (2, 2, 2), (1, 1, 1)], bounds, views=gt_views)
    opt = torch.optim.Adam([raw_opacity, raw_sh, raw_sem, *occ], lr=0.25)

    from src.model.world3d.encoder_decoder import DecoderOutput, GaussianGrid

    metrics_history = []
    for _ in range(18):
        opt.zero_grad()
        opacity = (1.1 * raw_opacity.sigmoid() - 0.05).clamp(0.0, 1.0)
        fields = (center, scale, rotation, opacity, raw_sh, F.softmax(raw_sem, dim=-1))
        decoded = DecoderOutput(occ, (GaussianGrid(*(value[0].flatten(0, 2) for value in fields)),))
        terms, metrics = reconstruction_terms(decoded, [target], cfg, training=False, backend="torch")
        loss = sum(cfg["loss_weights"][k] * terms[k] for k in terms)
        loss.backward()
        opt.step()
        metrics_history.append({k: v.item() for k, v in metrics.items()})

    assert metrics_history[-1]["rgb_psnr"] > metrics_history[0]["rgb_psnr"]
    assert metrics_history[-1]["seg_acc"] >= metrics_history[0]["seg_acc"]
    assert metrics_history[-1]["generated_gaussians"] == 8 * 8 * 8 * 2


def test_view_archive_loading_semantic_remapping_and_resizing(tmp_path):
    entities = {
        "task_table": {"id": 1, "class_id": 1, "class_name": "table", "role": "table"},
        "left/base_link": {"id": 2, "class_id": 2, "class_name": "left/base_link", "role": "robot"},
        "right/base_link": {"id": 3, "class_id": 3, "class_name": "right/base_link", "role": "robot"},
        "cloth_0": {"id": 4, "class_id": 4, "class_name": "cloth_0", "role": "object"},
        "cloth_18": {"id": 5, "class_id": 5, "class_name": "cloth_18", "role": "object"},
    }
    lookup = semantic_class_lookup(entities)
    assert lookup.tolist() == [0, 1, 2, 3, 4, 4]
    assert FOREGROUND_SEMANTIC_NAMES == ("table", "left_arm", "right_arm", "object")

    archive = load_config()["storage"]["numeric_export"]
    bounds = [[-0.3, -0.3, -0.05], [0.3, 0.3, 0.25]]
    ep_path = tmp_path / "ep0.h5"
    _write_multiview_archive(ep_path, archive, bounds, frames=2, size=(32, 16))

    eps = view_episodes(tmp_path)
    assert len(eps) == 1 and eps[0]["frames"] == [0, 1]
    assert eps[0]["frame_cameras"][0] == ["front_left", "overhead"]

    with ViewCloudFrames(eps, render_size=(16, 8)) as ds:
        xyz, rgb, box, views = ds[1]
        assert xyz.shape == (3, 3) and rgb.shape == (3, 3) and box.shape == (2, 3)
        assert views["rgb"].shape == (2, 8, 16, 3) and views["rgb"].dtype == np.uint8
        assert views["depth"].shape == (2, 8, 16) and views["depth"].dtype == np.float32
        assert views["depth_valid"].shape == (2, 8, 16) and views["depth_valid"].dtype == bool
        assert views["seg"].shape == (2, 8, 16) and (views["seg"] == 4).all()
        assert views["viewmat"].shape == (2, 4, 4) and views["K"].shape == (2, 3, 3)


def test_camera_subset_is_read_before_decode_and_packed_for_transfer(tmp_path, monkeypatch):
    cfg = {**settings(), "batch_size": 3, "num_workers": 0, "render_size": None}
    archive = load_config()["storage"]["numeric_export"]
    _write_multiview_archive(tmp_path / "a.h5", archive, UNIT_BOUNDS.tolist(), frames=2, extra_cameras=3)
    _write_multiview_archive(tmp_path / "b.h5", archive, UNIT_BOUNDS.tolist(), frames=1, size=(32, 16))
    episodes = view_episodes(tmp_path)
    episodes[0]["frame_cameras"][1] = ["front_left"]
    reads = []
    read_array = ArrayArchiveReader.array

    def read(reader, frame, name, **kwargs):
        reads.append(name)
        return read_array(reader, frame, name, **kwargs)

    seed = 13
    with ViewCloudFrames(episodes, render_size=(16, 8)) as resized:
        _, _, _, full = resized[0]
        monkeypatch.setattr(ArrayArchiveReader, "array", read)
        xyz, rgb, _, views = resized[0, seed, 2]
        selection = np.random.default_rng([seed, 0]).choice(5, size=2, replace=False)
        names = [episodes[0]["frame_cameras"][0][i] for i in selection]
        assert reads == ["point_cloud/xyz", "point_cloud/color"] + [
            f"{name}/{field}" for name in names for field in ("rgb", "depth", "depth_valid", "seg_class")
        ]
        for field, values in full.items():
            np.testing.assert_array_equal(views[field], values[selection])
        assert len(xyz) == len(rgb) == 3
        capped = resized[0, seed, 5][3]
        np.testing.assert_array_equal(capped["viewmat"], full["viewmat"])

    device = torch.device("cpu")
    with ViewCloudFrames(episodes, render_size=cfg["render_size"]) as ds:
        indexed = [(0, seed, 2), (2, seed, 2), (1, seed, 2)]
        batch = next(iter(cloud_loader(ds, cfg, device, indexed)))
        assert [(items, sizes) for items, sizes, _ in batch[4]] == [(((0, 0), (2, 0)), [2, 1]), (((1, 0),), [2])]
        transferred = []
        to = torch.Tensor.to

        def track_move(tensor, *args, **kwargs):
            if "non_blocking" in kwargs:
                transferred.append(tensor)
            return to(tensor, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "to", track_move)
        sizes = PointCloudAutoencoder(cfg).sizes
        targets = _batch(batch, device, sizes)
        assert len(transferred) == 3 + 2 * 6
        for target, index in zip(targets, indexed, strict=True):
            for field, values in target.views.items():
                expected = torch.from_numpy(ds[index][3][field])
                torch.testing.assert_close(values, expected.float() / 255 if field == "rgb" else expected)

        order = CloudOrder(ds.ends, cfg, cameras_per_step=2)
        order.reset(seed, 0)
        ordered = list(order)
        order.reset(seed, 1)
        assert list(order) == ordered[1:]
        order.reset(seed + 1, 0)
        assert all(epoch_seed == seed + 1 for _, epoch_seed, _ in order)
        expected = [torch.from_numpy(ds[index][3]["viewmat"]) for index in order]
        loader = cloud_loader(ds, {**cfg, "num_workers": 2}, device, order)
        spawned = _batch(next(iter(loader)), device, sizes)
        del loader
        torch.testing.assert_close([target.views["viewmat"] for target in spawned], expected)


@pytest.mark.parametrize("error_m", [0.01, -0.05])
def test_log_depth_smooth_l1_geometry_gradient(monkeypatch, error_m):
    cfg = settings()
    model = PointCloudAutoencoder(cfg)
    target_m = 1.2
    predicted_m = target_m + error_m
    views = _synthetic_views(size=(1, 1), num_cams=1, fill_depth=target_m)
    target = RenderTargets(torch.empty(0, 3), torch.empty(0, 3, dtype=torch.uint8), model.sizes, UNIT_BOUNDS, views=views)
    with torch.no_grad():
        outputs = model.decode(torch.zeros(1, cfg["latent_channels"], 1, 1, 1), UNIT_BOUNDS[None])
    depth = torch.full((1, 1, 1), predicted_m, requires_grad=True)
    rendered = RenderedViews(views["rgb"], depth, torch.full((1, 1, 1, 4), 0.25), torch.ones_like(depth))
    monkeypatch.setattr(losses, "render_gaussians", lambda *args, **kwargs: rendered)

    terms, metrics = reconstruction_terms(outputs, [target], cfg)
    (gradient,) = torch.autograd.grad(terms["depth"], depth)
    log_error = math.log(predicted_m / target_m)
    beta = 0.01
    if abs(log_error) < beta:
        expected_loss = 0.5 * log_error**2 / beta
        expected_slope = log_error / beta
    else:
        expected_loss = abs(log_error) - 0.5 * beta
        expected_slope = math.copysign(1.0, log_error)
    assert terms["depth"].item() == pytest.approx(expected_loss, rel=3e-5)
    assert gradient.item() == pytest.approx(expected_slope / predicted_m, rel=3e-5)
    assert metrics["depth_mae_mm"].item() == pytest.approx(abs(error_m) * 1000, abs=1e-3)


def test_empty_cloud_with_views_supervision():
    cfg = settings()
    model = PointCloudAutoencoder(cfg)
    views = _synthetic_views(UNIT_BOUNDS, size=(16, 16), num_cams=2, fill_rgb=0.0, fill_depth=0.0, fill_seg=0)
    views["depth_valid"].zero_()
    target = RenderTargets(torch.empty(0, 3), torch.empty(0, 3, dtype=torch.uint8), model.sizes, UNIT_BOUNDS, views=views)
    outputs = model.decode(torch.zeros(1, cfg["latent_channels"], 1, 1, 1), UNIT_BOUNDS[None],
                           gt_occupancy=target.occupied[-1][None])
    terms, metrics = reconstruction_terms(outputs, [target], cfg, training=True)
    assert all(torch.isfinite(v) and v.dtype == torch.float32 for v in terms.values())
    assert terms["occupancy"] > 0 and terms["opacity_bounds"] == 0
    assert terms["coverage"] == 0 and metrics["generated_gaussians"] == 0
    assert terms["depth"] == 0.0 and metrics["depth_mae_mm"] == 0.0


def test_coverage_penalizes_missing_foreground_and_excess_background(monkeypatch):
    cfg = {**settings(), "ssim_weight": 0.0}
    model = PointCloudAutoencoder(cfg)
    views = _synthetic_views(UNIT_BOUNDS, size=(3, 1), num_cams=1, fill_depth=1.0)
    views["seg"] = torch.tensor([[[0, 4, 4]]])
    points = torch.zeros(1, 3)
    target = RenderTargets(points, torch.zeros(1, 3, dtype=torch.uint8), model.sizes, UNIT_BOUNDS, views=views)
    outputs = model.decode(torch.zeros(1, cfg["latent_channels"], 1, 1, 1), UNIT_BOUNDS[None],
                           gt_occupancy=target.occupied[-1][None])
    alpha = torch.tensor([[[0.4, 0.0, 0.8]]], requires_grad=True)
    depth = torch.tensor([[[1.0, 0.0, 1.1]]])
    monkeypatch.setattr(losses, "render_gaussians", lambda *a, **k: RenderedViews(
        torch.zeros(1, 1, 3, 3), depth, torch.zeros(1, 1, 3, 4), alpha))
    terms, metrics = reconstruction_terms(outputs, [target], cfg)
    torch.testing.assert_close(terms["coverage"], torch.tensor(0.5))
    (gradient,) = torch.autograd.grad(terms["coverage"], alpha)
    torch.testing.assert_close(gradient, torch.tensor([[[0.5, -0.25, -0.25]]]))
    report = _summarize_metrics([{name: value.item() for name, value in metrics.items()}], 1)
    assert report["depth_coverage_object"] == report["depth_coverage"] == 0.5
    assert report["depth_hit_mae_mm_object"] == pytest.approx(100.0, abs=1e-3)
    assert report["depth_coverage_left_arm"] is None
    with torch.no_grad():
        alpha.zero_()
    _, metrics = reconstruction_terms(outputs, [target], cfg)
    report = _summarize_metrics([{name: value.item() for name, value in metrics.items()}], 1)
    assert report["depth_coverage_object"] == 0.0 and report["depth_hit_mae_mm_object"] is None


def test_grid_schedule_shares_sampling_between_augmented_views():
    from src.training.world3d.encoder_decoder.engine import _predicted_grid_probability

    cfg = settings()
    assert [_predicted_grid_probability(cfg, step, 100) for step in (0, 10, 25, 40, 99)] == pytest.approx(
        [0, 0, 0.5, 1, 1])
    model = PointCloudAutoencoder(cfg)
    target = RenderTargets(torch.zeros(1, 3), torch.zeros(1, 3, dtype=torch.uint8),
                           model.sizes, UNIT_BOUNDS, _synthetic_views(num_cams=1))
    choices = []

    def forward(method, *args, **kwargs):
        if method == "decode":
            choices.append(kwargs)
        return getattr(model, method)(*args, **kwargs)

    _step(model, [target], cfg, sample_weight=1.0, forward=forward, predicted_grid_probability=0.5)
    assert choices[0]["use_predicted"] is choices[1]["use_predicted"]
    assert choices[0]["gt_occupancy"] is choices[1]["gt_occupancy"]
    choices.clear()
    _step(model, [target], cfg, forward=forward)
    assert choices == [{}]


def test_nonblack_background_seg_masking_consistency():
    cfg = settings()
    model = PointCloudAutoencoder(cfg)
    # 模拟非黑棚景/摄影棚背景像素（seg==0 且 valid==True），验证评估期不与 alpha==0 矛盾且不参与深度监督
    views = _synthetic_views(UNIT_BOUNDS, size=(16, 16), num_cams=2, fill_rgb=0.85, fill_depth=2.5, fill_seg=0)
    target = RenderTargets(torch.empty(0, 3), torch.empty(0, 3, dtype=torch.uint8), model.sizes, UNIT_BOUNDS, views=views)
    latent = torch.zeros(1, cfg["latent_channels"], 1, 1, 1)
    outputs = model.decode(latent, UNIT_BOUNDS[None], gt_occupancy=target.occupied[-1][None])
    terms, metrics = reconstruction_terms(outputs, [target], cfg, backend="torch")
    assert terms["rgb"].item() == pytest.approx(0.0, abs=1e-6)
    assert terms["depth"].item() == pytest.approx(0.0, abs=1e-6)
    assert metrics["seg_acc"].item() == pytest.approx(1.0, abs=1e-6)
    assert metrics["rgb_psnr"].item() >= 79.0
    summary = _summarize_metrics([{name: value.item() for name, value in metrics.items()}], 1)
    assert summary["rgb_psnr_foreground"] is None
    assert summary["seg_iou_background"] == 1.0
    assert summary["seg_iou_object"] is None


def test_rgb_and_seg_balance_classes_for_loss_and_gradients(monkeypatch):
    cfg = {**settings(), "ssim_weight": 0.0}
    model = PointCloudAutoencoder(cfg)
    views = _synthetic_views(size=(50, 1), num_cams=2)
    seg = views["seg"] = torch.tensor([0] * 60 + [1] * 35 + [2] * 2 + [3] * 2 + [4]).reshape(2, 1, 50)
    gt_rgb = views["rgb"] * (seg > 0)[..., None]
    errors = torch.tensor([0.05, 0.1, 0.2, 0.3, 0.4])
    rgb = (gt_rgb + errors[seg][..., None]).requires_grad_()
    logits = torch.zeros((*seg.shape, 5), requires_grad=True)
    probs = logits.softmax(dim=-1)
    rendered = RenderedViews(rgb, views["depth"], probs[..., 1:], 1.0 - probs[..., 0])
    monkeypatch.setattr(losses, "render_gaussians", lambda *args, **kwargs: rendered)
    target = RenderTargets(torch.empty(0, 3), torch.empty(0, 3, dtype=torch.uint8), model.sizes, UNIT_BOUNDS, views)
    with torch.no_grad():
        outputs = model.decode(torch.zeros(1, cfg["latent_channels"], 1, 1, 1), UNIT_BOUNDS[None])

    terms, _ = reconstruction_terms(outputs, [target], cfg)
    assert terms["rgb"].item() == pytest.approx(errors.mean().item())
    assert terms["seg"].item() == pytest.approx(math.log(5.0))
    rgb_grad, seg_grad = torch.autograd.grad(terms["rgb"] + terms["seg"], (rgb, logits))
    true_logit_grad = seg_grad.gather(-1, seg[..., None]).squeeze(-1)
    for class_id in range(5):
        assert rgb_grad[seg == class_id].sum().item() == pytest.approx(1 / 5)
        assert true_logit_grad[seg == class_id].sum().item() == pytest.approx(-0.8 / 5)

    # 高度为 1 时 SSIM 窗口退化为单像素，便于独立验证归约权重。
    terms, _ = reconstruction_terms(outputs, [target], {**cfg, "ssim_weight": 1.0})
    tgt = torch.tensor([0.0, 0.5, 0.5, 0.5, 0.5])
    pred = tgt + errors
    ssim = (2 * pred * tgt + 0.01**2) / (pred.square() + tgt.square() + 0.01**2)
    assert terms["rgb"].item() == pytest.approx((1.0 - ssim).mean().item())


def test_render_metrics_pool_foreground_error_and_class_unions(monkeypatch):
    cfg = settings()
    model = PointCloudAutoencoder(cfg)
    with torch.no_grad():
        outputs = model.decode(torch.zeros(1, cfg["latent_channels"], 1, 1, 1), UNIT_BOUNDS[None])

    def statistics(labels, predictions, object_error=0.0):
        views = _synthetic_views(size=(len(labels), 1), num_cams=1)
        seg = views["seg"] = torch.tensor(labels).reshape(1, 1, -1)
        rgb = views["rgb"] * (seg > 0)[..., None] + object_error * (seg == 4)[..., None]
        probs = F.one_hot(torch.tensor(predictions).reshape_as(seg), 5).float()
        rendered = RenderedViews(rgb, views["depth"], probs[..., 1:], 1.0 - probs[..., 0])
        monkeypatch.setattr(losses, "render_gaussians", lambda *args, **kwargs: rendered)
        target = RenderTargets(torch.empty(0, 3), torch.empty(0, 3, dtype=torch.uint8), model.sizes, UNIT_BOUNDS, views)
        _, metrics = reconstruction_terms(outputs, [target], cfg)
        return {name: value.item() for name, value in metrics.items()}

    first = statistics([0] * 60 + [1] * 35 + [2] * 2 + [3] * 2 + [4], [0] * 60 + [1] * 40, 0.2)
    first_metrics = _summarize_metrics([first], 1)
    assert first_metrics["seg_acc"] == pytest.approx(0.95)
    assert first_metrics["rgb_psnr"] == pytest.approx(-10.0 * math.log10(0.2**2 / 100))
    assert first_metrics["rgb_psnr_foreground"] == pytest.approx(-10.0 * math.log10(0.2**2 / 5))
    assert first_metrics["seg_iou_background"] == 1.0
    assert first_metrics["seg_iou_table"] == 35 / 40
    assert all(first_metrics[f"seg_iou_{name}"] == 0.0 for name in ("left_arm", "right_arm", "object"))

    second = statistics([4], [4], 0.4)
    third = statistics([0, 0], [0, 4])
    empty_foreground = _summarize_metrics([third], 1)
    assert empty_foreground["rgb_psnr_foreground"] is None
    assert empty_foreground["seg_iou_left_arm"] is None
    assert empty_foreground["seg_iou_object"] == 0.0

    # 验证不同像素数与 rank 帧数下，先汇总分子分母再计算指标。
    second_rank = {}
    for stats in (second, third):
        _accumulate(second_rank, stats, 1)
    from_ranks = _summarize_metrics([first, second_rank], 3)
    assert from_ranks == pytest.approx(_summarize_metrics([first, second, third], 3))
    assert from_ranks["rgb_psnr_foreground"] == pytest.approx(-10.0 * math.log10((0.2**2 + 0.4**2) / 6))
    assert from_ranks["seg_iou_object"] == pytest.approx(1 / 3)
    assert from_ranks["seg_iou_background"] == pytest.approx(61 / 62)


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


def test_perturb_latent_renormalizes_preserves_zeros_and_flows_gradients():
    torch.manual_seed(31)
    base = normalize_latent(torch.randn(2, 16, 2, 2, 2).movedim(1, -1)).movedim(-1, 1)
    base[0, :, 0, 0, 0] = 0.0
    latent = base.clone().requires_grad_()

    rng_before = torch.get_rng_state()
    unchanged = perturb_latent(latent, {"latent_noise_max": 0.0, "latent_noise_prob": 0.75})
    assert unchanged is latent
    assert torch.equal(torch.get_rng_state(), rng_before)
    unchanged_prob = perturb_latent(latent, {"latent_noise_max": 0.15, "latent_noise_prob": 0.0})
    assert unchanged_prob is latent
    assert torch.equal(torch.get_rng_state(), rng_before)

    torch.manual_seed(42)
    low = perturb_latent(latent, {"latent_noise_max": 0.15, "latent_noise_prob": 1.0})
    assert low.dtype == torch.float32
    assert not torch.allclose(low[0, :, 1, 1, 1], latent[0, :, 1, 1, 1])
    torch.testing.assert_close(low[0, :, 0, 0, 0], torch.zeros(16))
    non_zero_rms = low.square().mean(dim=1)
    non_zero_rms[0, 0, 0, 0] = 1.0
    torch.testing.assert_close(non_zero_rms, torch.ones_like(non_zero_rms), atol=1e-4, rtol=1e-4)

    torch.manual_seed(42)
    high = perturb_latent(latent, {"latent_noise_max": 0.45, "latent_noise_prob": 1.0})
    assert (high - latent).abs().mean() > (low - latent).abs().mean()

    weight = torch.randn_like(low)
    (grad,) = torch.autograd.grad((low * weight).sum(), (latent,))
    assert grad.isfinite().all()
    torch.testing.assert_close(grad[0, :, 0, 0, 0], weight[0, :, 0, 0, 0] * (1e-5 ** -0.5), atol=1e-3, rtol=1e-4)
    assert grad[0, :, 1, 1, 1].norm() > 0

    # 按样本概率加噪：同一批次内同时包含严格干净样本（恒等映射及单位梯度）与单位 RMS 扰动样本。
    torch.manual_seed(7)
    batch_base = normalize_latent(torch.randn(32, 16, 2, 2, 2).movedim(1, -1)).movedim(-1, 1)
    batch_latent = batch_base.clone().requires_grad_()
    mixed = perturb_latent(batch_latent, {"latent_noise_max": 0.15, "latent_noise_prob": 0.75})
    per_sample_diff = (mixed - batch_latent).abs().amax(dim=(1, 2, 3, 4))
    clean_mask = per_sample_diff == 0.0
    noisy_mask = ~clean_mask
    assert clean_mask.any() and noisy_mask.any()
    noisy_fraction = noisy_mask.float().mean().item()
    assert 0.4 < noisy_fraction < 1.0
    assert torch.equal(mixed[clean_mask], batch_latent[clean_mask])
    noisy_rms = mixed[noisy_mask].square().mean(dim=1)
    torch.testing.assert_close(noisy_rms, torch.ones_like(noisy_rms), atol=1e-4, rtol=1e-4)
    batch_weight = torch.randn_like(mixed)
    (batch_grad,) = torch.autograd.grad((mixed * batch_weight).sum(), (batch_latent,))
    assert batch_grad.isfinite().all()
    torch.testing.assert_close(batch_grad[clean_mask], batch_weight[clean_mask])
    assert not torch.allclose(batch_grad[noisy_mask], batch_weight[noisy_mask])


@pytest.mark.parametrize("latent_noise_max", [0.0, 0.15])
def test_viewwise_backward_matches_joint_gradients_and_releases_decoder(monkeypatch, latent_noise_max):
    cfg = {**settings(), "cameras_per_step": 1, "random_background": False, "latent_noise_max": latent_noise_max}
    torch.manual_seed(13)
    model = PointCloudAutoencoder(cfg)
    reference = deepcopy(model)
    xyz = torch.tensor([[-.81, .1, .3], [.19, .2, .3], [.59, .4, .5]])
    rgb = torch.tensor([[15, 100, 230], [30, 50, 40], [120, 61, 3]], dtype=torch.uint8)
    views0 = _synthetic_views(UNIT_BOUNDS, size=(16, 16), num_cams=2)
    views1 = _synthetic_views(UNIT_BOUNDS, size=(16, 16), num_cams=2, fill_rgb=0.0, fill_depth=0.0, fill_seg=0)
    views1["depth_valid"].zero_()
    sampled = [{key: value[selection] for key, value in views.items()}
               for views, selection in ((views0, [1]), (views1, [0]))]
    targets = [RenderTargets(xyz, rgb, model.sizes, UNIT_BOUNDS, views=sampled[0]),
               RenderTargets(xyz[:0], rgb[:0], model.sizes, UNIT_BOUNDS, views=sampled[1])]
    bounds = torch.stack([target.bounds for target in targets])
    saved = []
    encoder_backward = []
    decoded = []
    decode = model.decode

    def pack(tensor):
        packed = tensor.detach()
        saved.append(weakref.ref(packed))
        return packed

    def observe(latent, workspace, **kwargs):
        assert latent.requires_grad
        assert latent.is_leaf == (latent_noise_max == 0.0)
        assert not encoder_backward
        assert all(item() is None for item in saved)
        decoded.append(True)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            return decode(latent, workspace, **kwargs)

    monkeypatch.setattr(model, "decode", observe)
    model.latent.weight.register_hook(lambda grad: encoder_backward.append(grad))
    optimizer = torch.optim.AdamW(model.parameters())
    reference_optimizer = torch.optim.AdamW(reference.parameters())

    torch.manual_seed(23)
    latents = tuple(reference.encode_normalized(*zip(*(augmented_view(t.normalized_xyz, t.input_rgb, cfg)
                                                       for t in targets)), bounds) for _ in range(2))
    def reconstruction(latent):
        occupied = torch.stack([target.occupied[-1] for target in targets])
        output = reference.decode(perturb_latent(latent, cfg), bounds, gt_occupancy=occupied)
        terms, _ = reconstruction_terms(output, targets, cfg, training=True)
        return {name: cfg["loss_weights"][name] * term for name, term in terms.items()}

    first_terms, second_terms = map(reconstruction, latents)
    consistency = consistency_loss(*latents, targets)
    weighted_consistency = cfg["loss_weights"]["consistency"] * consistency
    combined = (sum(first_terms.values()) + sum(second_terms.values())) / 2 + weighted_consistency
    combined.backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), cfg["clip_grad"])
    reference_optimizer.step()

    torch.manual_seed(23)
    report = _step(model, targets, cfg, sample_weight=1.0)
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad"])
    optimizer.step()
    assert len(decoded) == 2 and len(encoder_backward) == 1
    assert saved and all(item() is None for item in saved)
    assert float(report["total"]) == pytest.approx(combined.item())
    assert float(report["consistency"]) == pytest.approx(consistency.item())
    for observed, expected in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(observed.grad, expected.grad, atol=1e-7, rtol=1e-4)
        torch.testing.assert_close(observed, expected, atol=3e-6, rtol=1e-4)


@pytest.mark.parametrize(("device", "configured", "initial_flags", "active_flags", "fails"), [
    ("cuda", "bf16", (True, True), (True, True), False),
    ("cuda", "bf16", (False, True), (False, True), False),
    ("cuda", "fp32", (True, True), (False, False), False),
    ("cuda", "fp32", (True, True), (False, False), True),
    ("cpu", "bf16", (True, True), (True, True), False),
])
def test_training_tf32_scope(device, configured, initial_flags, active_flags, fails, monkeypatch):
    from src.training.world3d.encoder_decoder import engine

    matmul = torch.backends.cuda.matmul
    cudnn = torch.backends.cudnn
    run = DistributedRun(torch.device(device), 0, 1, 1)
    monkeypatch.setattr(engine, "distributed_run", lambda *_args: nullcontext(run))

    def train_local(*_args, **kwargs):
        assert (matmul.allow_tf32, cudnn.allow_tf32) == active_flags
        assert kwargs["precision"] == (configured if device == "cuda" else "fp32")
        if fails:
            raise RuntimeError("test training failure")

    monkeypatch.setattr(engine, "_train", train_local)
    outcome = pytest.raises(RuntimeError, match="test training failure") if fails else nullcontext()
    original_flags = matmul.allow_tf32, cudnn.allow_tf32
    try:
        matmul.allow_tf32, cudnn.allow_tf32 = initial_flags
        with outcome:
            train({"device": device, "precision": configured})
        assert (matmul.allow_tf32, cudnn.allow_tf32) == initial_flags
    finally:
        matmul.allow_tf32, cudnn.allow_tf32 = original_flags


@pytest.mark.parametrize("empty", [False, True])
def test_bf16_geometry_and_supervision_stay_fp32(empty, monkeypatch):
    from src.training.world3d.encoder_decoder import engine

    cfg = settings()
    model = PointCloudAutoencoder(cfg)
    xyz = torch.tensor([[.2, .1, .05], [-.2, -.1, -.05]])
    if empty:
        xyz = xyz[:0]
    views = _synthetic_views(UNIT_BOUNDS, size=(16, 16), num_cams=2)
    targets = [RenderTargets(xyz, torch.zeros(len(xyz), 3, dtype=torch.uint8), model.sizes, UNIT_BOUNDS, views=views)]
    observed = []

    def supervise(outputs, targets, config, profile=None, **kwargs):
        gaussians = outputs.gaussians[0]
        assert all(t.dtype == torch.float32 for t in (targets[0].normalized_xyz, gaussians.center,
                                                      gaussians.scale, gaussians.rotation,
                                                      gaussians.opacity, gaussians.color,
                                                      gaussians.semantic, *outputs.occupancy))
        assert gaussians.rotation.shape[-1] == 6
        b1, b2 = gaussians.rotation.split(3, dim=-1)
        torch.testing.assert_close(b1.norm(dim=-1), torch.ones_like(gaussians.opacity))
        torch.testing.assert_close(b2.norm(dim=-1), torch.ones_like(gaussians.opacity))
        torch.testing.assert_close((b1 * b2).sum(dim=-1), torch.zeros_like(gaussians.opacity), atol=1e-6, rtol=0)
        terms, metrics = reconstruction_terms(outputs, targets, config, profile=profile, **kwargs)
        assert all(value.dtype == torch.float32 and value.isfinite() for value in terms.values())
        observed.append(True)
        return terms, metrics

    monkeypatch.setattr(engine, "reconstruction_terms", supervise)
    report = _step(model, targets, cfg, sample_weight=1.0, precision="bf16")
    assert len(observed) == 2 and report["total"] >= 0
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
    assert model.decoder_input.weight.grad is not None


def test_uneven_accumulation_matches_full_batch_gradients():
    cfg = {**settings(), "mask_fraction": 0.0, "noise_std": 0.0, "latent_noise_max": 0.0, "random_background": False}
    model = PointCloudAutoencoder(cfg)
    reference = deepcopy(model)
    points = torch.tensor([[.2, .1, .05]])
    colors = torch.full((1, 3), 127, dtype=torch.uint8)
    views = _synthetic_views(UNIT_BOUNDS, size=(16, 16), num_cams=2)
    targets = [RenderTargets(points + .1 * index, colors, model.sizes, UNIT_BOUNDS, views=views)
               for index in range(3)]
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
    cals = _synthetic_calibration(torch.tensor(bounds, dtype=torch.float32), (16, 16))
    entities = {
        "task_table": {"id": 1, "class_id": 1, "class_name": "table", "role": "table"},
        "cloth_0": {"id": 2, "class_id": 2, "class_name": "cloth_0", "role": "object"},
    }
    for episode in range(2):
        description = {"task": {"workspace": bounds}, "entities": entities}
        attributes = {"pipeline": "world3d", "bundle_id": f"{episode:064x}"}
        with ArrayArchiveWriter(data / f"{episode}.h5", archive, description, attributes) as writer:
            xyz = np.array([[.1, .1, .1], [.11, .12, .13], [.51, .52, .52]], np.float32)
            rgb = np.full_like(xyz, 127, dtype=np.uint8)
            arrays = {
                "point_cloud/xyz": xyz,
                "point_cloud/color": rgb,
            }
            for cam in cals:
                arrays[f"{cam}/rgb"] = np.full((16, 16, 3), 120, dtype=np.uint8)
                arrays[f"{cam}/depth"] = np.full((16, 16), 1.4, dtype=np.float32)
                arrays[f"{cam}/depth_valid"] = np.ones((16, 16), dtype=bool)
                arrays[f"{cam}/seg_class"] = np.full((16, 16), 2, dtype=np.int32)
            writer.write(0, arrays, {}, {"calibration": cals})
            writer.write(1, {}, {}, {})
            writer.write(2, arrays, {}, {"calibration": cals})
    from shutil import copyfile
    duplicate = data / "duplicate.h5"
    copyfile(data / "0.h5", duplicate)
    distinct = split_view_episodes(data, .1, 0)
    assert sorted(map(len, distinct.values())) == [1, 2]
    assert len({tuple(entry["identity"]) for batch in distinct.values() if len(batch) == 2 for entry in batch}) == 1
    duplicate.unlink()
    cfg = {**settings(), "data": str(data), "device": "cpu", "epochs": 6, "max_steps": 1,
           "output": str(tmp_path / "resumed"), "latent_channels": 16, "warmup_fraction": .25,
           "cameras_per_step": 1}
    first = train(cfg)
    assert first["step"] == 1 and first["epoch"] == 0
    assert Path(first["checkpoint"]).name == "last.pt"
    best = torch.load(first["best_checkpoint"], weights_only=True)
    assert best["metrics"]["partial"] is True
    assert best["metrics"]["validation"] == first["validation"]
    assert {"optimizer", "online_model", "ranks", "scheduler"}.isdisjoint(best)
    torch.testing.assert_close(load_model(first["best_checkpoint"], "cpu").state_dict(),
                               load_model(first["checkpoint"], "cpu").state_dict())
    with pytest.raises(ValueError, match="完整训练检查点"):
        train(cfg, resume=first["best_checkpoint"])
    assert load_model(first["checkpoint"], "cpu").decoder_input.in_channels == 16
    state = torch.load(first["checkpoint"], weights_only=True)
    device = torch.device("cpu")
    with ViewCloudFrames(state["manifest"]["validation"], render_size=cfg["render_size"]) as validation:
        eval_model = load_model(first["checkpoint"], device)
        report = _evaluate(eval_model, cloud_loader(validation, cfg, device), cfg, DistributedRun(device))
        clean_report = _evaluate(eval_model, cloud_loader(validation, cfg, device),
                                 {**cfg, "latent_noise_max": 0.0}, DistributedRun(device))
        assert report == clean_report == state["progress"]["partial_validation"] == first["validation"]
    with pytest.raises(ValueError, match="latent_channels: 16"):
        train({**cfg, "latent_channels": 32}, resume="latest")
    with pytest.raises(ValueError, match="续训配置与检查点不兼容"):
        train({**cfg, "latent_noise_max": 0.2}, resume="latest")
    with pytest.raises(ValueError, match="续训配置与检查点不兼容"):
        train({**cfg, "latent_noise_prob": 0.5}, resume="latest")
    with pytest.raises(ValueError, match="续训配置与检查点不兼容"):
        train({**cfg, "depth_smooth_l1_beta": 0.02}, resume="latest")
    with pytest.raises(ValueError, match="续训配置与检查点不兼容"):
        train({**cfg, "loss_weights": {**cfg["loss_weights"], "depth": 0.5}}, resume="latest")
    widened = train({**cfg, "latent_channels": 32, "output": str(tmp_path / "widened")})
    assert load_model(widened["checkpoint"], "cpu").decoder_input.in_channels == 32
    continued = train({**cfg, "max_steps": 0}, resume="latest")
    uninterrupted = train({**cfg, "max_steps": 0, "output": str(tmp_path / "baseline")})
    left = torch.load(continued["checkpoint"], weights_only=True)
    right = torch.load(uninterrupted["checkpoint"], weights_only=True)
    assert left["version"] == right["version"] == 18
    assert left["training_objective_version"] == right["training_objective_version"] == 16
    assert left["settings"]["latent_channels"] == 16
    assert continued["step"] == uninterrupted["step"] == 12
    assert all(torch.equal(tensor, right["model"][name]) for name, tensor in left["model"].items())
    assert all(torch.equal(tensor, right["online_model"][name]) for name, tensor in left["online_model"].items())
    assert left["scheduler"] == right["scheduler"]
    assert left["scheduler"]["last_epoch"] == continued["step"]
    assert any(not torch.equal(tensor, left["online_model"][name]) for name, tensor in left["model"].items())
    resume_dir = Path(cfg["output"])
    assert sorted(p.name for p in resume_dir.glob("*.pt")) == [
        "best.pt", *(f"epoch_{i:06d}.pt" for i in range(1, 7)), "last.pt"]
    logs = [json.loads(line) for line in (resume_dir / "metrics.jsonl").read_text().splitlines()]
    assert logs[0]["partial"] and logs[0]["train"] == first["train"]
    assert [row["epoch"] for row in logs if not row.get("partial")] == list(range(1, 7))
    assert all(row["validation"]["rgb"] >= 0 for row in logs)
    assert all("rgb_psnr_foreground" in row["validation"] and "seg_iou_object" in row["train"] for row in logs)
    best = torch.load(continued["best_checkpoint"], weights_only=True)
    assert best["metrics"]["validation"]["total"] == min(row["validation"]["total"] for row in logs)
    epoch = resume_dir / "epoch_000006.pt"
    torch.testing.assert_close(load_model(epoch, device).state_dict(), left["model"], rtol=0, atol=0)
    legacy_dir = tmp_path / "legacy-rotation"
    legacy_dir.mkdir()
    legacy_settings = {**left["settings"], "checkpoint_every": 10}
    del legacy_settings["checkpoint_every_epochs"]
    legacy = {**left, "settings": legacy_settings}
    del legacy["archive_epoch"]
    legacy_path = legacy_dir / "epoch_000006.pt"
    torch.save(legacy, legacy_path)
    assert train({**cfg, "output": str(legacy_dir), "max_steps": 0}, resume="latest")["checkpoint"] == str(legacy_path)
    with ViewCloudFrames(left["manifest"]["validation"], render_size=cfg["render_size"]) as validation:
        for checkpoint, metrics in ((continued["best_checkpoint"], best["metrics"]),
                                    (continued["checkpoint"], left["progress"]["history"][-1])):
            report = _evaluate(load_model(checkpoint, device), cloud_loader(validation, cfg, device), cfg,
                               DistributedRun(device))
            assert report == metrics["validation"]
    model = load_model(continued["checkpoint"], "cpu")
    decoded = model.decode(torch.zeros(1, 16, 1, 1, 1), torch.tensor([bounds]))
    assert decoded.gaussians[0].opacity.shape[1:] == (2,)
    previous_objective = tmp_path / "previous_objective.pt"
    left["training_objective_version"] = 12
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
    legacy_noise = tmp_path / "legacy-no-latent-noise.pt"
    legacy_state = deepcopy(state)
    del legacy_state["settings"]["latent_noise_max"]
    del legacy_state["settings"]["latent_noise_prob"]
    torch.save(legacy_state, legacy_noise)
    with pytest.raises(ValueError, match="续训配置与检查点不兼容"):
        train({**old_settings, "latent_noise_max": 0.15}, resume=legacy_noise)
    legacy_zero = train({**old_settings, "latent_noise_max": 0.0, "max_steps": 2, "output": str(tmp_path / "legacy-zero")},
                        resume=legacy_noise)
    assert legacy_zero["step"] == 2
    after = train({**old_settings, "shuffle_mode": "episode_blocks", "max_steps": 2}, resume="latest")
    comparison = train({**old_settings, "max_steps": 2, "output": str(tmp_path / "global-sampling")})
    assert after["sampling"] == {"shuffle_mode": "global"}
    resumed_state, baseline_state = (torch.load(result["checkpoint"], weights_only=True)
                                     for result in (after, comparison))
    assert torch.equal(resumed_state["ranks"][0]["cpu_rng"], baseline_state["ranks"][0]["cpu_rng"])
    assert all(torch.equal(value, baseline_state["model"][key]) for key, value in resumed_state["model"].items())
    legacy = tmp_path / "legacy.pt"
    torch.save({"kind": "world3d_encoder_decoder", "version": 16}, legacy)
    with pytest.raises(ValueError, match="版本 16.*当前版本为 v18"):
        train(cfg, resume=legacy)
    with pytest.raises(ValueError, match="版本 16.*当前版本为 v18"):
        load_model(legacy, "cpu")


def test_world_axis_stretch_matches_rotated_covariance_and_legacy_checkpoint(tmp_path):
    cfg = {**settings(), "grid_size": [8, 8, 8]}
    model = PointCloudAutoencoder(cfg)
    bounds = torch.tensor([[[0., 0., 0.], [0.4, 0.008, 0.008]]])
    selected = torch.zeros(1, 8, 8, 8, dtype=torch.bool)
    selected[0, 4, 4, 4] = True
    features = torch.zeros(1, model.splat_hidden.in_features, 8, 8, 8)
    with torch.no_grad():
        model.splat_head.weight.zero_()
        bias = model.splat_head.bias.view(model.gaussians_per_voxel, -1)
        bias[:, 3:6] = torch.tensor([-0.75, 0.75, 0.])
        bias[:, 6:12] = torch.tensor([1., 1., 0., -1., 1., 0.])
    field, = model._decode_gaussians(features, bounds, selected)
    stretch = torch.tensor([50., 1., 1.])
    torch.testing.assert_close(field.world_stretch[0, 0], stretch)
    axes = rotation_matrix(field.rotation, orthonormal=True)
    rotation_covariance = axes @ torch.diag_embed(field.scale.square()) @ axes.mT
    expected = torch.diag(stretch) @ rotation_covariance @ torch.diag(stretch)
    actual = renderer.world_covariance(field.scale, axes, field.world_stretch)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(renderer.world_covariance(field.scale, axes, torch.ones_like(stretch)),
                               rotation_covariance)
    assert actual[0, 0, 0, 1].abs() > 0
    assert actual[0, 0, 0, 0].sqrt() > (bounds[0, 1, 0] / 8) * 0.25
    gradient, = torch.autograd.grad(actual.sum(), model.splat_head.bias)
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0

    path = tmp_path / "v17.pt"
    torch.save({"kind": "world3d_encoder_decoder", "version": 17, "settings": cfg, "model": model.state_dict()}, path)
    legacy = load_model(path, "cpu")
    old_field, = legacy._decode_gaussians(features, bounds, selected)
    assert old_field.world_stretch is None
    torch.testing.assert_close(field.scale, old_field.scale)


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
    direct = rotation_matrix(ortho, orthonormal=True)
    legacy = rotation_matrix(ortho)
    torch.testing.assert_close(legacy, matrices, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(direct, legacy, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(matrices.mT @ matrices, torch.eye(3).expand_as(matrices), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(torch.linalg.det(matrices), torch.ones(len(raw)), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(matrices[8], torch.eye(3))
    # 验证与 robot/cartesian_action 的列优先 6D 朝向约定一致。
    sample = matrices[0].detach().numpy()
    action_6d = sample[:, :2].T.ravel()
    reconstructed = Rotation.from_matrix(np.column_stack((action_6d[:3], action_6d[3:], np.cross(action_6d[:3], action_6d[3:])))).as_matrix()
    np.testing.assert_allclose(reconstructed, sample, atol=1e-6)
    weights = torch.arange(1., 10.).view(3, 3)
    direct_grad, = torch.autograd.grad((direct * weights).sum(), raw, retain_graph=True)
    legacy_grad, = torch.autograd.grad((legacy * weights).sum(), raw)
    assert direct_grad.isfinite().all()
    torch.testing.assert_close(direct_grad, legacy_grad, atol=1e-5, rtol=1e-5)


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
           "render_size": [16, 16]}
    torch.manual_seed(7)
    model = PointCloudAutoencoder(cfg)
    assert model.latent.out_channels == model.decoder_input.in_channels == 96
    assert [head.in_channels for head in model.occupancy] == [256, 256, 128, 128]
    assert model.splat_hidden.in_features == model.splat_hidden.out_features == model.splat_head.in_features == 128
    assert isinstance(model.splat_hidden, torch.nn.Linear) and isinstance(model.splat_head, torch.nn.Linear)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    xyz = torch.tensor([
        [-.9, -.9, -.9], [-.85, -.88, -.87], [-.2, .1, .3], [-.18, .12, .29], [.6, .5, .4],
    ])
    rgb = torch.tensor([
        [30, 60, 200], [180, 90, 40], [100, 180, 70], [120, 160, 90], [220, 200, 150],
    ], dtype=torch.uint8)
    views = _synthetic_views(UNIT_BOUNDS, size=(16, 16), num_cams=2)
    targets = [RenderTargets(xyz, rgb, model.sizes, UNIT_BOUNDS, views=views)]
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
        "splat_hidden": model.splat_hidden,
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
        _write_multiview_archive(data / f"{episode}.h5", archive, bounds, frames=6, size=(16, 16))

    strided = split_view_episodes(data, 0.5, 0, frame_stride=2)
    assert len(strided["train"][0]["frames"]) == 3 and strided["train"][0]["frames"] == [0, 2, 4]

    cfg = {**settings(), "data": str(data), "device": "cpu", "epochs": 1, "batch_size": 1,
           "accumulation_steps": 1, "frame_stride": 2, "validate_every": 1, "ema_decay": 0,
           "output": str(tmp_path / "out")}
    modes = []
    orig_terms = losses.reconstruction_terms

    def spy_terms(outputs, targets, config, profile=None, **kwargs):
        modes.append(torch.is_grad_enabled())
        return orig_terms(outputs, targets, config, profile=profile, **kwargs)

    from src.training.world3d.encoder_decoder import engine
    monkeypatch.setattr(engine, "reconstruction_terms", spy_terms)
    train_reports = []
    original_step = engine._step

    def record_step(*args, **kwargs):
        report = original_step(*args, **kwargs)
        if kwargs.get("sample_weight") is not None:
            train_reports.append(report)
        return report

    def save_at_epoch(output, state, **kwargs):
        assert state["progress"]["cursor"] == 0
        return publish_training(output, state, **kwargs)

    publish_training = engine.save_training_checkpoint
    monkeypatch.setattr(engine, "_step", record_step)
    monkeypatch.setattr(engine, "save_training_checkpoint", save_at_epoch)
    result = train(cfg)
    assert result["step"] == 3 and result["compiled"] is False
    assert result["best_checkpoint"] is not None and Path(result["best_checkpoint"]).is_file()
    rows = [json.loads(line) for line in (Path(cfg["output"]) / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [1, 2, 3]
    assert [row.get("partial", False) for row in rows] == [True, True, False]
    assert [row["train"]["total"] for row in rows] == pytest.approx(
        [float(train_reports[0]["total"]), float(train_reports[1]["total"]),
         sum(float(report["total"]) for report in train_reports) / 3]
    )
    # 每步训练之后即使触发 periodic validation（ema_decay=0），下一训练步依然处于可微与 train() 状态。
    assert modes[:3]

    with pytest.raises(ValueError, match="不兼容"):
        train({**cfg, "frame_stride": 1}, resume="latest")

    # compile_decode 应默认传入 dynamic=True、保留模型 state_dict 键名并与未编译输出完全一致。
    from src.training import compile as compile_mod

    model = PointCloudAutoencoder(settings()).eval()
    before_keys = list(model.state_dict().keys())
    latent = torch.zeros(1, settings()["latent_channels"], 1, 1, 1)
    expected = model.decode(latent, UNIT_BOUNDS[None])
    compile_calls = []
    monkeypatch.setattr(compile_mod, "compile_callable",
                        lambda fn, dynamic=None: (compile_calls.append(dynamic), fn)[1])
    model.compile_decode()
    assert compile_calls == [True]
    assert list(model.state_dict().keys()) == before_keys
    actual = model.decode(latent, UNIT_BOUNDS[None])
    torch.testing.assert_close(actual.gaussians[0].center, expected.gaussians[0].center)
    rendered = model.render(actual, _synthetic_views()["viewmat"], _synthetic_views()["K"], 16, 16)
    assert rendered.rgb.shape == (2, 16, 16, 3)

    preset = load_config("config/world3d-train-4h.yaml")
    assert preset["world3d_encoder_decoder"]["frame_stride"] == 5
    assert preset["world3d_encoder_decoder"]["render_size"] is None
    assert preset["world3d_world_model"]["stream_non_overlapping"] is True


@pytest.mark.parametrize(("key", "value"), [
    ("frame_stride", 0),
    ("validate_every", -1),
    ("compile", "triton"),
    ("sh_degree", -1),
    ("sh_degree", 4),
    ("semantic_classes", 0),
    ("cameras_per_step", -1),
    ("opacity_bounds", [0.5, 0.999]),
    ("opacity_bounds", [0.9, 0.8]),
    ("gs_grid_schedule", {"warmup_fraction": 0.8, "full_prediction_fraction": 0.4}),
    ("opacity_init", 0.0),
    ("opacity_init", 1.0),
    ("ssim_weight", 1.5),
    ("depth_near_m", 5.0),
    ("depth_smooth_l1_beta", 0.0),
    ("depth_smooth_l1_beta", -0.01),
    ("depth_smooth_l1_beta", True),
    ("depth_smooth_l1_beta", float("nan")),
    ("depth_smooth_l1_beta", float("inf")),
    ("random_background", 1),
    ("render_size", [0, 240]),
    ("render_cameras", ["overhead", "overhead"]),
    ("occupancy_focal_gamma", -0.1),
    ("occupancy_dice_weight", -1.0),
    ("grad_norm_log_every", -1),
    ("latent_noise_max", -0.01),
    ("latent_noise_max", 1.5),
    ("latent_noise_max", True),
    ("latent_noise_max", float("nan")),
    ("latent_noise_max", float("inf")),
    ("latent_noise_prob", -0.1),
    ("latent_noise_prob", 1.1),
    ("latent_noise_prob", True),
    ("latent_noise_prob", float("nan")),
    ("latent_noise_prob", float("inf")),
    ("loss_weights", {"extra": 1.0}),
    ("loss_weights", {"rgb": -0.1, "depth": 0.5, "coverage": 0.05, "seg": 0.5, "occupancy": 0.2, "opacity_bounds": 0.001, "consistency": 0.1}),
    ("loss_curriculum", {"ramp_fraction": 1.5, "start_scales": {}}),
    ("loss_curriculum", {"ramp_fraction": 0.2, "start_scales": {"unknown": 1.0}}),
])
def test_encoder_decoder_new_settings_validation(key, value):
    with pytest.raises(ValueError, match=key):
        load_config(overrides={"world3d_encoder_decoder": {key: value}})


def test_occupancy_focal_and_dice():
    cfg_plain = {**settings(), "occupancy_focal_gamma": 0.0, "occupancy_dice_weight": 0.0}
    cfg_focal = {**settings(), "occupancy_focal_gamma": 2.0, "occupancy_dice_weight": 0.5}
    model = PointCloudAutoencoder(cfg_plain)
    xyz = torch.tensor([[-0.875, -0.875, -0.875], [0.875, 0.875, 0.875]])
    rgb = torch.zeros(2, 3, dtype=torch.uint8)
    views = _synthetic_views(UNIT_BOUNDS, size=(16, 16), num_cams=2)
    target = RenderTargets(xyz, rgb, model.sizes, UNIT_BOUNDS, views=views)
    outputs = model.decode(torch.zeros(1, cfg_plain["latent_channels"], 1, 1, 1), UNIT_BOUNDS[None])
    logits = tuple(torch.randn_like(level, requires_grad=True) for level in outputs.occupancy)
    wrapped = replace(outputs, occupancy=logits)

    terms_plain, _ = reconstruction_terms(wrapped, [target], cfg_plain)
    ref_levels = []
    for pred, label in zip(logits, target.occupied):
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

    terms_focal, _ = reconstruction_terms(wrapped, [target], cfg_focal)
    ref_focal_levels = []
    for pred, label in zip(logits, target.occupied):
        s = pred[0].float()
        y = label.to(s.dtype)
        bce = F.binary_cross_entropy_with_logits(s, y, reduction="none")
        fl = ((1.0 - torch.exp(-bce)) ** 2.0) * bce
        pos = label.sum()
        neg = label.numel() - pos
        pl = (fl * y).sum() / pos.clamp_min(1)
        nl = (fl * (~label).to(s.dtype)).sum() / neg.clamp_min(1)
        term = (pl + nl) / ((pos > 0).int() + (neg > 0).int())
        probs = s.sigmoid()
        dice = 1.0 - (2.0 * (probs * y).sum() + 1.0) / (probs.sum() + y.sum() + 1.0)
        ref_focal_levels.append(term + 0.5 * dice)
    ref_focal = torch.stack(ref_focal_levels).mean()
    torch.testing.assert_close(terms_focal["occupancy"], ref_focal)
    torch.testing.assert_close(
        torch.autograd.grad(terms_focal["occupancy"], logits, retain_graph=True),
        torch.autograd.grad(ref_focal, logits, retain_graph=True),
    )


def test_loss_curriculum_and_stationary_validation(tmp_path, monkeypatch):
    defaults = settings()
    assert scheduled_loss_weights(defaults, 0, 100) == pytest.approx(
        {"rgb": 0.5, "depth": 0.0125, "coverage": 0.05, "seg": 0.025, "occupancy": 0.1125, "opacity_bounds": 0.001, "consistency": 0.1}
    )
    assert scheduled_loss_weights(defaults, 10, 100)["opacity_bounds"] == pytest.approx(0.001)
    assert scheduled_loss_weights(defaults, 20, 100) == pytest.approx(
        {"rgb": 1.0, "depth": 0.10, "coverage": 0.05, "seg": 0.05, "occupancy": 0.15, "opacity_bounds": 0.001, "consistency": 0.1}
    )
    cfg = {
        **settings(),
        "loss_weights": {"rgb": 1.0, "depth": 0.5, "coverage": 0.05, "seg": 0.5, "occupancy": 0.2, "opacity_bounds": 0.001, "consistency": 0.1},
        "loss_curriculum": {"ramp_fraction": 0.5, "start_scales": {"occupancy": 2.0, "rgb": 0.5, "depth": 0.5}},
    }
    w0 = scheduled_loss_weights(cfg, 0, 8)
    assert w0["occupancy"] == pytest.approx(0.4)
    assert w0["rgb"] == pytest.approx(0.5)
    assert w0["depth"] == pytest.approx(0.25)
    assert w0["seg"] == pytest.approx(0.5)
    w_mid = scheduled_loss_weights(cfg, 2, 8)
    assert w_mid["occupancy"] == pytest.approx(0.2 * 1.5)
    assert w_mid["rgb"] == pytest.approx(1.0 * 0.75)
    w_end = scheduled_loss_weights(cfg, 4, 8)
    assert w_end == pytest.approx(cfg["loss_weights"])
    assert scheduled_loss_weights({**cfg, "loss_curriculum": {"ramp_fraction": 0.0, "start_scales": {"rgb": 0.1}}},
                                  0, 8) == pytest.approx(cfg["loss_weights"])

    from src.training.world3d.encoder_decoder import engine

    data = tmp_path / "episodes"
    data.mkdir()
    archive = load_config()["storage"]["numeric_export"]
    bounds = [[-0.5, -0.5, -0.1], [0.5, 0.5, 0.3]]
    for episode in range(2):
        _write_multiview_archive(data / f"{episode}.h5", archive, bounds, frames=2, size=(16, 16))

    seen_eval_weights = []
    orig_step = engine._step

    def spy_step(model, targets, s, profile=None, *, sample_weight=None, precision="fp32", forward=None,
                 loss_weights=None, overlap=False, predicted_grid_probability=0.0):
        if sample_weight is None:
            seen_eval_weights.append(s["loss_weights"] if loss_weights is None else loss_weights)
        return orig_step(model, targets, s, profile, sample_weight=sample_weight, precision=precision,
                         forward=forward, loss_weights=loss_weights, overlap=overlap,
                         predicted_grid_probability=predicted_grid_probability)

    monkeypatch.setattr(engine, "_step", spy_step)
    train({**cfg, "data": str(data), "device": "cpu", "epochs": 2, "max_steps": 1,
           "grad_norm_log_every": 0, "output": str(tmp_path / "out")})
    assert seen_eval_weights and all(w == cfg["loss_weights"] for w in seen_eval_weights)


def test_grad_norm_logging_reuses_pre_clip_gradients(tmp_path, monkeypatch):
    data = tmp_path / "episodes"
    data.mkdir()
    archive = load_config()["storage"]["numeric_export"]
    bounds = [[-0.5, -0.5, -0.1], [0.5, 0.5, 0.3]]
    for episode in range(2):
        _write_multiview_archive(data / f"{episode}.h5", archive, bounds, frames=3, size=(16, 16))

    base_cfg = {**settings(), "data": str(data), "device": "cpu", "epochs": 2, "max_steps": 2,
                "ema_decay": 0.9, "batch_size": 2, "clip_grad": 1e-5, "validate_every": 1}
    clip = torch.nn.utils.clip_grad_norm_
    expected = []
    decoder_index = list(dict(PointCloudAutoencoder(base_cfg).named_parameters())).index("decoder_input.weight")

    def observe_clip(parameters, *args, **kwargs):
        params = tuple(parameters)
        decoder_norm = params[decoder_index].grad.norm().item()
        total = clip(params, *args, **kwargs)
        assert params[decoder_index].grad.norm().item() < decoder_norm
        expected.append((total.item(), decoder_norm))
        return total

    def unexpected_grad(*args, **kwargs):
        pytest.fail("采样步使用了额外的 autograd.grad")

    with monkeypatch.context() as patch:
        patch.setattr(torch.nn.utils, "clip_grad_norm_", observe_clip)
        patch.setattr(torch.autograd, "grad", unexpected_grad)
        probed = train({**base_cfg, "grad_norm_log_every": 1, "output": str(tmp_path / "probed")})
    silent = train({**base_cfg, "grad_norm_log_every": 0, "output": str(tmp_path / "silent")})

    left = torch.load(probed["checkpoint"], weights_only=True)
    right = torch.load(silent["checkpoint"], weights_only=True)
    for field in ("model", "online_model", "optimizer", "scheduler"):
        torch.testing.assert_close(left[field], right[field], rtol=0, atol=0)
    assert torch.equal(left["ranks"][0]["cpu_rng"], right["ranks"][0]["cpu_rng"])

    assert silent["grad_norms"] is None
    assert probed["grad_norms"] == {"step": 2, "total_pre_clip": expected[-1][0],
                                    "decoder_input_pre_clip": expected[-1][1]}
    rows = [json.loads(line) for line in (Path(base_cfg["data"]).parent / "probed" / "metrics.jsonl").read_text().splitlines()]
    assert rows[-1]["grad_norms"] == probed["grad_norms"]
    assert rows[-1]["loss_weights"] == probed["loss_weights"]
    for row in rows:
        assert row["train"]["generated_gaussians"] == row["train"]["generated_voxels"] * base_cfg["gaussians_per_voxel"]


def test_reconstruction_terms_batched_matches_per_sample_values_and_gradients():
    torch.manual_seed(42)
    cfg = {
        **settings(),
        "random_background": False,
        "occupancy_focal_gamma": 2.0,
        "occupancy_dice_weight": 0.5,
    }
    model = PointCloudAutoencoder(cfg)
    bounds_list = [
        torch.tensor([[-0.5, -0.4, -0.2], [0.5, 0.4, 0.3]]),
        torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]),
        torch.tensor([[-0.3, -0.6, -0.15], [0.6, 0.2, 0.45]]),
    ]
    counts = [5, 0, 3]
    targets = []
    for box, count in zip(bounds_list, counts):
        if count == 0:
            xyz = torch.empty(0, 3)
            rgb = torch.empty(0, 3, dtype=torch.uint8)
            views = _synthetic_views(box, size=(16, 16), num_cams=2, fill_rgb=0.0, fill_depth=0.0, fill_seg=0)
            views["depth_valid"].zero_()
        else:
            frac = torch.rand(count, 3)
            xyz = box[0] + (box[1] - box[0]) * frac
            rgb = torch.randint(0, 256, (count, 3), dtype=torch.uint8)
            views = _synthetic_views(box, size=(16, 16), num_cams=2)
        targets.append(RenderTargets(xyz, rgb, model.sizes, box, views=views))

    bounds = torch.stack(bounds_list)
    latent = torch.randn(len(targets), cfg["latent_channels"], *model.sizes[-1])
    with torch.no_grad():
        base = model.decode(latent, bounds, gt_occupancy=torch.stack([target.occupied[-1] for target in targets]))
    occupancy = tuple(torch.randn_like(level, requires_grad=True) for level in base.occupancy)
    names = ("center", "scale", "rotation", "opacity", "color", "semantic")
    fields = tuple(replace(gs, **{name: getattr(gs, name).detach().requires_grad_() for name in names})
                   for gs in base.gaussians)
    decoded = replace(base, occupancy=occupancy, gaussians=fields)

    batched_terms, batched_metrics = reconstruction_terms(decoded, targets, cfg)
    assert all(not value.requires_grad for value in batched_metrics.values())
    batched_loss = sum(cfg["loss_weights"][k] * v for k, v in batched_terms.items())
    leaf_inputs = (*occupancy, *(getattr(gs, name) for gs in fields for name in names))
    batched_grads = torch.autograd.grad(batched_loss, leaf_inputs)

    per_terms, per_metrics = {}, {}
    per_losses = []
    for index, target in enumerate(targets):
        single_occ = tuple(level[index:index + 1] for level in occupancy)
        t_item, m_item = reconstruction_terms(replace(base, occupancy=single_occ, gaussians=(fields[index],)),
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


def test_encoder_decoder_adamw_param_groups_exempt_norms_and_biases():
    from src.training.optimizer import adamw_param_groups

    cfg = settings()
    model = PointCloudAutoencoder(cfg)
    groups = adamw_param_groups(model, cfg["weight_decay"])
    assert len(groups) == 2
    assert groups[0]["weight_decay"] == cfg["weight_decay"]
    assert groups[1]["weight_decay"] == 0.0

    decay_ids = {id(p) for p in groups[0]["params"]}
    no_decay_ids = {id(p) for p in groups[1]["params"]}
    all_params = list(model.parameters())
    assert decay_ids.isdisjoint(no_decay_ids)
    assert (decay_ids | no_decay_ids) == {id(p) for p in all_params}

    for expected_decay in (
        model.point_input.weight,
        model.point_blocks[0].qkv.weight,
        model.sparse[0][0].kernel,
        model.down[0].projections,
        model.latent.weight,
        model.splat_hidden.weight,
        model.splat_head.weight,
    ):
        assert id(expected_decay) in decay_ids

    for expected_no_decay in (
        model.splat_hidden.bias,
        model.splat_head.bias,
        model.pool_mean_norm.weight,
        model.pool_max_norm.weight,
        model.point_blocks[0].q_norm.weight,
        model.point_blocks[0].k_norm.weight,
        model.point_blocks[0].attn_norm.weight,
        model.point_blocks[0].attn_norm.bias,
        model.decoder_norm[0].weight,
        model.decoder_norm[0].bias,
        model.point_input.bias,
    ):
        assert id(expected_no_decay) in no_decay_ids

    initial_opacity_bias = model.splat_head.bias.detach().clone()
    initial_point_input_weight = model.point_input.weight.detach().clone()
    optimizer = torch.optim.AdamW(adamw_param_groups(model, 0.5), lr=0.1)
    optimizer.zero_grad(set_to_none=True)
    for param in model.parameters():
        param.grad = torch.zeros_like(param)
    optimizer.step()
    torch.testing.assert_close(model.splat_head.bias, initial_opacity_bias, rtol=0, atol=0)
    assert model.point_input.weight.abs().sum() < initial_point_input_weight.abs().sum()


def test_voxel_center_buffers_keep_precision_and_avoid_forward_grid_build(monkeypatch):
    cfg = {**settings(), "grid_size": [24, 16, 8]}
    model = PointCloudAutoencoder(cfg).eval().bfloat16().float()
    for name, size in (("encoder", model.sizes[-1]), ("decoder", model.sizes[0])):
        for suffix, dtype in (("fp32", torch.float32), ("fp64", torch.float64)):
            buffer_name = f"{name}_centers_{suffix}"
            assert buffer_name not in model.state_dict()
            torch.testing.assert_close(getattr(model, buffer_name), voxel_centers(size, torch.empty((), dtype=dtype)),
                                       rtol=0, atol=0)

    def unexpected_build(*args):
        pytest.fail("前向重复生成固定体素中心")

    monkeypatch.setattr(encoder_model, "voxel_centers", unexpected_build)
    points = torch.zeros(1, 3)
    colors = torch.zeros(1, 3, dtype=torch.uint8)
    with torch.no_grad():
        latent = model.encode([points], [colors], [UNIT_BOUNDS])
        expected = model.decode(latent, UNIT_BOUNDS[None])
        model._decode_impl = torch.compile(model._decode_tensors, backend="eager", fullgraph=True)
        actual = model.decode(latent, UNIT_BOUNDS[None])
    assert actual.gaussians[0].rotation_orthonormal
    torch.testing.assert_close(actual.gaussians[0].center, expected.gaussians[0].center, rtol=0, atol=0)


def test_asymmetric_three_axis_grid_and_voxels_end_to_end():
    shape = (24, 16, 8)
    bounds = torch.tensor([[-0.1, 0.2, -0.5], [0.5, 1.0, 0.7]], dtype=torch.float32)
    span = bounds[1] - bounds[0]
    edges = span / torch.tensor(shape, dtype=torch.float32)
    shortest_edge = edges.amin()
    assert shortest_edge.item() == pytest.approx(0.025)

    keys = torch.arange(math.prod(shape))
    grid_coords = grid_coordinates(keys, shape)
    assert torch.equal(flat_index(grid_coords, shape), keys)
    centers_norm = voxel_centers(shape, bounds)
    assert torch.equal(voxel_coordinates(centers_norm, shape), grid_coords)

    # BF16 边界坐标映射到体素坐标时应与 FP32 local 计算保持一致，local 始终在 [-1, 1]。
    axis_vals = [
        torch.cat((
            torch.tensor([-1.0, 0.0, 1.0], dtype=torch.bfloat16),
            (-1.0 + 2.0 * torch.arange(1, dim, dtype=torch.float32) / dim).bfloat16(),
            torch.linspace(-1.0, 1.0, 41, dtype=torch.bfloat16),
        ))
        for dim in shape
    ]
    n_pts = max(len(v) for v in axis_vals)
    xyz_bf16 = torch.stack(
        [v[torch.arange(n_pts) % len(v)] for v in axis_vals],
        dim=-1,
    )
    coords_bf16 = voxel_coordinates(xyz_bf16, shape)
    voxel_pos = (xyz_bf16.float() + 1.0) * (torch.tensor(shape, dtype=torch.float32) / 2.0)
    local_bf16 = 2.0 * (voxel_pos - coords_bf16) - 1.0
    assert local_bf16.abs().max().item() <= 1.0

    # 验证非对称网格下 pixel_shuffle_3d 的子体素与三轴索引顺序严格对齐。
    sub = torch.arange(2 * 8 * 3 * 2 * 1).reshape(1, 2, 2, 2, 2, 3, 2, 1)
    shuffled = pixel_shuffle_3d(sub.reshape(1, 16, 3, 2, 1), 2)
    assert shuffled.shape == (1, 2, 6, 4, 2)
    for c in range(2):
        for sx, sy, sz in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)):
            for ix in range(3):
                for iy in range(2):
                    assert shuffled[0, c, 2 * ix + sx, 2 * iy + sy, sz].item() == sub[0, c, sx, sy, sz, ix, iy, 0].item()

    cfg = {
        **settings(),
        "grid_size": list(shape),
        "gaussians_per_voxel": 2,
        "render_size": [16, 16],
        "ssim_weight": 0.0,
        "random_background": False,
    }
    model = PointCloudAutoencoder(cfg).eval()
    assert model.sizes == [(24, 16, 8), (12, 8, 4), (6, 4, 2), (3, 2, 1)]

    xyz = torch.tensor([
        [-0.1, 0.2, -0.5],
        [0.05, 0.45, -0.15],
        [0.32, 0.78, 0.35],
        [0.5, 1.0, 0.7],
    ], dtype=torch.float32)
    rgb = torch.full((4, 3), 180, dtype=torch.uint8)

    captured_serialized = []
    hook = model.point_blocks[0].register_forward_pre_hook(lambda _m, args: captured_serialized.append(args[1]))
    with torch.no_grad():
        latent = model.encode([xyz], [rgb], [bounds])
    hook.remove()
    assert latent.shape == (1, cfg["latent_channels"], 3, 2, 1)

    ser = captured_serialized[0]
    idx0 = ser.orders[0].gather[:ser.valid_mask[0].sum().item()]
    expected_d2 = ((xyz[idx0, None] - xyz[idx0]) / shortest_edge).square().sum(-1)
    torch.testing.assert_close(ser.orders[0].sq_distances[0, :len(idx0), :len(idx0)], expected_d2, atol=1e-4, rtol=1e-4)

    views = _synthetic_views(bounds, size=(16, 16), num_cams=2)
    target = RenderTargets(xyz, rgb, model.sizes, bounds, views=views)
    assert [occ.shape for occ in target.occupied] == [(3, 2, 1), (6, 4, 2), (12, 8, 4), (24, 16, 8)]
    fine_coords = voxel_coordinates(normalize_xyz(xyz, bounds), shape)
    for level, occ in enumerate(reversed(target.occupied)):
        expected_occ = torch.zeros_like(occ)
        level_coords = fine_coords // (2 ** level)
        expected_occ[level_coords[:, 0], level_coords[:, 1], level_coords[:, 2]] = True
        assert torch.equal(occ, expected_occ)

    with torch.no_grad():
        model.splat_head.weight.zero_()
        model.splat_head.bias.zero_()
        coords = torch.tensor([[0, 0, 0], [5, 11, 6], [23, 15, 7]])
        selected = torch.zeros(1, *shape, dtype=torch.bool)
        selected[0, coords[:, 0], coords[:, 1], coords[:, 2]] = True
        gs_zero = model.decode(torch.zeros_like(latent), bounds[None], gt_occupancy=selected).gaussians[0]
        expected_centers = bounds[0] + (coords + 0.5) * edges
        torch.testing.assert_close(gs_zero.center[:, 0], expected_centers, atol=1e-6, rtol=1e-5)
        expected_scale = (0.05 + 0.70 * 0.5) * shortest_edge
        torch.testing.assert_close(gs_zero.scale, torch.full_like(gs_zero.scale, expected_scale.item()))

        bias_view = model.splat_head.bias.view(cfg["gaussians_per_voxel"], model.gaussian_channels)
        bias_view[0, :3] = -50.0
        bias_view[1, :3] = 50.0
        sat_decoded = model.decode(torch.zeros_like(latent), bounds[None], gt_occupancy=selected)
        sat_center = sat_decoded.gaussians[0].center
        assert (sat_center >= bounds[0] - 1e-6).all() and (sat_center <= bounds[1] + 1e-6).all()
        torch.testing.assert_close(sat_center[0, 0], bounds[0], atol=1e-5, rtol=0)
        torch.testing.assert_close(sat_center[-1, 1], bounds[1], atol=1e-5, rtol=0)

        owner_coords = coords[:, None]
        mapped_coords = voxel_coordinates(normalize_xyz(sat_center, bounds), shape)
        assert (mapped_coords - owner_coords).abs().max().item() <= 1

    model.train()
    latent_var = latent.detach().requires_grad_()
    decoded = model.decode(latent_var, bounds[None], gt_occupancy=target.occupied[-1][None])
    terms, metrics = reconstruction_terms(decoded, [target], cfg, training=True, backend="torch")
    loss = sum(cfg["loss_weights"][k] * v for k, v in terms.items())
    assert torch.isfinite(loss) and all(torch.isfinite(v) for v in metrics.values())
    loss.backward()
    assert latent_var.grad.isfinite().all() and latent_var.grad.abs().sum() > 0


def test_depth_loss_balances_foreground_classes_and_cancels_low_alpha_spike(monkeypatch):
    cfg = settings()
    model = PointCloudAutoencoder(cfg)
    views = _synthetic_views(size=(50, 1), num_cams=2, fill_depth=1.0)
    seg = views["seg"] = torch.tensor([0] * 60 + [1] * 35 + [2] * 2 + [3] * 2 + [4]).reshape(2, 1, 50)
    target = RenderTargets(torch.empty(0, 3), torch.empty(0, 3, dtype=torch.uint8), model.sizes, UNIT_BOUNDS, views)
    with torch.no_grad():
        outputs = model.decode(torch.zeros(1, cfg["latent_channels"], 1, 1, 1), UNIT_BOUNDS[None])

    log_errors = torch.tensor([0.5, 0.02, 0.04, 0.08, 0.16])
    log_offset = log_errors[seg].clone().detach().requires_grad_()
    pred_depth = views["depth"] * log_offset.exp()
    alpha = torch.ones_like(pred_depth)
    sem = torch.full((*seg.shape, 4), 0.25)
    monkeypatch.setattr(
        losses, "render_gaussians",
        lambda *args, **kwargs: RenderedViews(views["rgb"], pred_depth, sem, alpha),
    )

    terms, _ = reconstruction_terms(outputs, [target], cfg)
    beta = cfg["depth_smooth_l1_beta"]
    expected_full = (log_errors[1:] - 0.5 * beta).mean().item()
    assert terms["depth"].item() == pytest.approx(expected_full, rel=1e-5)
    (offset_grad,) = torch.autograd.grad(terms["depth"], log_offset)
    assert offset_grad[seg == 0].abs().sum().item() == 0.0
    for class_id in range(1, 5):
        assert offset_grad[seg == class_id].sum().item() == pytest.approx(0.25, rel=1e-5)

    # 仅保留 table(1) 与 object(4) 在 depth_mask 内，验证按可见前景类数重新归一化。
    views["depth_valid"][seg == 2] = False
    alpha_masked = torch.where(seg == 3, 5e-5, 1.0)
    log_offset2 = log_errors[seg].clone().detach().requires_grad_()
    pred_depth2 = views["depth"] * log_offset2.exp()
    monkeypatch.setattr(
        losses, "render_gaussians",
        lambda *args, **kwargs: RenderedViews(views["rgb"], pred_depth2, sem, alpha_masked),
    )
    terms_masked, _ = reconstruction_terms(outputs, [target], cfg)
    expected_masked = ((log_errors[1] - 0.5 * beta) + (log_errors[4] - 0.5 * beta)).item() * 0.5
    assert terms_masked["depth"].item() == pytest.approx(expected_masked, rel=1e-5)
    (masked_grad,) = torch.autograd.grad(terms_masked["depth"], log_offset2)
    for class_id, expected_sum in ((0, 0.0), (1, 0.5), (2, 0.0), (3, 0.0), (4, 0.5)):
        assert masked_grad[seg == class_id].sum().item() == pytest.approx(expected_sum, rel=1e-5)

    # 双高斯合成在低 alpha (2e-4) 与高 alpha (0.8) 下的梯度保持一致，不随 1/alpha 放大。
    single_views = _synthetic_views(size=(1, 1), num_cams=1, fill_depth=1.0, fill_seg=4)
    single_target = RenderTargets(
        torch.empty(0, 3), torch.empty(0, 3, dtype=torch.uint8), model.sizes, UNIT_BOUNDS, single_views,
    )
    z1, z2 = 1.0, 1.4
    grads = []
    for weight in (1e-4, 0.4):
        w1 = torch.full((1, 1, 1), weight, requires_grad=True)
        w2 = torch.full((1, 1, 1), weight, requires_grad=True)
        comp_alpha = w1 + w2
        comp_depth = (w1 * z1 + w2 * z2) / comp_alpha
        monkeypatch.setattr(
            losses, "render_gaussians",
            lambda *args, **kwargs: RenderedViews(single_views["rgb"], comp_depth, torch.full((1, 1, 1, 4), 0.25), comp_alpha),
        )
        comp_terms, _ = reconstruction_terms(outputs, [single_target], cfg)
        (g_w1,) = torch.autograd.grad(comp_terms["depth"], w1)
        grads.append(g_w1.item())
    mixed_depth = 0.5 * (z1 + z2)
    expected_w1_grad = (z1 - mixed_depth) / mixed_depth
    assert grads[0] == pytest.approx(expected_w1_grad, rel=1e-5)
    assert grads[1] == pytest.approx(expected_w1_grad, rel=1e-5)

    # 单高斯常深度下 alpha.detach() 不引入压低 alpha 的捷径梯度。
    const_alpha = torch.tensor([[[2e-4]]], requires_grad=True)
    const_depth = (const_alpha * 1.2) / const_alpha
    monkeypatch.setattr(
        losses, "render_gaussians",
        lambda *args, **kwargs: RenderedViews(single_views["rgb"], const_depth, torch.full((1, 1, 1, 4), 0.25), const_alpha),
    )
    const_terms, _ = reconstruction_terms(outputs, [single_target], cfg)
    (const_alpha_grad,) = torch.autograd.grad(const_terms["depth"], const_alpha)
    assert const_alpha_grad.item() == pytest.approx(0.0, abs=1e-7)


def test_seg_loss_preserves_gradients_at_saturated_alpha_and_low_prob(monkeypatch):
    eps = losses._SEG_PROB_FLOOR
    p_hi = torch.tensor([1e-3, 1e-6], requires_grad=True)
    torch.testing.assert_close(losses._safe_nll(p_hi), -p_hi.log(), rtol=0, atol=0)
    p_edge = torch.tensor([eps - 1e-9, eps, eps + 1e-9], dtype=torch.float64, requires_grad=True)
    nll_edge = losses._safe_nll(p_edge)
    assert nll_edge[0].item() == pytest.approx(-math.log(eps) + 1e-9 / eps, rel=1e-12, abs=1e-12)
    assert nll_edge[2].item() == pytest.approx(-math.log(eps + 1e-9), rel=1e-12, abs=1e-12)
    torch.testing.assert_close(
        losses._safe_nll(torch.tensor([eps - 1e-12, eps + 1e-12], dtype=torch.float64)),
        torch.full((2,), -math.log(eps), dtype=torch.float64),
        rtol=0, atol=2e-6,
    )
    (edge_grad,) = torch.autograd.grad(nll_edge.sum(), p_edge)
    torch.testing.assert_close(edge_grad, torch.full((3,), -1.0 / eps, dtype=torch.float64), rtol=1e-3, atol=0)

    cfg = settings()
    model = PointCloudAutoencoder(cfg)
    with torch.no_grad():
        outputs = model.decode(torch.zeros(1, cfg["latent_channels"], 1, 1, 1), UNIT_BOUNDS[None])

    # 背景像素在 alpha -> 1 及 alpha > 1 时均保留推动 alpha 下降的非零梯度。
    bg_views = _synthetic_views(size=(3, 1), num_cams=1, fill_seg=0)
    bg_views["depth_valid"].zero_()
    bg_target = RenderTargets(
        torch.empty(0, 3), torch.empty(0, 3, dtype=torch.uint8), model.sizes, UNIT_BOUNDS, bg_views,
    )
    alpha = torch.tensor([[[1.0 - 1e-7, 1.0, 1.0 + 1e-7]]], requires_grad=True)
    sem = torch.zeros(1, 1, 3, 4)
    monkeypatch.setattr(
        losses, "render_gaussians",
        lambda *args, **kwargs: RenderedViews(bg_views["rgb"], bg_views["depth"], sem, alpha),
    )
    bg_terms, _ = reconstruction_terms(outputs, [bg_target], cfg)
    assert torch.isfinite(bg_terms["seg"])
    (alpha_grad,) = torch.autograd.grad(bg_terms["seg"], alpha)
    expected_alpha_grad = torch.full_like(alpha, (1.0 / 3.0) / eps)
    torch.testing.assert_close(alpha_grad, expected_alpha_grad, rtol=1e-5, atol=1e-2)

    # 前景像素目标语义概率极低或为零时同样保留非零梯度。
    fg_views = _synthetic_views(size=(2, 1), num_cams=1, fill_seg=4)
    fg_target = RenderTargets(
        torch.empty(0, 3), torch.empty(0, 3, dtype=torch.uint8), model.sizes, UNIT_BOUNDS, fg_views,
    )
    fg_sem = torch.tensor([[[[0.5, 0.3, 0.2 - 1e-8, 1e-8], [0.5, 0.3, 0.2, 0.0]]]], requires_grad=True)
    fg_alpha = torch.full((1, 1, 2), 0.5)
    monkeypatch.setattr(
        losses, "render_gaussians",
        lambda *args, **kwargs: RenderedViews(fg_views["rgb"], fg_views["depth"], fg_sem, fg_alpha),
    )
    fg_terms, _ = reconstruction_terms(outputs, [fg_target], cfg)
    assert torch.isfinite(fg_terms["seg"])
    (sem_grad,) = torch.autograd.grad(fg_terms["seg"], fg_sem)
    torch.testing.assert_close(sem_grad[0, 0, :, 3], torch.full((2,), -0.5 / eps), rtol=1e-5, atol=1e-2)


def test_renderer_expected_depth_masks_low_alpha_on_both_backends(monkeypatch):
    acc = torch.tensor([0.0, 1e-4, 1e-4, 1.1e-4, 1.0], requires_grad=True)
    alpha = torch.tensor([0.0, 5e-7, 1e-6, 1.1e-6, 0.5], requires_grad=True)
    depth = renderer._expected_depth(acc, alpha)
    torch.testing.assert_close(depth[:3], torch.zeros(3), rtol=0, atol=0)
    torch.testing.assert_close(depth[3:], torch.tensor([100.0, 2.0]))
    grad_acc, grad_alpha = torch.autograd.grad(depth.sum(), (acc, alpha))
    assert torch.isfinite(grad_acc).all() and torch.isfinite(grad_alpha).all()
    assert (grad_acc[:3] == 0.0).all() and (grad_alpha[:3] == 0.0).all()
    assert grad_acc[3:].abs().min().item() > 0

    means = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 200.0]], requires_grad=True)
    opacity = torch.tensor([0.5, 5e-7], requires_grad=True)
    sh = torch.zeros(2, 1, 3)
    semantic = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    views = torch.eye(4)[None]

    def project(*args, **kwargs):
        centers = args[0]
        return (
            torch.tensor([0, 0], dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32),
            torch.ones(2, dtype=torch.int32),
            centers[:, :2],
            centers[:, 2],
            torch.ones(2, 3),
            None,
        )

    def intersect(*args, n_cameras, camera_ids, **kwargs):
        return None, torch.tensor([0, 1]), torch.tensor([0, 1])

    def rasterize(means2d, conics, features, opacities, *args, packed):
        pixels = (features * opacities[:, None]).reshape(1, 1, 2, 8)
        alphas = opacities.reshape(1, 1, 2, 1)
        return pixels, alphas

    monkeypatch.setitem(sys.modules, "gsplat", SimpleNamespace(
        fully_fused_projection=project,
        isect_tiles=intersect,
        isect_offset_encode=lambda *args: torch.zeros(1, 1, 1, dtype=torch.int32),
        rasterize_to_pixels=rasterize,
    ))
    gs_out = render_gaussians(
        means, torch.full((2, 3), 0.1), torch.zeros(2, 6), opacity, sh, semantic,
        views, torch.eye(3)[None], 2, 1, sh_degree=0, far_plane=300.0, backend="gsplat",
    )
    assert gs_out.depth[0, 0, 0].item() == pytest.approx(2.0)
    assert gs_out.depth[0, 0, 1].item() == 0.0
    low_means_grad, low_opacity_grad = torch.autograd.grad(gs_out.depth[0, 0, 1], (means, opacity), retain_graph=True)
    assert low_means_grad.abs().sum().item() == 0.0 and low_opacity_grad.abs().sum().item() == 0.0
    hi_means_grad, hi_opacity_grad = torch.autograd.grad(gs_out.depth[0, 0, 0], (means, opacity))
    assert hi_means_grad[0, 2].item() == pytest.approx(1.0)
    assert hi_means_grad[1].abs().sum().item() == 0.0 and hi_opacity_grad.abs().sum().item() == 0.0


def test_step_and_depth_loss_avoid_per_microbatch_syncs_and_check_finite_at_boundary(monkeypatch):
    from src.model.world3d.encoder_decoder.checks import skip_bounds_value_check, validate_bounds
    from src.training.world3d.encoder_decoder.engine import _materialize_metrics

    cfg = {**settings(), "random_background": False, "latent_noise_max": 0.0}
    model = PointCloudAutoencoder(cfg)
    xyz = torch.tensor([[0.1, 0.2, 0.3], [-0.2, 0.1, -0.1]])
    rgb = torch.full((2, 3), 120, dtype=torch.uint8)
    valid_views = _synthetic_views(UNIT_BOUNDS, size=(16, 16), num_cams=2)
    empty_depth_views = _synthetic_views(UNIT_BOUNDS, size=(16, 16), num_cams=2, fill_seg=0)
    empty_depth_views["depth_valid"].zero_()
    targets = [
        RenderTargets(xyz, rgb, model.sizes, UNIT_BOUNDS, views=valid_views),
        RenderTargets(xyz[:0], rgb[:0], model.sizes, UNIT_BOUNDS, views=empty_depth_views),
    ]

    # skip_bounds_value_check 在作用域内跳过值同步但仍保留形状/dtype 校验，退出后自动恢复。
    bad_value_bounds = torch.tensor([[[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]]])
    with pytest.raises(ValueError, match="上界必须大于下界"):
        validate_bounds(bad_value_bounds, 1)
    with pytest.raises(RuntimeError, match="exit check"), skip_bounds_value_check():
        validate_bounds(bad_value_bounds, 1)
        with pytest.raises(ValueError, match="浮点"):
            validate_bounds(torch.zeros((1, 2, 2)), 1)
        raise RuntimeError("exit check")
    with pytest.raises(ValueError, match="上界必须大于下界"):
        validate_bounds(bad_value_bounds, 1)

    syncs = {"any": 0, "item": 0, "tolist": 0, "isfinite": 0, "bool_index": 0}
    orig_any = torch.Tensor.any
    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist
    orig_isfinite = torch.isfinite
    orig_getitem = torch.Tensor.__getitem__

    def count_any(self, *args, **kwargs):
        syncs["any"] += 1
        return orig_any(self, *args, **kwargs)

    def count_item(self, *args, **kwargs):
        syncs["item"] += 1
        return orig_item(self, *args, **kwargs)

    def count_tolist(self, *args, **kwargs):
        syncs["tolist"] += 1
        return orig_tolist(self, *args, **kwargs)

    def count_isfinite(tensor, *args, **kwargs):
        syncs["isfinite"] += 1
        return orig_isfinite(tensor, *args, **kwargs)

    def count_getitem(self, key):
        if isinstance(key, torch.Tensor) and key.dtype == torch.bool:
            syncs["bool_index"] += 1
        return orig_getitem(self, key)

    with monkeypatch.context() as patch, skip_bounds_value_check():
        patch.setattr(torch.Tensor, "any", count_any)
        patch.setattr(torch.Tensor, "item", count_item)
        patch.setattr(torch.Tensor, "tolist", count_tolist)
        patch.setattr(torch, "isfinite", count_isfinite)
        patch.setattr(torch.Tensor, "__getitem__", count_getitem)
        # 替身 render_gaussians 模拟 CUDA gsplat 无同步前向；_rasterize_torch 的 CPU 排序上限统计不在 CUDA 路径中。
        patch.setattr(
            losses, "render_gaussians",
            lambda center, scale, rotation, opacity, color, semantic, viewmats, ks, w, h, **_kw: RenderedViews(
                torch.full((len(viewmats), h, w, 3), 0.4, device=center.device) + center.sum() * 0.0,
                torch.full((len(viewmats), h, w), 1.5, device=center.device) + scale.sum() * 0.0,
                torch.full((len(viewmats), h, w, semantic.shape[-1]), 0.25, device=center.device) + semantic.sum() * 0.0,
                torch.full((len(viewmats), h, w), 0.8, device=center.device) + opacity.sum() * 0.0,
            ),
        )
        train_report = _step(model, targets, cfg, sample_weight=1.0)
        eval_report = _step(model, targets, cfg)

    # 每个变长解码只读取一次各帧的体素数，两份增强加一次验证。
    assert syncs == {"any": 0, "item": 0, "tolist": 3, "isfinite": 0, "bool_index": 0}
    assert all(isinstance(value, torch.Tensor) and value.ndim == 0 and not value.requires_grad
               for value in (*train_report.values(), *eval_report.values()))

    totals = {}
    _accumulate(totals, train_report, 2)
    syncs["tolist"] = 0
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "tolist", count_tolist)
        materialized = _materialize_metrics(totals)
    assert syncs["tolist"] == 1
    assert math.isfinite(materialized["total"]) and math.isfinite(materialized["consistency"])

    with pytest.raises(RuntimeError, match="非有限值"):
        _materialize_metrics({"total": torch.tensor(float("nan")), "consistency": torch.tensor(0.0)})
    with pytest.raises(FloatingPointError, match="一致性损失出现非有限值"):
        _materialize_metrics({"total": torch.tensor(float("inf")), "consistency": torch.tensor(float("nan"))})


def test_encoder_decoder_compile_decode_dynamic_and_ema_compilation(tmp_path, monkeypatch):
    from src.training import compile as compile_mod
    from src.training.world3d.encoder_decoder import engine

    data = tmp_path / "episodes"
    data.mkdir()
    archive = load_config()["storage"]["numeric_export"]
    bounds = [[0., 0., 0.], [1., 1., 1.]]
    for episode in range(2):
        _write_multiview_archive(data / f"{episode}.h5", archive, bounds, frames=2, size=(16, 16))

    compile_records = []
    seen_profiles = []
    orig_step = engine._step

    def spy_compile(fn, *, dynamic=None):
        compile_records.append((getattr(getattr(fn, "__self__", None), "training", None), dynamic))
        return fn

    def spy_step(*args, **kwargs):
        if kwargs.get("sample_weight") is not None:
            seen_profiles.append(args[3] if len(args) > 3 else kwargs.get("profile"))
        return orig_step(*args, **kwargs)

    monkeypatch.setattr(compile_mod, "compile_callable", spy_compile)
    monkeypatch.setattr(engine, "resolve_compile", lambda *_args: True)
    monkeypatch.setattr(engine, "_step", spy_step)

    cfg = {**settings(), "data": str(data), "device": "cpu", "epochs": 1, "max_steps": 1,
           "ema_decay": 0.9, "num_workers": 0, "output": str(tmp_path / "compiled-ema")}
    result = train(cfg)
    assert result["compiled"] is True
    assert compile_records == [(True, True), (False, True)]
    assert seen_profiles and all(item is not None for item in seen_profiles)
    # CUDA 训练路径向 _step 传入 profile=None 以消除每微批 torch.cuda.synchronize，CPU 路径仍保留计时。
    source = Path(engine.__file__).read_text(encoding="utf-8")
    assert 'step_profile = None if device.type == "cuda" else profile' in source



def test_packed_gaussian_grid_equivalence_and_opacity_loss():
    torch.manual_seed(0)
    cfg = {**settings(), "grid_size": [8, 8, 8], "latent_channels": 16}
    model = PointCloudAutoencoder(cfg)
    latent = torch.randn(3, 16, 1, 1, 1)
    bounds = torch.tensor([
        [[0.0, 0.0, 0.0], [0.8, 0.4, 0.4]],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        [[-0.2, -0.2, 0.0], [0.4, 0.6, 0.8]],
    ])
    # 第 0 帧非空，第 1 帧全空，第 2 帧非空且具备不同的各向异性体素边长比。
    selected = torch.zeros(3, 8, 8, 8, dtype=torch.bool)
    selected[0, 1, 2, 3] = True
    selected[0, 4, 5, 6] = True
    selected[2, 0, 0, 1] = True

    unpacked = model.decode(latent, bounds, gt_occupancy=selected, packed_gaussians=False)
    packed = model.decode(latent, bounds, gt_occupancy=selected, packed_gaussians=True)
    assert isinstance(packed.gaussians, encoder_model.PackedGaussianGrid)
    split = packed.gaussians.split(3)
    assert len(split) == 3
    for ref, got in zip(unpacked.gaussians, split, strict=True):
        for name in ("center", "scale", "rotation", "opacity", "color", "semantic", "opacity_logits", "world_stretch"):
            a, b = getattr(ref, name), getattr(got, name)
            if a is None:
                assert b is None
            else:
                torch.testing.assert_close(a, b, rtol=0, atol=0)

    # 校验 _packed_opacity_bound_loss 与逐帧平均损失的标量值和梯度完全等价。
    logits_packed = packed.gaussians.field.opacity_logits.detach().requires_grad_()
    logits_ref = tuple(item.opacity_logits.detach().requires_grad_() for item in unpacked.gaussians)
    packed_copy = encoder_model.PackedGaussianGrid(
        replace(packed.gaussians.field, opacity_logits=logits_packed), packed.gaussians.frame_indices,
    )
    loss_packed = losses._packed_opacity_bound_loss(packed_copy, cfg["opacity_bounds"], 3)
    loss_ref = torch.stack([losses._opacity_bound_loss(item, cfg["opacity_bounds"]) for item in logits_ref]).mean()
    torch.testing.assert_close(loss_packed, loss_ref, rtol=1e-6, atol=1e-6)
    loss_packed.backward()
    loss_ref.backward()
    grad_ref = torch.cat([item.grad for item in logits_ref])
    torch.testing.assert_close(logits_packed.grad, grad_ref, rtol=1e-6, atol=1e-6)

    # model.render 应直接接受 PackedGaussianGrid。
    viewmat = torch.eye(4).unsqueeze(0)
    intrinsic = torch.tensor([[[8.0, 0.0, 4.0], [0.0, 8.0, 4.0], [0.0, 0.0, 1.0]]])
    rendered_packed = model.render(packed, viewmat, intrinsic, 8, 8, item=0, backend="torch")
    rendered_ref = model.render(unpacked, viewmat, intrinsic, 8, 8, item=0, backend="torch")
    torch.testing.assert_close(rendered_packed.rgb, rendered_ref.rgb, rtol=0, atol=0)
    torch.testing.assert_close(rendered_packed.alpha, rendered_ref.alpha, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_packed_world_covariance_outputs_and_gradients(device):
    from src.model.world3d.encoder_decoder.checks import supports_triton_cuda

    if device == "cuda" and (not torch.cuda.is_available() or not supports_triton_cuda(torch.device(device))):
        pytest.skip("需要支持 Triton 的 CUDA 设备")
    torch.manual_seed(13)
    rotation = encoder_model.orthonormalize_6d(torch.randn(257, 6, device=device)).requires_grad_()
    scale, stretch = [(0.1 + torch.rand(257, 3, device=device)).requires_grad_() for _ in range(2)]
    grad = torch.randn_like(rotation)
    expected = renderer._world_covariance_packed(scale, rotation, stretch, True, "torch")
    actual = renderer._world_covariance_packed(scale, rotation, stretch, True, "triton")
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    inputs = (scale, rotation, stretch)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, grad),
                               torch.autograd.grad(expected, inputs, grad), rtol=2e-5, atol=2e-6)


def test_render_gaussian_group_and_packed_frames_with_mock_gsplat(monkeypatch):
    def make_field(count, *, sem_index=0):
        center = torch.zeros(count, 1, 3)
        scale = torch.full((count, 1, 3), 0.1)
        rotation = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]]).expand(count, 1, 6).clone()
        opacity = torch.full((count, 1), 0.6)
        color = torch.zeros(count, 1, 4, 3)
        semantic = torch.zeros(count, 1, 4)
        if count:
            semantic[:, :, sem_index] = 1.0
        return encoder_model.GaussianGrid(center, scale, rotation, opacity, color, semantic, rotation_orthonormal=True)

    observed = {}

    def fake_project(means, covars, quats, scales, viewmats, Ks, width, height, **_kw):
        if means.ndim == 2:
            # render_packed_gaussian_frames 路径：共享二维高斯数组与拼接相机。
            cams = len(viewmats)
            gids = torch.arange(len(means)).repeat(cams)
            cids = torch.arange(cams).repeat_interleave(len(means))
            radii = torch.ones((len(gids), 2), dtype=torch.int32)
            means2d = torch.zeros(len(gids), 2)
            depths = torch.ones(len(gids))
            conics = torch.zeros(len(gids), 3)
            observed["packed_call"] = (len(means), cams, gids.clone(), cids.clone())
            return cids, gids, radii, means2d, depths, conics, None
        # render_gaussian_group 路径：批三维高斯数组。
        batch, slots = means.shape[:2]
        cams = viewmats.shape[1]
        b_ids = torch.arange(batch).repeat_interleave(cams * slots)
        c_ids = torch.arange(cams).repeat_interleave(slots).repeat(batch)
        g_ids = torch.arange(slots).repeat(batch * cams)
        radii = torch.ones((len(g_ids), 2), dtype=torch.int32)
        return b_ids, c_ids, g_ids, radii, torch.zeros(len(g_ids), 2), torch.ones(len(g_ids)), torch.zeros(len(g_ids), 3), None

    def fake_isect_tiles(means2d, radii, depths, tile_size, tw, th, *, packed, n_images, image_ids, gaussian_ids):
        keep = radii[:, 0] > 0
        observed.setdefault("kept_pairs", []).append((image_ids[keep].tolist(), gaussian_ids[keep].tolist()))
        return radii, image_ids[keep], keep.nonzero(as_tuple=True)[0]

    def fake_offsets(images, n_images, tw, th):
        return images, n_images

    def fake_rasterize(means2d, conics, channels, opacity, width, height, tile_size, offsets, flatten_ids, *, packed):
        images, n_images = offsets
        pixels = torch.zeros(n_images, channels.shape[-1]).index_add(
            0, images, channels[flatten_ids] * opacity[flatten_ids, None],
        )
        alpha = torch.zeros(n_images, 1).index_add(0, images, opacity[flatten_ids, None])
        return (pixels[:, None, None].expand(-1, height, width, -1).contiguous(),
                alpha[:, None, None].expand(-1, height, width, -1).contiguous())

    fake_gsplat = SimpleNamespace(
        fully_fused_projection=fake_project,
        isect_tiles=fake_isect_tiles,
        isect_offset_encode=fake_offsets,
        rasterize_to_pixels=fake_rasterize,
    )
    monkeypatch.setitem(sys.modules, "gsplat", fake_gsplat)

    # 1) render_packed_gaussian_frames：跨帧配对的 radii 须清零，并按分辨率分组且还原原帧序。
    field_all = make_field(3, sem_index=0)
    field_all.semantic[2, 0] = torch.tensor([0.0, 0.0, 1.0, 0.0])
    packed = encoder_model.PackedGaussianGrid(field_all, torch.tensor([0, 0, 2], dtype=torch.long))
    eye = torch.eye(4)
    intrinsic = torch.tensor([[8.0, 0.0, 4.0], [0.0, 8.0, 4.0], [0.0, 0.0, 1.0]])
    cameras = [
        (eye.repeat(2, 1, 1), intrinsic.repeat(2, 1, 1), 2, 2),
        (eye.repeat(1, 1, 1), intrinsic.repeat(1, 1, 1), 1, 1),
        (eye.repeat(1, 1, 1), intrinsic.repeat(1, 1, 1), 2, 2),
    ]
    out = renderer.render_packed_gaussian_frames(packed, cameras, sh_degree=1, near_plane=0.01, far_plane=3.0)
    assert [tuple(item.rgb.shape[:3]) for item in out] == [(2, 2, 2), (1, 1, 1), (1, 2, 2)]
    # 第 0 帧 2 台相机应各仅匹配高斯 0,1；第 2 帧 1 台相机仅匹配高斯 2。
    assert observed["kept_pairs"][0] == ([0, 0, 1, 1, 2], [0, 1, 0, 1, 2])
    # 第 1 帧无高斯，输出应全零。
    assert out[1].alpha.count_nonzero().item() == 0
    torch.testing.assert_close(out[2].semantic[0, 0, 0], torch.tensor([0.0, 0.0, 0.6, 0.0]))

    mixed = [(cameras[0], cameras[1]), (cameras[1],), (cameras[2],)]
    out = renderer.render_packed_gaussian_frames(packed, mixed, sh_degree=1, near_plane=0.01, far_plane=3.0)
    assert [tuple(view.rgb.shape[:3] for view in frame) for frame in out] == [
        ((2, 2, 2), (1, 1, 1)), ((1, 1, 1),), ((1, 2, 2),),
    ]
    torch.testing.assert_close(out[0][1].alpha[0, 0, 0], torch.tensor(1.2))
    assert not out[1][0].alpha.any()

    # 2) render_gaussian_group：保留空帧零梯度路径并还原各帧相机数。
    fields = [make_field(1, sem_index=0), make_field(0), make_field(1, sem_index=2)]
    inputs = [tuple(val.requires_grad_() for val in (f.center, f.scale, f.rotation, f.opacity, f.color, f.semantic))
              for f in fields]
    views = [{"viewmat": eye.repeat(2, 1, 1), "K": intrinsic.repeat(2, 1, 1)},
             {"viewmat": eye.repeat(1, 1, 1), "K": intrinsic.repeat(1, 1, 1)},
             {"viewmat": eye.repeat(1, 1, 1), "K": intrinsic.repeat(1, 1, 1)}]
    grouped = renderer.render_gaussian_group(fields, views, 1, 1, sh_degree=1, near_plane=0.01, far_plane=3.0)
    assert [len(item.rgb) for item in grouped] == [2, 1, 1]
    assert grouped[1].alpha.count_nonzero().item() == 0
    empty_grads = torch.autograd.grad(
        grouped[1].rgb.sum() + grouped[1].depth.sum() + grouped[1].semantic.sum() + grouped[1].alpha.sum(),
        (*inputs[1], *inputs[0], *inputs[2]), allow_unused=True,
    )
    assert all(g.count_nonzero().item() == 0 for g in empty_grads[:6])
    assert all(g is None for g in empty_grads[6:])

    # 3) reconstruction_terms(rendered_views=...) 校验长度并在传入后不重复调用 render_gaussians。
    cfg = {**settings(), "grid_size": [8, 8, 8], "latent_channels": 16}
    model = PointCloudAutoencoder(cfg)
    bounds = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]])
    decoded = model.decode(torch.zeros(1, 16, 1, 1, 1), bounds)
    target = RenderTargets(
        torch.tensor([[0.5, 0.5, 0.5]]),
        torch.full((1, 3), 128, dtype=torch.uint8),
        model.sizes,
        bounds[0],
        views={
            "rgb": torch.zeros(1, 2, 2, 3),
            "depth": torch.ones(1, 2, 2),
            "depth_valid": torch.ones(1, 2, 2, dtype=torch.bool),
            "seg": torch.ones(1, 2, 2, dtype=torch.long),
            "viewmat": eye.unsqueeze(0),
            "K": intrinsic.unsqueeze(0),
        },
    )
    with pytest.raises(ValueError, match="一一对应"):
        reconstruction_terms(decoded, [target], cfg, rendered_views=[])
    pre = [RenderedViews(torch.full((1, 2, 2, 3), 0.2), torch.ones(1, 2, 2),
                         torch.full((1, 2, 2, 4), 0.25), torch.full((1, 2, 2), 0.5))]
    monkeypatch.setattr(losses, "render_gaussians", lambda *_a, **_kw: pytest.fail("不应重复调用 render_gaussians"))
    totals, _metrics = reconstruction_terms(decoded, [target], cfg, rendered_views=pre)
    assert math.isfinite(float(totals["rgb"]))

    # 每帧按真实像素归约，大图中的四个像素不能与小图的一个像素等权。
    small = {key: value[:, :1, :1] if key in ("rgb", "depth", "depth_valid", "seg") else value
             for key, value in target.views.items()}
    target.views = (target.views, small)
    rgb = torch.full((1, 1, 1, 3), 0.7, requires_grad=True)
    other = RenderedViews(rgb, torch.ones(1, 1, 1), torch.full((1, 1, 1, 4), 0.25), torch.full((1, 1, 1), 0.5))
    totals, _ = reconstruction_terms(decoded, [target], {**cfg, "ssim_weight": 0}, rendered_views=[(*pre, other)])
    torch.testing.assert_close(totals["rgb"], torch.tensor((4 * 0.2 + 0.7) / 5))
    torch.testing.assert_close(torch.autograd.grad(totals["rgb"], rgb)[0], torch.full_like(rgb, 1 / 15))


def test_native_torch_raster_tiles_match_full_image_and_gradients(monkeypatch):
    center = torch.tensor([[[-0.18, 0.02, 1.2]], [[0.16, -0.08, 1.3]]], requires_grad=True)
    scale = torch.tensor([[[0.08, 0.03, 0.05]], [[0.07, 0.04, 0.06]]], requires_grad=True)
    rotation = torch.tensor([[[0.8, 0.6, 0, -0.6, 0.8, 0]]]).expand(2, 1, 6)
    opacity = torch.tensor([[0.6], [0.8]], requires_grad=True)
    color = torch.zeros(2, 1, 1, 3, requires_grad=True)
    semantic = torch.ones(2, 1, 4) / 4
    view = torch.eye(4)[None]
    K = torch.tensor([[[40., 0., 17.], [0., 40., 13.], [0., 0., 1.]]])

    def run(tile):
        monkeypatch.setattr(renderer, "_TORCH_RASTER_TILE", tile)
        result = render_gaussians(center, scale, rotation, opacity, color, semantic, view, K, 34, 26,
                                  sh_degree=0, backend="torch", all_active=True, rotation_orthonormal=True)
        outputs = (result.rgb, result.alpha, result.depth, result.semantic)
        grads = torch.autograd.grad(sum(value.sum() for value in outputs), (center, scale, opacity, color))
        return outputs, grads

    torch.testing.assert_close(run(8), run(64), rtol=5e-5, atol=2e-5)


def test_triton_and_cuda_backends_fallback_safely_on_cpu(tmp_path):
    from src.model.world3d.encoder_decoder.checks import supports_triton_cuda

    assert supports_triton_cuda(torch.device("cpu")) is False
    base = {**settings(), "grid_size": [8, 8, 8], "latent_channels": 16}
    accel = {**base, "sparse_depthwise_backend": "triton", "dense_depthwise_backend": "triton", "point_qk_backend": "triton",
             "gaussian_feature_backend": "triton", "ssim_backend": "cuda"}
    torch.manual_seed(7)
    ref_model = PointCloudAutoencoder(base)
    accel_model = PointCloudAutoencoder(accel)
    accel_model.load_state_dict(ref_model.state_dict())
    xyz = [torch.rand(24, 3)]
    rgb = [torch.randint(0, 256, (24, 3), dtype=torch.uint8)]
    bounds = [torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])]
    torch.testing.assert_close(accel_model.encode(xyz, rgb, bounds), ref_model.encode(xyz, rgb, bounds), rtol=0, atol=0)
    pred, gt = torch.rand(2, 16, 16, 3), torch.rand(2, 16, 16, 3)
    torch.testing.assert_close(losses.ssim_loss(pred, gt, backend="cuda"),
                               losses.ssim_loss(pred, gt, backend="torch"), rtol=0, atol=0)

    # 续训契约允许变更上述运行时加速与验证预取参数。
    data = tmp_path / "episodes"
    data.mkdir()
    archive = load_config()["storage"]["numeric_export"]
    for episode in range(2):
        _write_multiview_archive(data / f"{episode}.h5", archive, [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], frames=2, size=(16, 16))
    run_cfg = {**base, "data": str(data), "output": str(tmp_path / "resume-runtime"),
               "device": "cpu", "epochs": 2, "max_steps": 1, "num_workers": 0}
    train(run_cfg)
    resumed = train({**run_cfg, "packed_gaussians": True, "validation_num_workers": 0, "prefetch_validation": True,
                     "ssim_backend": "cuda", "sparse_depthwise_backend": "triton", "dense_depthwise_backend": "triton",
                     "point_qk_backend": "triton", "gaussian_feature_backend": "triton", "max_steps": 2},
                    resume="latest")
    assert resumed["step"] == 2


def test_multiresolution_rendering_reuses_world_covariance(monkeypatch):
    center = torch.tensor([[[-0.12, 0.04, 1.15]], [[0.14, -0.06, 1.25]]], requires_grad=True)
    scale = torch.tensor([[[0.08, 0.04, 0.05]], [[0.07, 0.05, 0.06]]], requires_grad=True)
    rotation = encoder_model.orthonormalize_6d(
        torch.tensor([[[0.9, 0.4, 0.1, -0.3, 0.8, 0.2]], [[0.7, -0.5, 0.2, 0.5, 0.6, -0.1]]])
    ).requires_grad_()
    opacity = torch.tensor([[0.65], [0.75]], requires_grad=True)
    color = torch.zeros(2, 1, 4, 3, requires_grad=True)
    semantic = torch.tensor([[[0.5, 0.2, 0.2, 0.1]], [[0.1, 0.5, 0.3, 0.1]]], requires_grad=True)
    stretch = torch.tensor([[[1.6, 1.0, 1.2]], [[1.6, 1.0, 1.2]]])
    field = encoder_model.GaussianGrid(center, scale, rotation, opacity, color, semantic,
                                       rotation_orthonormal=True, world_stretch=stretch)
    eye = torch.eye(4)[None]
    k_small = torch.tensor([[[18., 0., 6.], [0., 18., 5.], [0., 0., 1.]]])
    k_wide = torch.tensor([[[20., 0., 8.], [0., 18., 5.], [0., 0., 1.]]])
    groups = (
        {"rgb": torch.zeros(1, 10, 12, 3), "viewmat": eye, "K": k_small},
        {"rgb": torch.zeros(1, 10, 16, 3), "viewmat": eye, "K": k_wide},
    )

    # 1) torch 后端跨分辨率组只计算一次 world_covariance，输出和梯度与逐组渲染完全一致。
    cov_calls = 0
    orig_world_cov = renderer.world_covariance

    def spy_world_cov(*args, **kwargs):
        nonlocal cov_calls
        cov_calls += 1
        return orig_world_cov(*args, **kwargs)

    monkeypatch.setattr(renderer, "world_covariance", spy_world_cov)
    reused = renderer.render_gaussian_views(field, groups, sh_degree=1, near_plane=0.01, far_plane=3.0, backend="torch")
    assert cov_calls == 1
    inputs = (center, scale, rotation, opacity, color, semantic)
    reused_grads = torch.autograd.grad(
        sum(v.rgb.sum() + v.depth.sum() + v.semantic.sum() + v.alpha.sum() for v in reused), inputs,
    )

    cov_calls = 0
    expected = tuple(render_gaussians(
        field.center, field.scale, field.rotation, field.opacity, field.color, field.semantic,
        group["viewmat"], group["K"], group["rgb"].shape[2], group["rgb"].shape[1],
        sh_degree=1, near_plane=0.01, far_plane=3.0, backend="torch",
        all_active=True, rotation_orthonormal=True, world_stretch=field.world_stretch,
    ) for group in groups)
    assert cov_calls == 2
    expected_grads = torch.autograd.grad(
        sum(v.rgb.sum() + v.depth.sum() + v.semantic.sum() + v.alpha.sum() for v in expected), inputs,
    )
    for actual_view, ref_view in zip(reused, expected, strict=True):
        torch.testing.assert_close((actual_view.rgb, actual_view.depth, actual_view.semantic, actual_view.alpha),
                                   (ref_view.rgb, ref_view.depth, ref_view.semantic, ref_view.alpha), rtol=0, atol=0)
    torch.testing.assert_close(reused_grads, expected_grads, rtol=1e-6, atol=1e-6)

    # 2) render_packed_gaussian_frames 跨分辨率组只计算一次 _world_covariance_packed。
    def fake_project(means, covars, quats, scales, viewmats, Ks, width, height, **_kw):
        cams = len(viewmats)
        gids = torch.arange(len(means)).repeat(cams)
        cids = torch.arange(cams).repeat_interleave(len(means))
        radii = torch.ones((len(gids), 2), dtype=torch.int32)
        conics = covars[gids, :3]
        return cids, gids, radii, torch.zeros(len(gids), 2), torch.ones(len(gids)), conics, None

    def fake_tiles(means2d, radii, depths, tile_size, tw, th, *, packed, n_images, image_ids, gaussian_ids):
        keep = radii[:, 0] > 0
        return radii, image_ids[keep], keep.nonzero(as_tuple=True)[0]

    def fake_raster(means2d, conics, channels, opacity_v, width, height, tile_size, offsets, flatten_ids, *, packed):
        images, n_images = offsets
        weight = (opacity_v[flatten_ids] + conics[flatten_ids].sum(dim=-1) * 0.01)[:, None]
        pixels = torch.zeros(n_images, channels.shape[-1]).index_add(0, images, channels[flatten_ids] * weight)
        alpha = torch.zeros(n_images, 1).index_add(0, images, opacity_v[flatten_ids, None])
        return (pixels[:, None, None].expand(-1, height, width, -1).contiguous(),
                alpha[:, None, None].expand(-1, height, width, -1).contiguous())

    fake_gsplat = SimpleNamespace(
        fully_fused_projection=fake_project, isect_tiles=fake_tiles,
        isect_offset_encode=lambda images, n, tw, th: (images, n), rasterize_to_pixels=fake_raster,
    )
    monkeypatch.setitem(sys.modules, "gsplat", fake_gsplat)
    packed_calls = 0
    orig_packed = renderer._world_covariance_packed

    def spy_packed(*args, **kwargs):
        nonlocal packed_calls
        packed_calls += 1
        return orig_packed(*args, **kwargs)

    monkeypatch.setattr(renderer, "_world_covariance_packed", spy_packed)
    packed = encoder_model.PackedGaussianGrid(field, torch.tensor([0, 0], dtype=torch.long))
    cameras = [((eye, k_small, 2, 2), (eye, k_wide, 3, 2))]
    packed_out = renderer.render_packed_gaussian_frames(packed, cameras, sh_degree=1, near_plane=0.01, far_plane=3.0)
    assert packed_calls == 1
    assert [tuple(view.rgb.shape[:3]) for view in packed_out[0]] == [(1, 2, 2), (1, 3, 2)]
    scale_grad, = torch.autograd.grad(sum(view.rgb.sum() for view in packed_out[0]), (scale,))
    assert scale_grad.abs().sum().item() > 0


def test_step_based_loss_curriculum_and_grid_schedule():
    from src.model.world3d.encoder_decoder.losses import predicted_grid_probability

    cfg = settings()
    grid_cfg = {**cfg["gs_grid_schedule"], "warmup_steps": 2, "full_prediction_steps": 6}
    assert [predicted_grid_probability(grid_cfg, step, 1000) for step in (0, 2, 4, 6, 10)] == pytest.approx(
        [0.0, 0.0, 0.5, 1.0, 1.0])
    partial_grid = {**cfg["gs_grid_schedule"], "warmup_steps": 5, "full_prediction_steps": None}
    assert [predicted_grid_probability(partial_grid, step, 100) for step in (5, 22.5, 40)] == pytest.approx(
        [0.0, 0.5, 1.0])

    ramp_cfg = {**cfg, "loss_curriculum": {**cfg["loss_curriculum"], "ramp_steps": 4}}
    start_w = scheduled_loss_weights(ramp_cfg, 0, 1000)
    mid_w = scheduled_loss_weights(ramp_cfg, 2, 1000)
    end_w = scheduled_loss_weights(ramp_cfg, 4, 1000)
    assert start_w["rgb"] == pytest.approx(ramp_cfg["loss_weights"]["rgb"] * ramp_cfg["loss_curriculum"]["start_scales"]["rgb"])
    assert mid_w["rgb"] == pytest.approx(ramp_cfg["loss_weights"]["rgb"] * (0.5 * (1.0 + ramp_cfg["loss_curriculum"]["start_scales"]["rgb"])))
    assert end_w["rgb"] == pytest.approx(ramp_cfg["loss_weights"]["rgb"])
    off_cfg = {**cfg, "loss_curriculum": {**cfg["loss_curriculum"], "ramp_steps": 0}}
    assert scheduled_loss_weights(off_cfg, 0, 1000)["rgb"] == pytest.approx(off_cfg["loss_weights"]["rgb"])


def test_encoder_decoder_step_budget_archive_and_exact_resume(tmp_path):
    data = tmp_path / "episodes"
    data.mkdir()
    archive = load_config()["storage"]["numeric_export"]
    bounds = [[0., 0., 0.], [1., .75, .625]]
    for episode in range(2):
        _write_multiview_archive(data / f"{episode}.h5", archive, bounds, frames=2, size=(16, 16), seed=episode)
    cfg = {
        **settings(),
        "data": str(data),
        "device": "cpu",
        "epochs": None,
        "total_steps": 5,
        "warmup_steps": 2,
        "min_lr_ratio": 0.1,
        "validate_every": 2,
        "checkpoint_every_epochs": 0,
        "checkpoint_every_steps": 2,
        "latent_channels": 16,
        "gs_grid_schedule": {
            "warmup_fraction": 0.1,
            "full_prediction_fraction": 0.4,
            "warmup_steps": 1,
            "full_prediction_steps": 3,
        },
        "loss_curriculum": {
            **settings()["loss_curriculum"],
            "ramp_steps": 4,
        },
        "output": str(tmp_path / "step-resumed"),
    }
    first = train({**cfg, "max_steps": 3})
    assert first["step"] == 3
    run_dir = Path(cfg["output"])
    assert sorted(p.name for p in run_dir.glob("step_*.pt")) == ["step_000002.pt"]
    assert not list(run_dir.glob("epoch_*.pt"))

    # 精确续训至 total_steps=5，并与不中断训练比特级对齐。
    continued = train({**cfg, "max_steps": 0}, resume="latest")
    baseline = train({**cfg, "max_steps": 0, "output": str(tmp_path / "step-baseline")})
    assert continued["step"] == baseline["step"] == 5
    assert sorted(p.name for p in run_dir.glob("step_*.pt")) == ["step_000002.pt", "step_000004.pt", "step_000005.pt"]
    assert not list(run_dir.glob("epoch_*.pt"))
    left = torch.load(continued["checkpoint"], weights_only=True)
    right = torch.load(baseline["checkpoint"], weights_only=True)
    assert all(torch.equal(t, right["model"][k]) for k, t in left["model"].items())
    assert all(torch.equal(t, right["online_model"][k]) for k, t in left["online_model"].items())
    assert left["scheduler"] == right["scheduler"]
    expected_lr = cfg["learning_rate"] * cfg["min_lr_ratio"]
    assert left["scheduler"]["_last_lr"] == pytest.approx(
        [expected_lr] * len(left["optimizer"]["param_groups"])
    )
    logs = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["step"] for row in logs] == [2, 3, 4, 5]
    assert logs[-1].get("partial", False) is False
    assert all(row.get("partial") is True for row in logs[:-1])
    assert logs[-1]["predicted_grid_probability"] == pytest.approx(1.0)
