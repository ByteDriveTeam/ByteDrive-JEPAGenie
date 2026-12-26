"""验证 3DWS 连续缓存、容量回退和点云预取的读取契约。

模块: tests/world3d/test_training_io.py
依赖: pytest, h5py, numpy, torch, config, data, src.training
读取配置: world3d_encoder_decoder, storage.numeric_export
对外接口: —
"""

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import multiprocessing
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from config import load_config
from data import ArrayArchiveWriter
from data.world3d import CloudFrames
from data.world3d import latent_pack
from data.world3d.latent_windows import LatentWindows, load_manifest, publish_manifest
from data.world3d.point_clouds import cloud_episodes
from src.training.world3d.encoder_decoder.cloud_batches import CloudOrder, cloud_loader
from src.training.world3d.world_model import latent_residency
from src.training.world3d.world_model import rollout as rollout_module
from src.training.world3d.world_model.stream import Chunk


@pytest.fixture
def manifest(tmp_path):
    encoder = {"latent_channels": 4, "grid_size": [1, 1, 1]}
    entries = []
    for number in range(3):
        path = tmp_path / f"{number}.h5"
        frames = 60 if number == 1 else 26 + number
        runs = [(0, 18), (28, 18)] if number == 1 else [(0, frames - 8)]
        starts = [(first + offset, length - offset) for first, length in runs for offset in range(length)]
        with h5py.File(path, "w") as source:
            source.attrs["identity"] = str(number)
            source["frame_index"] = np.arange(frames)
            source["windows"] = [(start, min(16, length)) for start, length in starts]
            values = np.arange(frames * 4, dtype=np.float32).reshape(frames, 4, 1, 1, 1) + number * 1000
            source.create_dataset("latents", data=values, chunks=(1, 4, 1, 1, 1), compression="lzf")
            source["conditions"] = np.arange(frames * 14, dtype=np.float32).reshape(frames, 2, 7) + number * 1000
        entries.append({"shard": str(number), "identity": ["cloth", str(number)], "file": path.name,
                        "windows": [sum(length >= total for _, length in starts) for total in (1, 1, 8, 16)]})
    return load_manifest(publish_manifest(tmp_path, encoder, entries))


def test_concurrent_pack_and_read_equivalence_without_opening_shards(manifest, monkeypatch):
    path, info = manifest
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as workers:
        built = list(workers.map(latent_pack.ensure_pack, (path, path), (info, info)))
    directory = built[0][0]
    assert all(pack == directory for pack, _ in built)
    assert sorted(reused for _, reused in built) == [False, True]
    split = info["episodes"][1:]
    with LatentWindows(path.parent, split, 4, (4, 1, 1, 1)) as legacy:
        expected = [legacy[index] for index in range(len(legacy))]
        tail = legacy.read_chunk(1, 16, 3, include_history=False)

    def reject_hdf5(*_args, **_kwargs):
        pytest.fail("已打包缓存不应访问 HDF5")

    monkeypatch.setattr(h5py, "File", reject_hdf5)
    assert latent_pack.ensure_pack(path, info) == (directory, True)
    with (latent_pack.PackedLatents(directory, path, info) as packed,
          LatentWindows(path.parent, split, 4, (4, 1, 1, 1), packed=packed) as windows):
        assert len(windows) == len(expected)
        assert windows.runs == [(0, 0, 18), (0, 28, 18), (1, 0, 20)]
        for index, pair in enumerate(expected):
            for actual, wanted in zip(windows[index], pair, strict=True):
                np.testing.assert_array_equal(actual, wanted)
        chunks = [Chunk(1, 16, 3, 16, False)]
        tiers = [windows.read_batch(chunks, torch.device("cpu"), include_history=False)]
        packed.load_ram()
        tiers.append(windows.read_batch(chunks, torch.device("cpu"), include_history=False))
        for batch in tiers:
            for wanted, actual in zip(tail, batch, strict=True):
                np.testing.assert_array_equal(actual[0], wanted)


@pytest.mark.parametrize(("cache_dtype", "expected_torch", "rtol"), [
    ("bf16", torch.bfloat16, 1e-2),
    ("fp16", torch.float16, 1e-3),
])
def test_packed_half_precision_storage_and_conversion(manifest, cache_dtype, expected_torch, rtol):
    path, info = manifest
    fp32_dir, _ = latent_pack.ensure_pack(path, info, dtype="fp32")
    half_dir, reused = latent_pack.ensure_pack(path, info, dtype=cache_dtype)
    assert not reused and half_dir != fp32_dir and half_dir.name.endswith(f"-{cache_dtype}")
    with (latent_pack.PackedLatents(fp32_dir, path, info, dtype="fp32") as fp32_pack,
          latent_pack.PackedLatents(half_dir, path, info, dtype=cache_dtype) as half_pack):
        assert half_pack.latents.nbytes * 2 == fp32_pack.latents.nbytes
        assert half_pack.conditions.dtype == np.float32
        split = info["episodes"][1:]
        with (LatentWindows(path.parent, split, 4, (4, 1, 1, 1), packed=fp32_pack) as ref_win,
              LatentWindows(path.parent, split, 4, (4, 1, 1, 1), packed=half_pack) as half_win):
            ref_chunk, ref_act = ref_win.read_chunk(1, 16, 3, include_history=False)
            half_chunk, half_act = half_win.read_chunk(1, 16, 3, include_history=False)
            assert half_chunk.dtype == np.float32
            np.testing.assert_array_equal(half_act, ref_act)
            np.testing.assert_allclose(half_chunk, ref_chunk, rtol=rtol, atol=1e-2)
            chunks = [Chunk(1, 16, 3, 16, False)]
            batch_half, _ = half_win.read_batch(chunks, torch.device("cpu"), include_history=False)
            assert batch_half.dtype == expected_torch
            batch_fp32, _ = half_win.read_batch(chunks, torch.device("cpu"), include_history=False,
                                                latent_dtype=torch.float32)
            assert batch_fp32.dtype == torch.float32
            torch.testing.assert_close(batch_fp32[0], torch.from_numpy(ref_chunk), rtol=rtol, atol=1e-2)


def test_sharded_ram_residency_and_mmap_fallback(manifest, monkeypatch):
    path, info = manifest
    bf16_dir, _ = latent_pack.ensure_pack(path, info, dtype="bf16")
    assert latent_pack.merge_intervals([(10, 15), (5, 10), (20, 22), (21, 25), (30, 30)]) == (
        (5, 20), (15, 25), (0, 10), 15
    )
    with latent_pack.PackedLatents(bf16_dir, path, info, dtype="bf16") as packed:
        intervals = [(10, 20), (35, 40)]
        expected_bytes = packed.resident_nbytes(intervals)
        assert expected_bytes < packed.nbytes
        monkeypatch.setattr(latent_residency, "_available_ram", lambda: expected_bytes * 4)
        settings = {"latent_residency": "host", "latent_ram_fraction": 0.5, "latent_cache_dtype": "bf16"}
        placement = latent_residency.place_latents(packed, None, None, None, settings, 1,
                                                   torch.device("cpu"), {}, 1, intervals=intervals)
        assert placement["residency"] == "ram" and placement["sharded"] is True
        assert placement["bytes"] == expected_bytes and placement["total_bytes"] == packed.nbytes
        assert placement["dtype"] == "bf16"
        assert packed.resident[0].shape[0] == 15
        # 命中分片区间走 RAM 驻留，未命中区间自动回退 mmap 读出一致数值。
        hit_frames, _ = packed.batch([slice(10, 15)], [slice(10, 15)], torch.device("cpu"),
                                     latent_dtype=torch.float32)
        miss_frames, _ = packed.batch([slice(0, 5)], [slice(0, 5)], torch.device("cpu"),
                                      latent_dtype=torch.float32)
        np.testing.assert_array_equal(hit_frames[0].numpy(), packed.read_latents_numpy(slice(10, 15)))
        np.testing.assert_array_equal(miss_frames[0].numpy(), packed.read_latents_numpy(slice(0, 5)))


def test_interrupted_pack_can_be_retried(manifest, monkeypatch):
    path, info = manifest
    with monkeypatch.context() as patches:
        patches.setattr(latent_pack, "disk_usage", lambda _: SimpleNamespace(free=0))
        with pytest.raises(OSError, match="当前可用 0 字节"):
            latent_pack.ensure_pack(path, info)
    with monkeypatch.context() as patches:
        def interrupted(*_args, **_kwargs):
            raise RuntimeError("interrupted")

        patches.setattr(np, "save", interrupted)
        with pytest.raises(RuntimeError, match="interrupted"):
            latent_pack.ensure_pack(path, info)
    assert not list(path.parent.glob("packed-v*/*/"))
    directory, reused = latent_pack.ensure_pack(path, info)
    assert directory.is_dir() and not reused
    conditions = directory / "conditions.npy"
    with conditions.open("r+b") as stream:
        stream.truncate(256)
    with pytest.raises(ValueError, match="conditions.npy"):
        latent_pack.PackedLatents(directory, path, info)


@pytest.mark.parametrize("ram,allocation_fails,residency", [(50, False, "mmap"), (1000, False, "ram"),
                                                           (1000, True, "mmap"), (None, False, "mmap")])
def test_residency_rechecks_ram_after_cuda_allocation_failure(monkeypatch, ram, allocation_fails, residency):
    class Store:
        nbytes = 100

        def load_cuda(self, _device):
            raise torch.cuda.OutOfMemoryError("mocked")

        def load_ram(self):
            if allocation_fails:
                raise MemoryError

    monkeypatch.setattr(latent_residency, "can_cache_cuda", lambda *_: True)
    monkeypatch.setattr(latent_residency, "_available_ram", lambda: ram)
    settings = {"latent_residency": "auto", "latent_ram_fraction": 0.5}
    info = latent_residency.place_latents(Store(), None, None, None, settings, 1, torch.device("cuda"), {}, 1)
    assert info["residency"] == residency and info["bytes"] == 100
    assert "CUDA 常驻分配失败" in info["fallback"]


def test_cuda_residency_budget_covers_both_precisions_and_compile_reserve(monkeypatch):
    observed = []

    @contextmanager
    def memory_probe(_model, _optimizer, _sample, _settings, stage, _device, lanes, _augment):
        assert stage == 4 and lanes == 16

        def probe(batch, precision, budget):
            observed.append((batch, precision, budget))
            return precision == "bf16"

        yield probe

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (1000, 2000))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: 200)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: 100)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(rollout_module, "_memory_probe", memory_probe)
    base_settings = load_config()["world3d_world_model"]

    # 默认配置 batch_size=2, precision="bf16"，CUDA FP32 尾部按半批 1 探测。
    fits = rollout_module.can_cache_cuda(None, None, lambda: None, base_settings, 4, torch.device("cuda"),
                                         {"epoch": 0}, 8, 100)
    assert not fits
    assert observed == [(2, "bf16", 920.0), (1, "fp32", 920.0)]

    # 模拟 4h 预设 (batch_size=4, precision="bf16")：FP32 尾部探测 batch_size//2=2。
    @contextmanager
    def accept_all(_model, _optimizer, _sample, _settings, _stage, _device, _lanes, _augment):
        def probe(batch, precision, budget):
            observed.append((batch, precision, budget))
            return True

        yield probe

    monkeypatch.setattr(rollout_module, "_memory_probe", accept_all)
    observed.clear()
    preset_4h = {**base_settings, "batch_size": 4, "accumulation_steps": 4}
    assert rollout_module.can_cache_cuda(None, None, lambda: None, preset_4h, 4, torch.device("cuda"),
                                         {"epoch": 0}, 16, 100)
    assert observed == [(4, "bf16", 920.0), (2, "fp32", 920.0)]

    # batch_size=1 时最小钳位为 1；显式全 FP32 训练保持原微批。
    observed.clear()
    assert rollout_module.can_cache_cuda(None, None, lambda: None, {**base_settings, "batch_size": 1}, 4,
                                         torch.device("cuda"), {"epoch": 0}, 16, 100)
    assert observed[-1] == (1, "fp32", 920.0)

    observed.clear()
    assert rollout_module.can_cache_cuda(None, None, lambda: None, {**preset_4h, "precision": "fp32"}, 4,
                                         torch.device("cuda"), {"epoch": 0}, 16, 100)
    assert observed == [(4, "fp32", 920.0)]

    # compiled=True 时按 5% 可用显存扣减（受 1 GiB 上限约束）。
    observed.clear()
    assert rollout_module.can_cache_cuda(None, None, lambda: None, preset_4h, 4, torch.device("cuda"),
                                         {"epoch": 0}, 16, 100, compiled=True)
    assert observed == [(4, "bf16", 860.0), (2, "fp32", 860.0)]

    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (80 * gib, 80 * gib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: 0)
    observed.clear()
    assert rollout_module.can_cache_cuda(None, None, lambda: None, preset_4h, 4, torch.device("cuda"),
                                         {"epoch": 0}, 16, gib, compiled=True)
    expected_capped = 80 * gib * base_settings["memory_fraction"] - gib - rollout_module.COMPILE_RESERVE_MAX_BYTES
    assert observed == [(4, "bf16", expected_capped), (2, "fp32", expected_capped)]


def test_place_latents_forwards_compiled_and_memory_probe_cleans_on_oom(monkeypatch):
    seen = []

    class Store:
        nbytes = 64

        def load_cuda(self, _device):
            pass

    monkeypatch.setattr(latent_residency, "can_cache_cuda",
                        lambda *args: (seen.append(args), True)[1])
    settings = {"latent_residency": "auto", "latent_ram_fraction": 0.5}
    placed = latent_residency.place_latents(Store(), None, None, None, settings, 4, torch.device("cuda"),
                                            {"epoch": 0}, 4, compiled=True)
    assert placed["residency"] == "cuda"
    assert seen and seen[0][-1] is True

    events = []
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda _device: "rng")
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state, _device: events.append(("set_rng", state)))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _device: events.append("reset_peak"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))
    monkeypatch.setattr(rollout_module, "rollout",
                        lambda *args, **kwargs: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("mocked")))

    dummy_model = SimpleNamespace(
        parameters=lambda: [],
        blocks=[],
        query=torch.zeros(1),
        zero_grad=lambda *, set_to_none=False: events.append(("zero_grad", set_to_none)),
    )
    sample = (np.zeros((10, 1), dtype=np.float32), np.zeros((2, 2, 7), dtype=np.float32))
    probe_settings = load_config()["world3d_world_model"]
    with rollout_module._memory_probe(dummy_model, SimpleNamespace(state={}), sample, probe_settings,
                                      4, torch.device("cpu"), 2) as probe:
        assert probe(1, "fp32", 1024) is False
    assert ("zero_grad", True) in events
    assert "empty_cache" in events
    assert ("set_rng", "rng") in events


def test_point_cloud_prefetch_preserves_order_ragged_batches_and_rng(tmp_path):
    config = load_config()
    archive = config["storage"]["numeric_export"]
    settings = {**config["world3d_encoder_decoder"], "batch_size": 3, "num_workers": 2}
    bounds = [[0, 0, 0], [1, 1, 1]]
    for episode in range(3):
        with ArrayArchiveWriter(tmp_path / f"{episode}.h5", archive, {"task": {"workspace": bounds}},
                                {"pipeline": "world3d", "bundle_id": f"{episode:064x}"}) as writer:
            for frame in range(2):
                xyz = np.full((frame + 1, 3), .5, dtype=np.float32)
                rgb = np.full(xyz.shape, episode * 2 + frame, dtype=np.uint8)
                writer.write(frame, {"point_cloud/xyz": xyz, "point_cloud/color": rgb}, {}, {})
    episodes = cloud_episodes(tmp_path)
    with CloudFrames(episodes, open_files=2) as dataset:
        for index in (0, 2, 0, 4):
            dataset[index]
        assert list(dataset._archives) == [0, 2]
        sampling = {"shuffle_mode": "episode_blocks", "shuffle_block_frames": 1, "shuffle_buffer_blocks": 4}
        order = CloudOrder(dataset.ends, sampling)
        order.reset(settings["seed"], 0)
        expected = list(order)
        assert sorted(expected) == list(range(len(dataset)))
        order.reset(settings["seed"], 1)
        rng = torch.get_rng_state()
        loader = cloud_loader(dataset, settings, torch.device("cpu"), order)
        sizes, actual = [], []
        for _, rgb, _, lengths in loader:
            sizes.append(len(lengths))
            actual.extend(int(colors[0, 0]) for colors in rgb.split(lengths))
        assert sizes == [3, 2] and actual == expected[1:]
        order.reset(settings["seed"] + 1, 0)
        next(iter(loader))  # 提前结束仍须关闭持久 worker。
        workers = list(loader._iterator._workers)
        del loader
        assert all(not worker.is_alive() for worker in workers)
        assert torch.equal(rng, torch.get_rng_state())


def test_cloud_frames_include_previous_and_prefetch_six_tuple(tmp_path):
    config = load_config()
    archive = config["storage"]["numeric_export"]
    settings = {**config["world3d_encoder_decoder"], "batch_size": 2, "num_workers": 2}
    bounds = [[0, 0, 0], [1, 1, 1]]
    with ArrayArchiveWriter(tmp_path / "0.h5", archive, {"task": {"workspace": bounds}},
                            {"pipeline": "world3d", "bundle_id": f"{0:064x}"}) as writer:
        for frame in range(3):
            xyz = np.full((frame + 1, 3), 0.1 * (frame + 1), dtype=np.float32)
            rgb = np.full(xyz.shape, frame * 40, dtype=np.uint8)
            writer.write(frame, {"point_cloud/xyz": xyz, "point_cloud/color": rgb}, {}, {})
    episodes = cloud_episodes(tmp_path)
    with CloudFrames(episodes, open_files=1, include_previous=True) as dataset:
        assert len(dataset) == 3
        xyz0, _, _, prev0 = dataset[0]
        assert len(xyz0) == 1 and prev0.shape == (0, 3) and len(dataset._archives) == 1
        xyz1, _, _, prev1 = dataset[1]
        assert len(xyz1) == 2 and len(dataset._archives) == 1
        np.testing.assert_allclose(prev1, xyz0)
        xyz2, _, _, prev2 = dataset[2]
        assert len(xyz2) == 3
        np.testing.assert_allclose(prev2, xyz1)
        loader = cloud_loader(dataset, settings, torch.device("cpu"), [0, 1, 2])
        batches = list(loader)
        assert len(batches) == 2
        assert len(batches[0]) == 6
        assert batches[0][3] == [1, 2] and batches[0][5] == [0, 1]
        assert batches[1][3] == [3] and batches[1][5] == [2]
        workers = list(loader._iterator._workers)
        del loader
        assert all(not worker.is_alive() for worker in workers)


def test_validation_cloud_loader_uses_lightweight_workers_and_handles_empty(tmp_path):
    config = load_config()
    archive = config["storage"]["numeric_export"]
    settings = {**config["world3d_encoder_decoder"], "batch_size": 2, "num_workers": 4}
    bounds = [[0, 0, 0], [1, 1, 1]]
    with ArrayArchiveWriter(tmp_path / "val.h5", archive, {"task": {"workspace": bounds}},
                            {"pipeline": "world3d", "bundle_id": f"{1:064x}"}) as writer:
        for frame in range(5):
            xyz = np.full((frame + 1, 3), 0.1 * (frame + 1), dtype=np.float32)
            rgb = np.full(xyz.shape, frame * 30, dtype=np.uint8)
            writer.write(frame, {"point_cloud/xyz": xyz, "point_cloud/color": rgb}, {}, {})

    episodes = cloud_episodes(tmp_path)
    with CloudFrames(episodes, open_files=2) as dataset:
        indices = list(range(len(dataset)))
        rng = torch.get_rng_state()

        sync_loader = cloud_loader(dataset, {**settings, "num_workers": 0}, torch.device("cpu"), indices,
                                   training=False)
        assert sync_loader.num_workers == 0
        expected = list(sync_loader)

        val_loader = cloud_loader(dataset, settings, torch.device("cpu"), indices, training=False)
        assert val_loader.num_workers == 2
        assert val_loader.persistent_workers is True
        actual = list(val_loader)
        assert len(actual) == len(expected) == 3
        for got_batch, ref_batch in zip(actual, expected, strict=True):
            for got_field, ref_field in zip(got_batch, ref_batch, strict=True):
                if isinstance(got_field, torch.Tensor):
                    torch.testing.assert_close(got_field, ref_field, rtol=0, atol=0)
                else:
                    assert got_field == ref_field
        workers = list(val_loader._iterator._workers)
        del val_loader
        assert all(not worker.is_alive() for worker in workers)

        # 验证集极小或为空时不启动多余 worker。
        tiny_loader = cloud_loader(dataset, settings, torch.device("cpu"), [0], training=False)
        assert tiny_loader.num_workers == 1
        list(tiny_loader)
        tiny_workers = list(tiny_loader._iterator._workers)
        del tiny_loader
        assert all(not worker.is_alive() for worker in tiny_workers)

        empty_loader = cloud_loader(dataset, settings, torch.device("cpu"), [], training=False)
        assert empty_loader.num_workers == 0
        assert torch.equal(rng, torch.get_rng_state())


def test_resolve_latent_cache_dtype_uses_fp16_on_cuda_bf16():
    base = load_config()["world3d_world_model"]
    cuda, cpu = torch.device("cuda"), torch.device("cpu")
    assert latent_residency.resolve_latent_cache_dtype({**base, "latent_cache_dtype": "auto", "precision": "bf16"}, cuda) == "fp16"
    assert latent_residency.resolve_latent_cache_dtype({**base, "latent_cache_dtype": "auto", "precision": "fp32"}, cuda) == "fp32"
    assert latent_residency.resolve_latent_cache_dtype({**base, "latent_cache_dtype": "auto", "precision": "bf16"}, cpu) == "fp32"
    for explicit in ("fp32", "bf16", "fp16"):
        assert latent_residency.resolve_latent_cache_dtype({**base, "latent_cache_dtype": explicit}, cuda) == explicit


def test_fp16_pack_rejects_overflow_values(tmp_path):
    encoder = {"latent_channels": 4, "grid_size": [1, 1, 1]}
    path = tmp_path / "overflow.h5"
    frames = 12
    runs = [(0, frames - 8)]
    starts = [(offset, frames - 8 - offset) for offset in range(frames - 8)]
    with h5py.File(path, "w") as source:
        source.attrs["identity"] = "0"
        source["frame_index"] = np.arange(frames)
        source["windows"] = [(start, min(16, length)) for start, length in starts]
        values = np.ones((frames, 4, 1, 1, 1), dtype=np.float32)
        values[3, 0, 0, 0, 0] = 1e5  # 超出 FP16 最大有限值 65504。
        source.create_dataset("latents", data=values, chunks=(1, 4, 1, 1, 1), compression="lzf")
        source["conditions"] = np.zeros((frames, 2, 7), dtype=np.float32)
    entries = [{"shard": "0", "identity": ["cloth", "0"], "file": path.name,
                "windows": [sum(length >= total for _, length in starts) for total in (1, 1, 8, 16)]}]
    manifest_path, info = load_manifest(publish_manifest(tmp_path, encoder, entries))
    with pytest.raises(ValueError, match="FP16 latent 缓存转换产生非有限值"):
        latent_pack.ensure_pack(manifest_path, info, dtype="fp16")
    assert not list(tmp_path.glob("packed-v*/*/"))


def test_exact_fp32_shard_fallback_matches_v4_shards_and_lru_bounds(tmp_path, monkeypatch):
    encoder = {"latent_channels": 4, "grid_size": [1, 1, 1]}
    entries = []
    exact_arrays = {}
    for number in range(2):
        path = tmp_path / f"{number}.h5"
        frames = 18
        starts = [(offset, frames - 8 - offset) for offset in range(frames - 8)]
        # 1.0 + 0.002 * frame 在 BF16 下会发生 7-bit 量化失真，用于区分精确 FP32 与量化上转。
        values = np.ones((frames, 4, 1, 1, 1), dtype=np.float32)
        values[:, 0, 0, 0, 0] = 1.0 + 0.002 * (np.arange(frames, dtype=np.float32) + number * 0.37)
        conditions = np.arange(frames * 14, dtype=np.float32).reshape(frames, 2, 7) * 0.01 + number
        exact_arrays[number] = (values, conditions)
        with h5py.File(path, "w") as source:
            source.attrs["identity"] = str(number)
            source["frame_index"] = np.arange(frames)
            source["windows"] = [(start, min(16, length)) for start, length in starts]
            source.create_dataset("latents", data=values, chunks=(1, 4, 1, 1, 1), compression="lzf")
            source["conditions"] = conditions
        entries.append({"shard": str(number), "identity": ["cloth", str(number)], "file": path.name,
                        "windows": [sum(length >= total for _, length in starts) for total in (1, 1, 8, 16)]})
    manifest_path, info = load_manifest(publish_manifest(tmp_path, encoder, entries))

    for cache_dtype in ("bf16", "fp16"):
        pack_dir, _ = latent_pack.ensure_pack(manifest_path, info, dtype=cache_dtype)
        real_open = h5py.File
        opens = []

        def tracked_open(file_path, mode="r", *args, **kwargs):
            opens.append((str(file_path), mode))
            return real_open(file_path, mode, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(h5py, "File", tracked_open)
            with (latent_pack.PackedLatents(pack_dir, manifest_path, info, dtype=cache_dtype) as packed,
                  LatentWindows(manifest_path.parent, info["episodes"], 1, (4, 1, 1, 1),
                                packed=packed, open_files=1) as windows):
                # packed != None 时初始化不应打开 HDF5 分片。
                assert opens == []
                chunks = [Chunk(0, 0, 2, 0, False), Chunk(1, 0, 2, 0, False)]
                quantized_latents, _ = windows.read_batch(chunks, torch.device("cpu"), include_history=True,
                                                          latent_dtype=torch.float32, exact_fp32=False)
                assert opens == []
                assert not torch.equal(quantized_latents[0], torch.from_numpy(exact_arrays[0][0][:10]))

                exact_latents, exact_actions = windows.read_batch(chunks, torch.device("cpu"), include_history=True,
                                                                  latent_dtype=torch.float32, exact_fp32=True)
                assert exact_latents.dtype == torch.float32 and exact_actions.dtype == torch.float32
                torch.testing.assert_close(exact_latents[0], torch.from_numpy(exact_arrays[0][0][:10]), rtol=0, atol=0)
                torch.testing.assert_close(exact_latents[1], torch.from_numpy(exact_arrays[1][0][:10]), rtol=0, atol=0)
                torch.testing.assert_close(exact_actions[0], torch.from_numpy(exact_arrays[0][1][7:9]), rtol=0, atol=0)
                torch.testing.assert_close(exact_actions[1], torch.from_numpy(exact_arrays[1][1][7:9]), rtol=0, atol=0)

                chunk_latents, chunk_actions = windows.read_chunk(0, 0, 2, include_history=True, exact_fp32=True)
                assert chunk_latents.dtype == np.float32
                np.testing.assert_array_equal(chunk_latents, exact_arrays[0][0][:10])
                np.testing.assert_array_equal(chunk_actions, exact_arrays[0][1][7:9])
                # open_files=1 保持活跃句柄池有界（ep0 -> ep1 -> ep0 仅保留最新 1 个句柄）。
                assert list(windows._archives) == [0]
                assert len(opens) == 3

                packed.load_ram()
                assert packed.resident is not None
                packed.release_resident()
                assert packed.resident is None
                after_release, _ = windows.read_batch([Chunk(0, 0, 2, 0, False)], torch.device("cpu"),
                                                      include_history=True, exact_fp32=False)
                assert after_release.shape == (1, 10, 4, 1, 1, 1)
            assert len(windows._archives) == 0

    fp32_dir, _ = latent_pack.ensure_pack(manifest_path, info, dtype="fp32")
    with monkeypatch.context() as patch:
        patch.setattr(h5py, "File", lambda *_a, **_kw: pytest.fail("FP32 连续缓存不应打开 HDF5 分片"))
        with (latent_pack.PackedLatents(fp32_dir, manifest_path, info, dtype="fp32") as packed,
              LatentWindows(manifest_path.parent, info["episodes"], 1, (4, 1, 1, 1), packed=packed) as windows):
            got_latents, _ = windows.read_batch([Chunk(0, 0, 2, 0, False)], torch.device("cpu"),
                                                include_history=True, latent_dtype=torch.float32, exact_fp32=True)
            torch.testing.assert_close(got_latents[0], torch.from_numpy(exact_arrays[0][0][:10]), rtol=0, atol=0)
            chunk_latents, _ = windows.read_chunk(0, 0, 2, include_history=True, exact_fp32=True)
            np.testing.assert_array_equal(chunk_latents, exact_arrays[0][0][:10])


def test_cuda_residency_budget_for_half_precision_cache(monkeypatch):
    observed = []

    @contextmanager
    def accept_all(_model, _optimizer, _sample, _settings, _stage, _device, _lanes, _augment):
        def probe(batch, precision, budget):
            observed.append((batch, precision, budget))
            return True

        yield probe

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (1000, 2000))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: 200)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: 100)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(rollout_module, "_memory_probe", accept_all)
    settings = load_config()["world3d_world_model"]

    # 半精度缓存进入 FP32 尾部前会释放驻留，故第 0 轮仅探测 BF16 峰值，不额外探测 FP32。
    assert rollout_module.can_cache_cuda(None, None, lambda: None, settings, 4, torch.device("cuda"),
                                         {"epoch": 0}, 8, 100, cache_dtype="fp16")
    assert observed == [(2, "bf16", 920.0)]

    # 已位于 FP32 尾部时不再将半精度缓存驻留到 CUDA。
    observed.clear()
    tail_epoch = settings["epochs"] - settings["fp32_epochs"][3]
    assert not rollout_module.can_cache_cuda(None, None, lambda: None, settings, 4, torch.device("cuda"),
                                             {"epoch": tail_epoch}, 8, 100, cache_dtype="fp16")
    assert observed == []

    # place_latents 为半精度缓存透传 cache_dtype 关键字参数。
    seen_calls = []

    class HalfStore:
        nbytes = 64
        latent_dtype = "fp16"

        def load_cuda(self, _device):
            pass

    monkeypatch.setattr(latent_residency, "can_cache_cuda",
                        lambda *args, **kwargs: (seen_calls.append((args, kwargs)), True)[1])
    placed = latent_residency.place_latents(HalfStore(), None, None, None,
                                            {"latent_residency": "auto", "latent_ram_fraction": 0.5},
                                            4, torch.device("cuda"), {"epoch": 0}, 4, compiled=True)
    assert placed["residency"] == "cuda"
    assert seen_calls == [((None, None, None, {"latent_residency": "auto", "latent_ram_fraction": 0.5},
                            4, torch.device("cuda"), {"epoch": 0}, 4, 64, True), {"cache_dtype": "fp16"})]


def test_prefetch_first_validation_lifecycle():
    from src.training.validation_prefetch import prefetch_first_validation

    class FakeLoader:
        def __init__(self, items, *, num_workers=1, persistent_workers=True):
            self.items = list(items)
            self.num_workers = num_workers
            self.persistent_workers = persistent_workers
            self.iter_calls = 0

        def __len__(self):
            return len(self.items)

        def __iter__(self):
            self.iter_calls += 1
            return iter(self.items)

    # 关闭 worker 或非持久 worker 时原样透传。
    for workers, persistent in ((0, True), (1, False)):
        train_raw = FakeLoader(["t0"], num_workers=workers, persistent_workers=persistent)
        val_raw = FakeLoader(["v0"], num_workers=workers, persistent_workers=persistent)
        got_train, got_val = prefetch_first_validation(train_raw, val_raw)
        assert got_train is train_raw and got_val is val_raw

    # 持久 worker 开启时，在首个训练批后预启动验证，首轮验证复用该迭代器，次轮重建。
    train_raw = FakeLoader(["t0", "t1"])
    val_raw = FakeLoader(["v0", "v1"])
    train_view, val_view = prefetch_first_validation(train_raw, val_raw)
    assert len(train_view) == 2 and len(val_view) == 2
    assert val_raw.iter_calls == 0

    train_iter = iter(train_view)
    assert val_raw.iter_calls == 0
    assert next(train_iter) == "t0"
    assert val_raw.iter_calls == 1
    assert list(train_iter) == ["t1"]
    assert val_raw.iter_calls == 1

    assert list(val_view) == ["v0", "v1"]
    assert val_raw.iter_calls == 1
    assert list(val_view) == ["v0", "v1"]
    assert val_raw.iter_calls == 2


def test_validation_cloud_loader_respects_validation_num_workers(tmp_path):
    config = load_config()
    archive = config["storage"]["numeric_export"]
    bounds = [[0, 0, 0], [1, 1, 1]]
    for episode in range(3):
        with ArrayArchiveWriter(tmp_path / f"{episode}.h5", archive, {"task": {"workspace": bounds}},
                                {"pipeline": "world3d", "bundle_id": f"{episode:064x}"}) as writer:
            for frame in range(2):
                xyz = np.full((2, 3), 0.5, dtype=np.float32)
                rgb = np.full(xyz.shape, 10, dtype=np.uint8)
                writer.write(frame, {"point_cloud/xyz": xyz, "point_cloud/color": rgb}, {}, {})
    episodes = cloud_episodes(tmp_path)
    base = {**config["world3d_encoder_decoder"], "batch_size": 1, "num_workers": 4}
    with CloudFrames(episodes, open_files=1) as dataset:
        default_loader = cloud_loader(dataset, {**base, "validation_num_workers": None},
                                      torch.device("cpu"), range(len(dataset)), training=False)
        assert default_loader.num_workers == 2
        zero_loader = cloud_loader(dataset, {**base, "validation_num_workers": 0},
                                   torch.device("cpu"), range(len(dataset)), training=False)
        assert zero_loader.num_workers == 0
        custom_loader = cloud_loader(dataset, {**base, "validation_num_workers": 3},
                                     torch.device("cpu"), range(len(dataset)), training=False)
        assert custom_loader.num_workers == 3


def test_stride_and_split_episode_groups_shared_contract():
    from data.world3d import split_episode_groups, stride_episode_entries

    raw = [
        {"identity": ["cloth", "0"], "frames": [0, 1, 2, 3, 4], "frame_cameras": [["a"]] * 5},
        {"identity": ["cloth", "0"], "frames": [10, 11, 12], "frame_cameras": [["b"]] * 3},
        {"identity": ["cloth", "1"], "frames": [0, 1, 2, 3], "frame_cameras": [["c"]] * 4},
        {"identity": ["cloth", "2"]},
    ]
    assert stride_episode_entries(raw, 1) is raw
    strided = stride_episode_entries(raw, 2)
    assert strided[0]["frames"] == [0, 2, 4] and len(strided[0]["frame_cameras"]) == 3
    assert strided[1]["frames"] == [10, 12] and len(strided[1]["frame_cameras"]) == 2
    assert strided[2]["frames"] == [0, 2] and len(strided[2]["frame_cameras"]) == 2
    assert strided[3] == {"identity": ["cloth", "2"]}

    assert split_episode_groups([], 0.5, 0, frame_stride=2) == {"train": [], "validation": []}
    no_val = split_episode_groups(raw, 0.0, 0, frame_stride=2)
    assert len(no_val["train"]) == 4 and no_val["validation"] == []
    assert no_val["train"][0]["frames"] == [0, 2, 4]

    single = split_episode_groups(raw[:2], 0.5, 0, frame_stride=2)
    assert len(single["train"]) == 2 and single["validation"] == []
    assert single["train"][1]["frames"] == [10, 12]

    multi = split_episode_groups(raw, 0.34, 7, frame_stride=2)
    assert multi["train"] and multi["validation"]
    train_ids = {tuple(entry["identity"]) for entry in multi["train"]}
    val_ids = {tuple(entry["identity"]) for entry in multi["validation"]}
    assert train_ids.isdisjoint(val_ids)
    assert all("frames" not in entry or len(entry["frames"]) == len(entry["frame_cameras"])
               for group in multi.values() for entry in group)


def test_episode_frame_order_modes_cursor_rank_and_validation_preinit():
    from src.training.episode_sampling import (SAMPLING_KEYS, EpisodeFrameOrder, episode_ends,
                                               episode_frame_order, sampling_strategy)

    episodes = [{"frames": list(range(5))}, {"frames": list(range(3))}, {"frames": list(range(4))}]
    ends = episode_ends(episodes)
    assert ends == [5, 8, 12]
    assert sampling_strategy({"shuffle_mode": "episode_blocks", "shuffle_block_frames": 2,
                              "shuffle_buffer_blocks": 3, "extra": 1}) == {
        key: value for key, value in zip(SAMPLING_KEYS, ("episode_blocks", 2, 3), strict=True)
    }
    assert episode_frame_order([], {"shuffle_mode": "episode_blocks"}, 0).size == 0
    assert episode_frame_order([0], {"shuffle_mode": "global"}, 0).size == 0

    with pytest.raises(ValueError, match="shuffle_mode"):
        episode_frame_order(ends, {"shuffle_mode": "unknown"}, 0)

    for strategy in (
        {"shuffle_mode": "episode_blocks", "shuffle_block_frames": 2, "shuffle_buffer_blocks": 2},
        {"shuffle_mode": "global", "shuffle_block_frames": 2, "shuffle_buffer_blocks": 2},
    ):
        full = episode_frame_order(ends, strategy, 42)
        assert sorted(full.tolist()) == list(range(12))
        order = EpisodeFrameOrder(ends, strategy, rank=1, world_size=2, training=True)
        order.reset(42, cursor=3)
        assert list(order) == full[4::2].tolist()
        with pytest.raises(ValueError, match="游标"):
            order.reset(42, cursor=13)
        cloud = CloudOrder(ends, strategy, rank=1, world_size=2, cameras_per_step=0)
        cloud.reset(42, cursor=3)
        assert list(cloud) == list(order)

    # 验证模式无需先调用 reset 即可供预启动验证迭代器消费。
    val_order = EpisodeFrameOrder(ends, {"shuffle_mode": "episode_blocks"}, rank=0, world_size=2, training=False)
    assert list(val_order) == list(range(0, 12, 2))
    val_order.reset(99, cursor=2)
    assert list(val_order) == list(range(2, 12, 2))
