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


def test_cuda_residency_budget_covers_both_precisions_and_adaptive_batch(monkeypatch):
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
    settings = load_config()["world3d_world_model"]
    progress = {"epoch": 0, "fp32_batch_size": None}
    fits = rollout_module.can_cache_cuda(None, None, lambda: None, settings, 4, torch.device("cuda"), progress, 8, 100)
    assert not fits
    assert observed == [(2, "bf16", 920.0), (8, "fp32", 920.0)]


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
