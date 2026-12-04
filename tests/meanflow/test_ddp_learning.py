"""以本地FileStore验证CPU双进程DDP/JVP和空验证分片，不代替Linux CUDA验收。

模块: tests/meanflow/test_ddp_learning.py
依赖: pytest, torch.distributed, tests.test_learning_pipeline, src.training
读取配置: model, training（合成小模型与测试目录）
对外接口: —
"""

from datetime import timedelta
from copy import deepcopy
import os
from pathlib import Path
import pytest

torch = pytest.importorskip("torch")
from torch import distributed as dist
from torch import multiprocessing as mp
from test_learning_pipeline import learning_config
from data import prepare_statistics
from src.training import train


def _worker(rank, cfg, store, resume=None):
    torch.set_num_threads(1)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = "2"
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2,
                            timeout=timedelta(seconds=45))
    try:
        train(cfg, resume)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="需要Gloo")
@pytest.mark.parametrize("epochs", [2, 6])
def test_cpu_ddp_with_meanflow_jvp_and_empty_validation_shard(learning_config, tmp_path, epochs):
    prepare_statistics(learning_config)
    learning_config["training"]["output"] = str(tmp_path / "ddp")
    learning_config["training"]["epochs"] = epochs
    if epochs == 6:
        # Cross both phase boundaries with no_sync accumulation and a rebuilt frozen reducer.
        learning_config["training"].update(window_s=0.2, window_stride_s=0.1, accumulation_steps=2)
    mp.spawn(_worker, args=(learning_config, (tmp_path / "rendezvous").as_uri()), nprocs=2, join=True)
    state = torch.load(Path(learning_config["training"]["output"]) / "last.pt",
                       map_location="cpu", weights_only=False)
    assert state["world_size"] == 2 and state["step"] == epochs
    assert len(state["rng"]) == 2
    resumed = deepcopy(learning_config)
    resumed["training"]["output"] = str(tmp_path / "ddp_resumed")
    first = Path(learning_config["training"]["output"]) / "step_00000001.pt"
    mp.spawn(_worker, args=(resumed, (tmp_path / "resume_rendezvous").as_uri(), str(first)),
             nprocs=2, join=True)
    continued = torch.load(Path(resumed["training"]["output"]) / "last.pt",
                           map_location="cpu", weights_only=False)
    for name, expected in state["model"].items():
        torch.testing.assert_close(continued["model"][name], expected, rtol=0, atol=0)
    assert continued["clipped_steps"] == state["clipped_steps"]
    assert continued["phase_plans"] == state["phase_plans"]
