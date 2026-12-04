"""验证精度退火、显存选批、冻结参数及跨阶段精确续训。

模块: tests/meanflow/test_training_phases.py
依赖: pytest, torch, config, src.training, tests.test_learning_pipeline
读取配置: model, training（合成小模型与测试目录）
对外接口: —
"""

from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
import pytest

torch = pytest.importorskip("torch")
from config import load_config
from data import prepare_statistics
from src.model import WorldModel
from src.training import train
from src.training import engine
from test_learning_pipeline import learning_config
from test_world_model import tiny_config, synthetic_batch


def test_default_stage_boundaries_and_short_runs():
    c = load_config()["training"]
    cuda = torch.device("cuda")
    assert engine._phase(c, 95, cuda) == {"phase": "joint", "precision": "bf16", "head_only": False}
    for epoch in (96, 97):
        assert engine._phase(c, epoch, cuda) == {"phase": "fp32", "precision": "fp32", "head_only": False}
    for epoch in (98, 99):
        assert engine._phase(c, epoch, cuda) == {"phase": "head_only", "precision": "fp32", "head_only": True}
    c["epochs"] = 3
    assert engine._phase(c, 0, cuda)["phase"] == "fp32"
    assert engine._phase(c, 1, cuda)["phase"] == "head_only"
    c["precision_annealing"].update(fp32_epochs=0, head_only_epochs=0)
    assert engine._phase(c, 2, cuda)["phase"] == "joint"
    del c["precision_annealing"]
    assert engine._phase(c, 2, cuda)["phase"] == "joint"
    assert engine._phase(c, 2, torch.device("cpu"))["precision"] == "fp32"


@pytest.mark.parametrize("overrides", [
    {"fp32_epochs": -1}, {"head_only_epochs": True}, {"head_only_epochs": 5},
    {"adaptive_batch": 1}, {"memory_fraction": 0}, {"memory_fraction": 1},
    {"memory_fraction": float("nan")},
])
def test_invalid_annealing_settings(overrides):
    with pytest.raises(ValueError, match="precision_annealing"):
        load_config(overrides={"training": {"precision_annealing": overrides}})


@pytest.mark.parametrize("effective,maximum,capacity,expected", [
    (16, 16, 3, 2), (16, 16, 8, 8), (16, 16, 16, 16),
    (15, 15, 4, 3), (16, 3, 16, 2), (1, 1, 1, 1),
])
def test_batch_selection_preserves_effective_batch(effective, maximum, capacity, expected):
    size = engine._select_batch(effective, maximum, lambda n: n <= capacity)
    assert size == expected
    assert size * (effective // size) == effective


def test_batch_selection_reports_unusable_single_window():
    with pytest.raises(RuntimeError, match="batch_size=1"):
        engine._select_batch(16, 16, lambda n: False)


def test_fp32_disables_tf32_and_restores_flags_on_error():
    device = torch.device("cuda")
    before = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    with pytest.raises(RuntimeError, match="test"):
        with engine._fp32_math(device):
            assert not torch.backends.cuda.matmul.allow_tf32
            assert not torch.backends.cudnn.allow_tf32
            raise RuntimeError("test")
    assert (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32) == before


def test_cuda_autocast_phase_selection(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch, "autocast", lambda *args, **kwargs: calls.append(kwargs) or nullcontext())
    cfg = load_config()
    engine._autocast(cfg, torch.device("cuda"))
    cfg["training"]["precision"] = "fp32"
    engine._autocast(cfg, torch.device("cuda"))
    assert calls == [{"dtype": torch.bfloat16}, {"enabled": False}]


@pytest.mark.parametrize("local_capacity,remote_capacity,expected", [(4, 2, 2), (1, 2, 1)])
def test_calibration_oom_consensus_rng_and_no_updates(monkeypatch, local_capacity, remote_capacity, expected):
    """CUDA API模拟；实际CPU反向验证探测不会改权重、梯度或随机序列。"""
    cfg = load_config(overrides={"training": {"batch_size": 4, "accumulation_steps": 4}})
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    before = deepcopy(model.state_dict())
    rng = engine._rng_state()
    calls, reduced, read = [], [], []

    class Dataset:
        records = [{"start": 0, "stop": 6}, {"start": 0, "stop": 9}]

        def __len__(self):
            return len(self.records)

        def __getitem__(self, index):
            read.append(index)
            return {"x": torch.ones(self.records[index]["stop"], 1)}

    native_tensor = torch.tensor
    monkeypatch.setattr(engine, "_batch", lambda batch, device: batch)
    monkeypatch.setattr(engine, "_autocast", lambda cfg, device: nullcontext())
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1000000, 1000000))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 100)
    for name in ("reset_peak_memory_stats", "synchronize", "empty_cache"):
        monkeypatch.setattr(torch.cuda, name, lambda *args: None)
    monkeypatch.setattr(torch, "tensor", lambda *args, **kwargs: native_tensor(*args))
    # Simulate a second rank with capacity 2: all ranks must choose the same divisor.
    monkeypatch.setattr(engine.dist, "all_reduce", lambda flag, op: reduced.append(int(flag)) or
                        flag.fill_(int(bool(flag) and calls[-1] <= remote_capacity)))
    def probe_loss(batch):
        size = batch["x"].shape[0]
        calls.append(size)
        torch.rand(3)
        if size > local_capacity:
            raise torch.cuda.OutOfMemoryError("simulated")
        return {"loss": torch.nn.Linear.forward(model, batch["x"]).square().mean()}

    monkeypatch.setattr(model, "forward", probe_loss)
    chosen = engine._calibrate_batch(model, optimizer, Dataset(), cfg, torch.device("cuda"), 2, 16)
    assert chosen == expected and read == [1] and reduced
    if local_capacity == 1:
        assert any(n > local_capacity for n in calls)
    assert optimizer.state == {} and all(p.grad is None for p in model.parameters())
    for name, expected in before.items():
        torch.testing.assert_close(model.state_dict()[name], expected, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), rng["torch"])


def test_partial_accumulation_weights_each_window_equally(monkeypatch, tmp_path):
    cfg = load_config(overrides={"training": {
        "device": "cpu", "epochs": 1, "batch_size": 2, "accumulation_steps": 2,
        "output": str(tmp_path / "tail"), "precision_annealing": {"fp32_epochs": 0, "head_only_epochs": 0}}})

    class Dataset:
        def __init__(self, cfg, statistics, projection, split):
            self.records = [0, 1, 2] if split == "train" else []

        def __len__(self):
            return len(self.records)

        def __getitem__(self, index):
            return {"image": torch.tensor([[float(index + 1)]]), "block_valid": torch.tensor([True])}

    class ScalarModel(torch.nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))

        def set_head_only(self, enabled):
            pass

        def forward(self, batch):
            return {"loss": (self.weight * batch["image"]).mean()}

    monkeypatch.setattr(engine, "EpisodeDataset", Dataset)
    monkeypatch.setattr(engine, "WorldModel", ScalarModel)
    monkeypatch.setattr(engine, "load_statistics", lambda cfg: ({"identity": "synthetic"}, None))
    train(cfg)
    records = [json.loads(line) for line in (tmp_path / "tail" / "metrics.jsonl").read_text().splitlines()]
    assert len(records) == 1
    assert records[0]["grad_norm"] == pytest.approx(2.)


def test_head_only_freezes_representation_and_updates_predictor(tiny_config):
    model = WorldModel(tiny_config).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.1)
    batch = synthetic_batch(tiny_config, blocks=2)
    # Populate all AdamW states before freezing, including weight decay and momentum.
    model(batch)["loss"].backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.set_head_only(True)
    model.train()
    before = deepcopy(model.state_dict())
    losses = model(batch)
    torch.testing.assert_close(losses["loss"], losses["meanflow"], rtol=0, atol=0)
    losses["loss"].backward()
    allowed = ("decoder.", "time_condition.", "action_condition.", "output_norm.", "output.")
    for name, parameter in model.named_parameters():
        trainable = name == "decoder_registers" or name.startswith(allowed)
        assert parameter.requires_grad == trainable
        assert (parameter.grad is not None) == trainable
    assert not model.tokenizer.training and not model.blocks.training
    assert model.decoder.training
    optimizer.step()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
    assert not torch.equal(model.output.weight, before["output.weight"])
    model.set_head_only(False)
    assert all(p.requires_grad for p in model.parameters()) and model.tokenizer.training


def test_phase_transitions_and_mid_phase_resume(learning_config, tmp_path, monkeypatch):
    learning_config["training"].update(epochs=6, validate_every=100, batch_size=2,
                                       accumulation_steps=1, window_s=0.2, window_stride_s=0.1)
    planned = []

    def batch_plan(phase, *args):
        planned.append(phase["phase"])
        size = 1 if phase["phase"] == "fp32" else 2
        return {**phase, "batch_size": size, "accumulation_steps": 2 // size}

    # Execute selected plans on CPU; actual CUDA sizing is covered by simulated probes above.
    monkeypatch.setattr(engine, "_batch_plan", batch_plan)
    prepare_statistics(learning_config)
    report = train(learning_config)
    baseline = torch.load(report["checkpoint"], weights_only=False)
    records = [json.loads(line) for line in (Path(learning_config["training"]["output"]) /
                                           "metrics.jsonl").read_text().splitlines()]
    assert [r["phase"] for r in records] == ["joint"] * 4 + ["fp32"] * 4 + ["head_only"] * 4
    assert set(baseline["phase_plans"]) == {"joint", "fp32", "head_only"}
    assert baseline["epoch"] == 6 and baseline["step"] == 12
    assert planned == ["joint", "fp32", "head_only"]
    assert {r["effective_batch_size"] for r in records} == {2}
    assert [r["batch_size"] for r in records] == [2] * 4 + [1] * 4 + [2] * 4
    frozen = torch.load(Path(learning_config["training"]["output"]) / "step_00000008.pt", weights_only=False)
    for name in baseline["model"]:
        if name.startswith(("tokenizer.", "blocks.", "adafuse.", "force_")) or name in ("cls_query", "registers"):
            torch.testing.assert_close(baseline["model"][name], frozen["model"][name], rtol=0, atol=0)
    # Resume just before FP32, before head-only, and inside head-only.
    for step in (4, 8, 9):
        planned.clear()
        resumed = deepcopy(learning_config)
        resumed["training"]["output"] = str(tmp_path / f"resumed_{step}")
        checkpoint = Path(learning_config["training"]["output"]) / f"step_{step:08d}.pt"
        actual = torch.load(train(resumed, checkpoint)["checkpoint"], weights_only=False)
        assert planned == ({4: ["fp32", "head_only"], 8: ["head_only"], 9: []}[step])
        assert actual["phase_plans"] == baseline["phase_plans"]
        assert actual["scheduler"] == baseline["scheduler"]
        assert actual["clipped_steps"] == baseline["clipped_steps"]
        for name, expected in baseline["model"].items():
            torch.testing.assert_close(actual["model"][name], expected, rtol=0, atol=0)
