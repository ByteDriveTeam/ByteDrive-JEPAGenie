"""验证投影守恒、训练集统计隔离、完整episode、精确续训和采样数据契约。

模块: tests/test_learning_pipeline.py
依赖: pytest, numpy, torch（模型集成测试）, config, data, src.training
读取配置: model, training（测试显式缩小）
对外接口: —
"""

from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest
from config import load_config
from data import (ArrayArchiveWriter, ArrayArchiveReader, prepare_statistics, load_statistics,
                  TableProjection, FramePreprocessor, EpisodeDataset, collate_episodes, ChannelMoments)


@pytest.fixture
def learning_config(tmp_path):
    cfg = load_config(overrides={
        "model": {"dim": 24, "heads": 2, "low_dim": 12, "low_heads": 2,
                  "blocks": 1, "decoder_blocks": 1, "image_size": [32, 32],
                  "force_size": [32, 32], "max_blocks": 16, "query_chunk": 32,
                  "checkpoint_blocks": True, "time_frequencies": 4,
                  "encoder_dims": [8, 16, 24, 32], "encoder_depths": [1, 1, 1, 1]},
        "training": {"data": str(tmp_path / "data"), "statistics": str(tmp_path / "statistics.json"),
                     "output": str(tmp_path / "run"), "epochs": 1, "accumulation_steps": 1,
                     "device": "cpu", "precision": "fp32", "visreg_slices": 16,
                     "checkpoint_every": 1, "validate_every": 1}})
    surface = {"name": "table", "modality": "table_force", "geom": "table_top",
               "center": [0, 0, .02], "u": [1, 0, 0], "v": [0, 1, 0],
               "normal": [0, 0, 1], "size": [1, 1], "resolution": [32, 32]}
    description = {"surfaces": [surface], "entities": {
        "table": {"id": 1, "class_id": 1}, "t": {"id": 4, "class_id": 4}}}
    calibration = {"K": [[25, 0, 15.5], [0, 25, 15.5], [0, 0, 1]],
                   "camera_to_world_R": np.eye(3).tolist(), "camera_to_world_t": [0, 0, 1.3]}
    for episode in range(3):
        path = tmp_path / "data" / f"episode_{episode}.h5"
        with ArrayArchiveWriter(path, cfg["storage"]["numeric_export"], description,
                                attributes={"config": json.dumps(cfg)}) as writer:
            for index in range(10):
                rng = np.random.default_rng(episode * 100 + index)
                force = np.zeros((32, 32, 3), np.float32)
                force[10:15, 10:15, 0] = .01 * (index + 1)
                depth = np.full((32, 32), 1 + .03 * index + .1 * episode, np.float32)
                flow = rng.normal(size=(32, 32, 2)).astype(np.float32)
                seg = np.ones((32, 32), np.int32)
                seg[8:24, 8:24] = 4
                valid = np.ones((32, 32), bool)
                if index == 9:
                    flow[:] = np.nan
                    valid[:] = False
                arrays = {"overhead/rgb": rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8),
                          "overhead/depth": depth, "overhead/depth_valid": np.ones_like(valid),
                          "overhead/flow": flow, "overhead/flow_valid": valid,
                          "overhead/flow_visible": valid, "overhead/seg_class": seg,
                          "overhead/seg_instance": seg, "force/table": force}
                for face in cfg["model"]["force_faces"]:
                    arrays["force/" + face] = force.copy()
                writer.write(index, arrays, {}, {"calibration": {"overhead": calibration}, "action": "W",
                             "flow_pair": {"from_index": index, "to_index": index + 1 if index < 9 else None}})
    return cfg


def test_projection_conserves_force_and_roundtrip(learning_config, tmp_path):
    with ArrayArchiveReader(Path(learning_config["training"]["data"]) / "episode_0.h5") as reader:
        projection = TableProjection(TableProjection.describe(reader, learning_config["model"]))
        force = np.random.default_rng(0).normal(size=(32, 32, 3)).astype(np.float32)
        mapped = projection.apply(force)
        np.testing.assert_allclose(mapped.sum((0, 1)), force.sum((0, 1)), atol=2e-5, rtol=2e-6)
        path = tmp_path / "map.npz"
        projection.save(path)
        restored = TableProjection.load(path)
        np.testing.assert_array_equal(restored.apply(force), mapped)
        assert restored.signature == projection.signature


def test_offline_statistics_only_use_training_and_match_actual_inputs(learning_config):
    result = prepare_statistics(learning_config)
    stats, projection = load_statistics(learning_config)
    assert result["identity"] == stats["identity"]
    assert [r["split"] for r in stats["episodes"]].count("validation") == 1
    processor = FramePreprocessor(learning_config["model"], projection, stats["statistics"])
    collected = {"rgb": [], "depth": [], "flow": [], "table_force": [], "cube_force": []}
    for record in stats["episodes"]:
        if record["split"] != "train":
            continue
        with ArrayArchiveReader(Path(learning_config["training"]["data"]) / record["path"]) as reader:
            for index in reader.indices[:9]:
                values, masks, *_ = processor.raw(reader, index)
                for name, value in values.items():
                    if name in masks:
                        value = value[masks[name]]
                    normalized = (value - stats["statistics"][name]["mean"]) / stats["statistics"][name]["scale"]
                    collected[name].append(normalized.reshape(-1, normalized.shape[-1]))
    for name, values in collected.items():
        values = np.concatenate(values)
        np.testing.assert_allclose(values.mean(0), 0, atol=2e-6)
        variable = ~np.asarray(stats["statistics"][name]["constant"])
        np.testing.assert_allclose(values.std(0)[variable], 1, atol=2e-6)
    # 两类力的统计独立，投影后采样单位也不同。
    assert stats["statistics"]["table_force"]["mean"] != stats["statistics"]["cube_force"]["mean"]


def test_constant_channel_and_invalid_values():
    moments = ChannelMoments(2)
    moments.update(np.asarray([[1, 0], [3, 0]], np.float32))
    result = moments.result()
    assert result["mean"] == [2, 0] and result["scale"] == [1, 1]
    assert result["constant"] == [False, True]
    with pytest.raises(ValueError, match="非有限"):
        moments.update(np.asarray([[np.inf, 1]]))


def test_dataset_complete_blocks_padding_and_contract(learning_config):
    torch = pytest.importorskip("torch")
    stats = prepare_statistics(learning_config)
    _, projection = load_statistics(learning_config)
    dataset = EpisodeDataset(learning_config, stats, projection, "train")
    sample = dataset[0]
    assert sample["image"].shape == (9, 9, 32, 32)
    assert sample["cube"].shape == (9, 4, 3, 32, 32)
    assert sample["dynamic"].shape == (3, 5)
    assert torch.isfinite(sample["image"]).all()
    shorter = {name: value[:2 if name in ("dynamic", "block_valid") else 6] for name, value in sample.items()}
    batch = collate_episodes([sample, shorter])
    assert batch["image"].shape == (2, 9, 9, 32, 32)
    assert batch["block_valid"].tolist() == [[True, True, True], [True, True, False]]


def test_statistics_reject_preprocessing_drift(learning_config):
    prepare_statistics(learning_config)
    changed = deepcopy(learning_config)
    changed["model"]["camera"] = "other"
    with pytest.raises(ValueError, match="预处理契约"):
        load_statistics(changed)


def test_training_resume_validation_and_sampling(learning_config, tmp_path):
    torch = pytest.importorskip("torch")
    from src.training import train, validate_checkpoint, sample_episode
    prepare_statistics(learning_config)
    report = train(learning_config)
    assert report["step"] == 2
    baseline = torch.load(report["checkpoint"], map_location="cpu", weights_only=False)
    checkpoint = Path(learning_config["training"]["output"]) / "step_00000001.pt"
    continued = deepcopy(learning_config)
    continued["training"]["output"] = str(tmp_path / "resumed")
    resumed = train(continued, checkpoint)
    restored = torch.load(resumed["checkpoint"], map_location="cpu", weights_only=False)
    for name, expected in baseline["model"].items():
        torch.testing.assert_close(restored["model"][name], expected, rtol=0, atol=0)
    records = [json.loads(line) for line in (Path(learning_config["training"]["output"]) / "metrics.jsonl").read_text().splitlines()]
    resumed_records = [json.loads(line) for line in (Path(continued["training"]["output"]) / "metrics.jsonl").read_text().splitlines()]
    assert baseline["clipped_steps"] == restored["clipped_steps"] == sum(record["grad_clipped"] for record in records)
    assert records[-1]["grad_clip_fraction"] == resumed_records[-1]["grad_clip_fraction"]
    assert records[-1]["grad_clip_fraction"] == baseline["clipped_steps"] / baseline["step"]
    assert records[-1]["grad_clipped"] == (records[-1]["grad_norm"] > learning_config["training"]["clip_grad"])
    assert records[-1]["meanflow_raw_mse"] > records[-1]["meanflow"]
    validation = validate_checkpoint(resumed["checkpoint"], "cpu")
    assert validation["episodes"] == 1 and np.isfinite(validation["loss"])
    assert "meanflow_correction_ratio" in validation
    # 删除外部统计文件后仍可使用检查点内的标准化与投影采样。
    Path(learning_config["training"]["statistics"]).unlink()
    sampled = sample_episode(resumed["checkpoint"], Path(learning_config["training"]["data"]) / "episode_0.h5",
                             1, ["W"] * 9, tmp_path / "sample.npz", "cpu", 42, 2)
    assert sampled["features_shape"] == [2, 5, 24]
    with np.load(sampled["output"]) as output:
        assert np.isfinite(output["features"]).all()


@pytest.mark.parametrize("version", [1, 2])
def test_old_model_checkpoint_is_rejected_before_loading_weights(tmp_path, version):
    torch = pytest.importorskip("torch")
    from src.training import load_model
    path = tmp_path / "old.pt"
    torch.save({"version": version}, path)
    with pytest.raises(ValueError, match="模型结构v3"):
        load_model(path, "cpu")


def test_architecture_change_keeps_recorded_config_readable():
    from config import load_export_config, merge_config
    legacy = load_config()
    for key in ("encoder_dims", "encoder_depths", "encoder_kernels", "encoder_layer_scale",
                "encoder_patch_batch", "action_dim"):
        del legacy["model"][key]
    legacy["model"]["max_blocks"] = 1024
    actual = load_export_config(legacy)
    assert actual["model"] == legacy["model"]
    assert merge_config(legacy, {})["model"] == legacy["model"]
